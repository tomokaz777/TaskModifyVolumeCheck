# app.py
from __future__ import annotations
# Manual Diff Estimator (PDF only) + Optional LLM labeling
# - Old PDF (full) + New PDF(s) (changed pages/files)
# - Sentence-level diff + weighted scoring
# - PDF text extraction: PyMuPDF (fitz) if available, else pdfplumber fallback
# - Image count: only available with PyMuPDF (if not installed, image-delta is 0)
# - LLM labeling (optional): classify each change into one label (requires OpenAI API key)

import re
import io
import hashlib
import os
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

import streamlit as st
import pandas as pd

# Optional imaging (for page diff overlay)
try:
    from PIL import Image, ImageChops, ImageOps, ImageDraw, ImageFilter
    HAVE_PIL = True
except Exception:
    HAVE_PIL = False

# Prefer PyMuPDF, fallback to pdfplumber
try:
    import fitz  # PyMuPDF
    HAVE_PYMUPDF = True
except Exception:
    HAVE_PYMUPDF = False

try:
    import pdfplumber
    HAVE_PDFPLUMBER = True
except Exception:
    HAVE_PDFPLUMBER = False

from openpyxl import Workbook
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.styles import Font, Alignment
from openpyxl.worksheet.table import Table, TableStyleInfo


# -------------------------
# Helpers
# -------------------------

def safe_filename(name: str) -> str:
    name = re.sub(r"[\\/:*?\"<>|]+", "_", name)
    return name[:120] if name else "file"

def default_download_dir() -> str:
    """
    Default local save directory (server-side). On Windows this is typically ~/Downloads.
    Note: browser download directory cannot be controlled by Streamlit.
    """
    try:
        p = Path.home() / "Downloads"
        return str(p)
    except Exception:
        return os.getcwd()

def ensure_dir(path_str: str) -> str:
    p = Path(path_str).expanduser()
    os.makedirs(p, exist_ok=True)
    return str(p)

def save_bytes_to_file(data: bytes, out_dir: str, filename: str) -> str:
    out_dir2 = ensure_dir(out_dir)
    out_path = str(Path(out_dir2) / filename)
    with open(out_path, "wb") as f:
        f.write(data)
    return out_path

def ext_of(uploaded) -> str:
    if not uploaded or not getattr(uploaded, "name", ""):
        return ""
    parts = uploaded.name.lower().split(".")
    return parts[-1] if len(parts) >= 2 else ""

def is_pdf(uploaded) -> bool:
    return ext_of(uploaded) == "pdf"

def detect_lang_quick(text: str) -> str:
    """Heuristic: if JP char ratio is high => ja else en."""
    if not text:
        return "en"
    jp = sum(1 for c in text if ("\u3040" <= c <= "\u30ff") or ("\u4e00" <= c <= "\u9fff"))
    ratio = jp / max(1, len(text))
    return "ja" if ratio > 0.08 else "en"

def split_sentences(text: str, lang: str) -> List[str]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    if lang in ("ja", "zh", "ko"):
        parts = re.split(r"(?:[。！？]+|\n+)", text)
    else:
        parts = re.split(r"(?:[\.!?]+|\n+)", text)

    sents = []
    for p in parts:
        p = p.strip()
        if len(p) < 2:
            continue
        sents.append(p)
    return sents

def normalize_for_match(s: str, lang: str) -> str:
    s = s.strip().replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s)
    if lang == "en":
        s = s.lower()
    return s


def normalize_compact(s: str, lang: str) -> str:
    s = s.strip().replace("\u00a0", " ")
    # remove whitespace + common punctuation, keep letters/digits/units
    s = re.sub(r"[\s\-_・,，、。．\.\(\)（）［］\[\]【】「」『』\"'’”‘`~〜～]", "", s)
    if lang == "en":
        s = s.lower()
    return s

def char_ngrams(s: str, n: int = 3) -> List[str]:
    s = re.sub(r"\s+", "", s)
    if len(s) <= n:
        return [s] if s else []
    return [s[i:i+n] for i in range(len(s)-n+1)]

def word_tokens(s: str) -> List[str]:
    s = s.lower()
    return re.findall(r"[a-z0-9]+", s)

def quick_similarity(a: str, b: str) -> float:
    """Light similarity in [0,1] using Jaccard + mild length penalty."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0

    lang = detect_lang_quick(a + b)
    if lang == "en":
        ta, tb = set(word_tokens(a)), set(word_tokens(b))
        if not ta or not tb:
            return 0.0
        jacc = len(ta & tb) / len(ta | tb)
    else:
        ga, gb = set(char_ngrams(a, 3)), set(char_ngrams(b, 3))
        if not ga or not gb:
            return 0.0
        jacc = len(ga & gb) / len(ga | gb)

    lp = 1.0 - min(0.25, abs(len(a)-len(b)) / max(len(a), len(b)) * 0.25)
    return max(0.0, min(1.0, jacc * lp))

def build_inverted_index(norm_sents: List[str], lang: str) -> Dict[str, List[int]]:
    idx: Dict[str, List[int]] = {}
    for i, s in enumerate(norm_sents):
        if lang == "en":
            keys = list(dict.fromkeys(word_tokens(s)))[:12]
        else:
            keys = list(dict.fromkeys(char_ngrams(s, 3)))[:20]
        for k in keys:
            if not k:
                continue
            idx.setdefault(k, []).append(i)
    return idx

def candidate_indices(query_norm: str, inv: Dict[str, List[int]], lang: str, cap: int = 500) -> List[int]:
    if lang == "en":
        keys = list(dict.fromkeys(word_tokens(query_norm)))[:12]
    else:
        keys = list(dict.fromkeys(char_ngrams(query_norm, 3)))[:20]

    cand, seen = [], set()
    for k in keys:
        for i in inv.get(k, []):
            if i not in seen:
                seen.add(i)
                cand.append(i)
            if len(cand) >= cap:
                return cand
    return cand


def is_heading_like(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    patterns = [
        r"^第?\d+\s*章",
        r"^第?\d+\s*節",
        r"^第?\d+\s*項",
        r"^第?\d+\s*条",
        r"\bChapter\s+\d+",
        r"\bSection\s+\d+",
        r"\bSec\.\s*\d+",
    ]
    return any(re.search(p, t) for p in patterns)


def narrow_by_verification_heading(old_sents: List[SentenceRec],
                                   new_sents: List[SentenceRec],
                                   page_window: int = 2,
                                   max_scan: int = 80,
                                   min_sim: float = 0.2) -> Tuple[List[SentenceRec], List[SentenceRec], List[str]]:
    """
    Narrow target area by using the first heading-like sentence in each verification file.
    """
    if not old_sents or not new_sents:
        return old_sents, new_sents, []

    new_by_file: Dict[str, List[SentenceRec]] = {}
    for s in new_sents:
        new_by_file.setdefault(s.file_name, []).append(s)

    filtered_new: List[SentenceRec] = []
    allowed_old_pages: set = set()
    info: List[str] = []

    for fname, lst in new_by_file.items():
        heading = None
        for s in lst[:max_scan]:
            if is_heading_like(s.text):
                heading = s
                break

        if not heading:
            filtered_new.extend(lst)
            info.append(f"{fname}: 先頭{max_scan}文に見出しが見つからず、全文を対象にしました。")
            continue

        best_sim, best_old = -1.0, None
        for os_ in old_sents:
            if os_.lang != heading.lang:
                continue
            sim = quick_similarity(heading.norm, os_.norm)
            if sim > best_sim:
                best_sim, best_old = sim, os_

        if best_old is None or best_sim < min_sim:
            filtered_new.extend(lst)
            info.append(f"{fname}: 見出しの一致が弱く（sim={best_sim:.2f}）、全文を対象にしました。")
            continue

        new_pages = set(range(max(1, heading.page - page_window), heading.page + page_window + 1))
        old_pages = set(range(max(1, best_old.page - page_window), best_old.page + page_window + 1))
        filtered_new.extend([s for s in lst if s.page in new_pages])
        allowed_old_pages.update(old_pages)
        info.append(
            f"{fname}: 見出し p{heading.page} → 旧版 p{best_old.page} に合わせて周辺{page_window}ページを対象化（sim={best_sim:.2f}）。"
        )

    if allowed_old_pages:
        filtered_old = [s for s in old_sents if s.page in allowed_old_pages]
        return filtered_old, filtered_new, info

    return old_sents, new_sents, info


# -------------------------
# Data structures
# -------------------------

@dataclass
class SentenceRec:
    doc_role: str
    file_name: str
    page: Optional[int]     # PDF 1-based
    lang: str
    text: str
    norm: str

@dataclass
class MediaStats:
    # page key -> image count (namespaced if multiple files)
    pdf_images_by_page: Dict[int, int]


# -------------------------
# PDF extraction (PyMuPDF preferred, pdfplumber fallback)
# -------------------------

def extract_pdf_with_pymupdf(uploaded, role: str, lang_mode: str, file_tag: int = 0) -> Tuple[List[SentenceRec], MediaStats]:
    data = uploaded.getvalue()
    doc = fitz.open(stream=data, filetype="pdf")

    sents: List[SentenceRec] = []
    img_count_by_page: Dict[int, int] = {}

    for pno in range(doc.page_count):
        page = doc.load_page(pno)
        text = page.get_text("text") or ""

        # image count available here
        try:
            img_count = len(page.get_images(full=True))
        except Exception:
            img_count = 0

        # namespace key if needed
        key = (file_tag * 100000) + (pno + 1) if file_tag else (pno + 1)
        img_count_by_page[key] = img_count

        lang = lang_mode if lang_mode != "auto" else detect_lang_quick(text)
        for t in split_sentences(text, lang):
            sents.append(SentenceRec(
                doc_role=role,
                file_name=uploaded.name,
                page=pno + 1,
                lang=lang,
                text=t,
                norm=normalize_for_match(t, lang),
            ))

    return sents, MediaStats(pdf_images_by_page=img_count_by_page)

def extract_pdf_with_pdfplumber(uploaded, role: str, lang_mode: str, file_tag: int = 0) -> Tuple[List[SentenceRec], MediaStats]:
    data = uploaded.getvalue()
    sents: List[SentenceRec] = []
    # pdfplumber can't reliably count images → keep zeros
    img_count_by_page: Dict[int, int] = {}

    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""

            key = (file_tag * 100000) + (i + 1) if file_tag else (i + 1)
            img_count_by_page[key] = 0

            lang = lang_mode if lang_mode != "auto" else detect_lang_quick(text)
            for t in split_sentences(text, lang):
                sents.append(SentenceRec(
                    doc_role=role,
                    file_name=uploaded.name,
                    page=i + 1,
                    lang=lang,
                    text=t,
                    norm=normalize_for_match(t, lang),
                ))

    return sents, MediaStats(pdf_images_by_page=img_count_by_page)

def extract_pdf_sentences(uploaded, role: str, lang_mode: str, file_tag: int = 0) -> Tuple[List[SentenceRec], MediaStats, str]:
    """Returns: (sentences, media_stats, engine_name)"""
    if not is_pdf(uploaded):
        raise RuntimeError("PDF以外が入力されています。PDFのみ対応です。")

    if HAVE_PYMUPDF:
        s, m = extract_pdf_with_pymupdf(uploaded, role, lang_mode, file_tag=file_tag)
        return s, m, "pymupdf"
    if HAVE_PDFPLUMBER:
        s, m = extract_pdf_with_pdfplumber(uploaded, role, lang_mode, file_tag=file_tag)
        return s, m, "pdfplumber"

    raise RuntimeError("PDF処理ライブラリがありません。`pip install pymupdf` もしくは `pip install pdfplumber` を実行してください。")


def get_pdf_page_count(uploaded) -> int:
    if not is_pdf(uploaded):
        return 0
    data = uploaded.getvalue()
    if HAVE_PYMUPDF:
        doc = fitz.open(stream=data, filetype="pdf")
        return int(doc.page_count)
    if HAVE_PDFPLUMBER:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            return int(len(pdf.pages))
    return 0


def render_pdf_page_image(uploaded, page_num: int, zoom: float = 1.5) -> Optional[bytes]:
    if not HAVE_PYMUPDF or not is_pdf(uploaded):
        return None
    if page_num <= 0:
        return None
    data = uploaded.getvalue()
    doc = fitz.open(stream=data, filetype="pdf")
    if page_num > doc.page_count:
        return None
    page = doc.load_page(page_num - 1)
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    return pix.tobytes("png")


def render_pdf_page_pil(uploaded, page_num: int, zoom: float = 1.0) -> Optional["Image.Image"]:
    if not HAVE_PYMUPDF or not HAVE_PIL or not is_pdf(uploaded):
        return None
    if page_num is None or page_num <= 0:
        return None
    data = uploaded.getvalue()
    doc = fitz.open(stream=data, filetype="pdf")
    if page_num > doc.page_count:
        return None
    page = doc.load_page(page_num - 1)
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def extract_page_blocks(uploaded, page_num: int, lang_mode: str, zoom: float = 1.0) -> List[Dict[str, object]]:
    """
    Extract line-level blocks with bbox to avoid marking unchanged lines.
    """
    if not HAVE_PYMUPDF or not is_pdf(uploaded):
        return []
    data = uploaded.getvalue()
    doc = fitz.open(stream=data, filetype="pdf")
    if page_num <= 0 or page_num > doc.page_count:
        return []
    page = doc.load_page(page_num - 1)
    data_dict = page.get_text("dict") or {}
    out: List[Dict[str, object]] = []
    for b in data_dict.get("blocks", []):
        if b.get("type") != 0:
            continue
        for line in b.get("lines", []):
            spans = line.get("spans", [])
            text = "".join([s.get("text", "") for s in spans]).strip()
            if len(text) < 2:
                continue
            x0, y0, x1, y1 = line.get("bbox", (0, 0, 0, 0))
            lang = lang_mode if lang_mode != "auto" else detect_lang_quick(text)
            norm = normalize_for_match(text, lang)
            compact = normalize_compact(text, lang)
            out.append({
                "bbox": (x0 * zoom, y0 * zoom, x1 * zoom, y1 * zoom),
                "text": text,
                "norm": norm,
                "compact": compact,
                "lang": lang,
            })
    return out


def _ahash_bits(img: "Image.Image", size: int = 8) -> int:
    """
    Average hash (aHash) -> 64-bit int.
    """
    g = img.convert("L").resize((size, size), resample=Image.BILINEAR)
    px = list(g.getdata())
    if not px:
        return 0
    avg = sum(px) / len(px)
    bits = 0
    for i, v in enumerate(px):
        if v >= avg:
            bits |= 1 << i
    return int(bits)


def _hamming64(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


def extract_page_image_items(uploaded, page_num: int, zoom: float = 1.0) -> List[Dict[str, object]]:
    """
    Extract embedded raster images (not vector drawings) with their locations.
    Returns items:
      - xref: int
      - ahash: int
      - rects: List[(x0,y0,x1,y1)] in pixel coordinates for given zoom
      - thumb: PIL Image (RGB) small
    """
    if not HAVE_PYMUPDF or not HAVE_PIL or not is_pdf(uploaded):
        return []
    if page_num <= 0:
        return []
    data = uploaded.getvalue()
    doc = fitz.open(stream=data, filetype="pdf")
    if page_num > doc.page_count:
        return []
    page = doc.load_page(page_num - 1)

    items: List[Dict[str, object]] = []
    seen: set[int] = set()
    for img in page.get_images(full=True) or []:
        xref = int(img[0])
        if xref in seen:
            continue
        seen.add(xref)

        rects = []
        try:
            for r in (page.get_image_rects(xref) or []):
                rects.append((float(r.x0) * zoom, float(r.y0) * zoom, float(r.x1) * zoom, float(r.y1) * zoom))
        except Exception:
            rects = []

        try:
            ext = doc.extract_image(xref) or {}
            b = ext.get("image", b"")
            if not b:
                continue
            im = Image.open(io.BytesIO(b)).convert("RGB")
        except Exception:
            continue

        ah = _ahash_bits(im)
        thumb = im.copy()
        thumb.thumbnail((220, 220))
        items.append({
            "xref": xref,
            "ahash": int(ah),
            "rects": rects,
            "thumb": thumb,
            "size": (int(im.width), int(im.height)),
        })
    return items


def match_page_images(old_items: List[Dict[str, object]],
                      new_items: List[Dict[str, object]],
                      max_hamming: int = 8) -> Tuple[List[Tuple[int, int, int]], List[int], List[int]]:
    """
    Returns:
      - matches: [(old_idx, new_idx, hamming)]
      - removed_old_indices
      - added_new_indices
    """
    edges: List[Tuple[int, int, int]] = []
    for i, oi in enumerate(old_items):
        for j, nj in enumerate(new_items):
            d = _hamming64(int(oi.get("ahash", 0)), int(nj.get("ahash", 0)))
            if d <= max_hamming:
                edges.append((i, j, d))
    edges.sort(key=lambda t: t[2])

    used_old: set[int] = set()
    used_new: set[int] = set()
    matches: List[Tuple[int, int, int]] = []
    for i, j, d in edges:
        if i in used_old or j in used_new:
            continue
        used_old.add(i)
        used_new.add(j)
        matches.append((i, j, d))

    removed = [i for i in range(len(old_items)) if i not in used_old]
    added = [j for j in range(len(new_items)) if j not in used_new]
    return matches, removed, added


def draw_rects_overlay(img: "Image.Image",
                       rects: List[Tuple[float, float, float, float]],
                       color: Tuple[int, int, int, int],
                       width: int = 4) -> "Image.Image":
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for (x0, y0, x1, y1) in rects:
        draw.rectangle([x0, y0, x1, y1], outline=color, width=int(width))
    return Image.alpha_composite(base, overlay).convert("RGB")

def big_section_title(text: str) -> None:
    # Streamlit markdown with HTML for prominent headings
    st.markdown(
        f"<div style='font-size: 26px; font-weight: 800; line-height: 1.2; margin: 6px 0 10px;'>{text}</div>",
        unsafe_allow_html=True,
    )

def _pil_to_png_bytes(img: "Image.Image") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

def _find_japanese_fontfile() -> Optional[str]:
    # Windows common fonts (prefer Meiryo)
    candidates = [
        r"C:\Windows\Fonts\meiryo.ttc",
        r"C:\Windows\Fonts\meiryo.ttf",
        r"C:\Windows\Fonts\msgothic.ttc",
        r"C:\Windows\Fonts\YuGothR.ttc",
        r"C:\Windows\Fonts\YuGothM.ttc",
    ]
    for p in candidates:
        try:
            if Path(p).exists():
                return p
        except Exception:
            continue
    return None

def _ascii_fallback(s: str) -> str:
    try:
        return (s or "").encode("ascii", "replace").decode("ascii")
    except Exception:
        return str(s)


def build_side_by_side_pdf(pairs: List[Tuple[str, "Image.Image", "Image.Image"]]) -> bytes:
    """
    pairs: [(title, left_img, right_img), ...]
    Builds an A4 landscape PDF with left/right images per page.
    """
    if not HAVE_PYMUPDF:
        return b""
    doc = fitz.open()
    # A4 landscape (points)
    a4 = fitz.paper_size("a4")  # (w,h) portrait
    page_w, page_h = float(a4[1]), float(a4[0])
    margin = 24
    gap = 12
    header_h = 36
    caption_h = 18
    body_top = margin + header_h
    body_bottom = page_h - margin - caption_h
    body_h = max(1.0, body_bottom - body_top)
    col_w = (page_w - margin * 2 - gap) / 2.0
    fontfile = _find_japanese_fontfile()

    for title, left_img, right_img in pairs:
        page = doc.new_page(width=page_w, height=page_h)
        # Header
        page.insert_textbox(
            fitz.Rect(margin, margin, page_w - margin, margin + header_h),
            title if fontfile else _ascii_fallback(title),
            fontsize=12,
            fontname="helv",
            fontfile=fontfile,
            color=(0, 0, 0),
            align=0,
        )
        # Captions
        page.insert_textbox(
            fitz.Rect(margin, page_h - margin - caption_h, margin + col_w, page_h - margin),
            "旧" if fontfile else "OLD",
            fontsize=10,
            fontname="helv",
            fontfile=fontfile,
            color=(0, 0, 0),
            align=0,
        )
        page.insert_textbox(
            fitz.Rect(margin + col_w + gap, page_h - margin - caption_h, page_w - margin, page_h - margin),
            "新" if fontfile else "NEW",
            fontsize=10,
            fontname="helv",
            fontfile=fontfile,
            color=(0, 0, 0),
            align=0,
        )

        # Insert images (fit into rects)
        left_rect = fitz.Rect(margin, body_top, margin + col_w, body_top + body_h)
        right_rect = fitz.Rect(margin + col_w + gap, body_top, page_w - margin, body_top + body_h)
        page.insert_image(left_rect, stream=_pil_to_png_bytes(left_img))
        page.insert_image(right_rect, stream=_pil_to_png_bytes(right_img))

    out = io.BytesIO()
    doc.save(out)
    doc.close()
    return out.getvalue()


def diff_component_bboxes(old_img: "Image.Image",
                          new_img: "Image.Image",
                          threshold: int = 25,
                          crop_top: float = 0.0,
                          crop_bottom: float = 0.0,
                          crop_left: float = 0.0,
                          crop_right: float = 0.0,
                          block_size: int = 24,
                          block_ratio: float = 0.15,
                          dilate: int = 3,
                          ignore_bboxes: Optional[List[Tuple[float, float, float, float]]] = None,
                          min_cells: int = 2) -> List[Tuple[float, float, float, float]]:
    """
    Return bounding boxes of changed regions (grid-connected components) for box-only highlighting.
    This is a fallback when text extraction doesn't provide stable blocks.
    """
    w = min(old_img.width, new_img.width)
    h = min(old_img.height, new_img.height)
    if w <= 0 or h <= 0:
        return []
    o = old_img.resize((w, h))
    n = new_img.resize((w, h))
    diff = ImageChops.difference(o, n)
    diff_gray = ImageOps.grayscale(diff)
    mask = diff_gray.point(lambda x: 255 if x > threshold else 0)

    top = int(h * max(0.0, crop_top))
    bottom = int(h * max(0.0, crop_bottom))
    left = int(w * max(0.0, crop_left))
    right = int(w * max(0.0, crop_right))
    if top > 0:
        mask.paste(0, (0, 0, w, top))
    if bottom > 0:
        mask.paste(0, (0, h - bottom, w, h))
    if left > 0:
        mask.paste(0, (0, 0, left, h))
    if right > 0:
        mask.paste(0, (w - right, 0, w, h))
    if ignore_bboxes:
        for (x0, y0, x1, y1) in ignore_bboxes:
            mask.paste(0, (int(x0), int(y0), int(x1), int(y1)))

    if dilate and dilate > 1:
        k = dilate if dilate % 2 == 1 else dilate + 1
        mask = mask.filter(ImageFilter.MaxFilter(size=k))

    # Grid downsample for connected-components
    bs = max(8, int(block_size))
    bw = max(1, w // bs)
    bh = max(1, h // bs)
    small = mask.resize((bw, bh), resample=Image.BOX)
    thresh = int(255 * float(block_ratio))
    small = small.point(lambda x: 255 if x >= thresh else 0)

    # Read into boolean grid
    px = list(small.getdata())
    grid = [[False] * bw for _ in range(bh)]
    for y in range(bh):
        row = grid[y]
        base_i = y * bw
        for x in range(bw):
            row[x] = px[base_i + x] > 0

    seen = [[False] * bw for _ in range(bh)]
    out: List[Tuple[float, float, float, float]] = []
    for y0 in range(bh):
        for x0 in range(bw):
            if not grid[y0][x0] or seen[y0][x0]:
                continue
            # BFS
            q = [(x0, y0)]
            seen[y0][x0] = True
            minx = maxx = x0
            miny = maxy = y0
            count = 0
            while q:
                x, y = q.pop()
                count += 1
                if x < minx:
                    minx = x
                if x > maxx:
                    maxx = x
                if y < miny:
                    miny = y
                if y > maxy:
                    maxy = y
                for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    if 0 <= nx < bw and 0 <= ny < bh and grid[ny][nx] and not seen[ny][nx]:
                        seen[ny][nx] = True
                        q.append((nx, ny))
            if count < int(min_cells):
                continue
            # scale back to pixel coords with a little padding
            pad = max(2, bs // 6)
            x1 = min(w, (maxx + 1) * bs + pad)
            y1 = min(h, (maxy + 1) * bs + pad)
            x0p = max(0, minx * bs - pad)
            y0p = max(0, miny * bs - pad)
            out.append((float(x0p), float(y0p), float(x1), float(y1)))
    return out


def split_text_blocks(old_blocks: List[Dict[str, object]],
                      new_blocks: List[Dict[str, object]],
                      sim_th: float = 0.8,
                      contain_th: float = 0.9,
                      min_len: int = 6) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    if not new_blocks:
        return [], []
    # Precompute page-level compact text for containment match
    old_page_compact = "".join([ob.get("compact", "") for ob in old_blocks if ob.get("compact")])

    def _normalize_numbers_text(s: str) -> str:
        if not s:
            return ""
        # full-width digits -> ascii
        trans = str.maketrans("０１２３４５６７８９＋－−ー", "0123456789+---")
        s = s.translate(trans)
        return s

    def _extract_numbers(s: str) -> List[str]:
        s = _normalize_numbers_text(s or "")
        return re.findall(r"[-+]?\d+(?:\.\d+)?", s)

    changed = []
    same = []
    for nb in new_blocks:
        best_sim = -1.0
        n_norm = nb.get("norm", "")
        n_compact = nb.get("compact", "")
        best_ob: Optional[Dict[str, object]] = None
        for ob in old_blocks:
            o_norm = ob.get("norm", "")
            o_compact = ob.get("compact", "")
            if not n_norm or not o_norm:
                continue
            if nb.get("lang") != ob.get("lang"):
                # language may be misdetected for short numeric-heavy lines
                if len(n_compact) < min_len or len(o_compact) < min_len:
                    continue
            # Exact or containment match -> treat as same
            if len(n_norm) >= min_len and (n_norm in o_norm or o_norm in n_norm):
                short_len = min(len(n_norm), len(o_norm))
                long_len = max(len(n_norm), len(o_norm))
                ratio = short_len / max(1, long_len)
                # Only treat containment as "same" when it is almost identical.
                if ratio >= float(contain_th):
                    best_sim = 1.0
                    best_ob = ob
                    break
            if len(n_compact) >= min_len and (n_compact in o_compact or o_compact in n_compact):
                short_len = min(len(n_compact), len(o_compact))
                long_len = max(len(n_compact), len(o_compact))
                ratio = short_len / max(1, long_len)
                if ratio >= float(contain_th):
                    best_sim = 1.0
                    best_ob = ob
                    break
            sim = quick_similarity(n_norm, o_norm)
            if sim > best_sim:
                best_sim = sim
                best_ob = ob
        # Cross-line containment: same sentence split differently
        if best_sim < 1.0 and len(n_compact) >= min_len and n_compact in old_page_compact:
            best_sim = 1.0

        # Numeric-aware override: if numbers differ, treat as changed even if text is similar.
        # This avoids missing small but important edits like temperature/range changes.
        if best_sim >= float(sim_th) and best_ob is not None:
            n_text = nb.get("text", "") or n_norm
            o_text = best_ob.get("text", "") or best_ob.get("norm", "")
            nums_n = _extract_numbers(n_text)
            nums_o = _extract_numbers(o_text)
            if (nums_n or nums_o) and nums_n != nums_o:
                best_sim = float(sim_th) - 1e-6
        if best_sim < sim_th:
            changed.append(nb)
        else:
            same.append(nb)
    return changed, same


def draw_blocks_overlay(img: "Image.Image",
                        blocks: List[Dict[str, object]],
                        alpha: float = 0.35,
                        outline: bool = True,
                        width: int = 2) -> "Image.Image":
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for b in blocks:
        x0, y0, x1, y1 = b.get("bbox", (0, 0, 0, 0))
        if outline:
            # Darker/thicker outline for readability
            draw.rectangle([x0, y0, x1, y1], outline=(255, 0, 0, 255), width=max(3, int(width)))
        else:
            draw.rectangle([x0, y0, x1, y1], fill=(255, 0, 0, int(255 * alpha)))
    return Image.alpha_composite(base, overlay).convert("RGB")


def make_diff_overlay(old_img: "Image.Image",
                      new_img: "Image.Image",
                      threshold: int = 25,
                      alpha: float = 0.35,
                      hatch: bool = True,
                      spacing: int = 12,
                      line_width: int = 2,
                      dilate: int = 1,
                      block_size: int = 0,
                      block_ratio: float = 0.0,
                      crop_top: float = 0.0,
                      crop_bottom: float = 0.0,
                      crop_left: float = 0.0,
                      crop_right: float = 0.0,
                      ignore_bboxes: Optional[List[Tuple[float, float, float, float]]] = None) -> Tuple["Image.Image", float]:
    w = min(old_img.width, new_img.width)
    h = min(old_img.height, new_img.height)
    o = old_img.resize((w, h))
    n = new_img.resize((w, h))
    diff = ImageChops.difference(o, n)
    diff_gray = ImageOps.grayscale(diff)
    mask = diff_gray.point(lambda x: 255 if x > threshold else 0)
    # Ignore header/footer/margins by zeroing out mask outside body area
    top = int(h * max(0.0, crop_top))
    bottom = int(h * max(0.0, crop_bottom))
    left = int(w * max(0.0, crop_left))
    right = int(w * max(0.0, crop_right))
    if top > 0:
        mask.paste(0, (0, 0, w, top))
    if bottom > 0:
        mask.paste(0, (0, h - bottom, w, h))
    if left > 0:
        mask.paste(0, (0, 0, left, h))
    if right > 0:
        mask.paste(0, (w - right, 0, w, h))

    if ignore_bboxes:
        for (x0, y0, x1, y1) in ignore_bboxes:
            mask.paste(0, (int(x0), int(y0), int(x1), int(y1)))

    if block_size and block_size > 1 and block_ratio > 0:
        bw = max(1, w // int(block_size))
        bh = max(1, h // int(block_size))
        small = mask.resize((bw, bh), resample=Image.BOX)
        thresh = int(255 * float(block_ratio))
        small = small.point(lambda x: 255 if x >= thresh else 0)
        mask = small.resize((w, h), resample=Image.NEAREST)

    if dilate and dilate > 1:
        k = dilate if dilate % 2 == 1 else dilate + 1
        mask = mask.filter(ImageFilter.MaxFilter(size=k))
    base = n.convert("RGBA")
    if hatch:
        hatch_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(hatch_layer)
        for x in range(-h, w, spacing):
            draw.line((x, 0, x + h, h), fill=(255, 0, 0, 200), width=line_width)
        masked = Image.composite(hatch_layer, Image.new("RGBA", (w, h), (0, 0, 0, 0)), mask)
        out = Image.alpha_composite(base, masked).convert("RGB")
    else:
        red = Image.new("RGBA", (w, h), (255, 0, 0, int(255 * alpha)))
        masked = Image.composite(red, Image.new("RGBA", (w, h), (0, 0, 0, 0)), mask)
        out = Image.alpha_composite(base, masked).convert("RGB")
    diff_pixels = int(sum(mask.getdata()) / 255)
    ratio = diff_pixels / float(w * h) if w * h else 0.0
    return out, ratio


def make_diff_only(old_img: "Image.Image",
                   new_img: "Image.Image",
                   threshold: int = 25,
                   dilate: int = 1,
                   block_size: int = 0,
                   block_ratio: float = 0.0,
                   crop_top: float = 0.0,
                   crop_bottom: float = 0.0,
                   crop_left: float = 0.0,
                   crop_right: float = 0.0,
                   outline: bool = True,
                   ignore_bboxes: Optional[List[Tuple[float, float, float, float]]] = None) -> "Image.Image":
    w = min(old_img.width, new_img.width)
    h = min(old_img.height, new_img.height)
    o = old_img.resize((w, h))
    n = new_img.resize((w, h))
    diff = ImageChops.difference(o, n)
    diff_gray = ImageOps.grayscale(diff)
    mask = diff_gray.point(lambda x: 255 if x > threshold else 0)
    top = int(h * max(0.0, crop_top))
    bottom = int(h * max(0.0, crop_bottom))
    left = int(w * max(0.0, crop_left))
    right = int(w * max(0.0, crop_right))
    if top > 0:
        mask.paste(0, (0, 0, w, top))
    if bottom > 0:
        mask.paste(0, (0, h - bottom, w, h))
    if left > 0:
        mask.paste(0, (0, 0, left, h))
    if right > 0:
        mask.paste(0, (w - right, 0, w, h))
    if ignore_bboxes:
        for (x0, y0, x1, y1) in ignore_bboxes:
            mask.paste(0, (int(x0), int(y0), int(x1), int(y1)))
    if block_size and block_size > 1 and block_ratio > 0:
        bw = max(1, w // int(block_size))
        bh = max(1, h // int(block_size))
        small = mask.resize((bw, bh), resample=Image.BOX)
        thresh = int(255 * float(block_ratio))
        small = small.point(lambda x: 255 if x >= thresh else 0)
        mask = small.resize((w, h), resample=Image.NEAREST)
    if dilate and dilate > 1:
        k = dilate if dilate % 2 == 1 else dilate + 1
        mask = mask.filter(ImageFilter.MaxFilter(size=k))
    if outline:
        edge = mask.filter(ImageFilter.FIND_EDGES)
        edge = edge.point(lambda x: 255 if x > 0 else 0)
        white = Image.new("RGB", (w, h), (255, 255, 255))
        red = Image.new("RGB", (w, h), (255, 0, 0))
        return Image.composite(red, white, edge)
    else:
        white = Image.new("RGB", (w, h), (255, 255, 255))
        red = Image.new("RGB", (w, h), (255, 0, 0))
        return Image.composite(red, white, mask)


def diff_ratio_images(a: "Image.Image", b: "Image.Image", threshold: int = 25,
                      crop_top: float = 0.0, crop_bottom: float = 0.0,
                      crop_left: float = 0.0, crop_right: float = 0.0,
                      block_size: int = 0, block_ratio: float = 0.0) -> float:
    w = min(a.width, b.width)
    h = min(a.height, b.height)
    if w <= 0 or h <= 0:
        return 1.0
    aa = a.resize((w, h))
    bb = b.resize((w, h))
    diff = ImageChops.difference(aa, bb)
    diff_gray = ImageOps.grayscale(diff)
    mask = diff_gray.point(lambda x: 255 if x > threshold else 0)
    top = int(h * max(0.0, crop_top))
    bottom = int(h * max(0.0, crop_bottom))
    left = int(w * max(0.0, crop_left))
    right = int(w * max(0.0, crop_right))
    if top > 0:
        mask.paste(0, (0, 0, w, top))
    if bottom > 0:
        mask.paste(0, (0, h - bottom, w, h))
    if left > 0:
        mask.paste(0, (0, 0, left, h))
    if right > 0:
        mask.paste(0, (w - right, 0, w, h))
    if block_size and block_size > 1 and block_ratio > 0:
        bw = max(1, w // int(block_size))
        bh = max(1, h // int(block_size))
        small = mask.resize((bw, bh), resample=Image.BOX)
        thresh = int(255 * float(block_ratio))
        small = small.point(lambda x: 255 if x >= thresh else 0)
        mask = small.resize((w, h), resample=Image.NEAREST)
    diff_pixels = int(sum(mask.getdata()) / 255)
    return diff_pixels / float(w * h)


def normalize_page_columns(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = out[c].astype(str).replace("nan", "")
    return out


def build_page_candidates(sents: List[SentenceRec]) -> Dict[int, Tuple[str, str, str]]:
    """
    Returns: page -> (heading_text, heading_norm, lang)
    """
    by_page: Dict[int, List[SentenceRec]] = {}
    for s in sents:
        if s.page is None:
            continue
        by_page.setdefault(int(s.page), []).append(s)

    out: Dict[int, Tuple[str, str, str]] = {}
    for p, lst in by_page.items():
        heading = None
        for s in lst:
            if is_heading_like(s.text):
                heading = s
                break
        if heading is None and lst:
            heading = lst[0]
        if heading:
            out[p] = (heading.text, heading.norm, heading.lang)
    return out


def build_page_signatures(sents: List[SentenceRec], top_k: int = 5) -> Dict[int, Tuple[str, str, str]]:
    by_page: Dict[int, List[SentenceRec]] = {}
    for s in sents:
        if s.page is None:
            continue
        by_page.setdefault(int(s.page), []).append(s)

    out: Dict[int, Tuple[str, str, str]] = {}
    for p, lst in by_page.items():
        lst_sorted = lst[:top_k]
        text = " ".join([x.text for x in lst_sorted if x.text])
        lang = lst_sorted[0].lang if lst_sorted else "ja"
        norm = normalize_for_match(text, lang)
        if text:
            out[p] = (text, norm, lang)
    return out


def build_page_fingerprints(sents: List[SentenceRec], max_chars: int = 2600) -> Dict[int, Dict[str, object]]:
    """
    Build robust per-page fingerprints for page-to-page matching.

    - ja/zh/ko: use compacted text and char 3-grams
    - en: use normalized text and word tokens
    """
    by_page: Dict[int, List[SentenceRec]] = {}
    for s in sents:
        if s.page is None:
            continue
        by_page.setdefault(int(s.page), []).append(s)

    out: Dict[int, Dict[str, object]] = {}
    for p, lst in by_page.items():
        if not lst:
            continue
        # choose dominant language (fallback to first)
        lang_counts: Dict[str, int] = {}
        for s in lst[: min(len(lst), 80)]:
            lang_counts[s.lang] = lang_counts.get(s.lang, 0) + 1
        lang = max(lang_counts.items(), key=lambda kv: kv[1])[0] if lang_counts else (lst[0].lang or "ja")

        if lang == "en":
            buf = []
            total = 0
            for s in lst:
                t = normalize_for_match(s.text or "", "en")
                if not t:
                    continue
                buf.append(t)
                total += len(t) + 1
                if total >= max_chars:
                    break
            text = " ".join(buf)[:max_chars]
            tokens = set(word_tokens(text))
        else:
            buf = []
            total = 0
            for s in lst:
                t = normalize_compact(s.text or "", lang)
                if not t:
                    continue
                buf.append(t)
                total += len(t)
                if total >= max_chars:
                    break
            text = "".join(buf)[:max_chars]
            tokens = set(char_ngrams(text, 3))

        if not text or not tokens:
            continue

        out[p] = {
            "page": p,
            "lang": lang,
            "text": text,
            "tokens": tokens,
        }
    return out


def build_page_compact_text_map(sents: List[SentenceRec], max_chars: int = 6000) -> Dict[int, str]:
    """
    Page -> compact text (whitespace/punct removed) for diff detection.
    """
    by_page: Dict[int, List[SentenceRec]] = {}
    for s in sents:
        if s.page is None:
            continue
        by_page.setdefault(int(s.page), []).append(s)

    out: Dict[int, str] = {}
    for p, lst in by_page.items():
        buf = []
        total = 0
        for s in lst:
            t = normalize_compact(s.text or "", s.lang or "ja")
            if not t:
                continue
            buf.append(t)
            total += len(t)
            if total >= max_chars:
                break
        out[p] = "".join(buf)[:max_chars]
    return out


def page_fingerprint_similarity(a: Dict[str, object], b: Dict[str, object]) -> float:
    """
    Similarity in [0,1] based on token Jaccard + mild length penalty.
    """
    ta = a.get("tokens") or set()
    tb = b.get("tokens") or set()
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    if union <= 0:
        return 0.0
    jacc = inter / union
    la = len(a.get("text") or "")
    lb = len(b.get("text") or "")
    lp = 1.0 - min(0.25, abs(la - lb) / max(1, max(la, lb)) * 0.25)
    return max(0.0, min(1.0, float(jacc) * float(lp)))


def map_pages_by_fulltext_bipartite(
    old_sents: List[SentenceRec],
    new_sents: List[SentenceRec],
    max_chars: int = 2600,
) -> Tuple[Dict[int, Tuple[int, float, str]], Dict[int, List[Tuple[int, float]]], List[int], List[int]]:
    """
    Content-based page mapping (old_page -> new_page) with 1-to-1 assignment.

    Returns:
      - mapping: old_page -> (new_page, sim, method)
      - candidates: old_page -> [(new_page, sim), ...] sorted desc (top 5)
      - unmatched_old_pages
      - unmatched_new_pages
    """
    old_fp = build_page_fingerprints(old_sents, max_chars=max_chars)
    new_fp = build_page_fingerprints(new_sents, max_chars=max_chars)
    old_pages = sorted(old_fp.keys())
    new_pages = sorted(new_fp.keys())

    # Collect candidates per old page (prefer same-lang first)
    candidates: Dict[int, List[Tuple[int, float]]] = {}
    pairs: List[Tuple[float, int, int]] = []  # (sim, old, new)

    for op in old_pages:
        ofp = old_fp[op]
        o_lang = ofp.get("lang")
        scored: List[Tuple[int, float]] = []

        # same-lang pass
        for np in new_pages:
            nfp = new_fp[np]
            if o_lang and nfp.get("lang") != o_lang:
                continue
            sim = page_fingerprint_similarity(ofp, nfp)
            if sim > 0:
                scored.append((np, sim))

        # cross-lang fallback if nothing scored
        if not scored:
            for np in new_pages:
                sim = page_fingerprint_similarity(ofp, new_fp[np])
                if sim > 0:
                    scored.append((np, sim))

        scored.sort(key=lambda x: x[1], reverse=True)
        candidates[op] = scored[:5]

        # Add edges for matching with conservative acceptance rule
        if scored:
            best = scored[0][1]
            second = scored[1][1] if len(scored) >= 2 else 0.0
            accept = (best >= 0.18) or (best >= 0.12 and (best - second) >= 0.04)
            if accept:
                for np, sim in scored[:3]:
                    pairs.append((sim, op, np))

    # Greedy 1-to-1 assignment (high similarity first)
    pairs.sort(reverse=True, key=lambda t: t[0])
    mapping: Dict[int, Tuple[int, float, str]] = {}
    used_old: set[int] = set()
    used_new: set[int] = set()
    for sim, op, np in pairs:
        if op in used_old or np in used_new:
            continue
        mapping[op] = (np, float(sim), "fulltext")
        used_old.add(op)
        used_new.add(np)

    unmatched_old = [p for p in old_pages if p not in mapping]
    matched_new = {v[0] for v in mapping.values()}
    unmatched_new = [p for p in new_pages if p not in matched_new]
    return mapping, candidates, unmatched_old, unmatched_new


def map_pages_by_heading(old_sents: List[SentenceRec],
                         new_sents: List[SentenceRec],
                         min_sim: float = 0.2) -> Dict[int, Tuple[int, float, str]]:
    """
    Returns: new_page -> (old_page, sim, heading_text)
    """
    old_candidates = build_page_candidates(old_sents)
    new_candidates = build_page_candidates(new_sents)
    result: Dict[int, Tuple[int, float, str]] = {}

    for np, (n_text, n_norm, n_lang) in new_candidates.items():
        best_sim, best_old = -1.0, None
        for op, (o_text, o_norm, o_lang) in old_candidates.items():
            if o_lang != n_lang:
                continue
            sim = quick_similarity(n_norm, o_norm)
            if sim > best_sim:
                best_sim, best_old = sim, op
        if best_old is not None and best_sim >= min_sim:
            result[np] = (best_old, best_sim, n_text)
        elif np in old_candidates:
            result[np] = (np, 0.0, n_text)
    return result


def map_pages_by_content(old_sents: List[SentenceRec],
                         new_sents: List[SentenceRec],
                         top_k: int = 5,
                         min_sim: float = 0.1) -> Dict[int, Tuple[int, float, str]]:
    """
    Returns: new_page -> (old_page, sim, signature_text)
    """
    old_sig = build_page_signatures(old_sents, top_k=top_k)
    new_sig = build_page_signatures(new_sents, top_k=top_k)
    result: Dict[int, Tuple[int, float, str]] = {}

    for np, (n_text, n_norm, n_lang) in new_sig.items():
        best_sim, best_old = -1.0, None
        for op, (o_text, o_norm, o_lang) in old_sig.items():
            if o_lang != n_lang:
                continue
            sim = quick_similarity(n_norm, o_norm)
            if sim > best_sim:
                best_sim, best_old = sim, op
        if best_old is None:
            # fallback: allow cross-lang if no same-lang pages
            for op, (o_text, o_norm, o_lang) in old_sig.items():
                sim = quick_similarity(n_norm, o_norm)
                if sim > best_sim:
                    best_sim, best_old = sim, op
        if best_old is not None and best_sim >= min_sim:
            result[np] = (best_old, best_sim, n_text)
    return result


def map_pages_with_fallback(old_sents: List[SentenceRec],
                            new_sents: List[SentenceRec],
                            heading_min_sim: float = 0.25,
                            content_min_sim: float = 0.12) -> Dict[int, Tuple[int, float, str, str]]:
    """
    Returns: new_page -> (old_page, sim, method, ref_text)
    method: "heading" or "content"
    """
    by_heading = map_pages_by_heading(old_sents, new_sents, min_sim=heading_min_sim)
    by_content = map_pages_by_content(old_sents, new_sents, top_k=5, min_sim=content_min_sim)

    result: Dict[int, Tuple[int, float, str, str]] = {}
    all_pages = set(by_heading.keys()) | set(by_content.keys())
    for np in all_pages:
        if np in by_heading:
            op, sim, ref = by_heading[np]
            result[np] = (op, sim, "heading", ref)
        elif np in by_content:
            op, sim, ref = by_content[np]
            result[np] = (op, sim, "content", ref)
    return result


def map_pages_by_image(old_file, new_file,
                       old_pages: int, new_pages: int,
                       zoom: float = 0.35,
                       threshold: int = 25,
                       max_pages: int = 80,
                       crop_top: float = 0.0, crop_bottom: float = 0.0,
                       crop_left: float = 0.0, crop_right: float = 0.0,
                       seed_map: Optional[Dict[int, int]] = None,
                       window: int = 4) -> Dict[int, Tuple[int, float]]:
    """
    Returns: new_page -> (old_page, diff_ratio)
    """
    if not HAVE_PYMUPDF or not HAVE_PIL:
        return {}
    max_new = min(new_pages, int(max_pages))
    max_old = min(old_pages, int(max_pages))
    result: Dict[int, Tuple[int, float]] = {}
    old_cache: Dict[int, Image.Image] = {}

    for np in range(1, max_new + 1):
        n_img = render_pdf_page_pil(new_file, np, zoom=zoom)
        if not n_img:
            continue
        best_ratio, best_op = 1.0, None
        if seed_map and np in seed_map:
            center = seed_map[np]
            cand = range(max(1, center - window), min(max_old, center + window) + 1)
        else:
            cand = range(1, max_old + 1)
        for op in cand:
            if op not in old_cache:
                old_cache[op] = render_pdf_page_pil(old_file, op, zoom=zoom)
            o_img = old_cache.get(op)
            if not o_img:
                continue
            ratio = diff_ratio_images(
                o_img, n_img,
                threshold=threshold,
                crop_top=crop_top,
                crop_bottom=crop_bottom,
                crop_left=crop_left,
                crop_right=crop_right,
                block_size=block_size,
                block_ratio=block_ratio,
            )
            if ratio < best_ratio:
                best_ratio, best_op = ratio, op
        if best_op is not None:
            result[np] = (best_op, best_ratio)
    return result


def map_pages_sequential(old_file, new_file,
                         old_sents: List[SentenceRec], new_sents: List[SentenceRec],
                         old_pages: int, new_pages: int,
                         zoom: float = 0.35,
                         threshold: int = 25,
                         crop_top: float = 0.0, crop_bottom: float = 0.0,
                         crop_left: float = 0.0, crop_right: float = 0.0,
                         block_size: int = 0, block_ratio: float = 0.0,
                         max_ratio: float = 0.35,
                         window: int = 6) -> Dict[int, Tuple[int, float]]:
    """
    Sequential matching: for each new page, find best old page near expected location.
    Uses heading/content as a seed, then refines with image diff.
    """
    if not HAVE_PYMUPDF or not HAVE_PIL:
        return {}
    seed_map = map_pages_with_fallback(old_sents, new_sents, heading_min_sim=0.25, content_min_sim=0.12)
    seed_old = {k: v[0] for k, v in seed_map.items()}

    result: Dict[int, Tuple[int, float]] = {}
    current_old = 1
    max_new = min(new_pages, new_pages)
    for np in range(1, max_new + 1):
        if np in seed_old:
            center = seed_old[np]
        else:
            center = current_old
        start = max(1, center - window)
        end = min(old_pages, center + window)

        n_img = render_pdf_page_pil(new_file, np, zoom=zoom)
        if not n_img:
            continue
        best_ratio, best_op = 1.0, None
        for op in range(start, end + 1):
            o_img = render_pdf_page_pil(old_file, op, zoom=zoom)
            if not o_img:
                continue
            ratio = diff_ratio_images(
                o_img, n_img,
                threshold=threshold,
                crop_top=crop_top,
                crop_bottom=crop_bottom,
                crop_left=crop_left,
                crop_right=crop_right,
                block_size=block_size,
                block_ratio=block_ratio,
            )
            if ratio < best_ratio:
                best_ratio, best_op = ratio, op
        if best_op is not None and best_ratio <= max_ratio:
            result[np] = (best_op, best_ratio)
            current_old = best_op + 1
    return result


# -------------------------
# Diff + scoring
# -------------------------

def risk_flags(text: str, lang: str) -> Dict[str, bool]:
    t = text or ""
    number = bool(re.search(r"(?<![A-Za-z])[-+]?\d+(\.\d+)?%?", t))
    if lang == "en":
        unit = bool(re.search(r"\b(mm|cm|m|kg|g|ms|s|sec|rpm|nm|n·m|v|kv|a|ma|w|kw|mpa|pa|bar|°c|deg)\b", t.lower()))
        warning = bool(re.search(r"(WARNING|CAUTION|NOTE|DANGER)", t, flags=re.IGNORECASE))
        reference = bool(re.search(r"\b(Fig|Figure|Table|Section|Sec)\b", t, flags=re.IGNORECASE))
    else:
        unit = bool(re.search(r"(mm|cm|kg|ms|rpm|℃|度|MPa|Pa|bar|N·m|nm)", t))
        warning = bool(re.search(r"(警告|注意|禁止|必ず|危険|重要)", t))
        reference = bool(re.search(r"(図|表|節|項|章|参照)", t))
    return {"number": number, "unit": unit, "warning": warning, "reference": reference}

def classify_diff(sim: float, same_th: float, minor_th: float, major_th: float) -> str:
    if sim >= same_th:
        return "unchanged"
    if sim >= minor_th:
        return "minor_edit"
    if sim >= major_th:
        return "major_edit"
    return "added"

def diff_sentences(old_sents: List[SentenceRec], new_sents: List[SentenceRec],
                   same_th: float, minor_th: float, major_th: float) -> pd.DataFrame:
    if not old_sents and not new_sents:
        return pd.DataFrame()

    old_by_lang: Dict[str, List[SentenceRec]] = {}
    for s in old_sents:
        old_by_lang.setdefault(s.lang, []).append(s)

    inv_by_lang: Dict[str, Dict[str, List[int]]] = {}
    for lang, lst in old_by_lang.items():
        inv_by_lang[lang] = build_inverted_index([x.norm for x in lst], lang)

    matched_old = set()
    rows = []

    for ns in new_sents:
        lang = ns.lang
        old_list = old_by_lang.get(lang, [])

        if not old_list:
            rf = risk_flags(ns.text, lang)
            rows.append({
                "record": "new",
                "file_new": ns.file_name,
                "page_new": ns.page,
                "new_text": ns.text,
                "file_old": "",
                "page_old": "",
                "old_text": "",
                "similarity": 0.0,
                "diff_type": "added",
                **{f"risk_{k}": v for k, v in rf.items()},
            })
            continue

        inv = inv_by_lang[lang]
        cand_ids = candidate_indices(ns.norm, inv, lang, cap=500)
        if not cand_ids:
            step = max(1, len(old_list) // 400)
            cand_ids = list(range(0, len(old_list), step))[:400]

        best_i, best_sim = None, -1.0
        for i in cand_ids:
            sim = quick_similarity(ns.norm, old_list[i].norm)
            if sim > best_sim:
                best_sim, best_i = sim, i

        os_best = old_list[best_i] if best_i is not None else None
        dt = classify_diff(best_sim if best_sim >= 0 else 0.0, same_th, minor_th, major_th)
        rf = risk_flags(ns.text, lang)

        if dt != "added" and os_best is not None:
            oid = (os_best.file_name, os_best.page, os_best.norm[:80])
            matched_old.add(oid)

        rows.append({
            "record": "new",
            "file_new": ns.file_name,
            "page_new": ns.page,
            "new_text": ns.text,
            "file_old": os_best.file_name if os_best else "",
            "page_old": os_best.page if os_best else "",
            "old_text": os_best.text if os_best else "",
            "similarity": float(best_sim if best_sim >= 0 else 0.0),
            "diff_type": dt,
            **{f"risk_{k}": v for k, v in rf.items()},
        })

    # deletions
    for os_ in old_sents:
        oid = (os_.file_name, os_.page, os_.norm[:80])
        if oid in matched_old:
            continue
        rf = risk_flags(os_.text, os_.lang)
        rows.append({
            "record": "old_only",
            "file_new": "",
            "page_new": "",
            "new_text": "",
            "file_old": os_.file_name,
            "page_old": os_.page,
            "old_text": os_.text,
            "similarity": 0.0,
            "diff_type": "deleted",
            **{f"risk_{k}": v for k, v in rf.items()},
        })

    return pd.DataFrame(rows)

def apply_weights(detail_df: pd.DataFrame,
                  w_minor: float, w_major: float, w_add: float, w_del: float,
                  w_risk_number: float, w_risk_unit: float, w_risk_warning: float, w_risk_reference: float,
                  w_media_image: float,
                  media_old: MediaStats, media_new: MediaStats) -> Tuple[pd.DataFrame, Dict[str, float]]:
    if detail_df.empty:
        return detail_df, {"total_points": 0.0}

    pts = []
    for _, r in detail_df.iterrows():
        dt = r["diff_type"]
        p = 0.0
        if dt == "minor_edit":
            p += w_minor
        elif dt == "major_edit":
            p += w_major
        elif dt == "added":
            p += w_add
        elif dt == "deleted":
            p += w_del

        if bool(r.get("risk_number", False)):    p += w_risk_number
        if bool(r.get("risk_unit", False)):      p += w_risk_unit
        if bool(r.get("risk_warning", False)):   p += w_risk_warning
        if bool(r.get("risk_reference", False)): p += w_risk_reference

        pts.append(p)

    out = detail_df.copy()
    out["points"] = pts

    # Image delta (only meaningful when PyMuPDF is installed; otherwise counts are zeros)
    pages = set(media_old.pdf_images_by_page.keys()) | set(media_new.pdf_images_by_page.keys())
    changed_pages = 0
    for k in pages:
        if media_old.pdf_images_by_page.get(k, 0) != media_new.pdf_images_by_page.get(k, 0):
            changed_pages += 1
    img_delta_points = changed_pages * w_media_image

    text_points = float(out["points"].sum())
    total_points = text_points + img_delta_points

    totals = {
        "text_points": text_points,
        "image_delta_points": float(img_delta_points),
        "total_points": float(total_points),
    }
    return out, totals


# -------------------------
# Optional LLM labeling (classification only)
# -------------------------

def llm_label_changes(api_key: str, model: str, rows: pd.DataFrame) -> List[str]:
    """
    Classify each change into ONE label only.
    Requires: pip install openai
    """
    try:
        from openai import OpenAI
    except Exception as e:
        raise RuntimeError("openai SDK がありません。`pip install openai` を実行してください。") from e

    client = OpenAI(api_key=api_key)

    labels = ["typo_style", "spec_change", "procedure_change", "warning_safety", "reference_change", "other"]
    sys = (
        "You are a technical documentation estimator.\n"
        "Classify each change into ONE of these labels only:\n"
        f"{labels}\n"
        "Return ONLY the label, no extra text."
    )

    out = []
    for _, r in rows.iterrows():
        old_t = (r.get("old_text") or "")[:1200]
        new_t = (r.get("new_text") or "")[:1200]
        prompt = f"OLD:\n{old_t}\n\nNEW:\n{new_t}\n\nLabel:"
        resp = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": sys},
                {"role": "user", "content": prompt},
            ],
        )
        txt = (resp.output_text or "").strip().splitlines()[0].strip()
        if txt not in labels:
            txt = "other"
        out.append(txt)
    return out


def llm_assist_diff_types(api_key: str, model: str, rows: pd.DataFrame) -> List[str]:
    """
    Assist diff_type classification for borderline cases.
    Returns one of: unchanged, minor_edit, major_edit, added, deleted
    """
    try:
        from openai import OpenAI
    except Exception as e:
        raise RuntimeError("openai SDK がありません。`pip install openai` を実行してください。") from e

    client = OpenAI(api_key=api_key)

    labels = ["unchanged", "minor_edit", "major_edit", "added", "deleted"]
    sys = (
        "You are a technical document diff classifier.\n"
        "Classify each change into ONE of these labels only:\n"
        f"{labels}\n"
        "Rules:\n"
        "- If OLD is empty -> added\n"
        "- If NEW is empty -> deleted\n"
        "- If almost same -> unchanged\n"
        "- Small edit -> minor_edit\n"
        "- Large edit -> major_edit\n"
        "Return ONLY the label, no extra text."
    )

    out = []
    for _, r in rows.iterrows():
        old_t = (r.get("old_text") or "")[:1200]
        new_t = (r.get("new_text") or "")[:1200]
        prompt = f"OLD:\n{old_t}\n\nNEW:\n{new_t}\n\nLabel:"
        resp = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": sys},
                {"role": "user", "content": prompt},
            ],
        )
        txt = (resp.output_text or "").strip().splitlines()[0].strip()
        if txt not in labels:
            txt = "major_edit"
        out.append(txt)
    return out


# -------------------------
# Excel export
# -------------------------

def build_simple_view(detail_df: pd.DataFrame,
                      t_added: float, t_changed: float, t_deleted: float) -> pd.DataFrame:
    if detail_df is None or detail_df.empty:
        return pd.DataFrame()

    df = detail_df[detail_df["diff_type"].isin(["minor_edit", "major_edit", "added", "deleted"])].copy()
    if df.empty:
        return pd.DataFrame()

    kind_map = {
        "added": "追加",
        "deleted": "削除",
        "minor_edit": "変更",
        "major_edit": "変更",
    }
    time_map = {
        "added": float(t_added),
        "deleted": float(t_deleted),
        "minor_edit": float(t_changed),
        "major_edit": float(t_changed),
    }

    df["区分"] = df["diff_type"].map(kind_map).fillna("")
    df["時間(分)"] = df["diff_type"].map(time_map).fillna(0.0)
    df["ポイント"] = df.get("points", 0.0)
    df["新文"] = df.get("new_text", "").astype(str).str.slice(0, 400)
    df["旧文"] = df.get("old_text", "").astype(str).str.slice(0, 400)
    df["新ファイル"] = df.get("file_new", "")
    df["新ページ"] = df.get("page_new", "")
    df["旧ファイル"] = df.get("file_old", "")
    df["旧ページ"] = df.get("page_old", "")

    cols = ["区分", "新ファイル", "新ページ", "新文", "旧ファイル", "旧ページ", "旧文", "ポイント", "時間(分)"]
    return df[cols]


def to_excel_bytes(summary: Dict[str, float], detail_df: pd.DataFrame,
                   weights: Dict[str, float], simple_df: Optional[pd.DataFrame] = None) -> bytes:
    wb = Workbook()
    ws0 = wb.active
    ws0.title = "Summary"

    ws0["A1"] = "Manual Diff Estimate"
    ws0["A1"].font = Font(bold=True, size=14)

    ws0["A3"] = "Weights"
    ws0["A3"].font = Font(bold=True)

    r = 4
    for k, v in weights.items():
        ws0[f"A{r}"] = k
        ws0[f"B{r}"] = float(v) if isinstance(v, (int, float)) else str(v)
        r += 1

    r += 1
    ws0[f"A{r}"] = "Totals"
    ws0[f"A{r}"].font = Font(bold=True)
    r += 1
    for k, v in summary.items():
        ws0[f"A{r}"] = k
        ws0[f"B{r}"] = float(v)
        r += 1

    if simple_df is not None:
        ws_simple = wb.create_sheet("Simple")
        if simple_df.empty:
            ws_simple["A1"] = "No simple rows."
        else:
            sdf = simple_df.copy()
            for col in ["旧文", "新文"]:
                if col in sdf.columns:
                    sdf[col] = sdf[col].astype(str).str.slice(0, 2000)

            for row in dataframe_to_rows(sdf, index=False, header=True):
                ws_simple.append(row)

            for cell in ws_simple[1]:
                cell.font = Font(bold=True)
                cell.alignment = Alignment(wrap_text=True, vertical="top")

            for c in range(1, min(20, sdf.shape[1] + 1)):
                ws_simple.column_dimensions[chr(64 + c)].width = 22
            ws_simple.column_dimensions["D"].width = 60
            ws_simple.column_dimensions["G"].width = 60

    ws1 = wb.create_sheet("Detail")
    if detail_df is None or detail_df.empty:
        ws1["A1"] = "No detail rows."
    else:
        df = detail_df.copy()
        for col in ["old_text", "new_text"]:
            if col in df.columns:
                df[col] = df[col].astype(str).str.slice(0, 2000)

        for row in dataframe_to_rows(df, index=False, header=True):
            ws1.append(row)

        for cell in ws1[1]:
            cell.font = Font(bold=True)
            cell.alignment = Alignment(wrap_text=True, vertical="top")

        try:
            last_col = min(26, df.shape[1])
            ref = f"A1:{chr(64+last_col)}{df.shape[0]+1}"
            tab = Table(displayName="DetailTable", ref=ref)
            style = TableStyleInfo(name="TableStyleMedium9", showRowStripes=True)
            tab.tableStyleInfo = style
            ws1.add_table(tab)
        except Exception:
            pass

        # widths
        for c in range(1, min(30, df.shape[1] + 1)):
            ws1.column_dimensions[chr(64 + c)].width = 22
        ws1.column_dimensions["D"].width = 60
        ws1.column_dimensions["G"].width = 60

    bio = io.BytesIO()
    wb.save(bio)
    return bio.getvalue()


# -------------------------
# Streamlit UI
# -------------------------

st.set_page_config(page_title="Manual Diff Estimator", layout="wide")
st.title("📄 Manual Diff Estimator（PDF only）")
page_mode_caption = st.empty()

# Global defaults (safe even if sidebar skips)
same_th, minor_th, major_th = 0.92, 0.75, 0.50
w_minor, w_major, w_add, w_del = 2.0, 4.0, 5.0, 3.0
w_risk_number, w_risk_unit, w_risk_warning, w_risk_reference = 2.0, 2.0, 3.0, 1.0
w_media_image = 5.0
t_added, t_changed, t_deleted = 1.0, 1.0, 0.6
use_llm = False
use_llm_assist = False
api_key = ""
model = "gpt-4o-mini"
max_llm = 200
sim_band = (0.45, 0.85)
max_llm_assist = 200

with st.sidebar:
    st.header("⚙️ 設定")
    st.caption("必要な設定だけ展開して使うシンプル表示にしました。")

    mode_options = {
        "file_compare": "ファイルを比較",
        "estimate": "見積り(工事中)",
    }
    mode = st.radio(
        "機能モード",
        options=list(mode_options.keys()),
        format_func=lambda k: mode_options[k],
        index=0,
    )

    with st.expander("基本設定", expanded=False):
        st.subheader("PDF抽出エンジン")
        if HAVE_PYMUPDF:
            st.success("PyMuPDF（fitz）: 利用可能（推奨）")
        elif HAVE_PDFPLUMBER:
            st.warning("PyMuPDFなし → pdfplumberで動作（画像差分は0になります）")
        else:
            st.error("PDF抽出ライブラリなし（pymupdf または pdfplumber が必要）")

        st.subheader("比較モード")
        mode_options = {
            "diff_focus": "変更箇所起点（検証→旧版を探索）",
            "full_compare": "全文比較（準備中）",
        }
        compare_mode = st.radio(
            "モード選択",
            options=list(mode_options.keys()),
            format_func=lambda k: mode_options[k],
            index=0,
        )
        if compare_mode == "diff_focus":
            st.caption("検証ファイルの該当文を旧版で探して比較し、見積もります。")
        else:
            st.caption("将来追加予定のモードです。現在は上のモードと同じ挙動です。")

        lang_choice = st.selectbox("言語（Auto推奨）", ["auto", "日本語", "英語", "中国語", "韓国語"], index=0)
        lang_map = {
            "auto": "auto",
            "日本語": "ja",
            "英語": "en",
            "中国語": "zh",
            "韓国語": "ko",
        }
        lang_mode = lang_map.get(lang_choice, "auto")

    # Defaults (used when sections are hidden or in file_compare mode)
    same_th, minor_th, major_th = 0.92, 0.75, 0.50
    w_minor, w_major, w_add, w_del = 2.0, 4.0, 5.0, 3.0
    w_risk_number, w_risk_unit, w_risk_warning, w_risk_reference = 2.0, 2.0, 3.0, 1.0
    w_media_image = 5.0
    t_added, t_changed, t_deleted = 1.0, 1.0, 0.6
    use_llm = False
    use_llm_assist = False
    api_key = ""
    model = "gpt-4o-mini"
    max_llm = 200
    sim_band = (0.45, 0.85)
    max_llm_assist = 200

    if mode == "file_compare":
        # File compare: keep parameters minimal (auto-tuned defaults)
        st.caption("※「ファイルを比較」は設定パラメータを最小化しました（自動でページ対応→左右比較＋差分強調）。")
        detect_level = st.slider("検出精度（0-10）", 0, 10, 5, 1, help="0=控えめ（枠が少なめ） / 10=積極的（枠が多め）")
        map_zoom = 0.35
        map_threshold = 25
        map_max_ratio = 0.45
        diff_zoom = 1.2
        diff_threshold = 25
        diff_alpha = 0.35
        diff_hatch = False
        map_window = 6
        crop_top, crop_bottom = 0.06, 0.06
        crop_left, crop_right = 0.02, 0.02
        hatch_spacing, hatch_line = 10, 2
        solid_overlay = False
        dilate_size = 3
        outline_only = True
        block_size, block_ratio = 24, 0.15
        text_diff_enable = True
        # Detection tuning (0-10). Keep current behavior at 5.
        # text_sim_th: higher -> more lines considered "changed"
        text_sim_th = min(0.995, max(0.80, 0.90 + (float(detect_level) / 10.0) * 0.10))      # 0.90..0.995 (5->0.95)
        # contain_th: higher -> containment treated as same only when almost identical
        text_contain_th = min(0.995, max(0.80, 0.88 + (float(detect_level) / 10.0) * 0.20))  # 0.88..0.995 (5->0.98)
        # Figure/image matching strictness (lower -> more changes detected)
        img_hash_hamming = int(max(2, min(14, round(12 - 0.8 * float(detect_level)))))       # (5->8)
        # Page-level text-change threshold (lower -> more pages flagged)
        # page_text_change_th: higher -> more pages flagged as changed.
        # Previously this was decreasing with detect_level (inverted), which made
        # higher detect_level *reduce* page detections. Fix: increase with detect_level.
        page_text_change_th = float(0.99 + (float(detect_level) / 10.0) * 0.009)             # 0.99..0.999 (5->~0.9945)
        text_min_len = 6
        text_outline, text_outline_width = True, 3
        ignore_same_text = True
    else:
        with st.expander("時間設定（簡易）", expanded=False):
            st.caption("※作業時間は追加/変更/削除の係数で計算します。")
            t_added = st.number_input("追加（分/文）", 0.0, 120.0, 1.0, 0.1)
            t_changed = st.number_input("変更（分/文）", 0.0, 120.0, 1.0, 0.1)
            t_deleted = st.number_input("削除（分/文）", 0.0, 120.0, 0.6, 0.1)

        with st.expander("スコア設定（重み）", expanded=False):
            st.caption("※ここで設定する値は「重み（係数）」です。")
            show_thresholds = st.checkbox("差分判定しきい値を表示", value=True)
            if show_thresholds:
                same_th = st.slider("unchanged（同一扱い）", 0.80, 0.99, 0.92, 0.01)
                minor_th = st.slider("minor_edit（軽微変更）", 0.50, 0.95, 0.75, 0.01)
                major_th = st.slider("major_edit（大幅変更）", 0.20, 0.90, 0.50, 0.01)
                if not (same_th >= minor_th >= major_th):
                    st.warning("しきい値は unchanged >= minor >= major になるように調整してください。")
            else:
                same_th, minor_th, major_th = 0.92, 0.75, 0.50

            show_weights = st.checkbox("重み（係数）を表示", value=True)
            if show_weights:
                colw1, colw2 = st.columns(2)
                with colw1:
                    w_minor = st.number_input("軽微変更", 0.0, 50.0, 2.0, 0.5)
                    w_add = st.number_input("追加", 0.0, 50.0, 5.0, 0.5)
                    w_risk_number = st.number_input("数値あり（加点）", 0.0, 50.0, 2.0, 0.5)
                    w_risk_warning = st.number_input("警告/注意語（加点）", 0.0, 50.0, 3.0, 0.5)
                with colw2:
                    w_major = st.number_input("大幅変更", 0.0, 50.0, 4.0, 0.5)
                    w_del = st.number_input("削除", 0.0, 50.0, 3.0, 0.5)
                    w_risk_unit = st.number_input("単位あり（加点）", 0.0, 50.0, 2.0, 0.5)
                    w_risk_reference = st.number_input("参照語（図/表/節など）（加点）", 0.0, 50.0, 1.0, 0.5)

                # Image delta points (only meaningful with PyMuPDF)
                w_media_image = st.number_input("図/画像差分（ページ単位・PyMuPDF時のみ）", 0.0, 200.0, 5.0, 1.0)
            else:
                w_minor, w_major, w_add, w_del = 2.0, 4.0, 5.0, 3.0
                w_risk_number, w_risk_unit, w_risk_warning, w_risk_reference = 2.0, 2.0, 3.0, 1.0
                w_media_image = 5.0

        with st.expander("LLM設定（任意）", expanded=False):
            use_llm = st.checkbox("差分のラベル分類にLLMを使う", value=False)
            api_key = st.text_input("OpenAI API Key", type="password", help="サイドバー入力のみ（保存しません）。")
            model = st.text_input("Model", value="gpt-4o-mini")
            max_llm = st.number_input("LLM分類 上限行数", 10, 2000, 200, 10)

            st.subheader("LLM補助（差分判定）")
            use_llm_assist = st.checkbox("類似度が微妙な行だけLLMで再判定", value=False)
            sim_band = st.slider("対象の類似度範囲", 0.0, 1.0, (0.45, 0.85), 0.01)
            max_llm_assist = st.number_input("LLM補助 上限行数", 10, 2000, 200, 10)

    st.markdown("---")
    st.caption("※PDFのみ。LLMは分類のみ（見積り根拠作り用）。")

mode_descriptions = {
    "file_compare": (
        "ファイルを比較: 旧PDFと新PDFを1つずつ比較し、対応ページを推定して差分箇所を左右表示します。  \n"
        "文字差分と図/画像差分を赤枠で確認し、比較結果PDFも出力できます。"
    ),
    "estimate": (
        "見積り(工事中): 旧版（完成版PDF）と変更PDF群を入れて、文単位差分×重み付けで見積りポイントを算出します。  \n"
        "追加・変更・削除の件数や想定時間を一覧化し、Excelで出力できます。"
    ),
}
page_mode_caption.caption(mode_descriptions.get(mode, ""))


left, right = st.columns(2)
if mode == "file_compare":
    with left:
        old_file_cmp = st.file_uploader("旧ファイル（PDF 1つ）", type=["pdf"], accept_multiple_files=False)
    with right:
        new_file_cmp = st.file_uploader("新ファイル（PDF 1つ）", type=["pdf"], accept_multiple_files=False)
    # Track file changes to avoid stale display
    cmp_key = (
        (getattr(old_file_cmp, "name", ""), getattr(old_file_cmp, "size", 0)),
        (getattr(new_file_cmp, "name", ""), getattr(new_file_cmp, "size", 0)),
    )
    if st.session_state.get("compare_key") != cmp_key:
        st.session_state["compare_key"] = cmp_key
        st.session_state["compare_ready"] = False
else:
    with left:
        old_file = st.file_uploader("旧版（完成版）PDF（1つ）", type=["pdf"], accept_multiple_files=False)
    with right:
        new_files = st.file_uploader("変更PDF群（複数可）", type=["pdf"], accept_multiple_files=True)

run = st.button("🚀 実行", type="primary", width="stretch")

do_compare = (
    mode == "file_compare"
    and st.session_state.get("compare_ready", False)
    and old_file_cmp is not None
    and new_file_cmp is not None
)

if run or do_compare:
    if mode == "file_compare":
        if old_file_cmp is None or new_file_cmp is None:
            st.error("旧ファイルと新ファイルをそれぞれ1つずつアップロードしてください。")
            st.stop()
        st.session_state["compare_ready"] = True
    else:
        if old_file is None or not new_files:
            st.error("旧版PDF（1つ）と変更PDF（1つ以上）をアップロードしてください。")
            st.stop()

    if not (HAVE_PYMUPDF or HAVE_PDFPLUMBER):
        st.error("PDF抽出ライブラリがありません。次のどちらかをインストールしてください：\n- pip install pymupdf\n- pip install pdfplumber")
        st.stop()

    if mode == "file_compare":
        try:
            old_sents, media_old, engine_old = extract_pdf_sentences(old_file_cmp, "old", lang_mode, file_tag=0)
            new_sents, media_new, engine_new = extract_pdf_sentences(new_file_cmp, "new", lang_mode, file_tag=0)
        except Exception as e:
            st.exception(e)
            st.stop()

        if not old_sents or not new_sents:
            st.error("PDFからテキストが抽出できませんでした。PDFが画像のみ（スキャン）だとテキストが取れません。")
            st.stop()

        st.info(
            f"抽出結果：旧 {len(old_sents):,} 文 / 新 {len(new_sents):,} 文"
            f"（engine: old={engine_old}, new={engine_new}）"
        )
    else:
        # Extract OLD
        try:
            old_sents, media_old, engine_old = extract_pdf_sentences(old_file, "old", lang_mode, file_tag=0)
        except Exception as e:
            st.exception(e)
            st.stop()

        # Extract NEW (merge multiple PDFs with namespaced page keys)
        new_sents_all: List[SentenceRec] = []
        media_new = MediaStats(pdf_images_by_page={})
        engines_used = set()

        try:
            for nf in new_files:
                file_tag = int(hashlib.md5(nf.name.encode("utf-8")).hexdigest()[:8], 16)
                sents, ms, eng = extract_pdf_sentences(nf, "new", lang_mode, file_tag=file_tag)
                engines_used.add(eng)
                new_sents_all.extend(sents)
                media_new.pdf_images_by_page.update(ms.pdf_images_by_page)
        except Exception as e:
            st.exception(e)
            st.stop()

        if not new_sents_all:
            st.error("変更PDFからテキストが抽出できませんでした。PDFが画像のみ（スキャン）だとテキストが取れません。")
            st.stop()

        st.info(f"抽出結果：旧版 {len(old_sents):,} 文 / 変更 {len(new_sents_all):,} 文（engine: old={engine_old}, new={','.join(sorted(engines_used))}）")

    # Diff
    with st.spinner("差分を計算中..."):
        if mode == "file_compare":
            detail_df = diff_sentences(
                old_sents=old_sents,
                new_sents=new_sents,
                same_th=float(same_th),
                minor_th=float(minor_th),
                major_th=float(major_th),
            )
        else:
            if compare_mode == "diff_focus":
                old_sents, new_sents_all, target_info = narrow_by_verification_heading(
                    old_sents=old_sents,
                    new_sents=new_sents_all,
                    page_window=2,
                    max_scan=80,
                    min_sim=0.2,
                )
                if target_info:
                    st.info("ターゲット絞り込み:\n" + "\n".join(target_info))
            detail_df = diff_sentences(
                old_sents=old_sents,
                new_sents=new_sents_all,
                same_th=float(same_th),
                minor_th=float(minor_th),
                major_th=float(major_th),
            )

    if detail_df.empty:
        st.warning("差分が作成できませんでした。")
        st.stop()

    if mode != "file_compare" and compare_mode == "diff_focus":
        detail_df = detail_df[detail_df["record"] == "new"].copy()

    detail_df["diff_type_rule"] = detail_df["diff_type"]

    # Optional LLM assist for borderline similarity rows
    if mode != "file_compare" and use_llm_assist and api_key:
        low, high = float(sim_band[0]), float(sim_band[1])
        target = detail_df[
            (detail_df["record"] == "new")
            & (detail_df["similarity"] >= low)
            & (detail_df["similarity"] <= high)
        ].copy()
        target = target.head(int(max_llm_assist))
        if not target.empty:
            with st.spinner("LLMで差分タイプを補助判定中..."):
                try:
                    labels = llm_assist_diff_types(api_key=api_key, model=model, rows=target)
                    detail_df["diff_type_llm"] = ""
                    detail_df.loc[target.index, "diff_type_llm"] = labels
                    detail_df.loc[target.index, "diff_type"] = labels
                except Exception as e:
                    st.warning("LLM補助判定でエラー。ルール判定で続行します。")
                    st.exception(e)
    elif mode != "file_compare" and use_llm_assist and not api_key:
        st.warning("LLM補助がONですが APIキー未入力のため、LLM補助はスキップします。")

    # Apply weights
    detail_scored, totals = apply_weights(
        detail_df=detail_df,
        w_minor=float(w_minor),
        w_major=float(w_major),
        w_add=float(w_add),
        w_del=float(w_del),
        w_risk_number=float(w_risk_number),
        w_risk_unit=float(w_risk_unit),
        w_risk_warning=float(w_risk_warning),
        w_risk_reference=float(w_risk_reference),
        w_media_image=float(w_media_image),
        media_old=media_old,
        media_new=media_new,
    )

    if mode == "file_compare":
        # --- File compare view (no estimation changes) ---
        old_pages = get_pdf_page_count(old_file_cmp)
        new_pages = get_pdf_page_count(new_file_cmp)
        st.subheader("🖼️ ページ画像比較（差分ハイライト）")
        if not HAVE_PYMUPDF:
            st.warning("画像比較はPyMuPDFが必要です。`pip install pymupdf` を実行してください。")
        elif not HAVE_PIL:
            st.warning("差分ハイライト表示には Pillow が必要です。`pip install pillow` を実行してください。")
        else:
            # --- Content-based page mapping (old -> new) ---
            with st.spinner("ページ対応を推定中（内容ベース）..."):
                page_map_old_to_new, cand_by_old, unmatched_old, unmatched_new = map_pages_by_fulltext_bipartite(
                    old_sents=old_sents,
                    new_sents=new_sents,
                    max_chars=2600,
                )

            # If strict fulltext bipartite mapping fails, try fallbacks before bailing out.
            if not page_map_old_to_new:
                st.info("内容ベースでのマッチングが空です。見出し/要約/画像ベースでフォールバックを試みます...")

                # 1) Try heading/content fallback (new_page -> old_page)
                try:
                    fallback_new_to_old = map_pages_with_fallback(old_sents, new_sents, heading_min_sim=0.20, content_min_sim=0.10)
                except Exception:
                    fallback_new_to_old = {}

                if fallback_new_to_old:
                    page_map_old_to_new = {}
                    for np, (op, sim, method, _ref) in fallback_new_to_old.items():
                        try:
                            page_map_old_to_new[int(op)] = (int(np), float(sim), method)
                        except Exception:
                            continue
                    st.info(f"見出し/要約ベースで {len(page_map_old_to_new)} 件の対応を推定しました。")

                else:
                    # 2) Try relaxed fulltext fingerprints (shorten max_chars)
                    try:
                        alt_map, alt_cand, alt_un_old, alt_un_new = map_pages_by_fulltext_bipartite(
                            old_sents=old_sents,
                            new_sents=new_sents,
                            max_chars=800,
                        )
                    except Exception:
                        alt_map, alt_cand, alt_un_old, alt_un_new = {}, {}, [], []

                    if alt_map:
                        page_map_old_to_new = alt_map
                        cand_by_old = alt_cand
                        unmatched_old = alt_un_old
                        unmatched_new = alt_un_new
                        st.info(f"短いページ署名で {len(page_map_old_to_new)} 件の対応を推定しました。")

                    else:
                        # 3) If image libs available, try sequential/image-based mapping
                        if HAVE_PYMUPDF and HAVE_PIL:
                            try:
                                seq_map = map_pages_sequential(
                                    old_file_cmp, new_file_cmp,
                                    old_sents, new_sents,
                                    old_pages, new_pages,
                                )
                            except Exception:
                                seq_map = {}

                            if seq_map:
                                # seq_map: new_page -> (old_page, ratio)
                                page_map_old_to_new = {}
                                for np, (op, ratio) in seq_map.items():
                                    try:
                                        # convert image-diff ratio to a pseudo-similarity (1 - ratio)
                                        sim = max(0.0, 1.0 - float(ratio))
                                        page_map_old_to_new[int(op)] = (int(np), float(sim), "sequential")
                                    except Exception:
                                        continue
                                st.info(f"画像/逐次マッチングで {len(page_map_old_to_new)} 件の対応を推定しました。")

                # Final check: if still empty, warn and stop (preserve original behavior)
                if not page_map_old_to_new:
                    st.warning("内容ベースで対応ページが見つかりませんでした（テキスト抽出結果が薄い可能性があります）。")
                    st.info(f"旧ページ数: {old_pages} / 新ページ数: {new_pages}")
                    st.stop()

            st.caption(
                f"ページ対応: {len(page_map_old_to_new)}/{old_pages}（旧→新）"
                f" / 未対応: 旧{len(unmatched_old)}・新{len(unmatched_new)}"
            )

            # Build diff ratios (thumbnail) for quick ranking
            thumb_zoom = 0.35
            _old_thumb_cache: Dict[int, Image.Image] = {}
            _new_thumb_cache: Dict[int, Image.Image] = {}
            old_compact_by_page = build_page_compact_text_map(old_sents, max_chars=6000)
            new_compact_by_page = build_page_compact_text_map(new_sents, max_chars=6000)

            def _thumb_old(p: int) -> Optional["Image.Image"]:
                if p in _old_thumb_cache:
                    return _old_thumb_cache[p]
                img = render_pdf_page_pil(old_file_cmp, p, zoom=float(thumb_zoom))
                if img:
                    _old_thumb_cache[p] = img
                return img

            def _thumb_new(p: int) -> Optional["Image.Image"]:
                if p in _new_thumb_cache:
                    return _new_thumb_cache[p]
                img = render_pdf_page_pil(new_file_cmp, p, zoom=float(thumb_zoom))
                if img:
                    _new_thumb_cache[p] = img
                return img

            diff_rows: List[Tuple[int, int, float, float]] = []  # (old, new, sim(map), diff_ratio(image))
            diff_ratio_by_old: Dict[int, float] = {}
            text_sim_by_old: Dict[int, float] = {}
            text_changed_by_old: Dict[int, bool] = {}
            for op, (np, sim, _method) in sorted(page_map_old_to_new.items()):
                # Text-based page diff (high recall)
                ot = old_compact_by_page.get(op, "")
                nt = new_compact_by_page.get(np, "")
                if ot and nt:
                    ts = quick_similarity(ot, nt)
                    text_sim_by_old[op] = float(ts)
                    # Exact difference is strong signal; similarity threshold catches small edits
                    min_len = min(len(ot), len(nt))
                    changed = (ot != nt and min_len >= 80) or (min_len >= 120 and ts < float(page_text_change_th))
                    text_changed_by_old[op] = bool(changed)
                else:
                    text_changed_by_old[op] = False

                o = _thumb_old(op)
                n = _thumb_new(np)
                if not o or not n:
                    continue
                _, r = make_diff_overlay(
                    o,
                    n,
                    threshold=int(diff_threshold),
                    alpha=float(diff_alpha),
                    hatch=bool(diff_hatch) and not bool(solid_overlay),
                    spacing=int(hatch_spacing),
                    line_width=int(hatch_line),
                    dilate=int(dilate_size),
                    block_size=int(block_size),
                    block_ratio=float(block_ratio),
                    crop_top=float(crop_top),
                    crop_bottom=float(crop_bottom),
                    crop_left=float(crop_left),
                    crop_right=float(crop_right),
                )
                rr = float(r)
                diff_ratio_by_old[op] = rr
                diff_rows.append((op, np, float(sim), rr))

            # Decide "diff pages" by (text OR image) to avoid misses
            image_hits = {op for op, r in diff_ratio_by_old.items() if float(r) > 0.0005}
            text_hits = {op for op, ch in text_changed_by_old.items() if ch}
            diff_old_pages = sorted(image_hits | text_hits)
            candidate_old_pages = diff_old_pages if diff_old_pages else sorted(page_map_old_to_new.keys())

            # Optional text-level diff summary inside matched pages (collapsed)
            with st.expander("🧾 行単位の差分（対応ページ内）", expanded=False):
                big_section_title("🧾 行単位の差分（対応ページ内）")
                mapped_old_pages = set(page_map_old_to_new.keys())
                mapped_new_pages = {v[0] for v in page_map_old_to_new.values()}
                old_subset = [s for s in old_sents if s.page in mapped_old_pages]
                new_subset = [s for s in new_sents if s.page in mapped_new_pages]
                if old_subset and new_subset:
                    detail_map = diff_sentences(
                        old_sents=old_subset,
                        new_sents=new_subset,
                        same_th=float(same_th),
                        minor_th=float(minor_th),
                        major_th=float(major_th),
                    )
                    detail_map = detail_map[detail_map["diff_type"] != "unchanged"].copy()
                    detail_map = normalize_page_columns(detail_map, ["page_new", "page_old"])
                    st.dataframe(detail_map.head(500), width="stretch", height=360)
                else:
                    st.info("対応ページ内のテキストが見つかりませんでした。")

            # Show ALL diff pages side-by-side (human-friendly)
            with st.expander("🆚 差分があるページ（左右に新旧を全件表示）", expanded=True):
                big_section_title("🆚 差分があるページ（左右に新旧を全件表示）")
                # Server-side save location (browser download location can't be controlled)
                save_dir = st.text_input(
                    "PDF保存先フォルダ（PC側）",
                    value=default_download_dir(),
                    help="ここで指定したフォルダにPDFを保存します（デフォルト: Downloads）。",
                    key="export_pdf_save_dir",
                )
                save_local = st.checkbox(
                    "PDFをPCに保存する（デフォルト: Downloads）",
                    value=True,
                    key="export_pdf_save_local",
                )
                export_pdf = st.button("📄 表示結果をPDFで出力（ダウンロード用）", key="export_diff_pdf")
                pdf_pairs: List[Tuple[str, Image.Image, Image.Image]] = []
                diff_targets = diff_old_pages
                if not diff_targets:
                    st.info("差分があると判定されたページは見つかりませんでした。")
                else:
                    for op in diff_targets:
                        np, sim, _method = page_map_old_to_new.get(op, (None, 0.0, ""))
                        if np is None:
                            continue
                        r_est = float(diff_ratio_by_old.get(op, 0.0))
                        t_sim = float(text_sim_by_old.get(op, 0.0))
                        t_flag = bool(text_changed_by_old.get(op, False))
                        badge = "（テキスト差分あり）" if t_flag else ""
                        st.markdown(f"**旧p{op} → 新p{np} {badge} / 画像差分 {r_est*100:.2f}% / テキストsim={t_sim:.3f} / 対応sim={float(sim):.2f}**")

                        old_img = render_pdf_page_pil(old_file_cmp, op, zoom=float(diff_zoom))
                        new_img = render_pdf_page_pil(new_file_cmp, np, zoom=float(diff_zoom))
                        if not old_img or not new_img:
                            st.info("該当ページの画像が取得できませんでした。")
                            continue

                        ignore_boxes: List[Tuple[float, float, float, float]] = []
                        if text_diff_enable and ignore_same_text:
                            old_blocks = extract_page_blocks(old_file_cmp, op, lang_mode, zoom=float(diff_zoom))
                            new_blocks = extract_page_blocks(new_file_cmp, np, lang_mode, zoom=float(diff_zoom))
                            _, same_blocks = split_text_blocks(
                                old_blocks,
                                new_blocks,
                                sim_th=float(text_sim_th),
                                contain_th=float(text_contain_th),
                                min_len=int(text_min_len),
                            )
                            ignore_boxes = [b.get("bbox") for b in same_blocks if b.get("bbox")]

                        # Text-only overlay (boxes) + image-object overlay (rects) for "pure diffs"
                        changed_blocks: List[Dict[str, object]] = []   # text changed/added (new side)
                        deleted_blocks: List[Dict[str, object]] = []   # text deleted (old side)
                        if text_diff_enable:
                            # derive changed blocks by filtering out same blocks
                            old_blocks2 = extract_page_blocks(old_file_cmp, op, lang_mode, zoom=float(diff_zoom))
                            new_blocks2 = extract_page_blocks(new_file_cmp, np, lang_mode, zoom=float(diff_zoom))
                            changed_blocks, _same2 = split_text_blocks(
                                old_blocks2,
                                new_blocks2,
                                sim_th=float(text_sim_th),
                                contain_th=float(text_contain_th),
                                min_len=int(text_min_len),
                            )
                            # derive deleted blocks: blocks that exist in old but not in new
                            deleted_blocks, _same_old2 = split_text_blocks(
                                new_blocks2,
                                old_blocks2,
                                sim_th=float(text_sim_th),
                                contain_th=float(text_contain_th),
                                min_len=int(text_min_len),
                            )

                        new_marked = draw_blocks_overlay(
                            new_img,
                            changed_blocks,
                            alpha=float(diff_alpha),
                            outline=bool(text_outline),
                            width=int(text_outline_width),
                        ) if changed_blocks else new_img

                        # If page is flagged as text-changed but no text blocks were detected,
                        # fallback to box-only diff regions (avoid pixel overlay).
                        if t_flag and text_diff_enable and not changed_blocks:
                            fb = diff_component_bboxes(
                                old_img,
                                new_img,
                                threshold=int(diff_threshold),
                                crop_top=float(crop_top),
                                crop_bottom=float(crop_bottom),
                                crop_left=float(crop_left),
                                crop_right=float(crop_right),
                                block_size=int(block_size),
                                block_ratio=float(block_ratio),
                                dilate=int(dilate_size),
                                ignore_bboxes=ignore_boxes,
                                min_cells=2,
                            )
                            if fb:
                                new_marked = draw_rects_overlay(new_marked, fb, color=(255, 0, 0, 240), width=3)

                        # Image object diff (embedded raster images)
                        old_imgs = extract_page_image_items(old_file_cmp, op, zoom=float(diff_zoom))
                        new_imgs = extract_page_image_items(new_file_cmp, np, zoom=float(diff_zoom))
                        matches, removed_idx, added_idx = match_page_images(old_imgs, new_imgs, max_hamming=int(img_hash_hamming))

                        # Treat matched-but-different as "changed" if hash distance > 0
                        changed_old_rects: List[Tuple[float, float, float, float]] = []
                        changed_new_rects: List[Tuple[float, float, float, float]] = []
                        for oi, nj, d in matches:
                            if d > 0:
                                changed_old_rects.extend(list(old_imgs[oi].get("rects") or []))
                                changed_new_rects.extend(list(new_imgs[nj].get("rects") or []))

                        removed_old_rects: List[Tuple[float, float, float, float]] = []
                        for oi in removed_idx:
                            removed_old_rects.extend(list(old_imgs[oi].get("rects") or []))
                        added_new_rects: List[Tuple[float, float, float, float]] = []
                        for nj in added_idx:
                            added_new_rects.extend(list(new_imgs[nj].get("rects") or []))

                        old_marked = old_img
                        # Mark deleted text (old side) with red boxes as requested
                        if deleted_blocks:
                            old_marked = draw_blocks_overlay(
                                old_marked,
                                deleted_blocks,
                                alpha=float(diff_alpha),
                                outline=True,
                                width=max(2, int(text_outline_width)),
                            )
                        if removed_old_rects:
                            old_marked = draw_rects_overlay(old_marked, removed_old_rects, color=(255, 0, 0, 240), width=3)
                        if changed_old_rects:
                            old_marked = draw_rects_overlay(old_marked, changed_old_rects, color=(255, 0, 0, 240), width=3)

                        if added_new_rects:
                            new_marked = draw_rects_overlay(new_marked, added_new_rects, color=(255, 0, 0, 240), width=3)
                        if changed_new_rects:
                            new_marked = draw_rects_overlay(new_marked, changed_new_rects, color=(255, 0, 0, 240), width=3)

                        # Small summary so it's obvious what changed
                        text_addchg_n = len(changed_blocks) if text_diff_enable else 0
                        text_del_n = len(deleted_blocks) if text_diff_enable else 0
                        img_add_n = len(added_idx)
                        img_del_n = len(removed_idx)
                        img_chg_n = sum(1 for _, _, d in matches if d > 0)
                        st.caption(
                            f"差分内訳: 文字(新側=枠){text_addchg_n} / 文字(旧側削除=枠){text_del_n} / "
                            f"図(追加){img_add_n} 図(削除){img_del_n} 図(差し替え){img_chg_n}"
                        )

                        c1, c2 = st.columns(2)
                        with c1:
                            st.caption(f"旧ファイル p{op}")
                            st.image(old_marked, width="stretch")
                        with c2:
                            st.caption(f"新ファイル p{np}")
                            st.image(new_marked, width="stretch")

                        if export_pdf:
                            # PDF header must be ASCII-safe to avoid garbling on environments without Japanese fonts.
                            badge_ascii = "TEXT" if t_flag else ""
                            pdf_pairs.append(
                                (
                                    f"old p{op} -> new p{np} {badge_ascii} | img {r_est*100:.2f}% | textSim {t_sim:.3f} | mapSim {float(sim):.2f}",
                                    old_marked,
                                    new_marked,
                                )
                            )

                        with st.expander("詳細（差分のみ / テキスト差分）", expanded=False):
                            diff_only = make_diff_only(
                                old_img,
                                new_img,
                                threshold=int(diff_threshold),
                                dilate=int(dilate_size),
                                block_size=int(block_size),
                                block_ratio=float(block_ratio),
                                crop_top=float(crop_top),
                                crop_bottom=float(crop_bottom),
                                crop_left=float(crop_left),
                                crop_right=float(crop_right),
                                outline=bool(outline_only),
                                ignore_bboxes=ignore_boxes,
                            )
                            tab1, tab2 = st.tabs(["差分のみ（赤）", "テキスト差分（新側に枠）"])
                            with tab1:
                                st.image(diff_only, width="stretch")
                            with tab2:
                                if text_diff_enable:
                                    cc1, cc2 = st.columns(2)
                                    with cc1:
                                        st.caption("旧側（削除された文字を赤枠）")
                                        if deleted_blocks:
                                            st.image(old_marked, width="stretch")
                                        else:
                                            st.info("削除された文字は見つかりませんでした。")
                                    with cc2:
                                        st.caption("新側（追加/変更された文字を赤枠）")
                                        if changed_blocks:
                                            txt_overlay = draw_blocks_overlay(
                                                new_img,
                                                changed_blocks,
                                                alpha=float(diff_alpha),
                                                outline=bool(text_outline),
                                                width=int(text_outline_width),
                                            )
                                            st.image(txt_overlay, width="stretch")
                                        else:
                                            st.info("追加/変更された文字は見つかりませんでした。")
                                else:
                                    st.info("テキスト差分表示がOFFです。")

                            with st.expander("図/画像差分（埋め込み画像オブジェクト）", expanded=False):
                                st.caption("※図/画像差分は赤枠で表示します。")
                                st.write(f"**追加**: {len(added_idx)} / **削除**: {len(removed_idx)} / **差し替え**: {sum(1 for _, _, d in matches if d > 0)}")
                                if not old_imgs and not new_imgs:
                                    st.info("このページから埋め込み画像オブジェクトが取得できませんでした（ベクター図形のみの可能性があります）。")
                                else:
                                    # show changed pairs
                                    for oi, nj, d in matches:
                                        if d <= 0:
                                            continue
                                        cc1, cc2 = st.columns(2)
                                        with cc1:
                                            st.caption("旧（変更前）")
                                            st.image(old_imgs[oi].get("thumb"), width="stretch")
                                        with cc2:
                                            st.caption("新（変更後）")
                                            st.image(new_imgs[nj].get("thumb"), width="stretch")
                                    # show removed
                                    for oi in removed_idx:
                                        st.caption("旧のみ（削除）")
                                        st.image(old_imgs[oi].get("thumb"), width="stretch")
                                    # show added
                                    for nj in added_idx:
                                        st.caption("新のみ（追加）")
                                        st.image(new_imgs[nj].get("thumb"), width="stretch")

                if export_pdf and pdf_pairs:
                    with st.spinner("PDFを生成中..."):
                        pdf_bytes = build_side_by_side_pdf(pdf_pairs)
                    if pdf_bytes:
                        out_name = f"compare_diff_pages_{safe_filename(getattr(old_file_cmp, 'name', 'old'))}_vs_{safe_filename(getattr(new_file_cmp, 'name', 'new'))}.pdf"
                        if save_local:
                            try:
                                saved_path = save_bytes_to_file(pdf_bytes, save_dir, out_name)
                                st.success(f"PCに保存しました: {saved_path}")
                            except Exception as e:
                                st.warning("PCへの保存に失敗しました。パスを確認してください。")
                                st.exception(e)
                        st.download_button(
                            label="⬇️ 比較結果PDFをダウンロード",
                            data=pdf_bytes,
                            file_name=out_name,
                            mime="application/pdf",
                            width="stretch",
                        )
                    else:
                        st.warning("PDF生成に失敗しました（PyMuPDFが必要です）。")

            # --- Page shift view (show only "page misalignment") ---
            with st.expander("📄 ページのずれ（新旧の対応）", expanded=False):
                big_section_title("📄 ページのずれ（新旧の対応）")
                st.caption("※ページ番号が一致しない箇所／新規追加（新のみ）／欠落（旧のみ）だけを抽出して表示します。")

                # Invert mapping: new_page -> (old_page, sim)
                new_to_old: Dict[int, Tuple[int, float]] = {}
                for op, (np, sim, _method) in page_map_old_to_new.items():
                    if np is None:
                        continue
                    new_to_old[int(np)] = (int(op), float(sim))

                shift_rows: List[Dict[str, object]] = []
                for np in range(1, int(new_pages) + 1):
                    if np in new_to_old:
                        op, sim = new_to_old[np]
                        delta = int(np) - int(op)
                        if delta != 0:
                            shift_rows.append({
                                "kind": "ずれ（番号不一致）",
                                "old_page": op,
                                "new_page": np,
                                "delta": delta,
                                "sim": round(float(sim), 2),
                            })
                    else:
                        shift_rows.append({
                            "kind": "追加（新のみ）",
                            "old_page": "",
                            "new_page": np,
                            "delta": "",
                            "sim": "",
                        })

                for op in sorted(unmatched_old or []):
                    shift_rows.append({
                        "kind": "欠落（旧のみ）",
                        "old_page": int(op),
                        "new_page": "",
                        "delta": "",
                        "sim": "",
                    })

                if not shift_rows:
                    st.success("ページのずれは検出されませんでした（全ページが同番号で対応）。")
                else:
                    df_shift = pd.DataFrame(shift_rows)
                    st.dataframe(df_shift, width="stretch", height=320)

                    st.caption("サムネ表示（ずれ/追加/欠落のみ）")
                    max_preview = 80
                    if len(shift_rows) > max_preview:
                        st.info(f"件数が多いため、先頭 {max_preview} 件のみサムネ表示します。")
                    for r in shift_rows[:max_preview]:
                        kind = r.get("kind", "")
                        op = r.get("old_page", "")
                        np = r.get("new_page", "")
                        delta = r.get("delta", "")
                        sim = r.get("sim", "")
                        st.markdown(f"**{kind}** 旧p{op} → 新p{np}  Δ{delta}  sim={sim}")
                        c1, c2 = st.columns(2)
                        with c1:
                            if isinstance(op, int) and op > 0:
                                # status label for OLD side
                                old_status = "削除" if kind == "欠落（旧のみ）" else ("変更" if int(op) in set(diff_old_pages) else "変更なし")
                                st.markdown(
                                    f"<div style='font-size:18px;font-weight:800;margin:0 0 6px;'>旧ファイル p{int(op)}</div>"
                                    f"<div style='font-size:18px;font-weight:900;color:#b00000;margin:0 0 10px;'>"
                                    f"{old_status}</div>",
                                    unsafe_allow_html=True,
                                )
                                o_img = render_pdf_page_pil(old_file_cmp, int(op), zoom=0.45)
                                if o_img:
                                    st.image(o_img, width="stretch")
                                else:
                                    st.info("旧ページ画像なし")
                            else:
                                st.info("旧なし")
                        with c2:
                            if isinstance(np, int) and np > 0:
                                # status label for NEW side
                                new_status = "追加" if kind == "追加（新のみ）" else ("変更" if (isinstance(op, int) and int(op) in set(diff_old_pages)) else "変更なし")
                                st.markdown(
                                    f"<div style='font-size:18px;font-weight:800;margin:0 0 6px;'>新ファイル p{int(np)}</div>"
                                    f"<div style='font-size:18px;font-weight:900;color:#b00000;margin:0 0 10px;'>"
                                    f"{new_status}</div>",
                                    unsafe_allow_html=True,
                                )
                                n_img = render_pdf_page_pil(new_file_cmp, int(np), zoom=0.45)
                                if n_img:
                                    st.image(n_img, width="stretch")
                                else:
                                    st.info("新ページ画像なし")
                            else:
                                st.info("新なし")
        st.stop()

    total_points = float(totals.get("total_points", 0.0))
    count_added = int((detail_scored["diff_type"] == "added").sum())
    count_deleted = int((detail_scored["diff_type"] == "deleted").sum())
    count_changed = int((detail_scored["diff_type"].isin(["minor_edit", "major_edit"])).sum())
    time_total_min = (
        float(count_added) * float(t_added)
        + float(count_changed) * float(t_changed)
        + float(count_deleted) * float(t_deleted)
    )

    # Optional LLM labeling (only for change rows)
    if use_llm and api_key:
        target = detail_scored[detail_scored["diff_type"].isin(["minor_edit", "major_edit", "added", "deleted"])].copy()
        target = target.head(int(max_llm))
        with st.spinner("LLMで差分ラベル分類中（分類のみ）..."):
            try:
                labels = llm_label_changes(api_key=api_key, model=model, rows=target)
                detail_scored["llm_label"] = ""
                detail_scored.loc[target.index, "llm_label"] = labels
            except Exception as e:
                st.warning("LLM分類でエラー。LLM分類なしで続行します。")
                st.exception(e)
    elif use_llm and not api_key:
        st.warning("LLM分類がONですが APIキー未入力のため、LLM分類はスキップします。")

    # Summary
    st.subheader("📌 見積りサマリー")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Workload (Points)", f"{total_points:,.1f}")
    c2.metric("Text Points", f"{totals.get('text_points', 0.0):,.1f}")
    c3.metric("Image Δ Points", f"{totals.get('image_delta_points', 0.0):,.1f}")
    c4.metric("Est. Time (min)", f"{time_total_min:,.1f}")

    tcols = st.columns(4)
    tcols[0].metric("Est. Time (h)", f"{time_total_min / 60.0:,.2f}")
    tcols[1].metric("Target Rows", f"{len(detail_scored):,}")
    tcols[2].metric("Added/Changed/Deleted", f"{count_added}/{count_changed}/{count_deleted}")
    tcols[3].metric("Time per change (min)", f"{t_added}/{t_changed}/{t_deleted}")

    # Simple view (for non-engineers)
    st.subheader("🧾 簡易版（重み/時間の根拠）")
    simple_view = build_simple_view(detail_scored, t_added=t_added, t_changed=t_changed, t_deleted=t_deleted)
    max_simple_rows = st.number_input("簡易版の表示上限行数", 100, 20000, 2000, 100)
    if simple_view.empty:
        st.info("簡易版の対象行がありません。")
    else:
        st.dataframe(simple_view.head(int(max_simple_rows)), width="stretch", height=420)

    counts = detail_scored.groupby("diff_type").size().reset_index(name="count").sort_values("count", ascending=False)
    st.write("**差分タイプ別 件数**")
    st.dataframe(counts, width="stretch")

    rf_cols = [c for c in detail_scored.columns if c.startswith("risk_")]
    rf_counts = {c.replace("risk_", ""): int(detail_scored[c].sum()) for c in rf_cols}
    st.write("**リスクフラグ 件数**（数値/単位/警告/参照）")
    st.dataframe(pd.DataFrame([rf_counts]), width="stretch")

    # Detail table
    st.subheader("🔎 差分一覧（詳細）")
    show_only = st.multiselect(
        "表示するdiff_type",
        options=["unchanged", "minor_edit", "major_edit", "added", "deleted"],
        default=["minor_edit", "major_edit", "added", "deleted"],
    )
    view = detail_scored[detail_scored["diff_type"].isin(show_only)].copy()
    view = view.sort_values(["diff_type", "file_new", "page_new"], ascending=[True, True, True])

    max_rows = st.number_input("表示上限行数", 100, 20000, 2000, 100)
    view = normalize_page_columns(view, ["page_new", "page_old"])
    st.dataframe(view.head(int(max_rows)), width="stretch", height=520)

    # Export
    st.subheader("⬇️ Excel出力（見積り用）")
    weights = {
        "軽微変更（重み）": float(w_minor),
        "大幅変更（重み）": float(w_major),
        "追加（重み）": float(w_add),
        "削除（重み）": float(w_del),
        "数値あり（加点）": float(w_risk_number),
        "単位あり（加点）": float(w_risk_unit),
        "警告/注意語（加点）": float(w_risk_warning),
        "参照語（加点）": float(w_risk_reference),
        "図/画像差分（ページ単位）": float(w_media_image),
        "追加（分/文）": float(t_added),
        "変更（分/文）": float(t_changed),
        "削除（分/文）": float(t_deleted),
        "unchanged しきい値": float(same_th),
        "minor_edit しきい値": float(minor_th),
        "major_edit しきい値": float(major_th),
        "言語モード": lang_mode,
        "PDF抽出エンジン（旧版）": engine_old,
        "PDF抽出エンジン（変更）": ",".join(sorted(engines_used)),
        "LLM分類使用": bool(use_llm and bool(api_key)),
        "LLMモデル": model if use_llm else "",
        "注記": "Image-delta is meaningful only when PyMuPDF is available.",
    }

    summary_out = dict(totals)
    summary_out["workload_points"] = total_points
    summary_out["est_time_min"] = float(time_total_min)
    summary_out["est_time_hours"] = float(time_total_min / 60.0)
    summary_out["target_rows"] = int(len(detail_scored))
    summary_out["count_added"] = int(count_added)
    summary_out["count_changed"] = int(count_changed)
    summary_out["count_deleted"] = int(count_deleted)
    excel_bytes = to_excel_bytes(summary_out, detail_scored, weights, simple_df=simple_view)
    out_name = f"estimate_{safe_filename(old_file.name)}.xlsx"

    st.download_button(
        label="📥 Excelをダウンロード",
        data=excel_bytes,
        file_name=out_name,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch"
    )
