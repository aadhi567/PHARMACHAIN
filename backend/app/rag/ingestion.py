"""PyMuPDF-based PDF ingestion, quality analysis, cleaning, and section-aware chunking."""

from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pymupdf  # PyMuPDF

from app.rag.config import (
    BAD_CHAR_RATIO_THRESHOLD,
    CHUNKS_OUTPUT_PATH,
    CHUNK_OVERLAP_TOKENS,
    EMPTY_PAGE_CHAR_THRESHOLD,
    HEADER_FOOTER_EDGE_LINES,
    HEADER_FOOTER_MIN_PAGES,
    HEADER_FOOTER_REPEAT_RATIO,
    INGESTION_REPORT_PATH,
    LOW_TEXT_CHAR_THRESHOLD,
    MAX_CHUNK_TOKENS,
    MIN_CHUNK_TOKENS,
    RAW_PDF_DIR,
    SCANNED_PAGE_CHAR_THRESHOLD,
    TARGET_CHUNK_TOKENS,
)
from app.rag.schemas import (
    DocumentChunk,
    DocumentIngestionStats,
    IngestionReport,
    PageQualityRecord,
)

# Regex patterns for structural headings in Indian regulatory PDFs
HEADING_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"^(?:SCHEDULE|Schedule)\s+[IVXLCDM\d]+(?:\s*[-–:.]\s*.*)?$"),
    re.compile(r"^(?:FORM|Form)\s+[IVXLCDM\d]+[A-Za-z]?(?:\s*[-–:.]\s*.*)?$"),
    re.compile(r"^(?:PART|Part)\s+[IVXLCDM\d]+[A-Za-z]?(?:\s*[-–:.]\s*.*)?$"),
    re.compile(r"^(?:CHAPTER|Chapter)\s+[IVXLCDM\d]+(?:\s*[-–:.]\s*.*)?$"),
    re.compile(r"^(?:ANNEXURE|Annexure|APPENDIX|Appendix)\s+[IVXLCDM\dA-Za-z]+(?:\s*[-–:.]\s*.*)?$"),
    re.compile(r"^(?:Rule|RULE|Section|SECTION|Clause|CLAUSE)\s+\d+(?:\([0-9a-zA-Z]+\))*(?:\s*[-–:.]\s*.*)?$"),
    re.compile(r"^\d+\.\s+[A-Z][A-Za-z0-9\s,()\-–/&:']{2,100}$"),
    re.compile(r"^\d+\.\d+(?:\.\d+)*\.?\s+[A-Z][A-Za-z0-9\s,()\-–/&:']{2,100}$"),
]

STANDALONE_PAGE_MARKER_RE = re.compile(
    r"^(?:page\s*\d+(?:\s*(?:of|/)\s*\d+)?|\d+\s*\|\s*p\s*a\s*g\s*e|[-–—\s]*\d{1,4}[-–—\s]*)$",
    re.IGNORECASE,
)

TOC_INDICATOR_RE = re.compile(r"\b(?:table\s+of\s+contents|contents)\b", re.IGNORECASE)
DOTTED_TOC_LINE_RE = re.compile(r"\.{4,}\s*\d{1,4}\s*$")

BULLET_LINE_RE = re.compile(r"^(?:[-•●▪◦*]|\([a-zA-Z0-9]+\)|[a-zA-Z]\)|\d+[.)])\s+")
MONTH_DATE_RE = re.compile(
    r"\b(\d{1,2}(?:st|nd|rd|th)?\s+"
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r",?\s+(19|20)\d{2})\b",
    re.IGNORECASE,
)
NUMERIC_DATE_RE = re.compile(r"\b(\d{1,2}[./-]\d{1,2}[./-]((?:19|20)\d{2}))\b")
YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+(?=[A-Z0-9(\[\"'“‘\u0900-\u097F])")
TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def approx_token_count(text: str) -> int:
    """Deterministic approximate token count (works cleanly offline for EN + Devanagari)."""
    if not text or not text.strip():
        return 0
    return len(TOKEN_RE.findall(text))


def normalize_for_dedup(text: str) -> str:
    """Normalize text for duplicate chunk detection."""
    cleaned = unicodedata.normalize("NFC", text).lower()
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def make_doc_slug(document_name: str) -> str:
    """Create a filesystem- and ID-safe slug from a document filename."""
    stem = Path(document_name).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return slug[:32] or "doc"


def generate_chunk_id(
    document_name: str,
    section: Optional[str],
    page_start: int,
    page_end: int,
    text: str,
) -> str:
    """Generate a deterministic, unique chunk identifier."""
    slug = make_doc_slug(document_name)
    norm = normalize_for_dedup(text)
    payload = f"{document_name}|{section or ''}|{page_start}|{page_end}|{norm}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return f"{slug}_{digest}"


def detect_scripts(text: str) -> List[str]:
    """Detect major scripts present in extracted text (supports multilingual govt PDFs)."""
    has_latin = False
    has_devanagari = False
    has_other_indic = False
    for ch in text:
        code = ord(ch)
        if (0x0041 <= code <= 0x005A) or (0x0061 <= code <= 0x007A):
            has_latin = True
        elif 0x0900 <= code <= 0x097F:
            has_devanagari = True
        elif 0x0980 <= code <= 0x0DFF:
            has_other_indic = True
        if has_latin and has_devanagari and has_other_indic:
            break
    scripts: List[str] = []
    if has_latin:
        scripts.append("Latin")
    if has_devanagari:
        scripts.append("Devanagari")
    if has_other_indic:
        scripts.append("Indic")
    return scripts


def assess_page_quality(
    page_number: int,
    text: str,
    image_count: int,
    table_count: int = 0,
    error_message: Optional[str] = None,
) -> PageQualityRecord:
    """Inspect extracted page text to flag empty, scanned, low-text, or corrupted pages."""
    if error_message:
        return PageQualityRecord(
            page_number=page_number,
            char_count=0,
            image_count=image_count,
            table_count=table_count,
            scripts_detected=[],
            status="extraction_error",
            issue=error_message,
        )

    stripped = re.sub(r"\s+", "", text)
    char_count = len(stripped)
    scripts = detect_scripts(text)

    if char_count < SCANNED_PAGE_CHAR_THRESHOLD and image_count > 0:
        return PageQualityRecord(
            page_number=page_number,
            char_count=char_count,
            image_count=image_count,
            table_count=table_count,
            scripts_detected=scripts,
            status="likely_scanned",
            issue=(
                f"Only {char_count} non-whitespace chars with {image_count} image(s); "
                "page is likely scanned or image-based."
            ),
        )

    if char_count == 0 or (char_count < EMPTY_PAGE_CHAR_THRESHOLD and image_count == 0):
        return PageQualityRecord(
            page_number=page_number,
            char_count=char_count,
            image_count=image_count,
            table_count=table_count,
            scripts_detected=scripts,
            status="empty",
            issue=f"Only {char_count} non-whitespace characters extracted and no images found.",
        )

    # Check for corrupted / garbled glyph extraction
    bad_chars = sum(
        1
        for ch in text
        if ch == "\ufffd" or (ord(ch) < 32 and ch not in ("\n", "\r", "\t"))
    )
    bad_ratio = bad_chars / max(len(text), 1)
    if bad_ratio >= BAD_CHAR_RATIO_THRESHOLD:
        return PageQualityRecord(
            page_number=page_number,
            char_count=char_count,
            image_count=image_count,
            table_count=table_count,
            scripts_detected=scripts,
            status="corrupted_text",
            issue=(
                f"High replacement/control character ratio ({bad_ratio:.1%}); "
                "possible broken font encoding."
            ),
        )

    if char_count < LOW_TEXT_CHAR_THRESHOLD:
        return PageQualityRecord(
            page_number=page_number,
            char_count=char_count,
            image_count=image_count,
            table_count=table_count,
            scripts_detected=scripts,
            status="low_text",
            issue=f"Sparse text ({char_count} non-whitespace chars); review recommended.",
        )

    return PageQualityRecord(
        page_number=page_number,
        char_count=char_count,
        image_count=image_count,
        table_count=table_count,
        scripts_detected=scripts,
        status="ok",
    )


def format_table_markdown(rows: Sequence[Sequence[Optional[str]]]) -> str:
    """Convert extracted PDF table rows into a compact Markdown table."""
    cleaned_rows: List[List[str]] = []
    for row in rows:
        cells = [
            re.sub(r"\s+", " ", (cell or "")).strip().replace("|", "\\|")
            for cell in row
        ]
        if any(cells):
            cleaned_rows.append(cells)

    if len(cleaned_rows) < 2:
        return ""

    max_cols = max(len(r) for r in cleaned_rows)
    if max_cols < 2:
        return ""

    normalized = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]
    lines = [
        "| " + " | ".join(normalized[0]) + " |",
        "| " + " | ".join(["---"] * max_cols) + " |",
    ]
    for r in normalized[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def detect_repetitive_headers_footers(pages_text: Sequence[str]) -> List[str]:
    """Identify lines that repeat on edge positions across many pages."""
    total_pages = len(pages_text)
    if total_pages < HEADER_FOOTER_MIN_PAGES:
        return []

    edge_counter: Counter[str] = Counter()
    for page_text in pages_text:
        lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
        if not lines:
            continue
        edges = set(lines[:HEADER_FOOTER_EDGE_LINES] + lines[-HEADER_FOOTER_EDGE_LINES:])
        for line in edges:
            norm = re.sub(r"\s+", " ", line).strip()
            # Ignore very long paragraphs or pure numbers (handled separately)
            if 4 <= len(norm) <= 140 and not STANDALONE_PAGE_MARKER_RE.match(norm):
                edge_counter[norm] += 1

    min_count = max(HEADER_FOOTER_MIN_PAGES, int(total_pages * HEADER_FOOTER_REPEAT_RATIO))
    repeated = [line for line, count in edge_counter.items() if count >= min_count]
    return sorted(repeated)


def clean_page_text(text: str, repetitive_lines: Sequence[str]) -> str:
    """Clean repetitive headers/footers and excessive whitespace while preserving structure."""
    if not text:
        return ""

    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    # Remove soft hyphens at line breaks inside words
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)

    rep_set = {re.sub(r"\s+", " ", ln).strip() for ln in repetitive_lines}
    cleaned_lines: List[str] = []

    for raw_line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            # Preserve single blank lines as paragraph separators
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue
        if STANDALONE_PAGE_MARKER_RE.match(line):
            continue
        if line in rep_set:
            continue
        # Remove dotted Table-of-Contents leader lines (e.g. "2.2 Segregation ....... 6")
        if DOTTED_TOC_LINE_RE.search(line):
            continue
        # Remove control chars except standard whitespace
        line = "".join(ch for ch in line if ord(ch) >= 32 or ch == "\t")
        if line:
            cleaned_lines.append(line)

    # Trim leading/trailing blank lines
    while cleaned_lines and cleaned_lines[0] == "":
        cleaned_lines.pop(0)
    while cleaned_lines and cleaned_lines[-1] == "":
        cleaned_lines.pop()

    return "\n".join(cleaned_lines)


def is_section_heading(line: str) -> bool:
    """Determine whether a single line represents a regulatory section/rule/schedule heading."""
    s = line.strip()
    if not s or len(s) > 130 or s.startswith("|"):
        return False
    # Exclude obvious prose lines ending with comma/semicolon
    if s.endswith((",", ";")):
        return False

    for pat in HEADING_PATTERNS:
        if pat.match(s):
            return True

    # Short ALL-CAPS English headings (at least 2 alpha words, no trailing period)
    alpha_chars = [c for c in s if c.isalpha()]
    if (
        len(alpha_chars) >= 6
        and s == s.upper()
        and len(s.split()) <= 12
        and not s.endswith(".")
        and any("A" <= c <= "Z" for c in s)
    ):
        return True

    return False


def infer_document_metadata(
    document_name: str,
    first_pages_text: str,
) -> Tuple[Optional[str], Optional[str], Optional[int], Optional[str]]:
    """
    Infer title, document_type ('rule' | 'amendment' | 'guidance' | None),
    year (int | None), and amendment_date (str | None).
    Uses null rather than guessing when evidence is missing or ambiguous.
    """
    header_sample = first_pages_text[:4000]
    header_lower = header_sample.lower()
    fname_lower = document_name.lower()

    # Detect title from prominent early non-empty English/meaningful line
    detected_title: Optional[str] = None
    for line in header_sample.splitlines():
        cand = line.strip()
        if (
            12 <= len(cand) <= 180
            and any(k in cand.lower() for k in ("rules", "guideline", "guidance", "amendment", "waste", "drug", "act"))
            and not cand.lower().startswith(("registered no", "registry no", "the gazette of india"))
        ):
            detected_title = cand
            break

    # Distinguish amendment, guidance, and original rule
    document_type: Optional[str] = None
    if "amendment" in header_lower or "amendment" in fname_lower:
        document_type = "amendment"
    elif (
        "guidance document" in header_lower
        or "guidelines" in header_lower
        or "guidance" in fname_lower
        or "guidelines" in fname_lower
    ):
        document_type = "guidance"
    elif (
        "bio-medical waste management rules" in header_lower
        or "biomedical waste management rules" in header_lower
        or "drugs and cosmetics rules" in header_lower
        or "drugs rules" in header_lower
        or "notification" in header_lower and "rules" in header_lower
    ):
        document_type = "rule"

    # Extract explicit amendment/notification date if present near top
    amendment_date: Optional[str] = None
    date_match = MONTH_DATE_RE.search(header_sample)
    if date_match:
        amendment_date = re.sub(r"\s+", " ", date_match.group(1)).strip()
    else:
        num_match = NUMERIC_DATE_RE.search(header_sample)
        if num_match:
            amendment_date = num_match.group(1)

    # Extract year: for amendments/notifications, prefer amendment_date year over referenced Act (e.g., 1986)
    year: Optional[int] = None
    if document_type == "amendment" and amendment_date:
        ym = YEAR_RE.search(amendment_date)
        if ym:
            cand_year = int(ym.group(1))
            if 1940 <= cand_year <= 2030:
                year = cand_year
    # Verified CDSCO document code WI/01/DCC-P-25 (released May 2025)
    if year is None and "wi/01/dcc-p-25" in header_lower:
        year = 2025
    if year is None and detected_title and "act, 1986" not in detected_title.lower() and "rules, 1986" not in detected_title.lower():
        ym = YEAR_RE.search(detected_title)
        if ym:
            cand_year = int(ym.group(1))
            if 1940 <= cand_year <= 2030:
                year = cand_year
    if year is None and amendment_date:
        ym = YEAR_RE.search(amendment_date)
        if ym:
            cand_year = int(ym.group(1))
            if 1940 <= cand_year <= 2030:
                year = cand_year
    if year is None:
        # Check explicit "Rules, YYYY" or "Guidelines, YYYY" pattern in header
        rm = re.search(r"(?:rules|guidelines|amendment|dated)[,\s]+((?:19|20)\d{2})\b", header_lower)
        if rm:
            cand_year = int(rm.group(1))
            if 1940 <= cand_year <= 2030:
                year = cand_year

    return detected_title, document_type, year, amendment_date


def split_into_atomic_units(text: str, max_tokens: int) -> List[str]:
    """
    Split text into paragraph/bullet/table/sentence units that do not exceed max_tokens
    unless a single atomic line (e.g. a very long uninterrupted token) exceeds it.
    """
    units: List[str] = []
    paragraphs: List[str] = []
    current_para: List[str] = []

    for line in text.splitlines():
        if line.strip() == "":
            if current_para:
                paragraphs.append("\n".join(current_para))
                current_para = []
        elif line.startswith("|"):
            # Keep markdown table lines together as one block if possible
            if current_para and not current_para[-1].startswith("|"):
                paragraphs.append("\n".join(current_para))
                current_para = []
            current_para.append(line)
        elif BULLET_LINE_RE.match(line) and current_para and not BULLET_LINE_RE.match(current_para[-1]):
            paragraphs.append("\n".join(current_para))
            current_para = [line]
        else:
            if current_para and current_para[-1].startswith("|"):
                paragraphs.append("\n".join(current_para))
                current_para = []
            current_para.append(line)

    if current_para:
        paragraphs.append("\n".join(current_para))

    for para in paragraphs:
        p_tokens = approx_token_count(para)
        if p_tokens <= max_tokens:
            units.append(para)
            continue

        # If table block is large, split row-by-row preserving header
        lines = para.splitlines()
        if lines and lines[0].startswith("|") and len(lines) > 2:
            header = lines[0] + "\n" + lines[1]
            row_buf = [header]
            buf_tok = approx_token_count(header)
            for row in lines[2:]:
                rt = approx_token_count(row)
                if buf_tok + rt > max_tokens and len(row_buf) > 1:
                    units.append("\n".join(row_buf))
                    row_buf = [header, row]
                    buf_tok = approx_token_count(header) + rt
                else:
                    row_buf.append(row)
                    buf_tok += rt
            if row_buf:
                units.append("\n".join(row_buf))
            continue

        # Otherwise split by sentences without cutting mid-sentence
        sentences = SENTENCE_SPLIT_RE.split(para)
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if approx_token_count(sent) <= max_tokens:
                units.append(sent)
            else:
                # Fallback: split oversized sentence on whitespace by token budget
                words = sent.split()
                chunk_words: List[str] = []
                tok_acc = 0
                for w in words:
                    wt = max(1, approx_token_count(w))
                    if tok_acc + wt > max_tokens and chunk_words:
                        units.append(" ".join(chunk_words))
                        chunk_words = [w]
                        tok_acc = wt
                    else:
                        chunk_words.append(w)
                        tok_acc += wt
                if chunk_words:
                    units.append(" ".join(chunk_words))

    return units


def chunk_section_segments(
    segments: Sequence[Tuple[int, str]],
    section_name: Optional[str],
    document_name: str,
    document_type: Optional[str],
    year: Optional[int],
    target_tokens: int = TARGET_CHUNK_TOKENS,
    max_tokens: int = MAX_CHUNK_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
) -> List[DocumentChunk]:
    """
    Pack (page_number, text) segments belonging to a single section into
    300–400 token chunks with ~50-token sentence-aligned overlap.
    Never mixes content from different sections.
    """
    # Expand segments into atomic (page_number, unit_text, token_count) items
    items: List[Tuple[int, str, int]] = []
    for page_num, seg_text in segments:
        for unit in split_into_atomic_units(seg_text, max_tokens=max_tokens):
            tok = approx_token_count(unit)
            if tok > 0:
                items.append((page_num, unit, tok))

    if not items:
        return []

    chunks: List[DocumentChunk] = []
    idx = 0
    n = len(items)

    while idx < n:
        start_idx = idx
        buf_units: List[Tuple[int, str, int]] = []
        buf_tokens = 0

        while idx < n:
            page_num, unit_text, tok = items[idx]
            if buf_units and buf_tokens + tok > max_tokens:
                break
            buf_units.append((page_num, unit_text, tok))
            buf_tokens += tok
            idx += 1
            if buf_tokens >= target_tokens:
                break

        if not buf_units:
            break

        text = "\n\n".join(u[1] for u in buf_units).strip()
        page_start = min(u[0] for u in buf_units)
        page_end = max(u[0] for u in buf_units)
        token_count = approx_token_count(text)

        chunk_id = generate_chunk_id(
            document_name=document_name,
            section=section_name,
            page_start=page_start,
            page_end=page_end,
            text=text,
        )
        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                document_name=document_name,
                document_type=document_type,
                section=section_name,
                page_start=page_start,
                page_end=page_end,
                year=year,
                text=text,
                token_count=token_count,
            )
        )

        if idx >= n:
            break

        # Compute ~overlap_tokens tail from current chunk without getting stuck in a loop
        overlap_acc = 0
        back = len(buf_units) - 1
        while back > 0 and overlap_acc + buf_units[back][2] <= overlap_tokens:
            overlap_acc += buf_units[back][2]
            back -= 1
        next_idx = start_idx + back + 1 if back < len(buf_units) - 1 else idx
        if next_idx <= start_idx:
            next_idx = idx
        idx = next_idx

    return chunks


def segment_pages_by_section(
    cleaned_pages: Sequence[Tuple[int, str]],
) -> List[Tuple[Optional[str], List[Tuple[int, str]]]]:
    """
    Split cleaned (page_number, text) pages into contiguous sections.
    Each entry is (section_title_or_None, [(page_num, text_block), ...]).
    """
    sections: List[Tuple[Optional[str], List[Tuple[int, str]]]] = []
    current_section: Optional[str] = None
    current_segments: List[Tuple[int, str]] = []
    current_page_lines: List[str] = []
    current_page_num: Optional[int] = None

    def flush_page_lines() -> None:
        nonlocal current_page_lines
        if current_page_lines and current_page_num is not None:
            block = "\n".join(current_page_lines).strip()
            if block:
                current_segments.append((current_page_num, block))
        current_page_lines = []

    def flush_section() -> None:
        nonlocal current_segments
        flush_page_lines()
        if current_segments:
            sections.append((current_section, current_segments))
            current_segments = []

    for page_num, text in cleaned_pages:
        if not text.strip():
            continue
        current_page_num = page_num
        for line in text.splitlines():
            if is_section_heading(line):
                # Start a new section boundary
                flush_section()
                current_section = re.sub(r"\s+", " ", line).strip()
                current_page_lines = [current_section]
            else:
                current_page_lines.append(line)
        flush_page_lines()

    flush_section()
    return sections


def ingest_pdf(
    pdf_path: Path,
    seen_hashes: Optional[set[str]] = None,
) -> Tuple[List[DocumentChunk], DocumentIngestionStats]:
    """Extract, quality-check, clean, and section-chunk a single PDF."""
    doc_name = pdf_path.name
    file_size = pdf_path.stat().st_size if pdf_path.exists() else 0
    local_seen: set[str] = seen_hashes if seen_hashes is not None else set()

    try:
        pdf = pymupdf.open(str(pdf_path))
    except Exception as exc:
        stats = DocumentIngestionStats(
            document_name=doc_name,
            file_path=str(pdf_path),
            file_size_bytes=file_size,
            total_pages=0,
            extracted_pages=0,
            failed_or_suspicious_pages=0,
            num_chunks=0,
            duplicates_removed=0,
            avg_chunk_tokens=0.0,
            min_chunk_tokens=0,
            max_chunk_tokens=0,
            extraction_status="failed",
            error=f"Failed to open PDF: {exc}",
        )
        return [], stats

    raw_pages_text: List[str] = []
    page_records: List[PageQualityRecord] = []

    try:
        total_pages = len(pdf)
        for i in range(total_pages):
            page_num = i + 1
            table_count = 0
            image_count = 0
            try:
                page = pdf.load_page(i)
                image_count = len(page.get_images(full=True))
                text = page.get_text("text", sort=False) or ""

                # Extract meaningful tables if present, avoiding duplicating raw table text
                try:
                    finder = page.find_tables()
                    if finder and finder.tables:
                        md_tables: List[str] = []
                        table_bboxes = []
                        for tbl in finder.tables:
                            extracted = tbl.extract()
                            md = format_table_markdown(extracted)
                            if md:
                                md_tables.append(md)
                                if hasattr(tbl, "bbox") and tbl.bbox:
                                    table_bboxes.append(pymupdf.Rect(tbl.bbox))
                        if md_tables:
                            table_count = len(md_tables)
                            # Re-extract non-table text blocks so table content isn't duplicated
                            non_table_blocks: List[str] = []
                            for blk in page.get_text("blocks", sort=True):
                                if len(blk) >= 7 and blk[6] != 0:
                                    continue  # skip image blocks
                                b_rect = pymupdf.Rect(blk[:4])
                                b_text = (blk[4] or "").strip()
                                if not b_text:
                                    continue
                                overlaps = any(
                                    (b_rect & t_rect).get_area() > 0.35 * max(b_rect.get_area(), 1.0)
                                    for t_rect in table_bboxes
                                )
                                if not overlaps:
                                    non_table_blocks.append(b_text)
                            text = "\n\n".join(non_table_blocks + md_tables)
                except Exception:
                    # Table extraction is best-effort; never fail page extraction for it
                    pass

                rec = assess_page_quality(
                    page_number=page_num,
                    text=text,
                    image_count=image_count,
                    table_count=table_count,
                )
                page_records.append(rec)
                raw_pages_text.append(text)
            except Exception as exc:
                page_records.append(
                    assess_page_quality(
                        page_number=page_num,
                        text="",
                        image_count=image_count,
                        table_count=table_count,
                        error_message=str(exc),
                    )
                )
                raw_pages_text.append("")
    finally:
        pdf.close()

    repetitive = detect_repetitive_headers_footers(raw_pages_text)

    cleaned_pages: List[Tuple[int, str]] = []
    for idx, (rec, raw_text) in enumerate(zip(page_records, raw_pages_text)):
        page_num = idx + 1
        if rec.status in ("empty", "likely_scanned", "extraction_error"):
            continue
        cleaned = clean_page_text(raw_text, repetitive)
        if not cleaned:
            continue
        # Exclude pure cover / sparse section-divider pages from searchable content
        non_ws = len(re.sub(r"\s+", "", cleaned))
        if rec.status == "low_text" and non_ws < 100:
            continue
        # Exclude standalone Table of Contents pages from searchable chunks
        raw_dot_toc_lines = sum(1 for ln in raw_text.splitlines() if DOTTED_TOC_LINE_RE.search(ln.strip()))
        if page_num <= 5 and (
            (TOC_INDICATOR_RE.search(cleaned[:400]) and re.search(r"(?:page\s*no|s\.?\s*no\.?\s*\|)", cleaned, re.IGNORECASE) and len(cleaned) < 1500)
            or raw_dot_toc_lines >= 4
        ):
            continue
        cleaned_pages.append((page_num, cleaned))

    first_pages_sample = "\n".join(text for _, text in cleaned_pages[:2])
    detected_title, doc_type, year, amendment_date = infer_document_metadata(
        document_name=doc_name,
        first_pages_text=first_pages_sample,
    )

    sections = segment_pages_by_section(cleaned_pages)

    raw_chunks: List[DocumentChunk] = []
    for section_name, segments in sections:
        section_chunks = chunk_section_segments(
            segments=segments,
            section_name=section_name,
            document_name=doc_name,
            document_type=doc_type,
            year=year,
        )
        raw_chunks.extend(section_chunks)

    # Deduplicate chunks and filter ultra-tiny fragments only if redundant
    unique_chunks: List[DocumentChunk] = []
    duplicates_removed = 0
    for ch in raw_chunks:
        norm_hash = hashlib.sha256(normalize_for_dedup(ch.text).encode("utf-8")).hexdigest()
        if norm_hash in local_seen:
            duplicates_removed += 1
            continue
        if ch.token_count < MIN_CHUNK_TOKENS and len(raw_chunks) > 1:
            # Skip tiny orphan headings/noise unless document only has one chunk
            continue
        local_seen.add(norm_hash)
        unique_chunks.append(ch)

    flagged_pages = [r for r in page_records if r.status != "ok"]
    extracted_pages = sum(
        1 for r in page_records if r.status in ("ok", "low_text", "corrupted_text")
    )
    failed_or_suspicious = len(flagged_pages)

    if extracted_pages == 0:
        status = "failed"
    elif failed_or_suspicious > 0:
        status = "partial"
    else:
        status = "success"

    token_counts = [c.token_count for c in unique_chunks]
    avg_tokens = round(sum(token_counts) / len(token_counts), 1) if token_counts else 0.0

    stats = DocumentIngestionStats(
        document_name=doc_name,
        file_path=str(pdf_path),
        file_size_bytes=file_size,
        detected_title=detected_title,
        document_type=doc_type,
        year=year,
        amendment_date=amendment_date,
        total_pages=total_pages,
        extracted_pages=extracted_pages,
        failed_or_suspicious_pages=failed_or_suspicious,
        flagged_pages=flagged_pages,
        num_chunks=len(unique_chunks),
        duplicates_removed=duplicates_removed,
        avg_chunk_tokens=avg_tokens,
        min_chunk_tokens=min(token_counts) if token_counts else 0,
        max_chunk_tokens=max(token_counts) if token_counts else 0,
        removed_headers_footers=repetitive[:20],
        extraction_status=status,
    )
    return unique_chunks, stats


def discover_pdfs(raw_dir: Path = RAW_PDF_DIR) -> List[Path]:
    """Discover all PDF files in data/raw/ in deterministic sorted order."""
    if not raw_dir.exists():
        return []
    return sorted(
        (p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"),
        key=lambda p: p.name.lower(),
    )


def run_ingestion_pipeline(
    raw_dir: Path = RAW_PDF_DIR,
    chunks_output: Path = CHUNKS_OUTPUT_PATH,
    report_output: Path = INGESTION_REPORT_PATH,
) -> IngestionReport:
    """Discover all PDFs in raw_dir, ingest them, and write chunks.jsonl + ingestion_report.json."""
    start = time.perf_counter()
    pdf_files = discover_pdfs(raw_dir)
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {raw_dir}")

    chunks_output.parent.mkdir(parents=True, exist_ok=True)
    report_output.parent.mkdir(parents=True, exist_ok=True)

    all_chunks: List[DocumentChunk] = []
    doc_stats: List[DocumentIngestionStats] = []
    seen_hashes: set[str] = set()

    for pdf_path in pdf_files:
        chunks, stats = ingest_pdf(pdf_path, seen_hashes=seen_hashes)
        all_chunks.extend(chunks)
        doc_stats.append(stats)

    # Write chunks.jsonl (UTF-8, preserving Devanagari / multilingual text)
    with chunks_output.open("w", encoding="utf-8") as f:
        for ch in all_chunks:
            f.write(json.dumps(ch.model_dump(), ensure_ascii=False) + "\n")

    elapsed = round(time.perf_counter() - start, 2)
    report = IngestionReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        raw_dir=str(raw_dir),
        chunks_file=str(chunks_output),
        total_documents=len(doc_stats),
        total_pages=sum(d.total_pages for d in doc_stats),
        total_extracted_pages=sum(d.extracted_pages for d in doc_stats),
        total_failed_or_suspicious_pages=sum(d.failed_or_suspicious_pages for d in doc_stats),
        total_chunks=len(all_chunks),
        total_duplicates_removed=sum(d.duplicates_removed for d in doc_stats),
        execution_time_seconds=elapsed,
        documents=doc_stats,
    )

    with report_output.open("w", encoding="utf-8") as f:
        json.dump(report.model_dump(), f, indent=2, ensure_ascii=False)

    return report
