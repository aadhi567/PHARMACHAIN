"""Unit tests for Stage 1 RAG PDF ingestion and section-aware chunking."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pymupdf
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.rag.ingestion import (
    approx_token_count,
    assess_page_quality,
    chunk_section_segments,
    generate_chunk_id,
    ingest_pdf,
    is_section_heading,
    run_ingestion_pipeline,
    segment_pages_by_section,
)


def _create_sample_pdf(path: Path, pages: list[str]) -> Path:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 780), text, fontsize=10)
    doc.save(str(path))
    doc.close()
    return path


def test_pdf_extraction_and_metadata_preservation(tmp_path: Path) -> None:
    p1 = (
        "Bio-Medical Waste Management Rules, 2016\n"
        "Rule 4. Duties of the Occupier\n"
        + ("Every occupier shall take all necessary steps to ensure safe handling of bio-medical waste. " * 20)
    )
    p2 = (
        "Schedule I\n"
        "Yellow category includes expired or discarded medicines and cytotoxic drugs. "
        + ("All expired medicines must be segregated in yellow non-chlorinated plastic bags. " * 20)
    )
    pdf_path = _create_sample_pdf(tmp_path / "sample_bmw_rules_2016.pdf", [p1, p2])

    chunks, stats = ingest_pdf(pdf_path)

    assert stats.total_pages == 2
    assert stats.extracted_pages == 2
    assert stats.failed_or_suspicious_pages == 0
    assert stats.extraction_status == "success"
    assert stats.document_type == "rule"
    assert stats.year == 2016
    assert len(chunks) >= 2

    for ch in chunks:
        assert ch.document_name == "sample_bmw_rules_2016.pdf"
        assert ch.document_type == "rule"
        assert ch.year == 2016
        assert 1 <= ch.page_start <= ch.page_end <= 2
        assert ch.token_count > 0
        assert ch.chunk_id


def test_empty_page_detection() -> None:
    empty = assess_page_quality(page_number=1, text="   \n  ", image_count=0)
    assert empty.status == "empty"

    scanned = assess_page_quality(page_number=2, text="12", image_count=1)
    assert scanned.status == "likely_scanned"

    corrupted = assess_page_quality(page_number=3, text="\ufffd" * 50 + "valid text" * 15, image_count=0)
    assert corrupted.status == "corrupted_text"

    good_text = "Expired medicines must be disposed of in authorized incineration facilities. " * 10
    ok = assess_page_quality(page_number=4, text=good_text, image_count=0)
    assert ok.status == "ok"


def test_section_boundary_handling() -> None:
    assert is_section_heading("Rule 4. Duties of the Occupier")
    assert is_section_heading("Schedule I")
    assert is_section_heading("PART II - DISPOSAL STANDARDS")
    assert not is_section_heading("this is a regular sentence,")

    pages = [
        (
            1,
            "Rule 1. Short Title\n"
            "These rules apply to all healthcare facilities and pharmacies.\n"
            "Rule 2. Definitions\n"
            "Occupier means a person having administrative control over an institution.",
        )
    ]
    sections = segment_pages_by_section(pages)
    titles = [title for title, _ in sections]
    assert titles == ["Rule 1. Short Title", "Rule 2. Definitions"]

    # Ensure chunks created per section never mix text from the other section
    c1 = chunk_section_segments(sections[0][1], sections[0][0], "doc.pdf", "rule", 2016)
    c2 = chunk_section_segments(sections[1][1], sections[1][0], "doc.pdf", "rule", 2016)
    assert c1 and "Definitions" not in c1[0].text
    assert c2 and "Short Title" not in c2[0].text


def test_deterministic_chunk_ids() -> None:
    id_a = generate_chunk_id("rules.pdf", "Rule 4", 1, 1, "Exact regulatory text.")
    id_b = generate_chunk_id("rules.pdf", "Rule 4", 1, 1, "Exact regulatory text.")
    id_c = generate_chunk_id("rules.pdf", "Rule 4", 1, 2, "Exact regulatory text.")
    assert id_a == id_b
    assert id_a != id_c


def test_duplicate_detection(tmp_path: Path) -> None:
    body = "Expired pharmaceutical waste shall be returned or handed over to authorized CBWTF facilities. " * 25
    pdf_a = _create_sample_pdf(tmp_path / "doc_a.pdf", [body])
    pdf_b = _create_sample_pdf(tmp_path / "doc_b.pdf", [body])

    chunks_out = tmp_path / "chunks.jsonl"
    report_out = tmp_path / "report.json"

    report = run_ingestion_pipeline(
        raw_dir=tmp_path,
        chunks_output=chunks_out,
        report_output=report_out,
    )

    assert report.total_documents == 2
    assert report.total_duplicates_removed >= 1

    lines = [json.loads(line) for line in chunks_out.read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = [row["text"] for row in lines]
    assert len(texts) == len(set(texts))


def test_chunk_size_and_empty_pdf_handling(tmp_path: Path) -> None:
    long_text = "Rule 7. Treatment and Disposal\n" + (
        "All cytotoxic drugs and expired medicines must be segregated and destroyed safely. " * 60
    )
    pdf_path = _create_sample_pdf(tmp_path / "long_guidance.pdf", [long_text])
    empty_pdf = _create_sample_pdf(tmp_path / "empty_doc.pdf", [""])

    chunks, stats = ingest_pdf(pdf_path)
    assert len(chunks) >= 2
    for ch in chunks:
        assert ch.token_count <= 405
        assert approx_token_count(ch.text) == ch.token_count

    empty_chunks, empty_stats = ingest_pdf(empty_pdf)
    assert empty_chunks == []
    assert empty_stats.extraction_status == "failed"
    assert empty_stats.failed_or_suspicious_pages == 1
