"""
Unit tests for ingestion.py — verifies that .txt, .json, and .docx files are
parsed into correct FeedbackFile instances without hitting real disk I/O beyond tmp_path.
"""

import json

import docx as python_docx

import pytest
import pytest_asyncio  # noqa: F401  (registers asyncio mode)

from ingestion import ingest_directory
from models import FeedbackFile


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def input_dir(tmp_path):
    """Populate a temporary directory with one .txt and one .json file."""

    # --- .txt file ---
    txt_file = tmp_path / "acme_corp_notes.txt"
    txt_file.write_text(
        "We really need better SSO integration. "
        "The current login flow is too slow for our team.",
        encoding="utf-8",
    )

    # --- .json file ---
    json_file = tmp_path / "globex_feedback.json"
    json_file.write_text(
        json.dumps(
            {
                "file_id": "globex-001",
                "customer": "Globex Corporation",
                "source_type": "portal",
                "feedback": "Bulk export to CSV is missing. We need it for compliance reporting.",
                "date": "2026-06-15",
            }
        ),
        encoding="utf-8",
    )

    return tmp_path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ingest_returns_two_items(input_dir):
    """ingest_directory should return exactly one FeedbackFile per valid file."""
    results = await ingest_directory(str(input_dir))
    assert len(results) == 2, f"Expected 2 FeedbackFile objects, got {len(results)}"


@pytest.mark.asyncio
async def test_all_results_are_feedback_files(input_dir):
    results = await ingest_directory(str(input_dir))
    for item in results:
        assert isinstance(item, FeedbackFile)


@pytest.mark.asyncio
async def test_txt_file_parsed_correctly(input_dir):
    results = await ingest_directory(str(input_dir))
    txt_result = next((r for r in results if r.source_type == "txt"), None)

    assert txt_result is not None, "No FeedbackFile with source_type='txt' found"
    assert txt_result.customer_name == "Acme Corp"
    assert "SSO" in txt_result.raw_text
    assert txt_result.file_id  # non-empty UUID assigned
    assert txt_result.date is None


@pytest.mark.asyncio
async def test_json_file_parsed_correctly(input_dir):
    results = await ingest_directory(str(input_dir))
    json_result = next((r for r in results if r.source_type == "portal"), None)

    assert json_result is not None, "No FeedbackFile with source_type='portal' found"
    assert json_result.file_id == "globex-001"
    assert json_result.customer_name == "Globex Corporation"
    assert "CSV" in json_result.raw_text
    assert json_result.date == "2026-06-15"


@pytest.mark.asyncio
async def test_empty_directory_returns_empty_list(tmp_path):
    results = await ingest_directory(str(tmp_path))
    assert results == []


@pytest.mark.asyncio
async def test_nonexistent_directory_returns_empty_list(tmp_path):
    missing = tmp_path / "does_not_exist"
    results = await ingest_directory(str(missing))
    assert results == []


@pytest.mark.asyncio
async def test_unsupported_files_are_ignored(tmp_path):
    """A .csv file sitting in the directory must not produce a FeedbackFile."""
    (tmp_path / "data.csv").write_text("col1,col2\n1,2", encoding="utf-8")
    results = await ingest_directory(str(tmp_path))
    assert results == []


@pytest.mark.asyncio
async def test_malformed_json_is_skipped(tmp_path):
    """A corrupt JSON file should be logged and skipped, not crash the pipeline."""
    (tmp_path / "bad.json").write_text("{not valid json", encoding="utf-8")
    results = await ingest_directory(str(tmp_path))
    assert results == []


@pytest.mark.asyncio
async def test_docx_file_parsed_correctly(tmp_path):
    """A .docx file should be read, text extracted, and source_type set to 'docx'."""
    doc = python_docx.Document()
    doc.add_paragraph("We need automated retry for failed Veeam jobs.")
    doc.add_paragraph("SLA reporting must be real-time for MSP clients.")
    docx_path = tmp_path / "initech_feedback.docx"
    doc.save(str(docx_path))

    results = await ingest_directory(str(tmp_path))
    assert len(results) == 1
    fb = results[0]
    assert fb.source_type == "docx"
    assert fb.customer_name == "Initech"
    assert "Veeam" in fb.raw_text
    assert "SLA" in fb.raw_text
    assert fb.file_id  # non-empty UUID


@pytest.mark.asyncio
async def test_docx_included_alongside_txt_and_json(tmp_path):
    """All three formats together should each produce one FeedbackFile."""
    (tmp_path / "acme_notes.txt").write_text("Need SSO.", encoding="utf-8")
    (tmp_path / "globex_data.json").write_text(
        json.dumps({"feedback": "Need CSV export.", "customer": "Globex"}), encoding="utf-8"
    )
    doc = python_docx.Document()
    doc.add_paragraph("Retention policy per tenant is missing.")
    doc.save(str(tmp_path / "contoso_feedback.docx"))

    results = await ingest_directory(str(tmp_path))
    assert len(results) == 3
    types = {r.source_type for r in results}
    assert types == {"txt", "json", "docx"}


@pytest.mark.asyncio
async def test_malformed_json_does_not_affect_valid_files(tmp_path):
    """A corrupt file alongside a valid file should still yield the valid one."""
    (tmp_path / "bad.json").write_text("{not valid json", encoding="utf-8")
    (tmp_path / "contoso_notes.txt").write_text(
        "Please add dark mode support.", encoding="utf-8"
    )
    results = await ingest_directory(str(tmp_path))
    assert len(results) == 1
    assert results[0].customer_name == "Contoso"
