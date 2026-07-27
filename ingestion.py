"""
Async ingestion layer: reads .txt and .json files from a directory and
produces FeedbackFile objects for the downstream pipeline.
"""

import asyncio
import json
import logging
import uuid
from pathlib import Path
from typing import Optional

from models import FeedbackFile

_SUPPORTED = {".txt", ".json", ".docx"}

logger = logging.getLogger(__name__)


def _stem_to_customer(stem: str) -> str:
    """
    Derive a customer name from a filename stem.
    'acme_corp_notes' -> 'Acme Corp'
    Strips trailing '_notes', '_feedback', '_review' suffixes first.
    """
    for suffix in ("_notes", "_feedback", "_review", "_data"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem.replace("_", " ").title()


def _read_file_sync(path: Path) -> str:
    """Blocking read — always called via executor, never on the event loop."""
    return path.read_text(encoding="utf-8")


async def _read_file(path: Path) -> str:
    """Run the blocking read in the default thread-pool executor."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _read_file_sync, path)


async def _parse_txt(path: Path) -> FeedbackFile:
    raw = await _read_file(path)
    return FeedbackFile(
        file_id=str(uuid.uuid4()),
        customer_name=_stem_to_customer(path.stem),
        source_type="txt",
        raw_text=raw,
        date=None,
    )


def _extract_customer_name(data: dict, stem: str) -> str:
    """
    Walk common customer name locations in a JSON document.
    Handles flat keys, nested {"customer": {"name": ...}}, and filename fallback.
    """
    # Flat keys
    for key in ("customer_name", "customer", "company", "organization", "client"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        # Nested object: {"customer": {"name": "..."}}
        if isinstance(val, dict):
            for sub in ("name", "company_name", "organization"):
                if isinstance(val.get(sub), str) and val[sub].strip():
                    return val[sub].strip()
    return _stem_to_customer(stem)


def _extract_raw_text(data: dict, full_json: str) -> str:
    """
    Try known flat text keys first; fall back to the full JSON string so the
    LLM always has something to extract from, even for deeply nested schemas.
    """
    for key in ("feedback", "raw_text", "text", "content", "notes", "description"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    # No flat text key found — pass the full document so the LLM can navigate it
    return full_json


async def _parse_json(path: Path) -> FeedbackFile:
    raw = await _read_file(path)
    data: dict = json.loads(raw)

    raw_text     = _extract_raw_text(data, raw)
    customer_name = _extract_customer_name(data, path.stem)
    source_type  = data.get("source_type") or data.get("source") or "json"
    date         = data.get("date") or data.get("timestamp") or data.get("generated_on") or None
    file_id      = data.get("file_id") or str(uuid.uuid4())

    return FeedbackFile(
        file_id=file_id,
        customer_name=str(customer_name),
        source_type=str(source_type),
        raw_text=raw_text,
        date=str(date) if date is not None else None,
    )


def _read_docx_sync(path: Path) -> str:
    """
    Extract plain text from a .docx file (blocking — runs in executor).
    Reads both paragraph text and table cell text, since many structured
    documents store most content inside tables.
    """
    import docx  # python-docx; imported lazily so the rest of the module works without it
    doc = docx.Document(str(path))

    chunks: list[str] = []

    # Preserve document order by iterating the body's XML children
    from docx.oxml.ns import qn
    for child in doc.element.body:
        tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
        if tag == "p":
            text = "".join(r.text for r in child.iter(qn("w:t")) if r.text)
            if text.strip():
                chunks.append(text.strip())
        elif tag == "tbl":
            seen = set()
            for tc in child.iter(qn("w:tc")):
                cell_text = "".join(r.text for r in tc.iter(qn("w:t")) if r.text).strip()
                if cell_text and cell_text not in seen:
                    seen.add(cell_text)
                    chunks.append(cell_text)

    return "\n".join(chunks)


async def _parse_docx(path: Path) -> FeedbackFile:
    loop = asyncio.get_running_loop()
    raw = await loop.run_in_executor(None, _read_docx_sync, path)
    return FeedbackFile(
        file_id=str(uuid.uuid4()),
        customer_name=_stem_to_customer(path.stem),
        source_type="docx",
        raw_text=raw,
        date=None,
    )


async def _ingest_file(path: Path) -> Optional[FeedbackFile]:
    """
    Parse a single file into a FeedbackFile.
    Returns None and logs on any error so the pipeline keeps running.
    """
    try:
        if path.suffix == ".txt":
            return await _parse_txt(path)
        elif path.suffix == ".json":
            return await _parse_json(path)
        elif path.suffix == ".docx":
            return await _parse_docx(path)
        else:
            logger.debug("Skipping unsupported file type: %s", path.name)
            return None
    except json.JSONDecodeError as exc:
        logger.error("JSON decode error in %s: %s", path.name, exc)
    except UnicodeDecodeError as exc:
        logger.error("Encoding error in %s: %s", path.name, exc)
    except Exception as exc:  # noqa: BLE001
        logger.error("Unexpected error ingesting %s: %s", path.name, exc)
    return None


async def ingest_directory(directory_path: str) -> list[FeedbackFile]:
    """
    Asynchronously read every .txt and .json file in *directory_path* and
    return a list of FeedbackFile objects.

    Files that fail to parse are logged and skipped; the pipeline is never
    aborted by a single bad file.
    """
    root = Path(directory_path)
    if not root.exists():
        logger.warning("Input directory does not exist: %s", root)
        return []
    if not root.is_dir():
        raise ValueError(f"Expected a directory, got: {root}")

    candidates = [p for p in sorted(root.iterdir()) if p.suffix in _SUPPORTED]
    if not candidates:
        logger.info("No supported files (.txt, .json, .docx) found in %s", root)
        return []

    logger.info("Ingesting %d file(s) from %s", len(candidates), root)

    # Fan out all file reads concurrently.
    results = await asyncio.gather(*(_ingest_file(p) for p in candidates))

    feedback_files = [r for r in results if r is not None]
    logger.info(
        "Ingestion complete: %d/%d file(s) parsed successfully",
        len(feedback_files),
        len(candidates),
    )
    return feedback_files
