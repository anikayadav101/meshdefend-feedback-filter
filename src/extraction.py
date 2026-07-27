"""
Stage 2 — LLM extraction layer.
Sends each FeedbackFile to Claude concurrently and parses the response into
a flat list of FeedbackItem objects.
"""

import asyncio
import json
import logging
import os
import re
import uuid

from anthropic import AsyncAnthropic

from models import FeedbackFile, FeedbackItem
from src.prompts import EXTRACTION_PROMPT

logger = logging.getLogger(__name__)

_MODEL = "claude-haiku-4-5-20251001"
_MAX_TOKENS = 4096

# Matches ```json ... ``` or ``` ... ``` blocks that Claude may accidentally emit.
_MARKDOWN_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def _strip_markdown(text: str) -> str:
    """Remove any markdown code fences Claude may have added despite instructions."""
    match = _MARKDOWN_FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def _parse_items(raw_response: str, file: FeedbackFile) -> list[FeedbackItem]:
    """
    Parse Claude's raw text response into FeedbackItem objects.
    Assigns the correct file_id and generates a unique item_id for each entry.
    Returns an empty list on any parse failure.
    """
    cleaned = _strip_markdown(raw_response)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        logger.error(
            "JSON parse failure for file '%s' (%s): %s | raw=%.200s",
            file.file_id,
            file.customer_name,
            exc,
            cleaned,
        )
        return []

    if not isinstance(data, list):
        logger.error(
            "Expected a JSON array for file '%s', got %s",
            file.file_id,
            type(data).__name__,
        )
        return []

    items: list[FeedbackItem] = []
    for idx, obj in enumerate(data):
        if not isinstance(obj, dict):
            logger.warning("Skipping non-dict element %d in response for '%s'", idx, file.file_id)
            continue
        try:
            items.append(
                FeedbackItem(
                    item_id=str(uuid.uuid4()),
                    feedback_text=obj.get("feedback_text", ""),
                    category_hint=obj.get("category_hint", "other"),
                    customer_name=obj.get("customer_name") or file.customer_name,
                    file_id=file.file_id,  # always use the canonical file_id from ingestion
                    embedding=None,
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Skipping malformed item %d for file '%s': %s", idx, file.file_id, exc)

    return items


async def extract_feedback_from_file(
    client: AsyncAnthropic, file: FeedbackFile
) -> list[FeedbackItem]:
    """
    Call Claude with the extraction prompt for a single FeedbackFile.
    Returns a list of FeedbackItem objects, or [] on any error.
    """
    prompt = EXTRACTION_PROMPT.format(
        raw_text=file.raw_text,
        customer_name=file.customer_name,
    )
    try:
        response = await client.messages.create(
            model=_MODEL,
            max_tokens=_MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
        )
        raw_text = response.content[0].text
        items = _parse_items(raw_text, file)
        logger.info(
            "Extracted %d item(s) from file '%s' (%s)",
            len(items),
            file.file_id,
            file.customer_name,
        )
        return items
    except Exception as exc:  # noqa: BLE001
        logger.error(
            "API error processing file '%s' (%s): %s",
            file.file_id,
            file.customer_name,
            exc,
        )
        return []


async def extract_all_feedback(files: list[FeedbackFile]) -> list[FeedbackItem]:
    """
    Orchestrator: concurrently extract FeedbackItems from every FeedbackFile.

    Reads ANTHROPIC_API_KEY from the environment (loaded by python-dotenv upstream).
    All files are processed in a single asyncio.gather() call — typically 3-5x
    faster than sequential processing for I/O-bound LLM calls.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY is not set. Load your .env file before running the pipeline."
        )

    if not files:
        logger.info("No files to process — skipping extraction.")
        return []

    logger.info("Starting concurrent extraction for %d file(s)...", len(files))

    async with AsyncAnthropic(api_key=api_key) as client:
        results: list[list[FeedbackItem]] = await asyncio.gather(
            *(extract_feedback_from_file(client, file) for file in files)
        )

    flat: list[FeedbackItem] = [item for batch in results for item in batch]
    logger.info(
        "Extraction complete: %d total item(s) from %d file(s).",
        len(flat),
        len(files),
    )
    return flat
