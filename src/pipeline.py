"""
Master pipeline controller.
Wires all five stages together into a single async entry point and
streams progress to the console throughout execution.
"""

import asyncio
import logging
import os
import time

from dotenv import load_dotenv

from ingestion import ingest_directory
from models import AnalysisResult
from src.embedding import embed_and_cluster
from src.extraction import extract_all_feedback
from src.ranking import export_to_text_report, rank_and_format_results
from src.synthesis import synthesize_all_clusters

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")

_SIMILARITY_THRESHOLD = float(os.environ.get("SIMILARITY_THRESHOLD", "0.82"))
_OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "./output")


def _banner(stage: int, label: str) -> None:
    logger.info("━" * 60)
    logger.info("  STAGE %d  |  %s", stage, label)
    logger.info("━" * 60)


async def run_pipeline(input_directory: str) -> AnalysisResult:
    """
    Execute all five pipeline stages in sequence and return a ranked AnalysisResult.

    Stage 1 — Ingest:     read .txt / .json files → list[FeedbackFile]
    Stage 2 — Extract:    concurrent LLM calls    → list[FeedbackItem]
    Stage 3 — Embed:      batch embeddings + greedy cluster → list[dict]
    Stage 4 — Synthesise: concurrent LLM calls    → list[CapabilityCluster]
    Stage 5 — Rank:       sort + format           → AnalysisResult
    """
    wall_start = time.perf_counter()
    logger.info("Pipeline starting  |  input='%s'  threshold=%.2f", input_directory, _SIMILARITY_THRESHOLD)

    # ── Stage 1: Ingestion ───────────────────────────────────────────────────
    _banner(1, "INGESTION")
    t0 = time.perf_counter()
    feedback_files = await ingest_directory(input_directory)
    elapsed = time.perf_counter() - t0

    if not feedback_files:
        logger.warning("Stage 1 complete in %.2fs — no files found. Aborting pipeline.", elapsed)
        return AnalysisResult(
            ranked_capabilities=[],
            files_processed=0,
            total_items_extracted=0,
            total_clusters=0,
            processing_time_seconds=round(time.perf_counter() - wall_start, 3),
        )

    logger.info("Stage 1 complete in %.2fs — %d file(s) ingested.", elapsed, len(feedback_files))

    # ── Stage 2: Extraction ──────────────────────────────────────────────────
    _banner(2, "EXTRACTION  (concurrent LLM calls)")
    t0 = time.perf_counter()
    feedback_items = await extract_all_feedback(feedback_files)
    elapsed = time.perf_counter() - t0

    if not feedback_items:
        logger.warning("Stage 2 complete in %.2fs — no items extracted. Aborting pipeline.", elapsed)
        return AnalysisResult(
            ranked_capabilities=[],
            files_processed=len(feedback_files),
            total_items_extracted=0,
            total_clusters=0,
            processing_time_seconds=round(time.perf_counter() - wall_start, 3),
        )

    logger.info("Stage 2 complete in %.2fs — %d item(s) extracted.", elapsed, len(feedback_items))

    # ── Stage 3: Embedding + Clustering ─────────────────────────────────────
    _banner(3, "EMBEDDING + CLUSTERING")
    t0 = time.perf_counter()
    raw_clusters = await embed_and_cluster(feedback_items, threshold=_SIMILARITY_THRESHOLD)
    elapsed = time.perf_counter() - t0

    if not raw_clusters:
        logger.warning("Stage 3 complete in %.2fs — no clusters produced. Aborting pipeline.", elapsed)
        return AnalysisResult(
            ranked_capabilities=[],
            files_processed=len(feedback_files),
            total_items_extracted=len(feedback_items),
            total_clusters=0,
            processing_time_seconds=round(time.perf_counter() - wall_start, 3),
        )

    logger.info(
        "Stage 3 complete in %.2fs — %d item(s) → %d cluster(s).",
        elapsed, len(feedback_items), len(raw_clusters),
    )

    # ── Stage 4: Synthesis ───────────────────────────────────────────────────
    _banner(4, "SYNTHESIS  (concurrent LLM calls)")
    t0 = time.perf_counter()
    capability_clusters = await synthesize_all_clusters(raw_clusters)
    elapsed = time.perf_counter() - t0
    logger.info("Stage 4 complete in %.2fs — %d capability cluster(s) named.", elapsed, len(capability_clusters))

    # ── Stage 5: Ranking + Formatting ────────────────────────────────────────
    _banner(5, "RANKING + FORMATTING")
    total_wall = time.perf_counter() - wall_start
    result = rank_and_format_results(
        clusters=capability_clusters,
        total_files=len(feedback_files),
        processing_time=total_wall,
    )
    logger.info(
        "Stage 5 complete — top capability: '%s' (%d customers).",
        result.ranked_capabilities[0].capability_name if result.ranked_capabilities else "n/a",
        result.ranked_capabilities[0].customer_count if result.ranked_capabilities else 0,
    )

    # ── Export report ────────────────────────────────────────────────────────
    report_path = f"{_OUTPUT_DIR}/feedback_report.md"
    export_to_text_report(result, report_path)

    logger.info("━" * 60)
    logger.info("  PIPELINE COMPLETE  |  %.2fs total", total_wall)
    logger.info("  %d files → %d items → %d clusters → report: %s",
        result.files_processed, result.total_items_extracted,
        result.total_clusters, report_path)
    logger.info("━" * 60)

    return result


if __name__ == "__main__":
    input_dir = os.environ.get("INPUT_DIR", "./input")
    asyncio.run(run_pipeline(input_dir))
