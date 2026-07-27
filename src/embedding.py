"""
Stage 3 — Semantic embedding and greedy clustering.
Generates vector embeddings for FeedbackItems, then groups them into
capability clusters using cosine similarity against live cluster centroids.
"""

import logging
import os
from typing import Any

import numpy as np

from models import FeedbackItem

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Embedding provider selection
# ---------------------------------------------------------------------------
# Set EMBEDDING_PROVIDER in .env to "openai", "voyage", or "local" (default: "local").
# "local" uses scikit-learn TF-IDF + SVD — no API key required.

_OPENAI_MODEL = "text-embedding-3-small"
_VOYAGE_MODEL = "voyage-large-2"
_LOCAL_DIMS   = 128   # SVD components; balances quality vs. speed

# Read lazily (inside generate_embeddings) so load_dotenv() in pipeline.py
# has already populated os.environ before this value is consumed.
def _get_provider() -> str:
    return os.environ.get("EMBEDDING_PROVIDER", "local").lower()


def _embed_local(texts: list[str]) -> list[list[float]]:
    """
    Local TF-IDF + truncated SVD (LSA) embeddings — no API key required.
    Runs synchronously; called via executor so the event loop stays free.
    Quality is lower than neural embeddings but sufficient for clustering
    feedback text that shares domain vocabulary.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize

    n_components = min(_LOCAL_DIMS, len(texts) - 1) if len(texts) > 1 else 1
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    matrix = tfidf.fit_transform(texts)
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    reduced = svd.fit_transform(matrix)
    normed = normalize(reduced, norm="l2")
    # Pad to _LOCAL_DIMS so all vectors have the same length
    if normed.shape[1] < _LOCAL_DIMS:
        import numpy as _np
        normed = _np.pad(normed, ((0, 0), (0, _LOCAL_DIMS - normed.shape[1])))
    return normed.tolist()


async def _embed_openai(texts: list[str]) -> list[list[float]]:
    """Batch-embed via OpenAI text-embedding-3-small."""
    try:
        from openai import AsyncOpenAI  # type: ignore[import]
    except ImportError as exc:
        raise ImportError("Install openai: pip install openai") from exc

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is not set in your environment.")

    async with AsyncOpenAI(api_key=api_key) as client:
        response = await client.embeddings.create(model=_OPENAI_MODEL, input=texts)

    return [item.embedding for item in sorted(response.data, key=lambda x: x.index)]


async def _embed_voyage(texts: list[str]) -> list[list[float]]:
    """Batch-embed via Voyage AI voyage-large-2. Handles 128-text batch limit."""
    try:
        import voyageai  # type: ignore[import]
    except ImportError as exc:
        raise ImportError("Install voyageai: pip install voyageai") from exc

    api_key = os.environ.get("VOYAGE_API_KEY")
    if not api_key:
        raise EnvironmentError("VOYAGE_API_KEY is not set in your environment.")

    client = voyageai.AsyncClient(api_key=api_key)

    # Free tier: 3 RPM / 10K TPM. Send one small batch at a time with a
    # 25-second gap to stay safely under the 3-requests-per-minute limit.
    _BATCH_SIZE = 20
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), _BATCH_SIZE):
        batch = texts[i : i + _BATCH_SIZE]
        response = await client.embed(batch, model=_VOYAGE_MODEL, input_type="document")
        all_embeddings.extend(response.embeddings)
        if i + _BATCH_SIZE < len(texts):
            import asyncio as _asyncio
            logger.info("Voyage rate-limit pause (free tier)…")
            await _asyncio.sleep(25)

    return all_embeddings


async def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Batch-generate embeddings for *texts* using the configured provider.
    Provider is selected by the EMBEDDING_PROVIDER env var:
      "local"  — TF-IDF + SVD, no API key needed (default)
      "openai" — OpenAI text-embedding-3-small (requires OPENAI_API_KEY)
      "voyage" — Voyage AI voyage-large-2 (requires VOYAGE_API_KEY)
    """
    if not texts:
        return []

    provider = _get_provider()

    logger.info(
        "Generating embeddings for %d text(s) via provider '%s'...",
        len(texts),
        provider,
    )

    if provider == "voyage":
        vectors = await _embed_voyage(texts)
    elif provider == "openai":
        vectors = await _embed_openai(texts)
    else:
        # "local" or any unrecognised value — run in executor (blocking sklearn)
        import asyncio
        loop = asyncio.get_running_loop()
        vectors = await loop.run_in_executor(None, _embed_local, texts)

    logger.info("Embeddings generated: %d vector(s)", len(vectors))
    return vectors


# ---------------------------------------------------------------------------
# Math utilities
# ---------------------------------------------------------------------------


def compute_cosine_similarity(v1: list[float], v2: list[float]) -> float:
    """
    Return the cosine similarity between two vectors in [-1.0, 1.0].
    Returns 0.0 if either vector has zero magnitude.
    """
    a = np.array(v1, dtype=np.float64)
    b = np.array(v2, dtype=np.float64)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _update_centroid(centroid: np.ndarray, n: int, new_vector: list[float]) -> np.ndarray:
    """
    Incrementally recompute the centroid after adding a new vector.
    Avoids storing all raw vectors in memory.
    centroid = (centroid * n + new_vector) / (n + 1)
    """
    return (centroid * n + np.array(new_vector, dtype=np.float64)) / (n + 1)


# ---------------------------------------------------------------------------
# Greedy clustering
# ---------------------------------------------------------------------------


def cluster_feedback_items(
    items: list[FeedbackItem],
    threshold: float = 0.82,
) -> list[dict[str, Any]]:
    """
    Group *items* into capability clusters using a greedy centroid-comparison loop.

    Algorithm:
      For each item (in order):
        1. Compute cosine similarity between the item's embedding and every
           existing cluster's current centroid.
        2. Assign the item to the best-matching cluster if its similarity
           meets *threshold*; otherwise open a new cluster.
        3. Update the winning cluster's centroid incrementally.

    Returns a list of cluster dicts ready for Stage 4 synthesis:
      {
        "items":    list[FeedbackItem],
        "centroid": np.ndarray,        # current mean vector
        "count":    int,               # number of items in cluster
      }
    """
    items_with_embeddings = [i for i in items if i.embedding is not None]
    skipped = len(items) - len(items_with_embeddings)
    if skipped:
        logger.warning(
            "%d item(s) have no embedding and will be excluded from clustering.", skipped
        )
    if not items_with_embeddings:
        logger.warning("No embeddable items — clustering produced 0 clusters.")
        return []

    clusters: list[dict[str, Any]] = []

    for item in items_with_embeddings:
        best_idx = -1
        best_sim = -1.0

        for idx, cluster in enumerate(clusters):
            sim = compute_cosine_similarity(item.embedding, cluster["centroid"].tolist())
            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        if best_sim >= threshold and best_idx >= 0:
            # Assign to existing cluster and update its centroid.
            cluster = clusters[best_idx]
            cluster["centroid"] = _update_centroid(
                cluster["centroid"], cluster["count"], item.embedding
            )
            cluster["count"] += 1
            cluster["items"].append(item)
            logger.debug(
                "Item '%s' → cluster %d (sim=%.4f)", item.item_id, best_idx, best_sim
            )
        else:
            # Open a new cluster seeded with this item's vector.
            clusters.append(
                {
                    "items": [item],
                    "centroid": np.array(item.embedding, dtype=np.float64),
                    "count": 1,
                }
            )
            logger.debug(
                "Item '%s' → new cluster %d (best_sim=%.4f)",
                item.item_id,
                len(clusters) - 1,
                best_sim,
            )

    logger.info(
        "Clustering complete: %d item(s) → %d cluster(s) (threshold=%.2f)",
        len(items_with_embeddings),
        len(clusters),
        threshold,
    )
    return clusters


# ---------------------------------------------------------------------------
# Category-aware clustering helpers
# ---------------------------------------------------------------------------


def _cluster_by_category(
    items: list[FeedbackItem],
    threshold: float,
) -> list[dict[str, Any]]:
    """
    Group items by category_hint first, then run greedy clustering within
    each group. This prevents semantically unrelated categories (e.g.
    'automation' vs 'compliance') from being merged into the same cluster
    just because their TF-IDF vectors share common stop-words or phrases.

    Items with no embedding are skipped (logged by cluster_feedback_items).
    """
    from collections import defaultdict

    by_category: dict[str, list[FeedbackItem]] = defaultdict(list)
    for item in items:
        by_category[item.category_hint or "other"].append(item)

    all_clusters: list[dict[str, Any]] = []
    for category, group in by_category.items():
        logger.info(
            "Clustering category '%s': %d item(s)", category, len(group)
        )
        clusters = cluster_feedback_items(group, threshold=threshold)
        all_clusters.extend(clusters)

    logger.info(
        "Category-aware clustering complete: %d total cluster(s) across %d categories",
        len(all_clusters),
        len(by_category),
    )
    return all_clusters


# ---------------------------------------------------------------------------
# Pipeline entry point: embed then cluster
# ---------------------------------------------------------------------------


async def embed_and_cluster(
    items: list[FeedbackItem],
    threshold: float = 0.82,
) -> list[dict[str, Any]]:
    """
    Convenience orchestrator for Stage 3.

    Strategy depends on the embedding provider:
    - Neural providers (voyage, openai): embed the full corpus in one pass,
      then cluster globally. Neural embeddings capture cross-category semantic
      similarity — category pre-grouping would prevent related items labelled
      under different categories from clustering together.
    - Local (TF-IDF): embed and cluster per category group, because TF-IDF
      vocabulary is too noisy across the full mixed corpus.
    """
    if not items:
        return []

    provider = _get_provider()

    # Embed ALL items in a single API call, then cluster by category.
    # This avoids making one API call per category (10+ rapid calls) which
    # exceeds Voyage's free-tier rate limit of 3 requests per minute.
    all_texts = [item.feedback_text for item in items]
    all_vectors = await generate_embeddings(all_texts)
    for item, vector in zip(items, all_vectors):
        item.embedding = vector

    logger.info("Embedded %d item(s) in one batch", len(items))
    return _cluster_by_category(items, threshold=threshold)
