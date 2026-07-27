"""
Stage 4 — LLM cluster synthesis.
Sends each raw embedding cluster back to Claude to produce a named, summarised
CapabilityCluster with representative quotes and deduped customer metadata.
"""

import asyncio
import json
import logging
import os
import re
import uuid

from anthropic import AsyncAnthropic

from models import CapabilityCluster, FeedbackItem
from src.prompts import SYNTHESIS_PROMPT

logger = logging.getLogger(__name__)

_MODEL = "claude-haiku-4-5-20251001"
_MAX_TOKENS = 1024

_MARKDOWN_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def _strip_markdown(text: str) -> str:
    match = _MARKDOWN_FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def _format_cluster_items(items: list[FeedbackItem]) -> str:
    """
    Serialise items into a compact JSON array for injection into SYNTHESIS_PROMPT.
    Only includes fields Claude needs — avoids sending raw embedding vectors.
    """
    return json.dumps(
        [
            {
                "feedback_text": item.feedback_text,
                "category_hint": item.category_hint,
                "customer_name": item.customer_name,
            }
            for item in items
        ],
        indent=2,
    )


async def synthesize_cluster(
    client: AsyncAnthropic,
    cluster_id: str,
    items: list[FeedbackItem],
) -> CapabilityCluster:
    """
    Call Claude to synthesise a single raw cluster into a CapabilityCluster.

    On any API or parse failure, returns a best-effort CapabilityCluster
    populated from raw item data so the pipeline never loses a cluster.
    """
    prompt = SYNTHESIS_PROMPT.format(cluster_items=_format_cluster_items(items))

    unique_customers = sorted({item.customer_name for item in items})
    item_count = len(items)
    customer_count = len(unique_customers)

    try:
        response = await client.messages.create(
            model=_MODEL,
            max_tokens=_MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
        )
        raw_text = response.content[0].text
        cleaned = _strip_markdown(raw_text)
        data = json.loads(cleaned)

        capability_name = str(data.get("capability_name", "Unnamed Capability"))
        summary = str(data.get("summary", ""))
        customer_quotes: list[str] = [
            str(q) for q in data.get("customer_quotes", [])
        ]

        logger.info(
            "Synthesised cluster '%s' → '%s' (%d item(s), %d customer(s))",
            cluster_id,
            capability_name,
            item_count,
            customer_count,
        )

    except json.JSONDecodeError as exc:
        logger.error("JSON parse error for cluster '%s': %s", cluster_id, exc)
        capability_name = "Unnamed Capability"
        summary = ""
        customer_quotes = []

    except Exception as exc:  # noqa: BLE001
        logger.error("API error for cluster '%s': %s", cluster_id, exc)
        capability_name = "Unnamed Capability"
        summary = ""
        customer_quotes = []

    return CapabilityCluster(
        cluster_id=cluster_id,
        capability_name=capability_name,
        summary=summary,
        customer_quotes=customer_quotes,
        customers_requesting=unique_customers,
        item_count=item_count,
        customer_count=customer_count,
        items=items,
    )


_REGROUP_PROMPT = """You are a product manager consolidating customer feedback for a backup operations AI platform.

Below are {n} clusters. Consolidate them into EXACTLY 8 groups — no more, no fewer.

Every index (0 to {max_idx}) must appear in exactly one group. Be aggressive with merging.

These MUST be single groups (merge all variations):
- Unified dashboard / single pane of glass / centralized monitoring / cross-site visibility → ONE group
- ITSM / ServiceNow / Jira / auto-ticket / incident creation → ONE group
- RBAC / Active Directory / role-based access / multi-tenant isolation / tenant permissions → ONE group
- Policy engine / policy templates / policy orchestration / policy management → ONE group
- Retention / immutability / WORM / compliance retention enforcement → fold into compliance group
- Capacity / storage forecasting / tiering → ONE group
- Auto-discovery / client onboarding → fold into the most relevant group

Input clusters:
{cluster_list}

Return ONLY a JSON object: keys = short capability names (4 words max), values = arrays of cluster indices.
Example:
{{
  "Unified Operations Dashboard": [0, 3, 8, 12],
  "ITSM Auto-Ticketing": [1, 6, 14]
}}
Exactly 8 keys. No explanation. Just JSON."""


def _normalize_name(name: str) -> str:
    """Lowercase, strip punctuation for fuzzy name comparison."""
    import re
    return re.sub(r"[^a-z0-9 ]", "", name.lower()).strip()


def _exact_dedup(clusters: list[CapabilityCluster]) -> list[CapabilityCluster]:
    """
    First pass: merge clusters with identical (or near-identical) names.
    Catches cases where two raw clusters synthesised to the same capability name.
    """
    seen: dict[str, int] = {}  # normalised name → index in output list
    output: list[CapabilityCluster] = []

    for cluster in clusters:
        key = _normalize_name(cluster.capability_name)
        if key in seen:
            # Merge into existing cluster by combining items
            existing = output[seen[key]]
            combined_items = existing.items + cluster.items
            unique_customers = sorted({i.customer_name for i in combined_items})
            output[seen[key]] = CapabilityCluster(
                cluster_id=existing.cluster_id,
                capability_name=existing.capability_name,
                summary=existing.summary,
                customer_quotes=existing.customer_quotes + cluster.customer_quotes,
                customers_requesting=unique_customers,
                item_count=len(combined_items),
                customer_count=len(unique_customers),
                items=combined_items,
            )
            logger.info("Exact-dedup merged '%s' into existing cluster.", cluster.capability_name)
        else:
            seen[key] = len(output)
            output.append(cluster)

    logger.info("Exact dedup: %d → %d clusters.", len(clusters), len(output))
    return output


async def _llm_regroup(
    client: AsyncAnthropic,
    clusters: list[CapabilityCluster],
) -> list[CapabilityCluster]:
    """
    Ask Claude to consolidate all clusters into 8-12 final product capabilities.
    Returns re-synthesised clusters with fresh names and merged item lists.
    """
    if len(clusters) < 2:
        return clusters

    cluster_list = "\n".join(
        f"{i}. {c.capability_name} — {c.summary[:250]}"
        for i, c in enumerate(clusters)
    )

    prompt = _REGROUP_PROMPT.format(
        n=len(clusters),
        max_idx=len(clusters) - 1,
        cluster_list=cluster_list,
    )

    try:
        response = await client.messages.create(
            model=_MODEL,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = _strip_markdown(response.content[0].text)
        groups: dict[str, list[int]] = json.loads(raw)
    except Exception as exc:
        logger.warning("LLM regroup failed (%s) — returning clusters as-is.", exc)
        return clusters

    logger.info("LLM regroup: %d clusters → %d capabilities", len(clusters), len(groups))

    # Build merged clusters and re-synthesise each one
    final: list[CapabilityCluster] = []
    seen_indices: set[int] = set()

    resynth_tasks = []
    group_items_list = []

    for cap_name, indices in groups.items():
        valid = [i for i in indices if 0 <= i < len(clusters)]
        if not valid:
            continue
        seen_indices.update(valid)
        combined_items: list[FeedbackItem] = []
        for i in valid:
            combined_items.extend(clusters[i].items)
        group_items_list.append(combined_items)
        resynth_tasks.append(
            synthesize_cluster(client, cluster_id=str(uuid.uuid4()), items=combined_items)
        )

    # Any cluster the LLM forgot to include — keep as-is
    orphans = [clusters[i] for i in range(len(clusters)) if i not in seen_indices]
    if orphans:
        logger.warning("LLM regroup orphaned %d cluster(s) — appending as-is.", len(orphans))

    resynthesised = await asyncio.gather(*resynth_tasks)
    final.extend(resynthesised)
    final.extend(orphans)

    logger.info("Regroup complete: %d final capabilities.", len(final))
    return final


async def _merge_duplicate_clusters(
    client: AsyncAnthropic,
    clusters: list[CapabilityCluster],
) -> list[CapabilityCluster]:
    """Two-pass consolidation: exact name dedup first, then LLM regroup."""
    after_exact = _exact_dedup(clusters)
    after_regroup = await _llm_regroup(client, after_exact)
    return after_regroup


async def synthesize_all_clusters(
    clusters_raw: list[dict],
) -> list[CapabilityCluster]:
    """
    Orchestrator: concurrently synthesise every raw cluster produced by Stage 3.

    Each element of *clusters_raw* must be a dict with at least an "items" key
    (list[FeedbackItem]), matching the structure returned by cluster_feedback_items().

    Reads ANTHROPIC_API_KEY from the environment.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY is not set. Load your .env file before running the pipeline."
        )

    if not clusters_raw:
        logger.info("No clusters to synthesise.")
        return []

    logger.info("Synthesising %d cluster(s) concurrently...", len(clusters_raw))

    async with AsyncAnthropic(api_key=api_key) as client:
        results: list[CapabilityCluster] = await asyncio.gather(
            *(
                synthesize_cluster(
                    client,
                    cluster_id=str(uuid.uuid4()),
                    items=cluster["items"],
                )
                for cluster in clusters_raw
            )
        )

        # Merge duplicate clusters — must be inside the async with block
        deduped = await _merge_duplicate_clusters(client, list(results))

    # Rank by customer_count descending — most-requested capabilities first.
    ranked = sorted(deduped, key=lambda c: c.customer_count, reverse=True)

    logger.info(
        "Synthesis complete: %d CapabilityCluster(s) ranked by customer demand.",
        len(ranked),
    )
    return ranked
