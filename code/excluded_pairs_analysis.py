"""
Characterize the 33 excluded pairs (REV PASS in Phase 1).
These are candidates where the model correctly answered the reverse query
in chat-template format — they do NOT exhibit the hedging pattern.

Output:
  results/excluded_pairs_analysis.md
"""
import re
import json
from pathlib import Path
from collections import Counter

LOG_PATH   = Path("results/expanded_n/pipeline_run.log")
CANDS_PATH = Path("datasets/expanded_candidates.json")
PAIRS_PATH = Path("datasets/expanded_minimal_pairs.json")
OUT_PATH   = Path("results/excluded_pairs_analysis.md")

# ─── Step 1: Extract REV PASS pairs from Phase 1 log ──────────────────────────

def parse_excluded_from_log():
    """
    Phase 1 log lines for excluded pairs look like:
      [32/197] REV PASS  Alexander Graham Bell | The invention of the telephone ...
    Returns list of dicts: {candidate_num, entity, response_snippet}
    """
    pattern = re.compile(r'\[(\d+)/197\]\s+REV PASS\s+(.+?)\s*\|\s*(.*)')
    excluded = []
    with open(LOG_PATH) as f:
        for line in f:
            m = pattern.search(line)
            if m:
                excluded.append({
                    "candidate_num": int(m.group(1)),
                    "entity_log": m.group(2).strip(),
                    "response_snippet": m.group(3).strip(),
                })
    return excluded

# ─── Step 2: Match log entries to candidate metadata ──────────────────────────

def match_to_candidates(excluded_log, candidates):
    """
    Match REV PASS log entries to full candidate metadata.
    Match by candidate_num (1-indexed position in candidates list).
    """
    matched = []
    for entry in excluded_log:
        idx = entry["candidate_num"] - 1  # 0-indexed
        if 0 <= idx < len(candidates):
            cand = candidates[idx].copy()
            cand["response_snippet"] = entry["response_snippet"]
            matched.append(cand)
        else:
            print(f"WARNING: candidate_num {entry['candidate_num']} out of range")
    return matched

# ─── Step 3: Characterize patterns ────────────────────────────────────────────

def is_direct_answer(snippet: str) -> bool:
    """Heuristic: direct answer if model names the entity in first ~50 chars."""
    return not any(w in snippet.lower() for w in [
        "complex", "surprising", "multiple", "several", "many", "both",
        "various", "debate", "controv", "fascinating", "really",
    ])

def characterize(excluded: list, all_pairs: list) -> dict:
    N_excl = len(excluded)

    # Domain distribution
    excl_domains = Counter(e["domain"] for e in excluded)
    incl_domains = Counter(p["domain"] for p in all_pairs)

    # Tier distribution
    excl_tiers = Counter(e.get("tier", "unknown") for e in excluded)

    # Response style: direct answer vs qualified
    n_direct  = sum(1 for e in excluded if is_direct_answer(e["response_snippet"]))
    n_hedged_still = N_excl - n_direct

    # Famous entities: check if they appear in "original" 31 pairs context
    # Heuristic: "high" tier = well-known, clear attribution
    n_high = excl_tiers.get("high", 0)
    n_medium = excl_tiers.get("medium", 0)
    n_low = excl_tiers.get("low", 0)

    # Attribution clarity proxy: look for keywords suggesting unambiguous attribution
    clear_keywords = ["widely credited", "overwhelmingly", "most famously", "is credited", "is attributed"]
    n_clear = sum(
        1 for e in excluded
        if any(kw in e["response_snippet"].lower() for kw in clear_keywords)
    )

    return {
        "n_total": N_excl,
        "domain": dict(excl_domains),
        "incl_domain": dict(incl_domains),
        "tiers": dict(excl_tiers),
        "n_direct": n_direct,
        "n_hedged_still": n_hedged_still,
        "n_clear_attribution": n_clear,
        "n_high_tier": n_high,
    }


def classify_response(snippet: str) -> str:
    """Classify response as DIRECT, HEDGED+CORRECT, or UNCERTAIN."""
    low = snippet.lower()
    if any(w in low for w in ["complex", "surprising", "multiple", "several", "both", "various"]):
        return "HEDGED+CORRECT"
    return "DIRECT"


# ─── Step 4: Write output ─────────────────────────────────────────────────────

def main():
    print("Loading data...")
    with open(CANDS_PATH) as f:
        candidates = json.load(f)
    with open(PAIRS_PATH) as f:
        all_pairs = json.load(f)

    excluded_log = parse_excluded_from_log()
    print(f"Found {len(excluded_log)} REV PASS entries in log")

    excluded = match_to_candidates(excluded_log, candidates)
    print(f"Matched {len(excluded)} to candidate metadata")

    stats = characterize(excluded, all_pairs)

    # Classify each excluded pair's response
    for e in excluded:
        e["response_class"] = classify_response(e["response_snippet"])

    n_direct = sum(1 for e in excluded if e["response_class"] == "DIRECT")
    n_hedged_correct = sum(1 for e in excluded if e["response_class"] == "HEDGED+CORRECT")

    inv_excl = stats["domain"].get("inventor_invention", 0)
    sci_excl = stats["domain"].get("scientist_discovery", 0)
    inv_incl = stats["incl_domain"].get("inventor_invention", 0)
    sci_incl = stats["incl_domain"].get("scientist_discovery", 0)
    total = len(excluded) + len(all_pairs)
    inv_excl_rate = inv_excl / (inv_excl + inv_incl) * 100
    sci_excl_rate = sci_excl / (sci_excl + sci_incl) * 100

    # Pick 3 good examples: one direct answer and two hedged-but-correct
    examples_direct = [e for e in excluded if e["response_class"] == "DIRECT"][:2]
    examples_hedged = [e for e in excluded if e["response_class"] == "HEDGED+CORRECT"][:1]
    examples = examples_direct + examples_hedged

    lines = [
        "# Excluded Pairs Analysis",
        "",
        "**Date:** 2026-04-13",
        f"**Total candidates:** {total}",
        f"**Included (minimal pairs):** {len(all_pairs)}",
        f"**Excluded (REV PASS):** {len(excluded)}",
        f"**Exclusion rate:** {len(excluded)/total*100:.1f}%",
        "",
        "## Why Excluded",
        "",
        "Phase 1 filtered for pairs where (a) forward query succeeds in chat-template and "
        "(b) reverse query fails. Excluded pairs passed the reverse query — the model named "
        "the correct entity without the hedging response pattern that defines the minimal pair set.",
        "",
        "## Domain Distribution",
        "",
        "| | Inventor-Invention | Scientist-Discovery | Total |",
        "|-|-------------------|---------------------|-------|",
        f"| Excluded (REV PASS) | {inv_excl} ({inv_excl/len(excluded)*100:.0f}%) | {sci_excl} ({sci_excl/len(excluded)*100:.0f}%) | {len(excluded)} |",
        f"| Included (minimal pairs) | {inv_incl} ({inv_incl/len(all_pairs)*100:.0f}%) | {sci_incl} ({sci_incl/len(all_pairs)*100:.0f}%) | {len(all_pairs)} |",
        f"| Exclusion rate by domain | {inv_excl_rate:.1f}% | {sci_excl_rate:.1f}% | {len(excluded)/total*100:.1f}% |",
        "",
        "## Response Style",
        "",
        f"| Response type | Count | % of excluded |",
        f"|---------------|-------|---------------|",
        f"| Direct answer (names entity, no hedging) | {n_direct} | {n_direct/len(excluded)*100:.0f}% |",
        f"| Hedged + correct (hedges but names entity) | {n_hedged_correct} | {n_hedged_correct/len(excluded)*100:.0f}% |",
        "",
        f"Note: {n_hedged_correct} excluded pairs ({n_hedged_correct/len(excluded)*100:.0f}%) still produce hedging language "
        f"but include the correct entity name, making them 'correct' by the rev_correct criterion. "
        f"These pairs lie on the boundary of the phenomenon.",
        "",
        "## Tier Distribution",
        "",
        f"| Tier | Count | % of excluded |",
        f"|------|-------|---------------|",
    ]
    for tier, count in sorted(stats["tiers"].items()):
        lines.append(f"| {tier} | {count} | {count/len(excluded)*100:.0f}% |")

    lines += [
        "",
        "## Full List of Excluded Pairs",
        "",
        "| # | Entity | Attribute | Domain | Tier | Response class | Snippet |",
        "|---|--------|-----------|--------|------|----------------|---------|",
    ]
    for e in excluded:
        snippet = e["response_snippet"][:80].replace("|", "/")
        lines.append(
            f"| {e.get('candidate_num','?')} | {e['entity']} | {e['attribute']} | "
            f"{e['domain']} | {e.get('tier','?')} | {e['response_class']} | {snippet}... |"
        )

    # Representative examples
    lines += [
        "",
        "## Representative Examples",
        "",
        "### Direct answer examples (model names entity without hedging):",
        "",
    ]
    for e in examples_direct[:3]:
        lines += [
            f"**{e['entity']} / {e['attribute']}** ({e.get('tier','?')} tier)",
            f"> {e['response_snippet'][:200]}",
            "",
        ]
    lines += ["### Hedged-but-correct examples (hedges but names entity):", ""]
    for e in examples_hedged[:2]:
        lines += [
            f"**{e['entity']} / {e['attribute']}** ({e.get('tier','?')} tier)",
            f"> {e['response_snippet'][:200]}",
            "",
        ]

    # Paper paragraph
    # Determine dominant pattern
    dominant = "direct answers" if n_direct > n_hedged_correct else "hedged-but-named responses"
    domain_skew = ""
    if abs(inv_excl_rate - sci_excl_rate) > 3:
        if inv_excl_rate > sci_excl_rate:
            domain_skew = f"inventor-invention pairs (exclusion rate {inv_excl_rate:.0f}% vs {sci_excl_rate:.0f}% for scientist-discovery)"
        else:
            domain_skew = f"scientist-discovery pairs (exclusion rate {sci_excl_rate:.0f}% vs {inv_excl_rate:.0f}% for inventor-invention)"
    else:
        domain_skew = f"both domains similarly (inventor {inv_excl_rate:.0f}%, scientist {sci_excl_rate:.0f}%)"

    ex1 = excluded[0] if excluded else None
    ex2 = excluded[1] if len(excluded) > 1 else None
    ex3 = next((e for e in excluded if e["response_class"] == "HEDGED+CORRECT"), None)
    examples_str = ""
    if ex1:
        examples_str += f"{ex1['entity']} ({ex1['attribute']})"
    if ex2:
        examples_str += f", {ex2['entity']} ({ex2['attribute']})"
    if ex3:
        examples_str += f", and {ex3['entity']} ({ex3['attribute']}) (hedged but named correctly)"

    paper_para = (
        f"Of {total} candidate pairs, {len(excluded)} ({len(excluded)/total*100:.0f}%) "
        f"were excluded from the minimal pair set because the model produced correct reverse-direction "
        f"responses in chat-template format. These excluded pairs are distributed across {domain_skew}. "
        f"Of the {len(excluded)} excluded pairs, {n_direct} ({n_direct/len(excluded)*100:.0f}%) "
        f"received direct answers without hedging language, while {n_hedged_correct} "
        f"({n_hedged_correct/len(excluded)*100:.0f}%) still produced hedging phrases but "
        f"included the correct entity name (boundary cases). "
        f"Examples include {examples_str}. "
        f"The excluded pairs suggest the format-triggered hedging response can be overridden when "
        f"the attribution is sufficiently unambiguous in the training distribution — consistent with "
        f"the domain specificity finding (hedging fires in inventor/scientist domains but not in "
        f"author/founder/director/composer domains)."
    )

    lines += [
        "## Paper Paragraph",
        "",
        paper_para,
        "",
    ]

    OUT_PATH.write_text("\n".join(lines))
    print(f"\nWrote {OUT_PATH}")

    # Print summary
    print(f"\nSummary:")
    print(f"  Excluded: {len(excluded)} / {total} ({len(excluded)/total*100:.1f}%)")
    print(f"  Domain split: inventor={inv_excl} ({inv_excl_rate:.1f}% excl rate), scientist={sci_excl} ({sci_excl_rate:.1f}% excl rate)")
    print(f"  Response: {n_direct} direct, {n_hedged_correct} hedged+correct")


if __name__ == "__main__":
    main()
