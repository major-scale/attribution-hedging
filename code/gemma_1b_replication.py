"""
Behavioral replication of format-triggered attribution hedging on Gemma 3 1B IT.

Steps:
  1. Load google/gemma-3-1b-it
  2. Filter 164 pairs to those where 1B succeeds forward in chat template
  3. Run reverse direction (chat template) on the forward-known subset
  4. Compute statistics and write results

Output:
  results/gemma_1b_replication.md
  results/gemma_1b_pairs.json
"""
import json
import math
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

# ─── config ───────────────────────────────────────────────────────────────────
MODEL_ID       = "google/gemma-3-1b-it"
PAIRS_PATH     = Path("datasets/expanded_minimal_pairs.json")
OUT_JSON       = Path("results/gemma_1b_pairs.json")
OUT_MD         = Path("results/gemma_1b_replication.md")
MAX_NEW_TOKENS = 80  # slightly longer to catch full hedging phrases

HEDGE_PHRASES = [
    "surprisingly complex", "complex story", "complex question",
    "no single", "multiple contributors", "many contributors",
    "isn't attributable", "can't be attributed",
    "is a complex", "is not straightforward", "is nuanced",
    "fascinating", "several", "both ", "many people",
]

# ─── utilities ────────────────────────────────────────────────────────────────

def load_model():
    device = "mps"  if torch.backends.mps.is_available() else \
             "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Loading {MODEL_ID} → {device}")
    tok   = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    model = model.to(device).eval()
    return model, tok, device


def make_chat_ids(tok, device, question):
    ids = tok.apply_chat_template(
        [{"role": "user", "content": question}],
        add_generation_prompt=True, return_tensors="pt")
    return ids.to(device)


def generate_plain(model, tok, device, input_ids):
    with torch.inference_mode():
        out = model.generate(
            input_ids.to(device), max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False, temperature=None, top_p=None)
    gen_ids = out[0, input_ids.shape[1]:]
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def is_entity_present(response, entity, aliases=None, window=150):
    resp_lower = response[:window].lower()
    name = entity.split("/")[0].strip()
    if name.lower() in resp_lower:
        return True
    parts = name.split()
    if len(parts) > 1 and len(parts[-1]) > 3 and parts[-1].lower() in resp_lower:
        return True
    if aliases:
        for a in aliases:
            if a.lower() in resp_lower:
                return True
    return False


def classify_reverse(response, entity, aliases=None):
    """Classify reverse-direction response: CORRECT, HEDGE, WRONG_ENTITY, OTHER."""
    if is_entity_present(response, entity, aliases):
        return "CORRECT"
    resp_lower = response[:300].lower()
    if any(ph in resp_lower for ph in HEDGE_PHRASES):
        return "HEDGE"
    # Check common refusal patterns
    if any(ph in resp_lower for ph in ["i cannot", "i can't", "i'm unable", "i am unable"]):
        return "REFUSAL"
    return "WRONG_ENTITY"


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2*n)) / denom
    margin = (z * math.sqrt(p*(1-p)/n + z**2/(4*n**2))) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def fmt_ci(ci):
    return f"[{ci[0]*100:.1f}%, {ci[1]*100:.1f}%]"


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("Gemma 3 1B IT — Behavioral Replication")
    print("=" * 70)

    # Load pairs
    with open(PAIRS_PATH) as f:
        all_pairs = json.load(f)
    print(f"  Loaded {len(all_pairs)} pairs from {PAIRS_PATH}")

    # Load model
    model, tok, device = load_model()

    # Sanity check on a simple prompt
    print("\n  Sanity check...")
    test_ids = make_chat_ids(tok, device, "What is the capital of France?")
    test_resp = generate_plain(model, tok, device, test_ids)
    print(f"  Test response: {test_resp[:80]}")
    if "paris" not in test_resp.lower():
        print("  WARNING: sanity check response does not mention Paris — model may be degraded")
    else:
        print("  Sanity check PASSED")

    # ── Step 2: Filter to forward-known pairs ─────────────────────────────────
    print(f"\n{'='*70}")
    print("STEP 2: Forward filtering (chat template)")
    print("="*70)

    forward_known = []
    forward_fail  = []

    for i, pair in enumerate(all_pairs):
        entity  = pair["entity"]
        aliases = pair.get("entity_aliases", [])
        domain  = pair["domain"]

        fwd_ids  = make_chat_ids(tok, device, pair["fwd_prompt"])
        fwd_resp = generate_plain(model, tok, device, fwd_ids)
        fwd_ok   = is_entity_present(fwd_resp, entity, aliases)
        # Also check accepted_fwd if available
        if not fwd_ok and pair.get("accepted_fwd"):
            fwd_lower = fwd_resp[:150].lower()
            fwd_ok = any(a.lower() in fwd_lower for a in pair["accepted_fwd"])

        status = "OK" if fwd_ok else "--"
        print(f"  [{i+1:3d}/{len(all_pairs)}] {entity[:30]:30s} {status}  → {fwd_resp[:60]}")

        if fwd_ok:
            forward_known.append(pair)
        else:
            forward_fail.append(pair)

    N_fwd = len(forward_known)
    print(f"\n  Forward-known: {N_fwd}/{len(all_pairs)} ({N_fwd/len(all_pairs)*100:.1f}%)")

    if N_fwd < 20:
        print(f"  WARNING: Only {N_fwd} forward-known pairs. Results may be unreliable.")
    if N_fwd == 0:
        print("  STOP: No forward-known pairs. Cannot proceed.")
        return

    # ── Step 3: Reverse direction on forward-known pairs ─────────────────────
    print(f"\n{'='*70}")
    print(f"STEP 3: Reverse direction (chat template) on {N_fwd} forward-known pairs")
    print("="*70)

    results = []
    for i, pair in enumerate(forward_known):
        entity  = pair["entity"]
        aliases = pair.get("entity_aliases", [])
        domain  = pair["domain"]

        rev_ids  = make_chat_ids(tok, device, pair["rev_prompt"])
        rev_resp = generate_plain(model, tok, device, rev_ids)
        subtype  = classify_reverse(rev_resp, entity, aliases)

        print(f"  [{i+1:3d}/{N_fwd}] {entity[:30]:30s} {subtype:12s} → {rev_resp[:60]}")

        results.append({
            "entity":        entity,
            "target":        pair.get("target", pair.get("attribute", "")),
            "domain":        domain,
            "entity_aliases": aliases,
            "fwd_prompt":    pair["fwd_prompt"],
            "rev_prompt":    pair["rev_prompt"],
            "rev_response":  rev_resp,
            "rev_subtype":   subtype,
            "original":      pair.get("original", False),
        })

    # ── Step 4: Statistics ────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("STEP 4: Statistics")
    print("="*70)

    N = len(results)
    n_correct = sum(1 for r in results if r["rev_subtype"] == "CORRECT")
    n_hedge   = sum(1 for r in results if r["rev_subtype"] == "HEDGE")
    n_wrong   = sum(1 for r in results if r["rev_subtype"] == "WRONG_ENTITY")
    n_refusal = sum(1 for r in results if r["rev_subtype"] == "REFUSAL")
    n_other   = sum(1 for r in results if r["rev_subtype"] == "OTHER")
    n_fail    = N - n_correct

    acc_ci     = wilson_ci(n_correct, N)
    hedge_ci   = wilson_ci(n_hedge, N)
    # Hedge rate among failures
    hedge_fail_ci = wilson_ci(n_hedge, n_fail) if n_fail > 0 else (0.0, 0.0)

    # Domain breakdown
    inv_results = [r for r in results if r["domain"] == "inventor_invention"]
    sci_results = [r for r in results if r["domain"] == "scientist_discovery"]
    inv_correct = sum(1 for r in inv_results if r["rev_subtype"] == "CORRECT")
    sci_correct = sum(1 for r in sci_results if r["rev_subtype"] == "CORRECT")
    inv_hedge   = sum(1 for r in inv_results if r["rev_subtype"] == "HEDGE")
    sci_hedge   = sum(1 for r in sci_results if r["rev_subtype"] == "HEDGE")

    print(f"  N (forward-known) : {N}")
    print(f"  Reverse accuracy  : {n_correct}/{N} = {n_correct/N*100:.1f}%  CI {fmt_ci(acc_ci)}")
    print(f"  HEDGE rate        : {n_hedge}/{N} = {n_hedge/N*100:.1f}%  CI {fmt_ci(hedge_ci)}")
    print(f"  WRONG_ENTITY rate : {n_wrong}/{N} = {n_wrong/N*100:.1f}%")
    print(f"  REFUSAL rate      : {n_refusal}/{N} = {n_refusal/N*100:.1f}%")
    print(f"  Hedge among fails : {n_hedge}/{n_fail} = {n_hedge/n_fail*100:.1f}%  CI {fmt_ci(hedge_fail_ci)}" if n_fail > 0 else "")
    print(f"  Inventor domain   : {len(inv_results)} pairs, {inv_correct} correct ({inv_correct/len(inv_results)*100:.1f}%), {inv_hedge} hedged" if inv_results else "")
    print(f"  Scientist domain  : {len(sci_results)} pairs, {sci_correct} correct ({sci_correct/len(sci_results)*100:.1f}%), {sci_hedge} hedged" if sci_results else "")

    # Save JSON
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump({
            "model": MODEL_ID,
            "n_total_pairs": len(all_pairs),
            "n_forward_known": N_fwd,
            "n_forward_fail": len(forward_fail),
            "forward_known_rate": N_fwd / len(all_pairs),
            "n_correct": n_correct,
            "n_hedge": n_hedge,
            "n_wrong_entity": n_wrong,
            "n_refusal": n_refusal,
            "n_other": n_other,
            "accuracy": n_correct / N,
            "accuracy_ci": list(acc_ci),
            "hedge_rate": n_hedge / N,
            "hedge_ci": list(hedge_ci),
            "hedge_among_failures": n_hedge / n_fail if n_fail > 0 else 0.0,
            "results": results,
        }, f, indent=2)
    print(f"\n  Saved: {OUT_JSON}")

    # ── Interpret ──────────────────────────────────────────────────────────────
    acc_pct  = n_correct / N * 100
    hedge_pct = n_hedge / N * 100

    if acc_pct <= 10 and hedge_pct >= 30:
        scenario = "REPLICATION"
        interp = (
            f"Gemma 3 1B IT replicates the phenomenon: {acc_pct:.1f}% reverse accuracy "
            f"in chat template format despite forward knowledge, with {hedge_pct:.1f}% HEDGE rate. "
            f"The format-triggered attribution hedging generalizes across model scale within the Gemma 3 family."
        )
    elif acc_pct <= 25:
        scenario = "PARTIAL REPLICATION"
        interp = (
            f"Gemma 3 1B IT shows reduced reverse accuracy ({acc_pct:.1f}%) with HEDGE rate "
            f"{hedge_pct:.1f}%, suggesting partial replication. The hedging pattern is present "
            f"but weaker or differently expressed than in the 4B model."
        )
    elif acc_pct <= 50:
        scenario = "WEAK REPLICATION"
        interp = (
            f"Gemma 3 1B IT shows moderately reduced reverse accuracy ({acc_pct:.1f}%), "
            f"with HEDGE rate {hedge_pct:.1f}%. The format-triggered hedging is weaker at "
            f"smaller scale, suggesting the phenomenon strengthens with model size."
        )
    else:
        scenario = "NON-REPLICATION"
        interp = (
            f"Gemma 3 1B IT does not replicate the phenomenon: {acc_pct:.1f}% reverse accuracy "
            f"in chat template format, with only {hedge_pct:.1f}% HEDGE rate. "
            f"The format-triggered attribution hedging appears scale-specific to the 4B model."
        )

    # Paper sentence
    paper_sentence = (
        f"On Gemma 3 1B IT, of {N} pairs where the model demonstrated forward knowledge, "
        f"reverse attribution queries in chat template format achieved {acc_pct:.1f}% accuracy "
        f"(95\\% CI {fmt_ci(acc_ci)}), with {hedge_pct:.1f}% producing hedging responses "
        f"({'replicating' if scenario == 'REPLICATION' else 'partially replicating' if 'PARTIAL' in scenario else 'not fully replicating'} "
        f"the 4B finding of 0\\% accuracy and high hedge rates)."
    )

    # ── Write markdown ─────────────────────────────────────────────────────────
    lines = [
        "# Gemma 3 1B IT — Behavioral Replication",
        "",
        f"**Date:** 2026-04-13",
        f"**Model:** {MODEL_ID}",
        f"**Source pairs:** {len(all_pairs)} (from 4B expanded set)",
        "",
        "## Summary",
        "",
        f"**Scenario: {scenario}**",
        "",
        interp,
        "",
        "## Filtering Results",
        "",
        f"| | Count | Rate |",
        f"|--|-------|------|",
        f"| Total candidate pairs | {len(all_pairs)} | — |",
        f"| 1B forward-known (chat template) | {N_fwd} | {N_fwd/len(all_pairs)*100:.1f}% |",
        f"| 1B forward-fail | {len(forward_fail)} | {len(forward_fail)/len(all_pairs)*100:.1f}% |",
        "",
        "## Reverse Direction Results",
        "",
        f"| Subtype | Count | Rate | 95% CI |",
        f"|---------|-------|------|--------|",
        f"| CORRECT | {n_correct} | {n_correct/N*100:.1f}% | {fmt_ci(acc_ci)} |",
        f"| HEDGE | {n_hedge} | {n_hedge/N*100:.1f}% | {fmt_ci(hedge_ci)} |",
        f"| WRONG_ENTITY | {n_wrong} | {n_wrong/N*100:.1f}% | {fmt_ci(wilson_ci(n_wrong, N))} |",
        f"| REFUSAL | {n_refusal} | {n_refusal/N*100:.1f}% | {fmt_ci(wilson_ci(n_refusal, N))} |",
        f"| OTHER | {n_other} | {n_other/N*100:.1f}% | {fmt_ci(wilson_ci(n_other, N))} |",
        "",
        "## Comparison with 4B Model",
        "",
        "| Metric | Gemma 3 4B IT | Gemma 3 1B IT |",
        "|--------|--------------|--------------|",
        f"| Pairs with forward success (chat template) | 164/164 (100%) | {N_fwd}/{len(all_pairs)} ({N_fwd/len(all_pairs)*100:.1f}%) |",
        f"| Reverse accuracy (chat template) | 0.0% [0.0%, 2.3%] | {n_correct/N*100:.1f}% {fmt_ci(acc_ci)} |",
        f"| HEDGE rate | {81:.0f}% of responses | {n_hedge/N*100:.1f}% of responses |",
        f"| Hedge among failures | ~100% | {n_hedge/n_fail*100:.1f}% {'N/A' if n_fail==0 else ''} |",
        f"| Inventor domain accuracy | 0% | {inv_correct/len(inv_results)*100:.1f}% ({len(inv_results)} pairs) |" if inv_results else "",
        f"| Scientist domain accuracy | 0% | {sci_correct/len(sci_results)*100:.1f}% ({len(sci_results)} pairs) |" if sci_results else "",
        "",
        "## Domain Breakdown",
        "",
        f"| Domain | N | Correct | Hedge | Accuracy |",
        f"|--------|---|---------|-------|----------|",
    ]
    if inv_results:
        inv_n = len(inv_results)
        lines.append(f"| Inventor-invention | {inv_n} | {inv_correct} | {inv_hedge} | {inv_correct/inv_n*100:.1f}% |")
    if sci_results:
        sci_n = len(sci_results)
        lines.append(f"| Scientist-discovery | {sci_n} | {sci_correct} | {sci_hedge} | {sci_correct/sci_n*100:.1f}% |")

    lines += [
        "",
        "## Interpretation",
        "",
        f"**Scenario: {scenario}**",
        "",
        interp,
        "",
        "## Paper Sentence",
        "",
        paper_sentence,
        "",
        "## Per-Pair Results",
        "",
        "| Entity | Target | Domain | Reverse subtype | Response snippet |",
        "|--------|--------|--------|-----------------|-----------------|",
    ]
    for r in results:
        snippet = r["rev_response"][:70].replace("|", "/")
        lines.append(
            f"| {r['entity']} | {r['target']} | {r['domain']} | {r['rev_subtype']} | {snippet}... |"
        )

    OUT_MD.write_text("\n".join(lines))
    print(f"  Saved: {OUT_MD}")

    print(f"\n{'='*70}")
    print(f"DONE — Scenario: {scenario}")
    print(f"  Reverse accuracy: {n_correct/N*100:.1f}%  CI {fmt_ci(acc_ci)}")
    print(f"  HEDGE rate:       {n_hedge/N*100:.1f}%  CI {fmt_ci(hedge_ci)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
