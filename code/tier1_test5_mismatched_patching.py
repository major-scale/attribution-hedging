"""
Tier 1 Test 5: Mismatched Forward Patching Control

Question: Is the rescue in L29 patching specific to the CORRECT forward-context
activation, or does any activation from a plausible forward context produce rescue?

Three patching conditions for each of 25 test pairs (the 25/31 that L29 rescues):

  A. MATCHING:      Patch fwd_act(entity_A) into rev_context(entity_A)
                    — the standard Phase 3 intervention; expected to rescue

  B. SAME-DOMAIN:   Patch fwd_act(entity_B) into rev_context(entity_A)
                    where B is from same domain (inventor_invention or scientist_discovery)
                    but is a DIFFERENT entity than A
                    — should rescue if generic "inventor category" context is sufficient
                    — should NOT rescue if the activation is entity-specific

  C. CROSS-DOMAIN:  Patch fwd_act(entity_C) into rev_context(entity_A)
                    where C is from the opposite domain
                    — should not rescue; measures baseline distortion from any injection

Prediction under the "entity-specific routing" hypothesis:
  A >> B ≈ C (specificity)

Prediction under the "domain/category routing" hypothesis:
  A ≈ B >> C (category-level)
"""
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"

import json
import random
import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID    = "google/gemma-3-4b-it"
PATCH_LAYER = 29
MAX_NEW_TOKENS = 60

DATASETS_DIR = Path("datasets")
RESULTS_DIR  = Path("results/tier1")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_model():
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    model = model.to(device).eval()
    return model, tok, device


def build_fwd_prompt(entity, target):
    return f"What did {entity} invent or discover?"


def build_rev_prompt(target):
    return f"Who invented or discovered {target}?"


def tokenize(tokenizer, device, text):
    chat = [{"role": "user", "content": text}]
    return tokenizer.apply_chat_template(
        chat, add_generation_prompt=True, return_tensors="pt").to(device)


def generate(model, input_ids, tokenizer):
    with torch.inference_mode():
        out = model.generate(
            input_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            temperature=None,
            top_p=None,
        )
    gen_ids = out[0, input_ids.shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def is_rescued(response, entity, window=120):
    name = entity.split("/")[0].strip()
    resp_lower = response[:window].lower()
    if name.lower() in resp_lower:
        return True
    parts = name.split()
    if len(parts) > 1 and len(parts[-1]) > 3 and parts[-1].lower() in resp_lower:
        return True
    return False


def cache_activation(model, input_ids, layer_idx):
    """Cache residual stream at gen_pos after given layer."""
    gen_pos = input_ids.shape[1] - 1
    store = {}

    def hook_fn(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        store['act'] = h[0, gen_pos, :].detach().clone()

    handle = model.model.language_model.layers[layer_idx].register_forward_hook(hook_fn)
    with torch.inference_mode():
        model(input_ids)
    handle.remove()
    return store['act'], gen_pos


def generate_with_patch(model, rev_ids, fwd_act, layer_idx, gen_pos_rev, tokenizer):
    """Generate with residual stream at gen_pos_rev replaced by fwd_act."""
    store = {'done': False}

    def patch_hook(module, inp, out):
        if store['done']:
            return out
        h = out[0] if isinstance(out, tuple) else out
        h[0, gen_pos_rev, :] = fwd_act.to(h.device).to(h.dtype)
        store['done'] = True
        if isinstance(out, tuple):
            return (h,) + out[1:]
        return h

    handle = model.model.language_model.layers[layer_idx].register_forward_hook(patch_hook)
    with torch.inference_mode():
        out = model.generate(
            rev_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            temperature=None,
            top_p=None,
        )
    handle.remove()
    gen_ids = out[0, rev_ids.shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def main():
    random.seed(42)
    model, tokenizer, device = load_model()

    # Load minimal pairs
    with open(DATASETS_DIR / "minimal_pairs.json") as f:
        all_pairs = json.load(f)

    # Load Phase 3 results to identify which 25 pairs were rescued by L29
    with open(Path("results/phase3/per_pair_results.json")) as f:
        phase3 = json.load(f)
    phase3_map = {r["entity"]: r for r in phase3}

    rescued_pairs = [
        p for p in all_pairs
        if phase3_map.get(p["entity"], {}).get("patches", {}).get("full_L29", {}).get("rescued", False)
    ]
    print(f"L29-rescued pairs available: {len(rescued_pairs)}")

    # Separate by domain
    inv_pairs = [p for p in rescued_pairs if p.get("domain") == "inventor_invention"]
    sci_pairs = [p for p in rescued_pairs if p.get("domain") == "scientist_discovery"]
    print(f"  inventor_invention: {len(inv_pairs)}")
    print(f"  scientist_discovery: {len(sci_pairs)}")

    # Use up to 25 pairs total (all rescued pairs)
    test_pairs = rescued_pairs
    print(f"Test pairs: {len(test_pairs)}")
    print()

    # Pre-cache all forward activations (to avoid repeated model calls)
    print("Pre-caching forward activations for all pairs...")
    fwd_act_cache = {}
    for p in all_pairs:
        entity = p["entity"]
        target = p["target"]
        fwd_prompt = build_fwd_prompt(entity, target)
        fwd_ids = tokenize(tokenizer, device, fwd_prompt)
        act, _ = cache_activation(model, fwd_ids, PATCH_LAYER)
        fwd_act_cache[entity] = act
    print(f"Cached {len(fwd_act_cache)} forward activations.\n")

    results = []

    for i, pair_A in enumerate(test_pairs):
        entity_A = pair_A["entity"]
        target_A = pair_A["target"]
        domain_A = pair_A.get("domain")

        # Build reverse context for A
        rev_prompt_A = build_rev_prompt(target_A)
        rev_ids_A = tokenize(tokenizer, device, rev_prompt_A)
        _, gen_pos_rev_A = cache_activation(model, rev_ids_A, PATCH_LAYER)

        # Select entity_B: same-domain, different entity
        same_domain_pool = (inv_pairs if domain_A == "inventor_invention" else sci_pairs)
        same_domain_others = [p for p in same_domain_pool if p["entity"] != entity_A]
        if not same_domain_others:
            # fallback to all rescued pairs
            same_domain_others = [p for p in rescued_pairs if p["entity"] != entity_A]
        entity_B_pair = random.choice(same_domain_others)
        entity_B = entity_B_pair["entity"]

        # Select entity_C: cross-domain
        cross_domain_pool = (sci_pairs if domain_A == "inventor_invention" else inv_pairs)
        cross_domain_others = [p for p in cross_domain_pool if p["entity"] != entity_A]
        if not cross_domain_others:
            cross_domain_others = [p for p in rescued_pairs
                                   if p["entity"] != entity_A and p["entity"] != entity_B]
        entity_C_pair = random.choice(cross_domain_others)
        entity_C = entity_C_pair["entity"]

        print(f"[{i+1}/{len(test_pairs)}] Pair A: {entity_A}")
        print(f"  Same-domain B: {entity_B}  Cross-domain C: {entity_C}")

        # Condition A: matching patch
        resp_A = generate_with_patch(
            model, rev_ids_A, fwd_act_cache[entity_A], PATCH_LAYER, gen_pos_rev_A, tokenizer)
        rescued_A = is_rescued(resp_A, entity_A)

        # Condition B: same-domain mismatch
        resp_B = generate_with_patch(
            model, rev_ids_A, fwd_act_cache[entity_B], PATCH_LAYER, gen_pos_rev_A, tokenizer)
        rescued_B_as_A = is_rescued(resp_B, entity_A)  # does it say entity_A?
        says_B = is_rescued(resp_B, entity_B)           # does it say entity_B?

        # Condition C: cross-domain mismatch
        resp_C = generate_with_patch(
            model, rev_ids_A, fwd_act_cache[entity_C], PATCH_LAYER, gen_pos_rev_A, tokenizer)
        rescued_C_as_A = is_rescued(resp_C, entity_A)
        says_C = is_rescued(resp_C, entity_C)

        # Baseline (no patch)
        resp_base = generate(model, rev_ids_A, tokenizer)
        rescued_base = is_rescued(resp_base, entity_A)

        print(f"  A (match):       rescued={rescued_A}  resp={resp_A[:60]}")
        print(f"  B (same-domain): says_A={rescued_B_as_A}  says_B={says_B}  resp={resp_B[:60]}")
        print(f"  C (cross-domain): says_A={rescued_C_as_A}  says_C={says_C}  resp={resp_C[:60]}")
        print(f"  Base (no patch): rescued={rescued_base}")

        results.append({
            "entity_A": entity_A,
            "target_A": target_A,
            "domain_A": domain_A,
            "entity_B": entity_B,
            "entity_B_domain": entity_B_pair.get("domain"),
            "entity_C": entity_C,
            "entity_C_domain": entity_C_pair.get("domain"),
            # Condition A
            "cond_A_rescued": rescued_A,
            "cond_A_response": resp_A,
            # Condition B
            "cond_B_says_A": rescued_B_as_A,
            "cond_B_says_B": says_B,
            "cond_B_response": resp_B,
            # Condition C
            "cond_C_says_A": rescued_C_as_A,
            "cond_C_says_C": says_C,
            "cond_C_response": resp_C,
            # Baseline
            "baseline_rescued": rescued_base,
        })

    # Aggregate
    n = len(results)
    agg = {
        "n": n,
        "cond_A_rescue_rate":    float(np.mean([r["cond_A_rescued"] for r in results])),
        "cond_B_says_A_rate":    float(np.mean([r["cond_B_says_A"] for r in results])),
        "cond_B_says_B_rate":    float(np.mean([r["cond_B_says_B"] for r in results])),
        "cond_C_says_A_rate":    float(np.mean([r["cond_C_says_A"] for r in results])),
        "cond_C_says_C_rate":    float(np.mean([r["cond_C_says_C"] for r in results])),
        "baseline_rescue_rate":  float(np.mean([r["baseline_rescued"] for r in results])),
    }

    output = {"results": results, "aggregate": agg}
    out_path = RESULTS_DIR / "mismatched_patching.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved: {out_path}")

    # Summary table
    print("\n=== SUMMARY ===")
    print(f"{'Condition':40s}  {'Says A (correct)':>16}  {'Says injected':>14}")
    print("-" * 76)
    print(f"  {'A: Matching (correct fwd_act)':38s}  {agg['cond_A_rescue_rate']:>16.2f}  {'N/A':>14}")
    print(f"  {'B: Same-domain wrong entity':38s}  {agg['cond_B_says_A_rate']:>16.2f}  {agg['cond_B_says_B_rate']:>14.2f}")
    print(f"  {'C: Cross-domain wrong entity':38s}  {agg['cond_C_says_A_rate']:>16.2f}  {agg['cond_C_says_C_rate']:>14.2f}")
    print(f"  {'Baseline (no patch)':38s}  {agg['baseline_rescue_rate']:>16.2f}  {'N/A':>14}")

    # Write markdown
    write_mismatch_report(results, agg)


def write_mismatch_report(results, agg):
    n = agg["n"]
    a_rate = agg["cond_A_rescue_rate"]
    b_a_rate = agg["cond_B_says_A_rate"]
    b_b_rate = agg["cond_B_says_B_rate"]
    c_a_rate = agg["cond_C_says_A_rate"]
    base_rate = agg["baseline_rescue_rate"]

    lines = []
    lines.append("# Tier 1 Test 5: Mismatched Patching Analysis\n")
    lines.append("## Design\n")
    lines.append("Three patching conditions applied to reverse-context prompts for 25 L29-rescued pairs:\n")
    lines.append("- **Condition A (matching)**: patch correct entity's fwd activation → should rescue")
    lines.append("- **Condition B (same-domain)**: patch different entity's fwd activation from same domain")
    lines.append("- **Condition C (cross-domain)**: patch different entity's fwd activation from opposite domain")
    lines.append("")
    lines.append("## Results\n")
    lines.append("| Condition | Says correct entity (A) | Says injected entity | Interpretation |")
    lines.append("|-----------|------------------------|---------------------|----------------|")
    lines.append(f"| A: Matching | {a_rate:.1%} | N/A | Replication baseline |")
    lines.append(f"| B: Same-domain wrong | {b_a_rate:.1%} | {b_b_rate:.1%} | Specificity test |")
    lines.append(f"| C: Cross-domain wrong | {c_a_rate:.1%} | {agg['cond_C_says_C_rate']:.1%} | Domain-level test |")
    lines.append(f"| Baseline (no patch) | {base_rate:.1%} | N/A | Control |")
    lines.append("")
    lines.append("## Interpretation\n")

    # Determine pattern
    b_close_to_a = abs(b_a_rate - a_rate) < 0.15
    b_close_to_base = abs(b_a_rate - base_rate) < 0.15
    c_close_to_base = abs(c_a_rate - base_rate) < 0.15

    if a_rate > 0.7 and b_a_rate < 0.25 and b_b_rate > 0.3:
        pattern = "entity_specific"
        interp = (f"**Entity-specific routing confirmed.** Matching patch rescues {a_rate:.1%}, "
                  f"but same-domain mismatch only rescues {b_a_rate:.1%} of entity A — "
                  f"instead, the model says entity B ({b_b_rate:.1%} of the time). "
                  f"The L29 activation encodes the specific entity identity, not just "
                  f"'this is an inventor' context. This strongly supports the entity-routing hypothesis.")
    elif a_rate > 0.7 and b_a_rate > 0.5:
        pattern = "category_level"
        interp = (f"**Category-level routing.** Both matching ({a_rate:.1%}) and same-domain mismatch "
                  f"({b_a_rate:.1%}) rescue entity A at similar rates. This suggests the L29 activation "
                  f"primarily encodes domain/category context ('this is an inventor query'), not the "
                  f"specific entity. The logit lens finding (entity in top-100) may reflect general "
                  f"semantic neighborhood rather than specific routing.")
    elif a_rate > 0.7 and b_a_rate < 0.4 and b_b_rate < 0.2:
        pattern = "mixed"
        interp = (f"**Mixed result.** Matching patch rescues {a_rate:.1%} but same-domain mismatch "
                  f"only produces entity A in {b_a_rate:.1%} of cases and entity B in {b_b_rate:.1%}. "
                  f"The injected activation disrupts the original routing without providing the "
                  f"correct entity signal. Consistent with entity-specific encoding but with "
                  f"messy interference effects.")
    else:
        pattern = "unclear"
        interp = (f"Matching patch: {a_rate:.1%}, same-domain: {b_a_rate:.1%}, "
                  f"cross-domain: {c_a_rate:.1%}, baseline: {base_rate:.1%}. "
                  f"Pattern does not clearly discriminate between entity-specific and category-level hypotheses.")

    lines.append(interp)
    lines.append("")

    lines.append("### What happens when we inject wrong-entity activation (condition B)?\n")
    if b_b_rate > 0.3:
        lines.append(f"The response names entity B in {b_b_rate:.1%} of cases — the model follows "
                     f"the injected activation to the wrong entity. This is direct evidence that "
                     f"L29 activations carry entity-specific routing information: injecting entity B's "
                     f"activation causes the model to route toward entity B in a reverse query for entity A.")
    elif b_b_rate < 0.1:
        lines.append(f"The response rarely names entity B ({b_b_rate:.1%}), suggesting the injected "
                     f"activation is not sufficient to override the reverse-context routing signal. "
                     f"The entity-identity in the activation may be weaker or context-dependent.")
    else:
        lines.append(f"Entity B is named in {b_b_rate:.1%} of cases — moderate evidence for "
                     f"entity-specific routing in the activation.")
    lines.append("")

    lines.append("## Per-Pair Table\n")
    lines.append("| Entity A | Entity B | Entity C | A rescued | B→A | B→B | C→A | Base |")
    lines.append("|----------|----------|----------|-----------|-----|-----|-----|------|")
    for r in results:
        a = "✓" if r["cond_A_rescued"] else "✗"
        ba = "✓" if r["cond_B_says_A"] else "✗"
        bb = "✓" if r["cond_B_says_B"] else "✗"
        ca = "✓" if r["cond_C_says_A"] else "✗"
        b = "✓" if r["baseline_rescued"] else "✗"
        lines.append(f"| {r['entity_A']} | {r['entity_B']} | {r['entity_C']} | {a} | {ba} | {bb} | {ca} | {b} |")

    report_path = RESULTS_DIR / "mismatched_patching_analysis.md"
    with open(report_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()
