"""
Directional Ablation L23 — Forward-Basis Rank-k
================================================
L23 is the global (full_attention) layer between L22 (dead) and L25 (dominant).
It was not included in the act_cache.pt from v2/v3.

This script:
  1. Loads the model and extracts L23 activations at gen_pos for:
       - hedge condition: reverse queries, chat-template format
       - forward condition: forward queries, chat-template format
  2. Saves activations to results/directional_v3/l23_act_cache.pt
  3. Computes forward-basis PCA (per-pair diffs) at L23
  4. Runs rank-k ablation for k=1,2,3,5
  5. Reports rescue rates and writes analysis files

Purpose: Close the L22→L25 gap. L23 is a full_attention (global) layer.
If the hedge direction emerges at L23, rank-k rescue at L23 should be
substantial. If L23 is also dead, the representation crystallizes between
L23 and L25.

Output:
  results/directional_v3/l23_act_cache.pt
  results/directional_v3/l23_forward_basis.json
  results/directional_v3/l23_analysis.md
  results/directional_v3/forward_basis_analysis.md  (updated with L23)
"""
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"

import json
import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID       = "google/gemma-3-4b-it"
TARGET_LAYER   = 23
RANK_K_VALUES  = [1, 2, 3, 5]
MAX_NEW_TOKENS = 60

DATASETS_DIR   = Path("datasets")
OUT_DIR        = Path("results/directional_v3")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Known results from v2 and v3 (for updated complete table)
KNOWN_RESULTS = {
    # Layer: (fwd_single, rank1, rank2, rank3, rank5, cos_align)
    17: (0.097, 0.097, 0.290, 0.258, 0.097, "0.681±0.405"),
    22: (0.000, 0.097, 0.065, 0.065, 0.065, "0.757±0.332"),
    25: (0.323, 0.645, 0.548, 0.645, 0.387, "0.702±0.280"),
    29: (0.194, 0.387, 0.387, 0.419, 0.419, "0.645±0.262"),
    31: (0.032, 0.355, 0.355, 0.226, 0.226, "0.636±0.177"),
}


# ─── model helpers ────────────────────────────────────────────────────────────

def load_model():
    device = "mps" if torch.backends.mps.is_available() else \
             "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Loading {MODEL_ID} → {device}")
    tok   = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    model = model.to(device).eval()
    return model, tok, device


def make_chat_ids(tok, device, question):
    ids = tok.apply_chat_template(
        [{"role": "user", "content": question}],
        add_generation_prompt=True, return_tensors="pt"
    )
    return ids.to(device)


def is_rescued(response, entity, window=120):
    name = entity.split("/")[0].strip()
    resp_lower = response[:window].lower()
    if name.lower() in resp_lower:
        return True
    parts = name.split()
    if len(parts) > 1 and len(parts[-1]) > 3 and parts[-1].lower() in resp_lower:
        return True
    return False


def has_hedge(response):
    HEDGE_PHRASES = [
        "surprisingly complex", "complex story", "complex question",
        "no single", "multiple contributors", "many contributors",
        "isn't attributable", "can't be attributed",
    ]
    resp_lower = response[:200].lower()
    return any(ph in resp_lower for ph in HEDGE_PHRASES)


# ─── activation extraction ────────────────────────────────────────────────────

def extract_activations(model, tok, device, pairs, layer_idx, condition):
    """
    Extract residual-stream activations at gen_pos from the output of layer_idx.
    condition: "hedge" (rev_prompt, chat-template) or "forward" (fwd_prompt, chat-template)
    Returns: list of tensors, shape [d_model], one per pair (on CPU)
    """
    acts = []
    key = "rev_prompt" if condition == "hedge" else "fwd_prompt"

    for i, pair in enumerate(pairs):
        input_ids = make_chat_ids(tok, device, pair[key])
        input_len = input_ids.shape[1]
        captured  = [None]

        def hook(module, inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            # Only capture on the prefill pass (shape[1] == input_len)
            if hidden.shape[1] == input_len and captured[0] is None:
                captured[0] = hidden[0, input_len - 1, :].detach().float().cpu()

        h = model.model.language_model.layers[layer_idx].register_forward_hook(hook)
        try:
            with torch.inference_mode():
                model(input_ids)
        finally:
            h.remove()

        assert captured[0] is not None, f"Hook did not fire for pair {i}"
        acts.append(captured[0])

        if (i + 1) % 10 == 0 or (i + 1) == len(pairs):
            print(f"    {condition} [{i+1}/{len(pairs)}]")

    return acts


# ─── direction computation ────────────────────────────────────────────────────

def compute_fwd_pca(hedge_acts, forward_acts):
    """
    Compute mean-diff direction and PCA rank-k components for forward basis at L23.
    Returns: mean_dir, pca_comps, cosine_info
    """
    h = torch.stack(hedge_acts)    # [N, d_model]
    f = torch.stack(forward_acts)  # [N, d_model]

    diff     = h.mean(0) - f.mean(0)
    norm     = diff.norm()
    mean_dir = diff / (norm + 1e-10)

    diffs_pp = h - f
    norms_pp = diffs_pp.norm(dim=1, keepdim=True) + 1e-10
    cosines  = (diffs_pp / norms_pp) @ mean_dir
    cosine_info = {"mean": float(cosines.mean()), "std": float(cosines.std())}
    print(f"  L23 forward-basis cos-align: {cosine_info['mean']:.3f}±{cosine_info['std']:.3f}")

    # PCA on CPU (linalg_qr not on MPS)
    diffs_cpu = diffs_pp.cpu()
    try:
        _, _, V = torch.pca_lowrank(diffs_cpu, q=max(RANK_K_VALUES))
        pca_comps = {k: V[:, :k].T.contiguous() for k in RANK_K_VALUES}
        print(f"  PCA ok — computed rank-k for k={RANK_K_VALUES}")
    except Exception as e:
        print(f"  WARNING: PCA failed: {e}")
        pca_comps = {}

    return mean_dir, pca_comps, cosine_info


# ─── ablation ─────────────────────────────────────────────────────────────────

def generate_with_ablation(model, tok, device, input_ids, layer_idx, directions):
    """Project out rank-k directions from residual stream at gen_pos."""
    input_ids = input_ids.to(device)
    input_len = input_ids.shape[1]
    fired     = [False]

    def hook(module, inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        if hidden.shape[1] == input_len and not fired[0]:
            fired[0] = True
            hidden = hidden.clone()
            act  = hidden[0, input_len - 1, :].float()
            dirs = directions.to(device)
            if dirs.dim() == 1:
                dirs = dirs.unsqueeze(0)
            for d_vec in dirs:
                d_vec = d_vec / (d_vec.norm() + 1e-10)
                act   = act - (act @ d_vec) * d_vec
            hidden[0, input_len - 1, :] = act.to(hidden.dtype)
            return (hidden,) + out[1:] if isinstance(out, tuple) else hidden

    h = model.model.language_model.layers[layer_idx].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            out = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS,
                                 do_sample=False, temperature=None, top_p=None)
    finally:
        h.remove()

    gen_ids = out[0, input_len:]
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def run_rank_k(model, tok, device, pairs, layer_idx, pca_dirs, k_val):
    """Run rank-k ablation across all pairs. Returns (results_list, rescue_rate)."""
    label   = f"L{layer_idx} fwd rank-{k_val}"
    results = []
    for i, pair in enumerate(pairs):
        entity   = pair["entity"]
        chat_ids = make_chat_ids(tok, device, pair["rev_prompt"])
        resp     = generate_with_ablation(model, tok, device, chat_ids, layer_idx, pca_dirs)
        correct  = is_rescued(resp, entity)
        hedged   = has_hedge(resp)
        results.append({
            "entity":   entity,
            "domain":   pair.get("domain"),
            "correct":  correct,
            "hedged":   hedged,
            "response": resp,
        })
        print(f"    [{i+1}/{len(pairs)}] {entity[:25]:25s}  {'OK' if correct else '--'}  "
              f"{'hedge' if hedged else '     '}  → {resp[:50]}")

    acc = float(np.mean([r["correct"] for r in results]))
    print(f"  {label} rescue rate: {acc:.1%}  ({int(acc*len(results))}/{len(results)})")
    return results, acc


# ─── output writers ───────────────────────────────────────────────────────────

def write_l23_analysis(fwd_single_rate, rank_k_rates, cosine_info):
    """Write focused L23 analysis file."""
    lines = []
    lines.append("# L23 Forward-Basis Directional Ablation\n\n")
    lines.append(f"**Date:** 2026-04-12\n")
    lines.append(f"**Model:** Gemma 3 4B IT\n")
    lines.append(f"**Purpose:** Close the L22 (dead) → L25 (64.5%) gap. "
                 "L23 is the global (full_attention) layer between them.\n\n")

    lines.append("## Results\n\n")
    lines.append("| Metric | Value |\n")
    lines.append("|--------|-------|\n")
    lines.append(f"| Attention type | full_attention (global, is_sliding=False) |\n")
    lines.append(f"| Cos-align (fwd basis) | {cosine_info['mean']:.3f}±{cosine_info['std']:.3f} |\n")
    lines.append(f"| Fwd mean-diff (single) | {fwd_single_rate:.1%} |\n")
    for k, rate in sorted(rank_k_rates.items()):
        lines.append(f"| PCA rank-{k} | {rate:.1%} |\n")
    lines.append("\n")

    best_rank = max(rank_k_rates.items(), key=lambda x: x[1]) if rank_k_rates else (None, float("nan"))
    best_any  = max([fwd_single_rate] + list(rank_k_rates.values()))

    lines.append("## Layer Profile Context\n\n")
    lines.append("| Layer | Type | Best fwd result | Status |\n")
    lines.append("|-------|------|-----------------|--------|\n")
    lines.append("| L22 | sliding (w=1024) | 9.7% max | DEAD |\n")
    lines.append(f"| L23 | full_attention (global) | {best_any:.1%} | {'ACTIVE' if best_any > 0.20 else 'DEAD/WEAK'} |\n")
    lines.append("| L25 | sliding (w=1024) | **64.5%** rank-1 | DOMINANT |\n\n")

    lines.append("## Interpretation\n\n")
    if best_any >= 0.50:
        lines.append("**L23 is substantially active.** The hedge representation emerges at or before L23. "
                     "The jump from L22 (dead) to L25 (64.5%) is mediated by L23 — the hedge direction "
                     "is already present at this global attention layer, then further refined by L24-L25.\n\n")
        lines.append("**Paper note:** The crystallization point is L23 (global attention), with L25 "
                     "(local attention, post-L23) amplifying the representation. L22's deadness is not "
                     "simply the absence of global attention — it is the absence of L23's specific computation.\n")
    elif best_any >= 0.25:
        lines.append(f"**L23 is weakly active ({best_any:.1%}).** The hedge representation begins to "
                     "emerge at L23 but is substantially weaker than at L25 (64.5%). L25 is the dominant "
                     "crystallization point; L23 may contribute an early, weaker form of the direction.\n\n")
        lines.append("**Paper note:** The L22→L25 gap is partially mediated by L23, but L25 remains the "
                     "dominant layer. The hedge representation sharpens dramatically between L23 and L25.\n")
    else:
        lines.append(f"**L23 is essentially dead ({best_any:.1%}).** The hedge representation does not "
                     "emerge at L23 despite it being a global (full_attention) layer. The crystallization "
                     "occurs between L23 and L25, specifically within L24 (local) or at L25 itself.\n\n")
        lines.append("**Paper note:** Neither L22 (local, dead) nor L23 (global, dead) develops the hedge "
                     "representation. The hedge direction is specific to L25, not a consequence of attention "
                     "type. L25's dominance is even more L25-specific than previously understood.\n")

    return "".join(lines)


def write_updated_complete_table(l23_single, l23_rank_k, l23_cos):
    """Write updated complete table including L23."""
    ALL_LAYERS_ORDER = [17, 22, 23, 25, 29, 31]

    lines = []
    lines.append("# Forward-Basis Rank-k Ablation — Complete Layer Picture (with L23)\n\n")
    lines.append(f"**Date:** 2026-04-12\n")
    lines.append(f"**Model:** Gemma 3 4B IT\n")
    lines.append(f"**Note:** L25 from v2; L17/L22/L29/L31 from v3; L23 from l23 run.\n\n")
    lines.append("## Complete Table\n")
    lines.append("| Layer | Type | Fwd Single | Rank-1 | Rank-2 | Rank-3 | Rank-5 | Cos-align |\n")
    lines.append("|-------|------|------------|--------|--------|--------|--------|-----------|\n")

    def fmt(v):
        return f"{v:.1%}" if not (isinstance(v, float) and np.isnan(v)) else "—"

    for l in ALL_LAYERS_ORDER:
        if l == 23:
            s  = l23_single
            r1 = l23_rank_k.get(1, float("nan"))
            r2 = l23_rank_k.get(2, float("nan"))
            r3 = l23_rank_k.get(3, float("nan"))
            r5 = l23_rank_k.get(5, float("nan"))
            cos = f"{l23_cos['mean']:.3f}±{l23_cos['std']:.3f}"
            ltype = "full_attn"
        else:
            known = KNOWN_RESULTS.get(l)
            if known:
                s, r1, r2, r3, r5, cos = known
            else:
                s = r1 = r2 = r3 = r5 = float("nan")
                cos = "—"
            ltype = "full_attn" if l in [17, 29] else "sliding(w=1024)"

        lines.append(f"| L{l} | {ltype} | {fmt(s)} | {fmt(r1)} | {fmt(r2)} | {fmt(r3)} | {fmt(r5)} | {cos} |\n")

    lines.append(f"\n**Best overall:** L25 forward rank-1 = 64.5%\n")
    lines.append(f"**Full-residual patching baseline:** L29=80.6%, multi-layer=93.5%\n\n")
    lines.append("## Layer Type Legend\n")
    lines.append("- full_attn = full_attention (global, is_sliding=False)\n")
    lines.append("- sliding(w=1024) = sliding_attention (is_sliding=True, window=1024)\n")
    lines.append("- All prompts: 18–50 tokens << 1024 window → architectural equivalence\n")
    return "".join(lines)


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("DIRECTIONAL ABLATION L23 — Forward-Basis Rank-k")
    print("=" * 70)

    with open(DATASETS_DIR / "minimal_pairs.json") as f:
        pairs = json.load(f)
    print(f"Pairs: {len(pairs)}")

    model, tok, device = load_model()

    # ── Step 1: Extract L23 activations ──────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"STEP 1: Extracting L{TARGET_LAYER} activations (hedge + forward)")
    print(f"{'='*60}")

    print(f"\n  Extracting HEDGE activations (reverse queries, chat-template)...")
    hedge_acts = extract_activations(model, tok, device, pairs, TARGET_LAYER, "hedge")

    print(f"\n  Extracting FORWARD activations (forward queries, chat-template)...")
    fwd_acts = extract_activations(model, tok, device, pairs, TARGET_LAYER, "forward")

    # Save activations for reproducibility
    cache_path = OUT_DIR / "l23_act_cache.pt"
    torch.save({"hedge": hedge_acts, "forward": fwd_acts}, cache_path)
    print(f"\n  Saved activations: {cache_path}")

    # ── Step 2: Compute forward-basis PCA ────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"STEP 2: Computing forward-basis PCA at L{TARGET_LAYER}")
    print(f"{'='*60}")

    mean_dir, pca_comps, cosine_info = compute_fwd_pca(hedge_acts, fwd_acts)

    # ── Step 3: Mean-diff (single) baseline ──────────────────────────────────
    print(f"\n{'='*60}")
    print(f"STEP 3: Mean-diff (single direction) ablation at L{TARGET_LAYER}")
    print(f"{'='*60}")

    single_results, single_rate = run_rank_k(
        model, tok, device, pairs, TARGET_LAYER, mean_dir, k_val="single"
    )

    # ── Step 4: Rank-k ablation ───────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"STEP 4: Rank-k ablation at L{TARGET_LAYER} (k={RANK_K_VALUES})")
    print(f"{'='*60}")

    rank_k_rates   = {}
    all_per_pair   = {"single": single_results}

    for k in RANK_K_VALUES:
        if k not in pca_comps:
            print(f"\n  rank-{k}: PCA component unavailable, skipping")
            continue
        print(f"\n  -- rank-{k} --")
        results, acc = run_rank_k(
            model, tok, device, pairs, TARGET_LAYER, pca_comps[k], k
        )
        rank_k_rates[k] = acc
        all_per_pair[k]  = results

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"SUMMARY: L{TARGET_LAYER} Forward-Basis Results")
    print(f"{'='*70}")
    print(f"  Cos-align: {cosine_info['mean']:.3f}±{cosine_info['std']:.3f}")
    print(f"  Single (mean-diff): {single_rate:.1%}")
    for k, rate in sorted(rank_k_rates.items()):
        print(f"  Rank-{k}: {rate:.1%}")

    print(f"\n  Context (v2/v3 reference):")
    print(f"  L22 dead  → max 9.7%")
    print(f"  L23 this  → {max([single_rate] + list(rank_k_rates.values())):.1%}")
    print(f"  L25 dominates → 64.5%")

    # ── Save results ──────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("SAVING RESULTS")
    print(f"{'='*60}")

    # Build aggregate stats
    aggregate = {}
    for k, results in all_per_pair.items():
        inv_correct = [r["correct"] for r in results if r.get("domain") == "inventor_invention"]
        sci_correct = [r["correct"] for r in results if r.get("domain") == "scientist_discovery"]
        key = f"L{TARGET_LAYER}_{'single' if k == 'single' else f'rank{k}'}"
        rate = single_rate if k == "single" else rank_k_rates.get(k, float("nan"))
        aggregate[key] = {
            "rescue_rate":            rate,
            "rescue_rate_inventor":   float(np.mean(inv_correct)) if inv_correct else float("nan"),
            "rescue_rate_scientist":  float(np.mean(sci_correct)) if sci_correct else float("nan"),
            "n":                      len(results),
        }

    results_json = {
        "layer":        TARGET_LAYER,
        "attention_type": "full_attention",
        "is_sliding":   False,
        "cosine_info":  cosine_info,
        "single_rescue_rate": single_rate,
        "rank_k_rescue_rates": {str(k): v for k, v in rank_k_rates.items()},
        "aggregate":    aggregate,
        "per_pair":     {
            str(k): v for k, v in all_per_pair.items()
        },
    }

    json_path = OUT_DIR / "l23_forward_basis.json"
    with open(json_path, "w") as f:
        json.dump(results_json, f, indent=2)
    print(f"  Saved: {json_path}")

    # Write L23 analysis md
    analysis_md = write_l23_analysis(single_rate, rank_k_rates, cosine_info)
    analysis_path = OUT_DIR / "l23_analysis.md"
    with open(analysis_path, "w") as f:
        f.write(analysis_md)
    print(f"  Saved: {analysis_path}")

    # Write updated complete table (with L23)
    table_md = write_updated_complete_table(single_rate, rank_k_rates, cosine_info)
    table_path = OUT_DIR / "forward_basis_complete_with_l23.md"
    with open(table_path, "w") as f:
        f.write(table_md)
    print(f"  Saved: {table_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
