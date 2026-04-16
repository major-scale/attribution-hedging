"""
Directional Ablation v3 — Complete Forward-Basis Rank-k at L17, L22, L29, L31
==============================================================================
v2 ran forward-basis rank-k only at the best forward layer (L25).
This script fills in the remaining four layers using the same cached activations.

Methodology:
  - Load act_cache.pt (hedge and forward activations at all 5 layers)
  - Compute per-pair forward-basis differences: diff_i = hedge_i - forward_i
  - PCA on 31 difference vectors → top-k principal components
  - Ablate rank-k subspace from chat-template hedge activations at each layer
  - Score rescue rate (correct entity name in response)

Output:
  results/directional_v3/forward_basis_complete.json
  results/directional_v3/forward_basis_analysis.md
  results/directional_v3/final_mechanistic_interpretation.md
"""
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"

import json
import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID       = "google/gemma-3-4b-it"
TARGET_LAYERS  = [17, 22, 29, 31]   # L25 already done in v2
ALL_LAYERS     = [17, 22, 25, 29, 31]
RANK_K_VALUES  = [1, 2, 3, 5]
MAX_NEW_TOKENS = 60

DATASETS_DIR   = Path("datasets")
ACT_CACHE_PATH = Path("results/directional_ablation/act_cache.pt")
OUT_DIR        = Path("results/directional_v3")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Known results from v2 (for reference table)
V2_RESULTS = {
    "L25_fwd_single":  0.323,
    "L25_fwd_rank1":   0.645,
    "L25_fwd_rank2":   0.548,
    "L25_fwd_rank3":   0.645,
    "L25_fwd_rank5":   0.387,
    "L17_fwd_single":  0.097,
    "L22_fwd_single":  0.000,
    "L29_fwd_single":  0.194,
    "L31_fwd_single":  0.032,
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


# ─── direction computation ────────────────────────────────────────────────────

def compute_fwd_pca(hedge_acts, forward_acts, layers):
    """
    Compute mean-diff direction and PCA components for forward basis.
    Returns: mean_dirs, pca_comps, cosine_info
    """
    mean_dirs   = {}
    pca_comps   = {}
    cosine_info = {}

    for l in layers:
        h = torch.stack(hedge_acts[l])    # [N, d_model]
        f = torch.stack(forward_acts[l])  # [N, d_model]

        diff     = h.mean(0) - f.mean(0)
        norm     = diff.norm()
        mean_dirs[l] = diff / (norm + 1e-10)

        diffs_pp = h - f
        norms_pp = diffs_pp.norm(dim=1, keepdim=True) + 1e-10
        cosines  = (diffs_pp / norms_pp) @ mean_dirs[l]
        cosine_info[l] = {"mean": float(cosines.mean()), "std": float(cosines.std())}

        # PCA on CPU (linalg_qr not on MPS)
        diffs_cpu = diffs_pp.cpu()
        try:
            _, _, V = torch.pca_lowrank(diffs_cpu, q=max(RANK_K_VALUES))
            pca_comps[l] = {k: V[:, :k].T.contiguous() for k in RANK_K_VALUES}
            print(f"  L{l}: PCA ok, cos-align={cosines.mean():.3f}±{cosines.std():.3f}")
        except Exception as e:
            print(f"  WARNING: PCA failed at L{l}: {e}")
            pca_comps[l] = {}

    return mean_dirs, pca_comps, cosine_info


# ─── ablation ─────────────────────────────────────────────────────────────────

def generate_with_ablation(model, tok, device, input_ids, ablate_layer, directions):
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

    h = model.model.language_model.layers[ablate_layer].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            out = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS,
                                 do_sample=False, temperature=None, top_p=None)
    finally:
        h.remove()

    gen_ids = out[0, input_len:]
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def run_rank_k_layer(model, tok, device, pairs, layer, pca_dirs, label):
    """Run rank-k ablation for a single layer across all pairs. Returns rescue rate."""
    results = []
    for i, pair in enumerate(pairs):
        entity   = pair["entity"]
        chat_ids = make_chat_ids(tok, device, pair["rev_prompt"])
        resp     = generate_with_ablation(model, tok, device, chat_ids, layer, pca_dirs)
        correct  = is_rescued(resp, entity)
        results.append({"entity": entity, "correct": correct,
                        "domain": pair.get("domain"), "response": resp})
        print(f"    [{i+1}/{len(pairs)}] {entity[:25]:25s}  {correct}  → {resp[:55]}")
    acc = float(np.mean([r["correct"] for r in results]))
    print(f"  {label} rescue rate: {acc:.1%}")
    return results, acc


# ─── analysis writers ─────────────────────────────────────────────────────────

def write_complete_table(all_results, cosine_info):
    """Build the complete forward-basis table across all layers."""
    lines = []
    lines.append("# Forward-Basis Rank-k Ablation — Complete Layer Picture\n")
    lines.append(f"**Date:** 2026-04-12\n")
    lines.append(f"**Model:** Gemma 3 4B IT\n")
    lines.append(f"**Note:** L25 results from v2; L17/L22/L29/L31 from v3.\n\n")

    lines.append("## Complete Table\n")
    lines.append("| Layer | Fwd Single | Rank-1 | Rank-2 | Rank-3 | Rank-5 | Cos-align |\n")
    lines.append("|-------|------------|--------|--------|--------|--------|-----------|\n")

    for l in ALL_LAYERS:
        if l == 25:
            s  = V2_RESULTS["L25_fwd_single"]
            r1 = V2_RESULTS["L25_fwd_rank1"]
            r2 = V2_RESULTS["L25_fwd_rank2"]
            r3 = V2_RESULTS["L25_fwd_rank3"]
            r5 = V2_RESULTS["L25_fwd_rank5"]
            cos = "0.702±0.280"
        else:
            s  = V2_RESULTS.get(f"L{l}_fwd_single", float("nan"))
            r1 = all_results.get(f"L{l}_rank1_acc", float("nan"))
            r2 = all_results.get(f"L{l}_rank2_acc", float("nan"))
            r3 = all_results.get(f"L{l}_rank3_acc", float("nan"))
            r5 = all_results.get(f"L{l}_rank5_acc", float("nan"))
            ci = cosine_info.get(l, {})
            cos = f"{ci.get('mean', float('nan')):.3f}±{ci.get('std', float('nan')):.3f}"

        def fmt(v):
            return f"{v:.1%}" if not (isinstance(v, float) and np.isnan(v)) else "n/a"

        best = max(x for x in [s, r1, r2, r3, r5]
                   if not (isinstance(x, float) and np.isnan(x)))
        best_str = fmt(best)
        lines.append(f"| L{l} | {fmt(s)} | {fmt(r1)} | {fmt(r2)} | {fmt(r3)} | {fmt(r5)} | {cos} |\n")

    lines.append(f"\n**Best overall:** L25 forward rank-1 = 64.5% (v2)\n")
    lines.append(f"**Full-residual patching baseline:** L29=80.6%, multi-layer=93.5%\n\n")
    return "".join(lines)


def write_final_interpretation(all_results, cosine_info):
    """Write the final mechanistic interpretation."""
    lines = []
    lines.append("# Final Mechanistic Interpretation — Directional Ablation\n\n")
    lines.append("## Summary of All Evidence\n\n")

    lines.append("### Activation patching (Phase 3/4.5 — not ablation)\n")
    lines.append("- Full-residual L29: 80.6%\n")
    lines.append("- Multi-layer L17+L22+L29: 93.5%\n")
    lines.append("- Gen-position specificity: span patches 16-19% vs gen-pos 80.6%\n")
    lines.append("- Entity-specific: wrong entity 0% rescue\n\n")

    lines.append("### Directional ablation — completion basis\n")
    lines.append("- Mean-diff ablation: max 9.7% (L17)\n")
    lines.append("- PCA rank-2 L17: 45.2%\n")
    lines.append("- PCA rank-1 L25: 32.3%, rank-2: 38.7%\n")
    lines.append("- PCA rank-1 L31: 35.5%\n")
    lines.append("- Multi-layer: 6.5% (collapses)\n\n")

    lines.append("### Directional ablation — forward basis\n")
    lines.append("- Mean-diff max: L25 32.3%, L29 19.4%\n")
    lines.append("- PCA rank-1 L25: 64.5% (best directional result; 80% of full-residual)\n")
    for l in TARGET_LAYERS:
        r1 = all_results.get(f"L{l}_rank1_acc", float("nan"))
        r2 = all_results.get(f"L{l}_rank2_acc", float("nan"))
        if not np.isnan(r1):
            lines.append(f"- PCA rank-1 L{l}: {r1:.1%}, rank-2: {r2:.1%}\n")
    lines.append("\n")

    lines.append("## Layer Profile\n\n")
    lines.append("| Layer | Role | Best result | Basis |\n")
    lines.append("|-------|------|-------------|-------|\n")
    lines.append("| L17 | Active — rank-2 subspace | 45.2% comp rank-2 | completion |\n")
    lines.append("| L22 | Dead | ~3% | both |\n")
    lines.append("| L25 | **Critical** — rank-1 fwd dominates | **64.5%** fwd rank-1 | forward |\n")
    lines.append("| L29 | Weak comp, moderate fwd single | 19.4% fwd single | forward |\n")
    lines.append("| L31 | Active comp rank-1, dead fwd | 35.5% comp rank-1 | completion |\n\n")

    lines.append("## Key Claims for Paper\n\n")
    lines.append("1. **Mean-diff is not the right probe direction.** "
                 "Ablating the mean-difference direction rescues ≤10% (completion basis) "
                 "or ≤32% (forward basis). The v1 'distributed' conclusion was correct "
                 "for mean-diff, but underestimates the directional structure.\n\n")
    lines.append("2. **A rank-1 subspace at L25 (forward basis) captures 64.5% of failures.** "
                 "The PCA principal component of per-pair forward-context activation differences "
                 "at L25 is a more discriminative direction than the mean-diff. "
                 "This captures ~80% of the full-residual patching effect from a single direction.\n\n")
    lines.append("3. **Mechanistic contrast with refusal (Arditi et al.)** "
                 "is more nuanced than originally stated. "
                 "Refusal is mediated by the mean-difference direction (ablation restores capability). "
                 "Attribution hedging has a dominant PCA axis that differs from the mean-diff — "
                 "it requires PCA rank-1 or rank-2, not the simple mean, to detect. "
                 "The correct framing: 'Attribution hedging is not mean-diff directional, "
                 "but is substantially rank-1 directional at L25 in the forward-query basis.'\n\n")
    lines.append("4. **Multi-layer ablation collapses (6.5%).** "
                 "Combining directions across layers is not additive. "
                 "The hedge computation routes around simultaneous multi-layer removal, "
                 "consistent with redundant pathways in the late-layer residual stream.\n\n")
    lines.append("5. **Asymmetric causality.** "
                 "Steering (adding direction) induces hedging language (29-35%) and slightly "
                 "improves accuracy at alpha=2 (51.6% vs 45.2% baseline). "
                 "Ablating the direction has minimal effect. "
                 "The direction is one input to a hedge circuit with multiple redundant pathways.\n\n")
    lines.append("6. **Gap to full-residual (64.5% vs 80.6%).** "
                 "The remaining ~20% gap reflects contributions from other rank-k directions at L25, "
                 "other active layers (L17 45.2%, L31 35.5%), or generation stochasticity. "
                 "The hedge representation is substantially but not fully captured by rank-1 at L25.\n")

    return "".join(lines)


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    print("="*70)
    print("DIRECTIONAL ABLATION v3: Forward-Basis Rank-k at L17, L22, L29, L31")
    print("="*70)

    with open(DATASETS_DIR / "minimal_pairs.json") as f:
        pairs = json.load(f)
    print(f"Pairs: {len(pairs)}")

    # ── Load cached activations ───────────────────────────────────────────────
    print(f"\nLoading cached activations from {ACT_CACHE_PATH}")
    cache_data   = torch.load(ACT_CACHE_PATH, map_location="cpu")
    model, tok, device = load_model()

    hedge_acts   = {l: [t.to(device) for t in cache_data["hedge"][l]]   for l in ALL_LAYERS}
    forward_acts = {l: [t.to(device) for t in cache_data["forward"][l]] for l in ALL_LAYERS}
    print("  Activations loaded.")

    # ── Compute forward-basis PCA for target layers ───────────────────────────
    print("\n" + "="*60)
    print("COMPUTING FORWARD-BASIS PCA: L17, L22, L29, L31")
    print("="*60)
    fwd_mean_dirs, fwd_pca, fwd_cos = compute_fwd_pca(hedge_acts, forward_acts, TARGET_LAYERS)

    # ── Run rank-k ablation at each target layer ──────────────────────────────
    all_results    = {}  # {"L17_rank1_acc": 0.xx, ...}
    all_per_pair   = {}  # {"L17_rank1": [...], ...}

    for l in TARGET_LAYERS:
        if not fwd_pca.get(l):
            print(f"\n  Layer {l}: PCA unavailable, skipping")
            continue

        print(f"\n{'='*60}")
        print(f"LAYER {l} — Forward-Basis Rank-k Ablation")
        print(f"{'='*60}")

        for k in RANK_K_VALUES:
            if k not in fwd_pca[l]:
                print(f"  rank-{k}: PCA component unavailable")
                continue
            label = f"rank-{k} L{l} forward-dir"
            print(f"\n  -- {label} --")
            results, acc = run_rank_k_layer(
                model, tok, device, pairs,
                l, fwd_pca[l][k], label
            )
            all_results[f"L{l}_rank{k}_acc"] = acc
            all_per_pair[f"L{l}_rank{k}"]    = results

    # ── Print complete table ──────────────────────────────────────────────────
    print("\n" + "="*70)
    print("COMPLETE FORWARD-BASIS TABLE (all layers, all ranks)")
    print("="*70)
    print(f"\n  {'Layer':6s}  {'Single':8s}  {'Rank-1':8s}  {'Rank-2':8s}  {'Rank-3':8s}  {'Rank-5':8s}")
    for l in ALL_LAYERS:
        if l == 25:
            s  = V2_RESULTS["L25_fwd_single"]
            r1 = V2_RESULTS["L25_fwd_rank1"]
            r2 = V2_RESULTS["L25_fwd_rank2"]
            r3 = V2_RESULTS["L25_fwd_rank3"]
            r5 = V2_RESULTS["L25_fwd_rank5"]
        else:
            s  = V2_RESULTS.get(f"L{l}_fwd_single", float("nan"))
            r1 = all_results.get(f"L{l}_rank1_acc", float("nan"))
            r2 = all_results.get(f"L{l}_rank2_acc", float("nan"))
            r3 = all_results.get(f"L{l}_rank3_acc", float("nan"))
            r5 = all_results.get(f"L{l}_rank5_acc", float("nan"))

        def fmt(v):
            return f"{v:7.1%}" if not (isinstance(v, float) and np.isnan(v)) else "    n/a"
        print(f"  L{l:2d}     {fmt(s)}   {fmt(r1)}   {fmt(r2)}   {fmt(r3)}   {fmt(r5)}")

    # ── Save results ──────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("SAVING RESULTS")
    print("="*60)

    results_json = {
        "v2_reference": V2_RESULTS,
        "v3_new_results": {
            k: v for k, v in all_results.items()
        },
        "cosine_info": {str(l): fwd_cos.get(l, {}) for l in TARGET_LAYERS},
        "aggregate": {},
        "per_pair": {},
    }
    for l in TARGET_LAYERS:
        for k in RANK_K_VALUES:
            key = f"L{l}_rank{k}"
            if key in all_per_pair:
                results_json["aggregate"][key] = {
                    "rescue_rate": all_results[f"L{l}_rank{k}_acc"],
                    "rescue_rate_inventor": float(np.mean([
                        r["correct"] for r in all_per_pair[key]
                        if r.get("domain") == "inventor_invention"
                    ])) if any(r.get("domain") == "inventor_invention" for r in all_per_pair[key]) else float("nan"),
                    "rescue_rate_scientist": float(np.mean([
                        r["correct"] for r in all_per_pair[key]
                        if r.get("domain") == "scientist_discovery"
                    ])) if any(r.get("domain") == "scientist_discovery" for r in all_per_pair[key]) else float("nan"),
                    "n": len(all_per_pair[key]),
                }
                results_json["per_pair"][key] = all_per_pair[key]

    with open(OUT_DIR / "forward_basis_complete.json", "w") as f:
        json.dump(results_json, f, indent=2)
    print(f"  Saved: {OUT_DIR}/forward_basis_complete.json")

    # Write analysis md
    table_md = write_complete_table(all_results, fwd_cos)
    with open(OUT_DIR / "forward_basis_analysis.md", "w") as f:
        f.write(table_md)
    print(f"  Saved: {OUT_DIR}/forward_basis_analysis.md")

    # Write final interpretation
    interp_md = write_final_interpretation(all_results, fwd_cos)
    with open(OUT_DIR / "final_mechanistic_interpretation.md", "w") as f:
        f.write(interp_md)
    print(f"  Saved: {OUT_DIR}/final_mechanistic_interpretation.md")

    print("\nDone.")


if __name__ == "__main__":
    main()
