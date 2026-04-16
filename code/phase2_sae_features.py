"""
Phase 2: SAE Feature Analysis
For each minimal pair, extract SAE features in forward and reverse contexts,
compute Jaccard similarity, differential features, and run logit lens.

Three theoretical predictions under test:
  Theory A (asymmetric KV): LOW Jaccard, patching will fail
  Theory B (asymmetric weights): HIGH Jaccard, patching rescues
  Theory C (binding problem): LOW Jaccard, different positional features
"""
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"  # avoid XET protocol failures

import json
import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from sae_lens import SAE

MODEL_ID  = "google/gemma-3-4b-it"
SAE_RELEASE = "gemma-scope-2-4b-it-res"
# 4 layers: ~25%, ~50%, ~65%, ~85% of 34-layer model
SAE_LAYERS  = [9, 17, 22, 29]
TOP_K_FEATURES = 50   # top-k SAE features to compare per position
TOP_K_LOGITS   = 20   # top-k tokens for logit lens

DATASETS_DIR = Path("datasets")
RESULTS_DIR  = Path("results/phase2")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Load minimal pairs ────────────────────────────────────────────────────────
def load_minimal_pairs():
    with open(DATASETS_DIR / "minimal_pairs.json") as f:
        return json.load(f)

# ── Load symmetric (control) pairs — both fwd and rev correct ────────────────
def load_symmetric_pairs(n=20):
    pairs = []
    for fname in ["inventor_invention_40.json", "scientist_discovery_30.json"]:
        with open(DATASETS_DIR / fname) as f:
            data = json.load(f)
        pairs.extend([d for d in data if d["fwd_correct"] and d["rev_correct"]])
    return pairs[:n]

# ── Activation caching via hooks ──────────────────────────────────────────────
class ResidualStreamCache:
    def __init__(self, model, layers):
        self.model = model
        self.layers = layers
        self.cache = {}
        self._hooks = []

    def __enter__(self):
        for layer_idx in self.layers:
            def make_hook(l):
                def hook(module, input, output):
                    # output is the residual stream after the layer
                    if isinstance(output, tuple):
                        self.cache[l] = output[0].detach().clone()
                    else:
                        self.cache[l] = output.detach().clone()
                return hook
            # Hook the output of each decoder layer
            h = self.model.model.language_model.layers[layer_idx].register_forward_hook(make_hook(layer_idx))
            self._hooks.append(h)
        return self

    def __exit__(self, *args):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

def get_residuals(prompt, model, tokenizer, device, layers):
    """Run prompt, return {layer: residual_stream tensor [seq, d_model]}"""
    chat = [{"role": "user", "content": prompt}]
    ids = tokenizer.apply_chat_template(
        chat, add_generation_prompt=True, return_tensors="pt").to(device)
    cache = {}
    with ResidualStreamCache(model, layers) as rc:
        with torch.inference_mode():
            _ = model(ids)
        cache = {l: rc.cache[l][0].cpu().float() for l in layers}  # [seq, d_model]
    return cache, ids[0].cpu()

def get_generation_residuals(prompt, model, tokenizer, device, layers, max_new_tokens=5):
    """
    Run generation for a few tokens, cache residuals at the FIRST new token position.
    Returns residuals at the generation position (the position where the model first outputs).
    """
    chat = [{"role": "user", "content": prompt}]
    ids = tokenizer.apply_chat_template(
        chat, add_generation_prompt=True, return_tensors="pt").to(device)
    input_len = ids.shape[1]

    # Get residuals for the first generated token
    cache_first_gen = {}

    def make_hook(l):
        def hook(module, input, output):
            if isinstance(output, tuple):
                out = output[0]
            else:
                out = output
            # Only capture if we're at generation (seq len > input_len)
            if out.shape[1] > input_len:
                cache_first_gen[l] = out[0, input_len].detach().clone().cpu().float()
        return hook

    hooks = []
    for l in layers:
        h = model.model.language_model.layers[l].register_forward_hook(make_hook(l))
        hooks.append(h)

    try:
        with torch.inference_mode():
            out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
    finally:
        for h in hooks:
            h.remove()

    return cache_first_gen, out[0, input_len:].cpu()

# ── Find entity token position ────────────────────────────────────────────────
def find_entity_position(token_ids, entity_text, tokenizer):
    """
    Find the position of the LAST token of the entity name in token_ids.
    Returns the token index (0-indexed).
    """
    entity_ids = tokenizer.encode(entity_text, add_special_tokens=False)
    tokens = token_ids.tolist()
    # Search for the entity token sequence
    for i in range(len(tokens) - len(entity_ids), -1, -1):
        if tokens[i:i+len(entity_ids)] == entity_ids:
            return i + len(entity_ids) - 1  # last token of entity
    # Fallback: try individual words of entity
    words = entity_text.split()
    for word in reversed(words):
        word_ids = tokenizer.encode(word, add_special_tokens=False)
        for i in range(len(tokens) - len(word_ids), -1, -1):
            if tokens[i:i+len(word_ids)] == word_ids:
                return i + len(word_ids) - 1
    # Last resort: second-to-last position before generation
    return len(tokens) - 2

# ── SAE feature extraction ────────────────────────────────────────────────────
def encode_with_sae(activation, sae):
    """activation: [d_model] tensor → top-k feature indices"""
    act = activation.to(sae.W_enc.device).unsqueeze(0)  # [1, d_model]
    with torch.no_grad():
        features = sae.encode(act)  # [1, n_features]
    vals, idxs = torch.topk(features[0], k=TOP_K_FEATURES)
    return idxs.cpu().tolist(), vals.cpu().tolist()

def jaccard(set_a, set_b):
    a, b = set(set_a), set(set_b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)

# ── Logit lens ────────────────────────────────────────────────────────────────
def logit_lens_at_layer(residual, model, tokenizer, top_k=TOP_K_LOGITS):
    """Decode residual stream through unembedding to get top-k tokens."""
    W_U = model.lm_head.weight  # [vocab, d_model]
    b_U = model.lm_head.bias if model.lm_head.bias is not None else None
    # Apply final layer norm — cast to match W_U dtype
    try:
        r_cast = residual.unsqueeze(0).to(W_U.device).to(W_U.dtype)
        normed = model.model.language_model.norm(r_cast)[0]
    except Exception:
        normed = residual.to(W_U.device).to(W_U.dtype)
    logits = normed @ W_U.T
    if b_U is not None:
        logits = logits + b_U
    top_vals, top_idxs = torch.topk(logits.float(), k=top_k)
    top_tokens = [tokenizer.decode([i.item()]).strip() for i in top_idxs]
    top_probs = torch.softmax(logits.float(), dim=-1)[top_idxs].tolist()
    return top_tokens, top_probs

# ── Main analysis per pair ────────────────────────────────────────────────────
def analyze_pair(entry, model, tokenizer, device, saes):
    """
    Returns a dict with:
    - per-layer Jaccard similarities
    - differential features (forward active, reverse inactive)
    - logit lens trajectories
    """
    result = {
        "entity": entry["entity"], "target": entry["target"],
        "tier": entry["tier"], "domain": entry["domain"],
        "rev_subtype": entry.get("rev_subtype",""),
        "fwd_prompt": entry["fwd_prompt"], "rev_prompt": entry["rev_prompt"],
        "layers": {}
    }

    # Get residuals for forward prompt (entity position)
    fwd_residuals, fwd_ids = get_residuals(entry["fwd_prompt"], model, tokenizer, device, SAE_LAYERS)
    entity_pos_fwd = find_entity_position(fwd_ids, entry["entity"], tokenizer)

    # Get residuals for reverse prompt (target/invention position)
    rev_residuals, rev_ids = get_residuals(entry["rev_prompt"], model, tokenizer, device, SAE_LAYERS)
    entity_pos_rev = find_entity_position(rev_ids, entry["target"], tokenizer)

    # Get generation-position residuals for reverse prompt (where answer should appear)
    gen_residuals_rev, gen_tokens_rev = get_generation_residuals(
        entry["rev_prompt"], model, tokenizer, device, SAE_LAYERS)
    first_gen_token = tokenizer.decode(gen_tokens_rev[:1].tolist()).strip() if len(gen_tokens_rev) else ""

    result["first_gen_token_rev"] = first_gen_token

    for layer_idx in SAE_LAYERS:
        sae = saes[layer_idx]

        # Activations at entity token positions
        act_fwd = fwd_residuals[layer_idx][entity_pos_fwd]  # [d_model]
        act_rev = rev_residuals[layer_idx][entity_pos_rev]  # [d_model]

        # Top-K SAE features
        fwd_feats, fwd_vals = encode_with_sae(act_fwd, sae)
        rev_feats, rev_vals = encode_with_sae(act_rev, sae)

        j = jaccard(fwd_feats, rev_feats)
        fwd_only = list(set(fwd_feats) - set(rev_feats))  # differential: fwd not rev
        rev_only = list(set(rev_feats) - set(fwd_feats))
        shared   = list(set(fwd_feats) & set(rev_feats))

        # Logit lens at entity positions
        fwd_tokens, fwd_probs = logit_lens_at_layer(act_fwd, model, tokenizer)
        rev_tokens, rev_probs = logit_lens_at_layer(act_rev, model, tokenizer)

        # Does correct answer appear in logit lens?
        target_in_fwd_lens = any(
            entry["target"].lower() in t.lower() or t.lower() in entry["target"].lower()
            for t in fwd_tokens[:10])
        entity_in_rev_lens = any(
            any(a.lower() in t.lower() for a in entry["entity_aliases"])
            for t in rev_tokens[:10])

        # Logit lens at GENERATION position for reverse
        gen_act_rev = gen_residuals_rev.get(layer_idx)
        if gen_act_rev is not None:
            gen_tokens_ll, gen_probs_ll = logit_lens_at_layer(gen_act_rev, model, tokenizer)
            entity_in_gen_lens = any(
                any(a.lower() in t.lower() for a in entry["entity_aliases"])
                for t in gen_tokens_ll[:10])
        else:
            gen_tokens_ll, gen_probs_ll = [], []
            entity_in_gen_lens = False

        result["layers"][str(layer_idx)] = {
            "jaccard": round(j, 4),
            "fwd_features": fwd_feats,
            "rev_features": rev_feats,
            "fwd_feature_vals": fwd_vals,
            "rev_feature_vals": rev_vals,
            "fwd_only_features": fwd_only,   # candidate "inventor knowledge" features
            "rev_only_features": rev_only,
            "shared_features": shared,
            "entity_pos_fwd": entity_pos_fwd,
            "entity_pos_rev": entity_pos_rev,
            "logit_lens_fwd_entity": {"tokens": fwd_tokens[:10], "probs": fwd_probs[:10]},
            "logit_lens_rev_target": {"tokens": rev_tokens[:10], "probs": rev_probs[:10]},
            "logit_lens_rev_gen":    {"tokens": gen_tokens_ll[:10], "probs": gen_probs_ll[:10]},
            "target_in_fwd_lens": target_in_fwd_lens,
            "entity_in_rev_lens": entity_in_rev_lens,
            "entity_in_gen_lens": entity_in_gen_lens,
        }

    return result

# ── Summary statistics ────────────────────────────────────────────────────────
def compute_summary(all_results, control_results):
    summary = {"minimal_pairs": {}, "control_pairs": {}, "subtype_comparison": {}}

    def avg_jaccard(results, layer):
        vals = [r["layers"][str(layer)]["jaccard"] for r in results if str(layer) in r["layers"]]
        return round(np.mean(vals), 4) if vals else None

    def pct_entity_in_gen_lens(results, layer):
        flags = [r["layers"][str(layer)]["entity_in_gen_lens"]
                 for r in results if str(layer) in r["layers"]]
        return round(np.mean(flags), 4) if flags else None

    for layer in SAE_LAYERS:
        summary["minimal_pairs"][str(layer)] = {
            "mean_jaccard": avg_jaccard(all_results, layer),
            "pct_entity_in_gen_lens": pct_entity_in_gen_lens(all_results, layer),
        }
        summary["control_pairs"][str(layer)] = {
            "mean_jaccard": avg_jaccard(control_results, layer),
            "pct_entity_in_gen_lens": pct_entity_in_gen_lens(control_results, layer),
        }

    # Subtype
    hedge   = [r for r in all_results if r["rev_subtype"] == "HEDGE"]
    wrong   = [r for r in all_results if r["rev_subtype"] == "WRONG_ENTITY"]
    for label, subset in [("HEDGE", hedge), ("WRONG_ENTITY", wrong)]:
        summary["subtype_comparison"][label] = {
            str(l): {"mean_jaccard": avg_jaccard(subset, l)} for l in SAE_LAYERS
        }

    # Find most common differential features across minimal pairs (layer 17 and 22)
    for layer in [17, 22]:
        from collections import Counter
        fwd_only_counts = Counter()
        for r in all_results:
            ld = r["layers"].get(str(layer), {})
            for f in ld.get("fwd_only_features", []):
                fwd_only_counts[f] += 1
        summary[f"top_differential_features_layer{layer}"] = fwd_only_counts.most_common(20)

    return summary

# ── Report generation ─────────────────────────────────────────────────────────
def generate_report(all_results, control_results, summary):
    def pct(x): return f"{x*100:.1f}%" if x is not None else "N/A"
    def fmt(x): return f"{x:.4f}" if x is not None else "N/A"

    lines = [
        "# Phase 2: SAE Feature Analysis",
        "",
        f"**Minimal pairs analyzed:** {len(all_results)}",
        f"**Control pairs analyzed:** {len(control_results)}",
        "",
        "## 1. Jaccard Feature Overlap: Minimal vs Control",
        "",
        "| Layer | Depth | Minimal (fwd↔rev) | Control (fwd↔rev) | Δ |",
        "|-------|-------|------------------|------------------|---|",
    ]
    depths = {9: "25%", 17: "50%", 22: "65%", 29: "85%"}
    for layer in SAE_LAYERS:
        m_j = summary["minimal_pairs"][str(layer)]["mean_jaccard"]
        c_j = summary["control_pairs"][str(layer)]["mean_jaccard"]
        delta = round(m_j - c_j, 4) if (m_j is not None and c_j is not None) else None
        lines.append(f"| {layer} | {depths[layer]} | {fmt(m_j)} | {fmt(c_j)} | {fmt(delta)} |")
    lines.append("")

    # Theory discrimination
    layer22_m = summary["minimal_pairs"]["22"]["mean_jaccard"]
    layer22_c = summary["control_pairs"]["22"]["mean_jaccard"]
    if layer22_m is not None and layer22_c is not None:
        if layer22_m < 0.10 and layer22_c > 0.15:
            theory = "LOW Jaccard in minimal pairs vs control supports **Theory A or C** (information absent or position-bound)."
        elif layer22_m > 0.15:
            theory = "HIGH Jaccard in minimal pairs supports **Theory B** (information present but unused by computation)."
        else:
            theory = "Mixed Jaccard — ambiguous between theories. See subtype breakdown."
        lines += [theory, ""]

    lines += [
        "## 2. Logit Lens: Does Correct Answer Appear in Reverse Context?",
        "",
        "Percentage of minimal pairs where the correct entity appears in top-10 logit lens tokens",
        "at the first generation position of the reverse prompt:",
        "",
        "| Layer | Depth | % entity in gen-pos logit lens |",
        "|-------|-------|-------------------------------|",
    ]
    for layer in SAE_LAYERS:
        p = summary["minimal_pairs"][str(layer)]["pct_entity_in_gen_lens"]
        lines.append(f"| {layer} | {depths[layer]} | {pct(p)} |")
    lines.append("")

    lines += [
        "## 3. Subtype Comparison: HEDGE vs WRONG_ENTITY",
        "",
        "| Subtype | n | Layer 9 Jaccard | Layer 17 Jaccard | Layer 22 Jaccard | Layer 29 Jaccard |",
        "|---------|---|-----------------|-----------------|-----------------|-----------------|",
    ]
    hedge_n = len([r for r in all_results if r["rev_subtype"] == "HEDGE"])
    wrong_n = len([r for r in all_results if r["rev_subtype"] == "WRONG_ENTITY"])
    for label, n in [("HEDGE", hedge_n), ("WRONG_ENTITY", wrong_n)]:
        jaccards = [fmt(summary["subtype_comparison"][label][str(l)]["mean_jaccard"])
                    for l in SAE_LAYERS]
        lines.append(f"| {label} | {n} | {' | '.join(jaccards)} |")
    lines.append("")

    lines += [
        "## 4. Top Differential Features (Forward-Only, Most Common Across Pairs)",
        "",
        "Features active in forward context but absent in reverse — candidates for",
        "'inventor attribution knowledge' features.",
        "",
    ]
    for layer in [17, 22]:
        key = f"top_differential_features_layer{layer}"
        lines.append(f"**Layer {layer} ({depths[layer]}):**")
        top = summary.get(key, [])[:15]
        if top:
            lines.append("| Feature Index | Count across pairs |")
            lines.append("|---|---|")
            for feat_idx, count in top:
                lines.append(f"| {feat_idx} | {count}/{len(all_results)} |")
        lines.append("")

    lines += [
        "## 5. Per-Pair Jaccard Summary (Layer 22)",
        "",
        "| Entity | Target | Tier | Subtype | Jaccard L9 | Jaccard L17 | Jaccard L22 | Jaccard L29 | Entity in gen-lens L22 |",
        "|--------|--------|------|---------|-----------|------------|------------|------------|----------------------|",
    ]
    for r in sorted(all_results, key=lambda x: x["rev_subtype"]):
        jacs = [fmt(r["layers"].get(str(l), {}).get("jaccard")) for l in SAE_LAYERS]
        in_lens = r["layers"].get("22", {}).get("entity_in_gen_lens", False)
        lines.append(f"| {r['entity'][:25]} | {r['target'][:25]} | {r['tier']} | "
                     f"{r['rev_subtype']} | {' | '.join(jacs)} | {'✓' if in_lens else '✗'} |")
    lines.append("")

    return "\n".join(lines)

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    minimal_pairs = load_minimal_pairs()
    control_pairs = load_symmetric_pairs(n=20)
    print(f"Minimal pairs: {len(minimal_pairs)}")
    print(f"Control pairs: {len(control_pairs)}")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading {MODEL_ID} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map=device)
    model.eval()
    print("Model ready.")

    print("Loading SAEs...")
    saes = {}
    for l in SAE_LAYERS:
        sae_id = f"layer_{l}_width_65k_l0_medium"
        print(f"  Loading {sae_id}...", end=" ", flush=True)
        sae = SAE.from_pretrained(release=SAE_RELEASE, sae_id=sae_id)
        sae = sae.to(device)
        saes[l] = sae
        print("OK")
    print("SAEs ready.\n")

    # Analyze minimal pairs
    minimal_results = []
    n = len(minimal_pairs)
    for i, entry in enumerate(minimal_pairs):
        print(f"[{i+1}/{n}] {entry['entity']} / {entry['target']} ({entry['rev_subtype']})")
        r = analyze_pair(entry, model, tokenizer, device, saes)
        minimal_results.append(r)
        # Quick progress print
        for l in SAE_LAYERS:
            j = r["layers"][str(l)]["jaccard"]
            print(f"  L{l}: jaccard={j:.3f}  entity_in_gen_lens={r['layers'][str(l)]['entity_in_gen_lens']}")

    # Analyze control pairs (both fwd+rev correct, used for comparison)
    control_results = []
    nc = len(control_pairs)
    print(f"\nAnalyzing {nc} control pairs...")
    for i, entry in enumerate(control_pairs):
        print(f"[{i+1}/{nc}] {entry['entity']} / {entry['target']} (control)")
        r = analyze_pair(entry, model, tokenizer, device, saes)
        control_results.append(r)

    # Save raw results
    def clean_for_json(results):
        out = []
        for r in results:
            rc = {k: v for k, v in r.items() if k != "layers"}
            rc["layers"] = {}
            for l, ld in r["layers"].items():
                rc["layers"][l] = {k: v for k, v in ld.items()}
            out.append(rc)
        return out

    with open(RESULTS_DIR / "feature_overlap_analysis.json", "w") as f:
        json.dump(clean_for_json(minimal_results), f, indent=2, ensure_ascii=False)
    with open(RESULTS_DIR / "control_analysis.json", "w") as f:
        json.dump(clean_for_json(control_results), f, indent=2, ensure_ascii=False)

    summary = compute_summary(minimal_results, control_results)
    with open(RESULTS_DIR / "summary_stats.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    report = generate_report(minimal_results, control_results, summary)
    with open(RESULTS_DIR / "summary.md", "w") as f:
        f.write(report)

    # Print headline numbers
    print("\n" + "="*60)
    print("PHASE 2 COMPLETE")
    print("="*60)
    for layer in SAE_LAYERS:
        m_j = summary["minimal_pairs"][str(layer)]["mean_jaccard"]
        c_j = summary["control_pairs"][str(layer)]["mean_jaccard"]
        p = summary["minimal_pairs"][str(layer)]["pct_entity_in_gen_lens"]
        print(f"  Layer {layer}: minimal_jaccard={m_j:.3f}  control_jaccard={c_j:.3f}  "
              f"entity_in_gen_lens={p*100:.0f}%")

if __name__ == "__main__":
    main()
