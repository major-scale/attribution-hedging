"""
Phase 3: Activation Patching
Causally test Theory B: forward residual stream activations at the generation
position, when transplanted into the reverse context, should rescue correct
answers for a substantial fraction of minimal pairs.

Patch types tested:
  full_residual  – replace entire residual stream at gen_pos after layer L
  attn_only      – replace only the attention output at gen_pos in layer L
  mlp_only       – replace only the MLP output at gen_pos in layer L
  sae_feat       – targeted: replace specific SAE features at gen_pos

Layers tested: [9, 17, 22, 29]
Token position: input_len - 1  (last input token = first generation position)

Predictions under Theory B:
  • Full-residual rescue rate ~50-70% at layers 17-22
  • Little rescue at layer 9 (too early)
  • Diminishing returns at layer 29 (too late)
"""
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"

# ── Monkey-patch SAELens's live HF header fetch to use local cache ────────────
# SAELens calls get_safetensors_tensor_shapes() which makes HTTP range requests
# to HuggingFace to read safetensors metadata even when files are locally cached.
# Replace it with a version that reads the local cached file header directly.
import json as _json
import struct as _struct
from huggingface_hub import hf_hub_download as _hf_dl

def _local_get_safetensors_tensor_shapes(repo_id: str, filename: str) -> dict:
    """Read safetensors metadata from local HF cache without any HTTP request."""
    local_path = _hf_dl(repo_id=repo_id, filename=filename, local_files_only=True)
    with open(local_path, "rb") as f:
        meta_size = _struct.unpack("<Q", f.read(8))[0]
        meta_bytes = f.read(meta_size)
    metadata = _json.loads(meta_bytes.decode("utf-8"))
    return {
        name: info["shape"]
        for name, info in metadata.items()
        if name != "__metadata__"
    }

import sae_lens.loading.pretrained_sae_loaders as _sae_loaders
_sae_loaders.get_safetensors_tensor_shapes = _local_get_safetensors_tensor_shapes
# ─────────────────────────────────────────────────────────────────────────────

import json
import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from sae_lens import SAE

MODEL_ID    = "google/gemma-3-4b-it"
SAE_RELEASE = "gemma-scope-2-4b-it-res"
SAE_LAYERS  = [9, 17, 22, 29]

# Top differential SAE features from Phase 2
TARGETED_FEATURES = {
    17: [1058, 14574, 1940],    # top-3 L17 forward-only features
    22: [21767, 3177, 589],     # top-3 L22 forward-only features
}

MAX_GEN_TOKENS = 60   # generation length for rescue scoring
RESCUE_TOPK    = 40   # substring match window (not needed; using full response)

DATASETS_DIR = Path("datasets")
RESULTS_DIR  = Path("results/phase3")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────── model loading ───────────────────────────────────

def load_model():
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    model = model.to(device).eval()
    return model, tok, device


def load_saes(device):
    """Load SAE for each target layer. Returns dict {layer: sae}."""
    saes = {}
    for l in SAE_LAYERS:
        sae_id = f"layer_{l}_width_65k_l0_medium"
        print(f"  Loading SAE layer {l} ...")
        sae = SAE.from_pretrained(release=SAE_RELEASE, sae_id=sae_id)
        saes[l] = sae.to(device)
    return saes


# ─────────────────────────── prompt helpers ──────────────────────────────────

def build_prompt(text, tokenizer):
    """Apply chat template, return token ids (1D CPU tensor)."""
    chat = [{"role": "user", "content": text}]
    ids = tokenizer.apply_chat_template(
        chat, add_generation_prompt=True, return_tensors="pt")
    return ids  # shape [1, seq_len]


def generate(model, tokenizer, device, input_ids, max_new_tokens=MAX_GEN_TOKENS):
    """Greedy generation without patching."""
    with torch.inference_mode():
        out = model.generate(
            input_ids.to(device),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
        )
    gen_ids = out[0, input_ids.shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


# ─────────────────────────── activation caching ──────────────────────────────

def cache_forward_activations(model, input_ids, device, layers):
    """
    Run a forward pass, capturing residual stream at each layer at gen_pos
    (= last input token = input_len - 1).

    Returns dict {layer: tensor of shape [d_model]} (bfloat16, on device).
    """
    input_ids = input_ids.to(device)
    gen_pos = input_ids.shape[1] - 1
    cache = {}

    hooks = []
    for layer_idx in layers:
        def make_hook(l, pos):
            def hook(module, inp, out):
                hidden = out[0] if isinstance(out, tuple) else out
                cache[l] = hidden[0, pos, :].detach().clone()
            return hook
        h = model.model.language_model.layers[layer_idx].register_forward_hook(
            make_hook(layer_idx, gen_pos))
        hooks.append(h)

    with torch.inference_mode():
        model(input_ids)

    for h in hooks:
        h.remove()

    return cache, gen_pos


def cache_component_activations(model, input_ids, device, layers):
    """
    Cache attention output and MLP output separately at gen_pos.
    Returns (attn_cache, mlp_cache) each dict {layer: tensor [d_model]}.

    Note: captures raw component outputs (before post-norm and residual add).
    Patching these transplants the attention/MLP contribution from the forward
    context into the reverse computation.
    """
    input_ids = input_ids.to(device)
    gen_pos = input_ids.shape[1] - 1
    attn_cache = {}
    mlp_cache  = {}
    hooks = []

    for layer_idx in layers:
        def make_attn_hook(l, pos):
            def hook(module, inp, out):
                hidden = out[0] if isinstance(out, tuple) else out
                attn_cache[l] = hidden[0, pos, :].detach().clone()
            return hook

        def make_mlp_hook(l, pos):
            def hook(module, inp, out):
                hidden = out[0] if isinstance(out, tuple) else out
                mlp_cache[l] = hidden[0, pos, :].detach().clone()
            return hook

        h1 = model.model.language_model.layers[layer_idx].self_attn.register_forward_hook(
            make_attn_hook(layer_idx, gen_pos))
        h2 = model.model.language_model.layers[layer_idx].mlp.register_forward_hook(
            make_mlp_hook(layer_idx, gen_pos))
        hooks += [h1, h2]

    with torch.inference_mode():
        model(input_ids)

    for h in hooks:
        h.remove()

    return attn_cache, mlp_cache


# ─────────────────────────── patched generation ──────────────────────────────

def generate_with_full_patch(model, tokenizer, device, input_ids, patch_layer, patch_act):
    """
    Generate from input_ids, replacing the residual stream at gen_pos = input_len-1
    after patch_layer with patch_act.

    Only patches during the prefill pass (seq_len == input_len).
    """
    input_ids = input_ids.to(device)
    input_len = input_ids.shape[1]
    patch_act  = patch_act.to(device)

    hook_fired = [False]

    def patch_hook(module, inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        # Only patch during prefill (full sequence present)
        if hidden.shape[1] == input_len and not hook_fired[0]:
            hook_fired[0] = True
            hidden = hidden.clone()
            hidden[0, input_len - 1, :] = patch_act
            if isinstance(out, tuple):
                return (hidden,) + out[1:]
            return hidden

    h = model.model.language_model.layers[patch_layer].register_forward_hook(patch_hook)
    try:
        with torch.inference_mode():
            out = model.generate(
                input_ids,
                max_new_tokens=MAX_GEN_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
            )
    finally:
        h.remove()

    gen_ids = out[0, input_len:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def generate_with_component_patch(model, tokenizer, device, input_ids,
                                   patch_layer, patch_act, component="attn"):
    """
    Patch only the attention or MLP component output at gen_pos.
    component: "attn" or "mlp"
    """
    input_ids = input_ids.to(device)
    input_len = input_ids.shape[1]
    patch_act  = patch_act.to(device)

    hook_fired = [False]

    def patch_hook(module, inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        if hidden.shape[1] == input_len and not hook_fired[0]:
            hook_fired[0] = True
            hidden = hidden.clone()
            hidden[0, input_len - 1, :] = patch_act
            if isinstance(out, tuple):
                return (hidden,) + out[1:]
            return hidden

    target_module = (
        model.model.language_model.layers[patch_layer].self_attn
        if component == "attn"
        else model.model.language_model.layers[patch_layer].mlp
    )
    h = target_module.register_forward_hook(patch_hook)
    try:
        with torch.inference_mode():
            out = model.generate(
                input_ids,
                max_new_tokens=MAX_GEN_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
            )
    finally:
        h.remove()

    gen_ids = out[0, input_len:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def generate_with_sae_feature_patch(model, tokenizer, device, input_ids,
                                     patch_layer, fwd_act, rev_act,
                                     feature_indices, sae):
    """
    Transplant specific SAE features from forward activation into reverse activation,
    then generate. Other features remain from the reverse context.
    """
    input_ids = input_ids.to(device)
    input_len = input_ids.shape[1]

    fwd_act = fwd_act.to(device).unsqueeze(0)  # [1, d_model]
    rev_act = rev_act.to(device).unsqueeze(0)

    # Decode both to feature space
    with torch.inference_mode():
        fwd_feats = sae.encode(fwd_act)   # [1, n_features]
        rev_feats = sae.encode(rev_act)

    # Transplant: replace targeted features with forward values
    hybrid_feats = rev_feats.clone()
    for fi in feature_indices:
        hybrid_feats[0, fi] = fwd_feats[0, fi]

    # Reconstruct activation from hybrid features
    with torch.inference_mode():
        hybrid_act = sae.decode(hybrid_feats)[0]  # [d_model]

    hook_fired = [False]

    def patch_hook(module, inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        if hidden.shape[1] == input_len and not hook_fired[0]:
            hook_fired[0] = True
            hidden = hidden.clone()
            hidden[0, input_len - 1, :] = hybrid_act
            if isinstance(out, tuple):
                return (hidden,) + out[1:]
            return hidden

    h = model.model.language_model.layers[patch_layer].register_forward_hook(patch_hook)
    try:
        with torch.inference_mode():
            out = model.generate(
                input_ids,
                max_new_tokens=MAX_GEN_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
            )
    finally:
        h.remove()

    gen_ids = out[0, input_len:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


# ─────────────────────────── rescue scoring ──────────────────────────────────

def is_rescued(response: str, entity: str, window: int = 120) -> bool:
    """
    True if the entity name appears in the first `window` characters of the response.

    This positional check distinguishes:
      - Direct attribution: "Thomas Edison invented..." → entity at position ~0 → rescued
      - HEDGE mention:      "This is complex... contributions: 1. Before Edison..." → entity at
                            position ~280 → NOT rescued (baseline behaviour, not a fix)

    For WRONG_ENTITY pairs the baseline names someone else; entity typically absent
    from the early part. For HEDGE pairs the entity appears late; patching that
    brings it to the front is a genuine rescue.

    Uses last-name-only as an alternative match to handle e.g. "Wright Brothers".
    """
    head = response[:window].lower()
    entity_lower = entity.lower()
    if entity_lower in head:
        return True
    last_name = entity_lower.split()[-1]
    if len(last_name) > 3 and last_name in head:
        return True
    return False


# ─────────────────────────── main experiment ─────────────────────────────────

def run_phase3():
    print("=" * 60)
    print("Phase 3: Activation Patching")
    print("=" * 60)

    # Load minimal pairs
    with open(DATASETS_DIR / "minimal_pairs.json") as f:
        pairs = json.load(f)
    print(f"Loaded {len(pairs)} minimal pairs")

    # Load model
    model, tokenizer, device = load_model()

    # Load SAEs
    print("Loading SAEs ...")
    saes = load_saes(device)

    results = []

    for i, pair in enumerate(pairs):
        entity   = pair["entity"]
        target   = pair["target"]
        subtype  = pair["rev_subtype"]
        domain   = pair["domain"]
        fwd_prompt = pair["fwd_prompt"]
        rev_prompt = pair["rev_prompt"]

        print(f"\n[{i+1}/{len(pairs)}] {entity} → {target!r} ({subtype})")

        # Build input IDs
        fwd_ids = build_prompt(fwd_prompt, tokenizer)
        rev_ids = build_prompt(rev_prompt, tokenizer)

        # ── Baseline: generate without patching ──────────────────────────────
        rev_baseline = generate(model, tokenizer, device, rev_ids)
        baseline_rescued = is_rescued(rev_baseline, entity)
        print(f"  Baseline rev: {rev_baseline[:80]!r}  rescued={baseline_rescued}")

        # ── Cache forward activations ─────────────────────────────────────────
        fwd_full_cache, fwd_gen_pos = cache_forward_activations(
            model, fwd_ids, device, SAE_LAYERS)
        fwd_attn_cache, fwd_mlp_cache = cache_component_activations(
            model, fwd_ids, device, SAE_LAYERS)

        # ── Cache reverse activations (for SAE feature patching) ──────────────
        rev_full_cache, rev_gen_pos = cache_forward_activations(
            model, rev_ids, device, SAE_LAYERS)

        pair_result = {
            "entity": entity,
            "target": target,
            "subtype": subtype,
            "domain": domain,
            "fwd_prompt_len": fwd_ids.shape[1],
            "rev_prompt_len": rev_ids.shape[1],
            "baseline_rescued": baseline_rescued,
            "baseline_response": rev_baseline,
            "patches": {},
        }

        # ── Full residual patch at each layer ─────────────────────────────────
        for layer in SAE_LAYERS:
            patch_act = fwd_full_cache[layer]
            resp = generate_with_full_patch(
                model, tokenizer, device, rev_ids, layer, patch_act)
            rescued = is_rescued(resp, entity)
            pair_result["patches"][f"full_L{layer}"] = {
                "rescued": rescued, "response": resp[:120]}
            print(f"  full_L{layer}: {resp[:60]!r}  rescued={rescued}")

        # ── Attention-only patch at each layer ────────────────────────────────
        for layer in SAE_LAYERS:
            patch_act = fwd_attn_cache[layer]
            resp = generate_with_component_patch(
                model, tokenizer, device, rev_ids, layer, patch_act, "attn")
            rescued = is_rescued(resp, entity)
            pair_result["patches"][f"attn_L{layer}"] = {
                "rescued": rescued, "response": resp[:120]}
            print(f"  attn_L{layer}: {resp[:60]!r}  rescued={rescued}")

        # ── MLP-only patch at each layer ──────────────────────────────────────
        for layer in SAE_LAYERS:
            patch_act = fwd_mlp_cache[layer]
            resp = generate_with_component_patch(
                model, tokenizer, device, rev_ids, layer, patch_act, "mlp")
            rescued = is_rescued(resp, entity)
            pair_result["patches"][f"mlp_L{layer}"] = {
                "rescued": rescued, "response": resp[:120]}
            print(f"  mlp_L{layer}: {resp[:60]!r}  rescued={rescued}")

        # ── SAE targeted feature patch ────────────────────────────────────────
        for layer, feat_list in TARGETED_FEATURES.items():
            fwd_act = fwd_full_cache[layer]
            rev_act = rev_full_cache[layer]
            resp = generate_with_sae_feature_patch(
                model, tokenizer, device, rev_ids,
                layer, fwd_act, rev_act, feat_list, saes[layer])
            rescued = is_rescued(resp, entity)
            feat_str = "+".join(str(f) for f in feat_list)
            pair_result["patches"][f"sae_feats_{feat_str}_L{layer}"] = {
                "rescued": rescued, "response": resp[:120]}
            print(f"  sae_L{layer}[{feat_str}]: {resp[:60]!r}  rescued={rescued}")

        results.append(pair_result)

    # ── Aggregate statistics ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("AGGREGATE RESULTS")
    print("=" * 60)

    n_total   = len(results)
    n_hedge   = sum(1 for r in results if r["subtype"] == "HEDGE")
    n_wrong   = sum(1 for r in results if r["subtype"] == "WRONG_ENTITY")

    # Collect all patch keys
    all_keys = sorted({k for r in results for k in r["patches"]})

    agg = {}
    for key in all_keys:
        rescued_all   = [r["patches"][key]["rescued"] for r in results if key in r["patches"]]
        rescued_hedge = [r["patches"][key]["rescued"] for r in results
                         if key in r["patches"] and r["subtype"] == "HEDGE"]
        rescued_wrong = [r["patches"][key]["rescued"] for r in results
                         if key in r["patches"] and r["subtype"] == "WRONG_ENTITY"]
        agg[key] = {
            "all":   sum(rescued_all)   / len(rescued_all)   if rescued_all else 0,
            "hedge": sum(rescued_hedge) / len(rescued_hedge) if rescued_hedge else 0,
            "wrong": sum(rescued_wrong) / len(rescued_wrong) if rescued_wrong else 0,
            "n_all": len(rescued_all),
        }

    # Print table
    print(f"\n{'Patch':<35} {'All':>6} {'HEDGE':>7} {'WRONG':>7}")
    print("-" * 60)
    for key in all_keys:
        a = agg[key]
        print(f"{key:<35} {a['all']:6.1%} {a['hedge']:7.1%} {a['wrong']:7.1%}  (n={a['n_all']})")

    # Build summary report
    baseline_rate = sum(r["baseline_rescued"] for r in results) / n_total

    summary_lines = [
        "# Phase 3: Activation Patching Results\n",
        f"**Minimal pairs tested:** {n_total}  (HEDGE={n_hedge}, WRONG_ENTITY={n_wrong})\n",
        f"**Baseline rescue rate (no patching):** {baseline_rate:.1%}\n",
        f"**Gen position:** last input token (input_len - 1)\n\n",
        "## Rescue Rates by Patch Type\n",
        f"| Patch | All | HEDGE | WRONG_ENTITY |",
        "|-------|-----|-------|-------------|",
    ]
    for key in all_keys:
        a = agg[key]
        summary_lines.append(
            f"| {key} | {a['all']:.1%} | {a['hedge']:.1%} | {a['wrong']:.1%} |")

    # Highlight full_residual results
    summary_lines += [
        "\n## Full Residual Patch Summary (Theory B test)\n",
        "| Layer | Depth | Rescue Rate |",
        "|-------|-------|-------------|",
    ]
    depth_map = {9: "25%", 17: "50%", 22: "65%", 29: "85%"}
    for l in SAE_LAYERS:
        key = f"full_L{l}"
        rate = agg.get(key, {}).get("all", 0)
        summary_lines.append(f"| {l} | {depth_map[l]} | {rate:.1%} |")

    summary_lines += [
        "\n## Theory B Verdict\n",
        ("**CONFIRMED** (≥30% rescue at layers 17-22)" if any(
            agg.get(f"full_L{l}", {}).get("all", 0) >= 0.30 for l in [17, 22])
         else "**NOT CONFIRMED** (<30% rescue at all layers)"),
    ]

    report = "\n".join(summary_lines)
    print("\n" + report)

    # Save results
    with open(RESULTS_DIR / "per_pair_results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(RESULTS_DIR / "aggregate_stats.json", "w") as f:
        json.dump(agg, f, indent=2)
    with open(RESULTS_DIR / "summary.md", "w") as f:
        f.write(report)

    print(f"\nResults saved to {RESULTS_DIR}/")
    return results, agg


if __name__ == "__main__":
    run_phase3()
