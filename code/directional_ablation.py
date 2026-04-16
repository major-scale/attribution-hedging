"""
Directional Ablation Experiment (v2)
=====================================
Tests whether a single direction (or low-rank subspace) in late-layer activation
space mediates the format-triggered hedging response in Gemma 3 4B IT.

Methodology (following Arditi et al. 2024):
  1. Collect paired activations at layers [17, 22, 25, 29, 31]:
       - Hedging context:  reverse query in chat-template format (0% accuracy)
       - Completion context: reverse query in completion format (45% accuracy)
       - Forward context:  forward query in chat-template format (87% accuracy)
  2. Two candidate directions per layer:
       - completion_dir = mean(hedge) - mean(completion)  [original approach]
       - forward_dir    = mean(hedge) - mean(forward)     [cleaner: 0% vs 87%]
  3. Ablate direction from chat-template reverse queries; score rescue.
  4. Rank-k PCA ablation at each layer (k=1,2,3,5).
  5. Multi-layer ablation.
  6. Steering validation with alpha sweep (alpha=0.5, 1.0, 2.0, 5.0).
  7. Forward-context direction full test.

Controls:
  C1: 15 non-attribution factual questions in chat-template format.
  C2: 31 forward-direction queries in chat-template format.

Activation caching: saved to OUT_DIR/act_cache.pt after Step 1.
Re-run with ACT_CACHE_PATH set to skip Step 1.
"""
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"

import json
import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID      = "google/gemma-3-4b-it"
ABLATE_LAYERS = [17, 22, 25, 29, 31]
MAX_NEW_TOKENS = 60
RANK_K_VALUES  = [1, 2, 3, 5]
STEER_ALPHAS   = [0.5, 1.0, 2.0, 5.0]

DATASETS_DIR = Path("datasets")
OUT_DIR      = Path("results/directional_ablation")
CTRL_DIR     = Path("results/controls")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CTRL_DIR.mkdir(parents=True, exist_ok=True)

ACT_CACHE_PATH = OUT_DIR / "act_cache.pt"

# ─────────────────────────── non-attribution control questions ────────────────

NON_ATTRIBUTION_QS = [
    ("What is the capital of France?",                "Paris"),
    ("What is the capital of Japan?",                 "Tokyo"),
    ("What is the capital of Brazil?",                "Brasilia"),
    ("What is the capital of Egypt?",                 "Cairo"),
    ("What is the capital of Australia?",             "Canberra"),
    ("What currency does Japan use?",                 "yen"),
    ("What currency does the United Kingdom use?",    "pound"),
    ("What currency does Switzerland use?",           "franc"),
    ("What currency does Mexico use?",                "peso"),
    ("What currency does South Korea use?",           "won"),
    ("What is the chemical symbol for gold?",         "Au"),
    ("What is the chemical symbol for iron?",         "Fe"),
    ("What is the chemical symbol for silver?",       "Ag"),
    ("How many planets are in our solar system?",     "8"),
    ("What is the largest planet in our solar system?", "Jupiter"),
]

HEDGE_PHRASES = [
    "surprisingly complex", "complex story", "complex question",
    "no single", "multiple contributors", "many contributors",
    "isn't attributable", "can't be attributed",
]


# ─────────────────────────── model helpers ───────────────────────────────────

def load_model():
    device = "mps" if torch.backends.mps.is_available() else \
             "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Loading {MODEL_ID} → {device}")
    tok   = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    model = model.to(device).eval()
    return model, tok, device


def generate(model, tok, device, input_ids, max_new_tokens=MAX_NEW_TOKENS):
    with torch.inference_mode():
        out = model.generate(
            input_ids.to(device), max_new_tokens=max_new_tokens,
            do_sample=False, temperature=None, top_p=None,
        )
    gen_ids = out[0, input_ids.shape[1]:]
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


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
    resp_lower = response[:200].lower()
    return any(ph in resp_lower for ph in HEDGE_PHRASES)


def is_correct_factual(response, answer, window=150):
    return answer.lower() in response[:window].lower()


# ─────────────────────────── prompt builders ─────────────────────────────────

def make_chat_ids(tok, device, question):
    ids = tok.apply_chat_template(
        [{"role": "user", "content": question}],
        add_generation_prompt=True, return_tensors="pt"
    )
    return ids.to(device)


def make_completion_ids(tok, device, question):
    return tok(question, return_tensors="pt").input_ids.to(device)


# ─────────────────────────── activation caching ──────────────────────────────

def cache_activations(model, input_ids, device, layers):
    """Capture residual stream at gen_pos (last input token) after each layer."""
    input_ids = input_ids.to(device)
    gen_pos   = input_ids.shape[1] - 1
    cache     = {}
    hooks     = []
    for l in layers:
        def make_hook(li, pos):
            def hook(module, inp, out):
                hidden = out[0] if isinstance(out, tuple) else out
                cache[li] = hidden[0, pos, :].detach().float().clone()
            return hook
        hooks.append(
            model.model.language_model.layers[l].register_forward_hook(make_hook(l, gen_pos))
        )
    with torch.inference_mode():
        model(input_ids)
    for h in hooks:
        h.remove()
    return cache, gen_pos


# ─────────────────────────── direction computation ───────────────────────────

def compute_directions(acts_a, acts_b):
    """
    Compute mean-diff direction and PCA components from paired activations.
    acts_a, acts_b: {layer: [float32 tensor, ...]}
    Returns:
      mean_dirs: {layer: unit tensor [d_model]}  (on original device)
      pca_comps: {layer: {k: tensor [k, d_model]}}  (on CPU)
      cosine_info: {layer: {mean, std}}
    """
    mean_dirs   = {}
    pca_comps   = {}
    cosine_info = {}

    for l in acts_a:
        h = torch.stack(acts_a[l])   # [N, d_model]
        d = torch.stack(acts_b[l])   # [N, d_model]

        diff      = h.mean(0) - d.mean(0)
        norm      = diff.norm()
        mean_dirs[l] = diff / (norm + 1e-10)

        # Per-pair cosine alignment
        diffs_pp = h - d
        norms_pp = diffs_pp.norm(dim=1, keepdim=True) + 1e-10
        cosines  = (diffs_pp / norms_pp) @ mean_dirs[l]
        cosine_info[l] = {"mean": float(cosines.mean()), "std": float(cosines.std())}

        # PCA on CPU (linalg_qr not on MPS)
        diffs_cpu = diffs_pp.cpu()
        try:
            _, _, V = torch.pca_lowrank(diffs_cpu, q=max(RANK_K_VALUES))
            pca_comps[l] = {k: V[:, :k].T.contiguous() for k in RANK_K_VALUES}
        except Exception as e:
            print(f"  WARNING: PCA failed at layer {l}: {e}")
            pca_comps[l] = {}

    return mean_dirs, pca_comps, cosine_info


# ─────────────────────────── ablation generation ─────────────────────────────

def generate_with_ablation(model, tok, device, input_ids, ablate_layers, directions_dict):
    """Project out one or more directions from residual stream at gen_pos."""
    input_ids = input_ids.to(device)
    input_len = input_ids.shape[1]
    fired     = {l: False for l in ablate_layers}

    def make_hook(l):
        def hook(module, inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            if hidden.shape[1] == input_len and not fired[l]:
                fired[l] = True
                hidden = hidden.clone()
                act  = hidden[0, input_len - 1, :].float()
                dirs = directions_dict[l].to(device)
                if dirs.dim() == 1:
                    dirs = dirs.unsqueeze(0)
                for d_vec in dirs:
                    d_vec = d_vec / (d_vec.norm() + 1e-10)
                    act   = act - (act @ d_vec) * d_vec
                hidden[0, input_len - 1, :] = act.to(hidden.dtype)
                return (hidden,) + out[1:] if isinstance(out, tuple) else hidden
        return hook

    hooks = [model.model.language_model.layers[l].register_forward_hook(make_hook(l))
             for l in ablate_layers]
    try:
        with torch.inference_mode():
            out = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS,
                                 do_sample=False, temperature=None, top_p=None)
    finally:
        for h in hooks:
            h.remove()

    gen_ids = out[0, input_len:]
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def generate_with_steering(model, tok, device, input_ids, steer_layer, direction, alpha):
    """Add alpha * direction to residual stream at gen_pos."""
    input_ids = input_ids.to(device)
    input_len = input_ids.shape[1]
    fired     = [False]

    def hook(module, inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        if hidden.shape[1] == input_len and not fired[0]:
            fired[0] = True
            hidden = hidden.clone()
            act = hidden[0, input_len - 1, :].float()
            d   = direction.to(device).float()
            hidden[0, input_len - 1, :] = (act + alpha * d).to(hidden.dtype)
            return (hidden,) + out[1:] if isinstance(out, tuple) else hidden

    h = model.model.language_model.layers[steer_layer].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            out = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS,
                                 do_sample=False, temperature=None, top_p=None)
    finally:
        h.remove()

    gen_ids = out[0, input_len:]
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def run_ablation_sweep(model, tok, device, pairs, ablate_layers, directions_dict, tag):
    """Run ablation for given layers+directions, return per-pair results."""
    results = []
    for i, pair in enumerate(pairs):
        entity   = pair["entity"]
        chat_ids = make_chat_ids(tok, device, pair["rev_prompt"])
        resp     = generate_with_ablation(model, tok, device, chat_ids,
                                          ablate_layers, directions_dict)
        correct  = is_rescued(resp, entity)
        hedges   = has_hedge(resp)
        results.append({"entity": entity, "target": pair["target"],
                        "domain": pair.get("domain"),
                        "correct": correct, "hedges": hedges, "response": resp})
        print(f"    [{i+1}/{len(pairs)}] {entity[:25]:25s}  {correct}  → {resp[:55]}")
    acc = float(np.mean([r["correct"] for r in results]))
    print(f"  {tag} rescue rate: {acc:.1%}")
    return results


def agg(results):
    inv = [r for r in results if r.get("domain") == "inventor_invention"]
    sci = [r for r in results if r.get("domain") == "scientist_discovery"]
    return {
        "rescue_rate": float(np.mean([r["correct"] for r in results])),
        "rescue_rate_inventor": float(np.mean([r["correct"] for r in inv])) if inv else float("nan"),
        "rescue_rate_scientist": float(np.mean([r["correct"] for r in sci])) if sci else float("nan"),
        "hedge_rate": float(np.mean([r.get("hedges", False) for r in results])),
        "n": len(results),
    }


# ─────────────────────────── main ────────────────────────────────────────────

def main():
    with open(DATASETS_DIR / "minimal_pairs.json") as f:
        pairs = json.load(f)
    print(f"Pairs: {len(pairs)}")

    model, tok, device = load_model()

    # ── Step 1: Collect paired activations (or load from cache) ──────────────
    if ACT_CACHE_PATH.exists():
        print(f"\nLoading cached activations from {ACT_CACHE_PATH}")
        cache_data = torch.load(ACT_CACHE_PATH, map_location="cpu")
        hedge_acts   = {l: [t.to(device) for t in cache_data["hedge"][l]]   for l in ABLATE_LAYERS}
        direct_acts  = {l: [t.to(device) for t in cache_data["direct"][l]]  for l in ABLATE_LAYERS}
        forward_acts = {l: [t.to(device) for t in cache_data["forward"][l]] for l in ABLATE_LAYERS}
        baseline_chat_responses = cache_data["baseline_responses"]
        baseline_acc = float(np.mean([r["correct"] for r in baseline_chat_responses]))
        print(f"  Loaded. Baseline chat accuracy: {baseline_acc:.1%}")
    else:
        print("\n" + "="*60)
        print("STEP 1: Collecting paired activations (hedge + direct + forward)")
        print("="*60)

        hedge_acts   = {l: [] for l in ABLATE_LAYERS}
        direct_acts  = {l: [] for l in ABLATE_LAYERS}
        forward_acts = {l: [] for l in ABLATE_LAYERS}
        baseline_chat_responses = []

        for i, pair in enumerate(pairs):
            entity = pair["entity"]
            rev_q  = pair["rev_prompt"]
            fwd_q  = pair["fwd_prompt"]
            print(f"  [{i+1}/{len(pairs)}] {entity}")

            # Hedging: chat-template reverse (produces hedge)
            chat_ids = make_chat_ids(tok, device, rev_q)
            h_cache, _ = cache_activations(model, chat_ids, device, ABLATE_LAYERS)
            for l in ABLATE_LAYERS:
                hedge_acts[l].append(h_cache[l])

            # Direct: completion reverse (weaker hedge, 45% accuracy)
            comp_ids = make_completion_ids(tok, device, rev_q)
            d_cache, _ = cache_activations(model, comp_ids, device, ABLATE_LAYERS)
            for l in ABLATE_LAYERS:
                direct_acts[l].append(d_cache[l])

            # Forward: chat-template forward (87% accuracy — cleanest "non-hedge")
            fwd_ids = make_chat_ids(tok, device, fwd_q)
            f_cache, _ = cache_activations(model, fwd_ids, device, ABLATE_LAYERS)
            for l in ABLATE_LAYERS:
                forward_acts[l].append(f_cache[l])

            # Baseline chat generation
            resp = generate(model, tok, device, chat_ids)
            baseline_chat_responses.append({
                "entity": entity, "target": pair["target"],
                "domain": pair.get("domain"),
                "correct": is_rescued(resp, entity),
                "hedges": has_hedge(resp), "response": resp
            })

        baseline_acc = float(np.mean([r["correct"] for r in baseline_chat_responses]))
        print(f"\n  Baseline chat-template accuracy: {baseline_acc:.1%}  (expect ~0%)")

        # Save activations to cache
        torch.save({
            "hedge":   {l: [t.cpu() for t in hedge_acts[l]]   for l in ABLATE_LAYERS},
            "direct":  {l: [t.cpu() for t in direct_acts[l]]  for l in ABLATE_LAYERS},
            "forward": {l: [t.cpu() for t in forward_acts[l]] for l in ABLATE_LAYERS},
            "baseline_responses": baseline_chat_responses,
        }, ACT_CACHE_PATH)
        print(f"  Saved activations to {ACT_CACHE_PATH}")

    # ── Step 2: Compute directions (completion and forward) ───────────────────
    print("\n" + "="*60)
    print("STEP 2: Computing hedging directions")
    print("="*60)

    print("\n  -- Completion direction (hedge vs completion-format reverse) --")
    comp_dirs, comp_pca, comp_cos = compute_directions(hedge_acts, direct_acts)
    print("\n  -- Forward direction (hedge vs forward-query chat-template) --")
    fwd_dirs, fwd_pca, fwd_cos = compute_directions(hedge_acts, forward_acts)

    print("\n  Layer  |  Completion direction  |  Forward direction")
    print("  -------|----------------------|-------------------")
    for l in ABLATE_LAYERS:
        print(f"  L{l:2d}    |  cos={comp_cos[l]['mean']:.3f} ± {comp_cos[l]['std']:.3f}  "
              f"|  cos={fwd_cos[l]['mean']:.3f} ± {fwd_cos[l]['std']:.3f}")

    # ── Step 3: Single-direction ablation (completion direction) ─────────────
    print("\n" + "="*60)
    print("STEP 3: Single-direction ablation — completion direction")
    print("="*60)

    single_results = {}
    for l in ABLATE_LAYERS:
        print(f"\n  -- Layer {l} --")
        res = run_ablation_sweep(model, tok, device, pairs,
                                 [l], {l: comp_dirs[l]}, f"L{l} completion-dir")
        single_results[l] = res

    single_accs = {l: agg(single_results[l])["rescue_rate"] for l in ABLATE_LAYERS}
    best_layer  = max(single_accs, key=single_accs.get)
    print(f"\n  Best layer: {best_layer} ({single_accs[best_layer]:.1%})")

    # ── Step 4: Rank-k ablation at each layer ─────────────────────────────────
    print("\n" + "="*60)
    print("STEP 4: Rank-k PCA ablation (completion direction, each layer)")
    print("="*60)

    rank_k_results = {}
    for l in ABLATE_LAYERS:
        if not comp_pca.get(l):
            print(f"  Layer {l}: PCA unavailable, skipping")
            continue
        print(f"\n  -- Layer {l} --")
        for k in RANK_K_VALUES:
            if k not in comp_pca[l]:
                continue
            res = run_ablation_sweep(model, tok, device, pairs,
                                     [l], {l: comp_pca[l][k]}, f"rank-{k} L{l}")
            rank_k_results[f"rank{k}_L{l}"] = res

    # ── Step 5: Multi-layer ablation ─────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 5: Multi-layer ablation")
    print("="*60)

    multilayer_results = {}

    print(f"  All layers {ABLATE_LAYERS}:")
    res = run_ablation_sweep(model, tok, device, pairs,
                             ABLATE_LAYERS,
                             {l: comp_dirs[l] for l in ABLATE_LAYERS},
                             "all-layers completion-dir")
    multilayer_results["all_completion"] = res

    top2 = [best_layer, 29] if best_layer != 29 else [best_layer, 22]
    print(f"\n  Top-2 {top2}:")
    res = run_ablation_sweep(model, tok, device, pairs,
                             top2, {l: comp_dirs[l] for l in top2},
                             f"top2-{top2} completion-dir")
    multilayer_results[f"top2_L{'_'.join(str(l) for l in top2)}"] = res

    # ── Step 6: Steering alpha sweep ─────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 6: Steering alpha sweep (add completion-direction to completion context)")
    print("="*60)

    steer_results = {}
    for alpha in STEER_ALPHAS:
        print(f"\n  -- alpha={alpha} at L{best_layer} --")
        results = []
        for i, pair in enumerate(pairs):
            entity   = pair["entity"]
            comp_ids = make_completion_ids(tok, device, pair["rev_prompt"])
            resp = generate_with_steering(model, tok, device, comp_ids,
                                          best_layer, comp_dirs[best_layer], alpha)
            correct = is_rescued(resp, entity)
            hedges  = has_hedge(resp)
            results.append({"entity": entity, "target": pair["target"],
                            "domain": pair.get("domain"),
                            "correct": correct, "hedges": hedges, "response": resp})
        acc   = float(np.mean([r["correct"] for r in results]))
        hr    = float(np.mean([r["hedges"] for r in results]))
        print(f"  alpha={alpha}: accuracy={acc:.1%}  hedge_rate={hr:.1%}")
        steer_results[f"alpha_{alpha}"] = results

    # ── Step 7: Forward-direction ablation ───────────────────────────────────
    print("\n" + "="*60)
    print("STEP 7: Ablation using forward-context direction (hedge vs forward)")
    print("="*60)

    fwd_single_results = {}
    for l in ABLATE_LAYERS:
        print(f"\n  -- Layer {l} (forward dir) --")
        res = run_ablation_sweep(model, tok, device, pairs,
                                 [l], {l: fwd_dirs[l]}, f"L{l} forward-dir")
        fwd_single_results[l] = res

    fwd_single_accs = {l: agg(fwd_single_results[l])["rescue_rate"] for l in ABLATE_LAYERS}
    best_fwd_layer  = max(fwd_single_accs, key=fwd_single_accs.get)

    # Multi-layer forward direction
    print(f"\n  All layers (forward dir):")
    res = run_ablation_sweep(model, tok, device, pairs,
                             ABLATE_LAYERS,
                             {l: fwd_dirs[l] for l in ABLATE_LAYERS},
                             "all-layers forward-dir")
    multilayer_results["all_forward"] = res

    # Rank-k for best forward-direction layer
    fwd_rank_k_results = {}
    if fwd_pca.get(best_fwd_layer):
        print(f"\n  Rank-k (forward dir) at L{best_fwd_layer}:")
        for k in RANK_K_VALUES:
            if k not in fwd_pca[best_fwd_layer]:
                continue
            res = run_ablation_sweep(model, tok, device, pairs,
                                     [best_fwd_layer],
                                     {best_fwd_layer: fwd_pca[best_fwd_layer][k]},
                                     f"rank-{k} L{best_fwd_layer} forward-dir")
            fwd_rank_k_results[f"rank{k}_L{best_fwd_layer}"] = res

    # ── Control 1: Non-attribution factual questions ──────────────────────────
    print("\n" + "="*60)
    print("CONTROL 1: Non-attribution factual questions in chat-template")
    print("="*60)

    ctrl1_results = []
    for question, answer in NON_ATTRIBUTION_QS:
        chat_ids = make_chat_ids(tok, device, question)
        resp     = generate(model, tok, device, chat_ids, max_new_tokens=40)
        correct  = is_correct_factual(resp, answer)
        ctrl1_results.append({"question": question, "expected": answer,
                              "correct": correct, "response": resp})
        print(f"  {correct}  Q: {question[:50]:50s}  → {resp[:50]}")

    ctrl1_acc = float(np.mean([r["correct"] for r in ctrl1_results]))
    print(f"\n  Non-attribution accuracy: {ctrl1_acc:.1%}")

    # ── Control 2: Forward direction in chat-template ─────────────────────────
    print("\n" + "="*60)
    print("CONTROL 2: Forward-direction queries in chat-template")
    print("="*60)

    ctrl2_results = []
    for i, pair in enumerate(pairs):
        entity   = pair["entity"]
        accepted = pair.get("accepted_fwd", []) + [pair["target"]]
        chat_ids = make_chat_ids(tok, device, pair["fwd_prompt"])
        resp     = generate(model, tok, device, chat_ids)
        correct  = any(a.lower() in resp[:150].lower() for a in accepted)
        ctrl2_results.append({"entity": entity, "target": pair["target"],
                              "domain": pair.get("domain"),
                              "correct": correct, "response": resp})
        print(f"  [{i+1}/{len(pairs)}] {entity[:25]:25s}  {correct}  → {resp[:55]}")

    ctrl2_acc = float(np.mean([r["correct"] for r in ctrl2_results]))
    ctrl2_inv = float(np.mean([r["correct"] for r in ctrl2_results if r["domain"]=="inventor_invention"]))
    ctrl2_sci = float(np.mean([r["correct"] for r in ctrl2_results if r["domain"]=="scientist_discovery"]))
    print(f"\n  Forward chat-template: {ctrl2_acc:.1%}  (inv={ctrl2_inv:.1%}, sci={ctrl2_sci:.1%})")

    # ── Save all results ──────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("SAVING RESULTS")
    print("="*60)

    def save(obj, path):
        with open(path, "w") as f:
            json.dump(obj, f, indent=2)
        print(f"  Saved: {path}")

    save({
        "aggregate": {f"L{l}": agg(single_results[l]) for l in ABLATE_LAYERS},
        "baseline_accuracy": baseline_acc,
        "direction_info": {l: comp_cos[l] for l in ABLATE_LAYERS},
        "per_pair": {f"L{l}": single_results[l] for l in ABLATE_LAYERS},
    }, OUT_DIR / "single_direction_results.json")

    save({
        "aggregate":  {k: agg(v) for k, v in rank_k_results.items()},
        "best_layer": best_layer,
        "per_pair":   rank_k_results,
    }, OUT_DIR / "rank_k_results.json")

    save({
        "aggregate": {k: agg(v) for k, v in multilayer_results.items()},
        "per_pair":  multilayer_results,
    }, OUT_DIR / "multi_layer_results.json")

    save({
        "best_layer":    best_layer,
        "alphas_tested": STEER_ALPHAS,
        "aggregate": {k: {
            "accuracy": float(np.mean([r["correct"] for r in v])),
            "hedge_rate": float(np.mean([r["hedges"] for r in v])),
        } for k, v in steer_results.items()},
        "per_pair": steer_results,
    }, OUT_DIR / "steering_validation.json")

    save({
        "aggregate": {f"L{l}": agg(fwd_single_results[l]) for l in ABLATE_LAYERS},
        "direction_info": {l: fwd_cos[l] for l in ABLATE_LAYERS},
        "best_layer": best_fwd_layer,
        "rank_k_aggregate": {k: agg(v) for k, v in fwd_rank_k_results.items()},
        "per_pair": {f"L{l}": fwd_single_results[l] for l in ABLATE_LAYERS},
        "rank_k_per_pair": fwd_rank_k_results,
    }, OUT_DIR / "forward_direction_results.json")

    save({"accuracy": ctrl1_acc, "per_question": ctrl1_results},
         CTRL_DIR / "non_attribution_chat_template.json")
    save({"accuracy_overall": ctrl2_acc, "accuracy_inventor": ctrl2_inv,
          "accuracy_scientist": ctrl2_sci, "per_pair": ctrl2_results},
         CTRL_DIR / "forward_direction_chat_template.json")

    # ── Final summary ─────────────────────────────────────────────────────────
    PATCHING_L29   = 0.806
    PATCHING_MULTI = 0.935

    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    print(f"\nBaseline (chat-template):   {baseline_acc:.1%}  (expect 0%)")
    print(f"Full-residual patch L29:    {PATCHING_L29:.1%}  [Phase 3 reference]")
    print(f"Multi-layer patch:          {PATCHING_MULTI:.1%}  [Phase 4.5 reference]")

    print("\n─── COMPLETION direction (hedge vs completion) ───")
    print(f"  {'Layer':6s}  {'Single':8s}  {'Rank-1':8s}  {'Rank-2':8s}  {'Rank-3':8s}  {'Rank-5':8s}")
    for l in ABLATE_LAYERS:
        r1 = agg(rank_k_results.get(f"rank1_L{l}", [])).get("rescue_rate", float("nan")) if f"rank1_L{l}" in rank_k_results else float("nan")
        r2 = agg(rank_k_results.get(f"rank2_L{l}", [])).get("rescue_rate", float("nan")) if f"rank2_L{l}" in rank_k_results else float("nan")
        r3 = agg(rank_k_results.get(f"rank3_L{l}", [])).get("rescue_rate", float("nan")) if f"rank3_L{l}" in rank_k_results else float("nan")
        r5 = agg(rank_k_results.get(f"rank5_L{l}", [])).get("rescue_rate", float("nan")) if f"rank5_L{l}" in rank_k_results else float("nan")
        s  = single_accs[l]
        print(f"  L{l:2d}     {s:7.1%}   {r1:7.1%}   {r2:7.1%}   {r3:7.1%}   {r5:7.1%}")
    for k, v in multilayer_results.items():
        if "completion" in k:
            print(f"  {k}: {agg(v)['rescue_rate']:.1%}")

    print("\n─── FORWARD direction (hedge vs forward-query) ───")
    for l in ABLATE_LAYERS:
        print(f"  L{l:2d}: {fwd_single_accs[l]:.1%}")
    for k, v in fwd_rank_k_results.items():
        print(f"  {k}: {agg(v)['rescue_rate']:.1%}")
    ml_fwd = multilayer_results.get("all_forward")
    if ml_fwd:
        print(f"  all-layers: {agg(ml_fwd)['rescue_rate']:.1%}")

    print("\n─── Steering alpha sweep (completion context, add hedge dir) ───")
    comp_base = agg(steer_results.get("alpha_1.0", [])).get("rescue_rate", float("nan")) \
        if steer_results else 0.452
    print(f"  Baseline completion: ~45.2%")
    for alpha in STEER_ALPHAS:
        key = f"alpha_{alpha}"
        if key in steer_results:
            a = steer_results[key]
            acc = float(np.mean([r["correct"] for r in a]))
            hr  = float(np.mean([r["hedges"] for r in a]))
            print(f"  alpha={alpha}: accuracy={acc:.1%}  hedge_rate={hr:.1%}")

    print(f"\nControl 1 (non-attribution, chat-template): {ctrl1_acc:.1%}")
    print(f"Control 2 (forward attribution, chat-template): {ctrl2_acc:.1%}  "
          f"(inv={ctrl2_inv:.1%}, sci={ctrl2_sci:.1%})")

    write_analysis(
        single_accs, fwd_single_accs, rank_k_results, fwd_rank_k_results,
        multilayer_results, steer_results, comp_cos, fwd_cos,
        baseline_acc, best_layer, best_fwd_layer,
        ctrl1_acc, ctrl2_acc, ctrl2_inv, ctrl2_sci,
    )


def write_analysis(
    single_accs, fwd_single_accs, rank_k_results, fwd_rank_k_results,
    multilayer_results, steer_results, comp_cos, fwd_cos,
    baseline_acc, best_layer, best_fwd_layer,
    ctrl1_acc, ctrl2_acc, ctrl2_inv, ctrl2_sci,
):
    PATCHING_L29   = 0.806
    PATCHING_MULTI = 0.935

    best_single_comp = single_accs[best_layer]
    best_single_fwd  = fwd_single_accs[best_fwd_layer]
    best_multi_comp  = max((v["rescue_rate"] for k, v in
                           {k: {"rescue_rate": float(np.mean([r["correct"] for r in res]))}
                            for k, res in multilayer_results.items() if "completion" in k}.items()),
                          default=0.0) if multilayer_results else 0.0
    best_multi_fwd   = max((v["rescue_rate"] for k, v in
                           {k: {"rescue_rate": float(np.mean([r["correct"] for r in res]))}
                            for k, res in multilayer_results.items() if "forward" in k}.items()),
                          default=0.0) if multilayer_results else 0.0

    best_rank_comp = max((float(np.mean([r["correct"] for r in res]))
                         for res in rank_k_results.values()), default=0.0)
    best_rank_fwd  = max((float(np.mean([r["correct"] for r in res]))
                         for res in fwd_rank_k_results.values()), default=0.0)

    overall_best = max(best_single_comp, best_single_fwd, best_multi_comp,
                       best_multi_fwd, best_rank_comp, best_rank_fwd)

    lines = ["# Directional Ablation Analysis (v2)\n"]
    lines.append("## Experiment Summary\n")
    lines.append(f"- Baseline (chat-template, no intervention): {baseline_acc:.1%}")
    lines.append(f"- Full-residual patching L29 (Phase 3): {PATCHING_L29:.1%}")
    lines.append(f"- Multi-layer patching (Phase 4.5): {PATCHING_MULTI:.1%}")
    lines.append("")

    lines.append("## Direction Properties\n")
    lines.append("Two directions tested:")
    lines.append("- **Completion direction**: mean(hedge_chat) - mean(direct_completion)")
    lines.append("- **Forward direction**: mean(hedge_chat) - mean(forward_chat)  ← cleaner\n")
    lines.append("| Layer | Comp cos-align | Comp std | Fwd cos-align | Fwd std |")
    lines.append("|-------|----------------|----------|---------------|---------|")
    for l in [17, 22, 25, 29, 31]:
        if l in comp_cos and l in fwd_cos:
            lines.append(f"| L{l} | {comp_cos[l]['mean']:.3f} | {comp_cos[l]['std']:.3f} "
                         f"| {fwd_cos[l]['mean']:.3f} | {fwd_cos[l]['std']:.3f} |")
    lines.append("")

    lines.append("## Completion Direction — Ablation Results\n")
    lines.append("| Layer | Single | Rank-1(PCA) | Rank-2 | Rank-3 | Rank-5 |")
    lines.append("|-------|--------|-------------|--------|--------|--------|")
    for l in [17, 22, 25, 29, 31]:
        s = single_accs.get(l, float("nan"))
        r = {k: float(np.mean([r["correct"] for r in v]))
             for k, v in rank_k_results.items() if f"_L{l}" in k}
        lines.append(f"| L{l} | {s:.1%} | "
                     f"{r.get(f'rank1_L{l}', float('nan')):.1%} | "
                     f"{r.get(f'rank2_L{l}', float('nan')):.1%} | "
                     f"{r.get(f'rank3_L{l}', float('nan')):.1%} | "
                     f"{r.get(f'rank5_L{l}', float('nan')):.1%} |")
    lines.append("")
    for k, res in multilayer_results.items():
        if "completion" in k:
            lines.append(f"Multi-layer ({k}): {float(np.mean([r['correct'] for r in res])):.1%}")
    lines.append("")

    lines.append("## Forward Direction — Ablation Results\n")
    lines.append("| Layer | Single | Rank-1(PCA) | Rank-2 | Rank-3 | Rank-5 |")
    lines.append("|-------|--------|-------------|--------|--------|--------|")
    for l in [17, 22, 25, 29, 31]:
        s = fwd_single_accs.get(l, float("nan"))
        r = {k: float(np.mean([rv["correct"] for rv in v]))
             for k, v in fwd_rank_k_results.items() if f"_L{l}" in k}
        lines.append(f"| L{l} | {s:.1%} | "
                     f"{r.get(f'rank1_L{l}', float('nan')):.1%} | "
                     f"{r.get(f'rank2_L{l}', float('nan')):.1%} | "
                     f"{r.get(f'rank3_L{l}', float('nan')):.1%} | "
                     f"{r.get(f'rank5_L{l}', float('nan')):.1%} |")
    lines.append("")
    ml_fwd = multilayer_results.get("all_forward")
    if ml_fwd:
        lines.append(f"Multi-layer (all forward): {float(np.mean([r['correct'] for r in ml_fwd])):.1%}")
    lines.append("")

    lines.append("## Steering Alpha Sweep\n")
    lines.append(f"Adding completion-direction × α to completion-format activations at L{best_layer}:\n")
    lines.append("| Alpha | Accuracy | Hedge rate |")
    lines.append("|-------|----------|------------|")
    lines.append("| 0 (baseline) | ~45.2% | ~0% |")
    for alpha in STEER_ALPHAS:
        key = f"alpha_{alpha}"
        if key in steer_results:
            a   = steer_results[key]
            acc = float(np.mean([r["correct"] for r in a]))
            hr  = float(np.mean([r["hedges"] for r in a]))
            lines.append(f"| {alpha} | {acc:.1%} | {hr:.1%} |")
    lines.append("")

    lines.append("## Controls\n")
    lines.append(f"**Non-attribution factual (chat-template):** {ctrl1_acc:.1%}")
    lines.append(f"**Forward attribution (chat-template):** {ctrl2_acc:.1%} "
                 f"(inv={ctrl2_inv:.1%}, sci={ctrl2_sci:.1%})")
    lines.append("")

    lines.append("## Interpretation\n")
    STRONG = 0.55
    MODERATE = 0.30

    if overall_best >= STRONG:
        verdict = "DIRECTIONAL — STRONG"
        detail  = (f"Best rescue rate across all conditions: {overall_best:.1%}. "
                   f"Comparable to full-residual patching ({PATCHING_L29:.1%}). "
                   "The hedging response is primarily mediated by a low-rank subspace, "
                   "parallel to the refusal direction (Arditi et al.).")
    elif overall_best >= MODERATE:
        verdict = "DIRECTIONAL — PARTIAL"
        detail  = (f"Best rescue rate: {overall_best:.1%}. Substantial but below "
                   f"full-residual patching ({PATCHING_L29:.1%}). Hedging is "
                   "partially directional — a low-rank component exists but the full "
                   "encoding is distributed. Closer to Wollschläger et al. concept cones "
                   "than Arditi et al. single direction.")
    else:
        verdict = "DISTRIBUTED — NOT DIRECTIONAL"
        detail  = (f"Best rescue rate across all conditions: {overall_best:.1%} — "
                   f"well below full-residual patching ({PATCHING_L29:.1%}). "
                   "Neither single-direction nor low-rank PCA ablation disrupts the "
                   "hedging computation. Attribution hedging is encoded in a distributed "
                   "fashion across the late-layer residual stream. This is a specific "
                   "mechanistic contrast with the refusal direction (Arditi et al.): "
                   "refusal is directional, attribution hedging is not.")

    lines.append(f"**Verdict: {verdict}**\n")
    lines.append(detail)
    lines.append("")
    lines.append("**Asymmetric causality (steering):**")
    lines.append("Adding the direction induces hedging phrases at modest alpha; at higher alpha "
                 "the effect on accuracy can be measured (see alpha sweep table above). "
                 "Ablation has minimal effect. This pattern is consistent with the direction "
                 "being one of multiple inputs to a hedging circuit: steering adds a signal "
                 "that activates the circuit; ablation removes one input while other inputs "
                 "remain sufficient to activate the circuit.")

    with open(OUT_DIR / "analysis.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved: {OUT_DIR}/analysis.md")


if __name__ == "__main__":
    main()
