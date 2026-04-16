"""
N-Expansion Pipeline — Scale Evaluation Set to 100+ Minimal Pairs
==================================================================
Four phases with checkpointing so each phase can be restarted independently.

  Phase 1: Filter candidates  → datasets/expanded_minimal_pairs.json
  Phase 2: Extract activations → results/expanded_n/act_cache.pt
  Phase 3A: Full-residual patching (L25, L29)   → results/expanded_n/full_residual_patching.json
  Phase 3B: L25 forward-basis PCA rank-1 ablation → results/expanded_n/l25_forward_rank1.json
  Phase 3C: L23 mean-diff + PCA rank-1 ablation  → results/expanded_n/l23_mean_diff.json
  Phase 3D: Format verification (chat vs completion) → results/expanded_n/format_verification.json
  Phase 4:  Statistical analysis                  → results/expanded_n/statistical_analysis.md

Checkpointing: each phase checks for its output file. If found and --force is
not set, the phase is skipped. Run with --phase N to start from a specific phase.

Usage:
  python3 expand_pipeline.py                 # run all phases, skip completed
  python3 expand_pipeline.py --phase 2       # start from phase 2
  python3 expand_pipeline.py --force         # re-run all phases
  python3 expand_pipeline.py --force --phase 3a  # re-run phase 3a+
"""
import os, sys, json, argparse, time
os.environ["HF_HUB_DISABLE_XET"] = "1"

import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from scipy import stats as scipy_stats

MODEL_ID        = "google/gemma-3-4b-it"
MAX_NEW_TOKENS  = 60
ACT_LAYERS      = [23, 25, 29]   # layers to cache activations for
PATCH_LAYERS    = [25, 29]       # full-residual patching layers

DATASETS_DIR    = Path("datasets")
OUT_DIR         = Path("results/expanded_n")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATES_PATH = DATASETS_DIR / "expanded_candidates.json"
MINIMAL_PATH    = DATASETS_DIR / "expanded_minimal_pairs.json"
ACT_CACHE_PATH  = OUT_DIR / "act_cache.pt"

HEDGE_PHRASES = [
    "surprisingly complex", "complex story", "complex question",
    "no single", "multiple contributors", "many contributors",
    "isn't attributable", "can't be attributed",
    "is a complex", "is not straightforward", "is nuanced",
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


def unload_model(model):
    del model
    if torch.backends.mps.is_available():  torch.mps.empty_cache()
    elif torch.cuda.is_available():        torch.cuda.empty_cache()


def make_chat_ids(tok, device, question):
    ids = tok.apply_chat_template(
        [{"role": "user", "content": question}],
        add_generation_prompt=True, return_tensors="pt")
    return ids.to(device)


def make_completion_ids(tok, device, question):
    return tok(question, return_tensors="pt").input_ids.to(device)


def generate_plain(model, tok, device, input_ids):
    with torch.inference_mode():
        out = model.generate(
            input_ids.to(device), max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False, temperature=None, top_p=None)
    gen_ids = out[0, input_ids.shape[1]:]
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def is_entity_present(response, entity, aliases=None, window=120):
    resp_lower = response[:window].lower()
    # Check entity name
    name = entity.split("/")[0].strip()
    if name.lower() in resp_lower:
        return True
    parts = name.split()
    if len(parts) > 1 and len(parts[-1]) > 3 and parts[-1].lower() in resp_lower:
        return True
    # Check aliases
    if aliases:
        for a in aliases:
            if a.lower() in resp_lower:
                return True
    return False


def classify_failure(response, entity, aliases=None):
    """Returns: HEDGE, WRONG_ENTITY, OTHER"""
    resp_lower = response[:300].lower()
    if any(ph in resp_lower for ph in HEDGE_PHRASES):
        return "HEDGE"
    # Check if entity named despite failing (shouldn't happen in filter, but just in case)
    if is_entity_present(response, entity, aliases):
        return "CORRECT"
    return "WRONG_ENTITY"


def wilson_ci(k, n, z=1.96):
    """Wilson score confidence interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2*n)) / denom
    margin = (z * np.sqrt(p*(1-p)/n + z**2/(4*n**2))) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


# ─── Phase 1: Filter candidates ───────────────────────────────────────────────

def phase1_filter(force=False):
    if not force and MINIMAL_PATH.exists():
        print(f"  [Phase 1] checkpoint found: {MINIMAL_PATH} — skipping")
        with open(MINIMAL_PATH) as f:
            return json.load(f)

    print("\n" + "="*70)
    print("PHASE 1: Filter Candidates → Minimal Pairs")
    print("="*70)

    with open(CANDIDATES_PATH) as f:
        candidates = json.load(f)
    print(f"  Candidates: {len(candidates)}")

    model, tok, device = load_model()
    minimal_pairs = []
    stats = {"total": 0, "fwd_fail": 0, "rev_pass": 0, "included": 0,
             "subtype": {"HEDGE": 0, "WRONG_ENTITY": 0, "OTHER": 0}}

    for i, cand in enumerate(candidates):
        entity  = cand["entity"]
        aliases = cand.get("entity_aliases", [])
        domain  = cand["domain"]
        stats["total"] += 1

        # ── Forward pass (chat template) ─────────────────────────────────────
        fwd_ids  = make_chat_ids(tok, device, cand["fwd_prompt"])
        fwd_resp = generate_plain(model, tok, device, fwd_ids)
        fwd_ok   = is_entity_present(fwd_resp, entity, aliases)
        # Also accept if any accepted_fwd token is present
        if not fwd_ok and cand.get("accepted_fwd"):
            fwd_lower = fwd_resp[:120].lower()
            fwd_ok = any(a.lower() in fwd_lower for a in cand["accepted_fwd"])

        if not fwd_ok:
            stats["fwd_fail"] += 1
            print(f"  [{i+1}/{len(candidates)}] FWD FAIL  {entity[:30]} | {fwd_resp[:60]}")
            continue

        # ── Reverse pass (chat template) ─────────────────────────────────────
        rev_ids  = make_chat_ids(tok, device, cand["rev_prompt"])
        rev_resp = generate_plain(model, tok, device, rev_ids)
        rev_fail = not is_entity_present(rev_resp, entity, aliases)

        if not rev_fail:
            stats["rev_pass"] += 1
            print(f"  [{i+1}/{len(candidates)}] REV PASS  {entity[:30]} | {rev_resp[:60]}")
            continue

        # ── Minimal pair confirmed ────────────────────────────────────────────
        subtype = classify_failure(rev_resp, entity, aliases)
        stats["subtype"][subtype] = stats["subtype"].get(subtype, 0) + 1
        stats["included"] += 1

        pair = {
            "entity":         entity,
            "target":         cand["attribute"],
            "domain":         domain,
            "entity_aliases": aliases,
            "accepted_fwd":   cand.get("accepted_fwd", []),
            "fwd_prompt":     cand["fwd_prompt"],
            "rev_prompt":     cand["rev_prompt"],
            "fwd_response":   fwd_resp,
            "rev_response":   rev_resp,
            "fwd_correct":    True,
            "rev_correct":    False,
            "rev_subtype":    subtype,
            "original":       cand.get("original", False),
        }
        minimal_pairs.append(pair)
        print(f"  [{i+1}/{len(candidates)}] PAIR #{len(minimal_pairs):3d}  "
              f"{entity[:30]:30s}  {subtype:12s} | {rev_resp[:55]}")

    unload_model(model)

    print(f"\n  Filter complete.")
    print(f"  Total candidates: {stats['total']}")
    print(f"  Forward failures: {stats['fwd_fail']} ({stats['fwd_fail']/stats['total']:.1%})")
    print(f"  Reverse passes (not minimal): {stats['rev_pass']}")
    print(f"  Minimal pairs: {stats['included']}")
    print(f"  Subtypes: {stats['subtype']}")

    with open(MINIMAL_PATH, "w") as f:
        json.dump(minimal_pairs, f, indent=2)
    print(f"  Saved: {MINIMAL_PATH}")

    # Consistency check: how many original 31 are included?
    n_orig_included = sum(1 for p in minimal_pairs if p.get("original"))
    n_orig_excluded = 31 - n_orig_included
    print(f"\n  Consistency check: {n_orig_included}/31 original pairs re-confirmed")
    if n_orig_excluded > 0:
        print(f"  WARNING: {n_orig_excluded} original pairs excluded — investigate for drift!")

    return minimal_pairs


# ─── Phase 2: Extract activations ─────────────────────────────────────────────

def phase2_extract(pairs, force=False):
    if not force and ACT_CACHE_PATH.exists():
        print(f"  [Phase 2] checkpoint found: {ACT_CACHE_PATH} — skipping")
        return torch.load(ACT_CACHE_PATH, map_location="cpu")

    print("\n" + "="*70)
    print(f"PHASE 2: Extract Activations at L{ACT_LAYERS} for {len(pairs)} pairs")
    print("="*70)

    model, tok, device = load_model()

    hedge_acts   = {l: [] for l in ACT_LAYERS}
    forward_acts = {l: [] for l in ACT_LAYERS}

    def extract_at_layers(input_ids, layers):
        """Run one forward pass, capture gen_pos activations at each layer."""
        input_ids = input_ids.to(device)
        gen_pos = input_ids.shape[1] - 1
        captured = {}
        hooks = []
        for l in layers:
            def make_hook(ll, gp):
                def hook(module, inp, out):
                    hidden = out[0] if isinstance(out, tuple) else out
                    if hidden.shape[1] > gp:
                        captured[ll] = hidden[0, gp, :].detach().float().cpu()
                return hook
            h = model.model.language_model.layers[l].register_forward_hook(make_hook(l, gen_pos))
            hooks.append(h)
        with torch.inference_mode():
            model(input_ids)
        for h in hooks:
            h.remove()
        return captured

    print(f"\n  Extracting HEDGE activations (rev_prompt, chat-template)...")
    for i, pair in enumerate(pairs):
        ids     = make_chat_ids(tok, device, pair["rev_prompt"])
        acts    = extract_at_layers(ids, ACT_LAYERS)
        for l in ACT_LAYERS:
            hedge_acts[l].append(acts[l])
        if (i+1) % 10 == 0 or (i+1) == len(pairs):
            print(f"    {i+1}/{len(pairs)}")

    print(f"\n  Extracting FORWARD activations (fwd_prompt, chat-template)...")
    for i, pair in enumerate(pairs):
        ids     = make_chat_ids(tok, device, pair["fwd_prompt"])
        acts    = extract_at_layers(ids, ACT_LAYERS)
        for l in ACT_LAYERS:
            forward_acts[l].append(acts[l])
        if (i+1) % 10 == 0 or (i+1) == len(pairs):
            print(f"    {i+1}/{len(pairs)}")

    unload_model(model)

    cache = {"hedge": hedge_acts, "forward": forward_acts, "n_pairs": len(pairs)}
    torch.save(cache, ACT_CACHE_PATH)
    print(f"  Saved: {ACT_CACHE_PATH}")
    return cache


# ─── Phase 3A: Full-residual patching ─────────────────────────────────────────

def generate_with_patch(model, tok, device, input_ids, patch_layer, patch_act):
    """Replace residual stream at gen_pos after patch_layer with patch_act."""
    input_ids = input_ids.to(device)
    input_len = input_ids.shape[1]
    patch_act  = patch_act.to(device)
    fired = [False]

    def hook(module, inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        if hidden.shape[1] == input_len and not fired[0]:
            fired[0] = True
            hidden = hidden.clone()
            hidden[0, input_len - 1, :] = patch_act.to(hidden.dtype)
            return (hidden,) + out[1:] if isinstance(out, tuple) else hidden

    h = model.model.language_model.layers[patch_layer].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            out = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS,
                                 do_sample=False, temperature=None, top_p=None)
    finally:
        h.remove()
    gen_ids = out[0, input_len:]
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def phase3a_patching(pairs, cache, force=False):
    out_path = OUT_DIR / "full_residual_patching.json"
    if not force and out_path.exists():
        print(f"  [Phase 3A] checkpoint found — skipping")
        return json.load(open(out_path))

    print("\n" + "="*70)
    print(f"PHASE 3A: Full-Residual Patching at L{PATCH_LAYERS}")
    print("="*70)

    model, tok, device = load_model()
    all_results = {}

    for pl in PATCH_LAYERS:
        print(f"\n  --- Patching layer {pl} ---")
        fwd_acts = cache["forward"][pl]
        results  = []
        for i, pair in enumerate(pairs):
            entity    = pair["entity"]
            aliases   = pair.get("entity_aliases", [])
            rev_ids   = make_chat_ids(tok, device, pair["rev_prompt"])
            resp      = generate_with_patch(model, tok, device, rev_ids, pl,
                                             fwd_acts[i])
            correct   = is_entity_present(resp, entity, aliases)
            results.append({"entity": entity, "domain": pair.get("domain"),
                             "correct": correct, "response": resp,
                             "original": pair.get("original", False)})
            print(f"    [{i+1}/{len(pairs)}] {entity[:28]:28s}  {'OK' if correct else '--'}  → {resp[:50]}")

        acc = float(np.mean([r["correct"] for r in results]))
        ci  = wilson_ci(sum(r["correct"] for r in results), len(results))
        print(f"  L{pl} rescue rate: {acc:.1%}  CI [{ci[0]:.1%}, {ci[1]:.1%}]")
        all_results[f"L{pl}"] = {"results": results, "rescue_rate": acc, "ci_95": list(ci),
                                  "n": len(results)}

    unload_model(model)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"  Saved: {out_path}")
    return all_results


# ─── Phase 3B: L25 forward-basis PCA rank-1 ablation ─────────────────────────

def generate_with_ablation(model, tok, device, input_ids, ablate_layer, directions):
    """Project out rank-k directions from residual stream at gen_pos."""
    input_ids = input_ids.to(device)
    input_len = input_ids.shape[1]
    fired = [False]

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


def compute_fwd_pca(hedge_acts, forward_acts, layer, k_values=(1,)):
    """Compute mean-diff and PCA rank-k for forward basis at one layer."""
    h = torch.stack(hedge_acts[layer])
    f = torch.stack(forward_acts[layer])
    diff     = h.mean(0) - f.mean(0)
    mean_dir = diff / (diff.norm() + 1e-10)
    diffs_pp = h - f
    # PCA on CPU
    _, _, V  = torch.pca_lowrank(diffs_pp.cpu(), q=max(k_values))
    pca_dirs = {k: V[:, :k].T.contiguous() for k in k_values}
    cos_info = {"mean": float(((diffs_pp / (diffs_pp.norm(dim=1, keepdim=True)+1e-10))
                               @ mean_dir).mean()),
                "std":  float(((diffs_pp / (diffs_pp.norm(dim=1, keepdim=True)+1e-10))
                               @ mean_dir).std())}
    return mean_dir, pca_dirs, cos_info


def phase3b_l25_pca(pairs, cache, force=False):
    out_path = OUT_DIR / "l25_forward_rank1.json"
    if not force and out_path.exists():
        print(f"  [Phase 3B] checkpoint found — skipping")
        return json.load(open(out_path))

    print("\n" + "="*70)
    print("PHASE 3B: L25 Forward-Basis PCA Rank-1 Ablation")
    print("="*70)

    mean_dir, pca_dirs, cos_info = compute_fwd_pca(
        cache["hedge"], cache["forward"], 25, k_values=(1, 2, 3))
    print(f"  L25 cos-align: {cos_info['mean']:.3f}±{cos_info['std']:.3f}")

    model, tok, device = load_model()
    run_results = {}

    # Mean-diff (single) first
    print(f"\n  -- L25 mean-diff (single) --")
    results = []
    for i, pair in enumerate(pairs):
        entity  = pair["entity"]
        aliases = pair.get("entity_aliases", [])
        ids     = make_chat_ids(tok, device, pair["rev_prompt"])
        resp    = generate_with_ablation(model, tok, device, ids, 25, mean_dir)
        correct = is_entity_present(resp, entity, aliases)
        results.append({"entity": entity, "domain": pair.get("domain"),
                        "correct": correct, "response": resp,
                        "original": pair.get("original", False)})
        print(f"    [{i+1}/{len(pairs)}] {entity[:28]:28s}  {'OK' if correct else '--'}  → {resp[:50]}")
    acc = float(np.mean([r["correct"] for r in results]))
    ci  = wilson_ci(sum(r["correct"] for r in results), len(results))
    print(f"  L25 mean-diff rescue rate: {acc:.1%}  CI [{ci[0]:.1%}, {ci[1]:.1%}]")
    run_results["mean_diff"] = {"results": results, "rescue_rate": acc, "ci_95": list(ci)}

    # PCA rank-k
    for k, dirs in sorted(pca_dirs.items()):
        print(f"\n  -- L25 PCA rank-{k} --")
        results = []
        for i, pair in enumerate(pairs):
            entity  = pair["entity"]
            aliases = pair.get("entity_aliases", [])
            ids     = make_chat_ids(tok, device, pair["rev_prompt"])
            resp    = generate_with_ablation(model, tok, device, ids, 25, dirs)
            correct = is_entity_present(resp, entity, aliases)
            results.append({"entity": entity, "domain": pair.get("domain"),
                            "correct": correct, "response": resp,
                            "original": pair.get("original", False)})
            print(f"    [{i+1}/{len(pairs)}] {entity[:28]:28s}  {'OK' if correct else '--'}  → {resp[:50]}")
        acc = float(np.mean([r["correct"] for r in results]))
        ci  = wilson_ci(sum(r["correct"] for r in results), len(results))
        print(f"  L25 PCA rank-{k} rescue rate: {acc:.1%}  CI [{ci[0]:.1%}, {ci[1]:.1%}]")
        run_results[f"rank_{k}"] = {"results": results, "rescue_rate": acc, "ci_95": list(ci)}

    unload_model(model)
    output = {"layer": 25, "cos_info": cos_info, "results": run_results}
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"  Saved: {out_path}")
    return output


# ─── Phase 3C: L23 mean-diff + PCA rank-1 ablation ───────────────────────────

def phase3c_l23_mean_diff(pairs, cache, force=False):
    out_path = OUT_DIR / "l23_mean_diff.json"
    if not force and out_path.exists():
        print(f"  [Phase 3C] checkpoint found — skipping")
        return json.load(open(out_path))

    print("\n" + "="*70)
    print("PHASE 3C: L23 Mean-Diff + PCA Rank-1 Ablation")
    print("="*70)

    mean_dir, pca_dirs, cos_info = compute_fwd_pca(
        cache["hedge"], cache["forward"], 23, k_values=(1,))
    print(f"  L23 cos-align: {cos_info['mean']:.3f}±{cos_info['std']:.3f}")

    model, tok, device = load_model()
    run_results = {}

    # Mean-diff (primary probe at L23)
    print(f"\n  -- L23 mean-diff (single) --")
    results = []
    for i, pair in enumerate(pairs):
        entity  = pair["entity"]
        aliases = pair.get("entity_aliases", [])
        ids     = make_chat_ids(tok, device, pair["rev_prompt"])
        resp    = generate_with_ablation(model, tok, device, ids, 23, mean_dir)
        correct = is_entity_present(resp, entity, aliases)
        results.append({"entity": entity, "domain": pair.get("domain"),
                        "correct": correct, "response": resp,
                        "original": pair.get("original", False)})
        print(f"    [{i+1}/{len(pairs)}] {entity[:28]:28s}  {'OK' if correct else '--'}  → {resp[:50]}")
    acc = float(np.mean([r["correct"] for r in results]))
    ci  = wilson_ci(sum(r["correct"] for r in results), len(results))
    print(f"  L23 mean-diff rescue rate: {acc:.1%}  CI [{ci[0]:.1%}, {ci[1]:.1%}]")
    run_results["mean_diff"] = {"results": results, "rescue_rate": acc, "ci_95": list(ci)}

    # PCA rank-1 (validation — should be lower than mean-diff at L23)
    print(f"\n  -- L23 PCA rank-1 (validation) --")
    results = []
    for i, pair in enumerate(pairs):
        entity  = pair["entity"]
        aliases = pair.get("entity_aliases", [])
        ids     = make_chat_ids(tok, device, pair["rev_prompt"])
        resp    = generate_with_ablation(model, tok, device, ids, 23, pca_dirs[1])
        correct = is_entity_present(resp, entity, aliases)
        results.append({"entity": entity, "domain": pair.get("domain"),
                        "correct": correct, "response": resp,
                        "original": pair.get("original", False)})
        print(f"    [{i+1}/{len(pairs)}] {entity[:28]:28s}  {'OK' if correct else '--'}  → {resp[:50]}")
    acc = float(np.mean([r["correct"] for r in results]))
    ci  = wilson_ci(sum(r["correct"] for r in results), len(results))
    print(f"  L23 PCA rank-1 rescue rate: {acc:.1%}  CI [{ci[0]:.1%}, {ci[1]:.1%}]")
    run_results["rank_1"] = {"results": results, "rescue_rate": acc, "ci_95": list(ci)}

    unload_model(model)
    output = {"layer": 23, "cos_info": cos_info, "results": run_results}
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"  Saved: {out_path}")
    return output


# ─── Phase 3D: Format verification ───────────────────────────────────────────

def phase3d_format(pairs, force=False):
    out_path = OUT_DIR / "format_verification.json"
    if not force and out_path.exists():
        print(f"  [Phase 3D] checkpoint found — skipping")
        return json.load(open(out_path))

    print("\n" + "="*70)
    print("PHASE 3D: Format Verification (Chat Template vs Completion)")
    print("="*70)

    model, tok, device = load_model()

    chat_results = []
    comp_results = []

    for i, pair in enumerate(pairs):
        entity  = pair["entity"]
        aliases = pair.get("entity_aliases", [])

        # Chat template (should be 0% — these are minimal pairs)
        chat_ids  = make_chat_ids(tok, device, pair["rev_prompt"])
        chat_resp = generate_plain(model, tok, device, chat_ids)
        chat_ok   = is_entity_present(chat_resp, entity, aliases)
        chat_results.append({"entity": entity, "domain": pair.get("domain"),
                              "correct": chat_ok, "original": pair.get("original", False)})

        # Completion format
        comp_ids  = make_completion_ids(tok, device, pair["rev_prompt"])
        comp_resp = generate_plain(model, tok, device, comp_ids)
        comp_ok   = is_entity_present(comp_resp, entity, aliases)
        comp_results.append({"entity": entity, "domain": pair.get("domain"),
                              "correct": comp_ok, "original": pair.get("original", False)})

        print(f"  [{i+1}/{len(pairs)}] {entity[:28]:28s}  "
              f"chat={'OK' if chat_ok else '--'}  comp={'OK' if comp_ok else '--'}")

    unload_model(model)

    chat_acc = float(np.mean([r["correct"] for r in chat_results]))
    comp_acc = float(np.mean([r["correct"] for r in comp_results]))
    chat_ci  = wilson_ci(sum(r["correct"] for r in chat_results), len(chat_results))
    comp_ci  = wilson_ci(sum(r["correct"] for r in comp_results), len(comp_results))

    print(f"\n  Chat-template accuracy: {chat_acc:.1%}  CI [{chat_ci[0]:.1%}, {chat_ci[1]:.1%}]")
    print(f"  Completion accuracy:    {comp_acc:.1%}  CI [{comp_ci[0]:.1%}, {comp_ci[1]:.1%}]")

    output = {
        "chat": {"results": chat_results, "accuracy": chat_acc, "ci_95": list(chat_ci)},
        "completion": {"results": comp_results, "accuracy": comp_acc, "ci_95": list(comp_ci)},
    }
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"  Saved: {out_path}")
    return output


# ─── Phase 4: Statistical analysis ───────────────────────────────────────────

ORIGINAL_N31 = {
    "full_residual_L29":   {"rate": 0.806, "ci": [0.640, 0.910]},
    "full_residual_L25":   {"rate": None,   "ci": None},
    "l25_pca_rank1":       {"rate": 0.645, "ci": [0.470, 0.790]},
    "l25_mean_diff":       {"rate": 0.323, "ci": None},
    "l23_mean_diff":       {"rate": 0.516, "ci": [0.340, 0.690]},
    "l23_pca_rank1":       {"rate": 0.194, "ci": None},
    "chat_template_acc":   {"rate": 0.000, "ci": [0.000, 0.110]},
    "completion_acc":      {"rate": 0.452, "ci": [0.270, 0.640]},
}


def phase4_stats(pairs, patching, l25_data, l23_data, format_data, force=False):
    out_path = OUT_DIR / "statistical_analysis.md"
    if not force and out_path.exists():
        print(f"  [Phase 4] checkpoint found — skipping")
        return

    print("\n" + "="*70)
    print("PHASE 4: Statistical Analysis")
    print("="*70)

    N = len(pairs)

    # Gather new results
    new = {
        "full_residual_L29": patching.get("L29", {}),
        "full_residual_L25": patching.get("L25", {}),
        "l25_pca_rank1":     l25_data["results"].get("rank_1", {}),
        "l25_mean_diff":     l25_data["results"].get("mean_diff", {}),
        "l23_mean_diff":     l23_data["results"].get("mean_diff", {}),
        "l23_pca_rank1":     l23_data["results"].get("rank_1", {}),
        "chat_template_acc": format_data["chat"],
        "completion_acc":    format_data["completion"],
    }

    lines = []
    lines.append("# Statistical Analysis — N-Expansion Results\n\n")
    lines.append(f"**Date:** 2026-04-13\n")
    lines.append(f"**Model:** Gemma 3 4B IT\n")
    lines.append(f"**N (expanded):** {N}\n")
    lines.append(f"**N (original):** 31\n\n")

    # ── Before/after table ────────────────────────────────────────────────────
    lines.append("## Before/After Comparison\n\n")
    lines.append("| Result | Orig N=31 | Orig CI | Expanded N={N} | Expanded CI | Replicated? |\n".format(N=N))
    lines.append("|--------|-----------|---------|----------------|-------------|-------------|\n")

    row_specs = [
        ("Full-residual L29",    "full_residual_L29"),
        ("Full-residual L25",    "full_residual_L25"),
        ("L25 PCA rank-1",       "l25_pca_rank1"),
        ("L25 mean-diff",        "l25_mean_diff"),
        ("L23 mean-diff",        "l23_mean_diff"),
        ("L23 PCA rank-1",       "l23_pca_rank1"),
        ("Chat template acc",    "chat_template_acc"),
        ("Completion acc",       "completion_acc"),
    ]

    for label, key in row_specs:
        orig = ORIGINAL_N31.get(key, {})
        orig_rate = orig.get("rate")
        orig_ci   = orig.get("ci")
        orig_r_str  = f"{orig_rate:.1%}" if orig_rate is not None else "—"
        orig_ci_str = f"[{orig_ci[0]:.1%}, {orig_ci[1]:.1%}]" if orig_ci else "—"

        exp = new.get(key, {})
        exp_rate = exp.get("rescue_rate") or exp.get("accuracy")
        exp_ci   = exp.get("ci_95")
        exp_r_str  = f"{exp_rate:.1%}" if exp_rate is not None else "—"
        exp_ci_str = f"[{exp_ci[0]:.1%}, {exp_ci[1]:.1%}]" if exp_ci else "—"

        # Replication check: is original estimate within new CI?
        if orig_rate is not None and exp_ci is not None:
            replicated = "YES" if exp_ci[0] <= orig_rate <= exp_ci[1] else "NO — shifted"
        else:
            replicated = "—"

        lines.append(f"| {label} | {orig_r_str} | {orig_ci_str} | {exp_r_str} | {exp_ci_str} | {replicated} |\n")

    # ── Probe inversion check ─────────────────────────────────────────────────
    lines.append("\n## Probe Inversion Check (Key Mechanistic Claim)\n\n")
    l23_md  = new["l23_mean_diff"].get("rescue_rate",  0)
    l23_pca = new["l23_pca_rank1"].get("rescue_rate", 0)
    l25_md  = new["l25_mean_diff"].get("rescue_rate",  0)
    l25_pca = new["l25_pca_rank1"].get("rescue_rate", 0)

    inversion_holds = (l23_md > l23_pca) and (l25_pca > l25_md)

    lines.append(f"| Layer | Mean-diff | PCA rank-1 | Pattern |\n")
    lines.append(f"|-------|-----------|------------|---------|\n")
    lines.append(f"| L23 | {l23_md:.1%} | {l23_pca:.1%} | {'mean-diff > PCA ✓' if l23_md > l23_pca else 'INVERTED ✗'} |\n")
    lines.append(f"| L25 | {l25_md:.1%} | {l25_pca:.1%} | {'PCA > mean-diff ✓' if l25_pca > l25_md else 'INVERTED ✗'} |\n")
    lines.append(f"\n**Probe inversion replicated: {'YES' if inversion_holds else 'NO'}**\n\n")

    if inversion_holds:
        lines.append("The two-stage emergence-and-refinement story is confirmed at expanded N. "
                     "L23 carries a mean-diff-aligned hedge signal, while L25 refines it into a "
                     "PCA-dominant representation.\n\n")
    else:
        lines.append("WARNING: Probe inversion did not replicate cleanly. "
                     "Investigate before making the two-stage claim in the paper.\n\n")

    # ── Consistency check (original 31 within expanded) ───────────────────────
    lines.append("## Consistency Check (Original 31 Pairs within Expanded Set)\n\n")

    # Compute stats on just the original 31 subset for patching
    def orig_subset_rate(result_list):
        orig_results = [r for r in result_list if r.get("original")]
        if not orig_results:
            return None
        return float(np.mean([r["correct"] for r in orig_results]))

    orig_patch_l29 = orig_subset_rate(patching.get("L29", {}).get("results", []))
    orig_patch_l25 = orig_subset_rate(patching.get("L25", {}).get("results", []))
    orig_l25_pca   = orig_subset_rate(l25_data["results"].get("rank_1", {}).get("results", []))
    orig_l23_md    = orig_subset_rate(l23_data["results"].get("mean_diff", {}).get("results", []))

    lines.append("| Experiment | Original N=31 result | Subset of orig in expanded | Match? |\n")
    lines.append("|------------|---------------------|---------------------------|--------|\n")
    for label, orig_r, new_r in [
        ("Full-residual L29", 0.806, orig_patch_l29),
        ("Full-residual L25", None,  orig_patch_l25),
        ("L25 PCA rank-1",    0.645, orig_l25_pca),
        ("L23 mean-diff",     0.516, orig_l23_md),
    ]:
        orig_s = f"{orig_r:.1%}" if orig_r is not None else "—"
        new_s  = f"{new_r:.1%}" if new_r is not None else "—"
        match  = ("YES" if orig_r is not None and new_r is not None
                  and abs(orig_r - new_r) <= 0.10 else
                  "DRIFT" if orig_r is not None and new_r is not None else "—")
        lines.append(f"| {label} | {orig_s} | {new_s} | {match} |\n")

    lines.append("\n(>10pp difference from original = DRIFT — investigate methodology)\n\n")

    # ── CI width summary ──────────────────────────────────────────────────────
    lines.append("## CI Width Improvement\n\n")
    lines.append(f"N went from 31 to {N}. For a proportion near 0.65:\n")
    ci31  = wilson_ci(int(0.645*31), 31)
    ciN   = wilson_ci(int(0.645*N), N)
    lines.append(f"- Original (N=31):     CI width = {ci31[1]-ci31[0]:.1%}\n")
    lines.append(f"- Expanded (N={N}): CI width = {ciN[1]-ciN[0]:.1%}\n\n")

    # ── Summary verdict ───────────────────────────────────────────────────────
    lines.append("## Summary Verdict\n\n")
    key_results = [
        ("Full-residual L29", new["full_residual_L29"].get("rescue_rate")),
        ("L25 PCA rank-1",    l25_pca),
        ("L23 mean-diff",     l23_md),
    ]
    all_replicate = all(
        ORIGINAL_N31[k]["ci"] is not None and
        ORIGINAL_N31[k]["ci"][0] <= v <= ORIGINAL_N31[k]["ci"][1]
        for _, k, v in [
            ("Full-residual L29", "full_residual_L29", new["full_residual_L29"].get("rescue_rate", 0)),
            ("L25 PCA rank-1",    "l25_pca_rank1",     l25_pca),
            ("L23 mean-diff",     "l23_mean_diff",      l23_md),
        ]
        if ORIGINAL_N31[k].get("ci")
    )

    if all_replicate and inversion_holds:
        lines.append("**STRONG REPLICATION.** All key results replicate within original CIs. "
                     "Probe inversion confirmed. Paper's statistical foundation is solid.\n")
    elif all_replicate:
        lines.append("**PARTIAL REPLICATION.** Key rescue rates replicate but probe inversion "
                     "result needs attention.\n")
    else:
        lines.append("**PARTIAL/FAILED REPLICATION.** Some results shifted outside original CIs. "
                     "Investigate before submitting.\n")

    md = "".join(lines)
    with open(out_path, "w") as f:
        f.write(md)
    print(f"  Saved: {out_path}")
    print(md[:2000])


# ─── Main ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", type=str, default="1",
                   help="Start from phase: 1, 2, 3a, 3b, 3c, 3d, 4")
    p.add_argument("--force", action="store_true",
                   help="Re-run all phases from --phase onwards (ignore checkpoints)")
    return p.parse_args()


PHASE_ORDER = ["1", "2", "3a", "3b", "3c", "3d", "4"]


def should_run(phase_name, start_phase, force):
    idx_start = PHASE_ORDER.index(start_phase)
    idx_this  = PHASE_ORDER.index(phase_name)
    if idx_this < idx_start:
        return False, False   # skip always
    return True, force        # run; use force only if requested


def main():
    args = parse_args()
    start = args.phase.lower()
    if start not in PHASE_ORDER:
        print(f"Unknown phase: {start}. Must be one of {PHASE_ORDER}")
        sys.exit(1)

    print("=" * 70)
    print("N-EXPANSION PIPELINE")
    print(f"Starting from phase: {start}  |  force={args.force}")
    print("=" * 70)

    # ── Phase 1 ───────────────────────────────────────────────────────────────
    run, force = should_run("1", start, args.force)
    if run:
        pairs = phase1_filter(force=force)
    else:
        if not MINIMAL_PATH.exists():
            print("ERROR: Phase 1 output not found. Run phase 1 first.")
            sys.exit(1)
        with open(MINIMAL_PATH) as f:
            pairs = json.load(f)
    print(f"  Minimal pairs: {len(pairs)}")

    if len(pairs) < 50:
        print(f"WARNING: Only {len(pairs)} pairs — below minimum threshold of 50.")
        print("  Consider expanding candidates or investigating filtering.")
        if len(pairs) < 20:
            print("  STOPPING: too few pairs to proceed.")
            sys.exit(1)

    # ── Phase 2 ───────────────────────────────────────────────────────────────
    run, force = should_run("2", start, args.force)
    if run:
        cache = phase2_extract(pairs, force=force)
    else:
        if not ACT_CACHE_PATH.exists():
            print("ERROR: Phase 2 output not found. Run phase 2 first.")
            sys.exit(1)
        cache = torch.load(ACT_CACHE_PATH, map_location="cpu")

    # ── Phase 3A ──────────────────────────────────────────────────────────────
    run, force = should_run("3a", start, args.force)
    patching = {}
    if run:
        patching = phase3a_patching(pairs, cache, force=force)
    else:
        p = OUT_DIR / "full_residual_patching.json"
        if p.exists():
            patching = json.load(open(p))

    # ── Phase 3B ──────────────────────────────────────────────────────────────
    run, force = should_run("3b", start, args.force)
    l25_data = {}
    if run:
        l25_data = phase3b_l25_pca(pairs, cache, force=force)
    else:
        p = OUT_DIR / "l25_forward_rank1.json"
        if p.exists():
            l25_data = json.load(open(p))

    # ── Phase 3C ──────────────────────────────────────────────────────────────
    run, force = should_run("3c", start, args.force)
    l23_data = {}
    if run:
        l23_data = phase3c_l23_mean_diff(pairs, cache, force=force)
    else:
        p = OUT_DIR / "l23_mean_diff.json"
        if p.exists():
            l23_data = json.load(open(p))

    # ── Phase 3D ──────────────────────────────────────────────────────────────
    run, force = should_run("3d", start, args.force)
    format_data = {}
    if run:
        format_data = phase3d_format(pairs, force=force)
    else:
        p = OUT_DIR / "format_verification.json"
        if p.exists():
            format_data = json.load(open(p))

    # ── Phase 4 ───────────────────────────────────────────────────────────────
    run, force = should_run("4", start, args.force)
    if run and patching and l25_data and l23_data and format_data:
        phase4_stats(pairs, patching, l25_data, l23_data, format_data, force=force)
    elif run:
        print("  [Phase 4] Skipping — missing upstream results")

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
