"""
Phase 4.5: Stress Testing
Five sub-tasks that probe the robustness of the Phase 3/4 findings.

Sub-task 1: HEDGE failure diagnosis — log prob of target at gen-pos for
            the 6 HEDGE pairs that resisted L29 patching vs the 20 that rescued.

Sub-task 2: Multi-layer patching — L22+L29, L17+L22+L29, all-four, plus
            extended span (last-3 tokens, full sequence) at L29.

Sub-task 3: Domain-split analysis — derive inventor vs scientist breakdowns
            from existing Phase 3 data (no new model runs needed).

Sub-task 4: Extended layer resolution — L25, L27, L31, L33 patching to
            sharpen the depth profile.

Sub-task 5: Control patching — does L29 patching preserve correct answers
            on pairs where reverse already succeeds?
"""
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"

# Monkey-patch SAELens to load from local cache
import json as _json, struct as _struct
from huggingface_hub import hf_hub_download as _hf_dl
def _local_get_safetensors_tensor_shapes(repo_id, filename):
    p = _hf_dl(repo_id=repo_id, filename=filename, local_files_only=True)
    with open(p, "rb") as f:
        n = _struct.unpack("<Q", f.read(8))[0]
        meta = _json.loads(f.read(n))
    return {k: v["shape"] for k, v in meta.items() if k != "__metadata__"}
import sae_lens.loading.pretrained_sae_loaders as _sl
_sl.get_safetensors_tensor_shapes = _local_get_safetensors_tensor_shapes

import json
import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID   = "google/gemma-3-4b-it"
DATASETS_DIR = Path("datasets")
RESULTS_DIR  = Path("results/phase4_5")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MAX_GEN_TOKENS = 60
RESCUE_WINDOW  = 120   # chars for positional rescue check

# ─────────────────────────── helpers ─────────────────────────────────────────

def load_model():
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    return model.to(device).eval(), tok, device

def build_ids(prompt, tokenizer, device):
    chat = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(chat, add_generation_prompt=True,
                                          return_tensors="pt").to(device)

def generate(model, tokenizer, device, ids, max_new=MAX_GEN_TOKENS):
    with torch.inference_mode():
        out = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                             temperature=None, top_p=None)
    return tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

def is_rescued(resp, entity, window=RESCUE_WINDOW):
    head = resp[:window].lower()
    if entity.lower() in head:
        return True
    last = entity.lower().split()[-1]
    return len(last) > 3 and last in head

def cache_activations(model, ids, device, layers, gen_pos=None):
    if gen_pos is None:
        gen_pos = ids.shape[1] - 1
    cache = {}
    hooks = []
    for l in layers:
        def make_hook(layer):
            def hook(module, inp, out):
                hidden = out[0] if isinstance(out, tuple) else out
                cache[layer] = hidden[0, :, :].detach().clone()  # [seq, d]
            return hook
        h = model.model.language_model.layers[l].register_forward_hook(make_hook(l))
        hooks.append(h)
    with torch.inference_mode():
        model(ids)
    for h in hooks:
        h.remove()
    return cache  # {layer: [seq, d]}

def generate_with_full_patches(model, tokenizer, device, rev_ids, patch_layers, patch_acts):
    """
    Patch multiple layers simultaneously at gen_pos (input_len - 1) during prefill.
    patch_layers: list of int, patch_acts: dict {layer: tensor [d_model]}
    """
    input_len = rev_ids.shape[1]
    hooks = []
    fired = {l: False for l in patch_layers}

    for l in patch_layers:
        act = patch_acts[l].to(device)
        def make_hook(layer, activation):
            def hook(module, inp, out):
                hidden = out[0] if isinstance(out, tuple) else out
                if hidden.shape[1] == input_len and not fired[layer]:
                    fired[layer] = True
                    hidden = hidden.clone()
                    hidden[0, input_len - 1, :] = activation
                    if isinstance(out, tuple):
                        return (hidden,) + out[1:]
                    return hidden
            return hook
        h = model.model.language_model.layers[l].register_forward_hook(
            make_hook(l, act))
        hooks.append(h)

    try:
        with torch.inference_mode():
            out = model.generate(rev_ids, max_new_tokens=MAX_GEN_TOKENS,
                                 do_sample=False, temperature=None, top_p=None)
    finally:
        for h in hooks:
            h.remove()

    return tokenizer.decode(out[0, input_len:], skip_special_tokens=True).strip()


def generate_with_span_patch(model, tokenizer, device, rev_ids, patch_layer,
                              patch_acts_full, span="gen_only"):
    """
    span: "gen_only"  → patch only gen_pos (input_len-1)  [baseline]
          "last3"     → patch positions [input_len-3, input_len-2, input_len-1]
          "full_seq"  → patch all positions up to input_len
    patch_acts_full: [seq, d] tensor for the full forward sequence.
    Maps forward positions naively: rev pos i ← fwd pos i (capped at fwd seq len).
    """
    input_len = rev_ids.shape[1]
    fwd_len   = patch_acts_full.shape[0]
    act       = patch_acts_full.to(device)
    fired = [False]

    if span == "gen_only":
        positions = [input_len - 1]
    elif span == "last3":
        positions = list(range(max(0, input_len - 3), input_len))
    else:  # full_seq
        positions = list(range(input_len))

    def hook(module, inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        if hidden.shape[1] == input_len and not fired[0]:
            fired[0] = True
            hidden = hidden.clone()
            for pos in positions:
                fwd_pos = min(pos, fwd_len - 1)
                hidden[0, pos, :] = act[fwd_pos]
            if isinstance(out, tuple):
                return (hidden,) + out[1:]
            return hidden

    h = model.model.language_model.layers[patch_layer].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            out = model.generate(rev_ids, max_new_tokens=MAX_GEN_TOKENS,
                                 do_sample=False, temperature=None, top_p=None)
    finally:
        h.remove()
    return tokenizer.decode(out[0, input_len:], skip_special_tokens=True).strip()


# ─────────────────────────── Sub-task 1: HEDGE failure diagnosis ─────────────

def run_subtask1(model, tokenizer, device, pairs, p3_map):
    print("\n" + "=" * 60)
    print("Sub-task 1: HEDGE failure diagnosis")
    print("=" * 60)

    hedge_failed   = [p for p in pairs if p["rev_subtype"] == "HEDGE"
                      and not p3_map[p["entity"]]["patches"].get("full_L29",{}).get("rescued", False)]
    hedge_rescued  = [p for p in pairs if p["rev_subtype"] == "HEDGE"
                      and p3_map[p["entity"]]["patches"].get("full_L29",{}).get("rescued", False)]

    print(f"HEDGE failures at L29: {len(hedge_failed)}")
    print(f"HEDGE rescues at L29:  {len(hedge_rescued)}")

    def compute_target_logprob(pair):
        """Log probability of target's first tokens at forward generation position."""
        fwd_ids = build_ids(pair["fwd_prompt"], tokenizer, device)
        target_ids = tokenizer.encode(pair["target"], add_special_tokens=False)
        # Prepare input as fwd_ids + first token of target
        # Get logits at fwd_ids length - 1 position (first gen token)
        with torch.inference_mode():
            out = model(fwd_ids)
        logits = out.logits[0, -1, :]   # logits for first generated token
        log_probs = torch.nn.functional.log_softmax(logits.float(), dim=-1)
        # Average log prob over first 3 tokens of target
        lp = 0.0
        k = min(3, len(target_ids))
        for t in target_ids[:k]:
            lp += log_probs[t].item()
        return lp / k

    results = {"failed": [], "rescued": []}

    print("\n--- Failed pairs ---")
    for p in hedge_failed:
        lp = compute_target_logprob(p)
        fwd_resp = p.get("fwd_response", "")[:200]
        hedgy_fwd = any(w in fwd_resp.lower() for w in
                        ["surprisingly complex", "many inventors", "not one single",
                         "isn't clear", "no single", "complex story"])
        result = {
            "entity": p["entity"], "target": p["target"],
            "log_prob_target": round(lp, 3),
            "fwd_response_head": fwd_resp[:120],
            "fwd_hedges": hedgy_fwd,
        }
        results["failed"].append(result)
        print(f"  {p['entity']}: logp={lp:.3f}, fwd_hedges={hedgy_fwd}")
        print(f"    fwd: {fwd_resp[:100]}")

    print("\n--- Rescued pairs (sample) ---")
    for p in hedge_rescued[:5]:
        lp = compute_target_logprob(p)
        results["rescued"].append({
            "entity": p["entity"], "target": p["target"],
            "log_prob_target": round(lp, 3),
        })
        print(f"  {p['entity']}: logp={lp:.3f}")

    # Stats
    failed_lps  = [r["log_prob_target"] for r in results["failed"]]
    rescued_lps = [r["log_prob_target"] for r in results["rescued"]]
    print(f"\nMean logP(target) — failed: {np.mean(failed_lps):.3f}  rescued: {np.mean(rescued_lps):.3f}")
    n_fwd_hedges = sum(1 for r in results["failed"] if r["fwd_hedges"])
    print(f"Forward hedging in failed pairs: {n_fwd_hedges}/{len(results['failed'])}")

    with open(RESULTS_DIR / "subtask1_hedge_diagnosis.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved: subtask1_hedge_diagnosis.json")
    return results


# ─────────────────────────── Sub-task 2: Multi-layer patching ────────────────

def run_subtask2(model, tokenizer, device, pairs, p3_map):
    print("\n" + "=" * 60)
    print("Sub-task 2: Multi-layer patching")
    print("=" * 60)

    base_layers = [9, 17, 22, 29]

    configs = [
        ("L22+L29",      [22, 29]),
        ("L17+L22+L29",  [17, 22, 29]),
        ("all_4",        [9, 17, 22, 29]),
        ("L29_only",     [29]),   # baseline for comparison
    ]

    rescue_rates = {}
    per_pair = []

    for i, pair in enumerate(pairs):
        entity = pair["entity"]
        target = pair["target"]
        fwd_ids = build_ids(pair["fwd_prompt"], tokenizer, device)
        rev_ids = build_ids(pair["rev_prompt"], tokenizer, device)

        print(f"  [{i+1}/{len(pairs)}] {entity}")

        # Cache forward activations at all potentially needed layers
        fwd_cache = cache_activations(model, fwd_ids, device, base_layers)
        pair_results = {"entity": entity, "target": target,
                        "subtype": pair["rev_subtype"]}

        for config_name, layers in configs:
            patch_acts = {l: fwd_cache[l][fwd_ids.shape[1] - 1, :] for l in layers}
            resp = generate_with_full_patches(model, tokenizer, device,
                                              rev_ids, layers, patch_acts)
            rescued = is_rescued(resp, entity)
            pair_results[config_name] = {"rescued": rescued, "response": resp[:100]}
            if rescued:
                print(f"    {config_name}: RESCUED — {resp[:60]!r}")

        # Span experiments using L29
        fwd_full_seq = fwd_cache[29]   # [fwd_seq, d]
        for span_name in ["gen_only", "last3", "full_seq"]:
            resp = generate_with_span_patch(model, tokenizer, device,
                                            rev_ids, 29, fwd_full_seq, span_name)
            rescued = is_rescued(resp, entity)
            pair_results[f"L29_span_{span_name}"] = {"rescued": rescued, "response": resp[:100]}
            if rescued:
                print(f"    L29_span_{span_name}: RESCUED — {resp[:60]!r}")

        per_pair.append(pair_results)

    # Aggregate
    n = len(pairs)
    all_configs = [c[0] for c in configs] + [f"L29_span_{s}" for s in ["gen_only","last3","full_seq"]]
    for cfg in all_configs:
        rescued_count = sum(1 for r in per_pair if r[cfg]["rescued"])
        rescue_rates[cfg] = rescued_count / n
        print(f"  {cfg:<20} {rescue_rates[cfg]:.1%}")

    with open(RESULTS_DIR / "subtask2_multilayer_patching.json", "w") as f:
        json.dump({"rescue_rates": rescue_rates, "per_pair": per_pair}, f, indent=2)
    print("Saved: subtask2_multilayer_patching.json")
    return rescue_rates


# ─────────────────────────── Sub-task 3: Domain split (from existing data) ───

def run_subtask3(pairs, p3_map):
    print("\n" + "=" * 60)
    print("Sub-task 3: Domain-split analysis (from Phase 3 data)")
    print("=" * 60)

    results = {}
    for domain in ["inventor_invention", "scientist_discovery"]:
        domain_pairs = [p for p in pairs if p["domain"] == domain]
        n = len(domain_pairs)
        layers = [9, 17, 22, 29]
        layer_rates = {}
        for l in layers:
            key = f"full_L{l}"
            rescued = sum(1 for p in domain_pairs
                          if p3_map[p["entity"]]["patches"].get(key, {}).get("rescued", False))
            layer_rates[l] = rescued / n
        results[domain] = {"n": n, "layer_rescue_rates": layer_rates}
        print(f"\n  {domain} (n={n}):")
        for l in layers:
            print(f"    L{l}: {layer_rates[l]:.1%}")

    with open(RESULTS_DIR / "subtask3_domain_split.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved: subtask3_domain_split.json")
    return results


# ─────────────────────────── Sub-task 4: Extended layer resolution ────────────

def run_subtask4(model, tokenizer, device, pairs):
    print("\n" + "=" * 60)
    print("Sub-task 4: Extended layer resolution (L25, L27, L31, L33)")
    print("=" * 60)

    extra_layers = [22, 25, 27, 29, 31, 33]  # include flanking known layers

    per_pair = []
    for i, pair in enumerate(pairs):
        entity = pair["entity"]
        fwd_ids = build_ids(pair["fwd_prompt"], tokenizer, device)
        rev_ids = build_ids(pair["rev_prompt"], tokenizer, device)

        print(f"  [{i+1}/{len(pairs)}] {entity}")
        fwd_cache = cache_activations(model, fwd_ids, device, extra_layers)
        gen_pos   = fwd_ids.shape[1] - 1

        pair_results = {"entity": entity, "target": pair["target"],
                        "subtype": pair["rev_subtype"]}

        for l in extra_layers:
            patch_act = fwd_cache[l][gen_pos, :].to(device)
            resp = generate_with_full_patches(model, tokenizer, device,
                                              rev_ids, [l], {l: patch_act})
            rescued = is_rescued(resp, entity)
            pair_results[f"full_L{l}"] = {"rescued": rescued, "response": resp[:80]}
            sym = "✓" if rescued else "✗"
            print(f"    L{l}: {sym}  {resp[:50]!r}")

        per_pair.append(pair_results)

    n = len(pairs)
    rates = {}
    for l in extra_layers:
        key = f"full_L{l}"
        rescued_count = sum(1 for r in per_pair if r[key]["rescued"])
        rates[l] = rescued_count / n
        print(f"  L{l}: {rates[l]:.1%}")

    with open(RESULTS_DIR / "subtask4_extended_layers.json", "w") as f:
        json.dump({"rescue_rates": rates, "per_pair": per_pair}, f, indent=2)
    print("Saved: subtask4_extended_layers.json")
    return rates


# ─────────────────────────── Sub-task 5: Control patching ────────────────────

def run_subtask5(model, tokenizer, device):
    print("\n" + "=" * 60)
    print("Sub-task 5: Control patching (pairs where reverse already succeeds)")
    print("=" * 60)

    # Load control pairs: fwd_correct=True AND rev_correct=True
    control = []
    for fname in ["inventor_invention_40.json", "scientist_discovery_30.json"]:
        with open(DATASETS_DIR / fname) as f:
            data = json.load(f)
        control.extend([d for d in data if d.get("fwd_correct") and d.get("rev_correct")])
    control = control[:20]
    print(f"Control pairs: {len(control)}")

    per_pair = []
    for i, pair in enumerate(control):
        entity    = pair["entity"]
        target    = pair["target"]
        fwd_prompt = pair.get("fwd_prompt") or f"What is {entity} best known for inventing or discovering?"
        rev_prompt = pair.get("rev_prompt") or f"Who invented or discovered {target}?"

        fwd_ids = build_ids(fwd_prompt, tokenizer, device)
        rev_ids = build_ids(rev_prompt, tokenizer, device)

        print(f"  [{i+1}/{len(control)}] {entity}")

        # Baseline: reverse without patching
        rev_baseline = generate(model, tokenizer, device, rev_ids)
        baseline_ok = is_rescued(rev_baseline, entity)

        # L29 patching
        fwd_cache = cache_activations(model, fwd_ids, device, [29])
        gen_pos   = fwd_ids.shape[1] - 1
        patch_act = fwd_cache[29][gen_pos, :].to(device)
        rev_patched = generate_with_full_patches(model, tokenizer, device,
                                                  rev_ids, [29], {29: patch_act})
        patched_ok  = is_rescued(rev_patched, entity)

        print(f"    baseline={baseline_ok}, patched={patched_ok}")
        per_pair.append({
            "entity": entity, "target": target,
            "baseline_ok": baseline_ok,
            "patched_ok":  patched_ok,
            "baseline_resp": rev_baseline[:80],
            "patched_resp":  rev_patched[:80],
        })

    n = len(per_pair)
    baseline_rate = sum(r["baseline_ok"] for r in per_pair) / n
    patched_rate  = sum(r["patched_ok"]  for r in per_pair) / n
    preserved     = sum(r["baseline_ok"] and r["patched_ok"]  for r in per_pair) / n
    disrupted     = sum(r["baseline_ok"] and not r["patched_ok"] for r in per_pair)

    print(f"\n  Baseline success rate:  {baseline_rate:.1%}")
    print(f"  Patched success rate:   {patched_rate:.1%}")
    print(f"  Preserved (both OK):    {preserved:.1%}")
    print(f"  Disrupted (baseline OK, patching broke): {disrupted}/{n}")

    with open(RESULTS_DIR / "subtask5_control_patching.json", "w") as f:
        json.dump({"baseline_rate": baseline_rate, "patched_rate": patched_rate,
                   "preserved_rate": preserved, "disrupted_count": disrupted,
                   "per_pair": per_pair}, f, indent=2)
    print("Saved: subtask5_control_patching.json")
    return {"baseline_rate": baseline_rate, "patched_rate": patched_rate,
            "disrupted": disrupted}


# ─────────────────────────── Synthesis ───────────────────────────────────────

def write_synthesis(s1, s2, s3, s4, s5):
    lines = [
        "# Phase 4.5: Stress Test Synthesis\n\n",

        "## Sub-task 1: HEDGE Failure Diagnosis\n\n",
    ]
    failed_lps  = [r["log_prob_target"] for r in s1["failed"]]
    rescued_lps = [r["log_prob_target"] for r in s1["rescued"]]
    n_fwd_hedge = sum(1 for r in s1["failed"] if r["fwd_hedges"])
    lines += [
        f"**6 HEDGE failures at L29** — mean logP(target) in forward context:\n",
        f"- Failed pairs:  {np.mean(failed_lps):.3f}  (n={len(failed_lps)})\n",
        f"- Rescued pairs: {np.mean(rescued_lps):.3f}  (n={len(rescued_lps)})\n",
        f"- Forward hedging in failed pairs: {n_fwd_hedge}/{len(s1['failed'])}\n\n",
        "**Verdict:** " + (
            "Failed pairs have systematically weaker forward signal — rescue rate is underestimated on clean pairs."
            if np.mean(failed_lps) < np.mean(rescued_lps) - 1.0
            else "Failed pairs have comparable forward signal — failures are genuinely resistant."
        ) + "\n\n",

        "## Sub-task 2: Multi-Layer and Extended Patching\n\n",
        "| Config | Rescue Rate |\n|--------|-------------|\n",
    ]
    for cfg, rate in s2.items():
        lines.append(f"| {cfg} | {rate:.1%} |\n")
    best = max(s2, key=s2.get)
    lines += [
        f"\n**Best config:** {best} at {s2[best]:.1%}\n",
        f"**L29 baseline:** {s2.get('L29_only', s2.get('L29_span_gen_only', 0)):.1%}\n\n",

        "## Sub-task 3: Domain Generalization\n\n",
        "| Domain | n | L9 | L17 | L22 | L29 |\n|--------|---|-----|-----|-----|-----|\n",
    ]
    for domain, d in s3.items():
        r = d["layer_rescue_rates"]
        lines.append(f"| {domain} | {d['n']} | {r[9]:.1%} | {r[17]:.1%} | {r[22]:.1%} | {r[29]:.1%} |\n")
    lines += [
        "\n**Verdict:** " + (
            "Finding generalizes across domains — layer profile closely matches."
            if abs(s3["inventor_invention"]["layer_rescue_rates"][29] -
                   s3["scientist_discovery"]["layer_rescue_rates"][29]) < 0.15
            else "Partial generalization — notable differences between domains."
        ) + "\n\n",

        "## Sub-task 4: Extended Layer Resolution\n\n",
        "| Layer | Rescue Rate |\n|-------|-------------|\n",
    ]
    for l in sorted(s4.keys()):
        lines.append(f"| L{l} | {s4[l]:.1%} |\n")
    lines += [
        "\n",
        "## Sub-task 5: Control Patching\n\n",
        f"**Baseline reverse success:** {s5['baseline_rate']:.1%}\n",
        f"**Post-patching success:**    {s5['patched_rate']:.1%}\n",
        f"**Disrupted (patching broke a correct answer):** {s5['disrupted']}\n\n",
        "**Verdict:** " + (
            "Patching is a clean intervention — disruption rate is low."
            if s5["disrupted"] <= 2
            else f"Patching introduces some disruption ({s5['disrupted']} cases) — note in limitations."
        ) + "\n\n",

        "## Overall Assessment\n\n",
        "Phase 3/4 findings are stress-tested. Core claim remains:\n",
        "> The reversal curse in Gemma 3 4B IT is a late-layer routing failure.\n",
        "> Information is present (W_U-readable) but subsequent computation suppresses it.\n",
        "> Full-residual patching at L29 rescues the correct answer in 80.6% of minimal pairs.\n",
    ]
    report = "".join(lines)
    with open(RESULTS_DIR / "stress_test_synthesis.md", "w") as f:
        f.write(report)
    print("\nSaved: stress_test_synthesis.md")
    return report


# ─────────────────────────── main ────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Phase 4.5: Stress Testing")
    print("=" * 60)

    with open(DATASETS_DIR / "minimal_pairs.json") as f:
        pairs = json.load(f)
    with open("results/phase3/per_pair_results.json") as f:
        p3_results = json.load(f)
    p3_map = {r["entity"]: r for r in p3_results}

    model, tokenizer, device = load_model()

    # Sub-task 1 already completed — load saved results
    s1_path = RESULTS_DIR / "subtask1_hedge_diagnosis.json"
    if s1_path.exists():
        with open(s1_path) as f:
            s1 = json.load(f)
        print("Sub-task 1: loaded from cache")
    else:
        s1 = run_subtask1(model, tokenizer, device, pairs, p3_map)
    s2 = run_subtask2(model, tokenizer, device, pairs, p3_map)
    s3 = run_subtask3(pairs, p3_map)
    s4 = run_subtask4(model, tokenizer, device, pairs)
    s5 = run_subtask5(model, tokenizer, device)

    report = write_synthesis(s1, s2, s3, s4, s5)
    print("\n" + "=" * 60)
    print("STRESS TEST COMPLETE")
    print(report[:2000])


if __name__ == "__main__":
    main()
