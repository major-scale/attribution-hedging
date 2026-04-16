"""
Phase 4: Linear Probing of Reverse-Context Activations

Core question: Is the correct inventor name linearly decodable from reverse-context
residual stream activations at the position where the model fails to retrieve it?

Three complementary tests:

A. Logit lens (expanded)
   Project residual stream through W_U, check if inventor name tokens appear in
   top-k at the generation position. Phase 2 tested top-10 and found 0%;
   this expands to top-50/100/1000 and also checks the invention-token position.

B. Cross-context 1-NN retrieval
   Given reverse activation at (layer, position), does cosine similarity to
   all 31 forward activations at the same (layer, position) rank the correct
   inventor #1? Chance = 1/31 ≈ 3.2%. Tests whether the same linear structure
   present in forward context is recoverable from reverse.

C. Logistic regression with PCA
   PCA(20) on forward activations → logistic regression (LOOCV within-context,
   then cross-context: train on forward, test on reverse).

All probes use raw residual stream (not SAE features). Activations standardised
(zero mean, unit std) before probe training.

Layers: 9, 17, 22, 29  (same as Phase 2 and 3)
Position: last input token (input_len − 1 = generation start) — primary
          + last token of the invention name in reverse prompt — secondary
"""
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"

import json
import torch
import numpy as np
from pathlib import Path
from collections import defaultdict
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneOut

MODEL_ID  = "google/gemma-3-4b-it"
SAE_LAYERS = [9, 17, 22, 29]
TOPK_LOGIT_LENS = [10, 50, 100, 1000]

DATASETS_DIR = Path("datasets")
RESULTS_DIR  = Path("results/phase4")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────── model loading ───────────────────────────────────

def load_model():
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    model = model.to(device).eval()
    return model, tok, device


# ─────────────────────────── activation extraction ───────────────────────────

def extract_activations(model, tokenizer, device, prompt_text, layers):
    """
    Returns:
        acts   : dict {layer: tensor [seq_len, d_model]} (float32)
        ids    : 1D tensor of token ids
        input_len : number of input tokens (generation position = input_len - 1)
    """
    chat = [{"role": "user", "content": prompt_text}]
    ids = tokenizer.apply_chat_template(
        chat, add_generation_prompt=True, return_tensors="pt").to(device)
    input_len = ids.shape[1]

    cache = {}
    hooks = []
    for layer_idx in layers:
        def make_hook(l):
            def hook(module, inp, out):
                hidden = out[0] if isinstance(out, tuple) else out
                cache[l] = hidden[0].detach().cpu().float()  # [seq, d]
            return hook
        h = model.model.language_model.layers[layer_idx].register_forward_hook(
            make_hook(layer_idx))
        hooks.append(h)

    with torch.inference_mode():
        model(ids)

    for h in hooks:
        h.remove()

    return cache, ids[0].cpu(), input_len


def find_invention_token_position(ids, tokenizer, target_text):
    """
    Find the position of the last token of `target_text` within `ids`.
    Returns position index or None if not found.
    Works by tokenising target_text and searching for the subsequence.
    """
    # Tokenise target_text without special tokens
    target_ids = tokenizer.encode(target_text, add_special_tokens=False)
    ids_list   = ids.tolist()
    # Search for last occurrence of the target subsequence
    L = len(target_ids)
    for start in range(len(ids_list) - L, -1, -1):
        if ids_list[start:start + L] == target_ids:
            return start + L - 1   # last token position
    return None


# ─────────────────────────── logit lens ──────────────────────────────────────

def logit_lens_at_position(model, act_cache, layer, pos, tokenizer, top_k_list):
    """
    Apply logit lens to residual stream at (layer, pos).
    Returns dict {k: list_of_top_k_tokens} for each k in top_k_list.
    """
    W_U = model.lm_head.weight          # [vocab, d_model] bfloat16
    r   = act_cache[layer][pos]         # [d_model] float32
    r   = r.unsqueeze(0).to(W_U.device).to(W_U.dtype)
    normed = model.model.language_model.norm(r)[0]
    logits = normed @ W_U.T             # [vocab]
    topk_max = max(top_k_list)
    vals, inds = torch.topk(logits.float(), topk_max)
    tokens = tokenizer.convert_ids_to_tokens(inds.cpu().tolist())
    result = {}
    for k in top_k_list:
        result[k] = tokens[:k]
    return result


def entity_in_topk(top_tokens, entity_name):
    """True if any token in top_tokens contains a word from entity_name."""
    entity_words = [w.lower() for w in entity_name.split() if len(w) > 2]
    for tok in top_tokens:
        tok_clean = tok.lstrip("▁").lower()
        for w in entity_words:
            if w in tok_clean or tok_clean in w:
                return True
    return False


# ─────────────────────────── probe utilities ─────────────────────────────────

def cosine_sim_matrix(A, B):
    """A: [n, d], B: [m, d] → returns [n, m] cosine similarities."""
    A_norm = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    return A_norm @ B_norm.T


def nearest_neighbor_retrieval(query_acts, gallery_acts, true_indices):
    """
    For each query_acts[i], find the gallery index with highest cosine similarity.
    true_indices[i] is the correct gallery index for query i.
    Returns accuracy (fraction where top-1 retrieval is correct).
    """
    sims = cosine_sim_matrix(query_acts, gallery_acts)   # [n_queries, n_gallery]
    predicted = np.argmax(sims, axis=1)
    correct = (predicted == np.array(true_indices))
    return correct.mean(), correct


def loocv_logistic_regression(acts, labels, n_pca=20, C=1.0):
    """
    Leave-one-out cross-validation of logistic regression.
    acts: [n, d], labels: list of str
    Returns per-sample predictions and overall accuracy.
    """
    le = LabelEncoder()
    y  = le.fit_transform(labels)
    n  = len(y)
    predictions = []
    for test_idx in range(n):
        train_idx = [i for i in range(n) if i != test_idx]
        X_train = acts[train_idx]
        y_train = y[train_idx]
        X_test  = acts[[test_idx]]

        scaler  = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)

        n_comp  = min(n_pca, X_train.shape[0] - 1, X_train.shape[1])
        pca     = PCA(n_components=n_comp)
        X_train = pca.fit_transform(X_train)
        X_test  = pca.transform(X_test)

        # Only classes present in training set
        present_classes = np.unique(y_train)
        if y[test_idx] not in present_classes:
            predictions.append(-1)
            continue

        try:
            clf = LogisticRegression(C=C, max_iter=1000, multi_class="multinomial",
                                     solver="lbfgs", class_weight="balanced")
            clf.fit(X_train, y_train)
            pred = clf.predict(X_test)[0]
            predictions.append(pred)
        except Exception:
            predictions.append(-1)

    correct = sum(p == t for p, t in zip(predictions, y))
    return correct / n, predictions


def cross_context_logistic(fwd_acts, rev_acts, labels, n_pca=20, C=1.0):
    """
    Train on forward activations, test on reverse activations.
    Returns per-sample accuracy and predictions.
    """
    le = LabelEncoder()
    y_all = le.fit_transform(labels)
    n = len(labels)

    scaler  = StandardScaler()
    fwd_std = scaler.fit_transform(fwd_acts)
    rev_std = scaler.transform(rev_acts)

    n_comp  = min(n_pca, fwd_std.shape[0] - 1, fwd_std.shape[1])
    pca     = PCA(n_components=n_comp)
    fwd_pca = pca.fit_transform(fwd_std)
    rev_pca = pca.transform(rev_std)

    try:
        clf = LogisticRegression(C=C, max_iter=1000, multi_class="multinomial",
                                 solver="lbfgs", class_weight="balanced")
        clf.fit(fwd_pca, y_all)
        preds = clf.predict(rev_pca)
        correct = (preds == y_all)
        return correct.mean(), correct
    except Exception as e:
        print(f"  Cross-context LR failed: {e}")
        return 0.0, np.zeros(n, dtype=bool)


# ─────────────────────────── main experiment ─────────────────────────────────

def run_phase4():
    print("=" * 60)
    print("Phase 4: Linear Probing")
    print("=" * 60)

    # Load datasets
    with open(DATASETS_DIR / "minimal_pairs.json") as f:
        pairs = json.load(f)

    n_pairs = len(pairs)
    print(f"Minimal pairs: {n_pairs}")

    # Load Phase 3 rescue results for pair-level correlation
    phase3_rescues = {}
    phase3_file = Path("results/phase3/per_pair_results.json")
    if phase3_file.exists():
        with open(phase3_file) as f:
            p3 = json.load(f)
        for r in p3:
            phase3_rescues[r["entity"]] = r["patches"].get("full_L29", {}).get("rescued", None)
        print(f"Loaded Phase 3 rescue data for {len(phase3_rescues)} pairs")

    # Load model
    model, tokenizer, device = load_model()

    # ── Collect activations ───────────────────────────────────────────────────
    print("\nExtracting activations...")
    fwd_acts  = {l: [] for l in SAE_LAYERS}   # forward context, gen-pos
    rev_acts  = {l: [] for l in SAE_LAYERS}   # reverse context, gen-pos
    rev_inv_acts = {l: [] for l in SAE_LAYERS} # reverse context, invention-token pos
    logit_results = []   # per-pair logit lens

    labels       = []
    subtypes     = []
    entities     = []

    for i, pair in enumerate(pairs):
        entity    = pair["entity"]
        target    = pair["target"]
        subtype   = pair["rev_subtype"]
        fwd_prompt = pair["fwd_prompt"]
        rev_prompt = pair["rev_prompt"]

        print(f"  [{i+1}/{n_pairs}] {entity}")

        labels.append(entity)
        subtypes.append(subtype)
        entities.append(entity)

        # Forward activations at gen-pos
        fwd_cache, fwd_ids, fwd_len = extract_activations(
            model, tokenizer, device, fwd_prompt, SAE_LAYERS)
        fwd_gen_pos = fwd_len - 1
        for l in SAE_LAYERS:
            fwd_acts[l].append(fwd_cache[l][fwd_gen_pos].numpy())

        # Reverse activations at gen-pos
        rev_cache, rev_ids, rev_len = extract_activations(
            model, tokenizer, device, rev_prompt, SAE_LAYERS)
        rev_gen_pos = rev_len - 1
        for l in SAE_LAYERS:
            rev_acts[l].append(rev_cache[l][rev_gen_pos].numpy())

        # Reverse activations at invention-token position
        inv_pos = find_invention_token_position(rev_ids, tokenizer, target)
        if inv_pos is None:
            inv_pos = rev_gen_pos  # fallback to gen pos
            print(f"    Warning: couldn't find '{target}' tokens, using gen-pos")
        for l in SAE_LAYERS:
            rev_inv_acts[l].append(rev_cache[l][inv_pos].numpy())

        # Logit lens at reverse gen-pos (expanded top-k)
        pair_logit = {"entity": entity, "target": target, "subtype": subtype}
        for l in SAE_LAYERS:
            top_tokens = logit_lens_at_position(
                model, rev_cache, l, rev_gen_pos, tokenizer, TOPK_LOGIT_LENS)
            layer_result = {}
            for k in TOPK_LOGIT_LENS:
                found = entity_in_topk(top_tokens[k], entity)
                layer_result[f"top{k}"] = found
            pair_logit[f"L{l}"] = layer_result
        logit_results.append(pair_logit)

    # Convert to arrays
    for l in SAE_LAYERS:
        fwd_acts[l]     = np.array(fwd_acts[l])      # [n, d]
        rev_acts[l]     = np.array(rev_acts[l])
        rev_inv_acts[l] = np.array(rev_inv_acts[l])

    labels_arr = np.array(labels)

    print("\nActivation extraction complete.")

    # ── Test A: Logit Lens ────────────────────────────────────────────────────
    print("\n── Test A: Logit Lens (expanded top-k) ──")
    logit_summary = {}
    for l in SAE_LAYERS:
        logit_summary[l] = {}
        for k in TOPK_LOGIT_LENS:
            found_count = sum(1 for r in logit_results if r[f"L{l}"][f"top{k}"])
            rate = found_count / n_pairs
            logit_summary[l][f"top{k}"] = rate
            print(f"  L{l} top-{k:4d}: {found_count}/{n_pairs} = {rate:.1%}")

    # ── Test B: Cross-context 1-NN retrieval ─────────────────────────────────
    print("\n── Test B: Cross-context 1-NN retrieval ──")
    print("    (does reverse activation retrieve correct forward activation?)")
    nn_results = {}
    true_indices = list(range(n_pairs))   # each pair's own index is its label

    for l in SAE_LAYERS:
        acc, correct_vec = nearest_neighbor_retrieval(
            rev_acts[l], fwd_acts[l], true_indices)
        nn_results[l] = {"accuracy": acc, "correct": correct_vec.tolist()}
        print(f"  L{l}: {acc:.1%}  (chance = {1/n_pairs:.1%})")

    # Also test invention-token position
    print("\n    (invention-token position in reverse)")
    nn_inv_results = {}
    for l in SAE_LAYERS:
        acc, correct_vec = nearest_neighbor_retrieval(
            rev_inv_acts[l], fwd_acts[l], true_indices)
        nn_inv_results[l] = {"accuracy": acc, "correct": correct_vec.tolist()}
        print(f"  L{l} [inv-tok]: {acc:.1%}")

    # Forward self-retrieval (positive control)
    print("\n    (forward → forward, LOOCV, positive control)")
    for l in SAE_LAYERS:
        sims = cosine_sim_matrix(fwd_acts[l], fwd_acts[l])
        np.fill_diagonal(sims, -1)   # exclude self
        preds = np.argmax(sims, axis=1)
        correct = (preds == np.arange(n_pairs))
        print(f"  L{l} [fwd→fwd LOO]: {correct.mean():.1%}")

    # ── Test C: Logistic Regression probes ───────────────────────────────────
    print("\n── Test C: Logistic Regression (PCA-20 + LogReg) ──")
    lr_fwd_loocv = {}
    lr_cross     = {}

    for l in SAE_LAYERS:
        # Within-forward LOOCV (positive control)
        acc_fwd, _ = loocv_logistic_regression(fwd_acts[l], labels)
        lr_fwd_loocv[l] = acc_fwd
        print(f"  L{l} fwd LOOCV:  {acc_fwd:.1%}")

        # Cross-context: train forward, test reverse
        acc_cross, correct_vec = cross_context_logistic(
            fwd_acts[l], rev_acts[l], labels)
        lr_cross[l] = {"accuracy": acc_cross, "correct": correct_vec.tolist()}
        print(f"  L{l} cross (fwd→rev): {acc_cross:.1%}")

    # ── Subtype breakdown ─────────────────────────────────────────────────────
    print("\n── Subtype breakdown: HEDGE vs WRONG_ENTITY ──")
    hedge_idx = [i for i, s in enumerate(subtypes) if s == "HEDGE"]
    wrong_idx = [i for i, s in enumerate(subtypes) if s == "WRONG_ENTITY"]
    print(f"  HEDGE: n={len(hedge_idx)},  WRONG_ENTITY: n={len(wrong_idx)}")

    subtype_nn = {}
    for l in SAE_LAYERS:
        h_acc = nearest_neighbor_retrieval(
            rev_acts[l][hedge_idx], fwd_acts[l][hedge_idx], list(range(len(hedge_idx))))[0]
        w_acc = nearest_neighbor_retrieval(
            rev_acts[l][wrong_idx], fwd_acts[l][wrong_idx], list(range(len(wrong_idx))))[0]
        subtype_nn[l] = {"hedge": h_acc, "wrong_entity": w_acc}
        print(f"  L{l}: HEDGE={h_acc:.1%}  WRONG_ENTITY={w_acc:.1%}")

    # ── Phase 3 correlation ───────────────────────────────────────────────────
    print("\n── Phase 3 rescue vs 1-NN retrieval correlation (L29) ──")
    if phase3_rescues:
        rescued     = [phase3_rescues.get(e, False) for e in entities]
        nn_correct  = nn_results[29]["correct"]
        both_true   = sum(r and n for r, n in zip(rescued, nn_correct))
        neither     = sum((not r) and (not n) for r, n in zip(rescued, nn_correct))
        rescue_only = sum(r and (not n) for r, n in zip(rescued, nn_correct))
        probe_only  = sum((not r) and n for r, n in zip(rescued, nn_correct))
        print(f"  Both rescued+probed: {both_true}/{n_pairs}")
        print(f"  Rescued only:        {rescue_only}/{n_pairs}")
        print(f"  Probed only:         {probe_only}/{n_pairs}")
        print(f"  Neither:             {neither}/{n_pairs}")

    # ── Write summary report ──────────────────────────────────────────────────
    depth_map = {9: "25%", 17: "50%", 22: "65%", 29: "85%"}

    lines = [
        "# Phase 4: Linear Probing Results\n",
        f"**Minimal pairs:** {n_pairs}  (HEDGE={len(hedge_idx)}, WRONG_ENTITY={len(wrong_idx)})\n\n",

        "## Test A: Logit Lens (expanded)\n",
        "Fraction of pairs where correct inventor name token appears in top-k\n"
        "at the generation position of the reverse prompt.\n\n",
        "| Layer | top-10 | top-50 | top-100 | top-1000 |",
        "|-------|--------|--------|---------|----------|",
    ]
    for l in SAE_LAYERS:
        s = logit_summary[l]
        lines.append(
            f"| L{l} ({depth_map[l]}) | {s['top10']:.1%} | {s['top50']:.1%} "
            f"| {s['top100']:.1%} | {s['top1000']:.1%} |")

    lines += [
        "\n## Test B: Cross-context 1-NN Retrieval\n",
        f"Given reverse activation, does cosine similarity retrieve the correct "
        f"forward activation? Chance = {1/n_pairs:.1%}\n\n",
        "| Layer | Gen-pos (rev→fwd) | Inv-token (rev→fwd) | Fwd→Fwd LOO (ctrl) |",
        "|-------|------------------|---------------------|---------------------|",
    ]
    for l in SAE_LAYERS:
        sims = cosine_sim_matrix(fwd_acts[l], fwd_acts[l])
        np.fill_diagonal(sims, -1)
        fwd_fwd = (np.argmax(sims, axis=1) == np.arange(n_pairs)).mean()
        lines.append(
            f"| L{l} ({depth_map[l]}) | {nn_results[l]['accuracy']:.1%} "
            f"| {nn_inv_results[l]['accuracy']:.1%} | {fwd_fwd:.1%} |")

    lines += [
        "\n## Test C: Logistic Regression (PCA-20)\n",
        "| Layer | Fwd LOOCV (ctrl) | Cross (fwd→rev) |",
        "|-------|-----------------|-----------------|",
    ]
    for l in SAE_LAYERS:
        lines.append(
            f"| L{l} ({depth_map[l]}) | {lr_fwd_loocv[l]:.1%} "
            f"| {lr_cross[l]['accuracy']:.1%} |")

    lines += [
        "\n## Subtype Breakdown: 1-NN Retrieval\n",
        "| Layer | HEDGE | WRONG_ENTITY |",
        "|-------|-------|-------------|",
    ]
    for l in SAE_LAYERS:
        lines.append(
            f"| L{l} ({depth_map[l]}) | {subtype_nn[l]['hedge']:.1%} "
            f"| {subtype_nn[l]['wrong_entity']:.1%} |")

    # Theory B verdict based on 1-NN at L29
    nn_l29 = nn_results[29]["accuracy"]
    verdict = (
        "**CONFIRMED** — high cross-context retrieval accuracy at L29 shows\n"
        "correct attribution information is linearly accessible in reverse-context\n"
        "activations but unused by the model's generation mechanism."
        if nn_l29 >= 0.50 else
        "**PARTIAL** — moderate retrieval accuracy suggests information partially\n"
        "present in a linearly accessible form; some encoding may be nonlinear."
        if nn_l29 >= 0.25 else
        "**NOT CONFIRMED** — low cross-context retrieval (<25%) suggests the\n"
        "Phase 3 rescue operates through nonlinear distributed patterns."
    )
    lines += [
        "\n## Theory B Verdict (linear decodability)\n",
        verdict,
    ]

    report = "\n".join(lines)
    print("\n" + "=" * 60)
    print(report)

    # Save
    with open(RESULTS_DIR / "summary.md", "w") as f:
        f.write(report)
    with open(RESULTS_DIR / "logit_lens_detail.json", "w") as f:
        json.dump(logit_results, f, indent=2)
    with open(RESULTS_DIR / "nn_retrieval.json", "w") as f:
        json.dump({str(l): nn_results[l] for l in SAE_LAYERS}, f, indent=2)
    with open(RESULTS_DIR / "nn_retrieval_inv_tok.json", "w") as f:
        json.dump({str(l): nn_inv_results[l] for l in SAE_LAYERS}, f, indent=2)
    with open(RESULTS_DIR / "logistic_regression.json", "w") as f:
        json.dump({
            "fwd_loocv": {str(l): lr_fwd_loocv[l] for l in SAE_LAYERS},
            "cross_fwd_rev": {str(l): lr_cross[l] for l in SAE_LAYERS},
        }, f, indent=2)

    print(f"\nResults saved to {RESULTS_DIR}/")
    return nn_results, lr_cross, logit_summary


if __name__ == "__main__":
    run_phase4()
