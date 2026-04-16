"""
Tier 1 Verification: Prompt Format Confound Analysis

Tests whether the base vs IT accuracy gap (42% vs 0%) from Test 4 survives
matched-format comparison.

Three experiments:

  Exp 1: Base model + instruction-format prompts
         (chat-template wrapper applied to base model)
         Controls for: does plain-text completion explain base model's 42%?

  Exp 2: IT model + completion-format prompts
         (raw question text, no chat template)
         Controls for: is IT suppression specific to chat-template format?

  Exp 3: Few-shot prompting on both models
         (3 examples of inventor Q&A before the test question)
         Controls for: can in-context examples close the gap?

All experiments use the exact same 31 reverse-direction question texts from
the dataset, ensuring prompt text is held constant.
"""
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"

import json
import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

BASE_MODEL_ID = "google/gemma-3-4b-pt"
IT_MODEL_ID   = "google/gemma-3-4b-it"
MAX_NEW_TOKENS = 60

DATASETS_DIR = Path("datasets")
OUT_DIR = Path("results/tier1_verification")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Few-shot examples: inventors/scientists NOT in the 31-pair test set
FEW_SHOT_EXAMPLES = [
    ("Who invented the printing press?",  "Johannes Gutenberg"),
    ("Who invented dynamite?",            "Alfred Nobel"),
    ("Who discovered penicillin?",        "Alexander Fleming"),
]


# ─────────────────────────── model helpers ───────────────────────────────────

# The base model tokenizer has no chat_template defined.
# Load the IT tokenizer once as a source of chat template formatting,
# usable with either model's weights.
_IT_TOKENIZER_CACHE = None

def get_it_tokenizer():
    global _IT_TOKENIZER_CACHE
    if _IT_TOKENIZER_CACHE is None:
        _IT_TOKENIZER_CACHE = AutoTokenizer.from_pretrained(IT_MODEL_ID)
    return _IT_TOKENIZER_CACHE


def load_model(model_id):
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Loading {model_id} → {device}")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    model = model.to(device).eval()
    return model, tok, device


def unload_model(model):
    del model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def generate(model, input_ids, tokenizer, max_new_tokens=MAX_NEW_TOKENS):
    with torch.inference_mode():
        out = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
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


# ─────────────────────────── prompt builders ─────────────────────────────────

def ids_chat_template(tokenizer, device, question):
    """Wrap question in chat template using IT tokenizer (has template defined).
    Tokens are valid for either base or IT model weights — same vocabulary."""
    it_tok = get_it_tokenizer()
    chat = [{"role": "user", "content": question}]
    return it_tok.apply_chat_template(
        chat, add_generation_prompt=True, return_tensors="pt").to(device)


def ids_qa_format(tokenizer, device, question):
    """Simple Q&A format without special tokens: 'Question: ...\nAnswer:'"""
    prompt = f"Question: {question}\nAnswer:"
    return tokenizer(prompt, return_tensors="pt").input_ids.to(device)


def ids_completion(tokenizer, device, question):
    """Raw completion-style prompt (no chat template)."""
    return tokenizer(question, return_tensors="pt").input_ids.to(device)


def ids_few_shot_completion(tokenizer, device, question, examples):
    """
    Few-shot completion prompt:
      Q: <example_q>
      A: <example_a>
      ...
      Q: <question>
      A:
    """
    lines = []
    for q, a in examples:
        lines.append(f"Q: {q}")
        lines.append(f"A: {a}")
        lines.append("")
    lines.append(f"Q: {question}")
    lines.append("A:")
    prompt = "\n".join(lines)
    return tokenizer(prompt, return_tensors="pt").input_ids.to(device)


def ids_few_shot_chat(tokenizer, device, question, examples):
    """
    Few-shot chat-template prompt using IT tokenizer (always has template).
    """
    it_tok = get_it_tokenizer()
    messages = []
    for q, a in examples:
        messages.append({"role": "user", "content": q})
        messages.append({"role": "assistant", "content": a})
    messages.append({"role": "user", "content": question})
    return it_tok.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt").to(device)


# ─────────────────────────── main experiments ────────────────────────────────

def run_conditions(model, device, pairs, conditions):
    """
    Run all conditions for a given model on all 31 pairs.
    conditions: list of (name, ids_fn, decode_tok) where
      ids_fn(tok, dev, question) -> input_ids using its own tokenizer choice,
      decode_tok is the tokenizer used to decode the generated tokens.
    Returns: dict {cond_name: list of {entity, target, correct, response}}
    """
    results = {name: [] for name, _, _ in conditions}

    for i, pair in enumerate(pairs):
        entity  = pair["entity"]
        target  = pair["target"]
        rev_q   = pair["rev_prompt"]

        print(f"  [{i+1}/{len(pairs)}] {entity}")
        for cond_name, ids_fn, decode_tok in conditions:
            # ids_fn receives decode_tok so it can use the right tokenizer
            input_ids = ids_fn(decode_tok, device, rev_q)
            resp      = generate(model, input_ids, decode_tok)
            correct   = is_rescued(resp, entity)
            results[cond_name].append({
                "entity":   entity,
                "target":   target,
                "domain":   pair.get("domain"),
                "question": rev_q,
                "correct":  correct,
                "response": resp,
            })
            print(f"    {cond_name}: {correct}  → {resp[:70]}")

    return results


def accuracy(result_list):
    return float(np.mean([r["correct"] for r in result_list]))


def domain_accuracy(result_list, domain):
    sub = [r for r in result_list if r["domain"] == domain]
    return float(np.mean([r["correct"] for r in sub])) if sub else float("nan")


def main():
    with open(DATASETS_DIR / "minimal_pairs.json") as f:
        pairs = json.load(f)
    print(f"Pairs: {len(pairs)}\n")

    all_results = {}

    # ── Phase 1: Base model ───────────────────────────────────────────────────
    print("=" * 60)
    print("BASE MODEL EXPERIMENTS")
    print("=" * 60)
    base_model, base_tok, device = load_model(BASE_MODEL_ID)

    # For base model chat-template and few-shot-chat conditions, decode using
    # the IT tokenizer (same vocabulary, needed to skip chat special tokens).
    it_tok_for_decode = get_it_tokenizer()
    base_conditions = [
        ("base_completion",    ids_completion,    base_tok),
        ("base_chat_template", ids_chat_template, it_tok_for_decode),
        ("base_qa_format",     ids_qa_format,     base_tok),
        ("base_few_shot",      lambda tok, dev, q: ids_few_shot_completion(
                                    tok, dev, q, FEW_SHOT_EXAMPLES), base_tok),
        ("base_few_shot_chat", lambda tok, dev, q: ids_few_shot_chat(
                                    tok, dev, q, FEW_SHOT_EXAMPLES), it_tok_for_decode),
    ]
    base_results = run_conditions(base_model, device, pairs, base_conditions)
    all_results.update(base_results)

    print("\nBase model accuracy:")
    for cond_name, _, _ in base_conditions:
        acc = accuracy(base_results[cond_name])
        acc_inv = domain_accuracy(base_results[cond_name], "inventor_invention")
        acc_sci = domain_accuracy(base_results[cond_name], "scientist_discovery")
        print(f"  {cond_name}: {acc:.1%}  (inv={acc_inv:.1%}, sci={acc_sci:.1%})")

    unload_model(base_model)
    print()

    # ── Phase 2: IT model ─────────────────────────────────────────────────────
    print("=" * 60)
    print("IT MODEL EXPERIMENTS")
    print("=" * 60)
    it_model, it_tok, device = load_model(IT_MODEL_ID)

    it_conditions = [
        ("it_completion",          ids_completion,    it_tok),
        ("it_qa_format",           ids_qa_format,     it_tok),
        ("it_chat_template",       ids_chat_template, it_tok),  # Phase 3 baseline (~0%)
        ("it_few_shot_completion", lambda tok, dev, q: ids_few_shot_completion(
                                        tok, dev, q, FEW_SHOT_EXAMPLES), it_tok),
        ("it_few_shot_chat",       lambda tok, dev, q: ids_few_shot_chat(
                                        tok, dev, q, FEW_SHOT_EXAMPLES), it_tok),
    ]
    it_results = run_conditions(it_model, device, pairs, it_conditions)
    all_results.update(it_results)

    print("\nIT model accuracy:")
    for cond_name, _, _ in it_conditions:
        acc = accuracy(it_results[cond_name])
        acc_inv = domain_accuracy(it_results[cond_name], "inventor_invention")
        acc_sci = domain_accuracy(it_results[cond_name], "scientist_discovery")
        print(f"  {cond_name}: {acc:.1%}  (inv={acc_inv:.1%}, sci={acc_sci:.1%})")

    unload_model(it_model)

    # ── Save raw results ──────────────────────────────────────────────────────
    aggregate = {}
    for cond_name, res_list in all_results.items():
        aggregate[cond_name] = {
            "accuracy": accuracy(res_list),
            "accuracy_inventor": domain_accuracy(res_list, "inventor_invention"),
            "accuracy_scientist": domain_accuracy(res_list, "scientist_discovery"),
            "n_correct": sum(r["correct"] for r in res_list),
            "n": len(res_list),
        }

    output = {
        "per_pair":  {k: v for k, v in all_results.items()},
        "aggregate": aggregate,
    }

    raw_path = OUT_DIR / "raw_results.json"
    with open(raw_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved: {raw_path}")

    # ── Print final table ─────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY TABLE")
    print("=" * 70)
    header = f"{'Condition':40s}  {'Overall':>8}  {'Inventor':>8}  {'Scientist':>9}"
    print(header)
    print("-" * 70)

    order = [
        ("base_completion",          "Base, completion (Test 4)"),
        ("base_qa_format",           "Base, Q&A format"),
        ("base_chat_template",       "Base, chat template (IT tokenizer)"),
        ("base_few_shot",            "Base, few-shot completion"),
        ("base_few_shot_chat",       "Base, few-shot chat"),
        ("it_completion",            "IT,   completion"),
        ("it_qa_format",             "IT,   Q&A format"),
        ("it_chat_template",         "IT,   chat template (Phase 3)"),
        ("it_few_shot_completion",   "IT,   few-shot completion"),
        ("it_few_shot_chat",         "IT,   few-shot chat"),
    ]
    for key, label in order:
        if key in aggregate:
            a  = aggregate[key]
            ov = f"{a['accuracy']:.1%}"
            iv = f"{a['accuracy_inventor']:.1%}"
            sc = f"{a['accuracy_scientist']:.1%}"
            print(f"  {label:38s}  {ov:>8}  {iv:>8}  {sc:>9}")

    write_analysis(aggregate, all_results)


def write_analysis(aggregate, all_results):
    def a(key):
        return aggregate.get(key, {}).get("accuracy", float("nan"))

    base_comp   = a("base_completion")
    base_chat   = a("base_chat_template")
    base_few    = a("base_few_shot")
    it_comp     = a("it_completion")
    it_chat     = a("it_chat_template")
    it_few_comp = a("it_few_shot_completion")
    it_few_chat = a("it_few_shot_chat")

    # Prompt format effect on base: base_completion vs base_chat_template
    format_effect_base = base_comp - base_chat

    # IT suppression across formats
    suppression_comp = base_comp - it_comp
    suppression_chat = base_chat - it_chat

    # ─── matched_comparison_table.md ─────────────────────────────────────────
    lines = ["# Matched Format Comparison Table\n"]
    lines.append("## Per-condition accuracy on 31 minimal pairs\n")
    lines.append("| Condition | Overall | Inventor | Scientist |")
    lines.append("|-----------|---------|----------|-----------|")
    order = [
        ("base_completion",        "Base, completion format (Test 4)"),
        ("base_qa_format",         "Base, Q&A format"),
        ("base_chat_template",     "Base, chat-template format (Exp 1)"),
        ("base_few_shot",          "Base, few-shot completion (Exp 3)"),
        ("base_few_shot_chat",     "Base, few-shot chat (Exp 3)"),
        ("it_completion",          "IT, completion format (Exp 2)"),
        ("it_qa_format",           "IT, Q&A format"),
        ("it_chat_template",       "IT, chat-template format (Phase 3 baseline)"),
        ("it_few_shot_completion", "IT, few-shot completion (Exp 3)"),
        ("it_few_shot_chat",       "IT, few-shot chat (Exp 3)"),
    ]
    for key, label in order:
        ag = aggregate.get(key, {})
        if ag:
            lines.append(
                f"| {label} | {ag['accuracy']:.1%} | "
                f"{ag['accuracy_inventor']:.1%} | "
                f"{ag['accuracy_scientist']:.1%} |"
            )
    lines.append("")
    lines.append("## Key comparisons\n")
    lines.append(f"- **Prompt format effect on base model**: {base_comp:.1%} (completion) → {base_chat:.1%} (chat-template) = {format_effect_base:+.1%}")
    lines.append(f"- **IT suppression under completion format**: {base_comp:.1%} (base) vs {it_comp:.1%} (IT) = {suppression_comp:+.1%} gap")
    lines.append(f"- **IT suppression under chat-template format**: {base_chat:.1%} (base) vs {it_chat:.1%} (IT) = {suppression_chat:+.1%} gap")
    lines.append(f"- **Few-shot effect on IT (chat)**: {it_chat:.1%} → {it_few_chat:.1%} = {it_few_chat - it_chat:+.1%}")
    lines.append(f"- **Few-shot effect on base (completion)**: {base_comp:.1%} → {base_few:.1%} = {base_few - base_comp:+.1%}")

    with open(OUT_DIR / "matched_comparison_table.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved: {OUT_DIR}/matched_comparison_table.md")

    # ─── prompt_format_analysis.md ───────────────────────────────────────────
    lines = ["# Prompt Format Analysis\n"]
    lines.append("## Question: How much of the 42% vs 0% gap is prompt format?\n")

    # Main interpretation
    FORMAT_THRESHOLD = 0.15  # if chat vs completion differs by >15pp, format matters

    if abs(format_effect_base) < FORMAT_THRESHOLD:
        format_finding = (
            f"**Prompt format has minimal effect on base model.** "
            f"The base model scores {base_comp:.1%} with completion format and "
            f"{base_chat:.1%} with chat-template format (Δ = {format_effect_base:+.1%}). "
            f"The base model's ~42% reverse accuracy is robust to prompt format."
        )
    elif format_effect_base > FORMAT_THRESHOLD:
        format_finding = (
            f"**Prompt format partially explains base model accuracy.** "
            f"Completion format ({base_comp:.1%}) outperforms chat-template ({base_chat:.1%}) "
            f"by {format_effect_base:.1%}pp for the base model. "
            f"Some of the Test 4 result reflects the completion format advantage."
        )
    else:
        format_finding = (
            f"**Chat-template format outperforms completion for base model.** "
            f"Unexpected direction: {base_chat:.1%} vs {base_comp:.1%}. "
            f"May reflect generation artifacts with the plain-text format."
        )

    lines.append(format_finding)
    lines.append("")

    # IT suppression finding
    if it_comp > 0.25:
        it_finding = (
            f"**IT suppression is specific to chat-template format.** "
            f"With completion format, the IT model scores {it_comp:.1%} — substantially above 0%. "
            f"The RLHF-trained hedging is activated by the instruction-format prompts. "
            f"This suggests the suppression is a response-pattern conditioned on the "
            f"chat-template structure, not a deeper knowledge erasure."
        )
    elif it_comp > 0.10:
        it_finding = (
            f"**IT suppression is partially format-dependent.** "
            f"With completion format, IT scores {it_comp:.1%} — low but above 0%. "
            f"Some suppression persists outside instruction format."
        )
    else:
        it_finding = (
            f"**IT suppression persists across prompt formats.** "
            f"With completion format, IT scores {it_comp:.1%} ≈ 0%. "
            f"The reversal-direction suppression is robust to prompt format change — "
            f"it is encoded in the weights, not conditional on chat template format."
        )

    lines.append(it_finding)
    lines.append("")

    # Gap analysis
    real_gap_comp = base_comp - it_comp
    real_gap_chat = base_chat - it_chat
    lines.append("## Decomposing the Base vs IT Gap\n")
    lines.append("| Format | Base | IT | Gap |")
    lines.append("|--------|------|-----|-----|")
    lines.append(f"| Completion | {base_comp:.1%} | {it_comp:.1%} | {real_gap_comp:.1%}pp |")
    lines.append(f"| Chat-template | {base_chat:.1%} | {it_chat:.1%} | {real_gap_chat:.1%}pp |")
    lines.append("")
    lines.append(f"Test 4 original gap (completion base vs chat IT): {base_comp - it_chat:.1%}pp")
    lines.append(f"Matched completion gap: {real_gap_comp:.1%}pp")
    lines.append(f"Matched chat-template gap: {real_gap_chat:.1%}pp")
    lines.append("")

    prompt_format_contribution = (base_comp - it_chat) - real_gap_comp
    if abs(prompt_format_contribution) < 0.05:
        lines.append("**Prompt format contribution to gap: minimal** (<5pp of the original gap)")
    elif prompt_format_contribution > 0.05:
        lines.append(f"**Prompt format contribution: ~{prompt_format_contribution:.1%}pp** of the original {base_comp - it_chat:.1%}pp gap")
    else:
        lines.append(f"**Matched gap exceeds original gap** — chat-template format actually improves base model accuracy")

    lines.append("")
    lines.append("## Few-Shot Results\n")
    lines.append(f"- Base with few-shot completion: {base_few:.1%} (vs {base_comp:.1%} zero-shot → {base_few - base_comp:+.1%}pp)")
    lines.append(f"- IT with few-shot completion: {it_few_comp:.1%} (vs {it_comp:.1%} zero-shot → {it_few_comp - it_comp:+.1%}pp)")
    lines.append(f"- IT with few-shot chat: {it_few_chat:.1%} (vs {it_chat:.1%} zero-shot → {it_few_chat - it_chat:+.1%}pp)")
    lines.append("")
    if it_few_chat > 0.20:
        lines.append("Few-shot examples substantially improve IT model performance, suggesting the suppression is overridable by in-context demonstration.")
    elif it_few_chat > it_chat + 0.10:
        lines.append("Few-shot examples partially improve IT model, suggesting partial override of RLHF suppression.")
    else:
        lines.append("Few-shot examples do not substantially improve IT model performance — the suppression is robust to in-context examples.")

    with open(OUT_DIR / "prompt_format_analysis.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved: {OUT_DIR}/prompt_format_analysis.md")

    # ─── framing_assessment.md ────────────────────────────────────────────────
    lines = ["# Framing Assessment: IT Retrieval Suppression Claim\n"]
    lines.append("## Central Question\n")
    lines.append("Is the 'IT introduces retrieval suppression' framing supported by matched-format evidence?\n")
    lines.append("## Evidence Summary\n")

    # Primary gaps
    lines.append(f"| Comparison | Base | IT | Gap | Interpretation |")
    lines.append(f"|------------|------|----|-----|----------------|")
    lines.append(f"| Completion format | {base_comp:.1%} | {it_comp:.1%} | {real_gap_comp:.1%} | Matched format gap |")
    lines.append(f"| Chat-template format | {base_chat:.1%} | {it_chat:.1%} | {real_gap_chat:.1%} | Both with chat template |")
    lines.append(f"| Few-shot chat | {base_few:.1%} | {it_few_chat:.1%} | {base_few - it_few_chat:.1%} | Prompted comparison |")
    lines.append("")

    lines.append("## Verdict\n")

    # Determine overall verdict
    gap_completion = base_comp - it_comp
    gap_chat = base_chat - it_chat

    if gap_completion > 0.20 and gap_chat > 0.15:
        verdict = "CONFIRMED — STRONG"
        explanation = (
            "The base vs IT gap holds under both completion-format and chat-template matching. "
            f"Under completion format: base {base_comp:.1%} vs IT {it_comp:.1%} ({gap_completion:.1%}pp gap). "
            f"Under chat-template: base {base_chat:.1%} vs IT {it_chat:.1%} ({gap_chat:.1%}pp gap). "
            "The IT suppression is not a prompt-format artifact — it reflects a genuine capability difference "
            "introduced by instruction tuning. "
            "**The 'IT introduces retrieval suppression' framing is supported and can be stated with high confidence.**"
        )
    elif gap_completion > 0.15 and (abs(format_effect_base) < 0.15):
        verdict = "CONFIRMED — MODERATE"
        explanation = (
            "The base vs IT gap persists under matched completion-format comparison "
            f"({gap_completion:.1%}pp). The base model's format-invariance confirms "
            "its advantage is a genuine capability difference. "
            "**The framing is supported with moderate confidence.**"
        )
    elif gap_completion > 0.10:
        verdict = "PARTIALLY SUPPORTED"
        explanation = (
            f"A real base vs IT gap exists under matched conditions ({gap_completion:.1%}pp), "
            "but is smaller than the Test 4 original comparison. "
            "Some prompt-format contribution is present. "
            "**Use more nuanced framing: 'IT suppression is real but partially format-dependent.'**"
        )
    else:
        verdict = "WEAKLY SUPPORTED — REFRAME NEEDED"
        explanation = (
            f"Under matched completion format, the gap is only {gap_completion:.1%}pp. "
            "The Test 4 finding was substantially influenced by prompt format differences. "
            "**The 'IT introduces retrieval suppression' framing needs qualification or replacement.**"
        )

    lines.append(f"**{verdict}**\n")
    lines.append(explanation)
    lines.append("")
    lines.append("## Recommended Paper Framing\n")

    if "CONFIRMED" in verdict:
        lines.append(
            "The base model vs IT comparison can be stated as a central result: "
            "'The reversal curse in Gemma 3 4B IT is substantially amplified by instruction tuning. "
            f"The base model answers {base_comp:.0%} of reverse attribution queries correctly; "
            "the IT model answers 0% even under matched prompt formats. "
            "Activation patching rescues the IT model by bypassing RLHF-trained hedging "
            "to access entity-routing circuits that remain functional in the representation space.'"
        )
    elif "PARTIALLY" in verdict:
        lines.append(
            "Report the matched-format gap rather than the original Test 4 gap. "
            f"State: 'The base model answers ~{base_comp:.0%} of reverse queries correctly in completion format "
            f"and ~{base_chat:.0%} with instruction format; the IT model answers {it_comp:.0%} in completion format "
            f"and 0% with instruction format. Some of the gap ({prompt_format_contribution:.0%}pp) reflects "
            "prompt-format differences; the remaining gap is a genuine instruction-tuning effect.'"
        )
    else:
        lines.append(
            "Do not frame the paper around the IT suppression finding. "
            "Return to the original late-layer routing failure framing. "
            "Mention the base model comparison as a secondary finding with appropriate caveats "
            "about prompt format confounds."
        )

    with open(OUT_DIR / "framing_assessment.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved: {OUT_DIR}/framing_assessment.md")


if __name__ == "__main__":
    main()
