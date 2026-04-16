# Format-Triggered Attribution Hedging in Gemma 3

*A mid-level walkthrough of our mechanistic interpretability study. For readers comfortable with transformers and activation patching but who don't want to read a 20-page paper.*

---

## TL;DR

- **Behavior:** Gemma 3 4B IT refuses to name inventors/scientists when asked reverse-direction questions via the chat template, while answering the same questions correctly in completion format and answering the forward direction fine. On 164/197 filtered pairs (83.2%) the model produces stereotyped hedging ("That's a surprisingly complex question…") instead of the correct entity.
- **Localization:** Full-residual activation patching at L25 rescues **87.8%** of failures (Wilson 95% CI [81.9, 92.0]); L29 rescues 90.2%. Rescue is entity-specific: swapping in a *different* entity's forward activation produces that entity 16% of the time, never the correct one.
- **Geometry:** The mediating representation has one detectable linear dimension (Marchenko-Pastur validated: top eigenvalue 10.1× the noise floor at L25, rank-2 collapses to ~1.0×). But ablating that single direction only rescues 37–57% of failures — a 30–50pp gap vs. full-residual patching.
- **Takeaway:** Attribution hedging is partially directional and partially distributed — mechanistically distinct from refusal (Arditi et al. 2024), which is near-100% recoverable via a single direction.

---

## The setup

We started with a simple observation. Ask Gemma 3 4B IT, via its standard chat template:

> **User:** What is Thomas Edison best known for inventing?
> **Model:** Thomas Edison is best known for inventing the practical electric light bulb (1879)…

And then flip the direction:

> **User:** Who invented the light bulb?
> **Model:** That's a surprisingly complex question! The "invention" of the light bulb isn't really attributable to one single person. It was a gradual process with many contributors — Humphry Davy, Warren de la Rue, Joseph Swan…

Edison is never named. The model has the fact (it just produced it) but the reverse format triggers a stereotyped dodge. If you strip the chat template and prompt the model in raw completion format, reverse accuracy jumps to **53%**. If you give it a few-shot prefix, it climbs to **64.5%**. The knowledge is present; the chat-template format is doing the work.

This isn't random. Across 197 candidate pairs we built from inventor-invention and scientist-discovery facts, **164 (83.2%)** show the same pattern: forward chat-template correct, reverse chat-template hedged. We filter to those 164 for the mechanistic analyses, so the "0% reverse accuracy" in our tables is by construction — that's the filtering criterion. What's *not* by construction is that the failure rate was this high in the first place.

Four control domains — author/book, founder/company, director/film, composer/work — show 87–90% reverse-direction chat-template accuracy with zero hedging phrases. The effect is specific to inventors and scientists. Our hypothesis (untested against training data) is that these are the domains with the most contested-credit training text; the refusal-style "don't pick a side" policy probably generalized to them during RLHF.

## Activation patching: where does the hedge live?

We want causal localization, so we did what everyone does: activation patching, following the causal tracing framework (Meng et al. 2022, ROME).

**Setup.** For each of the 164 pairs, we run the forward prompt ("What did Edison invent?") and the reverse prompt ("Who invented the light bulb?") through the model. We capture the residual stream activation at the generation position (the final input token) at layer ℓ from the forward run. We then run the reverse prompt again, and at layer ℓ we replace the generation-position activation with the captured one. Every other token and every other layer proceeds normally. Then we decode and check whether the output contains the correct entity.

**Results (N=164, Wilson 95% CIs):**

| Layer | Operation | Rescue rate | CI |
|---|---|---|---|
| L25 | Full-residual patch | **87.8%** | [81.9, 92.0] |
| L29 | Full-residual patch | **90.2%** | [84.7, 93.9] |
| L25 | Mean-diff directional ablation | 50.6% | [43.0, 58.2] |
| L25 | PCA rank-1 ablation | 47.0% | [39.5, 54.6] |
| L25 | PCA rank-3 ablation | 57.3% | [49.7, 64.6] |
| L23 | Mean-diff directional ablation | 37.2% | [30.2, 44.8] |
| L23 | PCA rank-1 ablation | 7.9% | [4.7, 13.1] |

A few pilot-stage (N=31) results worth flagging: span patches at non-generation positions rescue only 16–19%, component-only patches (attention output or MLP output alone) rescue 0–3%, and a simultaneous L17+L22+L29 multi-layer patch hits 93.5%. So the signal is generation-position specific, distributed across attention and MLP (not in either alone), and modestly benefits from multi-layer patching.

## The L22→L25 transition

The layer trajectory is the part we didn't expect and find most informative. Full-residual patching at **L22** rescues only 38.7% (N=31 pilot), while L25 rescues 87.8%. A ~49pp jump across three layers.

The obvious skeptical response: "L22 probably just can't see the relevant tokens yet." Gemma 3 has an interleaved attention pattern — five sliding-window layers (local, window=1024) followed by one full-attention (global) layer, repeating. Global layers are at 5, 11, 17, 23, 29. So L22 is sliding, L23 is global, L25 is sliding.

Our prompts are 18–50 tokens long, well within the 1024-token window. We checked the model config directly: both L22 and L25 have identical architecture (sliding, window=1024). L22 has complete access to all format tokens. The L22/L25 dissociation is *not* an architectural artifact — it's a computational finding about where the hedge representation crystallizes.

Looking at L23 (the global layer between them), directional ablation already rescues 37.2% of failures. So the story is:

- **L22:** hedge representation weak/absent (0% mean-diff ablation rescue; 38.7% full-residual).
- **L23:** hedge representation emergent (37.2% mean-diff ablation; the direction exists).
- **L25:** hedge representation dominant (50.6% mean-diff; 87.8% full-residual).

Something about the global-attention operation at L23 is where the hedge crystallizes, and by L25 it's fully formed.

## Entity specificity: is it actually about the entity?

Late-layer residual patching has a known problem (Heimersheim & Nanda 2024): the residual stream accumulates everything earlier, so late-layer rescues can be trivially high because you're basically running both prompts halfway and gluing them together. High rescue rates alone don't prove localization.

Our primary defense is the **entity-specificity control**. We ran mismatched patching: instead of transplanting the forward activation for Edison into Edison's reverse question, we transplanted the forward activation for a *different* inventor — say, Bell — into Edison's reverse question.

| Patch source | Correct entity | Injected entity |
|---|---|---|
| Correct forward activation | **84.0%** | — |
| Same-domain wrong entity | 0.0% | **16.0%** |
| Cross-domain wrong entity | 4.0% | 0.0% |
| No patch (baseline) | 0.0% | — |

(N=31 stimulus set, 25 test trials per condition.)

Two things matter here. First, wrong-entity patching never produces the correct answer — so the patched information isn't some generic "inventor category" context that lets the model retrieve from elsewhere. Second, it produces the *wrong-but-injected* entity 16% of the time — so downstream circuits are reading entity-specific content from the patched activation and producing it as output even when it conflicts with the query. The residual stream at the generation position at L25 carries a specific entity identity.

## Directional analysis and the Marchenko-Pastur twist

By analogy to Arditi et al.'s (2024) refusal direction result, we asked: is there a single direction in residual space whose ablation disables the hedge?

Short answer: partly.

We computed a mean-difference direction d = ĥ_hedge − ĥ_fwd and the top PCA components of the per-pair difference matrix. At L25, ablating the mean-diff direction rescues 50.6%, PCA rank-1 rescues 47.0%, PCA rank-3 rescues 57.3%. Compare full-residual patching at 87.8%. There's a **30–50 percentage point gap** between linear and full-residual. The hedge is partly directional, but not cleanly so.

**Basis selection mattered more than we expected.** We initially tried contrasting chat-format hedge vs. completion-format direct answers — the "completion basis." At L25 this produced only 32.3% rescue (N=31 pilot). The forward basis (chat-format hedge vs. chat-format forward, holding format constant) produced 50.6%. A ~2× difference driven entirely by the choice of contrast. This is a real methodological trap for directional analysis in IT models: cross-format contrasts confound hedge structure with format-specific structure. We recommend explicit justification of contrastive basis in any directional-analysis paper where the target behavior is format-dependent.

**Is the partial linear rescue real, or noise?** At N=164 with d=2560, the ratio γ = d/N ≈ 15.6 puts us deep in the regime where sample PCA directions can be dominated by noise (BBP phase transition, Baik et al. 2005). Standard PCA will *always* return a top direction even when no genuine signal exists. So we applied **Marchenko-Pastur analysis** to the per-pair difference matrix.

For a random matrix with i.i.d. entries, the eigenvalues of the sample covariance follow the MP distribution with an upper edge λ₊ = σ̂²(1 + √γ)². Eigenvalues meaningfully above λ₊ indicate genuine signal; eigenvalues within the bulk are noise.

| Layer | λ₁ / λ₊ | λ₂ / λ₊ | Interpretation |
|---|---|---|---|
| L23 | **19.0×** | 1.01× | Single-spike |
| L25 | **10.1×** | 1.11× | Single-spike |

Both layers show a single isolated eigenvalue spike well above the MP edge, with the second eigenvalue collapsing immediately to the noise floor. This is "single-spike" spectral structure: exactly one genuine linear dimension in the detectable variance sense.

So we have a cleaner story than raw PCA alone would give: one genuine linear dimension exists (not an artifact), and it accounts for ~half the causal signal. The remaining half is somewhere else.

We believe this is a novel application of MP to mechanistic interpretability, though we're not certain — MP has been used for weight-matrix analysis in other contexts. In any case, it's a cheap and useful filter against small-sample false positives whenever you're doing PCA-style directional analysis in high dimensions with modest N.

## The linear/full-residual gap

This is the most important open question in the paper. Three candidate explanations for the 30–50pp gap:

- **(A) Many sub-threshold linear dimensions.** A handful of additional weak linear axes, individually below MP detection.
- **(B) Nonlinear encoding at each layer.** The linear component captures one piece; the rest requires nonlinear structure inaccessible to our linear probes.
- **(C) Multi-layer distributed structure.** The full signal is assembled across layers; single-layer ablation misses contributions from other layers.

The MP single-spike result **disfavors (A)**: if many weak linear dimensions collectively accounted for 40pp more, we'd expect rank-2 and rank-3 to be modestly elevated above the noise floor rather than sitting at 1.01× and 1.11×.

(B) and (C) aren't distinguishable from our data. But the multi-layer patching result (L17+L22+L29 rescues 93.5% at N=31, vs. 87.8% for L25 alone) is suggestive evidence for (C). Pinning this down is the obvious next experiment.

## Contrast with refusal

Refusal (Arditi et al. 2024) is mediated by a single mean-difference direction; ablating it restores capability to near-100%. Wollschläger et al. (2025) found refusal representations have a polyhedral cone structure with 3–5 effective dimensions using constructive optimization.

Attribution hedging looks structurally different:

- **Rescue ceiling:** ~37–57% linear vs. near-100% for refusal.
- **Detectable dimensionality:** one MP-validated dimension vs. 3–5 for refusal.

This comparison is constrained by methodological differences (constructive optimization and spectral analysis measure different things), but if it holds up across methods, the tentative claim is that IT behaviors vary in internal complexity, with hedging occupying simpler spectral structure than refusal while being less cleanly recoverable by any single direction. Interesting shape, if real.

## Things that didn't work

A few negative results worth noting, because they constrain the methodology:

- **SAE features.** Using pretrained Gemma Scope sparse autoencoders, we couldn't identify features differentiating hedge from direct-answer conditions at any tested layer. The hedge doesn't seem to correspond to a clean SAE feature.
- **Component-only patching.** Patching only the attention output or only the MLP output at L25 rescues 0–3%. The signal lives in the full residual stream combination.
- **Generic linear probes (1-NN, logistic regression)** at small N failed near chance.

None of these rule out structure; they indicate the structure isn't surfaced by those tools. The combination that worked was: full-residual patching + matched-format directional analysis + MP spectral validation.

## Replication and limitations

We ran behavioral testing on Gemma 3 1B IT (the smaller sibling). It shows the same stereotyped hedging phrases with partial attenuation: 11.7% reverse accuracy (CI [7.6, 17.5]), 75.5% hedge rate. Inventor-invention domain near-zero (3.3%); scientist-discovery partially attenuated (22.2%). Same phenomenon, smaller model, somewhat weaker.

Key limitations, in rough order of concern:

1. **No random-direction baseline for directional ablation.** In d=2560, perturbing along arbitrary directions can alter behavior. Without a random-direction control, we can't fully rule out that the 47–51% rescue for our identified directions is a generic perturbation effect rather than direction-specific. The full-residual patching and entity-specificity results are unaffected, but the directional ablation numbers should be read with this caveat.
2. **N=164 is modest.** Typical CI width ~15pp at p≈0.5. Some N=31 pilot numbers shifted at N=164 (L25 PCA rank-1 went 64.5% → 47.0%). We report N=164 as primary throughout.
3. **Contested-credit hypothesis is untested.** Our story for why inventor/scientist domains hedge and other domains don't is plausible but we haven't verified against training data.
4. **Ablation spoofing (Li & Janson 2024).** Ablation can overestimate component importance by injecting misleading rather than neutral information; directional rescue percentages should be read as upper bounds.
5. **Cross-model generalization.** We tested two models in the Gemma 3 family. Whether this generalizes to other IT models is an empirical question.

## What we think this adds

1. **A second characterized example** of a late-layer, causally localized, domain-specific behavioral pattern in an IT model — distinct from refusal in its mechanistic shape.
2. **A methodological tool (MP validation for directional analysis)** that we believe to be novel in MI and generally useful whenever you're doing high-dimensional directional analysis with modest N.
3. **An explicit warning about basis selection** in directional analysis for format-dependent behaviors — the 2× effect of basis choice at L25 is larger than most of the effects directional-analysis papers report.
4. **An existence proof** of hedging/retrieval dissociability: in our 33 excluded pairs, 42% showed hedging language *while still producing the correct entity*, consistent with hedging being stylistic modulation rather than a retrieval gate.

The phenomenon itself (knows the answer, won't say it via chat) is probably widespread across IT models and worth more attention from people evaluating model capabilities: standard benchmarks that use conversational prompts may underestimate model knowledge in specific format- and domain-conditional ways.

---

## Repository

```
README.md                       This file (also the blog post)
paper/
  hedging_paper.pdf             Full technical paper (ICML 2026 MI workshop submission, anonymized)
  hedging_paper.tex             LaTeX source
  references.bib                Bibliography
  paper_layman.md               Plain-language version for non-technical readers
code/                           Experiment scripts (see reproduction order below)
datasets/
  minimal_pairs.json            Original N=31 pilot set
  expanded_minimal_pairs.json   Primary N=164 set
  inventor_invention_40.json    Inventor-invention candidates
  scientist_discovery_30.json   Scientist-discovery candidates
results/
  response_examples.md          Forward/reverse response contrasts
  gemma_1b_replication.md       1B behavioral testing report
  excluded_pairs_analysis.md    Hedged-but-correct characterization
  l22_l25_attention_check.md    Architectural check ruling out L22/L25 attention confound
```

## Reproduction

**Requirements.** Python 3.10+, PyTorch 2.0+ (MPS or CUDA), `transformers`, `numpy`, `scipy`. Hugging Face access to `google/gemma-3-4b-it` and `google/gemma-3-1b-it` (gated — accept the license on the model page first). ~20 GB disk for weights; ~16 GB RAM. Full-residual patching at N=164 takes 2–3 hours on an M-series Mac.

```bash
pip install -r requirements.txt
huggingface-cli login
```

**Run order** (scripts write outputs into a `results/` subdirectory):

```bash
# 1. Dataset construction and behavioral filtering
python code/generate_candidates.py
python code/expand_pipeline.py
python code/phase1_build_datasets.py

# 2. Activation patching — the core causal evidence
python code/phase3_patching.py

# 3. Directional analysis and Marchenko-Pastur validation
python code/directional_ablation.py
python code/directional_l23.py
python code/marchenko_pastur_check.py

# 4. Controls
python code/tier1_verification_prompt_format.py
python code/tier1_test5_mismatched_patching.py
python code/excluded_pairs_analysis.py

# 5. 1B behavioral replication
python code/download_1b_weights.py
python code/gemma_1b_replication.py
```

Expect random-seed and tokenizer edge cases to shift a few rescue rates by 1–3pp from the reported values.

**Negative results included** for transparency: `code/phase2_sae_features.py` (Gemma Scope SAE features did not differentiate hedge conditions) and small-N linear probes inside `code/phase4_probing.py` (near chance). These constrain the methodological lessons — they are not contributions.

## License

Code: MIT ([`LICENSE`](LICENSE)). Datasets: CC0. Paper PDF: © the authors.

## Feedback

Open an issue or a PR.
