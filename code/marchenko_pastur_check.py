"""
Marchenko-Pastur eigenvalue check for L23 and L25 PCA directions.
Uses already-extracted activations from results/expanded_n/act_cache.pt.

Output:
  results/diagnostics/marchenko_pastur_L25.md
  results/diagnostics/marchenko_pastur_L23.md
  results/diagnostics/mp_summary.md
"""
import torch
import numpy as np
from pathlib import Path

OUT_DIR = Path("results/diagnostics")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CACHE_PATH = Path("results/expanded_n/act_cache.pt")

def mp_analysis(layer_idx: int, cache: dict) -> dict:
    """Run Marchenko-Pastur analysis for a given layer."""
    hedge_acts = cache["hedge"][layer_idx]   # list of N tensors, each [d]
    fwd_acts   = cache["forward"][layer_idx] # list of N tensors, each [d]

    N = len(hedge_acts)
    d = hedge_acts[0].shape[0]

    # Stack into matrices: [N, d]
    H = torch.stack(hedge_acts).float()  # hedge (reverse chat-template)
    F = torch.stack(fwd_acts).float()    # forward (forward chat-template)

    # Per-pair difference vectors: hedge - forward
    diffs = H - F  # [N, d]

    # Center the differences
    mean_diff = diffs.mean(dim=0, keepdim=True)
    diffs_centered = diffs - mean_diff  # [N, d]

    # Sample covariance: C = (1/N) * X^T @ X, shape [d, d]
    # But d=2560 — computing full [2560, 2560] covariance is 26M entries, manageable
    # Use the [N, N] gram trick for eigenvalues: eigenvalues of (1/N) * X @ X^T
    # are the same as (1/N) * X^T @ X (nonzero ones), much cheaper: [164, 164]
    # Gram matrix: G = (1/N) * X @ X^T, shape [N, N]
    G = (diffs_centered @ diffs_centered.T) / N  # [N, N]

    # Eigenvalues of G (CPU required for stability)
    eigvals_G = torch.linalg.eigvalsh(G)  # ascending order, [N]
    eigvals_G = eigvals_G.flip(0)         # descending order

    # The eigenvalues of G are the same as the nonzero eigenvalues of C=(1/N)X^TX
    # (the full covariance would have d-N zero eigenvalues in addition)
    eigvals = eigvals_G.numpy()

    # Estimate sigma^2 from the bulk: use the median of eigenvalues
    # (avoiding the top few potential signal components and any negatives from numerical noise)
    bulk = eigvals[eigvals > 0]
    sigma2_median = float(np.median(bulk))
    sigma2_mean   = float(np.mean(bulk))

    # MP upper edge: lambda_plus = sigma^2 * (1 + sqrt(d/N))^2
    gamma = d / N
    mp_factor = (1 + np.sqrt(gamma)) ** 2
    lambda_plus_median = sigma2_median * mp_factor
    lambda_plus_mean   = sigma2_mean   * mp_factor

    top10 = eigvals[:10].tolist()
    top1 = eigvals[0]

    ratio_median = top1 / lambda_plus_median if lambda_plus_median > 0 else float('inf')
    ratio_mean   = top1 / lambda_plus_mean   if lambda_plus_mean   > 0 else float('inf')

    # Interpretation
    if ratio_median > 3:
        interpretation = "GENUINE SIGNAL (ratio > 3): Top eigenvalue substantially exceeds MP bulk. PCA captures real structure."
        paper_note = "The PCA direction captures genuine signal above the Marchenko-Pastur noise threshold."
    elif ratio_median > 1.5:
        interpretation = "MARGINAL SIGNAL (ratio 1.5-3): Some signal above noise, but direction may be noise-contaminated."
        paper_note = "The PCA result is near the Marchenko-Pastur detection threshold; the direction captures partial signal with noise contamination."
    else:
        interpretation = "WITHIN MP BULK (ratio < 1.5): Top eigenvalue indistinguishable from noise."
        paper_note = ("The PCA rank-1 direction at L{layer} is statistically indistinguishable from noise by "
                      "Marchenko-Pastur analysis (ratio = {ratio:.2f}), consistent with "
                      "Makelov et al. (2024) interpretability artifact concerns rather than genuine directional encoding. "
                      "The {rescue}% rescue rate may reflect distributed causal structure captured incidentally "
                      "by the ablation rather than a clean geometric signal.").format(
                          layer=layer_idx, ratio=ratio_median, rescue="47" if layer_idx == 25 else "7.9")

    return {
        "layer": layer_idx,
        "N": N,
        "d": d,
        "gamma": gamma,
        "mp_factor": mp_factor,
        "sigma2_median": sigma2_median,
        "sigma2_mean": sigma2_mean,
        "lambda_plus_median": lambda_plus_median,
        "lambda_plus_mean": lambda_plus_mean,
        "top10": top10,
        "top1": top1,
        "ratio_median": ratio_median,
        "ratio_mean": ratio_mean,
        "interpretation": interpretation,
        "paper_note": paper_note,
        "eigvals_all": eigvals,
    }


def write_layer_report(res: dict, path: Path):
    layer = res["layer"]
    lines = [
        f"# Marchenko-Pastur Analysis — L{layer}",
        "",
        f"**Date:** 2026-04-13",
        f"**Layer:** {layer}",
        f"**N:** {res['N']} pairs",
        f"**d:** {res['d']} dimensions",
        f"**gamma = d/N:** {res['gamma']:.2f}",
        "",
        "## Marchenko-Pastur Parameters",
        "",
        f"| Parameter | Value |",
        f"|-----------|-------|",
        f"| gamma = d/N | {res['gamma']:.2f} |",
        f"| MP factor (1+sqrt(gamma))^2 | {res['mp_factor']:.2f} |",
        f"| sigma^2 (median of bulk eigenvalues) | {res['sigma2_median']:.6f} |",
        f"| sigma^2 (mean of bulk eigenvalues)   | {res['sigma2_mean']:.6f} |",
        f"| lambda_plus (median sigma^2) | {res['lambda_plus_median']:.6f} |",
        f"| lambda_plus (mean sigma^2)   | {res['lambda_plus_mean']:.6f} |",
        "",
        "## Top 10 Empirical Eigenvalues",
        "",
        "| Rank | Eigenvalue | Ratio to lambda_plus (median) |",
        "|------|------------|-------------------------------|",
    ]
    for i, ev in enumerate(res['top10']):
        ratio = ev / res['lambda_plus_median'] if res['lambda_plus_median'] > 0 else float('inf')
        lines.append(f"| {i+1} | {ev:.6f} | {ratio:.2f} |")

    lines += [
        "",
        "## Bulk Eigenvalue Statistics",
        "",
        f"- All {res['N']} positive eigenvalues (nonzero eigenvalues of gram matrix)",
        f"- Min: {min(res['eigvals_all']):.6f}",
        f"- Max (rank-1): {res['top1']:.6f}",
        f"- Median: {res['sigma2_median']:.6f}",
        f"- Mean: {res['sigma2_mean']:.6f}",
        "",
        "## MP Upper Edge Comparison",
        "",
        f"**Top eigenvalue:** {res['top1']:.6f}",
        f"**MP upper edge (lambda_plus, median sigma^2):** {res['lambda_plus_median']:.6f}",
        f"**Ratio top/lambda_plus:** {res['ratio_median']:.2f}",
        f"**MP upper edge (lambda_plus, mean sigma^2):** {res['lambda_plus_mean']:.6f}",
        f"**Ratio top/lambda_plus (mean):** {res['ratio_mean']:.2f}",
        "",
        "## Interpretation",
        "",
        f"**{res['interpretation']}**",
        "",
        "### Paper paragraph note",
        "",
        res['paper_note'],
        "",
        "## Context: BBP Phase Transition",
        "",
        f"At gamma = {res['gamma']:.1f}, the Baik-Ben Arous-Péché (BBP) threshold for PCA to detect a "
        f"single spike above the bulk is approximately sqrt(gamma) = {np.sqrt(res['gamma']):.2f} times the noise "
        f"standard deviation (i.e., spike must exceed ~{np.sqrt(res['gamma']):.2f}*sigma in the spiked covariance model). "
        f"The MP upper edge at lambda_plus = sigma^2 * {res['mp_factor']:.2f} is the boundary of the bulk eigenvalue support. "
        f"The top eigenvalue ratio of {res['ratio_median']:.2f} {'is above' if res['ratio_median'] > 1 else 'is within'} the bulk.",
    ]

    path.write_text("\n".join(lines))
    print(f"Wrote {path}")


def main():
    print("Loading activation cache...")
    cache = torch.load(CACHE_PATH, map_location="cpu")

    results = {}
    for layer in [23, 25]:
        print(f"\nAnalyzing L{layer}...")
        res = mp_analysis(layer, cache)
        results[layer] = res

        ratio = res['ratio_median']
        print(f"  N={res['N']}, d={res['d']}, gamma={res['gamma']:.1f}")
        print(f"  lambda_plus (median sigma^2) = {res['lambda_plus_median']:.6f}")
        print(f"  Top eigenvalue              = {res['top1']:.6f}")
        print(f"  Ratio                       = {ratio:.2f}")
        print(f"  -> {res['interpretation']}")

        path = OUT_DIR / f"marchenko_pastur_L{layer}.md"
        write_layer_report(res, path)

    # Combined summary
    r23 = results[23]
    r25 = results[25]

    def signal_label(ratio):
        if ratio > 3:   return "GENUINE SIGNAL"
        if ratio > 1.5: return "MARGINAL SIGNAL"
        return "WITHIN NOISE BULK"

    summary_lines = [
        "# Marchenko-Pastur Summary",
        "",
        "**Date:** 2026-04-13",
        "",
        "## Results",
        "",
        "| Layer | N | d | gamma | lambda_plus | Top eigenvalue | Ratio | Signal? |",
        "|-------|---|---|-------|-------------|----------------|-------|---------|",
        f"| L23 | {r23['N']} | {r23['d']} | {r23['gamma']:.1f} | {r23['lambda_plus_median']:.4f} | {r23['top1']:.4f} | {r23['ratio_median']:.2f} | {signal_label(r23['ratio_median'])} |",
        f"| L25 | {r25['N']} | {r25['d']} | {r25['gamma']:.1f} | {r25['lambda_plus_median']:.4f} | {r25['top1']:.4f} | {r25['ratio_median']:.2f} | {signal_label(r25['ratio_median'])} |",
        "",
        "## Implications for the Paper",
        "",
        "### L23 (mean-diff was best probe: 37.2% at N=164)",
        r23['paper_note'],
        "",
        "### L25 (PCA rank-1: 47.0% at N=164; rank-3: 57.3%)",
        r25['paper_note'],
        "",
        "## Recall: Ablation Rescue Rates",
        "",
        "| Layer | Probe | N=31 | N=164 | MP status |",
        "|-------|-------|------|-------|-----------|",
        f"| L23 | mean-diff | 51.6% | 37.2% | {signal_label(r23['ratio_median'])} |",
        f"| L23 | PCA rank-1 | 19.4% | 7.9% | {signal_label(r23['ratio_median'])} |",
        f"| L25 | mean-diff | 32.3% | 50.6% | {signal_label(r25['ratio_median'])} |",
        f"| L25 | PCA rank-1 | 64.5% | 47.0% | {signal_label(r25['ratio_median'])} |",
        f"| L25 | PCA rank-3 | 64.5% | 57.3% | {signal_label(r25['ratio_median'])} |",
    ]

    summary_path = OUT_DIR / "mp_summary.md"
    summary_path.write_text("\n".join(summary_lines))
    print(f"\nWrote {summary_path}")


if __name__ == "__main__":
    main()
