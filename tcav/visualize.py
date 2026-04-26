"""Visualize TCAV experiment results.

Generates:
1. Probe accuracy per layer  (bar chart)
2. TCAV score distributions   (box plot)
3. t-SNE / PCA scatter         (2-D projection of activations)

Usage (standalone):
    python -m tcav.visualize \
        --activations-dir ./outputs/activations \
        --probes-dir ./outputs/probes \
        --eval-dir ./outputs/eval \
        --output-dir ./outputs/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.sans-serif": ["SimHei", "DejaVu Sans", "Arial"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
})


def plot_probe_accuracy(probes_dir: str | Path, output_dir: str | Path) -> None:
    """Bar chart: cross-validated probe accuracy for each layer."""
    probes_dir = Path(probes_dir)
    summary = json.loads((probes_dir / "summary.json").read_text("utf-8"))

    layers = [d["layer_idx"] for d in summary]
    means = [d["accuracy_mean"] for d in summary]
    stds = [d["accuracy_std"] for d in summary]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(len(layers)), means, yerr=stds, capsize=4,
                  color="#4C72B0", edgecolor="white", alpha=0.85)

    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels([f"L{l}" for l in layers])
    ax.set_xlabel("Transformer Layer")
    ax.set_ylabel("5-Fold CV Accuracy")
    ax.set_title("Probe Accuracy per Layer — 'Signaling Game' Concept")
    ax.axhline(0.5, ls="--", color="grey", alpha=0.6, label="chance level")
    ax.set_ylim(0.3, 1.05)
    ax.legend()

    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{m:.2f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    out = Path(output_dir) / "probe_accuracy.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"[viz] Saved {out}")


def plot_tcav_scores(eval_dir: str | Path, output_dir: str | Path) -> None:
    """Box plot: TCAV score distributions (positive vs negative) per layer."""
    eval_dir = Path(eval_dir)
    summary = json.loads((eval_dir / "eval_summary.json").read_text("utf-8"))

    layers = [d["layer_idx"] for d in summary]
    fig, ax = plt.subplots(figsize=(12, 5))

    positions_pos = []
    positions_neg = []
    data_pos = []
    data_neg = []

    for i, d in enumerate(summary):
        npz = np.load(eval_dir / f"scores_layer_{d['layer_idx']}.npz")
        data_pos.append(npz["scores_pos"])
        data_neg.append(npz["scores_neg"])
        positions_pos.append(i * 3)
        positions_neg.append(i * 3 + 1)

    bp_pos = ax.boxplot(data_pos, positions=positions_pos, widths=0.8,
                        patch_artist=True, showmeans=True)
    bp_neg = ax.boxplot(data_neg, positions=positions_neg, widths=0.8,
                        patch_artist=True, showmeans=True)

    for box in bp_pos["boxes"]:
        box.set_facecolor("#E07B54")
        box.set_alpha(0.8)
    for box in bp_neg["boxes"]:
        box.set_facecolor("#4C72B0")
        box.set_alpha(0.8)

    for i, d in enumerate(summary):
        if d["significant_p005"]:
            y_max = max(
                max(data_pos[i]) if len(data_pos[i]) else 0,
                max(data_neg[i]) if len(data_neg[i]) else 0,
            )
            ax.text(i * 3 + 0.5, y_max + 0.02, "★",
                    ha="center", fontsize=14, color="red")

    tick_positions = [i * 3 + 0.5 for i in range(len(layers))]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([f"L{l}" for l in layers])
    ax.set_xlabel("Transformer Layer")
    ax.set_ylabel("TCAV Score (activation · CAV)")
    ax.set_title("TCAV Score Distributions — Positive (orange) vs Negative (blue)")
    ax.legend([bp_pos["boxes"][0], bp_neg["boxes"][0]],
              ["Signaling Game (+)", "Non-signaling (−)"], loc="upper left")

    fig.tight_layout()
    out = Path(output_dir) / "tcav_scores.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"[viz] Saved {out}")


def plot_tsne(
    activations_dir: str | Path,
    output_dir: str | Path,
    layer_idx: int | None = None,
) -> None:
    """2-D t-SNE visualisation of training activations (pos vs neg)."""
    from sklearn.manifold import TSNE

    activations_dir = Path(activations_dir)
    from tcav.extract import ActivationExtractor
    pos_acts = ActivationExtractor.load(activations_dir / "positive")
    neg_acts = ActivationExtractor.load(activations_dir / "negative")

    common = sorted(set(pos_acts) & set(neg_acts))
    if not common:
        print("[viz] No common layers found for t-SNE; skipping.")
        return

    if layer_idx is not None and layer_idx in common:
        target_layers = [layer_idx]
    else:
        target_layers = [common[len(common) // 2]]

    for idx in target_layers:
        X = np.concatenate([pos_acts[idx], neg_acts[idx]], axis=0).astype(np.float32)
        y = np.array(
            [1] * len(pos_acts[idx]) + [0] * len(neg_acts[idx]),
            dtype=np.int32,
        )

        perplexity = min(30, len(X) - 1)
        tsne = TSNE(n_components=2, perplexity=perplexity,
                     random_state=42, init="pca", learning_rate="auto")
        X_2d = tsne.fit_transform(X)

        fig, ax = plt.subplots(figsize=(8, 7))
        for label, name, colour, marker in [
            (1, "Signaling Game (+)", "#E07B54", "o"),
            (0, "Non-signaling (−)", "#4C72B0", "s"),
        ]:
            mask = y == label
            ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                       c=colour, marker=marker, s=60, alpha=0.75,
                       edgecolors="white", linewidths=0.5, label=name)

        ax.set_title(f"t-SNE of Layer {idx} Activations")
        ax.legend()
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")

        fig.tight_layout()
        out = Path(output_dir) / f"tsne_layer_{idx}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out)
        plt.close(fig)
        print(f"[viz] Saved {out}")


def plot_layer_heatmap(
    activations_dir: str | Path,
    probes_dir: str | Path,
    output_dir: str | Path,
) -> None:
    """Heatmap: mean CAV projection of every training sample across layers."""
    from tcav.extract import ActivationExtractor

    activations_dir = Path(activations_dir)
    probes_dir = Path(probes_dir)
    pos_acts = ActivationExtractor.load(activations_dir / "positive")
    neg_acts = ActivationExtractor.load(activations_dir / "negative")
    common = sorted(set(pos_acts) & set(neg_acts))

    all_scores = []
    layer_labels = []
    for idx in common:
        cav_path = probes_dir / f"cav_layer_{idx}.npy"
        if not cav_path.exists():
            continue
        cav = np.load(cav_path)
        X = np.concatenate([pos_acts[idx], neg_acts[idx]], axis=0)
        scores = X @ cav
        all_scores.append(scores)
        layer_labels.append(f"L{idx}")

    if not all_scores:
        return

    n_pos = len(pos_acts[common[0]])
    mat = np.array(all_scores)  # (n_layers, n_samples)

    fig, ax = plt.subplots(figsize=(14, 5))
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r",
                   vmin=-np.abs(mat).max(), vmax=np.abs(mat).max())
    ax.set_yticks(range(len(layer_labels)))
    ax.set_yticklabels(layer_labels)
    ax.axvline(n_pos - 0.5, color="black", ls="--", lw=1.5)
    ax.set_xlabel("Samples  (left: positive | right: negative)")
    ax.set_ylabel("Layer")
    ax.set_title("CAV Projection Heatmap across Layers and Samples")
    fig.colorbar(im, ax=ax, label="Activation · CAV")
    fig.tight_layout()

    out = Path(output_dir) / "cav_heatmap.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"[viz] Saved {out}")


def generate_all(
    activations_dir: str | Path,
    probes_dir: str | Path,
    eval_dir: str | Path,
    output_dir: str | Path,
    tsne_layer: int | None = None,
) -> None:
    """Generate all plots."""
    plot_probe_accuracy(probes_dir, output_dir)
    plot_tcav_scores(eval_dir, output_dir)
    plot_tsne(activations_dir, output_dir, layer_idx=tsne_layer)
    plot_layer_heatmap(activations_dir, probes_dir, output_dir)


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize TCAV results.")
    parser.add_argument("--activations-dir", default="./outputs/activations")
    parser.add_argument("--probes-dir", default="./outputs/probes")
    parser.add_argument("--eval-dir", default="./outputs/eval")
    parser.add_argument("--output-dir", default="./outputs/figures")
    parser.add_argument("--tsne-layer", type=int, default=None,
                        help="Layer index for t-SNE (default: middle layer)")
    args = parser.parse_args()

    generate_all(
        activations_dir=args.activations_dir,
        probes_dir=args.probes_dir,
        eval_dir=args.eval_dir,
        output_dir=args.output_dir,
        tsne_layer=args.tsne_layer,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
