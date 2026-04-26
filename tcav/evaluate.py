"""Evaluate TCAV scores: project new activations onto learned CAVs.

For each test sample we compute  score = activation · CAV  (cosine-like
projection in the original hidden space).  A significantly higher score
for concept-positive inputs proves the model internally activates the
"signaling game" circuit when processing those inputs.

Usage (standalone):
    python -m tcav.evaluate \
        --activations-dir ./outputs/activations \
        --probes-dir ./outputs/probes \
        --output-dir ./outputs/eval
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import stats


@dataclass
class LayerEvalResult:
    layer_idx: int
    scores_pos: list[float] = field(default_factory=list)
    scores_neg: list[float] = field(default_factory=list)
    mean_pos: float = 0.0
    mean_neg: float = 0.0
    t_stat: float = 0.0
    p_value: float = 1.0
    significant: bool = False    # p < 0.05

    def to_dict(self) -> dict:
        return {
            "layer_idx": self.layer_idx,
            "mean_score_positive": round(self.mean_pos, 6),
            "mean_score_negative": round(self.mean_neg, 6),
            "score_diff": round(self.mean_pos - self.mean_neg, 6),
            "t_statistic": round(self.t_stat, 4),
            "p_value": round(self.p_value, 6),
            "significant_p005": self.significant,
            "n_positive": len(self.scores_pos),
            "n_negative": len(self.scores_neg),
        }


def compute_tcav_scores(
    activations: np.ndarray,
    cav: np.ndarray,
) -> np.ndarray:
    """Dot-product projection of each activation onto the CAV.

    Parameters
    ----------
    activations : (N, D)
    cav         : (D,)   unit-norm concept activation vector

    Returns
    -------
    scores : (N,)
    """
    return activations @ cav


def evaluate_layer(
    test_acts: np.ndarray,
    labels: np.ndarray,
    cav: np.ndarray,
    layer_idx: int,
) -> LayerEvalResult:
    scores = compute_tcav_scores(test_acts, cav)
    pos_mask = labels == 1
    neg_mask = labels == 0

    s_pos = scores[pos_mask].tolist()
    s_neg = scores[neg_mask].tolist()

    if len(s_pos) >= 2 and len(s_neg) >= 2:
        t, p = stats.ttest_ind(s_pos, s_neg, equal_var=False)
    else:
        t, p = 0.0, 1.0

    return LayerEvalResult(
        layer_idx=layer_idx,
        scores_pos=s_pos,
        scores_neg=s_neg,
        mean_pos=float(np.mean(s_pos)) if s_pos else 0.0,
        mean_neg=float(np.mean(s_neg)) if s_neg else 0.0,
        t_stat=float(t),
        p_value=float(p),
        significant=float(p) < 0.05,
    )


def evaluate_all_layers(
    test_dir: str | Path,
    probes_dir: str | Path,
) -> dict[int, LayerEvalResult]:
    from tcav.extract import ActivationExtractor

    test_dir = Path(test_dir)
    probes_dir = Path(probes_dir)

    test_acts = ActivationExtractor.load(test_dir)
    labels = np.load(test_dir / "labels.npy")

    results: dict[int, LayerEvalResult] = {}
    for idx in sorted(test_acts):
        cav_file = probes_dir / f"cav_layer_{idx}.npy"
        if not cav_file.exists():
            print(f"[eval] No CAV for layer {idx}, skipping.")
            continue
        cav = np.load(cav_file)
        res = evaluate_layer(test_acts[idx], labels, cav, idx)
        results[idx] = res
        sig_marker = " ***" if res.significant else ""
        print(f"[eval] Layer {idx:>3d}:  "
              f"pos={res.mean_pos:+.4f}  neg={res.mean_neg:+.4f}  "
              f"Δ={res.mean_pos - res.mean_neg:+.4f}  "
              f"p={res.p_value:.4f}{sig_marker}")

    return results


def save_results(results: dict[int, LayerEvalResult], output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = [r.to_dict() for _, r in sorted(results.items())]
    (output_dir / "eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8",
    )

    for idx, r in results.items():
        np.savez(
            output_dir / f"scores_layer_{idx}.npz",
            scores_pos=np.array(r.scores_pos, dtype=np.float32),
            scores_neg=np.array(r.scores_neg, dtype=np.float32),
        )

    print(f"[eval] Results saved → {output_dir}")


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="TCAV evaluation.")
    parser.add_argument("--activations-dir", default="./outputs/activations")
    parser.add_argument("--probes-dir", default="./outputs/probes")
    parser.add_argument("--output-dir", default="./outputs/eval")
    args = parser.parse_args()

    results = evaluate_all_layers(
        test_dir=Path(args.activations_dir) / "test",
        probes_dir=args.probes_dir,
    )
    save_results(results, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
