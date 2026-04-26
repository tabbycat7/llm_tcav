"""Train linear probes on activation vectors and extract CAVs.

A CAV (Concept Activation Vector) is the normal to the decision boundary
of a linear classifier trained to distinguish activations produced by
concept-positive inputs from concept-negative inputs.

Usage (standalone):
    python -m tcav.probe --activations-dir ./outputs/activations --output-dir ./outputs/probes
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


@dataclass
class ProbeResult:
    layer_idx: int
    accuracy_mean: float
    accuracy_std: float
    fold_accuracies: list[float] = field(default_factory=list)
    cav: np.ndarray | None = None          # (hidden_dim,)
    intercept: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("cav")
        return d


def train_probe(
    pos_acts: np.ndarray,
    neg_acts: np.ndarray,
    n_folds: int = 5,
    C: float = 1.0,
    max_iter: int = 2000,
    random_state: int = 42,
) -> ProbeResult:
    """Train a logistic-regression probe on one layer's activations.

    Parameters
    ----------
    pos_acts : (n_pos, D)  positive-concept activations
    neg_acts : (n_neg, D)  negative-concept activations

    Returns
    -------
    ProbeResult with cross-validated accuracy and the final CAV.
    """
    X = np.concatenate([pos_acts, neg_acts], axis=0)
    y = np.concatenate([
        np.ones(len(pos_acts), dtype=np.int32),
        np.zeros(len(neg_acts), dtype=np.int32),
    ])

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    fold_accs: list[float] = []

    for train_idx, val_idx in skf.split(X, y):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_idx])
        X_val = scaler.transform(X[val_idx])

        clf = LogisticRegression(
            C=C, max_iter=max_iter, solver="lbfgs", random_state=random_state,
        )
        clf.fit(X_tr, y[train_idx])
        fold_accs.append(clf.score(X_val, y[val_idx]))

    scaler_full = StandardScaler()
    X_scaled = scaler_full.fit_transform(X)
    clf_full = LogisticRegression(
        C=C, max_iter=max_iter, solver="lbfgs", random_state=random_state,
    )
    clf_full.fit(X_scaled, y)

    raw_cav = clf_full.coef_[0]                         # (D,)
    cav_in_original_space = raw_cav / scaler_full.scale_ # undo StandardScaler
    cav_norm = np.linalg.norm(cav_in_original_space)
    cav_unit = cav_in_original_space / (cav_norm + 1e-12)

    return ProbeResult(
        layer_idx=-1,   # caller fills this in
        accuracy_mean=float(np.mean(fold_accs)),
        accuracy_std=float(np.std(fold_accs)),
        fold_accuracies=fold_accs,
        cav=cav_unit.astype(np.float32),
        intercept=float(clf_full.intercept_[0]),
    )


def train_all_layers(
    pos_dir: str | Path,
    neg_dir: str | Path,
    layers: list[int] | None = None,
    **probe_kwargs,
) -> dict[int, ProbeResult]:
    """Train probes for every available layer."""
    from tcav.extract import ActivationExtractor

    pos_acts = ActivationExtractor.load(pos_dir, layers)
    neg_acts = ActivationExtractor.load(neg_dir, layers)

    common_layers = sorted(set(pos_acts) & set(neg_acts))
    if not common_layers:
        raise RuntimeError("No matching layer files found in positive / negative dirs.")

    results: dict[int, ProbeResult] = {}
    for idx in common_layers:
        print(f"[probe] Training probe for layer {idx}  "
              f"(pos={len(pos_acts[idx])}, neg={len(neg_acts[idx])}) ...")
        res = train_probe(pos_acts[idx], neg_acts[idx], **probe_kwargs)
        res.layer_idx = idx
        results[idx] = res
        print(f"        accuracy = {res.accuracy_mean:.3f} ± {res.accuracy_std:.3f}")

    return results


def save_results(
    results: dict[int, ProbeResult],
    output_dir: str | Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for idx, res in sorted(results.items()):
        np.save(output_dir / f"cav_layer_{idx}.npy", res.cav)
        summary.append(res.to_dict())

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    print(f"[probe] Saved CAVs and summary → {output_dir}")


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Train linear probes & extract CAVs.")
    parser.add_argument("--activations-dir", default="./outputs/activations")
    parser.add_argument("--output-dir", default="./outputs/probes")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--C", type=float, default=1.0)
    args = parser.parse_args()

    act_dir = Path(args.activations_dir)
    results = train_all_layers(
        pos_dir=act_dir / "positive",
        neg_dir=act_dir / "negative",
        n_folds=args.n_folds,
        C=args.C,
    )
    save_results(results, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
