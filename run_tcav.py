#!/usr/bin/env python3
"""
TCAV Pipeline — Signaling Game concept probing on Gemma-4-31B-IT
=================================================================

Full pipeline:
    1. Extract activations  (positive / negative / test)
    2. Train linear probes  (per-layer cross-validated logistic regression)
    3. Extract CAVs          (concept activation vectors)
    4. Evaluate TCAV scores  (project test activations onto CAVs)
    5. Visualize results     (accuracy curve, box plots, t-SNE, heatmap)

Usage
-----
    # Run full pipeline from scratch
    python run_tcav.py --model-path ./gemma-4-31b-it

    # Probe all decoder layers
    python run_tcav.py --all-layers

    # Skip extraction (reuse cached activations)
    python run_tcav.py --skip-extract

    # Only run visualisation (everything else already computed)
    python run_tcav.py --only-viz
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


def check_gpu() -> None:
    """Warn if GPU memory might be insufficient."""
    if not torch.cuda.is_available():
        print("[WARN] No CUDA GPU detected. Extraction will be extremely slow.")
        return
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        total_memory = getattr(props, "total_memory", None)
        if total_memory is None:
            total_memory = getattr(props, "total_mem", 0)
        total = total_memory / 1024**3
        used = torch.cuda.memory_allocated(i) / 1024**3
        reserved = torch.cuda.memory_reserved(i) / 1024**3
        print(f"[INFO] GPU {i}: {total:.1f} GB total, "
              f"{used:.1f} GB allocated, {reserved:.1f} GB reserved")


def step_extract(args: argparse.Namespace) -> None:
    """Step 1: extract activations."""
    from tcav.dataset import load_dataset_for_pipeline
    from tcav.extract import ActivationExtractor

    ds, test, dataset_source = load_dataset_for_pipeline(args.dataset)
    if not test:
        raise ValueError(
            "Dataset has no test split. Add a non-empty 'test' array in dataset JSON."
        )
    print(f"[pipeline] Using dataset: {dataset_source}")

    extractor = ActivationExtractor(
        model_path=args.model_path,
        target_layers=args.layers,
        all_layers=args.all_layers,
        pooling=args.pooling,
        device_map=args.device_map,
        torch_dtype=args.torch_dtype,
    )
    extractor.load_model()

    act_dir = Path(args.output_dir) / "activations"

    print(f"\n{'='*60}")
    print(f" Extracting positive examples  ({len(ds.positive)} texts)")
    print(f"{'='*60}")
    pos = extractor.extract(ds.positive)
    ActivationExtractor.save(pos, act_dir / "positive")

    print(f"\n{'='*60}")
    print(f" Extracting negative examples  ({len(ds.negative)} texts)")
    print(f"{'='*60}")
    neg = extractor.extract(ds.negative)
    ActivationExtractor.save(neg, act_dir / "negative")

    test_texts = [s.text for s in test]
    print(f"\n{'='*60}")
    print(f" Extracting test examples  ({len(test_texts)} texts)")
    print(f"{'='*60}")
    tst = extractor.extract(test_texts)
    ActivationExtractor.save(tst, act_dir / "test")

    labels = np.array([s.label for s in test], dtype=np.int32)
    np.save(act_dir / "test" / "labels.npy", labels)

    del extractor.model, extractor.processor
    del pos, neg, tst
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n[pipeline] Extraction complete. Model unloaded to free memory.\n")


def step_train(args: argparse.Namespace) -> dict:
    """Step 2-3: train probes and extract CAVs."""
    from tcav.probe import train_all_layers, save_results

    act_dir = Path(args.output_dir) / "activations"
    probes_dir = Path(args.output_dir) / "probes"

    print(f"\n{'='*60}")
    print(f" Training linear probes & extracting CAVs")
    print(f"{'='*60}")
    results = train_all_layers(
        pos_dir=act_dir / "positive",
        neg_dir=act_dir / "negative",
        n_folds=args.n_folds,
        C=args.C,
    )
    save_results(results, probes_dir)

    print("\n[pipeline] Probe summary:")
    for idx, res in sorted(results.items()):
        marker = " ✓" if res.accuracy_mean > 0.65 else ""
        print(f"  Layer {idx:>3d}:  "
              f"accuracy = {res.accuracy_mean:.3f} ± {res.accuracy_std:.3f}{marker}")

    return {idx: res.to_dict() for idx, res in results.items()}


def step_evaluate(args: argparse.Namespace) -> dict:
    """Step 4: TCAV evaluation."""
    from tcav.evaluate import evaluate_all_layers, save_results

    act_dir = Path(args.output_dir) / "activations"
    probes_dir = Path(args.output_dir) / "probes"
    eval_dir = Path(args.output_dir) / "eval"

    print(f"\n{'='*60}")
    print(f" Evaluating TCAV scores on test set")
    print(f"{'='*60}")
    results = evaluate_all_layers(
        test_dir=act_dir / "test",
        probes_dir=probes_dir,
    )
    save_results(results, eval_dir)

    print("\n[pipeline] Evaluation summary:")
    for idx, res in sorted(results.items()):
        sig = "  *** SIGNIFICANT" if res.significant else ""
        print(f"  Layer {idx:>3d}:  "
              f"Δscore = {res.mean_pos - res.mean_neg:+.4f}  "
              f"(p = {res.p_value:.4f}){sig}")

    return {idx: res.to_dict() for idx, res in results.items()}


def step_visualize(args: argparse.Namespace) -> None:
    """Step 5: generate all plots."""
    from tcav.visualize import generate_all

    base = Path(args.output_dir)
    fig_dir = base / "figures"

    print(f"\n{'='*60}")
    print(f" Generating visualizations")
    print(f"{'='*60}")
    generate_all(
        activations_dir=base / "activations",
        probes_dir=base / "probes",
        eval_dir=base / "eval",
        output_dir=fig_dir,
    )
    print(f"[pipeline] All figures saved to {fig_dir}")


def print_final_report(output_dir: str | Path) -> None:
    """Print a summary of all generated artefacts."""
    output_dir = Path(output_dir)
    print(f"\n{'='*60}")
    print(f" TCAV Pipeline Complete")
    print(f"{'='*60}")
    print(f"\n Generated artefacts:")
    for p in sorted(output_dir.rglob("*")):
        if p.is_file():
            size = p.stat().st_size
            if size > 1024 * 1024:
                sz = f"{size / 1024 / 1024:.1f} MB"
            elif size > 1024:
                sz = f"{size / 1024:.1f} KB"
            else:
                sz = f"{size} B"
            print(f"   {p.relative_to(output_dir)}  ({sz})")

    probes_summary = output_dir / "probes" / "summary.json"
    if probes_summary.exists():
        data = json.loads(probes_summary.read_text("utf-8"))
        best = max(data, key=lambda d: d["accuracy_mean"])
        print(f"\n Best probing layer: Layer {best['layer_idx']}  "
              f"(accuracy = {best['accuracy_mean']:.3f})")

    eval_summary = output_dir / "eval" / "eval_summary.json"
    if eval_summary.exists():
        data = json.loads(eval_summary.read_text("utf-8"))
        sig_layers = [d for d in data if d["significant_p005"]]
        if sig_layers:
            print(f" Significant TCAV layers (p < 0.05): "
                  f"{[d['layer_idx'] for d in sig_layers]}")
        else:
            print(" No layer reached p < 0.05 significance on the test set.")
            print(" (This may improve with more test samples.)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TCAV pipeline for signaling-game concept probing.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model-path", default="./gemma-4-31b-it",
                        help="Path to local Gemma model directory")
    parser.add_argument("--output-dir", default="./outputs",
                        help="Root directory for all outputs (default: ./outputs)")
    parser.add_argument(
        "--dataset",
        default="./data/signaling_game_dataset.json",
        help=(
            "Dataset JSON path. If file doesn't exist, a default dataset JSON "
            "will be created automatically."
        ),
    )
    layer_mode = parser.add_mutually_exclusive_group()
    layer_mode.add_argument(
        "--layers",
        nargs="*",
        type=int,
        default=None,
        help="Layer indices to probe (default: 5 15 25 30 35 40 45 50 55)",
    )
    layer_mode.add_argument(
        "--all-layers",
        action="store_true",
        help="Probe all decoder layers",
    )
    parser.add_argument("--pooling", default="last_token",
                        choices=["last_token", "mean"])
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--C", type=float, default=1.0,
                        help="Regularisation for logistic regression")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--torch-dtype", default="auto",
                        choices=["auto", "float16", "bfloat16", "float32"])

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--skip-extract", action="store_true",
                      help="Skip activation extraction (reuse cached files)")
    mode.add_argument("--only-viz", action="store_true",
                      help="Only regenerate visualizations")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.time()

    print("=" * 60)
    print(" TCAV Pipeline for Concept Probing")
    print(" Model: Gemma-4-31B-IT")
    print(f" Output: {Path(args.output_dir).resolve()}")
    if args.all_layers:
        print(" Layers: all decoder layers")
    elif args.layers:
        print(f" Layers: {args.layers}")
    else:
        print(" Layers: default subset [5, 15, 25, 30, 35, 40, 45, 50, 55]")
    print("=" * 60)

    check_gpu()

    if args.only_viz:
        step_visualize(args)
        print_final_report(args.output_dir)
        return 0

    if not args.skip_extract:
        step_extract(args)

    step_train(args)
    step_evaluate(args)
    step_visualize(args)
    print_final_report(args.output_dir)

    elapsed = time.time() - t0
    print(f"\n Total wall time: {elapsed / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
