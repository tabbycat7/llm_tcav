#!/usr/bin/env python3
"""Evaluate TCAV projections on a custom JSON dataset.

Expected JSON schema:
{
  "positive": [{"id": "...", "question": "..."}],
  "negative": [{"id": "...", "question": "..."}]
}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoProcessor


def find_decoder_layers(model: torch.nn.Module) -> Any:
    accessors = [
        lambda m: m.model.language_model.layers,
        lambda m: m.language_model.layers,
        lambda m: m.model.layers,
        lambda m: m.model.decoder.layers,
        lambda m: m.transformer.h,
    ]
    for fn in accessors:
        try:
            layers = fn(model)
            if hasattr(layers, "__len__") and len(layers) > 0:
                return layers
        except AttributeError:
            continue
    raise RuntimeError("Cannot locate decoder layers in model.")


def build_prompt(processor: Any, text: str) -> str:
    messages = [{"role": "user", "content": text}]
    try:
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        return text


def extract_last_token_acts(
    texts: list[str],
    processor: Any,
    model: Any,
    target_layers: list[int],
) -> dict[int, np.ndarray]:
    layers = find_decoder_layers(model)
    captured: dict[int, torch.Tensor] = {}
    hooks = []

    for idx in target_layers:
        def make_hook(i: int):
            def hook_fn(_m: Any, _i: Any, output: Any) -> None:
                h = output[0] if isinstance(output, tuple) else output
                captured[i] = h.detach().cpu()
            return hook_fn
        hooks.append(layers[idx].register_forward_hook(make_hook(idx)))

    acts: dict[int, list[np.ndarray]] = {idx: [] for idx in target_layers}
    try:
        for text in texts:
            prompt = build_prompt(processor, text)
            inputs = processor(text=prompt, return_tensors="pt")
            seq_len = inputs["input_ids"].shape[-1]
            device = getattr(model, "device", None)
            if device is not None:
                inputs = {
                    k: v.to(device) if hasattr(v, "to") else v
                    for k, v in inputs.items()
                }
            with torch.no_grad():
                model(**inputs)

            for idx in target_layers:
                vec = captured[idx][0, seq_len - 1, :].float().numpy()
                acts[idx].append(vec)
            captured.clear()
    finally:
        for h in hooks:
            h.remove()

    return {idx: np.stack(v).astype(np.float32) for idx, v in acts.items()}


def summarize_scores(pos_scores: np.ndarray, neg_scores: np.ndarray) -> dict[str, float]:
    pos_mean = float(np.mean(pos_scores))
    neg_mean = float(np.mean(neg_scores))
    denom = pos_mean - neg_mean
    return {
        "mean_positive": pos_mean,
        "mean_negative": neg_mean,
        "delta": denom,
        "frac_pos_above_neg_mean": float(np.mean(pos_scores > neg_mean)),
        "frac_neg_below_pos_mean": float(np.mean(neg_scores < pos_mean)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate custom dataset with existing CAVs.")
    parser.add_argument("--model-path", default="./gemma-4-31b-it")
    parser.add_argument("--custom-set", default="./data/romantic_control_set.json")
    parser.add_argument("--outputs-dir", default="./outputs")
    parser.add_argument("--layers", nargs="*", type=int, default=[5, 15, 25, 30, 35, 40, 45, 50, 55])
    parser.add_argument("--save-json", default="./outputs/custom_eval_romantic.json")
    args = parser.parse_args()

    custom_path = Path(args.custom_set)
    outputs_dir = Path(args.outputs_dir)
    probes_dir = outputs_dir / "probes"

    data = json.loads(custom_path.read_text(encoding="utf-8"))
    positive = [item["question"] for item in data["positive"]]
    negative = [item["question"] for item in data["negative"]]

    print(f"[custom-eval] Loaded {len(positive)} positive and {len(negative)} negative samples.")
    print("[custom-eval] Loading model...")
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        device_map="auto",
        torch_dtype="auto",
    )
    model.eval()

    print("[custom-eval] Extracting activations for positive samples...")
    pos_acts = extract_last_token_acts(positive, processor, model, args.layers)
    print("[custom-eval] Extracting activations for negative samples...")
    neg_acts = extract_last_token_acts(negative, processor, model, args.layers)

    results: dict[str, dict[str, float]] = {}
    print("\nlayer\tmean_pos\tmean_neg\tdelta\tfrac_pos>neg_mean")
    for layer in args.layers:
        cav_path = probes_dir / f"cav_layer_{layer}.npy"
        if not cav_path.exists():
            print(f"[WARN] Missing CAV file for layer {layer}, skipping.")
            continue
        cav = np.load(cav_path)
        pos_scores = pos_acts[layer] @ cav
        neg_scores = neg_acts[layer] @ cav
        metrics = summarize_scores(pos_scores, neg_scores)
        results[str(layer)] = metrics
        print(
            f"{layer}\t{metrics['mean_positive']:+.6f}\t{metrics['mean_negative']:+.6f}\t"
            f"{metrics['delta']:+.6f}\t{metrics['frac_pos_above_neg_mean']:.3f}"
        )

    out_path = Path(args.save_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "custom_set": str(custom_path),
                "n_positive": len(positive),
                "n_negative": len(negative),
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[custom-eval] Saved summary to {out_path}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
