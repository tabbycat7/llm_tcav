"""Extract intermediate-layer activations from a Gemma model via forward hooks.

Usage (standalone):
    python -m tcav.extract --model-path ./gemma-4-31b-it --output-dir ./outputs/activations
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm


def _resolve_dtype(name: str) -> Any:
    return {"auto": "auto", "float16": torch.float16,
            "bfloat16": torch.bfloat16, "float32": torch.float32}[name]


def find_decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    """Locate the decoder layer list regardless of wrapper depth."""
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
    children = [(n, type(m).__name__) for n, m in model.named_children()]
    raise RuntimeError(
        f"Cannot locate decoder layers. Top-level children: {children}"
    )


class ActivationExtractor:
    """Extracts per-layer hidden-state vectors from a HuggingFace model."""

    def __init__(
        self,
        model_path: str | Path,
        target_layers: list[int] | None = None,
        all_layers: bool = False,
        pooling: str = "last_token",
        device_map: str = "auto",
        torch_dtype: str = "auto",
    ) -> None:
        self.model_path = Path(model_path).resolve()
        if target_layers is None:
            self.target_layers = [5, 15, 25, 30, 35, 40, 45, 50, 55]
        else:
            self.target_layers = list(target_layers)
        self.all_layers = all_layers
        self.pooling = pooling
        self.device_map = device_map
        self.torch_dtype = torch_dtype

        self.model: Any = None
        self.processor: Any = None
        self._layers: torch.nn.ModuleList | None = None
        self._hooks: list[torch.utils.hooks.RemovableHook] = []
        self._captured: dict[int, torch.Tensor] = {}

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------
    def load_model(self) -> None:
        from transformers import AutoModelForCausalLM, AutoProcessor

        print(f"[extract] Loading processor from {self.model_path} ...")
        self.processor = AutoProcessor.from_pretrained(
            str(self.model_path), local_files_only=True,
        )

        print(f"[extract] Loading model  (device_map={self.device_map}, "
              f"dtype={self.torch_dtype}) ...")
        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.model_path),
            local_files_only=True,
            device_map=self.device_map,
            torch_dtype=_resolve_dtype(self.torch_dtype),
        )
        self.model.eval()

        self._layers = find_decoder_layers(self.model)
        n_layers = len(self._layers)
        if self.all_layers:
            self.target_layers = list(range(n_layers))
        else:
            self.target_layers = [i for i in self.target_layers if 0 <= i < n_layers]
        print(f"[extract] {n_layers} decoder layers found; "
              f"will hook layers {self.target_layers}")

    # ------------------------------------------------------------------
    # Hook management
    # ------------------------------------------------------------------
    def _make_hook(self, layer_idx: int):
        def hook_fn(_module: Any, _input: Any, output: Any) -> None:
            h = output[0] if isinstance(output, tuple) else output
            self._captured[layer_idx] = h.detach().cpu()
        return hook_fn

    def _register_hooks(self) -> None:
        self._remove_hooks()
        for idx in self.target_layers:
            handle = self._layers[idx].register_forward_hook(self._make_hook(idx))
            self._hooks.append(handle)

    def _remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._captured.clear()

    # ------------------------------------------------------------------
    # Prompt formatting
    # ------------------------------------------------------------------
    def _format_prompt(self, text: str) -> str:
        messages = [{"role": "user", "content": text}]
        try:
            return self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
        except Exception:
            return text

    # ------------------------------------------------------------------
    # Pooling
    # ------------------------------------------------------------------
    def _pool(self, hidden: torch.Tensor, seq_len: int) -> np.ndarray:
        """Reduce (1, seq_len, D) → (D,) numpy vector."""
        if self.pooling == "last_token":
            vec = hidden[0, seq_len - 1, :]
        elif self.pooling == "mean":
            vec = hidden[0, :seq_len, :].float().mean(dim=0)
        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling}")
        return vec.float().numpy()

    # ------------------------------------------------------------------
    # Main extraction loop
    # ------------------------------------------------------------------
    @torch.no_grad()
    def extract(self, texts: list[str]) -> dict[int, np.ndarray]:
        """Run forward passes and collect activations.

        Returns
        -------
        dict  layer_idx → np.ndarray of shape (len(texts), hidden_dim)
        """
        if self.model is None:
            raise RuntimeError("Call load_model() first.")

        self._register_hooks()
        accum: dict[int, list[np.ndarray]] = {i: [] for i in self.target_layers}

        try:
            for text in tqdm(texts, desc="Extracting activations"):
                prompt = self._format_prompt(text)
                inputs = self.processor(text=prompt, return_tensors="pt")
                seq_len = inputs["input_ids"].shape[-1]

                device = getattr(self.model, "device", None)
                if device is not None:
                    inputs = {
                        k: v.to(device) if hasattr(v, "to") else v
                        for k, v in inputs.items()
                    }

                self.model(**inputs)

                for idx in self.target_layers:
                    accum[idx].append(self._pool(self._captured[idx], seq_len))

                self._captured.clear()
        finally:
            self._remove_hooks()

        return {idx: np.stack(vecs).astype(np.float32) for idx, vecs in accum.items()}

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------
    @staticmethod
    def save(activations: dict[int, np.ndarray], path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        for idx, arr in activations.items():
            np.save(path / f"layer_{idx}.npy", arr)
        print(f"[extract] Saved activations for {len(activations)} layers → {path}")

    @staticmethod
    def load(path: str | Path, layers: list[int] | None = None) -> dict[int, np.ndarray]:
        path = Path(path)
        result: dict[int, np.ndarray] = {}
        for f in sorted(path.glob("layer_*.npy")):
            idx = int(f.stem.split("_")[1])
            if layers is None or idx in layers:
                result[idx] = np.load(f)
        return result


# ------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Extract activations for TCAV.")
    parser.add_argument("--model-path", default="./gemma-4-31b-it")
    parser.add_argument("--output-dir", default="./outputs/activations")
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
    parser.add_argument("--pooling", default="last_token", choices=["last_token", "mean"])
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--torch-dtype", default="auto",
                        choices=["auto", "float16", "bfloat16", "float32"])
    args = parser.parse_args()

    from tcav.dataset import get_signaling_game_dataset, get_test_dataset

    ds = get_signaling_game_dataset()
    test = get_test_dataset()

    extractor = ActivationExtractor(
        model_path=args.model_path,
        target_layers=args.layers,
        all_layers=args.all_layers,
        pooling=args.pooling,
        device_map=args.device_map,
        torch_dtype=args.torch_dtype,
    )
    extractor.load_model()

    print(f"\n[extract] Processing {len(ds.positive)} positive examples ...")
    pos_acts = extractor.extract(ds.positive)
    ActivationExtractor.save(pos_acts, Path(args.output_dir) / "positive")

    print(f"\n[extract] Processing {len(ds.negative)} negative examples ...")
    neg_acts = extractor.extract(ds.negative)
    ActivationExtractor.save(neg_acts, Path(args.output_dir) / "negative")

    test_texts = [s.text for s in test]
    print(f"\n[extract] Processing {len(test_texts)} test examples ...")
    test_acts = extractor.extract(test_texts)
    ActivationExtractor.save(test_acts, Path(args.output_dir) / "test")

    labels = np.array([s.label for s in test], dtype=np.int32)
    np.save(Path(args.output_dir) / "test" / "labels.npy", labels)

    del extractor.model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[extract] Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
