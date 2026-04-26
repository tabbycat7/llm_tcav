#!/usr/bin/env python3
"""Interactive offline multi-turn chat for local Gemma models."""

from __future__ import annotations

import argparse
import json
import sys
from threading import Thread
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoProcessor, TextIteratorStreamer


EXIT_COMMANDS = {"/exit", "/quit", "/q"}
DEFAULT_MAX_NEW_TOKENS = 2048


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local offline multi-turn chat with a Hugging Face Gemma model directory."
    )
    parser.add_argument(
        "--model-path",
        default="./gemma-4-31b-it",
        help="Local model directory, e.g. ./gemma-4-31b-it",
    )
    parser.add_argument(
        "--system-prompt",
        default="你是一个有帮助的助手。",
        help="Initial system prompt",
    )
    parser.add_argument(
        "--max-new-tokens",
        "--max-tokens",
        dest="max_new_tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="Maximum newly generated tokens per turn (default: %(default)s)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature. Use <=0 for greedy decoding",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Nucleus sampling p",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="Repetition penalty",
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable Gemma thinking mode (if supported by your transformers version)",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="Model device_map passed to from_pretrained, default: auto",
    )
    parser.add_argument(
        "--torch-dtype",
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Torch dtype passed to from_pretrained",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Set trust_remote_code=True when loading model/processor",
    )
    parser.add_argument(
        "--history-file",
        default=None,
        help="Optional json file to auto-save chat history after every turn",
    )
    parser.add_argument(
        "--stream",
        dest="stream",
        action="store_true",
        default=True,
        help="Enable streaming output (default: enabled)",
    )
    parser.add_argument(
        "--no-stream",
        dest="stream",
        action="store_false",
        help="Disable streaming output",
    )
    return parser.parse_args()


def resolve_torch_dtype(dtype_name: str) -> Any:
    mapping = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return mapping[dtype_name]


def move_inputs_to_model_device(inputs: dict[str, Any], model: Any) -> dict[str, Any]:
    device = getattr(model, "device", None)
    if device is None:
        return inputs

    moved: dict[str, Any] = {}
    for key, value in inputs.items():
        if hasattr(value, "to"):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def extract_text_from_parsed(obj: Any) -> str:
    if obj is None:
        return ""
    if isinstance(obj, str):
        return obj

    if isinstance(obj, dict):
        for candidate_key in ("text", "answer", "response", "content"):
            if candidate_key in obj:
                text = extract_text_from_parsed(obj[candidate_key])
                if text:
                    return text
        parts: list[str] = []
        for value in obj.values():
            text = extract_text_from_parsed(value)
            if text:
                parts.append(text)
        return "\n".join(parts).strip()

    if isinstance(obj, list):
        parts = [extract_text_from_parsed(item) for item in obj]
        parts = [part for part in parts if part]
        return "\n".join(parts).strip()

    return str(obj)


def build_prompt(processor: Any, messages: list[dict[str, str]], enable_thinking: bool) -> str:
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
    }

    try:
        return processor.apply_chat_template(
            messages,
            enable_thinking=enable_thinking,
            **kwargs,
        )
    except TypeError:
        return processor.apply_chat_template(messages, **kwargs)


def maybe_save_history(history_path: Path | None, messages: list[dict[str, str]]) -> None:
    if history_path is None:
        return
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(
        json.dumps(messages, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def print_help() -> None:
    print("可用命令:")
    print("  /help               显示帮助")
    print("  /reset              清空对话历史(保留system prompt)")
    print("  /history            打印当前对话历史")
    print("  /save <path>        立即保存历史到指定json文件")
    print("  /thinking on|off    动态开启/关闭 thinking")
    print("  /stream on|off      动态开启/关闭流式输出")
    print("  /max_tokens         查看当前/默认 max_new_tokens")
    print("  /max_tokens <n>     动态设置每轮最大输出token")
    print("  /max_tokens default 恢复为启动时默认值")
    print("  /exit               退出")


def generate_streaming(
    model: Any,
    tokenizer: Any,
    inputs: dict[str, Any],
    generation_kwargs: dict[str, Any],
) -> str:
    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )
    error_holder: dict[str, Exception] = {}

    def _worker() -> None:
        try:
            with torch.no_grad():
                model.generate(**inputs, **generation_kwargs, streamer=streamer)
        except Exception as exc:  # pylint: disable=broad-except
            error_holder["error"] = exc
        finally:
            streamer.end()

    worker = Thread(target=_worker, daemon=True)
    worker.start()

    print("\nAssistant> ", end="", flush=True)
    chunks: list[str] = []
    for chunk in streamer:
        print(chunk, end="", flush=True)
        chunks.append(chunk)
    worker.join()
    print("")

    if "error" in error_holder:
        raise error_holder["error"]

    return "".join(chunks).strip()


def main() -> int:
    args = parse_args()
    model_path = Path(args.model_path).expanduser().resolve()
    if not model_path.exists():
        print(f"[ERROR] Model path not found: {model_path}", file=sys.stderr)
        return 1

    history_path = Path(args.history_file).expanduser().resolve() if args.history_file else None
    dtype = resolve_torch_dtype(args.torch_dtype)

    print("[INFO] Loading processor and model...")
    print(f"[INFO] model_path={model_path}")
    print(f"[INFO] device_map={args.device_map}, torch_dtype={args.torch_dtype}")
    processor = AutoProcessor.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=args.trust_remote_code,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        local_files_only=True,
        device_map=args.device_map,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
    )
    model.eval()

    messages: list[dict[str, str]] = []
    if args.system_prompt:
        messages.append({"role": "system", "content": args.system_prompt})

    enable_thinking = bool(args.enable_thinking)
    enable_stream = bool(args.stream)
    default_max_new_tokens = int(args.max_new_tokens)
    if default_max_new_tokens <= 0:
        print("[ERROR] --max-new-tokens/--max-tokens 必须是正整数", file=sys.stderr)
        return 1
    max_new_tokens = default_max_new_tokens
    print("[OK] Model loaded. 输入 /help 查看命令。")
    print(
        "[INFO] 当前 max_new_tokens="
        f"{max_new_tokens} (default={default_max_new_tokens})"
    )

    while True:
        try:
            user_input = input("\nUser> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[INFO] Exit.")
            break

        if not user_input:
            continue

        if user_input in EXIT_COMMANDS:
            print("[INFO] Bye.")
            break

        if user_input == "/help":
            print_help()
            continue

        if user_input == "/reset":
            messages = []
            if args.system_prompt:
                messages.append({"role": "system", "content": args.system_prompt})
            print("[INFO] 历史已清空。")
            maybe_save_history(history_path, messages)
            continue

        if user_input == "/history":
            print(json.dumps(messages, ensure_ascii=False, indent=2))
            continue

        if user_input.startswith("/save "):
            save_target = user_input[len("/save ") :].strip()
            if not save_target:
                print("[WARN] 用法: /save <path>")
                continue
            save_path = Path(save_target).expanduser().resolve()
            maybe_save_history(save_path, messages)
            print(f"[INFO] 历史已保存: {save_path}")
            continue

        if user_input.startswith("/thinking "):
            option = user_input[len("/thinking ") :].strip().lower()
            if option in {"on", "true", "1"}:
                enable_thinking = True
                print("[INFO] thinking 已开启。")
            elif option in {"off", "false", "0"}:
                enable_thinking = False
                print("[INFO] thinking 已关闭。")
            else:
                print("[WARN] 用法: /thinking on|off")
            continue

        if user_input.startswith("/stream "):
            option = user_input[len("/stream ") :].strip().lower()
            if option in {"on", "true", "1"}:
                enable_stream = True
                print("[INFO] 流式输出已开启。")
            elif option in {"off", "false", "0"}:
                enable_stream = False
                print("[INFO] 流式输出已关闭。")
            else:
                print("[WARN] 用法: /stream on|off")
            continue

        if user_input == "/max_tokens":
            print(
                "[INFO] 当前 max_new_tokens="
                f"{max_new_tokens} (default={default_max_new_tokens})"
            )
            continue

        if user_input.startswith("/max_tokens "):
            raw_value = user_input[len("/max_tokens ") :].strip()
            if raw_value.lower() in {"default", "reset"}:
                max_new_tokens = default_max_new_tokens
                print(f"[INFO] max_new_tokens 已恢复为默认值 {max_new_tokens}")
                continue
            try:
                new_value = int(raw_value)
                if new_value <= 0:
                    raise ValueError
            except ValueError:
                print("[WARN] 用法: /max_tokens <正整数> | /max_tokens default")
                continue
            max_new_tokens = new_value
            print(f"[INFO] max_new_tokens 已更新为 {max_new_tokens}")
            continue

        messages.append({"role": "user", "content": user_input})

        try:
            prompt_text = build_prompt(processor, messages, enable_thinking)
            inputs = processor(text=prompt_text, return_tensors="pt")
            inputs = move_inputs_to_model_device(inputs, model)
            input_len = inputs["input_ids"].shape[-1]

            generation_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "repetition_penalty": args.repetition_penalty,
            }
            if args.temperature > 0:
                generation_kwargs.update(
                    {
                        "do_sample": True,
                        "temperature": args.temperature,
                        "top_p": args.top_p,
                    }
                )
            else:
                generation_kwargs.update({"do_sample": False})

            tokenizer = getattr(processor, "tokenizer", None)
            if tokenizer is None:
                tokenizer = processor

            if enable_stream:
                assistant_text = generate_streaming(
                    model=model,
                    tokenizer=tokenizer,
                    inputs=inputs,
                    generation_kwargs=generation_kwargs,
                )
            else:
                with torch.no_grad():
                    outputs = model.generate(**inputs, **generation_kwargs)

                new_token_ids = outputs[0][input_len:]
                decoded_raw = processor.decode(new_token_ids, skip_special_tokens=False)

                assistant_text = ""
                if hasattr(processor, "parse_response"):
                    try:
                        parsed = processor.parse_response(decoded_raw)
                        assistant_text = extract_text_from_parsed(parsed)
                    except Exception:
                        assistant_text = ""

                if not assistant_text:
                    assistant_text = tokenizer.decode(new_token_ids, skip_special_tokens=True)

                assistant_text = assistant_text.strip()
                print(f"\nAssistant> {assistant_text}")

            messages.append({"role": "assistant", "content": assistant_text})
            maybe_save_history(history_path, messages)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                print("[ERROR] 显存不足。尝试减小 --max-new-tokens 或使用更小模型。")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                messages.pop()
                continue
            print(f"[ERROR] RuntimeError: {exc}")
            messages.pop()
        except Exception as exc:
            print(f"[ERROR] Generation failed: {exc}")
            messages.pop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())