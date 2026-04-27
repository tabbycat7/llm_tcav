#!/usr/bin/env python3
"""Extract questions from a deepseek-theories JSON into a TCAV dataset's ``test`` field.

Source format (see ``data/deepseek-v3-2-251201.json``)::

    {
      "theories": [
        {
          "canonical_name": "signaling game",
          "questions": [ {"question": "...", ...}, ... ],
          ...
        },
        ...
      ]
    }

Target format (see ``data/signaling_game_dataset.json``)::

    {
      "name": "...",
      "train": { "positive": [...], "negative": [...] },
      "test": [ { "text": "...", "label": 0|1 }, ... ]
    }

参数	含义
--source
deepseek 风格大 JSON
--canonical-name
要匹配的理论名，需与文件里一致，如 "signaling game"
--target
要更新的 dataset，如 data/signaling_game_dataset.json
--label
0 或 1，给本批抽出的 test 条目标签
--merge
replace：只保留本次抽出的 test；append：接到原 test 后面
--case-insensitive
忽略大小写匹配 canonical_name
--dedupe
仅 append 时，按 text 去重
--dry-run
只打印数量，不写文件
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load_source_questions(
    path: Path,
    canonical_name: str,
    *,
    case_insensitive: bool,
) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    theories = data.get("theories")
    if not isinstance(theories, list):
        raise ValueError("Source JSON must have a 'theories' array.")

    def match(name: str) -> bool:
        if case_insensitive:
            return name.strip().casefold() == canonical_name.strip().casefold()
        return name.strip() == canonical_name.strip()

    questions: list[str] = []
    for th in theories:
        if not isinstance(th, dict):
            continue
        cname = th.get("canonical_name", "")
        if not isinstance(cname, str) or not match(cname):
            continue
        for item in th.get("questions", []) or []:
            if not isinstance(item, dict):
                continue
            q = item.get("question")
            if isinstance(q, str) and q.strip():
                questions.append(q)

    if not questions:
        available = sorted(
            {
                th.get("canonical_name")
                for th in theories
                if isinstance(th, dict) and isinstance(th.get("canonical_name"), str)
            }
        )
        hint = f" Available canonical_name values (sample): {available[:15]!r}..."
        raise ValueError(
            f"No questions found for canonical_name={canonical_name!r}.{hint}"
        )
    return questions


def build_test_items(questions: list[str], label: int) -> list[dict]:
    return [{"text": t, "label": label} for t in questions]


def main() -> int:
    p = argparse.ArgumentParser(
        description="Merge theory questions into dataset JSON 'test' field."
    )
    p.add_argument(
        "--source",
        required=True,
        type=Path,
        help="Path to deepseek-style JSON (e.g. data/deepseek-v3-2-251201.json).",
    )
    p.add_argument(
        "--canonical-name",
        required=True,
        help='Theory to match, e.g. "signaling game" or "nash equilibrium".',
    )
    p.add_argument(
        "--target",
        required=True,
        type=Path,
        help="Dataset JSON to update (e.g. data/signaling_game_dataset.json).",
    )
    p.add_argument(
        "--label",
        type=int,
        choices=(0, 1),
        required=True,
        help="Label for all extracted test items (0=negative, 1=positive for TCAV).",
    )
    p.add_argument(
        "--merge",
        choices=("append", "replace"),
        default="append",
        help="append: add to existing test; replace: overwrite test with extracted only.",
    )
    p.add_argument(
        "--case-insensitive",
        action="store_true",
        help="Match canonical_name case-insensitively.",
    )
    p.add_argument(
        "--dedupe",
        action="store_true",
        help="When appending, skip texts already present in test (by exact string).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print counts only; do not write target file.",
    )
    args = p.parse_args()

    if not args.source.is_file():
        print(f"[ERROR] Source not found: {args.source}", file=sys.stderr)
        return 1
    if not args.target.is_file():
        print(f"[ERROR] Target not found: {args.target}", file=sys.stderr)
        return 1

    extracted = load_source_questions(
        args.source,
        args.canonical_name,
        case_insensitive=args.case_insensitive,
    )
    new_items = build_test_items(extracted, args.label)

    raw = args.target.read_text(encoding="utf-8")
    try:
        target_payload = json.loads(raw)
    except json.JSONDecodeError as e:
        print(
            f"[ERROR] Target file is not valid JSON: {args.target}\n"
            f"        {e}\n"
            "  Common fixes: comma between properties (e.g. after `}` before `\"test\"`); "
            "a final `}` to close the root object; `test` must be `[...]`, not `{}`.\n"
            "  Re-check around the line/column shown above.",
            file=sys.stderr,
        )
        return 1
    tval = target_payload.get("test")
    if tval is None:
        target_payload["test"] = []
    elif isinstance(tval, dict) and not tval:
        target_payload["test"] = []
    elif not isinstance(tval, list):
        print(
            "[ERROR] Target 'test' must be a JSON array of objects, e.g. "
            '"test": [ {"text": "...", "label": 1} ].  '
            f"Got {type(tval).__name__!r}.",
            file=sys.stderr,
        )
        return 1

    if args.merge == "replace":
        target_payload["test"] = new_items
    else:
        existing = target_payload["test"]
        if args.dedupe:
            seen = set()
            for it in existing:
                if isinstance(it, dict) and isinstance(it.get("text"), str):
                    seen.add(it["text"])
            for it in new_items:
                t = it["text"]
                if t not in seen:
                    seen.add(t)
                    existing.append(it)
        else:
            existing.extend(new_items)
        target_payload["test"] = existing

    print(
        f"[OK] Extracted {len(extracted)} questions for "
        f"canonical_name={args.canonical_name!r} → {len(new_items)} test items "
        f"(label={args.label}, merge={args.merge})."
    )
    print(f"     Target test size after update: {len(target_payload['test'])}")

    if args.dry_run:
        print("[dry-run] Not writing file.")
        return 0

    args.target.write_text(
        json.dumps(target_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] Wrote {args.target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
