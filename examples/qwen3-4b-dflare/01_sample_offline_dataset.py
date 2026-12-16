#!/usr/bin/env python3
# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Proportional offline dataset sampler for DFlare paper HuggingFace corpora.

Designed so you can pass ONLY the desired sample count (e.g., ``100000`` or
``-n 100000``), and each downloaded HuggingFace dataset is sampled automatically
according to predefined paper proportions (with exact shortfall redistribution
when a smaller dataset like CodeAlpaca-20K has fewer rows than its nominal share).

Uses O(K) streaming Algorithm-R reservoir sampling so multi-million-row local
HuggingFace snapshots (Parquet/JSONL/JSON/Arrow or ``datasets.save_to_disk``)
never need to be loaded fully into RAM.

Outputs UTF-8 JSONL (or Parquet) directly compatible with:
  - ``verl_speco.standalone_data_generate`` (Stage 1a response regeneration & Stage 1b hidden extraction)
  - ``verl_speco.standalone_tq_training_launcher`` (Stage 2 standalone training, supports ``shuffle=true``)

Quickstart:
  1) Configure your local HF dataset directory once via ``DEFAULT_DATA_ROOT`` below
     (or env ``DFLARE_HF_DATA_ROOT`` / CLI ``--data-root``), then pass ONLY the sample count:
       python3 examples/qwen3-4b-dflare/01_sample_offline_dataset.py 100000

  2) Specify root directory and sample count (uses default DFlare 2.4M paper mixture ratios):
       python3 examples/qwen3-4b-dflare/01_sample_offline_dataset.py 100000 --data-root /data/hf

  3) Switch preset mixture (``dflare_2.4m`` | ``dflare_800k`` | ``dflare_ablation``):
       python3 examples/qwen3-4b-dflare/01_sample_offline_dataset.py -n 80000 --preset dflare_800k --data-root /data/hf

  4) Override custom paths and ratios inline (``name=path@ratio`` or ``--ratios``):
       python3 examples/qwen3-4b-dflare/01_sample_offline_dataset.py -n 100000 \
         --source nemotron_v2=/data/hf/Nemotron-Post-Training-Dataset-v2@0.45 \
         --source step35_sft=/data/hf/Step-3.5-Flash-SFT@0.45 \
         --source codealpaca=/data/hf/CodeAlpaca_20K@0.10 \
         --output /data/dflare_100k_prompts.jsonl
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import logging
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

logger = logging.getLogger("sample_dflare_offline_dataset")

# ---------------------------------------------------------------------------
# User-configurable local HuggingFace dataset root & paper mixture presets.
# Edit DEFAULT_DATA_ROOT or the relative paths once, then run:
#   python3 examples/qwen3-4b-dflare/01_sample_offline_dataset.py 100000
# ---------------------------------------------------------------------------
DEFAULT_DATA_ROOT = os.environ.get("DFLARE_HF_DATA_ROOT", "/data/hf")

# Each preset entry is: (source_name, candidate_relative_paths, ratio)
# Ratios are normalized automatically and shortfalls from smaller datasets
# (e.g. CodeAlpaca-20K) are redistributed proportionally across remaining sources.
PRESET_MIXTURES: dict[str, list[tuple[str, tuple[str, ...], float]]] = {
    # DFlare paper 2.4M main training corpus:
    #   NVIDIA Nemotron-Post-Training-Dataset-v2 + Step-3.5-Flash-SFT + CodeAlpaca
    "dflare_2.4m": [
        (
            "nemotron_v2",
            (
                "Nemotron-Post-Training-Dataset-v2",
                "nvidia/Nemotron-Post-Training-Dataset-v2",
            ),
            0.45,
        ),
        (
            "step35_sft",
            (
                "Step-3.5-Flash-SFT",
                "stepfun-ai/Step-3.5-Flash-SFT",
            ),
            0.45,
        ),
        (
            "codealpaca",
            (
                "CodeAlpaca_20K",
                "CodeAlpaca-20k",
                "HuggingFaceH4/CodeAlpaca_20K",
                "sahil2801/CodeAlpaca-20k",
                "evol-codealpaca-v1",
            ),
            0.10,
        ),
    ],
    # DFlare / DFlash 800K baseline mixture:
    #   Nemotron-Post-Training-Dataset-v2 (chat / code / math) + CodeAlpaca
    "dflare_800k": [
        (
            "nemotron_chat",
            (
                "Nemotron-Post-Training-Dataset-v2/data/chat*.parquet",
                "nvidia/Nemotron-Post-Training-Dataset-v2/data/chat*.parquet",
                "nemotron_chat",
            ),
            0.30,
        ),
        (
            "nemotron_code",
            (
                "Nemotron-Post-Training-Dataset-v2/data/code*.parquet",
                "nvidia/Nemotron-Post-Training-Dataset-v2/data/code*.parquet",
                "nemotron_code",
            ),
            0.30,
        ),
        (
            "nemotron_math",
            (
                "Nemotron-Post-Training-Dataset-v2/data/math*.parquet",
                "nvidia/Nemotron-Post-Training-Dataset-v2/data/math*.parquet",
                "nemotron_math",
            ),
            0.30,
        ),
        (
            "codealpaca",
            (
                "CodeAlpaca_20K",
                "CodeAlpaca-20k",
                "HuggingFaceH4/CodeAlpaca_20K",
                "sahil2801/CodeAlpaca-20k",
                "evol-codealpaca-v1",
            ),
            0.10,
        ),
    ],
    # DFlare paper ablation mixture: UltraChat + ShareGPT (50% / 50%)
    "dflare_ablation": [
        (
            "ultrachat",
            (
                "ultrachat_200k",
                "HuggingFaceH4/ultrachat_200k",
                "ultrachat",
            ),
            0.50,
        ),
        (
            "sharegpt",
            (
                "ShareGPT",
                "sharegpt",
                "ShareGPT_Vicuna_unfiltered",
            ),
            0.50,
        ),
    ],
}

_ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "model": "assistant",
    "bot": "assistant",
    "system": "system",
    "tool": "tool",
}
_SUPPORTED_EXTENSIONS = {".parquet", ".pq", ".jsonl", ".json", ".arrow"}


@dataclass(frozen=True)
class SourceSpec:
    name: str
    path_expr: str
    count: int = 0  # >0: explicit fixed count
    ratio: float | None = None  # >0: relative sampling ratio


def _parse_source_spec(raw: str, index: int) -> SourceSpec:
    """Parse ``[name=]path[@ratio|:count]``."""
    text = raw.strip()
    if not text:
        raise ValueError("Empty --source specification")

    if "=" in text:
        name, rest = text.split("=", 1)
        name = name.strip()
    else:
        name = ""
        rest = text

    count = 0
    ratio: float | None = None
    if "@" in rest:
        maybe_path, maybe_ratio = rest.rsplit("@", 1)
        try:
            parsed_ratio = float(maybe_ratio.strip())
            if parsed_ratio <= 0:
                raise ValueError(f"Ratio must be positive in --source {raw!r}")
            rest = maybe_path
            ratio = parsed_ratio
        except ValueError:
            pass
    elif ":" in rest:
        maybe_path, maybe_count = rest.rsplit(":", 1)
        if maybe_count.strip().isdigit():
            rest = maybe_path
            count = int(maybe_count.strip())

    path_expr = rest.strip()
    if not path_expr:
        raise ValueError(f"Missing path in --source {raw!r}")
    if not name:
        cleaned = path_expr.rstrip("/")
        name = Path(cleaned).stem if not any(c in cleaned for c in "*?[") else f"src{index}"
        name = name or f"src{index}"
    return SourceSpec(name=name, path_expr=path_expr, count=count, ratio=ratio)


def _resolve_preset_sources(preset: str, data_root: str) -> list[SourceSpec]:
    if preset not in PRESET_MIXTURES:
        raise ValueError(
            f"Unknown preset {preset!r}; choose from {sorted(PRESET_MIXTURES)}"
        )
    root = Path(os.path.expanduser(data_root))
    specs: list[SourceSpec] = []
    missing: list[str] = []
    for name, candidates, ratio in PRESET_MIXTURES[preset]:
        found_expr: str | None = None
        for rel in candidates:
            full = str(root / rel)
            if any(ch in full for ch in ("*", "?", "[")):
                if glob.glob(full, recursive=True):
                    found_expr = full
                    break
            elif Path(full).exists():
                found_expr = full
                break
        if found_expr is None:
            missing.append(f"{name} (checked under {root}: {list(candidates)})")
        else:
            specs.append(SourceSpec(name=name, path_expr=found_expr, ratio=ratio))
    if not specs:
        raise FileNotFoundError(
            f"No datasets for preset {preset!r} found under --data-root={root}.\n"
            + "\n".join(f"  - missing {m}" for m in missing)
            + "\nSet --data-root / DFLARE_HF_DATA_ROOT or pass explicit --source entries."
        )
    if missing:
        logger.warning(
            "Some preset %r datasets were not found under %s and will be skipped "
            "(remaining ratios will be renormalized):\n  - %s",
            preset,
            root,
            "\n  - ".join(missing),
        )
    return specs


def _is_hf_disk_dataset(path: Path) -> bool:
    return path.is_dir() and (
        (path / "dataset_info.json").is_file() or (path / "dataset_dict.json").is_file()
    )


def _discover_files(path_expr: str, split_filter: str | None) -> tuple[str, list[Path]]:
    """Return ``(kind, paths)`` where kind is ``hf_disk`` or ``files``."""
    expanded = os.path.expanduser(path_expr)
    if any(ch in expanded for ch in ("*", "?", "[")):
        matched = sorted(Path(p) for p in glob.glob(expanded, recursive=True))
        files = [
            p
            for p in matched
            if p.is_file() and p.suffix.lower() in _SUPPORTED_EXTENSIONS
        ]
        if not files:
            raise FileNotFoundError(f"Glob pattern matched no dataset files: {path_expr}")
        return "files", files

    path = Path(expanded)
    if not path.exists():
        raise FileNotFoundError(f"Dataset path not found: {path}")

    if _is_hf_disk_dataset(path):
        return "hf_disk", [path]

    if path.is_file():
        return "files", [path]

    files: list[Path] = []
    for root, dirs, filenames in os.walk(path):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            fpath = Path(root) / fname
            if fpath.suffix.lower() not in _SUPPORTED_EXTENSIONS:
                continue
            if split_filter:
                rel_lower = str(fpath.relative_to(path)).lower()
                if split_filter.lower() not in rel_lower:
                    continue
            files.append(fpath)

    if not files:
        raise FileNotFoundError(
            f"No supported dataset files ({sorted(_SUPPORTED_EXTENSIONS)}) found under "
            f"{path} (split_filter={split_filter!r})"
        )
    return "files", files


def _iter_parquet_rows(path: Path, batch_size: int = 8192) -> Iterator[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "Reading Parquet files requires pyarrow (`pip install pyarrow`)."
        ) from exc

    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=batch_size):
        for row in batch.to_pylist():
            if isinstance(row, dict):
                yield row


def _iter_arrow_rows(path: Path) -> Iterator[dict[str, Any]]:
    try:
        import pyarrow as pa
    except ImportError as exc:
        raise RuntimeError(
            "Reading Arrow files requires pyarrow (`pip install pyarrow`)."
        ) from exc

    with pa.memory_map(str(path), "rb") as source:
        try:
            reader = pa.ipc.open_stream(source)
            for batch in reader:
                for row in batch.to_pylist():
                    if isinstance(row, dict):
                        yield row
        except pa.ArrowInvalid:
            reader = pa.ipc.open_file(source)
            for idx in range(reader.num_record_batches):
                for row in reader.get_batch(idx).to_pylist():
                    if isinstance(row, dict):
                        yield row


def _iter_jsonl_or_json_rows(path: Path) -> Iterator[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    logger.warning("Skipping invalid JSON at %s:%d: %s", path, line_no, exc)
                    continue
                if isinstance(obj, dict):
                    yield obj
        return

    with path.open("r", encoding="utf-8") as fh:
        first_non_ws = ""
        while True:
            ch = fh.read(1)
            if not ch:
                break
            if not ch.isspace():
                first_non_ws = ch
                break
        fh.seek(0)
        if first_non_ws == "[":
            data = json.load(fh)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict):
                        yield item
        else:
            for line_no, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    logger.warning("Skipping invalid JSON at %s:%d: %s", path, line_no, exc)
                    continue
                if isinstance(obj, dict):
                    yield obj


def _iter_hf_disk_rows(path: Path, split_filter: str | None) -> Iterator[dict[str, Any]]:
    try:
        from datasets import Dataset, DatasetDict, load_from_disk
    except ImportError as exc:
        raise RuntimeError(
            "Reading HuggingFace save_to_disk directories requires `datasets` "
            "(`pip install datasets`)."
        ) from exc

    obj = load_from_disk(str(path))
    if isinstance(obj, DatasetDict):
        splits = list(obj.keys())
        if split_filter:
            matched = [s for s in splits if split_filter.lower() in s.lower()]
            if not matched:
                raise ValueError(
                    f"Split filter {split_filter!r} matched none of {splits} in {path}"
                )
            splits = matched
        for split_name in splits:
            for row in obj[split_name]:
                if isinstance(row, dict):
                    yield row
    elif isinstance(obj, Dataset):
        for row in obj:
            if isinstance(row, dict):
                yield row


def iter_source_rows(spec: SourceSpec, split_filter: str | None) -> Iterator[dict[str, Any]]:
    kind, paths = _discover_files(spec.path_expr, split_filter)
    if kind == "hf_disk":
        logger.info("[%s] Loading HF disk dataset: %s", spec.name, paths[0])
        yield from _iter_hf_disk_rows(paths[0], split_filter)
        return

    logger.info("[%s] Streaming %d file(s) from %s", spec.name, len(paths), spec.path_expr)
    for fpath in paths:
        suffix = fpath.suffix.lower()
        if suffix in {".parquet", ".pq"}:
            yield from _iter_parquet_rows(fpath)
        elif suffix == ".arrow":
            yield from _iter_arrow_rows(fpath)
        else:
            yield from _iter_jsonl_or_json_rows(fpath)


def _extract_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


def _clean_role_sequence(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Mirror verl_speco.data.parse.clean_conversation_roles ordering rules."""
    cleaned: list[dict[str, str]] = []
    prev_role: str | None = None
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if not content.strip():
            continue
        if prev_role is None:
            if role not in {"user", "system"}:
                continue
        elif prev_role == "system" and role != "user":
            continue
        elif role == "tool" and prev_role not in {"assistant", "tool"}:
            continue
        elif role == "assistant" and prev_role not in {"user", "tool"}:
            continue
        elif role == "user" and prev_role == "user":
            cleaned[-1] = {
                "role": "user",
                "content": cleaned[-1]["content"] + "\n\n" + content,
            }
            continue
        cleaned.append({"role": role, "content": content})
        prev_role = role
    return cleaned


def _extract_messages(row: Mapping[str, Any]) -> list[dict[str, str]] | None:
    """Normalize diverse HF dataset schemas into ``[{"role", "content"}, ...]``."""
    for key, role_keys, content_keys in (
        ("messages", ("role", "from"), ("content", "value", "text")),
        ("conversation", ("role", "from"), ("content", "value", "text")),
        ("conversations", ("from", "role"), ("value", "content", "text")),
    ):
        raw_list = row.get(key)
        if isinstance(raw_list, str):
            try:
                raw_list = json.loads(raw_list)
            except json.JSONDecodeError:
                raw_list = None
        if isinstance(raw_list, (list, tuple)) and raw_list:
            msgs: list[dict[str, str]] = []
            sys_prompt = row.get("system_prompt") or row.get("system")
            if isinstance(sys_prompt, str) and sys_prompt.strip():
                first = raw_list[0] if isinstance(raw_list[0], Mapping) else {}
                first_role = str(first.get("role") or first.get("from") or "").strip().lower()
                if first_role != "system":
                    msgs.append({"role": "system", "content": sys_prompt.strip()})
            for item in raw_list:
                if not isinstance(item, Mapping):
                    continue
                raw_role = None
                for rk in role_keys:
                    if item.get(rk):
                        raw_role = str(item[rk]).strip().lower()
                        break
                role = _ROLE_MAP.get(raw_role or "", "")
                if not role:
                    continue
                raw_content = ""
                for ck in content_keys:
                    if item.get(ck) is not None:
                        raw_content = _extract_text(item[ck])
                        if raw_content:
                            break
                reasoning = item.get("reasoning_content") or item.get("reasoning")
                if (
                    role == "assistant"
                    and isinstance(reasoning, str)
                    and reasoning.strip()
                    and "<think>" not in raw_content
                ):
                    raw_content = f"<think>\n{reasoning.strip()}\n</think>\n\n{raw_content}"
                if raw_content.strip():
                    msgs.append({"role": role, "content": raw_content})
            cleaned = _clean_role_sequence(msgs)
            if cleaned:
                return cleaned

    if isinstance(row.get("instruction"), str) and row["instruction"].strip():
        msgs = []
        sys_prompt = row.get("system") or row.get("system_prompt")
        if isinstance(sys_prompt, str) and sys_prompt.strip():
            msgs.append({"role": "system", "content": sys_prompt.strip()})
        instruction = row["instruction"].strip()
        extra_input = row.get("input")
        if isinstance(extra_input, str) and extra_input.strip():
            user_text = f"{instruction}\n\n{extra_input.strip()}"
        else:
            user_text = instruction
        msgs.append({"role": "user", "content": user_text})
        output = row.get("output") or row.get("response") or row.get("completion")
        if isinstance(output, str) and output.strip():
            msgs.append({"role": "assistant", "content": output})
        return _clean_role_sequence(msgs)

    prompt = row.get("prompt")
    if isinstance(prompt, list) and prompt:
        msgs = []
        for item in prompt:
            if isinstance(item, Mapping):
                role = _ROLE_MAP.get(str(item.get("role", "")).strip().lower(), "")
                content = _extract_text(item.get("content"))
                if role and content.strip():
                    msgs.append({"role": role, "content": content})
        response = row.get("response") or row.get("completion") or row.get("output")
        if isinstance(response, str) and response.strip():
            msgs.append({"role": "assistant", "content": response})
        cleaned = _clean_role_sequence(msgs)
        if cleaned:
            return cleaned
    if isinstance(prompt, str) and prompt.strip():
        msgs = [{"role": "user", "content": prompt.strip()}]
        response = row.get("response") or row.get("completion") or row.get("output")
        if isinstance(response, str) and response.strip():
            msgs.append({"role": "assistant", "content": response})
        return _clean_role_sequence(msgs)

    question = row.get("question") or row.get("problem") or row.get("query")
    if isinstance(question, str) and question.strip():
        msgs = [{"role": "user", "content": question.strip()}]
        answer = row.get("answer") or row.get("solution")
        if isinstance(answer, str) and answer.strip():
            msgs.append({"role": "assistant", "content": answer})
        return _clean_role_sequence(msgs)

    return None


def _normalize_record(
    row: Mapping[str, Any],
    *,
    source_name: str,
    mode: str,
    first_turn_only: bool,
    min_prompt_chars: int,
    max_prompt_chars: int,
    max_response_chars: int,
    category_filter: set[str] | None,
) -> dict[str, Any] | None:
    if category_filter:
        cat = str(
            row.get("category") or row.get("domain") or row.get("subset") or ""
        ).strip().lower()
        if cat not in category_filter:
            return None

    messages = _extract_messages(row)
    if not messages:
        return None

    if first_turn_only:
        trimmed: list[dict[str, str]] = []
        seen_user = False
        for msg in messages:
            if msg["role"] == "system" and not trimmed:
                trimmed.append(msg)
            elif msg["role"] == "user" and not seen_user:
                trimmed.append(msg)
                seen_user = True
            elif msg["role"] == "assistant" and seen_user:
                trimmed.append(msg)
                break
        messages = trimmed

    if mode == "prompt_only":
        while messages and messages[-1]["role"] == "assistant":
            messages = messages[:-1]
        if not messages or not any(m["role"] == "user" for m in messages):
            return None
        prompt_msgs = messages
        response_text = None
    else:
        if len(messages) < 2 or messages[-1]["role"] != "assistant":
            return None
        prompt_msgs = messages[:-1]
        response_text = messages[-1]["content"]
        if not any(m["role"] == "user" for m in prompt_msgs):
            return None
        if max_response_chars > 0 and len(response_text) > max_response_chars:
            return None

    prompt_chars = sum(len(m["content"]) for m in prompt_msgs)
    if prompt_chars < min_prompt_chars:
        return None
    if max_prompt_chars > 0 and prompt_chars > max_prompt_chars:
        return None

    record: dict[str, Any] = {
        "prompt": prompt_msgs,
        "source": source_name,
    }
    if response_text is not None:
        record["response"] = response_text
    if row.get("category") is not None:
        record["category"] = str(row["category"])
    return record


def _prompt_fingerprint(prompt_msgs: Sequence[Mapping[str, str]]) -> bytes:
    canonical = json.dumps(prompt_msgs, ensure_ascii=False, separators=(",", ":"))
    return hashlib.blake2b(canonical.encode("utf-8"), digest_size=16).digest()


def _allocate_proportional_quotas(total: int, weights: Sequence[float]) -> list[int]:
    """Largest-remainder proportional integer allocation summing exactly to ``total``."""
    if total <= 0 or not weights:
        return [0 for _ in weights]
    weight_sum = sum(weights)
    if weight_sum <= 0:
        raise ValueError("Sum of sampling weights must be positive")
    raw = [total * (w / weight_sum) for w in weights]
    floors = [int(x) for x in raw]
    remainder = total - sum(floors)
    order = sorted(
        range(len(weights)),
        key=lambda i: (raw[i] - floors[i], weights[i], -i),
        reverse=True,
    )
    for idx in order[:remainder]:
        floors[idx] += 1
    return floors


def _reservoir_sample_source(
    spec: SourceSpec,
    *,
    quota: int,
    rng: random.Random,
    split_filter: str | None,
    mode: str,
    first_turn_only: bool,
    min_prompt_chars: int,
    max_prompt_chars: int,
    max_response_chars: int,
    category_filter: set[str] | None,
    deduplicate: bool,
    exclude_hashes: set[bytes] | None,
    tokenizer: Any | None,
    max_prompt_tokens: int,
    max_total_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, int], set[bytes]]:
    """Stream rows from one source with O(quota) Algorithm-R reservoir sampling."""
    reservoir: list[dict[str, Any]] = []
    source_seen: set[bytes] = set()
    stats = {
        "raw_rows": 0,
        "valid_rows": 0,
        "dedup_dropped": 0,
        "token_dropped": 0,
        "sampled_rows": 0,
    }

    for raw_row in iter_source_rows(spec, split_filter):
        stats["raw_rows"] += 1
        rec = _normalize_record(
            raw_row,
            source_name=spec.name,
            mode=mode,
            first_turn_only=first_turn_only,
            min_prompt_chars=min_prompt_chars,
            max_prompt_chars=max_prompt_chars,
            max_response_chars=max_response_chars,
            category_filter=category_filter,
        )
        if rec is None:
            continue

        fp = _prompt_fingerprint(rec["prompt"]) if (deduplicate or exclude_hashes) else b""
        if exclude_hashes and fp in exclude_hashes:
            continue
        if deduplicate:
            if fp in source_seen:
                stats["dedup_dropped"] += 1
                continue
            source_seen.add(fp)

        if tokenizer is not None and (max_prompt_tokens > 0 or max_total_tokens > 0):
            try:
                prompt_ids = tokenizer.apply_chat_template(
                    rec["prompt"],
                    tokenize=True,
                    add_generation_prompt=True,
                )
                if max_prompt_tokens > 0 and len(prompt_ids) > max_prompt_tokens:
                    stats["token_dropped"] += 1
                    continue
                if max_total_tokens > 0 and "response" in rec:
                    full_ids = tokenizer.apply_chat_template(
                        [*rec["prompt"], {"role": "assistant", "content": rec["response"]}],
                        tokenize=True,
                        add_generation_prompt=False,
                    )
                    if len(full_ids) > max_total_tokens:
                        stats["token_dropped"] += 1
                        continue
            except Exception:
                stats["token_dropped"] += 1
                continue

        stats["valid_rows"] += 1
        seen_valid = stats["valid_rows"]
        if quota <= 0:
            reservoir.append(rec)
        elif len(reservoir) < quota:
            reservoir.append(rec)
        else:
            slot = rng.randrange(seen_valid)
            if slot < quota:
                reservoir[slot] = rec

    stats["sampled_rows"] = len(reservoir)
    sampled_hashes = {_prompt_fingerprint(r["prompt"]) for r in reservoir} if deduplicate else set()
    return reservoir, stats, sampled_hashes


def _assign_sample_ids(records: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        out = {
            "sample_id": f"{prefix}-{rec['source']}-{idx:07d}",
            "prompt": rec["prompt"],
        }
        if "response" in rec:
            out["response"] = rec["response"]
        meta: dict[str, Any] = {"source": rec["source"]}
        if "category" in rec:
            meta["category"] = rec["category"]
        out["extra_info"] = meta
        formatted.append(out)
    return formatted


def _write_records(records: Sequence[dict[str, Any]], path: Path, output_format: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if output_format == "jsonl":
        with path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "Writing Parquet requires pyarrow (`pip install pyarrow`)."
        ) from exc

    table = pa.Table.from_pylist(list(records))
    pq.write_table(table, path)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Proportional offline reservoir sampler for DFlare paper HuggingFace datasets. "
            "Pass just the total sample count (e.g. `100000`) to sample each dataset by preset ratio."
        )
    )
    parser.add_argument(
        "num_samples_pos",
        nargs="?",
        type=int,
        default=None,
        help="Total number of samples to draw (positional shorthand for --num-samples).",
    )
    parser.add_argument(
        "-n",
        "--num-samples",
        "--total-samples",
        dest="num_samples",
        type=int,
        default=0,
        help="Total number of samples to draw across all datasets by ratio.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESET_MIXTURES.keys()),
        default="dflare_2.4m",
        help=(
            "Paper dataset ratio preset used when --source is omitted or omits ratios "
            "(default: dflare_2.4m = Nemotron-v2 45%% + Step-3.5-Flash-SFT 45%% + CodeAlpaca 10%%)."
        ),
    )
    parser.add_argument(
        "--data-root",
        default=DEFAULT_DATA_ROOT,
        help=(
            "Root directory containing downloaded HuggingFace datasets for --preset "
            f"(default: DFLARE_HF_DATA_ROOT or {DEFAULT_DATA_ROOT!r})."
        ),
    )
    parser.add_argument(
        "--source",
        action="append",
        default=None,
        help=(
            "Optional custom source '[name=]path[@ratio|:count]'. May be passed multiple times. "
            "If omitted, sources and ratios are resolved automatically from --preset + --data-root."
        ),
    )
    parser.add_argument(
        "--ratios",
        default=None,
        help=(
            "Optional comma-separated ratios aligned with sources (e.g., '0.45,0.45,0.10'). "
            "Overrides preset ratios."
        ),
    )
    parser.add_argument(
        "--no-redistribute-shortfall",
        action="store_true",
        help=(
            "Disable automatic redistribution when a small dataset (e.g. CodeAlpaca-20K) "
            "has fewer valid rows than its proportional quota."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help=(
            "Output file path (default: ./dflare_sampled_<N>_<mode>.jsonl). "
            "JSONL is recommended because verl-SpeCo supports PRODUCER_SHUFFLE=true on JSONL."
        ),
    )
    parser.add_argument(
        "--output-format",
        choices=("jsonl", "parquet"),
        default=None,
        help="Output format (default: inferred from --output suffix, else jsonl).",
    )
    parser.add_argument(
        "--val-output",
        default=None,
        help="Optional validation split output file path.",
    )
    parser.add_argument(
        "--val-samples",
        type=int,
        default=0,
        help="Number of samples held out into --val-output after global shuffle.",
    )
    parser.add_argument(
        "--mode",
        choices=("prompt_only", "keep_response"),
        default="prompt_only",
        help=(
            "'prompt_only' (default, paper Stage 1a): strips trailing assistant turn so Qwen3-4B "
            "regenerates responses at T=0.6. 'keep_response': keeps original assistant responses."
        ),
    )
    parser.add_argument(
        "--split-filter",
        default=None,
        help="Optional substring filter on filenames/splits inside source dirs (e.g., 'train').",
    )
    parser.add_argument(
        "--categories",
        default=None,
        help="Optional comma-separated whitelist on row['category'|'domain'|'subset'].",
    )
    parser.add_argument(
        "--first-turn-only",
        action="store_true",
        help="Keep only the first user turn (plus optional system prompt and first assistant reply).",
    )
    parser.add_argument(
        "--min-prompt-chars",
        type=int,
        default=1,
        help="Minimum total prompt character length (default: 1).",
    )
    parser.add_argument(
        "--max-prompt-chars",
        type=int,
        default=0,
        help="Optional maximum prompt character length (0 disables).",
    )
    parser.add_argument(
        "--max-response-chars",
        type=int,
        default=0,
        help="Optional maximum response character length in keep_response mode (0 disables).",
    )
    parser.add_argument(
        "--tokenizer-path",
        default=None,
        help="Optional local HuggingFace tokenizer path (e.g., /models/Qwen3-4B) for token-length filtering.",
    )
    parser.add_argument(
        "--max-prompt-tokens",
        type=int,
        default=0,
        help="Drop samples whose rendered prompt exceeds this token count (requires --tokenizer-path).",
    )
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        default=0,
        help="Drop keep_response samples whose full sequence exceeds this token count (requires --tokenizer-path).",
    )
    parser.add_argument(
        "--deduplicate",
        action="store_true",
        help="Deduplicate samples by normalized prompt content hash.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for reservoir sampling and final shuffle (default: 42).",
    )
    parser.add_argument(
        "--no-shuffle",
        action="store_true",
        help="Do not globally shuffle combined samples before writing.",
    )
    parser.add_argument(
        "--id-prefix",
        default="dflare",
        help="Prefix for generated sample_id values (default: dflare).",
    )
    parser.add_argument(
        "--summary-path",
        default=None,
        help="Optional JSON path to save sampling statistics.",
    )
    return parser


def _resolve_weights_and_quotas(
    specs: list[SourceSpec],
    *,
    total_samples: int,
    preset: str,
    ratios_arg: str | None,
) -> tuple[list[int], list[float]]:
    preset_ratio_map = {name: ratio for name, _, ratio in PRESET_MIXTURES[preset]}

    explicit_ratios: list[float] | None = None
    if ratios_arg:
        explicit_ratios = [float(x.strip()) for x in ratios_arg.split(",") if x.strip()]
        if len(explicit_ratios) != len(specs):
            raise ValueError(
                f"--ratios count ({len(explicit_ratios)}) must match source count ({len(specs)})"
            )
        if any(r <= 0 for r in explicit_ratios):
            raise ValueError(f"All --ratios values must be positive, got {explicit_ratios}")

    weights: list[float] = []
    for idx, spec in enumerate(specs):
        if explicit_ratios is not None:
            weights.append(explicit_ratios[idx])
        elif spec.ratio is not None:
            weights.append(spec.ratio)
        elif spec.name in preset_ratio_map:
            weights.append(preset_ratio_map[spec.name])
        else:
            weights.append(1.0)

    explicit_count_sum = sum(s.count for s in specs if s.count > 0)
    unbounded_indices = [i for i, s in enumerate(specs) if s.count == 0]
    quotas = [s.count for s in specs]

    if total_samples > 0 and unbounded_indices:
        remaining = total_samples - explicit_count_sum
        if remaining <= 0:
            raise ValueError(
                f"Sum of explicit source counts ({explicit_count_sum}) already meets/exceeds "
                f"num_samples={total_samples}"
            )
        sub_weights = [weights[i] for i in unbounded_indices]
        allocated = _allocate_proportional_quotas(remaining, sub_weights)
        for idx, q in zip(unbounded_indices, allocated):
            quotas[idx] = q

    return quotas, weights


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    args = build_arg_parser().parse_args(argv)

    total_samples = args.num_samples or (args.num_samples_pos or 0)
    if args.num_samples and args.num_samples_pos and args.num_samples != args.num_samples_pos:
        raise ValueError(
            f"Conflicting positional num_samples ({args.num_samples_pos}) and "
            f"--num-samples ({args.num_samples})"
        )

    if args.source:
        specs = [_parse_source_spec(raw, idx) for idx, raw in enumerate(args.source)]
    else:
        if total_samples <= 0:
            raise ValueError(
                "Please specify the number of samples (e.g. `100000` or `-n 100000`) "
                "when using --preset without explicit ':count' sources."
            )
        specs = _resolve_preset_sources(args.preset, args.data_root)

    if args.val_samples > 0 and not args.val_output:
        raise ValueError("--val-samples > 0 requires --val-output")

    output_str = args.output or f"dflare_sampled_{total_samples or 'all'}_{args.mode}.jsonl"
    output_path = Path(output_str)
    output_format = args.output_format or (
        "parquet" if output_path.suffix.lower() in {".parquet", ".pq"} else "jsonl"
    )

    category_filter = (
        {c.strip().lower() for c in args.categories.split(",") if c.strip()}
        if args.categories
        else None
    )

    tokenizer = None
    if args.tokenizer_path:
        from transformers import AutoTokenizer

        logger.info("Loading local tokenizer from %s", args.tokenizer_path)
        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer_path, trust_remote_code=False, local_files_only=True
        )
    elif args.max_prompt_tokens > 0 or args.max_total_tokens > 0:
        raise ValueError("--max-prompt-tokens / --max-total-tokens require --tokenizer-path")

    quotas, weights = _resolve_weights_and_quotas(
        specs,
        total_samples=total_samples,
        preset=args.preset,
        ratios_arg=args.ratios,
    )
    weight_total = sum(weights)
    logger.info(
        "Sampling plan (total=%s, preset=%s): %s",
        total_samples if total_samples > 0 else "all",
        args.preset,
        ", ".join(
            f"{s.name}={q} ({100.0 * w / weight_total:.1f}%)"
            for s, q, w in zip(specs, quotas, weights)
        ),
    )

    rng = random.Random(args.seed)
    global_sampled_hashes: set[bytes] = set()
    sampled_by_idx: dict[int, list[dict[str, Any]]] = {}
    stats_by_idx: dict[int, dict[str, int]] = {}

    for idx, (spec, quota) in enumerate(zip(specs, quotas)):
        sampled, stats, sampled_hashes = _reservoir_sample_source(
            spec,
            quota=quota,
            rng=rng,
            split_filter=args.split_filter,
            mode=args.mode,
            first_turn_only=args.first_turn_only,
            min_prompt_chars=args.min_prompt_chars,
            max_prompt_chars=args.max_prompt_chars,
            max_response_chars=args.max_response_chars,
            category_filter=category_filter,
            deduplicate=args.deduplicate,
            exclude_hashes=global_sampled_hashes if args.deduplicate else None,
            tokenizer=tokenizer,
            max_prompt_tokens=args.max_prompt_tokens,
            max_total_tokens=args.max_total_tokens,
        )
        sampled_by_idx[idx] = sampled
        stats_by_idx[idx] = {**stats, "initial_quota": quota}
        if args.deduplicate:
            global_sampled_hashes.update(sampled_hashes)

    # Redistribute any shortfall from smaller datasets (e.g., CodeAlpaca-20K) proportionally
    # across non-exhausted sources so total output matches exact requested sample count.
    if total_samples > 0 and not args.no_redistribute_shortfall:
        while True:
            current_total = sum(len(v) for v in sampled_by_idx.values())
            shortfall = total_samples - current_total
            if shortfall <= 0:
                break
            refill_indices = [
                i
                for i, spec in enumerate(specs)
                if spec.count == 0
                and stats_by_idx[i]["valid_rows"] > len(sampled_by_idx[i])
            ]
            if not refill_indices:
                logger.warning(
                    "All sources exhausted at %d total valid samples (< requested %d).",
                    current_total,
                    total_samples,
                )
                break
            extra_alloc = _allocate_proportional_quotas(
                shortfall, [weights[i] for i in refill_indices]
            )
            progressed = False
            for i, extra in zip(refill_indices, extra_alloc):
                if extra <= 0:
                    continue
                target_q = min(len(sampled_by_idx[i]) + extra, stats_by_idx[i]["valid_rows"])
                if target_q <= len(sampled_by_idx[i]):
                    continue
                spec = specs[i]
                logger.info(
                    "[%s] Redistributing shortfall: resampling %d -> %d (available=%d)",
                    spec.name,
                    len(sampled_by_idx[i]),
                    target_q,
                    stats_by_idx[i]["valid_rows"],
                )
                other_hashes = (
                    {
                        _prompt_fingerprint(r["prompt"])
                        for j, recs in sampled_by_idx.items()
                        if j != i
                        for r in recs
                    }
                    if args.deduplicate
                    else None
                )
                sampled, stats, _ = _reservoir_sample_source(
                    spec,
                    quota=target_q,
                    rng=random.Random(args.seed + 1009 + i),
                    split_filter=args.split_filter,
                    mode=args.mode,
                    first_turn_only=args.first_turn_only,
                    min_prompt_chars=args.min_prompt_chars,
                    max_prompt_chars=args.max_prompt_chars,
                    max_response_chars=args.max_response_chars,
                    category_filter=category_filter,
                    deduplicate=args.deduplicate,
                    exclude_hashes=other_hashes,
                    tokenizer=tokenizer,
                    max_prompt_tokens=args.max_prompt_tokens,
                    max_total_tokens=args.max_total_tokens,
                )
                if len(sampled) > len(sampled_by_idx[i]):
                    progressed = True
                sampled_by_idx[i] = sampled
                stats_by_idx[i] = {
                    **stats,
                    "initial_quota": stats_by_idx[i]["initial_quota"],
                    "final_quota": target_q,
                }
            if not progressed:
                break

    combined: list[dict[str, Any]] = []
    per_source_stats: dict[str, dict[str, Any]] = {}
    final_total = sum(len(sampled_by_idx[i]) for i in range(len(specs)))
    for idx, spec in enumerate(specs):
        recs = sampled_by_idx[idx]
        st = stats_by_idx[idx]
        actual_pct = (100.0 * len(recs) / final_total) if final_total > 0 else 0.0
        per_source_stats[spec.name] = {
            **st,
            "target_ratio": round(weights[idx] / weight_total, 4),
            "actual_ratio": round(actual_pct / 100.0, 4),
        }
        logger.info(
            "[%s] raw=%d valid=%d sampled=%d (%.1f%%)",
            spec.name,
            st["raw_rows"],
            st["valid_rows"],
            len(recs),
            actual_pct,
        )
        combined.extend(recs)

    if not combined:
        raise RuntimeError("No valid records were sampled from any source.")

    if not args.no_shuffle:
        rng.shuffle(combined)

    if total_samples > 0 and len(combined) > total_samples:
        combined = combined[:total_samples]

    if args.val_samples > 0:
        if args.val_samples >= len(combined):
            raise ValueError(
                f"--val-samples={args.val_samples} must be < total sampled records ({len(combined)})"
            )
        val_raw = combined[: args.val_samples]
        train_raw = combined[args.val_samples :]
    else:
        val_raw = []
        train_raw = combined

    train_records = _assign_sample_ids(train_raw, prefix=args.id_prefix)
    _write_records(train_records, output_path, output_format)
    logger.info("Wrote %d training records to %s (%s)", len(train_records), output_path, output_format)

    val_path_str = None
    if val_raw and args.val_output:
        val_path = Path(args.val_output)
        val_fmt = args.output_format or (
            "parquet" if val_path.suffix.lower() in {".parquet", ".pq"} else "jsonl"
        )
        val_records = _assign_sample_ids(val_raw, prefix=f"{args.id_prefix}-val")
        _write_records(val_records, val_path, val_fmt)
        val_path_str = str(val_path)
        logger.info("Wrote %d validation records to %s (%s)", len(val_records), val_path, val_fmt)

    summary = {
        "preset": args.preset,
        "mode": args.mode,
        "seed": args.seed,
        "requested_samples": total_samples,
        "output": str(output_path),
        "output_format": output_format,
        "train_samples": len(train_records),
        "val_output": val_path_str,
        "val_samples": len(val_raw),
        "per_source": per_source_stats,
    }
    if args.summary_path:
        summary_path = Path(args.summary_path)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        logger.info("Wrote sampling summary to %s", summary_path)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
