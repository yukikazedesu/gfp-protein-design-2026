#!/usr/bin/env python3
"""Generate ESM3-large sequence completions for masked sfGFP positions."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_API_URL = "https://biohub.ai"
AA20 = set("ACDEFGHIKLMNPQRSTVWY")
RESULT_FIELDS = [
    "generation_id",
    "task_id",
    "group_id",
    "sample_index",
    "model",
    "track",
    "num_steps",
    "temperature",
    "top_p",
    "mask_positions",
    "mask_width",
    "masked_residues",
    "mutation_code",
    "num_mutations_vs_wt",
    "sequence",
    "status",
    "error",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks-csv", type=Path, default=Path("mask_tasks.csv"))
    parser.add_argument("--output-csv", type=Path, default=Path("esm3_mask_raw_results.csv"))
    parser.add_argument("--unique-output-csv", type=Path, default=Path("esm3_mask_unique_sequences.csv"))
    parser.add_argument("--unique-output-fasta", type=Path, default=Path("esm3_mask_unique_sequences.fasta"))
    parser.add_argument("--api-key-env", default="ESM3_API_KEY")
    parser.add_argument("--model", default="esm3-large-2024-03")
    parser.add_argument("--url", default=DEFAULT_API_URL)
    parser.add_argument("--num-steps", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--no-temperature-annealing", action="store_true")
    parser.add_argument(
        "--forbid-mask-wt",
        action="store_true",
        help="Forbid the WT residue ids observed at the masked positions for this task.",
    )
    parser.add_argument("--request-timeout", type=int, default=300)
    parser.add_argument("--sdk-min-retry-wait", type=int, default=1)
    parser.add_argument("--sdk-max-retry-wait", type=int, default=2)
    parser.add_argument("--sdk-max-retry-attempts", type=int, default=1)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--max-attempts", type=int, default=8)
    parser.add_argument("--retry-base-seconds", type=float, default=10.0)
    parser.add_argument("--retry-max-seconds", type=float, default=180.0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--max-samples-per-task", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-cys", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def validate_api_key(api_key: str) -> None:
    if not api_key:
        raise ValueError("ESM3 API key environment variable is empty")
    if not api_key.isascii():
        bad = " ".join(f"U+{ord(char):04X}" for char in sorted({c for c in api_key if not c.isascii()}))
        raise ValueError(f"ESM3 API key contains non-ASCII character(s): {bad}")
    if api_key[0] in {"'", '"'} or api_key[-1] in {"'", '"'}:
        raise ValueError("ESM3 API key appears to include quote characters in the value")


def read_tasks(args: argparse.Namespace) -> list[dict[str, str]]:
    with args.tasks_csv.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No tasks found in {args.tasks_csv}")
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("--shard-index must be in [0, num_shards)")
    rows = [row for idx, row in enumerate(rows) if idx % args.num_shards == args.shard_index]
    if args.max_tasks is not None:
        rows = rows[: args.max_tasks]
    if not rows:
        raise ValueError("No tasks selected after shard/max-task filtering")
    return rows


def raise_if_esm_error(value) -> None:
    from esm.sdk.api import ESMProteinError

    if isinstance(value, ESMProteinError):
        if value.error_code == 451:
            raise RuntimeError(
                "Biohub returned HTTP 451. Check account/model access, API key, and model permissions."
            )
        raise RuntimeError(f"ESM API error {value.error_code}: {value.error_msg}")


def is_retryable_error(value) -> bool:
    from esm.sdk.api import ESMProteinError

    if isinstance(value, ESMProteinError):
        msg = str(value.error_msg or "").lower()
        return value.error_code in {429, 500, 502, 503, 504} and any(
            text in msg
            for text in (
                "ssl",
                "eof",
                "timeout",
                "timed out",
                "connection",
                "failed to submit request",
                "temporarily",
                "rate",
            )
        )
    if isinstance(value, Exception):
        msg = str(value).lower()
        return any(
            text in msg
            for text in (
                "ssl",
                "eof",
                "timeout",
                "timed out",
                "connection",
                "failed to submit request",
                "temporarily",
            )
        )
    return False


def error_text(value) -> str:
    from esm.sdk.api import ESMProteinError

    if isinstance(value, ESMProteinError):
        return f"ESM API error {value.error_code}: {value.error_msg}"
    return repr(value)


def retry_sleep_seconds(args: argparse.Namespace, attempt: int) -> float:
    delay = min(args.retry_max_seconds, args.retry_base_seconds * (2 ** (attempt - 1)))
    return delay + random.uniform(0.0, min(3.0, delay * 0.1))


def load_client(args: argparse.Namespace):
    from esm.sdk.forge import ESM3ForgeInferenceClient

    api_key = os.environ.get(args.api_key_env, "")
    validate_api_key(api_key)
    if args.sdk_max_retry_attempts < 1:
        raise ValueError("--sdk-max-retry-attempts must be >= 1")
    logging.info(
        "api_url=%s model=%s request_timeout=%s sdk_retry_attempts=%s sdk_retry_wait=%s-%s",
        args.url,
        args.model,
        args.request_timeout,
        args.sdk_max_retry_attempts,
        args.sdk_min_retry_wait,
        args.sdk_max_retry_wait,
    )
    return ESM3ForgeInferenceClient(
        args.model,
        url=args.url,
        token=api_key,
        request_timeout=args.request_timeout,
        min_retry_wait=args.sdk_min_retry_wait,
        max_retry_wait=args.sdk_max_retry_wait,
        max_retry_attempts=args.sdk_max_retry_attempts,
    )


def completed_keys(path: Path) -> set[tuple[str, int]]:
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with path.open(newline="") as handle:
        rows = csv.DictReader(handle)
        return {(row["task_id"], int(row["sample_index"])) for row in rows if row.get("status") == "ok"}


def parse_positions(text: str) -> list[int]:
    return [int(x) for x in str(text).split(",") if x]


def sequence_token_ids(residues: list[str]) -> list[int]:
    from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer

    tokenizer = EsmSequenceTokenizer()
    ids = []
    for residue in residues:
        token_id = tokenizer.convert_tokens_to_ids(residue)
        if not isinstance(token_id, int):
            raise ValueError(f"Could not map residue {residue!r} to a token id")
        ids.append(token_id)
    return sorted(set(ids))


def wt_mask_invalid_ids(base: str, positions: list[int]) -> list[int]:
    ids = []
    for pos in positions:
        ids.extend(sequence_token_ids([base[pos - 1]]))
    return sorted(set(ids))


def mutation_code(base: str, sequence: str, positions: list[int]) -> tuple[str, str]:
    muts = []
    residues = []
    for pos in positions:
        wt = base[pos - 1]
        new = sequence[pos - 1]
        residues.append(new)
        if new != wt:
            muts.append(f"{wt}{pos}{new}")
    return ",".join(muts) if muts else "WT", "".join(residues)


def validate_sequence(base: str, sequence: str, positions: list[int], allow_cys: bool) -> None:
    if len(sequence) != len(base):
        raise ValueError(f"Generated sequence length {len(sequence)} != base length {len(base)}")
    bad = sorted(set(sequence) - AA20)
    if bad:
        raise ValueError(f"Generated sequence contains non-canonical residues: {bad}")
    mask_positions = set(positions)
    changed_nonmask = [idx + 1 for idx, (a, b) in enumerate(zip(base, sequence)) if a != b and idx + 1 not in mask_positions]
    if changed_nonmask:
        raise ValueError(f"Generated sequence changed non-masked positions: {changed_nonmask[:20]}")
    if not allow_cys and any(sequence[pos - 1] == "C" for pos in positions):
        raise ValueError("Generated masked residue contains Cys; rerun with --allow-cys to keep these")


def generate_one(client, row: dict[str, str], sample_index: int, args: argparse.Namespace) -> dict[str, str]:
    from esm.sdk.api import ESMProtein, GenerationConfig

    task_id = row["task_id"]
    positions = parse_positions(row["mask_positions"])
    base_sequence = row["base_sequence"].strip()
    masked = row["masked_sequence"].strip()
    if len(masked) != len(base_sequence):
        raise ValueError(f"{task_id} masked sequence length mismatch")
    if masked.count("_") != len(positions):
        raise ValueError(f"{task_id} mask count does not match mask_positions")

    invalid_ids = wt_mask_invalid_ids(base_sequence, positions) if args.forbid_mask_wt else []
    if not args.allow_cys:
        invalid_ids = sorted(set(invalid_ids) | set(sequence_token_ids(["C"])))
    if invalid_ids:
        logging.info(
            "sequence_invalid_ids task_id=%s positions=%s invalid_ids=%s forbid_mask_wt=%s allow_cys=%s",
            task_id,
            positions,
            invalid_ids,
            args.forbid_mask_wt,
            args.allow_cys,
        )

    config = GenerationConfig(
        track="sequence",
        invalid_ids=invalid_ids,
        num_steps=args.num_steps,
        temperature=args.temperature,
        temperature_annealing=not args.no_temperature_annealing,
        top_p=args.top_p,
    )
    protein = ESMProtein(sequence=masked)
    generated = None
    for attempt in range(1, args.max_attempts + 1):
        try:
            generated = client.generate(protein, config)
            if is_retryable_error(generated) and attempt < args.max_attempts:
                delay = retry_sleep_seconds(args, attempt)
                logging.warning(
                    "retryable_generate_error task_id=%s sample=%d attempt=%d/%d sleep=%.1fs error=%s",
                    task_id,
                    sample_index,
                    attempt,
                    args.max_attempts,
                    delay,
                    error_text(generated),
                )
                time.sleep(delay)
                continue
            raise_if_esm_error(generated)
            break
        except Exception as exc:
            if is_retryable_error(exc) and attempt < args.max_attempts:
                delay = retry_sleep_seconds(args, attempt)
                logging.warning(
                    "retryable_exception task_id=%s sample=%d attempt=%d/%d sleep=%.1fs error=%r",
                    task_id,
                    sample_index,
                    attempt,
                    args.max_attempts,
                    delay,
                    exc,
                )
                time.sleep(delay)
                continue
            raise
    if generated is None or not generated.sequence:
        raise RuntimeError(f"ESM3 returned no sequence for {task_id} sample {sample_index}")

    sequence = generated.sequence
    validate_sequence(base_sequence, sequence, positions, args.allow_cys)
    muts, masked_residues = mutation_code(base_sequence, sequence, positions)
    return {
        "generation_id": f"{task_id}_sample{sample_index:05d}",
        "task_id": task_id,
        "group_id": row["group_id"],
        "sample_index": str(sample_index),
        "model": args.model,
        "track": "sequence",
        "num_steps": str(args.num_steps),
        "temperature": str(args.temperature),
        "top_p": str(args.top_p),
        "mask_positions": row["mask_positions"],
        "mask_width": row["mask_width"],
        "masked_residues": masked_residues,
        "mutation_code": muts,
        "num_mutations_vs_wt": str(0 if muts == "WT" else len(muts.split(","))),
        "sequence": sequence,
        "status": "ok",
        "error": "",
    }


def write_unique_outputs(raw_csv: Path, unique_csv: Path, unique_fasta: Path) -> None:
    import pandas as pd

    if not raw_csv.exists() or raw_csv.stat().st_size == 0:
        return
    df = pd.read_csv(raw_csv, low_memory=False)
    ok = df[df["status"].eq("ok")].copy()
    if ok.empty:
        return
    ok = ok.sort_values(["task_id", "sample_index"]).drop_duplicates("sequence", keep="first")
    ok.to_csv(unique_csv, index=False)
    with unique_fasta.open("w") as handle:
        for row in ok.itertuples(index=False):
            handle.write(f">{row.generation_id}|{row.group_id}|{row.mutation_code}\n")
            seq = str(row.sequence)
            for start in range(0, len(seq), 80):
                handle.write(seq[start : start + 80] + "\n")


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if args.overwrite:
        for path in (args.output_csv, args.unique_output_csv, args.unique_output_fasta):
            if path.exists():
                path.unlink()
    if args.output_csv.exists() and not args.resume and not args.overwrite:
        raise FileExistsError(f"{args.output_csv} exists; use --resume or --overwrite")

    tasks = read_tasks(args)
    total_requested = sum(
        min(int(row["samples_per_task"]), args.max_samples_per_task or int(row["samples_per_task"]))
        for row in tasks
    )
    logging.info(
        "selected_tasks=%d requested_generations=%d shard=%d/%d",
        len(tasks),
        total_requested,
        args.shard_index,
        args.num_shards,
    )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "tasks": len(tasks),
                    "requested_generations": total_requested,
                    "num_shards": args.num_shards,
                    "shard_index": args.shard_index,
                    "output_csv": str(args.output_csv),
                },
                indent=2,
            )
        )
        return

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    done = completed_keys(args.output_csv) if args.resume else set()
    client = load_client(args)
    write_header = not args.output_csv.exists() or args.output_csv.stat().st_size == 0

    with args.output_csv.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        if write_header:
            writer.writeheader()
        n_done = 0
        for row in tasks:
            samples = int(row["samples_per_task"])
            if args.max_samples_per_task is not None:
                samples = min(samples, args.max_samples_per_task)
            for sample_index in range(1, samples + 1):
                if (row["task_id"], sample_index) in done:
                    continue
                try:
                    result = generate_one(client, row, sample_index, args)
                except Exception as exc:
                    logging.exception("generation_failed task_id=%s sample=%d", row["task_id"], sample_index)
                    result = {
                        "generation_id": f"{row['task_id']}_sample{sample_index:05d}",
                        "task_id": row["task_id"],
                        "group_id": row["group_id"],
                        "sample_index": str(sample_index),
                        "model": args.model,
                        "track": "sequence",
                        "num_steps": str(args.num_steps),
                        "temperature": str(args.temperature),
                        "top_p": str(args.top_p),
                        "mask_positions": row["mask_positions"],
                        "mask_width": row["mask_width"],
                        "masked_residues": "",
                        "mutation_code": "",
                        "num_mutations_vs_wt": "",
                        "sequence": "",
                        "status": "error",
                        "error": repr(exc),
                    }
                writer.writerow(result)
                handle.flush()
                n_done += 1
                if n_done % 25 == 0:
                    logging.info("generated_or_logged=%d latest_task=%s", n_done, row["task_id"])
                if args.sleep_seconds > 0:
                    time.sleep(args.sleep_seconds)

    write_unique_outputs(args.output_csv, args.unique_output_csv, args.unique_output_fasta)


if __name__ == "__main__":
    main()
