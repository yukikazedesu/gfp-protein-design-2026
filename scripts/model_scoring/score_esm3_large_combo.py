#!/usr/bin/env python3
"""Score candidates with ESM3-large while masking all mutations simultaneously."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import re
import time
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs/scoring/esm3_large_combo"
DEFAULT_INPUT = ROOT / "data/private/candidates.csv"
DEFAULT_OUTPUT = OUT_DIR / "scores.csv"
DEFAULT_RANKED = OUT_DIR / "scores_ranked.csv"
DEFAULT_SUMMARY = OUT_DIR / "summary.json"
DEFAULT_REFERENCE = ROOT / "data/reference/sfgfp.txt"
AA20 = set("ACDEFGHIKLMNPQRSTVWY")
MUTATION_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$")
SCORE_FIELDS = [
    "esm3_large_combo_model",
    "esm3_large_combo_scoring",
    "esm3_large_combo_scored_positions",
    "esm3_large_combo_mut_sum_logp",
    "esm3_large_combo_mut_mean_logp",
    "esm3_large_combo_mut_mean_nll",
    "esm3_large_combo_mut_min_logp",
    "esm3_large_combo_wt_sum_logp",
    "esm3_large_combo_wt_mean_logp",
    "esm3_large_combo_delta_sum_vs_wt",
    "esm3_large_combo_delta_mean_vs_wt",
    "esm3_large_combo_delta_min_vs_wt",
    "esm3_large_combo_top1_match_count",
    "esm3_large_combo_top1_match_frac",
    "esm3_large_combo_worst_mutations_json",
    "esm3_large_combo_per_mutation_json",
]


class RetryableAPIError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--ranked-output-csv", type=Path, default=DEFAULT_RANKED)
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--reference-sequence", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--model", default="esm3-large-2024-03")
    parser.add_argument("--url", default="https://biohub.ai")
    parser.add_argument("--api-key-env", default="ESM3_API_KEY")
    parser.add_argument("--request-timeout", type=int, default=300)
    parser.add_argument("--max-attempts", type=int, default=12)
    parser.add_argument("--retry-base-seconds", type=float, default=20.0)
    parser.add_argument("--retry-max-seconds", type=float, default=240.0)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_reference(path: Path) -> str:
    sequence = "".join(path.read_text().split()).upper()
    if not sequence or set(sequence) - AA20:
        raise ValueError(f"Invalid reference sequence: {path}")
    return sequence


def parse_mutations(text: str) -> list[tuple[str, int, str]]:
    mutations = []
    positions = set()
    for token in text.replace(",", " ").split():
        match = MUTATION_RE.fullmatch(token)
        if not match:
            raise ValueError(f"Cannot parse mutation token: {token!r}")
        wt_aa, pos_text, new_aa = match.groups()
        pos = int(pos_text)
        if pos in positions:
            raise ValueError(f"Duplicate mutation position in {text!r}: {pos}")
        positions.add(pos)
        if wt_aa != new_aa:
            mutations.append((wt_aa, pos, new_aa))
    if not mutations:
        raise ValueError(f"No mutation found in {text!r}")
    return mutations


def read_and_validate(args: argparse.Namespace, reference: str):
    with args.input_csv.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fields = reader.fieldnames or []
    required = {"variant_id", "sequence", "mutation_code"}
    if missing := sorted(required - set(fields)):
        raise ValueError(f"Missing required columns: {missing}")
    if args.max_rows is not None:
        rows = rows[: args.max_rows]
    if not rows:
        raise ValueError("No input rows selected")

    mutations_by_id = {}
    seen_ids = set()
    for row in rows:
        row_id = row["variant_id"]
        sequence = row["sequence"].strip().upper()
        if row_id in seen_ids:
            raise ValueError(f"Duplicate variant_id: {row_id}")
        seen_ids.add(row_id)
        if len(sequence) != len(reference) or set(sequence) - AA20:
            raise ValueError(f"{row_id} has an invalid sequence")
        mutations = parse_mutations(row["mutation_code"])
        for wt_aa, pos, new_aa in mutations:
            if not 1 <= pos <= len(reference):
                raise ValueError(f"{row_id}: mutation position {pos} out of range")
            if reference[pos - 1] != wt_aa or sequence[pos - 1] != new_aa:
                raise ValueError(f"{row_id}: mutation {wt_aa}{pos}{new_aa} disagrees with sequences")
        mutations_by_id[row_id] = mutations
    return rows, fields, mutations_by_id


def get_api_key(args: argparse.Namespace) -> str:
    value = os.environ.get(args.api_key_env, "")
    if not value:
        raise ValueError(f"Set {args.api_key_env} before running ESM3-large scoring")
    if not value.isascii() or value[:1] in {"'", '"'} or value[-1:] in {"'", '"'}:
        raise ValueError(f"{args.api_key_env} contains invalid quote or non-ASCII characters")
    return value


def error_details(value) -> tuple[int | None, str]:
    code = getattr(value, "error_code", None)
    message = str(getattr(value, "error_msg", value))
    return code, message


def is_retryable(value) -> bool:
    if isinstance(value, RetryableAPIError):
        return True
    code, message = error_details(value)
    if code in {429, 500, 502, 503, 504}:
        return True
    text = message.lower()
    return any(term in text for term in ("timeout", "timed out", "connection", "ssl", "eof", "temporarily"))


def raise_if_api_error(value) -> None:
    from esm.sdk.api import ESMProteinError

    if isinstance(value, ESMProteinError):
        code, message = error_details(value)
        raise RuntimeError(f"ESM API error {code}: {message}")


def request_logits(client, masked: str, args: argparse.Namespace, row_id: str):
    from esm.sdk.api import ESMProtein, LogitsConfig

    protein = ESMProtein(sequence=masked)
    for attempt in range(1, args.max_attempts + 1):
        try:
            tensor = client.encode(protein)
            if is_retryable(tensor) and attempt < args.max_attempts:
                raise RetryableAPIError(error_details(tensor)[1])
            raise_if_api_error(tensor)
            output = client.logits(tensor, LogitsConfig(sequence=True))
            if is_retryable(output) and attempt < args.max_attempts:
                raise RetryableAPIError(error_details(output)[1])
            raise_if_api_error(output)
            return output.logits.sequence
        except Exception as exc:
            if not is_retryable(exc) or attempt == args.max_attempts:
                raise
            delay = min(args.retry_max_seconds, args.retry_base_seconds * 2 ** (attempt - 1))
            delay += random.uniform(0, min(5.0, delay * 0.1))
            logging.warning("retry row=%s attempt=%d/%d sleep=%.1fs error=%r", row_id, attempt, args.max_attempts, delay, exc)
            time.sleep(delay)
    raise RuntimeError(f"Failed to score {row_id}")


def score_row(row, mutations, client, tokenizer, args):
    import torch

    sequence = row["sequence"].strip().upper()
    chars = list(sequence)
    for _, pos, _ in mutations:
        chars[pos - 1] = "_"
    logits = request_logits(client, "".join(chars), args, row["variant_id"])
    if logits.ndim == 3:
        logits = logits[0]
    if logits.ndim != 2:
        raise ValueError(f"Unexpected logits shape for {row['variant_id']}: {tuple(logits.shape)}")

    details = []
    for wt_aa, pos, new_aa in mutations:
        log_probs = torch.log_softmax(logits[pos].float(), dim=-1)
        new_logp = float(log_probs[tokenizer.convert_tokens_to_ids(new_aa)].item())
        wt_logp = float(log_probs[tokenizer.convert_tokens_to_ids(wt_aa)].item())
        top_id = int(torch.argmax(log_probs).item())
        details.append({
            "mutation": f"{wt_aa}{pos}{new_aa}", "pos": pos, "wt_aa": wt_aa, "new_aa": new_aa,
            "new_logp": new_logp, "wt_logp": wt_logp, "delta_new_minus_wt": new_logp - wt_logp,
            "top_token": str(tokenizer.convert_ids_to_tokens(top_id)), "top_logp": float(log_probs[top_id].item()),
        })

    new = [item["new_logp"] for item in details]
    wt = [item["wt_logp"] for item in details]
    delta = [item["delta_new_minus_wt"] for item in details]
    result = dict(row)
    result.update({
        "esm3_large_combo_model": args.model,
        "esm3_large_combo_scoring": "all_mutated_positions_masked_simultaneously",
        "esm3_large_combo_scored_positions": len(details),
        "esm3_large_combo_mut_sum_logp": f"{sum(new):.6f}",
        "esm3_large_combo_mut_mean_logp": f"{mean(new):.6f}",
        "esm3_large_combo_mut_mean_nll": f"{-mean(new):.6f}",
        "esm3_large_combo_mut_min_logp": f"{min(new):.6f}",
        "esm3_large_combo_wt_sum_logp": f"{sum(wt):.6f}",
        "esm3_large_combo_wt_mean_logp": f"{mean(wt):.6f}",
        "esm3_large_combo_delta_sum_vs_wt": f"{sum(delta):.6f}",
        "esm3_large_combo_delta_mean_vs_wt": f"{mean(delta):.6f}",
        "esm3_large_combo_delta_min_vs_wt": f"{min(delta):.6f}",
        "esm3_large_combo_top1_match_count": sum(item["top_token"] == item["new_aa"] for item in details),
        "esm3_large_combo_top1_match_frac": f"{sum(item['top_token'] == item['new_aa'] for item in details) / len(details):.6f}",
        "esm3_large_combo_worst_mutations_json": json.dumps(sorted(details, key=lambda x: x["delta_new_minus_wt"])[:5], sort_keys=True),
        "esm3_large_combo_per_mutation_json": json.dumps(details, sort_keys=True),
    })
    return result


def finish_outputs(args: argparse.Namespace, total_selected: int, total_positions: int) -> None:
    import pandas as pd

    df = pd.read_csv(args.output_csv)
    df = df.sort_values(
        ["esm3_large_combo_delta_mean_vs_wt", "esm3_large_combo_delta_min_vs_wt", "esm3_large_combo_mut_mean_nll", "variant_id"],
        ascending=[False, False, True, True], kind="stable",
    ).reset_index(drop=True)
    df.insert(0, "esm3_large_combo_rank", range(1, len(df) + 1))
    df["esm3_large_combo_percentile"] = (len(df) - df.index) / len(df)
    args.ranked_output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.ranked_output_csv, index=False)
    summary = {
        "scoring": "one API request per candidate; all mutated positions masked simultaneously",
        "model": args.model,
        "input_csv": str(args.input_csv),
        "output_csv": str(args.output_csv),
        "ranked_output_csv": str(args.ranked_output_csv),
        "rows_selected_this_run": total_selected,
        "rows_in_output": len(df),
        "mutated_positions_selected_this_run": total_positions,
    }
    args.summary_json.write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    if args.resume and args.overwrite:
        raise ValueError("Use only one of --resume and --overwrite")
    reference = read_reference(args.reference_sequence)
    rows, input_fields, mutations_by_id = read_and_validate(args, reference)
    total_positions = sum(len(value) for value in mutations_by_id.values())
    logging.info("rows=%d api_calls=%d scored_positions=%d", len(rows), len(rows), total_positions)
    if args.dry_run:
        logging.info("dry_run=true; no API requests submitted")
        return

    if args.output_csv.exists() and args.overwrite:
        args.output_csv.unlink()
    if args.output_csv.exists() and not args.resume:
        raise FileExistsError(f"{args.output_csv} exists; use --resume or --overwrite")
    done = set()
    if args.output_csv.exists():
        with args.output_csv.open(newline="") as handle:
            done = {row["variant_id"] for row in csv.DictReader(handle)}

    import esm.sdk
    from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer

    client = esm.sdk.client(args.model, url=args.url, token=get_api_key(args), request_timeout=args.request_timeout)
    tokenizer = EsmSequenceTokenizer()
    output_fields = list(dict.fromkeys(input_fields + SCORE_FIELDS))
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    append = args.output_csv.exists()
    try:
        with args.output_csv.open("a" if append else "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=output_fields)
            if not append:
                writer.writeheader()
            for index, row in enumerate(rows, 1):
                row_id = row["variant_id"]
                if row_id in done:
                    logging.info("skip_existing=%s row=%d/%d", row_id, index, len(rows))
                    continue
                logging.info("scoring=%s row=%d/%d mutations=%d", row_id, index, len(rows), len(mutations_by_id[row_id]))
                writer.writerow(score_row(row, mutations_by_id[row_id], client, tokenizer, args))
                handle.flush()
                if args.sleep_seconds > 0:
                    time.sleep(args.sleep_seconds)
    finally:
        close = getattr(client, "close", None)
        if close:
            close()
    finish_outputs(args, len(rows), total_positions)
    logging.info("done output=%s", args.ranked_output_csv)


if __name__ == "__main__":
    main()
