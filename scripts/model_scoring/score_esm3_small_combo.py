#!/usr/bin/env python3
"""Score candidates with local ESM3-small by masking all mutated positions together."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
from pathlib import Path
from statistics import mean


MUTATION_RE = re.compile(r"^([A-Z])([0-9]+)([A-Z])$")
ESM_COMBO_FIELDS = [
    "esm3_combo_model",
    "esm3_combo_scoring",
    "esm3_combo_scored_positions",
    "esm3_combo_mut_logp_sum",
    "esm3_combo_mut_mean_logp",
    "esm3_combo_mut_mean_nll",
    "esm3_combo_mut_min_logp",
    "esm3_combo_delta_vs_wt_sum",
    "esm3_combo_delta_vs_wt_mean",
    "esm3_combo_delta_vs_wt_min",
    "esm3_combo_top1_match_count",
    "esm3_combo_top1_match_frac",
    "esm3_combo_worst_mutations_json",
    "esm3_combo_per_mutation_json",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--ranked-output-csv", type=Path, required=True)
    parser.add_argument("--model", default="esm3_sm_open_v1")
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None)
    parser.add_argument("--sequence-col", default="sequence")
    parser.add_argument("--id-col", default="variant_id")
    parser.add_argument("--mutations-col", default="mutation_code")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def parse_mutations(text: object) -> list[tuple[str, int, str]]:
    value = str(text or "").strip()
    if not value or value == "WT" or value.lower() == "nan":
        return []
    mutations = []
    for token in value.replace(",", " ").split():
        match = MUTATION_RE.match(token)
        if not match:
            raise ValueError(f"Cannot parse mutation token {token!r} from {text!r}")
        wt_aa, pos_text, new_aa = match.groups()
        mutations.append((wt_aa, int(pos_text), new_aa))
    return mutations


def read_rows(path: Path, max_rows: int | None) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = reader.fieldnames or []
    if max_rows is not None:
        rows = rows[:max_rows]
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows, fieldnames


def validate_row(row: dict[str, str], args: argparse.Namespace) -> list[tuple[str, int, str]]:
    for col in [args.id_col, args.sequence_col, args.mutations_col]:
        if col not in row:
            raise ValueError(f"Missing required column {col!r}")
    sequence = row[args.sequence_col].strip().upper()
    if len(sequence) != 238:
        raise ValueError(f"{row[args.id_col]} length {len(sequence)} != 238")
    mutations = parse_mutations(row[args.mutations_col])
    for wt_aa, pos, new_aa in mutations:
        if not 1 <= pos <= len(sequence):
            raise ValueError(f"{row[args.id_col]} mutation {wt_aa}{pos}{new_aa} out of range")
        if sequence[pos - 1] != new_aa:
            raise ValueError(
                f"{row[args.id_col]} mutation {wt_aa}{pos}{new_aa} does not match sequence; "
                f"found {sequence[pos - 1]}"
            )
    return mutations


def load_local_esm3(model_name: str, device_name: str | None):
    import torch
    from esm.models.esm3 import ESM3

    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    logging.info("loading_local_esm3 model=%s device=%s", model_name, device)
    logging.info(
        "hf_cache_env HF_HOME=%s HF_HUB_CACHE=%s HF_HUB_OFFLINE=%s",
        os.environ.get("HF_HOME", ""),
        os.environ.get("HF_HUB_CACHE", ""),
        os.environ.get("HF_HUB_OFFLINE", ""),
    )
    return ESM3.from_pretrained(model_name, device=device).eval()


def raise_if_esm_error(value) -> None:
    from esm.sdk.api import ESMProteinError

    if isinstance(value, ESMProteinError):
        raise RuntimeError(f"ESM error {value.error_code}: {value.error_msg}")


def score_combo(
    row: dict[str, str],
    mutations: list[tuple[str, int, str]],
    client,
    tokenizer,
    args: argparse.Namespace,
) -> dict[str, str]:
    if not mutations:
        out = dict(row)
        out.update({field: "" for field in ESM_COMBO_FIELDS})
        out["esm3_combo_model"] = args.model
        out["esm3_combo_scoring"] = "all_mutated_positions_masked_together"
        out["esm3_combo_scored_positions"] = "0"
        out["esm3_combo_per_mutation_json"] = "[]"
        out["esm3_combo_worst_mutations_json"] = "[]"
        return out

    import torch
    from esm.sdk.api import ESMProtein, LogitsConfig

    sequence = row[args.sequence_col].strip().upper()
    masked = list(sequence)
    for _, pos, _ in mutations:
        masked[pos - 1] = "_"
    protein = ESMProtein(sequence="".join(masked))
    protein_tensor = client.encode(protein)
    raise_if_esm_error(protein_tensor)
    output = client.logits(protein_tensor, LogitsConfig(sequence=True))
    raise_if_esm_error(output)

    logits = output.logits.sequence
    if logits.ndim == 3:
        if logits.shape[0] != 1:
            raise ValueError(f"Unexpected logits batch shape: {tuple(logits.shape)}")
        logits = logits[0]
    if logits.ndim != 2:
        raise ValueError(f"Unexpected sequence logits shape: {tuple(logits.shape)}")

    aa_cache: dict[str, int] = {}

    def token_id(aa: str) -> int:
        if aa not in aa_cache:
            aa_cache[aa] = int(tokenizer.convert_tokens_to_ids(aa))
        return aa_cache[aa]

    per_mutation = []
    for wt_aa, pos, new_aa in mutations:
        log_probs = torch.log_softmax(logits[pos].float(), dim=-1)
        new_logp = float(log_probs[token_id(new_aa)].item())
        wt_logp = float(log_probs[token_id(wt_aa)].item())
        top_id = int(torch.argmax(log_probs).item())
        per_mutation.append(
            {
                "mutation": f"{wt_aa}{pos}{new_aa}",
                "pos": pos,
                "wt_aa": wt_aa,
                "new_aa": new_aa,
                "new_logp": new_logp,
                "wt_logp": wt_logp,
                "delta_new_minus_wt": new_logp - wt_logp,
                "top_token": str(tokenizer.convert_ids_to_tokens(top_id)),
                "top_logp": float(log_probs[top_id].item()),
            }
        )

    new_logps = [float(item["new_logp"]) for item in per_mutation]
    deltas = [float(item["delta_new_minus_wt"]) for item in per_mutation]
    top1_matches = [item for item in per_mutation if item["top_token"] == item["new_aa"]]
    worst = sorted(per_mutation, key=lambda item: float(item["delta_new_minus_wt"]))[:5]

    out = dict(row)
    out.update(
        {
            "esm3_combo_model": args.model,
            "esm3_combo_scoring": "all_mutated_positions_masked_together",
            "esm3_combo_scored_positions": str(len(per_mutation)),
            "esm3_combo_mut_logp_sum": f"{sum(new_logps):.6f}",
            "esm3_combo_mut_mean_logp": f"{mean(new_logps):.6f}",
            "esm3_combo_mut_mean_nll": f"{-mean(new_logps):.6f}",
            "esm3_combo_mut_min_logp": f"{min(new_logps):.6f}",
            "esm3_combo_delta_vs_wt_sum": f"{sum(deltas):.6f}",
            "esm3_combo_delta_vs_wt_mean": f"{mean(deltas):.6f}",
            "esm3_combo_delta_vs_wt_min": f"{min(deltas):.6f}",
            "esm3_combo_top1_match_count": str(len(top1_matches)),
            "esm3_combo_top1_match_frac": f"{len(top1_matches) / len(per_mutation):.6f}",
            "esm3_combo_worst_mutations_json": json.dumps(worst, sort_keys=True),
            "esm3_combo_per_mutation_json": json.dumps(per_mutation, sort_keys=True),
        }
    )
    return out


def existing_ids(path: Path, id_col: str) -> set[str]:
    if not path.exists():
        return set()
    with path.open(newline="") as handle:
        return {row[id_col] for row in csv.DictReader(handle) if row.get(id_col)}


def unique_fields(fields: list[str]) -> list[str]:
    seen = set()
    out = []
    for field in fields:
        if field not in seen:
            out.append(field)
            seen.add(field)
    return out


def write_ranked_copy(output_csv: Path, ranked_output_csv: Path, id_col: str) -> None:
    with output_csv.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = reader.fieldnames or []
    if not rows:
        return

    def sort_key(row: dict[str, str]):
        delta = row.get("esm3_combo_delta_vs_wt_mean", "")
        nll = row.get("esm3_combo_mut_mean_nll", "")
        delta_value = float(delta) if delta else float("-inf")
        nll_value = float(nll) if nll else float("inf")
        return (-delta_value, nll_value, row.get(id_col, ""))

    rows.sort(key=sort_key)
    total = len(rows)
    ranked_fields = unique_fields(fieldnames + ["esm3_combo_relative_rank", "esm3_combo_relative_percentile"])
    for idx, row in enumerate(rows, start=1):
        row["esm3_combo_relative_rank"] = str(idx)
        row["esm3_combo_relative_percentile"] = f"{(total - idx + 1) / total:.6f}"

    ranked_output_csv.parent.mkdir(parents=True, exist_ok=True)
    with ranked_output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ranked_fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    rows, input_fields = read_rows(args.input_csv, args.max_rows)
    mutations_by_id = {row[args.id_col]: validate_row(row, args) for row in rows}
    total_positions = sum(len(mutations) for mutations in mutations_by_id.values())

    logging.info("input_csv=%s rows=%d total_mutated_positions=%d", args.input_csv, len(rows), total_positions)
    logging.info("output_csv=%s ranked_output_csv=%s", args.output_csv, args.ranked_output_csv)
    if args.dry_run:
        logging.info("dry_run=true")
        return

    if args.output_csv.exists() and args.overwrite:
        args.output_csv.unlink()
    if args.ranked_output_csv.exists() and args.overwrite:
        args.ranked_output_csv.unlink()
    if args.output_csv.exists() and not args.resume:
        raise FileExistsError(f"{args.output_csv} exists. Use --resume or --overwrite.")

    done_ids = existing_ids(args.output_csv, args.id_col) if args.resume else set()
    output_fields = unique_fields(input_fields + ESM_COMBO_FIELDS)

    from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer

    tokenizer = EsmSequenceTokenizer()
    client = load_local_esm3(args.model, args.device)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    append = args.output_csv.exists() and args.resume
    with args.output_csv.open("a" if append else "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fields)
        if not append:
            writer.writeheader()
        for idx, row in enumerate(rows, start=1):
            row_id = row[args.id_col]
            if row_id in done_ids:
                logging.info("skip_existing=%s row=%d/%d", row_id, idx, len(rows))
                continue
            logging.info("scoring=%s row=%d/%d mutations=%d", row_id, idx, len(rows), len(mutations_by_id[row_id]))
            writer.writerow(score_combo(row, mutations_by_id[row_id], client, tokenizer, args))
            handle.flush()
            done_ids.add(row_id)

    write_ranked_copy(args.output_csv, args.ranked_output_csv, args.id_col)
    logging.info("done output_csv=%s ranked_output_csv=%s", args.output_csv, args.ranked_output_csv)


if __name__ == "__main__":
    main()
