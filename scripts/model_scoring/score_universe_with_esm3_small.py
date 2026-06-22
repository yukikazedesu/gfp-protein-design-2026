#!/usr/bin/env python3
"""Score universe variants with local ESM3-small masked-position likelihoods."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
from pathlib import Path
from statistics import mean


MUTATION_RE = re.compile(r"^([A-Z])([0-9]+)([A-Z])$")
ESM_FIELDS = [
    "esm3_model",
    "esm3_scoring",
    "esm3_scored_positions",
    "esm3_mut_mean_logp",
    "esm3_mut_mean_nll",
    "esm3_mut_min_logp",
    "esm3_mut_mean_delta_vs_wt",
    "esm3_mut_min_delta_vs_wt",
    "esm3_mut_top1_match_count",
    "esm3_mut_top1_match_frac",
    "esm3_worst_mutations_json",
    "esm3_per_mutation_json",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, default=Path("data/private/candidates.csv"))
    parser.add_argument("--group", default=None, help="Universe group name, e.g. 100_103_106_130_136.")
    parser.add_argument("--universe-root", type=Path, default=Path("outputs/generation/conservative"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/scoring/esm3_small"))
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--ranked-output-csv", type=Path, default=None)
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


def infer_paths(args: argparse.Namespace) -> tuple[Path, Path, Path, str]:
    if args.group:
        input_csv = args.universe_root / args.group / f"{args.group}_universe.csv"
        label = args.group
    elif args.input_csv is not None:
        input_csv = args.input_csv
        label = args.group or input_csv.stem.replace("_universe", "")
    else:
        raise ValueError("Provide --group or --input-csv.")

    if not input_csv.exists():
        raise FileNotFoundError(f"Missing input CSV: {input_csv}")

    output_csv = args.output_csv or args.output_dir / f"{label}_esm3_small_mutation_plausibility.csv"
    ranked_output_csv = (
        args.ranked_output_csv
        or args.output_dir / f"{label}_esm3_small_mutation_plausibility_ranked.csv"
    )
    return input_csv, output_csv, ranked_output_csv, label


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


def parse_mutations(text: str) -> list[tuple[str, int, str]]:
    value = str(text or "").strip()
    if not value or value == "WT":
        return []
    mutations: list[tuple[str, int, str]] = []
    for token in value.replace(",", " ").split():
        match = MUTATION_RE.match(token)
        if not match:
            raise ValueError(f"Cannot parse mutation token: {token!r}")
        wt_aa, pos_text, new_aa = match.groups()
        mutations.append((wt_aa, int(pos_text), new_aa))
    return mutations


def validate_row(row: dict[str, str], args: argparse.Namespace) -> list[tuple[str, int, str]]:
    for col in (args.id_col, args.sequence_col, args.mutations_col):
        if col not in row:
            raise ValueError(f"Missing required column {col!r}")

    sequence = row[args.sequence_col].strip()
    if not sequence:
        raise ValueError(f"{row.get(args.id_col, '<unknown>')} has an empty sequence")
    if any(aa not in "ACDEFGHIKLMNPQRSTVWY" for aa in sequence):
        raise ValueError(f"{row[args.id_col]} contains non-canonical amino acids")

    mutations = parse_mutations(row[args.mutations_col])
    for wt_aa, pos, new_aa in mutations:
        if not 1 <= pos <= len(sequence):
            raise ValueError(f"{row[args.id_col]} mutation {wt_aa}{pos}{new_aa} out of range")
        if sequence[pos - 1] != new_aa:
            raise ValueError(
                f"{row[args.id_col]} mutation {wt_aa}{pos}{new_aa} does not match sequence: "
                f"found {sequence[pos - 1]}"
            )
    return mutations


def load_local_esm3(model_name: str, device_name: str | None):
    import torch
    from esm.models.esm3 import ESM3

    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    logging.info("local_device=%s", device)
    return ESM3.from_pretrained(model_name, device=device).eval()


def raise_if_esm_error(value):
    from esm.sdk.api import ESMProteinError

    if isinstance(value, ESMProteinError):
        raise RuntimeError(f"ESM error {value.error_code}: {value.error_msg}")


def logprob_for_masked_position(client, tokenizer, masked_sequence: str, pos_1based: int, aas: tuple[str, str]):
    import torch
    from esm.sdk.api import ESMProtein, LogitsConfig

    protein = ESMProtein(sequence=masked_sequence)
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

    log_probs = torch.log_softmax(logits[pos_1based].float(), dim=-1)
    aa_ids = {aa: int(tokenizer.convert_tokens_to_ids(aa)) for aa in aas}
    top_id = int(torch.argmax(log_probs).item())
    return {
        aa: float(log_probs[token_id].item())
        for aa, token_id in aa_ids.items()
    } | {
        "top_token": str(tokenizer.convert_ids_to_tokens(top_id)),
        "top_logp": float(log_probs[top_id].item()),
    }


def blank_esm_fields(row: dict[str, str], model_name: str) -> dict[str, str]:
    scored = dict(row)
    scored.update(
        {
            "esm3_model": model_name,
            "esm3_scoring": "single_mutation_masked_sequence_logprob",
            "esm3_scored_positions": "0",
            "esm3_mut_mean_logp": "",
            "esm3_mut_mean_nll": "",
            "esm3_mut_min_logp": "",
            "esm3_mut_mean_delta_vs_wt": "",
            "esm3_mut_min_delta_vs_wt": "",
            "esm3_mut_top1_match_count": "0",
            "esm3_mut_top1_match_frac": "",
            "esm3_worst_mutations_json": "[]",
            "esm3_per_mutation_json": "[]",
        }
    )
    return scored


def score_row(row: dict[str, str], mutations: list[tuple[str, int, str]], client, tokenizer, args):
    if not mutations:
        return blank_esm_fields(row, args.model)

    sequence = row[args.sequence_col].strip()
    per_mutation: list[dict[str, object]] = []
    for wt_aa, pos, new_aa in mutations:
        masked = sequence[: pos - 1] + "_" + sequence[pos:]
        scored = logprob_for_masked_position(client, tokenizer, masked, pos, (new_aa, wt_aa))
        new_logp = float(scored[new_aa])
        wt_logp = float(scored[wt_aa])
        per_mutation.append(
            {
                "mutation": f"{wt_aa}{pos}{new_aa}",
                "pos": pos,
                "wt_aa": wt_aa,
                "new_aa": new_aa,
                "new_logp": new_logp,
                "wt_logp": wt_logp,
                "delta_new_minus_wt": new_logp - wt_logp,
                "top_token": scored["top_token"],
                "top_logp": scored["top_logp"],
            }
        )

    new_logps = [float(item["new_logp"]) for item in per_mutation]
    deltas = [float(item["delta_new_minus_wt"]) for item in per_mutation]
    top1_matches = [item for item in per_mutation if item["top_token"] == item["new_aa"]]
    worst = sorted(per_mutation, key=lambda item: float(item["delta_new_minus_wt"]))[:5]

    out = dict(row)
    out.update(
        {
            "esm3_model": args.model,
            "esm3_scoring": "single_mutation_masked_sequence_logprob",
            "esm3_scored_positions": str(len(per_mutation)),
            "esm3_mut_mean_logp": f"{mean(new_logps):.6f}",
            "esm3_mut_mean_nll": f"{-mean(new_logps):.6f}",
            "esm3_mut_min_logp": f"{min(new_logps):.6f}",
            "esm3_mut_mean_delta_vs_wt": f"{mean(deltas):.6f}",
            "esm3_mut_min_delta_vs_wt": f"{min(deltas):.6f}",
            "esm3_mut_top1_match_count": str(len(top1_matches)),
            "esm3_mut_top1_match_frac": f"{len(top1_matches) / len(per_mutation):.6f}",
            "esm3_worst_mutations_json": json.dumps(worst, sort_keys=True),
            "esm3_per_mutation_json": json.dumps(per_mutation, sort_keys=True),
        }
    )
    return out


def existing_ids(path: Path, id_col: str) -> set[str]:
    if not path.exists():
        return set()
    with path.open(newline="") as handle:
        return {row[id_col] for row in csv.DictReader(handle) if row.get(id_col)}


def write_ranked_copy(output_csv: Path, ranked_output_csv: Path) -> None:
    with output_csv.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = reader.fieldnames or []
    if not rows:
        return

    def sort_key(row: dict[str, str]):
        delta = row.get("esm3_mut_mean_delta_vs_wt", "")
        nll = row.get("esm3_mut_mean_nll", "")
        delta_value = float(delta) if delta else float("-inf")
        nll_value = float(nll) if nll else float("inf")
        return (-delta_value, nll_value, row.get("variant_id", row.get("candidate_id", "")))

    rows.sort(key=sort_key)
    ranked_fields = fieldnames + ["esm3_relative_rank", "esm3_relative_percentile"]
    total = len(rows)
    for idx, row in enumerate(rows, start=1):
        row["esm3_relative_rank"] = str(idx)
        row["esm3_relative_percentile"] = f"{(total - idx + 1) / total:.6f}"

    ranked_output_csv.parent.mkdir(parents=True, exist_ok=True)
    with ranked_output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ranked_fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    input_csv, output_csv, ranked_output_csv, label = infer_paths(args)
    rows, input_fields = read_rows(input_csv, args.max_rows)
    mutations_by_id = {row[args.id_col]: validate_row(row, args) for row in rows}
    total_mutations = sum(len(mutations) for mutations in mutations_by_id.values())

    logging.info("input_csv=%s", input_csv)
    logging.info("output_csv=%s", output_csv)
    logging.info("ranked_output_csv=%s", ranked_output_csv)
    logging.info("label=%s rows=%d total_mutation_positions=%d model=%s", label, len(rows), total_mutations, args.model)
    if args.dry_run:
        logging.info("dry_run=true no ESM3-small scoring submitted")
        return

    if output_csv.exists() and args.overwrite:
        output_csv.unlink()
    if output_csv.exists() and not args.resume:
        raise FileExistsError(f"{output_csv} exists. Use --resume or --overwrite.")

    done_ids = existing_ids(output_csv, args.id_col) if args.resume else set()
    output_fields = input_fields + ESM_FIELDS

    from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer

    tokenizer = EsmSequenceTokenizer()
    client = load_local_esm3(args.model, args.device)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    append = output_csv.exists() and args.resume
    with output_csv.open("a" if append else "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fields)
        if not append:
            writer.writeheader()

        for idx, row in enumerate(rows, start=1):
            row_id = row[args.id_col]
            if row_id in done_ids:
                logging.info("skip_existing=%s row=%d/%d", row_id, idx, len(rows))
                continue
            mutations = mutations_by_id[row_id]
            logging.info("scoring=%s row=%d/%d mutations=%d", row_id, idx, len(rows), len(mutations))
            scored = score_row(row, mutations, client, tokenizer, args)
            writer.writerow(scored)
            handle.flush()
            done_ids.add(row_id)
            logging.info("wrote=%s", row_id)

    write_ranked_copy(output_csv, ranked_output_csv)
    logging.info("done output_csv=%s ranked_output_csv=%s", output_csv, ranked_output_csv)


if __name__ == "__main__":
    main()
