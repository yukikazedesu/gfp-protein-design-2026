#!/usr/bin/env python3
"""Score MPNN GFP candidates with ESM3 masked-position likelihoods."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import time
from pathlib import Path
from statistics import mean


MUTATION_RE = re.compile(r"^([A-Z])([0-9]+)([A-Z])$")
DEFAULT_INPUT = Path("data/private/candidates.csv")
DEFAULT_OUTPUT_DIR = Path("outputs/scoring/esm3_large")
DEFAULT_API_URL = "https://biohub.ai"
TOKEN_ENV_VARS = ("ESM3_API_KEY", "ESM_API_KEY", "FORGE_TOKEN")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Use ESM3 to judge whether MPNN candidates look plausible at "
            "their mutated positions. Each mutation is masked once and scored by "
            "the model's sequence logits."
        )
    )
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "round1_unique_esm3_large_mutation_plausibility.csv",
    )
    parser.add_argument(
        "--ranked-output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "round1_unique_esm3_large_mutation_plausibility_ranked.csv",
    )
    parser.add_argument("--model", default="esm3-large-2024-03")
    parser.add_argument("--backend", choices=("forge", "local"), default="forge")
    parser.add_argument("--url", default=DEFAULT_API_URL)
    parser.add_argument(
        "--device",
        default=None,
        help="Device for --backend local. Defaults to cuda when available, otherwise cpu.",
    )
    parser.add_argument("--sequence-col", default="full_sequence")
    parser.add_argument("--id-col", default="candidate_id")
    parser.add_argument("--mutations-col", default="full_mutations")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--request-timeout", type=int, default=180)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and estimate mutation-level scoring calls without contacting ESM3.",
    )
    return parser.parse_args()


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
    mutations: list[tuple[str, int, str]] = []
    for token in str(text or "").split():
        match = MUTATION_RE.match(token)
        if not match:
            raise ValueError(f"Cannot parse mutation token: {token!r}")
        wt_aa, pos_text, new_aa = match.groups()
        mutations.append((wt_aa, int(pos_text), new_aa))
    return mutations


def validate_row(row: dict[str, str], args: argparse.Namespace) -> list[tuple[str, int, str]]:
    for col in (args.id_col, args.sequence_col, args.mutations_col):
        if col not in row:
            raise ValueError(f"Missing required column {col!r} in {args.input_csv}")

    sequence = row[args.sequence_col].strip()
    if not sequence:
        raise ValueError(f"{row.get(args.id_col, '<unknown>')} has an empty sequence")
    if any(aa not in "ACDEFGHIKLMNPQRSTVWY" for aa in sequence):
        raise ValueError(f"{row[args.id_col]} contains non-canonical amino acids")

    mutations = parse_mutations(row[args.mutations_col])
    for wt_aa, pos, new_aa in mutations:
        if not 1 <= pos <= len(sequence):
            raise ValueError(f"{row[args.id_col]} mutation {wt_aa}{pos}{new_aa} is out of range")
        observed = sequence[pos - 1]
        if observed != new_aa:
            raise ValueError(
                f"{row[args.id_col]} mutation {wt_aa}{pos}{new_aa} does not match "
                f"{args.sequence_col}: found {observed}"
            )
    return mutations


def token_from_env() -> tuple[str, str]:
    for name in TOKEN_ENV_VARS:
        value = os.environ.get(name)
        if value:
            if not value.isascii():
                bad_chars = sorted({char for char in value if not char.isascii()})
                bad_hex = " ".join(f"U+{ord(char):04X}" for char in bad_chars)
                raise RuntimeError(
                    f"{name} contains non-ASCII character(s): {bad_hex}. "
                    "Re-export the API key using plain ASCII quotes, not curly quotes."
                )
            if value[0] in {"'", '"'} or value[-1] in {"'", '"'}:
                raise RuntimeError(
                    f"{name} appears to include quote characters in the value. "
                    "Re-export only the raw API key; shell quotes should not become part of the value."
                )
            return value, name
    names = ", ".join(TOKEN_ENV_VARS)
    raise RuntimeError(f"Missing Forge API token. Set one of: {names}")


def load_forge_client(model_name: str, api_url: str, request_timeout: int):
    import esm.sdk

    token, env_name = token_from_env()
    logging.info("using_token_env=%s", env_name)
    logging.info("api_url=%s", api_url)
    return esm.sdk.client(model_name, url=api_url, token=token, request_timeout=request_timeout)


def load_local_client(model_name: str, device_name: str | None):
    import torch
    from esm.models.esm3 import ESM3

    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    logging.info("local_device=%s", device)
    return ESM3.from_pretrained(model_name, device=device).eval()


def load_client(args: argparse.Namespace):
    if args.backend == "local":
        return load_local_client(args.model, args.device)
    return load_forge_client(args.model, args.url, args.request_timeout)


def raise_if_esm_error(value):
    from esm.sdk.api import ESMProteinError

    if isinstance(value, ESMProteinError):
        if value.error_code == 451:
            raise RuntimeError(
                "Forge/Biohub returned HTTP 451 for this request. This usually means "
                "the request was blocked by Biohub access, legal, regional, account, "
                "or safety policy rather than a local Python error. Check that the API "
                "token is a current Biohub token, the account has access to the selected "
                "model, and the installed esm SDK matches the current Biohub API."
            )
        raise RuntimeError(f"Forge error {value.error_code}: {value.error_msg}")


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

    # ESM sequence tensors include <cls> at index 0, then residues at 1..L, then <eos>.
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


def score_candidate(row: dict[str, str], mutations: list[tuple[str, int, str]], client, tokenizer, args):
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
        if args.sleep_seconds > 0:
            time.sleep(args.sleep_seconds)

    new_logps = [float(x["new_logp"]) for x in per_mutation]
    deltas = [float(x["delta_new_minus_wt"]) for x in per_mutation]
    top1_matches = [x for x in per_mutation if x["top_token"] == x["new_aa"]]
    worst = sorted(per_mutation, key=lambda x: float(x["delta_new_minus_wt"]))[:5]

    scored = dict(row)
    scored.update(
        {
            "esm3_model": args.model,
            "esm3_scoring": "single_mutation_masked_sequence_logprob",
            "esm3_scored_positions": str(len(per_mutation)),
            "esm3_mut_mean_logp": f"{mean(new_logps):.6f}" if new_logps else "",
            "esm3_mut_mean_nll": f"{-mean(new_logps):.6f}" if new_logps else "",
            "esm3_mut_min_logp": f"{min(new_logps):.6f}" if new_logps else "",
            "esm3_mut_mean_delta_vs_wt": f"{mean(deltas):.6f}" if deltas else "",
            "esm3_mut_min_delta_vs_wt": f"{min(deltas):.6f}" if deltas else "",
            "esm3_mut_top1_match_count": str(len(top1_matches)),
            "esm3_mut_top1_match_frac": f"{len(top1_matches) / len(per_mutation):.6f}"
            if per_mutation
            else "",
            "esm3_worst_mutations_json": json.dumps(worst, sort_keys=True),
            "esm3_per_mutation_json": json.dumps(per_mutation, sort_keys=True),
        }
    )
    return scored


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
        delta = float(row["esm3_mut_mean_delta_vs_wt"])
        nll = float(row["esm3_mut_mean_nll"])
        mpnn = float(row.get("mpnn_score", row.get("score", "inf")) or "inf")
        return (-delta, nll, mpnn)

    rows.sort(key=sort_key)
    fieldnames = fieldnames + ["esm3_relative_rank", "esm3_relative_percentile"]
    total = len(rows)
    for idx, row in enumerate(rows, start=1):
        row["esm3_relative_rank"] = str(idx)
        row["esm3_relative_percentile"] = f"{(total - idx + 1) / total:.6f}"

    ranked_output_csv.parent.mkdir(parents=True, exist_ok=True)
    with ranked_output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    rows, input_fields = read_rows(args.input_csv, args.max_rows)
    mutations_by_id = {row[args.id_col]: validate_row(row, args) for row in rows}
    total_api_calls = sum(len(muts) for muts in mutations_by_id.values())

    logging.info("input_csv=%s", args.input_csv)
    logging.info(
        "rows=%d total_mutation_positions=%d backend=%s model=%s url=%s",
        len(rows),
        total_api_calls,
        args.backend,
        args.model,
        args.url,
    )
    if args.dry_run:
        logging.info("dry_run=true no ESM3 requests submitted")
        return

    if args.output_csv.exists() and args.overwrite:
        args.output_csv.unlink()
    if args.output_csv.exists() and not args.resume:
        raise FileExistsError(f"{args.output_csv} exists. Use --resume or --overwrite.")

    done_ids = existing_ids(args.output_csv, args.id_col) if args.resume else set()
    output_fields = input_fields + [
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

    from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer

    tokenizer = EsmSequenceTokenizer()
    client = load_client(args)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    append = args.output_csv.exists() and args.resume
    with args.output_csv.open("a" if append else "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fields)
        if not append:
            writer.writeheader()

        try:
            for idx, row in enumerate(rows, start=1):
                candidate_id = row[args.id_col]
                if candidate_id in done_ids:
                    logging.info("skip_existing=%s row=%d/%d", candidate_id, idx, len(rows))
                    continue
                mutations = mutations_by_id[candidate_id]
                logging.info(
                    "scoring=%s row=%d/%d mutations=%d",
                    candidate_id,
                    idx,
                    len(rows),
                    len(mutations),
                )
                scored = score_candidate(row, mutations, client, tokenizer, args)
                writer.writerow(scored)
                handle.flush()
                done_ids.add(candidate_id)
                logging.info("wrote=%s", candidate_id)
        finally:
            close = getattr(client, "close", None)
            if close is not None:
                close()

    write_ranked_copy(args.output_csv, args.ranked_output_csv)
    logging.info("done output_csv=%s ranked_output_csv=%s", args.output_csv, args.ranked_output_csv)


if __name__ == "__main__":
    main()
