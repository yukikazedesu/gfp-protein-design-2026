#!/usr/bin/env python3
"""Score single/double mutants in total.csv with ThermoMPNN-D.

This script is intentionally targeted: it scores only mutations already present
in the input table instead of running an exhaustive double-mutant SSM.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
MUTATION_RE = re.compile(r"^([A-Z])([0-9]+)([A-Z])$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, default=Path("data/private/candidates.csv"))
    parser.add_argument(
        "--pdb",
        type=Path,
        default=Path("data/reference/2B3P_sfGFP238_core_2_232_foldx_repaired.pdb"),
    )
    parser.add_argument("--reference-sequence", type=Path, default=Path("data/reference/sfgfp.txt"))
    parser.add_argument("--chains", nargs="+", default=["A"])
    parser.add_argument("--thermompnn-dir", type=Path, default=Path("ThermoMPNN-D"))
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/scoring/thermompnn_d/scores.csv"))
    parser.add_argument("--summary-json", type=Path, default=Path("outputs/scoring/thermompnn_d/summary.json"))
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--ensemble-size", type=int, choices=[1, 3], default=1)
    parser.add_argument("--skip-epistatic", action="store_true", help="Only compute single and additive double scores.")
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test row limit after filtering single/double mutants.")
    parser.add_argument("--validate-only", action="store_true", help="Validate input/PDB alignment and mutation parsing without scoring.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def parse_mutation_code(text: str) -> list[tuple[str, int, str]]:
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


def load_candidates(path: Path, limit: int | None) -> pd.DataFrame:
    table = pd.read_csv(path, low_memory=False)
    required = {"variant_id", "mutation_code", "num_mutations", "sequence"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")

    table = table.loc[table["num_mutations"].isin([1, 2])].copy()
    if limit is not None:
        table = table.head(limit).copy()
    if table.empty:
        raise ValueError("No single/double mutants found.")

    parsed = table["mutation_code"].map(parse_mutation_code)
    bad_counts = parsed.map(len) != table["num_mutations"].astype(int)
    if bad_counts.any():
        examples = table.loc[bad_counts, ["variant_id", "mutation_code", "num_mutations"]].head(10).to_dict("records")
        raise ValueError(f"Parsed mutation count mismatch. Examples: {examples}")
    table["_mutations"] = parsed
    return table


def add_thermompnn_to_path(repo: Path) -> None:
    repo = repo.resolve()
    if not repo.exists():
        raise FileNotFoundError(f"Missing ThermoMPNN-D repo: {repo}")
    sys.path.insert(0, str(repo))


def read_reference_sequence(path: Path) -> str:
    sequence = "".join(
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.startswith(">")
    )
    if not sequence:
        raise ValueError(f"Empty reference sequence: {path}")
    return sequence


def validate_pdb_sequence(pdb_data: dict, reference_sequence: str) -> None:
    pdb_seq = str(pdb_data["seq"])
    if len(pdb_seq) != 231:
        raise ValueError(f"PDB parsed sequence length {len(pdb_seq)} != expected core length 231")
    if len(reference_sequence) != 238:
        raise ValueError(f"Reference sequence length {len(reference_sequence)} != expected full length 238")
    expected_core = reference_sequence[1:232]
    if pdb_seq != expected_core:
        raise ValueError(
            "PDB sequence does not match sfGFP positions 2-232 from input sequence. "
            f"pdb[:20]={pdb_seq[:20]} expected[:20]={expected_core[:20]}"
        )


def validate_mutations_against_pdb(table: pd.DataFrame, pdb_seq: str) -> None:
    errors = []
    for _, row in table.iterrows():
        for wt_aa, full_pos, new_aa in row["_mutations"]:
            if not 2 <= full_pos <= 232:
                errors.append((row["variant_id"], f"{wt_aa}{full_pos}{new_aa}", "outside PDB core 2-232"))
                continue
            pdb_idx = full_pos - 2
            if pdb_seq[pdb_idx] != wt_aa:
                errors.append((row["variant_id"], f"{wt_aa}{full_pos}{new_aa}", f"PDB has {pdb_seq[pdb_idx]}"))
    if errors:
        raise ValueError(f"Mutation/PDB mismatch examples: {errors[:10]}")


def load_model(mode: str, cfg, repo: Path, ensemble_idx: int):
    from thermompnn.trainer.v2_trainer import TransferModelPLv2, TransferModelPLv2Siamese

    if mode in {"single", "additive"}:
        model_path = repo / "model_weights" / f"ThermoMPNN-ens{ensemble_idx}.ckpt"
        return TransferModelPLv2.load_from_checkpoint(str(model_path), cfg=cfg).model
    if mode == "epistatic":
        model_path = repo / "model_weights" / f"ThermoMPNN-D-ens{ensemble_idx}.ckpt"
        return TransferModelPLv2Siamese.load_from_checkpoint(str(model_path), cfg=cfg).model
    raise ValueError(f"Unsupported mode: {mode}")


def load_config(mode: str, repo: Path):
    from thermompnn.ssm_utils import get_config

    cfg = get_config(mode)
    cfg.platform.thermompnn_dir = str(repo)
    return cfg


def score_singles_for_model(pdb_data: dict, cfg, model, table: pd.DataFrame) -> np.ndarray:
    from v2_ssm import run_single_ssm

    ddg, _ = run_single_ssm(pdb_data.copy(), cfg, model)
    ddg = ddg.detach().cpu().numpy()

    scores = np.full(len(table), np.nan, dtype=np.float32)
    for idx, mutations in enumerate(table["_mutations"]):
        if len(mutations) != 1:
            continue
        _, full_pos, new_aa = mutations[0]
        pdb_idx = full_pos - 2
        aa_idx = ALPHABET.index(new_aa)
        scores[idx] = float(ddg[pdb_idx, aa_idx])
    return scores


def additive_scores_from_single(table: pd.DataFrame, single_ddg_by_mut: dict[str, float]) -> np.ndarray:
    scores = np.full(len(table), np.nan, dtype=np.float32)
    for idx, mutations in enumerate(table["_mutations"]):
        if len(mutations) == 1:
            mut = mutations[0]
            scores[idx] = single_ddg_by_mut[f"{mut[0]}{mut[1]}{mut[2]}"]
        elif len(mutations) == 2:
            keys = [f"{m[0]}{m[1]}{m[2]}" for m in mutations]
            scores[idx] = float(single_ddg_by_mut[keys[0]] + single_ddg_by_mut[keys[1]])
    return scores


def build_single_lookup(table: pd.DataFrame, single_scores: np.ndarray) -> dict[str, float]:
    lookup: dict[str, float] = {}
    for idx, mutations in enumerate(table["_mutations"]):
        if len(mutations) != 1:
            continue
        wt_aa, pos, new_aa = mutations[0]
        lookup[f"{wt_aa}{pos}{new_aa}"] = float(single_scores[idx])
    # Some double components may not occur as standalone single rows in total.csv.
    missing = []
    for mutations in table["_mutations"]:
        for wt_aa, pos, new_aa in mutations:
            key = f"{wt_aa}{pos}{new_aa}"
            if key not in lookup:
                missing.append((wt_aa, pos, new_aa, key))
    return lookup, missing


def score_missing_single_components(pdb_data: dict, cfg, model, missing: list[tuple[str, int, str, str]]) -> dict[str, float]:
    if not missing:
        return {}
    from v2_ssm import run_single_ssm

    ddg, _ = run_single_ssm(pdb_data.copy(), cfg, model)
    ddg = ddg.detach().cpu().numpy()
    out = {}
    for _, full_pos, new_aa, key in missing:
        out[key] = float(ddg[full_pos - 2, ALPHABET.index(new_aa)])
    return out


def score_epistatic_for_model(pdb_data: dict, cfg, model, table: pd.DataFrame, batch_size: int) -> np.ndarray:
    from thermompnn.datasets.dataset_utils import Mutation
    from thermompnn.datasets.v2_datasets import tied_featurize_mut
    from v2_ssm import SSMDataset, run_double

    double_rows = table["num_mutations"].astype(int).eq(2).to_numpy()
    scores = np.full(len(table), np.nan, dtype=np.float32)
    if not double_rows.any():
        return scores

    positions, wt_aas, mut_aas = [], [], []
    row_indices = []
    for idx, mutations in enumerate(table["_mutations"]):
        if len(mutations) != 2:
            continue
        positions.append([mutations[0][1] - 2, mutations[1][1] - 2])
        wt_aas.append([ALPHABET.index(mutations[0][0]), ALPHABET.index(mutations[1][0])])
        mut_aas.append([ALPHABET.index(mutations[0][2]), ALPHABET.index(mutations[1][2])])
        row_indices.append(idx)

    model.eval()
    model.cuda()
    pdb_for_model = pdb_data.copy()
    pdb_for_model["mutation"] = Mutation([0], ["A"], ["A"], [0.0], "")
    batch = tied_featurize_mut([pdb_for_model])
    (
        x,
        s,
        mask,
        lengths,
        chain_m,
        chain_encoding_all,
        residue_idx,
        _mut_positions,
        _mut_wildtype_aas,
        _mut_mutant_aas,
        mut_ddgs,
        atom_mask,
    ) = batch

    device = "cuda"
    x = torch.nan_to_num(x.to(device), nan=0.0)
    s = s.to(device)
    mask = mask.to(device)
    chain_m = chain_m.to(device)
    residue_idx = residue_idx.to(device)
    chain_encoding_all = chain_encoding_all.to(device)

    all_mpnn_hid, mpnn_embed, _, mpnn_edges = model.prot_mpnn(
        x, s, mask, chain_m, residue_idx, chain_encoding_all
    )
    dataset = SSMDataset(torch.tensor(positions), torch.tensor(wt_aas), torch.tensor(mut_aas))
    loader = DataLoader(dataset, shuffle=False, batch_size=batch_size, num_workers=8)
    preds = run_double(all_mpnn_hid, mpnn_embed, cfg, loader, batch_size, model, x, mask, mpnn_edges)
    scores[np.array(row_indices, dtype=int)] = preds.astype(np.float32)
    return scores


def summarize_scores(values: np.ndarray) -> dict[str, float | int | None]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"count": 0, "min": None, "median": None, "max": None}
    return {
        "count": int(finite.size),
        "min": float(np.min(finite)),
        "median": float(np.median(finite)),
        "max": float(np.max(finite)),
    }


def nanmean_no_warning(stack: np.ndarray) -> np.ndarray:
    valid = np.isfinite(stack)
    counts = valid.sum(axis=0)
    sums = np.where(valid, stack, 0.0).sum(axis=0)
    out = np.full(stack.shape[1], np.nan, dtype=np.float32)
    np.divide(sums, counts, out=out, where=counts > 0)
    return out


def nanstd_no_warning(stack: np.ndarray) -> np.ndarray:
    mean = nanmean_no_warning(stack)
    valid = np.isfinite(stack)
    counts = valid.sum(axis=0)
    centered = np.where(valid, stack - mean, 0.0)
    sums = (centered * centered).sum(axis=0)
    out = np.full(stack.shape[1], np.nan, dtype=np.float32)
    np.divide(sums, counts, out=out, where=counts > 0)
    return np.sqrt(out, dtype=np.float32)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    add_thermompnn_to_path(args.thermompnn_dir)

    if args.output_csv.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output_csv} exists. Use --overwrite to recompute.")
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)

    table = load_candidates(args.input_csv, args.limit)
    logging.info("input=%s single_double_rows=%d singles=%d doubles=%d", args.input_csv, len(table), int((table["num_mutations"] == 1).sum()), int((table["num_mutations"] == 2).sum()))
    if args.dry_run:
        logging.info("dry_run=true")
        return

    from thermompnn.ssm_utils import load_pdb

    repo = args.thermompnn_dir.resolve()
    pdb_data = load_pdb(str(args.pdb), args.chains)
    reference_sequence = read_reference_sequence(args.reference_sequence)
    validate_pdb_sequence(pdb_data, reference_sequence)
    validate_mutations_against_pdb(table, str(pdb_data["seq"]))
    if args.validate_only:
        logging.info("validate_only=true input/PDB/mutations OK")
        return

    ensemble_indices = list(range(1, args.ensemble_size + 1))
    single_member_scores = []
    additive_member_scores = []
    epistatic_member_scores = []

    for ens_idx in ensemble_indices:
        logging.info("scoring_single_additive ensemble=%d", ens_idx)
        single_cfg = load_config("single", repo)
        single_model = load_model("single", single_cfg, repo, ens_idx)
        single_scores = score_singles_for_model(pdb_data, single_cfg, single_model, table)
        single_lookup, missing = build_single_lookup(table, single_scores)
        if missing:
            logging.info("scoring_missing_single_components ensemble=%d count=%d", ens_idx, len({m[3] for m in missing}))
            single_lookup.update(score_missing_single_components(pdb_data, single_cfg, single_model, missing))
        additive_scores = additive_scores_from_single(table, single_lookup)
        single_member_scores.append(single_scores)
        additive_member_scores.append(additive_scores)
        del single_model
        torch.cuda.empty_cache()

        if not args.skip_epistatic:
            logging.info("scoring_epistatic ensemble=%d", ens_idx)
            epi_cfg = load_config("epistatic", repo)
            epi_model = load_model("epistatic", epi_cfg, repo, ens_idx)
            epistatic_scores = score_epistatic_for_model(pdb_data, epi_cfg, epi_model, table, args.batch_size)
            epistatic_member_scores.append(epistatic_scores)
            del epi_model
            torch.cuda.empty_cache()

    single_stack = np.vstack(single_member_scores)
    additive_stack = np.vstack(additive_member_scores)
    out = table.drop(columns=["_mutations"]).copy()
    out["thermompnn_single_ddg_mean"] = nanmean_no_warning(single_stack)
    out["thermompnn_single_ddg_std"] = nanstd_no_warning(single_stack)
    out["thermompnn_additive_ddg_mean"] = nanmean_no_warning(additive_stack)
    out["thermompnn_additive_ddg_std"] = nanstd_no_warning(additive_stack)

    summary = {
        "input_csv": str(args.input_csv),
        "pdb": str(args.pdb),
        "chains": args.chains,
        "rows": int(len(out)),
        "singles": int((out["num_mutations"] == 1).sum()),
        "doubles": int((out["num_mutations"] == 2).sum()),
        "ensemble_size": int(args.ensemble_size),
        "skip_epistatic": bool(args.skip_epistatic),
        "single_ddg": summarize_scores(out["thermompnn_single_ddg_mean"].to_numpy(dtype=float)),
        "additive_ddg": summarize_scores(out["thermompnn_additive_ddg_mean"].to_numpy(dtype=float)),
    }

    if epistatic_member_scores:
        epistatic_stack = np.vstack(epistatic_member_scores)
        out["thermompnn_d_epistatic_ddg_mean"] = nanmean_no_warning(epistatic_stack)
        out["thermompnn_d_epistatic_ddg_std"] = nanstd_no_warning(epistatic_stack)
        out["thermompnn_d_epistasis_ddg_mean"] = out["thermompnn_d_epistatic_ddg_mean"] - out["thermompnn_additive_ddg_mean"]
        summary["epistatic_ddg"] = summarize_scores(out["thermompnn_d_epistatic_ddg_mean"].to_numpy(dtype=float))
        summary["epistasis_ddg"] = summarize_scores(out["thermompnn_d_epistasis_ddg_mean"].to_numpy(dtype=float))

    out.to_csv(args.output_csv, index=False)
    args.summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    logging.info("wrote output_csv=%s", args.output_csv)
    logging.info("wrote summary_json=%s", args.summary_json)


if __name__ == "__main__":
    main()
