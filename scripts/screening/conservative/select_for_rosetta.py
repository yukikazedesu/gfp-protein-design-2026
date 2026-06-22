#!/usr/bin/env python3
"""Select FoldX-filtered candidates and prepare Rosetta cartesian_ddg inputs."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FOLDX_CANDIDATES = ROOT / "outputs/screening/conservative/foldx_candidates.csv"
DEFAULT_FOLDX_RESULTS = ROOT / "outputs/screening/conservative/foldx_results.csv"
DEFAULT_REF_FASTA = ROOT / "data/reference/sfgfp.txt"
DEFAULT_PDB = ROOT / "data/reference/2B3P_sfGFP238_core_2_232_foldx_repaired.pdb"
DEFAULT_OUTDIR = ROOT / "outputs/screening/conservative/rosetta"

AA3_TO_1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}

MUT_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$")


def read_reference(path: Path) -> str:
    text = path.read_text().strip().splitlines()
    seq = "".join(line.strip() for line in text if line.strip() and not line.startswith(">"))
    if not seq:
        raise ValueError(f"Empty reference sequence: {path}")
    return seq


def read_pdb_ca_sequence(path: Path) -> str:
    residues = []
    seen = set()
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith("ATOM"):
            continue
        atom = line[12:16].strip()
        if atom != "CA":
            continue
        resname = line[17:20].strip()
        chain = line[21].strip()
        resseq = line[22:26].strip()
        icode = line[26].strip()
        key = (chain, resseq, icode)
        if key in seen:
            continue
        seen.add(key)
        try:
            residues.append(AA3_TO_1[resname])
        except KeyError as exc:
            raise ValueError(f"Unsupported residue {resname} in {path}") from exc
    return "".join(residues)


def parse_mutations(mutation_code: str, ref_seq: str) -> list[tuple[str, int, str]]:
    muts = []
    for token in str(mutation_code).split(","):
        token = token.strip()
        if not token:
            continue
        match = MUT_RE.match(token)
        if not match:
            raise ValueError(f"Bad mutation token: {token}")
        wt, pos_s, mut = match.groups()
        pos = int(pos_s)
        if pos < 1 or pos > len(ref_seq):
            raise ValueError(f"Mutation {token} is outside reference length {len(ref_seq)}")
        if ref_seq[pos - 1] != wt:
            raise ValueError(f"Mutation {token} does not match reference residue {ref_seq[pos - 1]} at {pos}")
        muts.append((wt, pos, mut))
    if not muts:
        raise ValueError(f"Empty mutation code: {mutation_code}")
    return muts


def rank01(series: pd.Series, higher_is_better: bool) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if higher_is_better:
        ranked = (-numeric).rank(method="average", pct=True)
    else:
        ranked = numeric.rank(method="average", pct=True)
    return ranked


def choose_candidates(df: pd.DataFrame, target: int) -> pd.DataFrame:
    weights = {
        "foldx_total_energy": (0.32, False, 0.90),
        "mlp_selected_score": (0.12, True, 0.80),
        "mlp_full_score": (0.08, True, 0.80),
        "mpnn_score_only_mean": (0.12, False, 0.80),
        "esm3_mut_mean_delta_vs_wt": (0.12, True, 0.80),
        "esm3_mut_min_delta_vs_wt": (0.08, True, 0.80),
        "esm3_mut_mean_nll": (0.06, False, 0.80),
        "esm3_mut_top1_match_frac": (0.03, True, 0.75),
        "thermompnn_relevant_ddg": (0.07, False, 0.55),
    }
    score = pd.Series(0.0, index=df.index)
    for col, (weight, higher, missing) in weights.items():
        part = rank01(df[col], higher).fillna(missing)
        score += weight * part
        df[f"rosetta_rank_{col}"] = part
    df["rosetta_selection_score"] = score

    df["foldx_filter_band"] = pd.cut(
        df["foldx_total_energy"],
        bins=[-math.inf, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, math.inf],
        labels=["<=-2", "(-2,-1]", "(-1,-0.5]", "(-0.5,0]", "(0,0.5]", "(0.5,1]", ">1"],
    )

    sorted_df = df.sort_values(
        ["rosetta_selection_score", "foldx_total_energy", "combined_rank_mean", "variant_id"],
        ascending=[True, True, True, True],
        na_position="last",
    )

    quotas = {1: 25, 2: 175, 3: 100, 4: 90, 5: 10}
    if target != 400:
        scale = target / 400.0
        quotas = {k: max(1, int(round(v * scale))) for k, v in quotas.items()}
        while sum(quotas.values()) > target:
            key = max(quotas, key=quotas.get)
            quotas[key] -= 1
        while sum(quotas.values()) < target:
            quotas[2] += 1

    selected: list[int] = []
    seen_sequences = set()
    group_counts: dict[str, int] = {}
    token_counts: dict[str, int] = {}
    position_counts: dict[int, int] = {}
    mutation_count_counts: dict[int, int] = {}

    def can_take(row: pd.Series, strict: bool, quota_check: bool) -> bool:
        nmut = int(row["num_mutations"])
        if quota_check and mutation_count_counts.get(nmut, 0) >= quotas.get(nmut, 0):
            return False
        if row["sequence"] in seen_sequences:
            return False
        group = str(row.get("group", ""))
        source_table = str(row.get("source_table", ""))
        tokens = [t.strip() for t in str(row["mutation_code"]).split(",") if t.strip()]
        positions = [int(MUT_RE.match(t).group(2)) for t in tokens]
        group_cap = 24 if strict else 80
        if source_table in {"single", "double"}:
            group_cap = 10_000
        token_cap = 45 if strict else 90
        pos_cap = 85 if strict else 180
        if group_counts.get(group, 0) >= group_cap:
            return False
        if any(token_counts.get(t, 0) >= token_cap for t in tokens):
            return False
        if any(position_counts.get(p, 0) >= pos_cap for p in positions):
            return False
        return True

    def take(idx: int, row: pd.Series) -> None:
        selected.append(idx)
        seen_sequences.add(row["sequence"])
        group = str(row.get("group", ""))
        group_counts[group] = group_counts.get(group, 0) + 1
        nmut = int(row["num_mutations"])
        mutation_count_counts[nmut] = mutation_count_counts.get(nmut, 0) + 1
        for token in [t.strip() for t in str(row["mutation_code"]).split(",") if t.strip()]:
            token_counts[token] = token_counts.get(token, 0) + 1
            pos = int(MUT_RE.match(token).group(2))
            position_counts[pos] = position_counts.get(pos, 0) + 1

    main_pool = sorted_df[sorted_df["foldx_total_energy"] <= 0.5]
    quota_order = [1, 2, 5, 4, 3]
    for nmut in quota_order:
        for idx, row in main_pool[main_pool["num_mutations"] == nmut].iterrows():
            if len(selected) >= target:
                break
            if can_take(row, strict=True, quota_check=True):
                take(idx, row)

    fill_pool = sorted_df[sorted_df["foldx_total_energy"] <= 1.0]
    for nmut in quota_order:
        for idx, row in fill_pool[fill_pool["num_mutations"] == nmut].iterrows():
            if len(selected) >= target:
                break
            if idx in selected:
                continue
            if can_take(row, strict=False, quota_check=True):
                take(idx, row)

    for strict in (True, False):
        for idx, row in fill_pool.iterrows():
            if len(selected) >= target:
                break
            if idx in selected:
                continue
            if can_take(row, strict=strict, quota_check=False):
                take(idx, row)

    if len(selected) < target:
        for idx, row in sorted_df.iterrows():
            if len(selected) >= target:
                break
            if idx in selected or row["sequence"] in seen_sequences:
                continue
            take(idx, row)

    if len(selected) != target:
        raise RuntimeError(f"Selected {len(selected)} candidates, expected {target}")

    out = df.loc[selected].copy()
    out = out.sort_values(
        ["rosetta_selection_score", "foldx_total_energy", "variant_id"],
        ascending=[True, True, True],
        na_position="last",
    ).reset_index(drop=True)
    out.insert(0, "rosetta_rank", range(1, len(out) + 1))
    out.insert(1, "rosetta_id", [f"rosetta_var{i:06d}" for i in range(1, len(out) + 1)])
    return out


def write_fasta(df: pd.DataFrame, path: Path) -> None:
    with path.open("w") as handle:
        for row in df.itertuples(index=False):
            handle.write(f">{row.rosetta_id}|{row.variant_id}|{row.mutation_code}\n")
            seq = str(row.sequence)
            for start in range(0, len(seq), 80):
                handle.write(seq[start : start + 80] + "\n")


def write_mutfiles(df: pd.DataFrame, outdir: Path, ref_seq: str) -> None:
    mutdir = outdir / "mutfiles"
    if mutdir.exists():
        shutil.rmtree(mutdir)
    mutdir.mkdir(parents=True)
    mutfile_paths = []
    for row in df.itertuples(index=False):
        mutations = parse_mutations(row.mutation_code, ref_seq)
        lines = [f"total {len(mutations)}", str(len(mutations))]
        for wt, full_pos, mut in mutations:
            pose_pos = full_pos - 1
            if pose_pos < 1:
                raise ValueError(f"Mutation {wt}{full_pos}{mut} cannot map to Rosetta pose index")
            lines.append(f"{wt} {pose_pos} {mut}")
        path = mutdir / f"{row.rosetta_id}.mutfile"
        path.write_text("\n".join(lines) + "\n")
        mutfile_paths.append(str(path))
    df["rosetta_mutfile"] = mutfile_paths


def write_chunks(df: pd.DataFrame, outdir: Path, chunks: int) -> None:
    chunk_root = outdir / "chunks"
    if chunk_root.exists():
        shutil.rmtree(chunk_root)
    chunk_root.mkdir(parents=True)
    for chunk_idx in range(chunks):
        sub = df.iloc[chunk_idx::chunks].copy()
        chunk_dir = chunk_root / f"chunk_{chunk_idx:02d}"
        chunk_dir.mkdir()
        sub.to_csv(chunk_dir / "rosetta_chunk.csv", index=False)
        with (chunk_dir / "job_list.tsv").open("w") as handle:
            for row in sub.itertuples(index=False):
                handle.write(f"{row.rosetta_id}\t{row.rosetta_mutfile}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--foldx-candidates", type=Path, default=DEFAULT_FOLDX_CANDIDATES)
    parser.add_argument("--foldx-results", type=Path, default=DEFAULT_FOLDX_RESULTS)
    parser.add_argument("--ref-fasta", type=Path, default=DEFAULT_REF_FASTA)
    parser.add_argument("--pdb", type=Path, default=DEFAULT_PDB)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--target", type=int, default=400)
    parser.add_argument("--chunks", type=int, default=8)
    args = parser.parse_args()

    ref_seq = read_reference(args.ref_fasta)
    pdb_seq = read_pdb_ca_sequence(args.pdb)
    expected = ref_seq[1:232]
    if pdb_seq != expected:
        raise ValueError(
            "PDB sequence does not match sfGFP positions 2-232. "
            f"pdb[:20]={pdb_seq[:20]} expected[:20]={expected[:20]}"
        )

    candidates = pd.read_csv(args.foldx_candidates)
    foldx = pd.read_csv(args.foldx_results)
    if len(foldx) != len(candidates):
        raise ValueError(f"FoldX result row count {len(foldx)} != candidate count {len(candidates)}")
    if foldx["variant_id"].duplicated().any():
        raise ValueError("FoldX result contains duplicated variant_id")

    foldx_cols = [
        "variant_id",
        "Pdb",
        "total energy",
        "Backbone Hbond",
        "Sidechain Hbond",
        "Van der Waals",
        "Electrostatics",
        "Solvation Polar",
        "Solvation Hydrophobic",
        "Van der Waals clashes",
        "entropy sidechain",
        "entropy mainchain",
        "source_fxout",
        "chunk",
        "foldx_row_index_guess",
    ]
    merged = candidates.merge(foldx[foldx_cols], on="variant_id", how="inner", validate="one_to_one")
    if len(merged) != len(candidates):
        raise ValueError(f"Only merged {len(merged)} candidates out of {len(candidates)}")
    rename = {col: "foldx_" + col.lower().replace(" ", "_") for col in foldx_cols if col != "variant_id"}
    merged = merged.rename(columns=rename)
    merged = merged.rename(columns={"foldx_total_energy": "foldx_total_energy"})
    merged["foldx_total_energy"] = pd.to_numeric(merged["foldx_total_energy"], errors="coerce")
    if merged["foldx_total_energy"].isna().any():
        raise ValueError("Some FoldX total energy values are missing")
    if merged["sequence"].duplicated().any():
        raise ValueError("FoldX candidates contain duplicated sequence rows")

    for row in merged.itertuples(index=False):
        parse_mutations(row.mutation_code, ref_seq)

    selected = choose_candidates(merged, args.target)
    args.outdir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.pdb, args.outdir / args.pdb.name)
    write_mutfiles(selected, args.outdir, ref_seq)
    write_chunks(selected, args.outdir, args.chunks)
    selected.to_csv(args.outdir / "rosetta.csv", index=False)
    write_fasta(selected, args.outdir / "rosetta.fasta")

    summary = {
        "target": args.target,
        "selected": len(selected),
        "foldx_input_rows": len(foldx),
        "foldx_total_energy": selected["foldx_total_energy"].describe().to_dict(),
        "foldx_threshold_counts": {
            "<=-2": int((selected["foldx_total_energy"] <= -2).sum()),
            "<=-1": int((selected["foldx_total_energy"] <= -1).sum()),
            "<=-0.5": int((selected["foldx_total_energy"] <= -0.5).sum()),
            "<=0": int((selected["foldx_total_energy"] <= 0).sum()),
            "<=0.5": int((selected["foldx_total_energy"] <= 0.5).sum()),
            "<=1": int((selected["foldx_total_energy"] <= 1).sum()),
        },
        "num_mutations": {str(k): int(v) for k, v in selected["num_mutations"].value_counts().sort_index().items()},
        "source_table": {str(k): int(v) for k, v in selected["source_table"].value_counts().items()},
        "thermompnn_relevant_ddg_nonnull": int(selected["thermompnn_relevant_ddg"].notna().sum()),
        "thermompnn_relevant_ddg_le_0": int((selected["thermompnn_relevant_ddg"] <= 0).sum()),
        "chunks": args.chunks,
        "pdb": str(args.pdb),
        "rosetta_pose_position_rule": "sfGFP full position - 1; PDB sequence matches sfGFP positions 2-232",
    }
    (args.outdir / "selection_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
