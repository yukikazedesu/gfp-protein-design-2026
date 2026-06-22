#!/usr/bin/env python3
"""Select Route A candidates and prepare Rosetta cartesian_ddg inputs."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = (
    ROOT
    / "outputs/screening/radical/A/esm3_large_ranked.csv"
)
DEFAULT_REF_FASTA = ROOT / "data/reference/sfgfp.txt"
DEFAULT_PDB = ROOT / "data/reference/2B3P_sfGFP238_core_2_232_foldx_repaired.pdb"
DEFAULT_OUTDIR = ROOT / "outputs/screening/radical/A/rosetta"

FIXED_BASE_MUTATIONS = {"Q69L", "N164Y", "F223D"}
MUT_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$")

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

SCORE_WEIGHTS = {
    "foldx_combo_ddg": (0.30, False),
    "esm3_large_combo_relative_percentile": (0.18, True),
    "esm3_large_combo_delta_min_vs_wt": (0.04, True),
    "esm3_combo_relative_percentile": (0.12, True),
    "esm3_combo_delta_vs_wt_mean": (0.06, True),
    "mpnn_score_only_mean": (0.12, False),
    "mlp_selected_score": (0.08, True),
    "mlp_full_score": (0.06, True),
    "foldx_select_composite_score": (0.04, True),
}

MINIMAL_COLUMNS = [
    "rosetta_rank",
    "rosetta_id",
    "variant_id",
    "candidate_stage",
    "selection_bucket",
    "num_mutations",
    "extra_mutations_after_fixed_base",
    "mutation_code",
    "route_A_full_mutation_code",
    "sequence",
    "rosetta_selection_score",
    "rosetta_global_score_rank",
    "foldx_combo_ddg",
    "esm3_large_combo_relative_percentile",
    "esm3_large_combo_delta_mean_vs_wt",
    "esm3_large_combo_delta_min_vs_wt",
    "esm3_large_combo_mut_mean_nll",
    "esm3_combo_relative_percentile",
    "esm3_combo_delta_vs_wt_mean",
    "esm3_combo_mut_mean_nll",
    "mpnn_score_only_mean",
    "mlp_selected_score",
    "mlp_full_score",
    "foldx_select_composite_score",
    "rosetta_mutfile",
]


def read_reference(path: Path) -> str:
    lines = path.read_text().strip().splitlines()
    seq = "".join(line.strip() for line in lines if line.strip() and not line.startswith(">"))
    if not seq:
        raise ValueError(f"Empty reference sequence: {path}")
    return seq


def read_pdb_ca_sequence(path: Path) -> str:
    residues = []
    seen = set()
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith("ATOM") or line[12:16].strip() != "CA":
            continue
        resname = line[17:20].strip()
        chain = line[21].strip()
        resseq = line[22:26].strip()
        icode = line[26].strip()
        key = (chain, resseq, icode)
        if key in seen:
            continue
        seen.add(key)
        if resname not in AA3_TO_1:
            raise ValueError(f"Unsupported residue {resname} in {path}")
        residues.append(AA3_TO_1[resname])
    if not residues:
        raise ValueError(f"No CA residues found in {path}")
    return "".join(residues)


def parse_mutations(mutation_code: str, ref_seq: str) -> list[tuple[str, int, str]]:
    mutations = []
    for token in str(mutation_code).split(","):
        token = token.strip()
        if not token:
            continue
        match = MUT_RE.match(token)
        if match is None:
            raise ValueError(f"Bad mutation token: {token}")
        wt, pos_s, mut = match.groups()
        pos = int(pos_s)
        if pos < 1 or pos > len(ref_seq):
            raise ValueError(f"Mutation {token} is outside reference length {len(ref_seq)}")
        if ref_seq[pos - 1] != wt:
            raise ValueError(
                f"Mutation {token} does not match reference residue {ref_seq[pos - 1]} at {pos}"
            )
        mutations.append((wt, pos, mut))
    if not mutations:
        raise ValueError(f"Empty mutation code: {mutation_code}")
    return mutations


def apply_mutations(ref_seq: str, mutations: list[tuple[str, int, str]]) -> str:
    seq = list(ref_seq)
    for _wt, pos, mut in mutations:
        seq[pos - 1] = mut
    return "".join(seq)


def rank_loss(series: pd.Series, higher_is_better: bool) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        missing = int(numeric.isna().sum())
        raise ValueError(f"Column {series.name} has {missing} missing/non-numeric values")
    return numeric.rank(ascending=not higher_is_better, method="average", pct=True)


def add_selection_scores(df: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(SCORE_WEIGHTS) - set(df.columns))
    if missing:
        raise ValueError(f"Missing score columns: {missing}")

    out = df.copy()
    score = pd.Series(0.0, index=out.index)
    for col, (weight, higher_is_better) in SCORE_WEIGHTS.items():
        rank_col = f"rosetta_rankloss_{col}"
        out[rank_col] = rank_loss(out[col], higher_is_better)
        score += weight * out[rank_col]
    out["rosetta_selection_score"] = score
    out["rosetta_global_score_rank"] = (
        out["rosetta_selection_score"].rank(method="first").astype(int)
    )
    return out


def choose_candidates(df: pd.DataFrame, target: int, bucket_cap: int) -> pd.DataFrame:
    ordered = df.sort_values(
        [
            "rosetta_selection_score",
            "foldx_combo_ddg",
            "esm3_large_combo_relative_rank",
            "variant_id",
        ],
        ascending=[True, True, True, True],
    )

    selected: list[int] = []
    seen_sequences: set[str] = set()
    bucket_counts: dict[str, int] = {}

    def take(idx: int, row: pd.Series) -> None:
        selected.append(idx)
        seen_sequences.add(str(row["sequence"]))
        bucket = str(row["selection_bucket"])
        bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1

    for idx, row in ordered.iterrows():
        if len(selected) >= target:
            break
        if str(row["sequence"]) in seen_sequences:
            continue
        bucket = str(row["selection_bucket"])
        if bucket_cap > 0 and bucket_counts.get(bucket, 0) >= bucket_cap:
            continue
        take(idx, row)

    if len(selected) < target:
        for idx, row in ordered.iterrows():
            if len(selected) >= target:
                break
            if idx in selected or str(row["sequence"]) in seen_sequences:
                continue
            take(idx, row)

    if len(selected) != target:
        raise RuntimeError(f"Selected {len(selected)} candidates, expected {target}")

    out = df.loc[selected].copy()
    out = out.sort_values(
        [
            "rosetta_selection_score",
            "foldx_combo_ddg",
            "esm3_large_combo_relative_rank",
            "variant_id",
        ],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)
    out.insert(0, "rosetta_rank", range(1, len(out) + 1))
    out.insert(1, "rosetta_id", [f"rosetta_A_var{i:06d}" for i in range(1, len(out) + 1)])
    return out


def write_fasta(df: pd.DataFrame, path: Path) -> None:
    with path.open("w") as handle:
        for row in df.itertuples(index=False):
            handle.write(f">{row.rosetta_id}|{row.variant_id}|{row.mutation_code}\n")
            seq = str(row.sequence)
            for start in range(0, len(seq), 80):
                handle.write(seq[start : start + 80] + "\n")


def write_mutfiles(
    df: pd.DataFrame, outdir: Path, ref_seq: str, pdb_pose_length: int
) -> pd.DataFrame:
    mutdir = outdir / "mutfiles"
    if mutdir.exists():
        shutil.rmtree(mutdir)
    mutdir.mkdir(parents=True)

    rows = []
    mutfile_paths = []
    for row in df.itertuples(index=False):
        mutations = parse_mutations(row.mutation_code, ref_seq)
        lines = [f"total {len(mutations)}", str(len(mutations))]
        for wt, full_pos, mut in mutations:
            pose_pos = full_pos - 1
            if pose_pos < 1 or pose_pos > pdb_pose_length:
                raise ValueError(
                    f"Mutation {wt}{full_pos}{mut} cannot map to Rosetta pose index "
                    f"1..{pdb_pose_length}"
                )
            lines.append(f"{wt} {pose_pos} {mut}")
        path = mutdir / f"{row.rosetta_id}.mutfile"
        path.write_text("\n".join(lines) + "\n")
        mutfile_paths.append(str(path))
        rows.append(
            {
                "rosetta_id": row.rosetta_id,
                "variant_id": row.variant_id,
                "mutation_code": row.mutation_code,
                "rosetta_mutfile": str(path),
                "num_mutations": row.num_mutations,
            }
        )

    out = df.copy()
    out["rosetta_mutfile"] = mutfile_paths
    pd.DataFrame(rows).to_csv(outdir / "rosetta_mutfile_map.csv", index=False)
    return out


def write_chunks(df: pd.DataFrame, outdir: Path, chunks: int) -> None:
    if chunks <= 0:
        raise ValueError("--chunks must be positive")
    chunk_root = outdir / "chunks"
    if chunk_root.exists():
        shutil.rmtree(chunk_root)
    chunk_root.mkdir(parents=True)
    manifest = []
    for chunk_idx in range(chunks):
        sub = df.iloc[chunk_idx::chunks].copy()
        chunk_dir = chunk_root / f"chunk_{chunk_idx:02d}"
        chunk_dir.mkdir()
        sub.to_csv(chunk_dir / "rosetta_chunk.csv", index=False)
        with (chunk_dir / "job_list.tsv").open("w") as handle:
            for row in sub.itertuples(index=False):
                handle.write(f"{row.rosetta_id}\t{row.rosetta_mutfile}\n")
        manifest.append(
            {
                "chunk": f"chunk_{chunk_idx:02d}",
                "rows": int(len(sub)),
                "job_list": str(chunk_dir / "job_list.tsv"),
            }
        )
    pd.DataFrame(manifest).to_csv(outdir / "chunks_manifest.csv", index=False)


def validate_candidates(df: pd.DataFrame, ref_seq: str) -> pd.DataFrame:
    required = {
        "variant_id",
        "candidate_stage",
        "selection_bucket",
        "num_mutations",
        "mutation_code",
        "route_A_full_mutation_code",
        "sequence",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df["variant_id"].duplicated().any():
        dupes = df.loc[df["variant_id"].duplicated(), "variant_id"].head().tolist()
        raise ValueError(f"Duplicated variant_id values, examples: {dupes}")
    if df["sequence"].duplicated().any():
        dupes = df.loc[df["sequence"].duplicated(), "variant_id"].head().tolist()
        raise ValueError(f"Duplicated sequence rows, examples variant_id: {dupes}")

    rows = []
    for row in df.itertuples(index=False):
        mutation_code = str(row.mutation_code)
        full_code = str(row.route_A_full_mutation_code)
        if mutation_code != full_code:
            raise ValueError(
                f"{row.variant_id}: mutation_code differs from route_A_full_mutation_code"
            )
        tokens = {token.strip() for token in mutation_code.split(",") if token.strip()}
        missing_fixed = sorted(FIXED_BASE_MUTATIONS - tokens)
        if missing_fixed:
            raise ValueError(f"{row.variant_id}: missing fixed mutations {missing_fixed}")
        mutations = parse_mutations(mutation_code, ref_seq)
        expected = apply_mutations(ref_seq, mutations)
        if expected != str(row.sequence):
            raise ValueError(f"{row.variant_id}: sequence does not match mutation_code")
        rows.append(len(tokens - FIXED_BASE_MUTATIONS))

    out = df.copy()
    out["extra_mutations_after_fixed_base"] = rows
    return out


def write_readme(outdir: Path) -> None:
    text = f"""# Route A Rosetta inputs

This directory contains the selected Route A top500 candidates for Rosetta cartesian_ddg.

Main files:
- `route_A_selected_for_rosetta_top500.csv`: full selected table with all upstream scores.
- `route_A_selected_for_rosetta_top500_minimal.csv`: compact selected table.
- `route_A_selected_for_rosetta_top500.fasta`: selected sequences.
- `mutfiles/`: one Rosetta mutfile per candidate.
- `chunks/`: chunked job lists consumed by `run_route_A_rosetta_cartesian_ddg.sh`.

Recommended launch from project root:

Use `workflows/run_rosetta_cartesian_ddg.sh` with `PDB_FILE` and one generated
`MUTFILE`. The workflow writes a timestamped log under `logs/`.

After Rosetta finishes:

Use `scripts/screening/common/parse_rosetta_ddg.py` to merge completed `.ddg`
files.
"""
    (outdir / "README.md").write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--ref-fasta", type=Path, default=DEFAULT_REF_FASTA)
    parser.add_argument("--pdb", type=Path, default=DEFAULT_PDB)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--target", type=int, default=500)
    parser.add_argument("--chunks", type=int, default=10)
    parser.add_argument("--bucket-cap", type=int, default=80)
    args = parser.parse_args()

    ref_seq = read_reference(args.ref_fasta)
    pdb_seq = read_pdb_ca_sequence(args.pdb)
    expected_pdb_seq = ref_seq[1:232]
    if pdb_seq != expected_pdb_seq:
        raise ValueError(
            "PDB sequence does not match sfGFP positions 2-232. "
            f"pdb[:20]={pdb_seq[:20]} expected[:20]={expected_pdb_seq[:20]}"
        )

    df = pd.read_csv(args.input)
    df = validate_candidates(df, ref_seq)
    df = add_selection_scores(df)
    selected = choose_candidates(df, target=args.target, bucket_cap=args.bucket_cap)

    args.outdir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.pdb, args.outdir / args.pdb.name)
    selected = write_mutfiles(selected, args.outdir, ref_seq, len(pdb_seq))
    write_chunks(selected, args.outdir, args.chunks)
    write_fasta(selected, args.outdir / "route_A_selected_for_rosetta_top500.fasta")
    write_fasta(selected, args.outdir / "rosetta.fasta")

    full_csv = args.outdir / "route_A_selected_for_rosetta_top500.csv"
    minimal_csv = args.outdir / "route_A_selected_for_rosetta_top500_minimal.csv"
    selected.to_csv(full_csv, index=False)
    selected.to_csv(args.outdir / "rosetta.csv", index=False)
    selected[[col for col in MINIMAL_COLUMNS if col in selected.columns]].to_csv(
        minimal_csv, index=False
    )
    write_readme(args.outdir)

    summary = {
        "input": str(args.input),
        "input_rows": int(len(df)),
        "target": int(args.target),
        "selected": int(len(selected)),
        "bucket_cap": int(args.bucket_cap),
        "chunks": int(args.chunks),
        "score_weights": {
            col: {"weight": weight, "higher_is_better": higher}
            for col, (weight, higher) in SCORE_WEIGHTS.items()
        },
        "num_mutations": {
            str(k): int(v)
            for k, v in selected["num_mutations"].value_counts().sort_index().items()
        },
        "extra_mutations_after_fixed_base": {
            str(k): int(v)
            for k, v in selected["extra_mutations_after_fixed_base"]
            .value_counts()
            .sort_index()
            .items()
        },
        "candidate_stage": {
            str(k): int(v) for k, v in selected["candidate_stage"].value_counts().items()
        },
        "selection_bucket": {
            str(k): int(v)
            for k, v in selected["selection_bucket"].value_counts().items()
        },
        "foldx_combo_ddg": selected["foldx_combo_ddg"].describe().to_dict(),
        "esm3_large_combo_relative_percentile": selected[
            "esm3_large_combo_relative_percentile"
        ]
        .describe()
        .to_dict(),
        "rosetta_selection_score": selected["rosetta_selection_score"].describe().to_dict(),
        "outputs": {
            "full_csv": str(full_csv),
            "minimal_csv": str(minimal_csv),
            "fasta": str(args.outdir / "route_A_selected_for_rosetta_top500.fasta"),
            "mutfiles": str(args.outdir / "mutfiles"),
            "chunks": str(args.outdir / "chunks"),
        },
        "pdb": str(args.pdb),
        "rosetta_pose_position_rule": "sfGFP full position - 1; PDB sequence matches sfGFP positions 2-232",
    }
    (args.outdir / "selection_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
