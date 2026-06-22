#!/usr/bin/env python3
"""Select candidates and prepare FoldX BuildModel inputs."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


AA20 = set("ACDEFGHIKLMNPQRSTVWY")
MUTATION_RE = re.compile(r"^([A-Z])([0-9]+)([A-Z])$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-csv", type=Path, default=Path("data/private/conservative_total.csv"))
    parser.add_argument(
        "--thermompnn-csv",
        type=Path,
        default=Path("outputs/scoring/thermompnn_d/scores.csv"),
    )
    parser.add_argument("--reference-sequence", type=Path, default=Path("data/reference/sfgfp.txt"))
    parser.add_argument(
        "--repaired-pdb",
        type=Path,
        default=Path("data/reference/2B3P_sfGFP238_core_2_232_foldx_repaired.pdb"),
    )
    parser.add_argument("--foldx-bin", default="foldx")
    parser.add_argument("--outdir", type=Path, default=Path("outputs/screening/conservative/foldx"))
    parser.add_argument("--target-count", type=int, default=2800)
    parser.add_argument("--base-count", type=int, default=2300)
    parser.add_argument("--num-chunks", type=int, default=8)
    parser.add_argument("--chain", default="A")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_reference_sequence(path: Path) -> str:
    seq = "".join(
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.startswith(">")
    ).upper()
    bad = sorted(set(seq) - AA20)
    if bad:
        raise ValueError(f"Reference sequence contains unsupported residues: {bad}")
    return seq


def parse_mutations(text: str) -> list[tuple[str, int, str]]:
    value = str(text or "").strip()
    if not value or value == "WT" or value.lower() == "nan":
        return []
    mutations = []
    for token in value.replace(",", " ").split():
        match = MUTATION_RE.match(token)
        if not match:
            raise ValueError(f"Cannot parse mutation token {token!r} from {text!r}")
        wt, pos, mut = match.group(1), int(match.group(2)), match.group(3)
        mutations.append((wt, pos, mut))
    return mutations


def foldx_mutation_code(mutations: list[tuple[str, int, str]], chain: str) -> str:
    if not mutations:
        raise ValueError("FoldX BuildModel input cannot contain WT/no-mutation rows")
    return ",".join(f"{wt}{chain}{pos}{mut}" for wt, pos, mut in mutations) + ";"


def good_rank(series: pd.Series, higher_is_better: bool) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.rank(ascending=not higher_is_better, method="average", na_option="bottom", pct=True)


def load_tables(total_csv: Path, thermompnn_csv: Path) -> pd.DataFrame:
    total = pd.read_csv(total_csv, low_memory=False)
    if total["sequence"].astype(str).duplicated().any():
        raise ValueError(f"{total_csv} still contains duplicated sequences")

    thermo_cols = [
        "variant_id",
        "thermompnn_single_ddg_mean",
        "thermompnn_single_ddg_std",
        "thermompnn_additive_ddg_mean",
        "thermompnn_additive_ddg_std",
        "thermompnn_d_epistatic_ddg_mean",
        "thermompnn_d_epistatic_ddg_std",
        "thermompnn_d_epistasis_ddg_mean",
    ]
    if thermompnn_csv.exists():
        thermo = pd.read_csv(thermompnn_csv, usecols=lambda col: col in thermo_cols, low_memory=False)
        thermo = thermo.drop_duplicates("variant_id", keep="first")
        total = total.merge(thermo, on="variant_id", how="left", validate="one_to_one")
    else:
        for col in thermo_cols:
            if col != "variant_id":
                total[col] = np.nan
    return total


def add_scores(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    numeric_cols = [
        "mlp_selected_score",
        "mlp_full_score",
        "mpnn_score_only_mean",
        "esm3_mut_mean_delta_vs_wt",
        "esm3_mut_min_delta_vs_wt",
        "esm3_mut_mean_nll",
        "esm3_mut_top1_match_frac",
        "thermompnn_single_ddg_mean",
        "thermompnn_single_ddg_std",
        "thermompnn_d_epistatic_ddg_mean",
        "thermompnn_d_epistatic_ddg_std",
        "thermompnn_d_epistasis_ddg_mean",
    ]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out["rank_mlp_selected"] = good_rank(out["mlp_selected_score"], higher_is_better=True)
    out["rank_mlp_full"] = good_rank(out["mlp_full_score"], higher_is_better=True)
    out["rank_mpnn_score_only"] = good_rank(out["mpnn_score_only_mean"], higher_is_better=False)
    out["rank_esm_delta"] = good_rank(out["esm3_mut_mean_delta_vs_wt"], higher_is_better=True)
    out["rank_esm_min_delta"] = good_rank(out["esm3_mut_min_delta_vs_wt"], higher_is_better=True)
    out["rank_esm_nll"] = good_rank(out["esm3_mut_mean_nll"], higher_is_better=False)
    out["rank_esm_top1"] = good_rank(out["esm3_mut_top1_match_frac"], higher_is_better=True)

    base_rank_cols = [
        "rank_mlp_selected",
        "rank_mlp_full",
        "rank_mpnn_score_only",
        "rank_esm_delta",
        "rank_esm_min_delta",
        "rank_esm_nll",
        "rank_esm_top1",
    ]
    out["base_rank_mean"] = out[base_rank_cols].mean(axis=1)

    relevant_ddg = pd.Series(np.nan, index=out.index, dtype=float)
    relevant_std = pd.Series(np.nan, index=out.index, dtype=float)
    is_single = out["num_mutations"].astype(int).eq(1)
    is_double = out["num_mutations"].astype(int).eq(2)
    relevant_ddg.loc[is_single] = out.loc[is_single, "thermompnn_single_ddg_mean"]
    relevant_std.loc[is_single] = out.loc[is_single, "thermompnn_single_ddg_std"]
    relevant_ddg.loc[is_double] = out.loc[is_double, "thermompnn_d_epistatic_ddg_mean"]
    relevant_std.loc[is_double] = out.loc[is_double, "thermompnn_d_epistatic_ddg_std"]
    out["thermompnn_relevant_ddg"] = relevant_ddg
    out["thermompnn_relevant_std"] = relevant_std
    out["rank_thermompnn_relevant_ddg"] = good_rank(relevant_ddg, higher_is_better=False)

    # Use ThermoMPNN-D as a real signal for 1/2 mutants, but do not punish 3-5 mutants
    # for not having a ThermoMPNN-D score.
    out["combined_rank_mean"] = out["base_rank_mean"]
    has_thermo = out["num_mutations"].astype(int).isin([1, 2]) & relevant_ddg.notna()
    out.loc[has_thermo, "combined_rank_mean"] = (
        0.82 * out.loc[has_thermo, "base_rank_mean"]
        + 0.18 * out.loc[has_thermo, "rank_thermompnn_relevant_ddg"]
    )
    out["thermompnn_bonus"] = 0.0
    out.loc[has_thermo & (relevant_ddg <= -0.5), "thermompnn_bonus"] = -0.030
    out.loc[has_thermo & (relevant_ddg <= 0.0) & (relevant_ddg > -0.5), "thermompnn_bonus"] = -0.015
    out.loc[has_thermo & (relevant_ddg > 1.0), "thermompnn_bonus"] = 0.030
    out.loc[has_thermo & (relevant_std > 0.4), "thermompnn_bonus"] += 0.020
    out["mutation_count_penalty"] = out["num_mutations"].astype(int).map({1: 0.010, 2: 0.0, 3: 0.0, 4: 0.005, 5: 0.030}).fillna(0.050)
    out["foldx_selection_score"] = out["combined_rank_mean"] + out["thermompnn_bonus"] + out["mutation_count_penalty"]
    return out


def select_candidates(scored: pd.DataFrame, target_count: int, base_count: int) -> pd.DataFrame:
    ranked = scored.sort_values(
        ["foldx_selection_score", "base_rank_mean", "variant_id"],
        ascending=[True, True, True],
        kind="mergesort",
    ).copy()

    selected_idx: list[int] = []
    selected_set: set[int] = set()

    # High-confidence core.
    for idx in ranked.head(base_count).index:
        selected_idx.append(idx)
        selected_set.add(idx)

    # Diversity fill from the top scoring tail, with caps so one source/group does
    # not dominate the FoldX budget.
    target_group_cap = max(180, math.ceil(target_count * 0.18))
    target_source_cap = {
        "universe": math.ceil(target_count * 0.72),
        "double": math.ceil(target_count * 0.42),
        "single": math.ceil(target_count * 0.10),
    }
    min_mut_counts = {2: 650, 3: 450, 4: 650}
    max_mut_counts = {1: 180, 2: 1100, 3: 900, 4: 1050, 5: 220}

    def current_counts(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
        if frame.empty:
            return pd.Series(dtype=int), pd.Series(dtype=int), pd.Series(dtype=int)
        return (
            frame["group"].value_counts(),
            frame["source_table"].value_counts(),
            frame["num_mutations"].astype(int).value_counts(),
        )

    # First satisfy minimum representation for 2/3/4 mutations if needed.
    for mut_count, min_count in min_mut_counts.items():
        while len(selected_idx) < target_count:
            selected = scored.loc[selected_idx]
            _, _, mut_counts = current_counts(selected)
            if int(mut_counts.get(mut_count, 0)) >= min_count:
                break
            candidates = ranked.loc[
                (~ranked.index.isin(selected_set))
                & (ranked["num_mutations"].astype(int) == mut_count)
            ]
            if candidates.empty:
                break
            idx = int(candidates.index[0])
            selected_idx.append(idx)
            selected_set.add(idx)

    for idx, row in ranked.iterrows():
        if len(selected_idx) >= target_count:
            break
        if idx in selected_set:
            continue
        selected = scored.loc[selected_idx]
        group_counts, source_counts, mut_counts = current_counts(selected)
        mut_count = int(row["num_mutations"])
        if int(group_counts.get(row["group"], 0)) >= target_group_cap:
            continue
        if int(source_counts.get(row["source_table"], 0)) >= target_source_cap.get(row["source_table"], target_count):
            continue
        if int(mut_counts.get(mut_count, 0)) >= max_mut_counts.get(mut_count, target_count):
            continue
        selected_idx.append(int(idx))
        selected_set.add(int(idx))

    # If caps were too strict, fill remaining slots by score.
    for idx in ranked.index:
        if len(selected_idx) >= target_count:
            break
        if idx not in selected_set:
            selected_idx.append(int(idx))
            selected_set.add(int(idx))

    selected = scored.loc[selected_idx].copy()
    selected = selected.sort_values(
        ["foldx_selection_score", "base_rank_mean", "variant_id"],
        ascending=[True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    selected.insert(0, "foldx_selected_rank", np.arange(1, len(selected) + 1))
    return selected


def validate_selected(selected: pd.DataFrame, reference_sequence: str) -> pd.DataFrame:
    out = selected.copy()
    foldx_codes = []
    parsed_codes = []
    errors = []
    for row in out.itertuples(index=False):
        mutations = parse_mutations(row.mutation_code)
        if len(mutations) != int(row.num_mutations):
            errors.append((row.variant_id, row.mutation_code, "mutation count mismatch"))
            continue
        for wt, pos, mut in mutations:
            if not 2 <= pos <= 232:
                errors.append((row.variant_id, row.mutation_code, f"position {pos} outside PDB core 2-232"))
            elif reference_sequence[pos - 1] != wt:
                errors.append((row.variant_id, row.mutation_code, f"reference has {reference_sequence[pos - 1]} at {pos}"))
            elif mut not in AA20:
                errors.append((row.variant_id, row.mutation_code, f"unsupported mutant residue {mut}"))
        foldx_codes.append(foldx_mutation_code(mutations, "A"))
        parsed_codes.append(";".join(f"{wt}{pos}{mut}" for wt, pos, mut in mutations))
    if errors:
        raise ValueError(f"Selected candidate validation failed. Examples: {errors[:10]}")
    out["foldx_buildmodel_mutation"] = foldx_codes
    out["parsed_mutations"] = parsed_codes
    return out


def find_rotabase(foldx_bin: str) -> Path | None:
    resolved = shutil.which(foldx_bin)
    if resolved is None:
        return None
    candidate = Path(resolved).resolve().parent / "rotabase.txt"
    return candidate if candidate.exists() else None


def write_fasta(path: Path, selected: pd.DataFrame) -> None:
    lines = []
    for row in selected.itertuples(index=False):
        lines.append(f">{row.variant_id}|rank={row.foldx_selected_rank}|mut={row.mutation_code}")
        lines.append(str(row.sequence))
    path.write_text("\n".join(lines) + "\n")


def write_chunks(outdir: Path, selected: pd.DataFrame, repaired_pdb: Path, num_chunks: int) -> None:
    chunks_dir = outdir / "chunks"
    if chunks_dir.exists():
        shutil.rmtree(chunks_dir)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = math.ceil(len(selected) / num_chunks)
    pdb_name = repaired_pdb.name
    for chunk_idx in range(num_chunks):
        begin = chunk_idx * chunk_size
        end = min(begin + chunk_size, len(selected))
        if begin >= end:
            break
        chunk = selected.iloc[begin:end].copy()
        chunk_dir = chunks_dir / f"chunk_{chunk_idx:02d}"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repaired_pdb, chunk_dir / pdb_name)
        chunk[["foldx_selected_rank", "variant_id", "mutation_code", "foldx_buildmodel_mutation"]].to_csv(
            chunk_dir / "chunk_candidates.csv", index=False
        )
        (chunk_dir / "individual_list.txt").write_text("\n".join(chunk["foldx_buildmodel_mutation"]) + "\n")


def write_run_script(outdir: Path, repaired_pdb: Path, foldx_bin: str, num_chunks: int, rotabase: Path | None) -> None:
    script = outdir / "run_foldx_buildmodel_chunks.sh"
    pdb_name = repaired_pdb.name
    rotabase_line = ""
    if rotabase is not None:
        rotabase_line = (
            'if [[ ! -e "$chunk_dir/rotabase.txt" ]]; then\n'
            f'      ln -s "{rotabase}" "$chunk_dir/rotabase.txt"\n'
            "    fi\n"
        )
    script.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n\n"
        "usage() {\n"
        "  cat <<'EOF'\n"
        "Usage:\n"
        "  bash outputs/screening/conservative/foldx/run_foldx_buildmodel_chunks.sh [options]\n\n"
        "Options:\n"
        "  --max-jobs N      Parallel FoldX chunk jobs. Default: 8.\n"
        "  --overwrite       Remove old chunk FoldX outputs before running.\n"
        "  --dry-run         Print chunk commands only.\n"
        "  -h, --help        Show this help.\n"
        "EOF\n"
        "}\n\n"
        f'OUTDIR="{outdir.resolve()}"\n'
        f'FOLDX_BIN="{foldx_bin}"\n'
        f'PDB_NAME="{pdb_name}"\n'
        f"NUM_CHUNKS={num_chunks}\n"
        'LOG_DIR="$OUTDIR/logs"\n'
        'PID_FILE="$OUTDIR/foldx_buildmodel.pid"\n'
        "MAX_JOBS=8\n"
        "OVERWRITE=0\n"
        "DRY_RUN=0\n\n"
        "while [[ $# -gt 0 ]]; do\n"
        "  case \"$1\" in\n"
        "    --max-jobs) MAX_JOBS=\"$2\"; shift 2 ;;\n"
        "    --overwrite) OVERWRITE=1; shift ;;\n"
        "    --dry-run) DRY_RUN=1; shift ;;\n"
        "    -h|--help) usage; exit 0 ;;\n"
        "    *) echo \"Unknown option: $1\" >&2; usage; exit 1 ;;\n"
        "  esac\n"
        "done\n\n"
        'mkdir -p "$LOG_DIR"\n'
        'if [[ -s "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then\n'
        '  echo "FoldX BuildModel chunks already running with PID $(cat "$PID_FILE")"\n'
        "  exit 0\n"
        "fi\n\n"
        'RUN_LOG="$LOG_DIR/foldx_buildmodel_$(date +%F_%H%M%S).log"\n'
        "run_all() {\n"
        "  set -euo pipefail\n"
        '  echo "FoldX BuildModel started at $(date)"\n'
        '  echo "OUTDIR=$OUTDIR MAX_JOBS=$MAX_JOBS NUM_CHUNKS=$NUM_CHUNKS"\n'
        '  running=0\n'
        '  for chunk_dir in "$OUTDIR"/chunks/chunk_*; do\n'
        '    [[ -d "$chunk_dir" ]] || continue\n'
        f"{rotabase_line}"
        '    if [[ "$OVERWRITE" -eq 1 ]]; then\n'
        '      find "$chunk_dir" -maxdepth 1 -type f \\( -name "Dif_*.fxout" -o -name "Raw_*.fxout" -o -name "Average_*.fxout" -o -name "PdbList_*.fxout" -o -name "foldx_chunk.log" -o -name "*_Repair.fxout" \\) -delete\n'
        "    fi\n"
        '    cmd=( "$FOLDX_BIN" --command=BuildModel --pdb="$PDB_NAME" --mutant-file=individual_list.txt --numberOfRuns=1 --pH=7 --temperature=298 --output-file=foldx_combo )\n'
        '    if [[ "$DRY_RUN" -eq 1 ]]; then\n'
        '      printf "[dry-run] (cd %q && " "$chunk_dir"\n'
        '      printf "%q " "${cmd[@]}"\n'
        '      printf ")\\n"\n'
        "      continue\n"
        "    fi\n"
        "    (\n"
        '      cd "$chunk_dir"\n'
        '      echo "[$(date)] running $chunk_dir"\n'
        '      "${cmd[@]}" > foldx_chunk.log 2>&1\n'
        '      echo "[$(date)] done $chunk_dir"\n'
        "    ) &\n"
        "    running=$((running + 1))\n"
        '    if (( running >= MAX_JOBS )); then\n'
        "      wait -n\n"
        "      running=$((running - 1))\n"
        "    fi\n"
        "  done\n"
        '  if [[ "$DRY_RUN" -eq 0 ]]; then\n'
        "    wait\n"
        "  fi\n"
        '  echo "FoldX BuildModel finished at $(date)"\n'
        "}\n\n"
        'if [[ "$DRY_RUN" -eq 1 ]]; then\n'
        "  run_all\n"
        "  exit 0\n"
        "fi\n\n"
        'nohup bash -lc "$(declare -f run_all); OUTDIR=\"$OUTDIR\" FOLDX_BIN=\"$FOLDX_BIN\" PDB_NAME=\"$PDB_NAME\" NUM_CHUNKS=\"$NUM_CHUNKS\" LOG_DIR=\"$LOG_DIR\" MAX_JOBS=\"$MAX_JOBS\" OVERWRITE=\"$OVERWRITE\" DRY_RUN=0; run_all" > "$RUN_LOG" 2>&1 &\n'
        'echo $! > "$PID_FILE"\n'
        'echo "Started FoldX BuildModel chunks. PID: $(cat "$PID_FILE")"\n'
        'echo "Log: $RUN_LOG"\n'
        'echo "Watch: tail -f \\"$RUN_LOG\\""\n'
    )
    script.chmod(0o755)


def write_parse_script(outdir: Path) -> None:
    script = outdir / "parse_foldx_buildmodel_results.py"
    script.write_text(
        '''#!/usr/bin/env python3
"""Parse FoldX BuildModel chunk outputs and merge with selected candidates."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


def read_fxout(path: Path) -> pd.DataFrame:
    rows = []
    header = None
    for line in path.read_text(errors="ignore").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\\t")
        if len(parts) < 2:
            parts = line.split()
        if not parts:
            continue
        if parts[0] in {"Pdb", "pdb", "PDB"}:
            header = parts
            continue
        try:
            float(parts[1])
        except (ValueError, IndexError):
            continue
        if header and len(header) == len(parts):
            row = dict(zip(header, parts))
        else:
            row = {"Pdb": parts[0], "total energy": parts[1]}
            for idx, value in enumerate(parts[2:], start=2):
                row[f"field_{idx}"] = value
        rows.append(row)
    if not rows:
        raise ValueError(f"No FoldX rows parsed from {path}")
    df = pd.DataFrame(rows)
    df["source_fxout"] = str(path)
    return df


def mutation_index_from_pdb_name(name: str) -> int | None:
    # BuildModel names are usually something like WT_1.pdb or pdb_123_0.pdb.
    nums = [int(x) for x in re.findall(r"_(\\d+)(?:_|\\.|$)", str(name))]
    if not nums:
        return None
    return nums[-1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path("outputs/screening/conservative/foldx"))
    args = parser.parse_args()
    selected = pd.read_csv(args.outdir / "foldx_candidates_2800.csv")

    parsed = []
    for chunk_dir in sorted((args.outdir / "chunks").glob("chunk_*")):
        candidates = pd.read_csv(chunk_dir / "chunk_candidates.csv").reset_index(drop=True)
        fxouts = sorted(chunk_dir.glob("Dif_*.fxout"))
        if not fxouts:
            print(f"WARNING: no Dif_*.fxout found in {chunk_dir}")
            continue
        for fxout in fxouts:
            df = read_fxout(fxout)
            df["chunk"] = chunk_dir.name
            df["foldx_row_index_guess"] = df["Pdb"].map(mutation_index_from_pdb_name)
            if df["foldx_row_index_guess"].notna().all():
                # FoldX commonly uses 1-based indices for mutants in individual_list.
                idx = df["foldx_row_index_guess"].astype(int) - 1
                if idx.between(0, len(candidates) - 1).all():
                    mapped = candidates.iloc[idx.to_numpy()].reset_index(drop=True)
                    df = pd.concat([mapped, df.reset_index(drop=True)], axis=1)
            parsed.append(df)

    if not parsed:
        raise SystemExit("No FoldX result rows parsed.")
    result = pd.concat(parsed, ignore_index=True)
    result.to_csv(args.outdir / "foldx_buildmodel_results_raw_merged.csv", index=False)
    print(f"Parsed rows: {len(result)}")
    print(f"Output: {args.outdir / 'foldx_buildmodel_results_raw_merged.csv'}")


if __name__ == "__main__":
    main()
'''
    )
    script.chmod(0o755)


def main() -> None:
    args = parse_args()
    if args.outdir.exists() and any(args.outdir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{args.outdir} is not empty. Use --overwrite.")
    args.outdir.mkdir(parents=True, exist_ok=True)

    reference = read_reference_sequence(args.reference_sequence)
    scored = add_scores(load_tables(args.total_csv, args.thermompnn_csv))
    selected = select_candidates(scored, args.target_count, args.base_count)
    selected = validate_selected(selected, reference)

    # Keep a compact but useful table for downstream selection and result merging.
    selected.to_csv(args.outdir / f"foldx_candidates_{args.target_count}.csv", index=False)
    selected.to_csv(args.outdir / "foldx_candidates.csv", index=False)
    write_fasta(args.outdir / f"foldx_candidates_{args.target_count}.fasta", selected)
    write_fasta(args.outdir / "foldx_candidates.fasta", selected)
    (args.outdir / "individual_list.txt").write_text("\n".join(selected["foldx_buildmodel_mutation"]) + "\n")
    selected[
        [
            "foldx_selected_rank",
            "variant_id",
            "source_table",
            "group",
            "mutation_code",
            "num_mutations",
            "foldx_buildmodel_mutation",
            "foldx_selection_score",
            "base_rank_mean",
            "mlp_selected_score",
            "mlp_full_score",
            "mpnn_score_only_mean",
            "esm3_mut_mean_delta_vs_wt",
            "esm3_mut_min_delta_vs_wt",
            "thermompnn_relevant_ddg",
            "thermompnn_relevant_std",
        ]
    ].to_csv(args.outdir / "foldx_candidate_summary.csv", index=False)

    shutil.copy2(args.repaired_pdb, args.outdir / args.repaired_pdb.name)
    rotabase = find_rotabase(args.foldx_bin)
    if rotabase is not None:
        link = args.outdir / "rotabase.txt"
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(rotabase)

    write_chunks(args.outdir, selected, args.repaired_pdb, args.num_chunks)
    write_run_script(args.outdir, args.repaired_pdb, args.foldx_bin, args.num_chunks, rotabase)
    write_parse_script(args.outdir)

    summary = {
        "target_count": int(args.target_count),
        "selected_count": int(len(selected)),
        "base_count": int(args.base_count),
        "num_chunks": int(args.num_chunks),
        "input_total_csv": str(args.total_csv),
        "input_thermompnn_csv": str(args.thermompnn_csv),
        "repaired_pdb": str(args.repaired_pdb),
        "selection_rule": (
            "rank-fusion of MLP selected/full, MPNN score-only, ESM3-small mean/min delta, "
            "ESM NLL/top1, plus ThermoMPNN-D relevant ddG for single/double mutants; "
            "then diversity fill with source/group/mutation-count caps"
        ),
        "source_counts": {str(k): int(v) for k, v in selected["source_table"].value_counts().items()},
        "group_counts": {str(k): int(v) for k, v in selected["group"].value_counts().items()},
        "num_mutations_counts": {str(k): int(v) for k, v in selected["num_mutations"].value_counts().sort_index().items()},
        "thermompnn_relevant_ddg_counts": {
            "not_null": int(selected["thermompnn_relevant_ddg"].notna().sum()),
            "lte_0": int((selected["thermompnn_relevant_ddg"] <= 0).sum()),
            "lte_minus_0p5": int((selected["thermompnn_relevant_ddg"] <= -0.5).sum()),
        },
        "metric_medians": {
            col: float(pd.to_numeric(selected[col], errors="coerce").median())
            for col in [
                "mlp_selected_score",
                "mlp_full_score",
                "mpnn_score_only_mean",
                "esm3_mut_mean_delta_vs_wt",
                "esm3_mut_min_delta_vs_wt",
                "thermompnn_relevant_ddg",
            ]
        },
    }
    (args.outdir / "selection_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")

    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
    print(f"Wrote FoldX candidate files to: {args.outdir}")
    print(f"Run dry-run check: bash {args.outdir / 'run_foldx_buildmodel_chunks.sh'} --dry-run")
    print(f"Run FoldX later: bash {args.outdir / 'run_foldx_buildmodel_chunks.sh'} --overwrite --max-jobs 8")


if __name__ == "__main__":
    main()
