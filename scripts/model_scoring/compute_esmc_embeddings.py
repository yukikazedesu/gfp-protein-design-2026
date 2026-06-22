#!/usr/bin/env python3
"""Compute mean-pooled ESM-C embeddings for GFP sequence tables."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch


METADATA_COLUMNS = [
    "record_id",
    "source_gfp",
    "aa_mutations_raw",
    "source_mut_count",
    "seq_len",
    "brightness_raw",
    "brightness_norm_by_source_wt",
    "brightness_delta_to_source_wt",
    "sfGFP_mut_count",
    "sfGFP_mutations_aligned",
    "source_mutations_full_coords",
    "is_valid_reconstruction",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute residue mean-pooled ESM-C embeddings from a CSV containing "
            "record_id and sequence columns."
        )
    )
    parser.add_argument("--input-csv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-name", default="esmc_600m")
    parser.add_argument("--batch-size", default=32, type=int)
    parser.add_argument("--device", default=None, choices=["cuda", "cpu"])
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    parser.add_argument("--limit", default=None, type=int, help="Optional smoke-test row limit.")
    parser.add_argument("--include-invalid", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def prepare_table(args: argparse.Namespace) -> pd.DataFrame:
    df = pd.read_csv(args.input_csv)
    required = {"record_id", "sequence"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns in {args.input_csv}: {missing}")

    keep = df["sequence"].notna()
    if "is_valid_reconstruction" in df.columns and not args.include_invalid:
        valid = df["is_valid_reconstruction"].astype(str).str.lower().eq("true")
        keep &= valid

    skipped = len(df) - int(keep.sum())
    df = df.loc[keep].copy()
    if args.limit is not None:
        df = df.head(args.limit).copy()

    if df.empty:
        raise ValueError("No rows left after filtering.")

    df["sequence"] = df["sequence"].astype(str)
    bad_len = df["sequence"].str.len().eq(0)
    if bad_len.any():
        raise ValueError(f"Found {int(bad_len.sum())} empty sequence strings after filtering.")

    logging.info("input_csv=%s", args.input_csv)
    logging.info("rows_total=%d rows_used=%d rows_skipped=%d", len(keep), len(df), skipped)
    logging.info("sequence_lengths=%s", df["sequence"].str.len().value_counts().sort_index().to_dict())
    logging.info("unique_sequences=%d", df["sequence"].nunique())
    return df.reset_index(drop=True)


def output_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "embeddings": output_dir / "embeddings_mean.npy",
        "metadata": output_dir / "metadata.csv",
        "config": output_dir / "run_config.json",
        "progress": output_dir / "progress.json",
    }


def remove_previous_outputs(paths: dict[str, Path]) -> None:
    for path in paths.values():
        if path.exists():
            path.unlink()


def write_metadata(df: pd.DataFrame, path: Path) -> None:
    cols = [c for c in METADATA_COLUMNS if c in df.columns]
    cols = cols + [c for c in ["sequence"] if c in df.columns]
    df.loc[:, cols].to_csv(path, index=False)


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def mean_pool_batch(model, sequences: list[str], dtype: str) -> np.ndarray:
    tokens = model._tokenize(sequences)
    with torch.inference_mode():
        output = model(sequence_tokens=tokens)

    pooled = []
    for i, seq in enumerate(sequences):
        residue_embeddings = output.embeddings[i, 1 : 1 + len(seq)]
        pooled.append(residue_embeddings.float().mean(dim=0))

    array = torch.stack(pooled).cpu().numpy()
    return array.astype(np.float16 if dtype == "float16" else np.float32, copy=False)


def load_model(model_name: str, device_name: str | None):
    from esm.models.esmc import ESMC

    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    logging.info("loading_model=%s device=%s", model_name, device)
    model = ESMC.from_pretrained(model_name, device=device)
    model.eval()
    logging.info("model_loaded dtype=%s", next(model.parameters()).dtype)
    return model


def compute_embeddings(args: argparse.Namespace, df: pd.DataFrame) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = output_paths(args.output_dir)

    if args.overwrite:
        remove_previous_outputs(paths)

    output_exists = paths["embeddings"].exists()
    if output_exists and not args.resume:
        raise FileExistsError(
            f"{paths['embeddings']} already exists. Use --resume or --overwrite explicitly."
        )

    if args.dry_run:
        logging.info("dry_run=true")
        for key, path in paths.items():
            logging.info("%s=%s", key, path)
        return

    write_metadata(df, paths["metadata"])
    model = load_model(args.model_name, args.device)

    start = 0
    embeddings = None
    if args.resume and paths["embeddings"].exists() and paths["progress"].exists():
        progress = json.loads(paths["progress"].read_text())
        start = int(progress["next_index"])
        embeddings = np.load(paths["embeddings"], mmap_mode="r+")
        if embeddings.shape[0] != len(df):
            raise ValueError(
                f"Existing embedding rows ({embeddings.shape[0]}) do not match current rows ({len(df)})."
            )
        logging.info("resuming_from_index=%d", start)

    sequences = df["sequence"].tolist()
    if embeddings is None:
        first_end = min(args.batch_size, len(sequences))
        first_batch = mean_pool_batch(model, sequences[:first_end], args.dtype)
        embeddings = np.lib.format.open_memmap(
            paths["embeddings"],
            mode="w+",
            dtype=first_batch.dtype,
            shape=(len(sequences), first_batch.shape[1]),
        )
        embeddings[:first_end] = first_batch
        start = first_end
        save_json(paths["progress"], {"next_index": start, "total": len(sequences)})
        logging.info("embedding_shape=%s dtype=%s", embeddings.shape, embeddings.dtype)
        logging.info("processed=%d/%d", start, len(sequences))

    for begin in range(start, len(sequences), args.batch_size):
        end = min(begin + args.batch_size, len(sequences))
        embeddings[begin:end] = mean_pool_batch(model, sequences[begin:end], args.dtype)
        embeddings.flush()
        save_json(paths["progress"], {"next_index": end, "total": len(sequences)})
        logging.info("processed=%d/%d", end, len(sequences))

    save_json(
        paths["config"],
        {
            "input_csv": str(args.input_csv),
            "output_dir": str(args.output_dir),
            "model_name": args.model_name,
            "batch_size": args.batch_size,
            "device": args.device or ("cuda" if torch.cuda.is_available() else "cpu"),
            "dtype": args.dtype,
            "rows": len(sequences),
            "pooling": "mean over residue tokens, excluding BOS/EOS/PAD",
            "embeddings_file": paths["embeddings"].name,
            "metadata_file": paths["metadata"].name,
        },
    )
    save_json(paths["progress"], {"next_index": len(sequences), "total": len(sequences), "done": True})
    logging.info("done output_dir=%s", args.output_dir)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    df = prepare_table(args)
    compute_embeddings(args, df)


if __name__ == "__main__":
    main()
