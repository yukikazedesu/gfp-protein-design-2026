#!/usr/bin/env python3
"""Score one CSV with cached ESM-C embeddings and selected/full MLP models."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


class BrightnessMLP(nn.Module):
    def __init__(self, input_dim: int, hidden1: int, hidden2: int, dropout1: float, dropout2: float):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.LayerNorm(hidden1),
            nn.GELU(),
            nn.Dropout(dropout1),
            nn.Linear(hidden1, hidden2),
            nn.GELU(),
            nn.Dropout(dropout2),
        )
        self.reg_head = nn.Linear(hidden2, 1)
        self.cls_head = nn.Linear(hidden2, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.trunk(x)
        return self.reg_head(z).squeeze(-1), self.cls_head(z).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--selected-model", required=True, type=Path)
    parser.add_argument("--full-model", required=True, type=Path)
    parser.add_argument("--model-name", default="esmc_600m")
    parser.add_argument("--esmc-snapshot", type=Path, default=None)
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument("--score-batch-size", type=int, default=1024)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-prefix", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def load_mlp(model_path: Path, device: torch.device) -> tuple[BrightnessMLP, dict, dict]:
    checkpoint = torch.load(model_path, map_location=device)
    params = checkpoint["best_params"]
    feature_info = checkpoint["feature_info"]
    model = BrightnessMLP(
        input_dim=int(feature_info["input_dim"]),
        hidden1=int(params["hidden1"]),
        hidden2=int(params["hidden2"]),
        dropout1=float(params["dropout1"]),
        dropout2=float(params["dropout2"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    scalers = joblib.load(model_path.parent / "final_scalers.joblib")
    return model, checkpoint, scalers


def find_local_esmc_snapshot() -> Path | None:
    base = Path.home() / ".cache/huggingface/hub/models--EvolutionaryScale--esmc-600m-2024-12/snapshots"
    if not base.exists():
        return None
    candidates = [
        path
        for path in base.iterdir()
        if (path / "data/weights/esmc_600m_2024_12_v0.pth").exists()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: (path / "data/weights/esmc_600m_2024_12_v0.pth").stat().st_mtime)


def load_local_esmc_from_snapshot(snapshot: Path, device: torch.device):
    from accelerate import init_empty_weights
    from esm.models.esmc import ESMC
    from esm.tokenization import get_esmc_model_tokenizers

    weights_file = snapshot / "data/weights/esmc_600m_2024_12_v0.pth"
    if not weights_file.exists():
        raise FileNotFoundError(f"Missing ESM-C weight file: {weights_file}")

    logging.info("loading_esmc_from_local_snapshot=%s device=%s", snapshot, device)
    with init_empty_weights():
        model = ESMC(
            d_model=1152,
            n_heads=18,
            n_layers=36,
            tokenizer=get_esmc_model_tokenizers(),
            use_flash_attn=True,
        ).eval()
    state_dict = torch.load(weights_file, map_location="cpu")
    incompatible = model.load_state_dict(state_dict, strict=False, assign=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        logging.warning(
            "esmc_state_dict_incompatible missing=%d unexpected=%d",
            len(incompatible.missing_keys),
            len(incompatible.unexpected_keys),
        )
    model = model.to(device)
    if device.type != "cpu":
        model = model.to(torch.bfloat16)
    model.eval()
    logging.info("esmc_loaded dtype=%s", next(model.parameters()).dtype)
    return model


def load_esmc(model_name: str, device: torch.device, snapshot: Path | None):
    if snapshot is None and model_name == "esmc_600m":
        snapshot = find_local_esmc_snapshot()
    if snapshot is not None:
        return load_local_esmc_from_snapshot(snapshot, device)

    from esm.models.esmc import ESMC

    logging.info("loading_esmc model=%s device=%s", model_name, device)
    model = ESMC.from_pretrained(model_name, device=device)
    model.eval()
    logging.info("esmc_loaded dtype=%s", next(model.parameters()).dtype)
    return model


def mean_pool_batch(model, sequences: list[str]) -> np.ndarray:
    tokens = model._tokenize(sequences)
    with torch.inference_mode():
        output = model(sequence_tokens=tokens)

    pooled = []
    for i, seq in enumerate(sequences):
        residue_embeddings = output.embeddings[i, 1 : 1 + len(seq)]
        pooled.append(residue_embeddings.float().mean(dim=0))
    return torch.stack(pooled).cpu().numpy().astype(np.float32, copy=False)


def compute_or_load_embeddings(
    table: pd.DataFrame,
    cache_dir: Path,
    esmc_model,
    args: argparse.Namespace,
) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    emb_path = cache_dir / "embeddings_mean.npy"
    meta_path = cache_dir / "metadata.csv"
    progress_path = cache_dir / "progress.json"
    config_path = cache_dir / "run_config.json"

    if args.overwrite:
        for path in [emb_path, meta_path, progress_path, config_path]:
            if path.exists():
                path.unlink()

    if emb_path.exists() and progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if int(progress.get("total", -1)) == len(table) and progress.get("done"):
            logging.info("using_existing_embeddings path=%s", emb_path)
            return np.load(emb_path).astype(np.float32, copy=False)

    if emb_path.exists() and not args.resume:
        raise FileExistsError(f"{emb_path} exists. Use --resume or --overwrite.")

    table.loc[:, ["variant_id", "sequence"]].to_csv(meta_path, index=False)
    sequences = table["sequence"].astype(str).tolist()
    start = 0
    embeddings = None

    if args.resume and emb_path.exists() and progress_path.exists():
        progress = json.loads(progress_path.read_text())
        start = int(progress["next_index"])
        embeddings = np.load(emb_path, mmap_mode="r+")
        if embeddings.shape[0] != len(table):
            raise ValueError(f"Embedding rows {embeddings.shape[0]} != table rows {len(table)}")
        logging.info("resuming_embeddings path=%s start=%d", emb_path, start)

    if embeddings is None:
        first_end = min(args.embedding_batch_size, len(sequences))
        first_batch = mean_pool_batch(esmc_model, sequences[:first_end])
        embeddings = np.lib.format.open_memmap(
            emb_path,
            mode="w+",
            dtype=np.float32,
            shape=(len(sequences), first_batch.shape[1]),
        )
        embeddings[:first_end] = first_batch
        embeddings.flush()
        start = first_end
        save_json(progress_path, {"next_index": start, "total": len(sequences)})
        logging.info("embedding_shape=%s processed=%d/%d", embeddings.shape, start, len(sequences))

    for begin in range(start, len(sequences), args.embedding_batch_size):
        end = min(begin + args.embedding_batch_size, len(sequences))
        embeddings[begin:end] = mean_pool_batch(esmc_model, sequences[begin:end])
        embeddings.flush()
        save_json(progress_path, {"next_index": end, "total": len(sequences)})
        logging.info("processed_embeddings=%d/%d", end, len(sequences))

    save_json(
        config_path,
        {
            "input_csv": str(args.input_csv),
            "model_name": args.model_name,
            "rows": len(sequences),
            "embedding_batch_size": args.embedding_batch_size,
            "pooling": "mean over residue tokens, excluding BOS/EOS/PAD",
        },
    )
    save_json(progress_path, {"next_index": len(sequences), "total": len(sequences), "done": True})
    return np.asarray(embeddings, dtype=np.float32)


def build_features(table: pd.DataFrame, embeddings: np.ndarray, checkpoint: dict, scalers: dict) -> np.ndarray:
    feature_info = checkpoint["feature_info"]
    embedding_dim = int(feature_info["embedding_dim"])
    if embeddings.shape != (len(table), embedding_dim):
        raise ValueError(f"Embedding shape {embeddings.shape} incompatible with rows={len(table)} dim={embedding_dim}")

    numeric = pd.DataFrame(index=table.index)
    seq_len = table["sequence"].astype(str).str.len().astype(np.float32)
    mut_count = table["num_mutations"].astype(np.float32)
    for col in feature_info["numeric_cols"]:
        if col in {"source_mut_count", "sfGFP_mut_count"}:
            numeric[col] = mut_count
        elif col == "seq_len":
            numeric[col] = seq_len
        elif col in table.columns:
            numeric[col] = table[col].astype(np.float32)
        else:
            raise ValueError(f"Cannot build numeric feature: {col}")

    numeric_scaled = scalers["extra_scaler"].transform(numeric.to_numpy(dtype=np.float32))
    source_one_hot = np.zeros((len(table), len(feature_info["source_cols"])), dtype=np.float32)
    return np.concatenate([embeddings, numeric_scaled.astype(np.float32), source_one_hot], axis=1)


def predict_scores(model_pack: tuple[BrightnessMLP, dict, dict], table: pd.DataFrame, embeddings: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    model, checkpoint, scalers = model_pack
    x = build_features(table, embeddings, checkpoint, scalers)
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            xb = torch.from_numpy(x[start : start + batch_size]).to(device)
            reg, _ = model(xb)
            chunks.append(reg.detach().cpu().numpy())
    pred_scaled = np.concatenate(chunks)
    return scalers["y_scaler"].inverse_transform(pred_scaled.reshape(-1, 1)).reshape(-1)


def maybe_write(path: Path, table: pd.DataFrame, score_col: str, scores: np.ndarray, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        existing = pd.read_csv(path)
        if len(existing) == len(table) and score_col in existing.columns and existing[score_col].notna().all():
            logging.info("skip_existing_output path=%s", path)
            return
        raise FileExistsError(f"{path} exists but is incomplete. Use --overwrite.")
    out = table.copy()
    out[score_col] = scores
    out.to_csv(path, index=False)
    save_json(
        path.with_suffix(".summary.json"),
        {
            "output_csv": str(path),
            "rows": int(len(out)),
            "score_col": score_col,
            "score_min": float(np.min(scores)),
            "score_median": float(np.median(scores)),
            "score_max": float(np.max(scores)),
            "top_variant_id": str(out.loc[int(np.argmax(scores)), "variant_id"]),
        },
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    device = torch.device(args.device)
    prefix = args.output_prefix or args.input_csv.stem

    table = pd.read_csv(args.input_csv)
    if args.limit is not None:
        table = table.head(args.limit).copy()
    for col in ["variant_id", "sequence", "num_mutations"]:
        if col not in table.columns:
            raise ValueError(f"{args.input_csv} missing required column: {col}")
    if table["sequence"].astype(str).str.len().eq(0).any():
        raise ValueError("Found empty sequences.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.info("input_csv=%s rows=%d output_dir=%s cache_dir=%s", args.input_csv, len(table), args.output_dir, args.cache_dir)
    logging.info("selected_model=%s full_model=%s", args.selected_model, args.full_model)
    if args.dry_run:
        logging.info("dry_run=true")
        return

    selected_pack = load_mlp(args.selected_model, device)
    full_pack = load_mlp(args.full_model, device)
    esmc_model = load_esmc(args.model_name, device, args.esmc_snapshot)
    embeddings = compute_or_load_embeddings(table, args.cache_dir, esmc_model, args)

    selected_scores = predict_scores(selected_pack, table, embeddings, device, args.score_batch_size)
    full_scores = predict_scores(full_pack, table, embeddings, device, args.score_batch_size)

    selected_csv = args.output_dir / f"{prefix}_mlp_selected.csv"
    full_csv = args.output_dir / f"{prefix}_mlp_full.csv"
    combined_csv = args.output_dir / f"{prefix}_mlp_scores.csv"

    maybe_write(selected_csv, table, "mlp_score", selected_scores, args.overwrite)
    maybe_write(full_csv, table, "mlp_score", full_scores, args.overwrite)

    if combined_csv.exists() and not args.overwrite:
        existing = pd.read_csv(combined_csv)
        if (
            len(existing) == len(table)
            and "mlp_selected_score" in existing.columns
            and "mlp_full_score" in existing.columns
            and existing[["mlp_selected_score", "mlp_full_score"]].notna().all().all()
        ):
            logging.info("skip_existing_output path=%s", combined_csv)
        else:
            raise FileExistsError(f"{combined_csv} exists but is incomplete. Use --overwrite.")
    else:
        combined = table.copy()
        combined["mlp_selected_score"] = selected_scores
        combined["mlp_full_score"] = full_scores
        combined.to_csv(combined_csv, index=False)
        save_json(
            combined_csv.with_suffix(".summary.json"),
            {
                "output_csv": str(combined_csv),
                "rows": int(len(combined)),
                "selected_score_min": float(np.min(selected_scores)),
                "selected_score_median": float(np.median(selected_scores)),
                "selected_score_max": float(np.max(selected_scores)),
                "selected_top_variant_id": str(combined.loc[int(np.argmax(selected_scores)), "variant_id"]),
                "full_score_min": float(np.min(full_scores)),
                "full_score_median": float(np.median(full_scores)),
                "full_score_max": float(np.max(full_scores)),
                "full_top_variant_id": str(combined.loc[int(np.argmax(full_scores)), "variant_id"]),
            },
        )
    logging.info("done selected_csv=%s full_csv=%s combined_csv=%s", selected_csv, full_csv, combined_csv)


if __name__ == "__main__":
    main()
