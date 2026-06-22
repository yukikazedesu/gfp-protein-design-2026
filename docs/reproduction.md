# Reproduction

Run commands from the repository root.

## Lightweight release checks

```bash
conda env create -f envs/core.yml
conda activate gfp-design-core
python -m pip install -e .
python scripts/validate_release.py
python -m unittest discover -s tests -v
```

## Reproduce final selections

```bash
python scripts/select_final_candidates.py complement \
  --output-csv results/complement/reproduced_selection.csv

python scripts/select_final_candidates.py radical \
  --output-csv results/radical/reproduced_selection.csv
```

The selected mutation lists must match the committed final results. Tests check
this equality directly.

## Model-free generation checks

Repair 2B3P and validate the 2-232 sequence:

```bash
python scripts/preprocessing/repair_2b3p.py
```

Enumerate Conservative candidates under the current no-new-Cys policy:

```bash
python scripts/generation/conservative/enumerate_patch_candidates.py
python scripts/generation/conservative/build_single_double_universe.py
```

Prepare the 112 double-mask and 12 full-patch Complement tasks:

```bash
python scripts/generation/complement/prepare_mask_tasks.py
```

Prepare Radical A blocks from committed score inputs:

```bash
python scripts/generation/radical/01_select_site_top5_with_wt.py
python scripts/generation/radical/02_enumerate_single_group_blocks.py
python scripts/generation/radical/03_select_first_batch_top_blocks.py
python scripts/generation/radical/04_build_second_batch_combos.py
```

Step 05 additionally requires the private competition exclusion list:

```bash
EXCLUSION_CSV=/path/to/Exclusion_List_new.csv \
python scripts/generation/radical/05_prepare_raw_data.py
```

## Build the six-row submission CSV

```bash
python scripts/make_submission.py \
  --team-name YOUR_TEAM_NAME \
  --output submission.csv
```

## Expensive model stages

Files in `workflows/` are templates for manual execution. They use `nohup`,
write logs, and do not start merely by installing or testing the repository.
Set the required executable/repository paths through environment variables.

The complete bulk intermediates are not committed because they include model
caches, embeddings, MSAs, and tens of thousands of generated files. The compact
final-selection inputs are committed so the last decision step remains exactly
reproducible.

ESM3 generation reads `ESM3_API_KEY` from the environment. API keys must never
be passed as positional arguments or committed to the repository.
