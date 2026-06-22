# Conservative route

This route searches close to WT and prioritizes low mutation count.

## Patch enumeration

Fifty-five unique positions are organized into 12 spatial/functional patches
G1-G12. ProteinMPNN conditional probabilities were calculated across multiple
seeds. Amino acids entering a per-seed top-five set were unioned, WT was retained
as a no-mutation choice, and patch-level Cartesian products were enumerated.

The legacy patch choices produced 50,255 gross combinations, 50,245 after the
private exclusion list, and 50,212 unique sequences. The exact recorded choices
are in `configs/patches.json`.

```bash
# Current no-new-Cys policy
python scripts/generation/conservative/enumerate_patch_candidates.py

# Gross legacy enumeration, before private exclusion filtering
python scripts/generation/conservative/enumerate_patch_candidates.py --allow-cys
```

The legacy pool included 4,705 new-Cys candidates. This is retained as an audit
note, not endorsed as the current design behavior.

## Single and double mutation pools

FoldX PositionScan covered 193 positions and 3,476 no-Cys substitutions:

- 624 entries had ddG < 0 across 115 positions;
- expanding all no-Cys substitutions at those positions produced 2,070 raw
  single mutants; 2,011 remained as newly contributed single candidates after
  cross-pool sequence deduplication;
- 264 specific entries had ddG < -0.5 kcal/mol;
- cross-position pairs of these entries produced 34,104 double mutants.

```bash
python scripts/generation/conservative/build_single_double_universe.py \
  --exclusion /path/to/private/Exclusion_List_new.csv
```

The combined unique score pool contained 86,258 candidates. MLP full/selected,
ESM3-small, MPNN score-only, and relevant ThermoMPNN-D evidence selected 2,800
for FoldX, 400 for Rosetta, and 60 for ColabFold. Two low-risk candidates were
retained.
