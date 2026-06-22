# GFP Protein Design 2026

Source code, compact provenance data, and six final candidates for engineering
sfGFP toward higher fluorescence and improved thermal stability.

The project separates **candidate generation** from **candidate evaluation**.
Three routes explore different parts of sequence space, then converge on one
multi-stage screening funnel.

```mermaid
flowchart TD
    A[2B3P structure + sfGFP sequence] --> B[Repair CRO to T65/Y66/G67]
    B --> C[Design core: positions 2-232]
    C --> D[Protected positions + no-new-Cys policy]
    D --> E1[Conservative<br/>MPNN patch enumeration + FoldX single/double]
    D --> E2[Complement<br/>ESM3-large double/multi-mask generation]
    D --> E3[Radical<br/>literature modules + ranked patch blocks]
    E1 --> F[MLP full + selected<br/>ESM3-small<br/>MPNN score-only]
    E2 --> F
    E3 --> F
    F --> G[ThermoMPNN-D<br/>single/double candidates]
    G --> H[FoldX BuildModel + ESM3-large]
    H --> I[Rosetta cartesian_ddG]
    I --> J[ColabFold / refold structure validation]
    J --> K[2 candidates per route]
```

## Design boundary

- Full submission sequences are 238 aa and use full-length sfGFP numbering.
- The experimentally resolved structure core is positions 2-232 (231 aa).
- Position 1 is fixed as `M`; positions 233-238 remain the WT tail `MDELYK`.
- The mature chromophore in 2B3P is stored as non-standard `CRO`; it is expanded
  to standard `T65/Y66/G67` before ProteinMPNN and energy calculations.
- The release generator forbids introducing new Cys while preserving WT Cys.
- Chromophore residues and strongly coupled positions are protected from routine
  design. Route-specific literature mutations are explicit exceptions.

Machine-readable constraints are in `configs/design_constraints.json`; the 12
spatial patches are in `configs/patches.json`.

## Three candidate-generation routes

| Route | Generation strategy | Initial unique pool | Expensive funnel |
|---|---|---:|---|
| Conservative | 12 ProteinMPNN-informed patch Cartesian products plus FoldX-derived single/double mutants | 86,258 | 2,800 FoldX → 400 Rosetta → 60 ColabFold |
| Complement | 193-position single-mutant expansion plus ESM3-large double- and full-patch mask generation | 14,249 new | 5,000 ESM3-large → 1,500 FoldX → 200 Rosetta → 50 ColabFold |
| Radical A | `Q69L/N164Y/F223D` base plus ranked G4/G8/G9/G10/G12′ blocks | 67,823 | 3,000 FoldX/ESM3-large → 500 Rosetta → 100 ColabFold |

Detailed route descriptions:

- [Conservative](docs/routes/conservative.md)
- [Complement](docs/routes/complement.md)
- [Radical](docs/routes/radical.md)
- [Unified screening funnel](docs/screening_funnel.md)

## Final candidates

Final candidates are intentionally committed: they are small, are the actual
workflow deliverable, and make the submission auditable.

| Route | Candidate | Mutations | FoldX ddG | Rosetta ddG | ColabFold pLDDT / pTM |
|---|---|---|---:|---:|---:|
| Conservative | C1 | S2G, K166T | -2.291 | -4.513 | 96.07 / 0.91 |
| Conservative | C2 | V93I, R109K, E111V | -2.582 | -4.106 | 96.18 / 0.91 |
| Complement | P1 | K162L, N164T, Y182W, Q184R | -0.193 | -5.676 | 96.07 / 0.91 |
| Complement | P2 | T43I, F223Y | -0.385 | -4.031 | 96.13 / 0.91 |
| Radical A | R1 | Q69L, N149K, N164Y, K166T, R168E, F223D, A227G | -3.248 | -7.520 | 96.28 / 0.91 |
| Radical A | R2 | Q69L, N149K, N164Y, K166T, R168K, Y200F, F223D, A227D | -3.900 | -12.060 | 96.26 / 0.91 |

CSV, FASTA, representative rank-001 PDBs, and score JSON files are under
`results/{conservative,complement,radical}/`.

## Repository layout

```text
configs/                 design constraints, patches, route plans, funnel sizes
data/reference/          original/repaired 2B3P and sfGFP sequence
data/route_inputs/       compact inputs required by generation code
docs/routes/             route-specific generation descriptions
results/                 final candidates and compact stage summaries
scripts/preprocessing/   2B3P chromophore repair
scripts/generation/      Conservative, Complement, and Radical generators
scripts/model_scoring/   MLP, ESM3, ThermoMPNN-D scoring
scripts/screening/       FoldX/Rosetta/ColabFold preparation and parsing
src/gfp_design/          shared validation and final-selection logic
tests/                   model-free integrity and reproduction tests
workflows/               manual nohup launch templates with log files
```

## Quick validation

```bash
conda env create -f envs/core.yml
conda activate gfp-design-core
python -m pip install -e .
python scripts/validate_release.py
python -m unittest discover -s tests -v
```

Generate the six-row submission file:

```bash
python scripts/make_submission.py --team-name YOUR_TEAM --output submission.csv
```

## Reproduction scope

Lightweight generation steps, constraints, final selection, and validation are
included. Model caches, embeddings, journal PDFs, competition-private datasets,
and bulk FoldX/Rosetta/ColabFold outputs are excluded. Heavy-model commands are
provided as `nohup` templates and must be launched manually.

See [reproduction.md](docs/reproduction.md),
[model_versions.md](docs/model_versions.md), and
[data_sources.md](docs/data_sources.md).

## Important historical note

The legacy MPNN patch universe contained 4,705 sequences introducing a new Cys,
although the intended design policy was no-new-Cys. One remained in the
FoldX-2,800 set; none reached Rosetta, ColabFold, or the final candidates. The
release enumerator enforces no-new-Cys by default and exposes `--allow-cys` only
to reproduce the legacy gross enumeration.

Computational scores are prioritization signals, not experimental proof of
brightness or thermal stability.
