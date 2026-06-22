# Methodology

## Objective

The workflow seeks sfGFP variants with improved fluorescence and thermal
stability while retaining maturation and the GFP beta-barrel. It does not treat
any single model as an oracle. Structure constraints define the search space,
three generators propose candidates, and independent brightness, sequence,
stability, and structure signals progressively shrink each pool.

## Structure preparation

PDB 2B3P contains the mature chromophore as non-standard residue `CRO`. The
repair script reconstructs standard T65, Y66, and G67 residues from the CRO atom
coordinates and idealizes the missing T65 carbonyl oxygen. The resulting chain
contains standard residues 2-232 and matches the project sfGFP sequence exactly.

See [structure_preparation.md](structure_preparation.md).

## Design-space controls

All mutation codes use 238-aa sfGFP numbering. M1 and the WT 233-238 tail are
restored after structure-core generation. The chromophore and tightly coupled
positions are excluded from routine design. New Cys is forbidden in the release
generators. Candidates are deduplicated against each other and, when supplied
privately, against the competition exclusion list.

## Candidate generation

The three generators intentionally use different priors:

1. Conservative searches the WT neighborhood using ProteinMPNN-supported amino
   acids in spatial patches and FoldX-supported single/double mutations.
2. Complement asks ESM3-large to fill two masked patch positions or an entire
   patch, forcing non-WT outputs and rejecting new Cys.
3. Radical transfers literature-supported stability modules into the project
   numbering and combines them with model-ranked patch blocks.

## Candidate evaluation

Early scores cover large pools:

- ESM-C embeddings + MLP full brightness regressor;
- ESM-C embeddings + MLP selected regressor trained on avGFP/amacGFP subsets;
- local ESM3-small masked-position or simultaneous-combination logits;
- ProteinMPNN score-only backbone compatibility;
- ThermoMPNN-D for single and candidate double mutants.

Expensive stages are applied only after rank/percentile fusion and diversity
selection: FoldX BuildModel, ESM3-large combination logits, Rosetta
cartesian_ddG, then ColabFold/refolding. pLDDT and pTM are used to reject folding
failures, not as evidence of fluorescence.

## ProteinMPNN terminology

Two ProteinMPNN modes are kept distinct:

- **conditional/backbone probabilities** provide per-position amino-acid
  preferences used for top-choice candidate generation;
- **score-only** evaluates a supplied complete 2-232 candidate sequence on the
  fixed backbone. Lower score generally indicates better backbone compatibility.

## Final selection

Each route retains two sequences. Conservative emphasizes low mutation count;
Complement selects the best overall candidate and a position-disjoint backup;
Radical combines its pre-ColabFold score with pLDDT, pTM, and PAE after hard
FoldX/Rosetta filters. All six sequences pass release-level reference, length,
mutation, uniqueness, fixed-tail, protected-position, and no-new-Cys checks.
