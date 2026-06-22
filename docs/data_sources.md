# Data sources and redistribution

## Included

- Project sfGFP 238-aa reference sequence.
- Original PDB 2B3P chain-A structure, the standard-residue MPNN core, and the
  subsequent FoldX-repaired core used by energy calculations.
- Compact ProteinMPNN probability tables, FoldX PositionScan summary, Radical
  single-mutation score catalog, and literature-module manifests required by
  the included generation code.
- Compact final-selection inputs for the complement and radical routes.
- Six final sequences, summary metrics, and representative rank-001 structures.

PDB entry 2B3P is available from the RCSB Protein Data Bank:
<https://www.rcsb.org/structure/2B3P>.

## Not included

- Competition-provided spreadsheets, exclusion lists, and submission documents.
- Copies of journal articles.
- Full training datasets and ESM-C embeddings.
- Model weights and Hugging Face caches.
- Bulk ProteinMPNN, FoldX, Rosetta, ESM3, and ColabFold outputs.

The omitted material must be obtained from its original provider under the
applicable terms. Do not add it to this repository without checking
redistribution permission.

Some committed summary tables preserve project-relative paths to omitted bulk
artifacts. These fields are provenance records, not promises that every
intermediate file is included in the compact release.
