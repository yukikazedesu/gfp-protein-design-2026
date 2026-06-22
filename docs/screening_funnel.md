# Unified screening funnel

## Stage responsibilities

| Stage | Signal | Scope |
|---|---|---|
| MLP full | broad brightness trend | all route candidates |
| MLP selected | near-sfGFP brightness trend | all route candidates |
| ESM3-small | evolutionary/sequence plausibility | all route candidates |
| ProteinMPNN score-only | backbone compatibility | all route candidates |
| ThermoMPNN-D | single/double ddG | single and candidate double mutants |
| FoldX BuildModel | explicit combination ddG | rank-fused shortlist |
| ESM3-large | high-capacity combination logits | expensive shortlist; conservative later expanded to all FoldX-2800 |
| Rosetta cartesian_ddG | higher-cost stability refinement | smaller shortlist |
| ColabFold/refold | global fold-risk rejection | final validation set |

Metrics with different units are converted to within-pool ranks or percentiles
before fusion. Selection also uses source, patch, and mutation-count quotas so a
single model or mutation family cannot monopolize the next stage.

## Executed funnel sizes

| Route | Initial | FoldX | Rosetta | ColabFold | Final |
|---|---:|---:|---:|---:|---:|
| Conservative | 86,258 | 2,800 | 400 | 60 | 2 |
| Complement | 14,249 | 1,500 | 200 | 50 | 2 |
| Radical A | 67,823 | 3,000 | 500 | 100 | 2 |

Complement scores 5,000 candidates with ESM3-large before its FoldX-1,500
stage. Radical A applies FoldX and ESM3-large to the same 3,000-candidate
shortlist. Conservative initially scored a Rosetta-derived ESM3-large subset,
then expanded ESM3-large scoring to all 2,800 FoldX candidates.

Compact machine-readable counts and original stage summaries are in
`configs/screening_funnel.json` and `results/pipeline_summaries/`.
