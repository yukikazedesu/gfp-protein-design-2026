# Complement route

This route adds candidates not covered by the Conservative, Radical, or prior
finale pools. It uses ESM3-large as a sequence generator rather than expanding
ProteinMPNN top-five choices further.

## ESM3 mask tasks

- Double-mask: all within-patch position pairs, 112 tasks, 120 accepted samples
  per task, temperature 0.8, 13,440 accepted generations.
- Multi-mask: mask every position in each of 12 patches, 12 tasks, 500 accepted
  samples per task, temperature 1.5, 6,000 accepted generations.
- Masked positions are forced away from WT and generated Cys is rejected.

Observed outputs:

- 5,830 unique double mutants, of which 5,184 were new;
- 5,690 unique multi-mask sequences, of which 5,652 were new;
- 3,413 additional no-Cys single mutants not already covered;
- 14,249 unique candidates entered the main Complement funnel.

Prepare tasks without calling a model:

```bash
python scripts/generation/complement/prepare_mask_tasks.py
```

Generation uses `ESM3_API_KEY` from the environment. The script is not launched
by tests or CI.

## Diagnostic enumeration layers

Separate FoldX/MLP layers were also built for coverage analysis:

- 34,104 conservative stable doubles;
- 12,318 stability-plus-brightness middle-layer doubles;
- 178 brightness-driven exploratory doubles.

The final main funnel used the 14,249 genuinely new ESM3/single candidates:
5,000 ESM3-large, 1,500 FoldX, 200 Rosetta, and 50 ColabFold candidates. Final
candidate 2 is required to share no mutated position with candidate 1.
