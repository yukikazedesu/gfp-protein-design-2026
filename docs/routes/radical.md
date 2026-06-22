# Radical route

The Radical route transfers interpretable modules from published stable,
bright, or monomeric GFP/YFP variants into the project sfGFP numbering.

| Sub-route | Seed logic | Role |
|---|---|---|
| A, muGFP-like | Q69L + N164Y + F223D | large-scale stability search |
| B, mGreenLantern-like | N149K plus 206/221/223 interface logic | brightness/monomerization seed controls |
| C, extra-superfolder-like | N149K plus 1-2 of F46L/E126K/S208L | folding-robustness seed controls |
| D, hfYFP/mhYFP-inspired | local 149/195/206/167-175 clues | high-risk controls; position 203 protected |

The large search was Route A.

## Route A first batch

The fixed `Q69L/N164Y/F223D` base is expanded with G4, G8, G9, G10, and G12′
(G12 without already fixed position 223). At each site, WT and scored mutations
are ranked using ProteinMPNN conditional/backbone preferences, ESM3-small,
ThermoMPNN-D, FoldX, MPNN score-only, and both MLP brightness models. Top-five
site choices are enumerated into 10,623 non-empty single-group blocks.

## Route A second batch

- G12′+G4 and G12′+G8: top30 x top30;
- G12′+G4+G8: top20 x top20 x top20;
- all pairs among G4/G8/G9/G10: top30 squared;
- all triples: top20 cubed;
- four-way combination: top10 to the fourth power.

This produced 57,200 second-batch combinations and 67,823 unique Route A
candidates in total.

The source steps are numbered under `scripts/generation/radical/`. They use the
committed single-mutation score catalog and write to
`outputs/generation/radical/A/`. The private competition exclusion list can be
provided through `EXCLUSION_CSV` for step 05.

Route A then contracted to 3,000 FoldX/ESM3-large candidates, 500 Rosetta
candidates, and 100 ColabFold candidates. Both final Radical candidates came
from G8+G10 block combinations.
