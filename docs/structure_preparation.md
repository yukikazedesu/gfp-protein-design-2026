# 2B3P structure preparation

The original 2B3P chain A stores the mature GFP chromophore as `CRO A 66`.
ProteinMPNN and several energy tools expect canonical amino-acid residues, so
the structure is normalized before design:

1. retain chain A and resolved positions 2-232;
2. expand CRO atoms into standard T65, Y66, and G67;
3. reconstruct the missing T65 carbonyl oxygen in the peptide plane;
4. verify complete N/CA/C/O backbone atoms for every residue;
5. verify exact sequence identity to sfGFP positions 2-232;
6. write a standard-residue PDB and validation JSON.

`2B3P_sfGFP238_core_2_232_mpnn.pdb` is the canonical standard-residue MPNN
input. `2B3P_sfGFP238_core_2_232_foldx_repaired.pdb` is the subsequent FoldX
RepairPDB product used by energy and structural-comparison stages. They are kept
as separate files because they represent different preprocessing steps.

Run the model-free repair:

```bash
python scripts/preprocessing/repair_2b3p.py
```

The candidate core is 231 aa. Full candidates prepend M1 and append WT
`MDELYK` at positions 233-238. Full-length numbering is retained in every table;
ProteinMPNN core position equals full position minus one.
