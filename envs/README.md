# Environments

`core.yml` is sufficient for final-selection reproduction and release tests.
Heavy tools are intentionally isolated because their CUDA and Python
requirements conflict:

| Workflow | Development environment | Observed key version |
|---|---|---|
| ProteinMPNN | `mpnn` | Python 3.10, PyTorch 2.12 |
| ESM3 / ESM-C / MLP | `esm3_7b` | Python 3.12, `esm` 3.3.0 |
| ColabFold | `colabfold` | Python 3.13, ColabFold 1.6.1 |

FoldX and Rosetta are separately installed licensed tools. ThermoMPNN-D is
installed from its upstream repository. The table records the environment used
for this release; it is not a claim that every newer package combination has
been validated.
