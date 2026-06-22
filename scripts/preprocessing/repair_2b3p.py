#!/usr/bin/env python3
"""Repair 2B3P chain A into a standard-residue sfGFP core for ProteinMPNN.

The 2B3P crystal structure contains the mature chromophore as a non-standard
CRO residue. ProteinMPNN expects standard amino-acid residues, so this script
expands CRO back to T65/Y66/G67 for MPNN input. It intentionally keeps only the
experimentally resolved sfGFP core residues 2-232; M1 and 233-238 are absent in
2B3P and should be appended to generated sequences after MPNN.
"""

from __future__ import annotations

import json
import math
import argparse
from dataclasses import dataclass, replace
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
INPUT_PDB = ROOT / "data/reference/2B3P_original.pdb"
REFERENCE_SEQ = ROOT / "data/reference/sfgfp.txt"
OUT_DIR = ROOT / "outputs/preprocessing"
OUT_PDB = OUT_DIR / "2B3P_sfGFP238_core_2_232_mpnn.pdb"
OUT_POSITIONS = OUT_DIR / "2B3P_sfGFP238_core_2_232_mpnn_design_positions.txt"
OUT_REPORT = OUT_DIR / "2B3P_sfGFP238_core_2_232_mpnn_validation.json"

CANONICAL_DESIGN_POSITIONS = [
    6,
    26,
    52,
    101,
    109,
    117,
    129,
    132,
    151,
    157,
    166,
    172,
    173,
    182,
    190,
    193,
    194,
    211,
    212,
    214,
    215,
    223,
    230,
    231,
    232,
]

AA3_TO_AA1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}


@dataclass(frozen=True)
class Atom:
    name: str
    altloc: str
    resname: str
    chain: str
    resseq: int
    icode: str
    x: float
    y: float
    z: float
    occupancy: float
    bfactor: float
    element: str
    charge: str

    @classmethod
    def from_pdb_line(cls, line: str) -> "Atom":
        return cls(
            name=line[12:16].strip(),
            altloc=line[16].strip(),
            resname=line[17:20].strip(),
            chain=line[21].strip(),
            resseq=int(line[22:26]),
            icode=line[26].strip(),
            x=float(line[30:38]),
            y=float(line[38:46]),
            z=float(line[46:54]),
            occupancy=float(line[54:60]),
            bfactor=float(line[60:66]),
            element=line[76:78].strip(),
            charge=line[78:80].strip(),
        )

    def to_pdb_line(self, serial: int) -> str:
        atom_name = self.name
        if len(atom_name) < 4 and (self.element or atom_name[0]).isalpha():
            atom_name = f" {atom_name:<3}"
        else:
            atom_name = f"{atom_name:<4}"
        return (
            f"ATOM  {serial:5d} {atom_name}{self.altloc or ' ':1s}"
            f"{self.resname:>3s} {self.chain:1s}{self.resseq:4d}{self.icode or ' ':1s}"
            f"   {self.x:8.3f}{self.y:8.3f}{self.z:8.3f}"
            f"{self.occupancy:6.2f}{self.bfactor:6.2f}          "
            f"{(self.element or self.name[0]):>2s}{self.charge:>2s}"
        )


def vec(a: Atom, b: Atom) -> tuple[float, float, float]:
    return (a.x - b.x, a.y - b.y, a.z - b.z)


def norm(v: tuple[float, float, float]) -> float:
    return math.sqrt(sum(c * c for c in v))


def unit(v: tuple[float, float, float]) -> tuple[float, float, float]:
    n = norm(v)
    if n == 0:
        raise ValueError("Cannot normalize a zero-length vector.")
    return tuple(c / n for c in v)


def add(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def scale(v: tuple[float, float, float], s: float) -> tuple[float, float, float]:
    return (v[0] * s, v[1] * s, v[2] * s)


def carbonyl_oxygen_from_plane(ca: Atom, c: Atom, next_n: Atom) -> tuple[float, float, float]:
    """Place a carbonyl oxygen in the CA-C-N peptide plane.

    CRO lacks the normal T65 carbonyl oxygen. The direction opposite the CA and
    next-N bond bisector gives a simple trigonal-planar carbonyl geometry.
    """

    u_ca = unit(vec(ca, c))
    u_n = unit(vec(next_n, c))
    direction = unit(scale(add(u_ca, u_n), -1.0))
    co_length = 1.229
    o = add((c.x, c.y, c.z), scale(direction, co_length))
    return o


def load_atoms(path: Path) -> tuple[list[Atom], dict[str, Atom]]:
    standard_atoms: list[Atom] = []
    cro_atoms: dict[str, Atom] = {}
    for line in path.read_text().splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        atom = Atom.from_pdb_line(line)
        if atom.chain != "A":
            continue
        if atom.altloc not in ("", "A"):
            continue
        if atom.resname == "CRO" and atom.resseq == 66:
            cro_atoms[atom.name] = atom
            continue
        if line.startswith("ATOM  ") and 2 <= atom.resseq <= 232:
            standard_atoms.append(atom)
    return standard_atoms, cro_atoms


def make_atom(template: Atom, name: str, resname: str, resseq: int, element: str | None = None) -> Atom:
    return replace(
        template,
        name=name,
        altloc="",
        resname=resname,
        chain="A",
        resseq=resseq,
        icode="",
        element=element or name[0],
        charge="",
    )


def expand_cro(cro: dict[str, Atom]) -> list[Atom]:
    required = {
        "N1",
        "CA1",
        "CB1",
        "CG1",
        "OG1",
        "C1",
        "N2",
        "CA2",
        "CB2",
        "CG2",
        "CD1",
        "CD2",
        "CE1",
        "CE2",
        "CZ",
        "OH",
        "C2",
        "O2",
        "N3",
        "CA3",
        "C3",
        "O3",
    }
    missing = sorted(required.difference(cro))
    if missing:
        raise ValueError(f"CRO is missing required atoms: {missing}")

    o65_xyz = carbonyl_oxygen_from_plane(cro["CA1"], cro["C1"], cro["N2"])
    o65 = replace(
        cro["C1"],
        name="O",
        altloc="",
        resname="THR",
        chain="A",
        resseq=65,
        icode="",
        x=o65_xyz[0],
        y=o65_xyz[1],
        z=o65_xyz[2],
        element="O",
        charge="",
    )

    t65 = [
        make_atom(cro["N1"], "N", "THR", 65, "N"),
        make_atom(cro["CA1"], "CA", "THR", 65, "C"),
        make_atom(cro["C1"], "C", "THR", 65, "C"),
        o65,
        make_atom(cro["CB1"], "CB", "THR", 65, "C"),
        make_atom(cro["OG1"], "OG1", "THR", 65, "O"),
        make_atom(cro["CG1"], "CG2", "THR", 65, "C"),
    ]
    y66 = [
        make_atom(cro["N2"], "N", "TYR", 66, "N"),
        make_atom(cro["CA2"], "CA", "TYR", 66, "C"),
        make_atom(cro["C2"], "C", "TYR", 66, "C"),
        make_atom(cro["O2"], "O", "TYR", 66, "O"),
        make_atom(cro["CB2"], "CB", "TYR", 66, "C"),
        make_atom(cro["CG2"], "CG", "TYR", 66, "C"),
        make_atom(cro["CD1"], "CD1", "TYR", 66, "C"),
        make_atom(cro["CD2"], "CD2", "TYR", 66, "C"),
        make_atom(cro["CE1"], "CE1", "TYR", 66, "C"),
        make_atom(cro["CE2"], "CE2", "TYR", 66, "C"),
        make_atom(cro["CZ"], "CZ", "TYR", 66, "C"),
        make_atom(cro["OH"], "OH", "TYR", 66, "O"),
    ]
    g67 = [
        make_atom(cro["N3"], "N", "GLY", 67, "N"),
        make_atom(cro["CA3"], "CA", "GLY", 67, "C"),
        make_atom(cro["C3"], "C", "GLY", 67, "C"),
        make_atom(cro["O3"], "O", "GLY", 67, "O"),
    ]
    return t65 + y66 + g67


def residue_sequence(atoms: list[Atom]) -> str:
    residues: dict[int, str] = {}
    for atom in atoms:
        residues.setdefault(atom.resseq, atom.resname)
    return "".join(AA3_TO_AA1.get(residues[i], "X") for i in sorted(residues))


def backbone_complete(atoms: list[Atom]) -> list[int]:
    by_residue: dict[int, set[str]] = {}
    for atom in atoms:
        by_residue.setdefault(atom.resseq, set()).add(atom.name)
    return [i for i in sorted(by_residue) if not {"N", "CA", "C", "O"}.issubset(by_residue[i])]


def write_pdb(atoms: list[Atom], path: Path) -> None:
    lines = [
        "REMARK   1 ProteinMPNN input derived from 2B3P chain A.",
        "REMARK   2 Contains experimentally resolved sfGFP residues 2-232 only.",
        "REMARK   3 CRO A 66 was expanded to standard T65/Y66/G67; T65 O was idealized.",
        "REMARK   4 Append M1 and MDELYK233-238 to generated sequences after ProteinMPNN.",
    ]
    for serial, atom in enumerate(atoms, 1):
        lines.append(atom.to_pdb_line(serial))
    lines.append(f"TER   {len(atoms) + 1:5d}      GLY A 232")
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-pdb", type=Path, default=INPUT_PDB)
    parser.add_argument("--reference", type=Path, default=REFERENCE_SEQ)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out_pdb = args.out_dir / OUT_PDB.name
    out_positions = args.out_dir / OUT_POSITIONS.name
    out_report = args.out_dir / OUT_REPORT.name

    reference = args.reference.read_text().strip()
    if len(reference) != 238:
        raise ValueError(f"Expected 238 aa sfGFP reference, got {len(reference)} aa.")

    standard_atoms, cro_atoms = load_atoms(args.input_pdb)
    by_residue: dict[int, list[Atom]] = {}
    for atom in standard_atoms:
        if atom.resseq in (65, 66, 67):
            continue
        by_residue.setdefault(atom.resseq, []).append(atom)
    for atom in expand_cro(cro_atoms):
        by_residue.setdefault(atom.resseq, []).append(atom)

    repaired_atoms: list[Atom] = []
    for resseq in range(2, 233):
        atoms = by_residue.get(resseq)
        if not atoms:
            raise ValueError(f"Missing residue {resseq} after repair.")
        repaired_atoms.extend(atoms)

    repaired_sequence = residue_sequence(repaired_atoms)
    expected_sequence = reference[1:232]
    if repaired_sequence != expected_sequence:
        raise ValueError(
            "Repaired sequence does not match sfGFP residues 2-232:\n"
            f"expected {expected_sequence}\n"
            f"observed {repaired_sequence}"
        )

    incomplete = backbone_complete(repaired_atoms)
    if incomplete:
        raise ValueError(f"Backbone atoms are incomplete for residues: {incomplete}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_pdb(repaired_atoms, out_pdb)

    mpnn_positions = [pos - 1 for pos in CANONICAL_DESIGN_POSITIONS]
    out_positions.write_text(" ".join(str(pos) for pos in mpnn_positions) + "\n")

    report = {
        "input_pdb": str(args.input_pdb),
        "output_pdb": str(out_pdb),
        "output_residue_range_canonical": "2-232",
        "chain": "A",
        "sequence_length": len(repaired_sequence),
        "sequence_matches_sfGFP_residues_2_232": True,
        "contains_nonstandard_residue": False,
        "contains_hetero_records": False,
        "missing_backbone_residues": [],
        "canonical_design_positions": CANONICAL_DESIGN_POSITIONS,
        "mpnn_chain_positions_for_core_2_232": mpnn_positions,
        "prepend_after_mpnn": reference[0],
        "append_after_mpnn": reference[232:],
        "notes": [
            "MPNN position 1 in this PDB corresponds to canonical sfGFP residue 2.",
            "CRO was expanded using 2B3P chromophore atom coordinates.",
            "T65 carbonyl oxygen was idealized in the CA-C-nextN plane.",
        ],
    }
    out_report.write_text(json.dumps(report, indent=2) + "\n")

    print(f"Wrote {out_pdb}")
    print(f"Wrote {out_positions}")
    print(f"Wrote {out_report}")


if __name__ == "__main__":
    main()
