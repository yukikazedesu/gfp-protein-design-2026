"""Sequence and mutation validation shared by release scripts."""

from __future__ import annotations

import re
from dataclasses import dataclass


CANONICAL_AAS = frozenset("ACDEFGHIKLMNPQRSTVWY")
MUTATION_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")


@dataclass(frozen=True)
class Mutation:
    wild_type: str
    position: int
    mutant: str

    @property
    def code(self) -> str:
        return f"{self.wild_type}{self.position}{self.mutant}"


def parse_mutations(code: str) -> list[Mutation]:
    value = str(code).strip()
    if not value or value == "WT":
        return []
    mutations: list[Mutation] = []
    for token in value.replace(";", ",").split(","):
        token = token.strip()
        match = MUTATION_RE.fullmatch(token)
        if not match:
            raise ValueError(f"Invalid mutation token: {token!r}")
        wild_type, position, mutant = match.groups()
        mutations.append(Mutation(wild_type, int(position), mutant))
    return mutations


def observed_mutations(reference: str, sequence: str) -> set[str]:
    if len(reference) != len(sequence):
        raise ValueError(
            f"Sequence length {len(sequence)} differs from reference length {len(reference)}"
        )
    return {
        f"{wild_type}{position}{mutant}"
        for position, (wild_type, mutant) in enumerate(zip(reference, sequence), start=1)
        if wild_type != mutant
    }


def validate_candidate(
    reference: str,
    sequence: str,
    mutation_code: str,
    expected_length: int = 238,
) -> None:
    reference = reference.strip().upper()
    sequence = sequence.strip().upper()
    if len(reference) != expected_length:
        raise ValueError(f"Reference length is {len(reference)}, expected {expected_length}")
    if len(sequence) != expected_length:
        raise ValueError(f"Candidate length is {len(sequence)}, expected {expected_length}")
    invalid = sorted(set(sequence) - CANONICAL_AAS)
    if invalid:
        raise ValueError(f"Candidate contains non-canonical residues: {invalid}")

    mutations = parse_mutations(mutation_code)
    declared = {mutation.code for mutation in mutations}
    if len(declared) != len(mutations):
        raise ValueError(f"Duplicate mutation in {mutation_code!r}")
    for mutation in mutations:
        if not 1 <= mutation.position <= expected_length:
            raise ValueError(f"Mutation out of range: {mutation.code}")
        if reference[mutation.position - 1] != mutation.wild_type:
            raise ValueError(f"Wild-type residue does not match reference: {mutation.code}")
        if sequence[mutation.position - 1] != mutation.mutant:
            raise ValueError(f"Mutant residue does not match candidate: {mutation.code}")

    observed = observed_mutations(reference, sequence)
    if declared != observed:
        missing = sorted(observed - declared)
        extra = sorted(declared - observed)
        raise ValueError(f"Mutation code mismatch; missing={missing}, extra={extra}")


def read_fasta(text: str) -> dict[str, str]:
    records: dict[str, str] = {}
    current_id: str | None = None
    chunks: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_id is not None:
                records[current_id] = "".join(chunks)
            current_id = line[1:].split("|", 1)[0]
            if not current_id or current_id in records:
                raise ValueError(f"Invalid or duplicate FASTA identifier: {current_id!r}")
            chunks = []
        elif current_id is None:
            raise ValueError("FASTA sequence appears before the first header")
        else:
            chunks.append(line.upper())
    if current_id is not None:
        records[current_id] = "".join(chunks)
    if not records:
        raise ValueError("No FASTA records found")
    return records
