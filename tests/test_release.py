import csv
from pathlib import Path
import unittest

from gfp_design.sequence import read_fasta, validate_candidate


ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def test_three_routes_two_unique_candidates_each(self) -> None:
        reference = (ROOT / "data/reference/sfgfp.txt").read_text().strip()
        all_sequences: set[str] = set()
        for route in ("conservative", "complement", "radical"):
            route_dir = ROOT / "results" / route
            with (route_dir / "final_candidates.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            fasta = read_fasta((route_dir / "final_candidates.fasta").read_text())
            self.assertEqual(set(fasta.values()), {row["sequence"] for row in rows})
            for row in rows:
                validate_candidate(reference, row["sequence"], row["mutation_code"])
                self.assertNotIn(row["sequence"], all_sequences)
                all_sequences.add(row["sequence"])
        self.assertEqual(len(all_sequences), 6)

    def test_representative_structures_are_present(self) -> None:
        for route in ("conservative", "complement", "radical"):
            structures = list((ROOT / "results" / route / "structures").glob("*.pdb"))
            scores = list((ROOT / "results" / route / "structures").glob("*.json"))
            self.assertEqual(len(structures), 2)
            self.assertEqual(len(scores), 2)


if __name__ == "__main__":
    unittest.main()
