from pathlib import Path
import unittest

from gfp_design.sequence import parse_mutations, validate_candidate


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = (ROOT / "data/reference/sfgfp.txt").read_text().strip()


class SequenceTests(unittest.TestCase):
    def test_parse_mutations(self) -> None:
        parsed = parse_mutations("S2G,K166T")
        self.assertEqual([mutation.code for mutation in parsed], ["S2G", "K166T"])

    def test_validate_known_candidate(self) -> None:
        sequence = "M" + "G" + REFERENCE[2:165] + "T" + REFERENCE[166:]
        validate_candidate(REFERENCE, sequence, "S2G,K166T")

    def test_reject_undeclared_change(self) -> None:
        sequence = "M" + "G" + REFERENCE[2:]
        with self.assertRaisesRegex(ValueError, "Mutation code mismatch"):
            validate_candidate(REFERENCE, sequence, "WT")


if __name__ == "__main__":
    unittest.main()
