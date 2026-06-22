from pathlib import Path
import unittest

import pandas as pd

from gfp_design.selection import select_complement, select_radical


ROOT = Path(__file__).resolve().parents[1]


class SelectionTests(unittest.TestCase):
    def test_complement_selection_reproduces_release(self) -> None:
        source = pd.read_csv(
            ROOT / "data/selection_input/complement_structure_validation.csv",
            low_memory=False,
        )
        released = pd.read_csv(ROOT / "results/complement/final_candidates.csv")
        selected = select_complement(source)
        self.assertEqual(
            selected["mutation_code"].tolist(), released["mutation_code"].tolist()
        )

    def test_radical_selection_reproduces_release(self) -> None:
        source = pd.read_csv(
            ROOT / "data/selection_input/radical_top100_with_predictions.csv",
            low_memory=False,
        )
        released = pd.read_csv(ROOT / "results/radical/final_candidates.csv")
        selected = select_radical(source)
        self.assertEqual(
            selected["mutation_code"].tolist(), released["mutation_code"].tolist()
        )


if __name__ == "__main__":
    unittest.main()
