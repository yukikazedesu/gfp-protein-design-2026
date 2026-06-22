import csv
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class DesignPipelineTests(unittest.TestCase):
    def test_patch_manifest_and_legacy_counts(self) -> None:
        patches = json.loads((ROOT / "configs/patches.json").read_text())
        reference = (ROOT / "data/reference/sfgfp.txt").read_text().strip()
        self.assertEqual(len(patches), 12)
        self.assertEqual(len({p for patch in patches.values() for p in patch["positions"]}), 55)
        gross = 0
        introduces_cys = 0
        for patch in patches.values():
            positions = patch["positions"]
            choices = [patch["legacy_candidate_aas"][str(position)] for position in positions]
            for selected in itertools.product(*choices):
                gross += 1
                introduces_cys += any(
                    mutant == "C" and reference[position - 1] != "C"
                    for position, mutant in zip(positions, selected)
                )
        self.assertEqual(gross, 50255)
        self.assertEqual(introduces_cys, 4705)

    def test_complement_task_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            double_dir = Path(tmp) / "double"
            multi_dir = Path(tmp) / "multi"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/generation/complement/prepare_mask_tasks.py"),
                    "--double-outdir",
                    str(double_dir),
                    "--multipal-outdir",
                    str(multi_dir),
                    "--multipal-samples-per-task",
                    "500",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            with (double_dir / "mask_tasks.csv").open(newline="") as handle:
                double_rows = list(csv.DictReader(handle))
            with (multi_dir / "mask_tasks.csv").open(newline="") as handle:
                multi_rows = list(csv.DictReader(handle))
            self.assertEqual(len(double_rows), 112)
            self.assertEqual(sum(int(row["samples_per_task"]) for row in double_rows), 13440)
            self.assertEqual(len(multi_rows), 12)
            self.assertEqual(sum(int(row["samples_per_task"]) for row in multi_rows), 6000)

    def test_structure_repair_matches_reference_core(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/preprocessing/repair_2b3p.py"),
                    "--out-dir",
                    tmp,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            report = json.loads(
                (Path(tmp) / "2B3P_sfGFP238_core_2_232_mpnn_validation.json").read_text()
            )
            self.assertEqual(report["sequence_length"], 231)
            self.assertTrue(report["sequence_matches_sfGFP_residues_2_232"])
            self.assertFalse(report["contains_nonstandard_residue"])


if __name__ == "__main__":
    unittest.main()
