"""Conversion checks for numbered masks, identity, completeness, and resume."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from prepare_kth_maps import find_dataset_root, main, map_id_for


class PrepareMapsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "wrapper" / "DatasetWithSplitFinal"
        for split in ("Train", "Validate", "Test"):
            (self.source / split).mkdir(parents=True)
        self.floor = self.source / "Train" / "building" / "floor_0"
        self.floor.mkdir(parents=True)
        self.occ = np.array([[0, 255, 255], [255, 255, 0]], dtype=np.uint8)
        np.save(self.floor / "example_rotated.npy", self.occ)
        np.save(self.floor / "example_rotated_validspace.npy", [[0, 255, 0], [0, 0, 0]])
        np.save(self.floor / "example_rotated_validspace_2.npy", [[0, 0, 0], [255, 0, 0]])
        self.output = self.root / "prepared"

    def run_conversion(self, *extra):
        return main(["--source", str(self.source.parent), "--output", str(self.output), *extra])

    def test_nested_root_and_union_keep_secondary_regions(self):
        self.assertEqual(find_dataset_root(self.source.parent), self.source)
        self.assertEqual(self.run_conversion(), 0)
        with (self.output / "manifest.csv").open(encoding="utf-8") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row["split"], "Train")
        self.assertEqual(row["valid_space_variants"], "2")
        dest = self.output / row["map_id"]
        np.testing.assert_array_equal(np.load(dest / "occ_map.npy"), np.where(self.occ > 0, 254, 0))
        np.testing.assert_array_equal(np.load(dest / "valid_space.npy"), [[0, 255, 0], [255, 0, 0]])
        self.assertEqual(np.load(dest / "valid_space.npy").dtype, np.uint8)
        before = (dest / "occ_map.npy").stat().st_mtime_ns
        self.assertEqual(self.run_conversion("--resume"), 0)
        self.assertEqual(before, (dest / "occ_map.npy").stat().st_mtime_ns)

    def test_mismatched_mask_is_reported_and_fails(self):
        np.save(self.floor / "example_rotated_validspace_2.npy", np.ones((1, 1)))
        self.assertEqual(self.run_conversion(), 1)
        summary = json.loads((self.output / "preparation_summary.json").read_text())
        self.assertEqual(summary["prepared_maps"], 0)
        self.assertEqual(len(summary["errors"]), 1)

    def test_ids_remain_distinct_after_sanitizing_unicode(self):
        a = map_id_for(Path("Train/建筑/floor_0/a_rotated.npy"))
        b = map_id_for(Path("Train/建物/floor_0/a_rotated.npy"))
        self.assertNotEqual(a, b)
        self.assertLessEqual(len(a), 109)

    def test_ambiguous_old_and_final_dataset_roots_are_rejected(self):
        other = self.source.parent / "DatasetWithSplit"
        for split in ("Train", "Validate", "Test"):
            (other / split).mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "Multiple datasets"):
            find_dataset_root(self.source.parent)

    def test_differing_existing_data_is_not_silently_resumed(self):
        self.assertEqual(self.run_conversion(), 0)
        p = next(self.output.glob("*/occ_map.npy"))
        np.save(p, np.zeros((2, 3), dtype=np.uint8))
        self.assertEqual(self.run_conversion("--resume"), 1)


if __name__ == "__main__":
    unittest.main()
