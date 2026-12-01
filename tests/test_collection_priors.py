"""Satellite-cache regressions; runs with NumPy and Pillow, without the simulator."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from scripts import collection_priors as priors


class CollectionPriorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.gt = self.root / "gt.png"
        gt = np.zeros((48, 64), dtype=np.uint8)
        gt[10:38, 12] = gt[10:38, 51] = 255
        gt[10, 12:52] = gt[37, 12:52] = 255
        Image.fromarray(gt).save(self.gt)
        self.config = {"uncertainty_samples": 3, "min_component": 8}

    def ensure(self, gt=None, config=None):
        return priors.ensure_cached_prior(gt or self.gt, self.root / "cache",
                                          self.config if config is None else config)

    def test_same_pixels_different_encoding_and_names_share_computation(self):
        rgb = self.root / "different_name.png"
        with Image.open(self.gt) as image:
            image.convert("RGB").save(rgb, compress_level=0)
        with mock.patch.object(priors.generator, "extract_footprint", wraps=priors.generator.extract_footprint) as extract:
            first = self.ensure()
            second = self.ensure(rgb)
        self.assertEqual(first["cache_key"], second["cache_key"])
        self.assertEqual(extract.call_count, 1)
        with Image.open(first["prior_path"]) as image:
            self.assertEqual(image.size, (64, 48))
            self.assertEqual(image.mode, "L")

    def test_config_and_gt_changes_invalidate_cache(self):
        first = self.ensure()
        changed = self.ensure(config=dict(self.config, seed=999))
        self.assertNotEqual(first["cache_key"], changed["cache_key"])
        with Image.open(self.gt) as source:
            gt = np.array(source)
        gt[11, 13] = 255
        Image.fromarray(gt).save(self.gt)
        self.assertNotEqual(first["cache_key"], self.ensure()["cache_key"])

    def test_corrupt_and_interrupted_cache_is_regenerated(self):
        first = self.ensure()
        Path(first["prior_path"]).write_bytes(b"broken png")
        repaired = self.ensure()
        self.assertEqual(first["prior_sha256"], repaired["prior_sha256"])
        Path(first["metadata_path"]).write_text("{unfinished", encoding="utf-8")
        self.assertEqual(self.ensure()["cache_key"], first["cache_key"])

    def test_parallel_requests_generate_only_once(self):
        with mock.patch.object(priors.generator, "extract_footprint", wraps=priors.generator.extract_footprint) as extract:
            with ThreadPoolExecutor(max_workers=4) as workers:
                results = list(workers.map(lambda _: self.ensure(), range(4)))
        self.assertEqual(extract.call_count, 1)
        self.assertEqual(len({result["cache_key"] for result in results}), 1)

    def test_link_and_resume_and_conflict(self):
        cached = self.ensure()
        destination = self.root / "train" / "global_satellite" / "map_run0_step0.png"
        self.assertIn(priors.link_prior(cached, destination), ("hardlink", "copy"))
        self.assertEqual(priors.link_prior(cached, destination), "existing")
        other = self.ensure(config=dict(self.config, shift_px=0, boundary_jitter=0, rotate_deg=0, scale_jitter=0))
        self.assertNotEqual(cached["prior_sha256"], other["prior_sha256"])
        with self.assertRaises(FileExistsError):
            priors.link_prior(other, destination)

    def test_copy_fallback(self):
        cached = self.ensure()
        destination = self.root / "global_satellite" / "copy.png"
        with mock.patch.object(os, "link", side_effect=OSError("cross-device")):
            self.assertEqual(priors.link_prior(cached, destination), "copy")
        self.assertEqual(destination.read_bytes(), Path(cached["prior_path"]).read_bytes())

    def test_rejects_invalid_configs_and_source(self):
        for config in ({"unknown_setting": 3}, {"uncertainty_samples": 0},
                       {"shift_px": -1}, {"close_radius": 1.5},
                       {"rotate_deg": float("nan")}, {"scale_jitter": 1}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.ensure(config=config)
        Image.fromarray(np.full((20, 30), 128, dtype=np.uint8)).save(self.gt)
        with self.assertRaises(ValueError):
            self.ensure()

    def test_metadata_records_identity_geometry_and_warnings(self):
        cached = self.ensure()
        metadata = json.loads(Path(cached["metadata_path"]).read_text(encoding="utf-8"))
        self.assertEqual(metadata["shape"], [48, 64])
        self.assertEqual(metadata["identity"]["config"]["uncertainty_samples"], 3)
        self.assertGreater(metadata["filled_interior_pixels"], 0)
        with self.assertRaises(ValueError):
            priors.link_prior(cached, self.root / "global_gt" / "cannot_overwrite.png")

    def test_known_odd_reduction_border_is_excluded_without_changing_gt(self):
        with Image.open(self.gt) as image:
            gt = np.array(image)
        gt[-1, :] = gt[:, -1] = 255
        Image.fromarray(gt).save(self.gt)
        unchanged_gt = self.gt.read_bytes()
        config = dict(self.config, shift_px=0, boundary_jitter=0, rotate_deg=0, scale_jitter=0)
        default = priors.ensure_cached_prior(self.gt, self.root / 'cache', config)
        corrected = priors.ensure_cached_prior(self.gt, self.root / 'cache', config, source_shape=(95, 127))
        with Image.open(default['prior_path']) as image:
            self.assertTrue(np.asarray(image)[-1].any())
        with Image.open(corrected['prior_path']) as image:
            prior = np.asarray(image)
            self.assertEqual(prior.shape, (48, 64))
            self.assertFalse(prior[-1].any())
            self.assertFalse(prior[:, -1].any())
        self.assertEqual(corrected['identity']['source_shape'], [95, 127])
        self.assertNotEqual(default['cache_key'], corrected['cache_key'])
        self.assertEqual(self.gt.read_bytes(), unchanged_gt)

    def test_source_shape_is_validated_before_generation(self):
        for shape in ((97, 128), (0, 128), (96,), (96.0, 128), '96,128'):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                priors.ensure_cached_prior(self.gt, self.root / 'cache', self.config, source_shape=shape)


if __name__ == "__main__":
    unittest.main()
