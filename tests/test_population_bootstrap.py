"""Offline tests of participant resampling, shard assembly and degenerate draws."""
import csv
import gzip
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import nibabel as nib
import numpy as np

from anatractpy.population.bootstrap_common import draw_weights, reconstruction_weights, threshold_count, thresholds
from anatractpy.population.bootstrap_fixed import fixed, fixed_summary
from anatractpy.population.bootstrap_reconstruction import map_metrics, reconstruction, reconstruction_summary, reference, stopping
from anatractpy.population.science import load_matcher, matcher_path


class BootstrapTests(unittest.TestCase):
    def test_draw_prefix_and_seed_separation(self):
        full = draw_weights(11, 205, 51)
        for i in (1, 4, 35, 51):
            np.testing.assert_array_equal(reconstruction_weights(11, 4, i), full[i - 1])
        np.testing.assert_array_equal(draw_weights(11, 405, 128), draw_weights(11, 405, 256)[:128])
        self.assertFalse(np.array_equal(draw_weights(11, 405, 51), full))
        self.assertEqual(threshold_count(100, "0.14"), 14)
        self.assertEqual(threshold_count(229, "0.90"), 207)
        self.assertEqual(thresholds("0.9,0.50"), ("0.5", "0.9"))

    def test_fixed_shards_equal_oracle(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            prepared = path / "prepared"
            nominal = path / "normative"
            prepared.mkdir()
            (nominal / "stratified").mkdir(parents=True)
            (nominal / "geometric").mkdir()
            matrix = np.array([[1, 1, 0], [1, 0, 1], [0, 0, 1], [1, 0, 1]], dtype=bool)
            variants = ("stratified", "geometric")
            for v in variants:
                np.save(nominal / v / "presence.npy", matrix)
            (prepared / "seed.json").write_text('{"seed":10}')
            indices = np.where(matrix, np.arange(3), -1)
            flips = np.zeros_like(matrix)
            flips[1] = True
            np.save(nominal / "fit_indices.npy", indices)
            np.save(nominal / "fit_reverse.npy", flips)
            geometry = np.zeros((4, 3, 24, 3), np.float32)
            for subject in range(4):
                folder = prepared / f"{subject:06}"
                folder.mkdir()
                geometry[subject, :, :, 0] = np.linspace(0, 12, 24)
                geometry[subject, :, :, 1] = subject
                curves = geometry[subject]
                np.save(folder / "points.npy", curves[:, ::-1] if subject == 1 else curves)
            mean = (geometry * matrix[:, :, None, None]).sum(axis=0) / matrix.sum(axis=0)[:, None, None]
            np.save(nominal / "geometric" / "geometry.npy", mean.astype(np.float32))
            common = dict(prepared=prepared, normative=nominal, variants=variants, thresholds=("0.5", "0.75"))
            n_draw = 80
            parts = [path / f"part{i}" for i in range(3)]
            for part, start, length in zip(parts, (1,33,65), (32,32,16)):
                fixed(SimpleNamespace(out=part, first=start, replicates=length, **common))
            out = path / "out"
            out.mkdir()
            args = SimpleNamespace(out=out, fixed_count=n_draw, **common)
            fixed_summary(parts[::-1], args)
            with gzip.open(out / "fixed" / "per_streamline_intervals.tsv.gz", "rt") as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
            w = draw_weights(4, 411, n_draw)
            counts = w @ matrix
            expected = np.quantile(counts / 4, [.025, .975], axis=0)
            for i, row in enumerate(rows):
                self.assertAlmostEqual(float(row["stratified_probability_retained_0.75"]),
                                       np.mean(counts[:, i] >= 3), places=6)
                self.assertAlmostEqual(float(row["stratified_frequency_p025"]), expected[0, i], places=6)
                self.assertAlmostEqual(float(row["geometric_frequency_p975"]), expected[1, i], places=6)
                valid = counts[:, i] > 0
                yy = (w[:, matrix[:, i]] * np.arange(4)[matrix[:, i]]).sum(axis=1)[valid] / counts[valid, i]
                expected_gap = np.quantile(abs(yy - mean[i, 0, 1]), .95)
                self.assertAlmostEqual(float(row["geometry_mean_displacement_p95_mm"]), expected_gap, places=6)
                self.assertAlmostEqual(float(row["fraction_without_contributor"]), 1 - valid.mean(), places=6)
            with (out / "fixed/per_replicate_counts.tsv").open() as stream:
                actual = list(csv.DictReader(stream, delimiter="\t"))
            np.testing.assert_array_equal([int(r["geometric_0.75"]) for r in actual], (counts >= 3).sum(axis=1))
            with self.assertRaises(ValueError):
                fixed_summary([parts[0], parts[0], *parts[2:]], args)
            report = json.loads((out / "fixed/convergence.json").read_text())
            self.assertEqual(list(report["prefixes"]), ["64", "80"])

    def test_empty_master_fixed_and_reconstructed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            prep = path / "prepared"
            prep.mkdir()
            load_matcher(matcher_path())
            (prep / "participants.tsv").write_text("subject\tcount\na\t0\nb\t0\n")
            (prep / "seed.json").write_text('{"seed":1}')
            for name in ("order", "keys", "owners"):
                np.save(prep / (name + ".npy"), np.zeros(0, dtype=np.int64))
            norm = path / "normative"
            norm.mkdir()
            for variant in ("stratified", "geometric"):
                folder = norm / variant
                folder.mkdir()
                np.save(folder / "geometry.npy", np.zeros((0, 24, 3), np.float32))
                np.save(folder / "presence.npy", np.zeros((2, 0), bool))
            np.save(norm / "fit_indices.npy", np.zeros((2, 0), np.int32))
            np.save(norm / "fit_reverse.npy", np.zeros((2, 0), bool))
            template = path / "ref.nii.gz"
            nib.save(nib.Nifti1Image(np.ones((3, 3, 3), np.float32), np.eye(4)), template)
            cfg = dict(prepared=prep, normative=norm, variants=("stratified", "geometric"),
                       thresholds=("0.9",), reference=template, maps=path / "maps")
            fixed(SimpleNamespace(first=1, replicates=2, out=path / "draws", **cfg))
            reference(SimpleNamespace(out=cfg["maps"], **cfg))
            reconstruction(SimpleNamespace(replicate=1, mdf=4, endpoint=6, out=path / "rep1.json", **cfg))
            out = path / "result"
            out.mkdir()
            summary = SimpleNamespace(out=out, reconstruction_count=1, fixed_count=2, **cfg)
            fixed_summary([path / "draws"], summary)
            reconstruction_summary([path / "rep1.json"], summary)
            data = json.loads((out / "fixed/convergence.json").read_text())
            entry = data["prefixes"]["2"]["stratified"]
            self.assertIsNone(entry["per_threshold"]["0.9"]["membership_agreement"])
            self.assertIsNone(entry["frequency_interval_median_width_pp"])
            data = json.loads((out / "reconstruction/convergence.json").read_text())
            self.assertEqual(data["variants"]["geometric"]["nominal_counts"]["master"], 0)

    def test_empty_spatial_comparison_and_undefined_stopping_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "zero.nii.gz"
            nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)), a)
            self.assertEqual(map_metrics(a, a), dict(tv=0., dice=None))
        metrics = {"count_master": dict(mean=0., p50=0., p05=0., p95=0., mcse=0.),
                   "nearest_mdf_median_mm": dict(mean=None), "density_tv_master": dict(mean=0.)}
        checks = stopping(metrics, metrics, {"master": 0})
        self.assertIsNone(checks[0]["passed"])
        self.assertIsNone(checks[-2]["passed"])
        self.assertTrue(checks[-1]["passed"])


if __name__ == "__main__":
    unittest.main()
