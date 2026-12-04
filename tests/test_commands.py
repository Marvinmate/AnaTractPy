"""Public installed entry points and independent laboratory-size scientific oracles."""
import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib import metadata
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np

from anatractpy import cli, versions
from anatractpy.contracts import normalize_selection, read_population
from anatractpy.microstructure import safe_mean, safe_std, safe_weighted
from anatractpy.qc import robust_z


def run(name, *arguments):
    with patch("sys.argv", [name, *map(str, arguments)]):
        return cli.main()


class PublicCommands(unittest.TestCase):
    def test_help_version_and_arguments_for_each_scientific_command(self):
        entries = {ep.name: ep for ep in metadata.distribution("anatractpy").entry_points
                   if ep.group == "console_scripts"}
        self.assertTrue(entries)
        for name, entry in entries.items():
            with self.subTest(name=name):
                for flag in ("--help", "--version"):
                    result = io.StringIO()
                    with patch("sys.argv", [name, flag]), redirect_stdout(result):
                        with self.assertRaises(SystemExit) as status:
                            entry.load()()
                    self.assertEqual(status.exception.code, 0)
                    self.assertIn(metadata.version("anatractpy") if flag == "--version" else "usage:", result.getvalue())

    def test_selected_labels_keep_order(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "selectors.json"
            p.write_text(json.dumps({"left": [81, 21, 21], "right": []}))
            for side, expected in (("left", "81 21 21\n"), ("right", "\n")):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    run("anatractpy_tractography_mask_ids", "--input", p, "--side", side)
                self.assertEqual(buf.getvalue(), expected)

    def test_nucleus_statistics_preserve_positive_support(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            for stem, values in (("mask", [1, 1, 0, 0]), ("density", [3, 0, 5, -2])):
                image = nib.Nifti1Image(np.array(values, dtype="float32").reshape(2, 2, 1), np.eye(4))
                nib.save(image, p / f"{stem}.nii.gz")
            root = ("anatractpy_nuclei_record", "--folder", p, "--label-id", "9", "--name", "L")
            run(*root, "--count", "4")
            record = json.loads((p / "record.json").read_text())
            self.assertEqual([record[k] for k in ("mask_voxel_count","streamline_count","density_voxel_count","density_sum")], [2,4,2,8.0])
            run(*root, "--status", "skipped", "--reason", "empty_mask")
            record = json.loads((p / "record.json").read_text())
            self.assertIsNone(record["streamline_count"])
            self.assertIsNone(record["density_sum"])
            self.assertEqual(record["reason"], "empty_mask")
            run(*root, "--stub")
            self.assertEqual(json.loads((p / "record.json").read_text())["density_sum"], 1.0)

    def test_report_schema_and_numeric_format(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            args = []
            for key in ("id","subject","session","region","loop-cleaned-tck","reference-b0",
                        "left-region","right-region","filtered-tck","removed-tck","left-halfspace","right-halfspace"):
                args.extend(["--"+key, key])
            for ix,name in enumerate(cli.COUNTS):
                args.extend(["--"+name.replace("_","-"), str(ix)])
            run("anatractpy_tractography_hemisphere_report", *args, "--angle","220","--tolerance","1.0",
                "--removed-percentage","75.0","--report-json",p/"r.json","--report-tsv",p/"r.tsv")
            record=json.loads((p/"r.json").read_text())
            self.assertIs(type(record["parameters"]["loop_angle"]), int)
            self.assertIs(type(record["parameters"]["midline_tolerance_mm"]), float)
            self.assertEqual(record["counts"], dict(zip(cli.COUNTS,range(len(cli.COUNTS)))))
            self.assertEqual(record["outputs"]["midline_report"], "qc/midline_geometry.tsv")
            with (p/"r.tsv").open(newline="") as handle:
                flat=next(csv.DictReader(handle, delimiter="\t"))
            self.assertEqual((flat["right_residual_endpoints"],flat["removed_percentage"],flat["qc_pass"]), ("11","75.0","True"))
            self.assertIn(b"\r\n",(p/"r.tsv").read_bytes())

    def test_version_yaml_records_distribution_not_import_name(self):
        buf=io.StringIO()
        with redirect_stdout(buf):
            versions.main(["anatractpy","numpy"])
        expected=f'    anatractpy: "{metadata.version("anatractpy")}"\n    numpy: "{metadata.version("numpy")}"\n'
        self.assertEqual(buf.getvalue(),expected)


class ScientificPolicies(unittest.TestCase):
    def test_population_selector_rejects_duplicate_observations(self):
        self.assertEqual(normalize_selection("A,B","sub"),{"sub-A","sub-B"})
        self.assertIsNone(normalize_selection("all","ses"))
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/"selection.tsv"
            p.write_text("participant_id\tsession_id\nA\t1\nA\t1\n")
            with self.assertRaisesRegex(ValueError,"Duplicate"):
                read_population(p)

    def test_microstructure_population_variance_weights_and_nonfinite_values(self):
        values=np.array([1.,3.])
        self.assertEqual(safe_std(values),1.)
        self.assertEqual(safe_weighted(values,np.array([3.,1.])),1.5)
        self.assertTrue(np.isnan(safe_weighted(values,np.zeros(2))))
        self.assertTrue(np.isnan(safe_mean(np.append(values,np.nan))))

    def test_robust_qc_policy(self):
        self.assertTrue(np.isnan(robust_z(np.arange(19,dtype=float))).all())
        self.assertTrue(np.isnan(robust_z(np.ones(20))).all())
        values=np.r_[np.arange(1,21,dtype=float),np.nan,np.inf]
        result=robust_z(values)
        np.testing.assert_array_equal(result[:20], .6745*(values[:20]-10.5)/5.)
        self.assertTrue(np.isnan(result[20:]).all())
