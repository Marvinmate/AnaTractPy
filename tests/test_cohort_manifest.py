"""An explicit staging root must belong to the subject/session named in its record."""
import json
from pathlib import Path
import tempfile
import unittest
from anatractpy.cli import command_name, command_parser
from anatractpy.cohort_connectivity import cohort_matrix


class StagedNucleusManifest(unittest.TestCase):
    def test_relocated_different_session_is_rejected_before_loading_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            receipt = directory / "thalamic_nuclei_connectomes.json"
            receipt.write_text(json.dumps({"meta": {"subject": "sub-fixture", "session": "ses-B"}}))
            manifest = directory / "records.ndjson"
            record = dict(root="/original/nuclei", meta={"subject": "sub-fixture", "session": "ses-A"},
                          vectors=[], mapping="atlas_label_mapping.tsv")
            manifest.write_text(json.dumps(record) + "\n")
            command = "connectivity cohort-matrix"
            parser = command_parser(command, command_name(command))
            args = parser.parse_args(["--phase", "prepare", "--nuclei-dirs", str(directory),
                                      "--nuclei-manifest", str(manifest), "--matrix-workdir", str(directory/"work"),
                                      "--output-dir", str(directory/"out")])
            with self.assertRaisesRegex(ValueError, "do not match the declared observation"):
                cohort_matrix(args)
