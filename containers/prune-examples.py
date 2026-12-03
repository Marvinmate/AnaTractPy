"""Remove packaged third-party demonstration datasets in an isolated image stage."""
from pathlib import Path
import re
import zipfile

if not Path("/opt/neurolines-build-clean-rootfs").is_file() or Path.cwd() != Path("/"):
    raise SystemExit("Run only in the intermediate Docker build stage.")

signal_formats = (".fif", ".fif.gz", ".edf", ".bdf", ".eeg", ".vhdr", ".vmrk", ".set")
medical_formats = (".nii", ".nii.gz", ".dcm", ".dicom", ".tck", ".trk", ".gii", ".mgh",
                   ".mgz", ".bval", ".bvec", *signal_formats)
bundled_examples = ("sklearn/datasets/data/", "sklearn/datasets/images/", "statsmodels/datasets/",
                    "skimage/data/", "nilearn/datasets/data/", "nibabel/testing/data/",
                    "pydicom/data/test_files/", "pydicom/data/charset_files/", "imageio/resources/",
                    "joblib/test/data/", "trimeshpy/data/test_mesh/", "matplotlib/mpl-data/sample_data/")
math_table = re.compile(r"(?:repulsion\d+|evenly_distributed_sphere_\d+|hermite_constraint.*|dki_constraint.*)\.npz$")
for parent in ("/opt", "/scilpy", "/fsl", "/usr/local", "/usr/lib", "/root"):
    for path in Path(parent).rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        label = path.as_posix()
        name = path.name.lower()
        keep_source = name.endswith((".py", ".pyi", ".so", ".md", ".rst")) or name.startswith(("license","copyright"))
        remove = name.endswith(signal_formats) or (any(folder in label for folder in bundled_examples) and not keep_source)
        if "/dipy/data/files/" in label or "/fury/data/files/" in label:
            remove = not (math_table.fullmatch(name) or name.endswith("colormaps.json") or keep_source)
        if name.endswith(".zip") and not remove:
            try:
                with zipfile.ZipFile(path) as archive:
                    remove = any(x.lower().endswith(medical_formats) for x in archive.namelist())
            except zipfile.BadZipFile:
                pass
        if remove:
            path.unlink()
