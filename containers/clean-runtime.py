"""Construct a runtime filesystem without inherited sample neuroimaging data.

Run inside the intermediate container layer as root. The final image starts at
scratch, so removed assets do not remain accessible in an OCI parent layer.
"""
from pathlib import Path
import os
import re
import shutil

# Package caches and version-control trees may contain complete old archives.
if not Path("/opt/neurolines-build-clean-rootfs").is_file() or Path.cwd() != Path("/"):
    raise SystemExit("This build helper only runs in the intermediate image filesystem.")

for name in ("/root/.cache", "/var/cache/apt/archives", "/fsl/pkgs",
             "/root/.ssh", "/root/.docker", "/root/.aws", "/root/.config",
             "/var/lib/apt/lists", "/numba_cache"):
    path = Path(name)
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
Path("/numba_cache").mkdir(mode=0o1777)
os.chmod("/numba_cache", 0o1777)
for root, dirs, files in os.walk("/", topdown=True):
    parent = Path(root)
    if root == "/":
        dirs[:] = [x for x in dirs if x in {"ants", "opt", "fsl", "root", "home", "usr", "etc", "var", "lib", "mrtrix3_install", "scilpy"}]
    for name in list(dirs):
        p = parent / name
        if (name in {".git", ".hg", ".svn", ".aws", ".ssh", "__pycache__"}
                or (name in {"tests", "testdata"} and ("site-packages" in p.parts or p.parts[1] == "scilpy") and "numpy" not in p.parts)
                or re.search(r"^sub-[A-Za-z0-9]+(?:_|$)", name)):
            if p.is_symlink():
                p.unlink()
            else:
                shutil.rmtree(p)
            dirs.remove(name)
    for name in files:
        p = parent / name
        lower = name.lower()
        medical = (".nii", ".nii.gz", ".mgz", ".mgh", ".dcm", ".dicom", ".ima", ".trk", ".tck",
                   ".tsf", ".gii", ".gii.gz", ".mnc", ".mif", ".mif.gz", ".nii.bz2", ".v16", ".nhdr",
                   ".nrrd", ".nrrd.gz", ".head", ".brik", ".brik.gz", ".img", ".img.gz", ".hdr")
        if (lower.endswith(medical) or re.search(r"(^|_)sub-[a-z0-9]+(?:_|\.|$)", lower)
                or name in {".bash_history", ".python_history", ".netrc", ".license", "id_rsa", "id_ed25519"}
                or (lower == "license.txt" and "freesurfer" in str(p).lower())):
            p.unlink()
