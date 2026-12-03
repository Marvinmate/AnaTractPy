from pathlib import Path
import sys

import tomllib

ROOT = Path(__file__).resolve().parents[2]

with (ROOT / "pyproject.toml").open("rb") as f:
    metadata = tomllib.load(f)["project"]

project = "AnaTractPy"
author = ", ".join(a["name"] for a in metadata["authors"])
release = metadata["version"]
version = release
sys.path.insert(0, str(Path(__file__).parent / '_ext'))
extensions = ['release_reference']
html_theme = 'alabaster'
html_title = project + ' ' + release
exclude_patterns = ['_build']
default_role = 'literal'
nitpicky = True
linkcheck_ignore = []

import os

templates_path = ['_templates']
hosted = os.environ.get('READTHEDOCS') == 'True'
companion_url = os.environ.get('NEUROLINES_DOCS_URL') if hosted else '../NeuroLines-v0.6.0/index.html'
html_context = {'companion_url': companion_url, 'companion_name': 'NeuroLines'}
