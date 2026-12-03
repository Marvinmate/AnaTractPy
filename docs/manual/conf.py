from pathlib import Path
import sys

project = 'AnaTractPy'
author = 'NeuroLines contributors'
release = '0.6.0'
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
