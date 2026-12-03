#!/bin/sh
set -eu
uv pip install --offline --no-deps --python "$(command -v python3)" /opt/streampy/wheels/*.whl
