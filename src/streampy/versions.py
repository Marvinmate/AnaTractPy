"""Report versions from the environment that actually executed a task."""
import argparse
import json
import platform
import re
from importlib.metadata import PackageNotFoundError, version
from . import __version__


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("distribution", nargs="+", help="Installed Python distribution, for example scilpy or mne-connectivity.")
    args = parser.parse_args(argv)
    lines = []
    for name in args.distribution:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
            parser.error(f"Invalid distribution name: {name}")
        try:
            installed = "Python " + platform.python_version() if name == "python3" else version(name)
        except PackageNotFoundError:
            parser.error(f"Distribution is not installed: {name}")
        lines.append(f"    {name}: {json.dumps(installed)}")
    print("\n".join(lines))
