# General AnaTractPy interface
import sys

from .highlevel_cli import COMMANDS

if len(sys.argv) > 1 and sys.argv[1] in COMMANDS:
    from .highlevel_cli import main as highlevel_main
    raise SystemExit(highlevel_main(sys.argv[1:]))


if sys.argv[1:] in (
    [], ["--help"], ["-h"], ["--version"], ["--list"]
):
    from .launcher import main as launcher_main
    raise SystemExit(launcher_main())

from .cli import main

raise SystemExit(main())
