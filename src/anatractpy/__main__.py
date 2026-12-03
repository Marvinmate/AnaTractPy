# General AnaTractPy interface
import sys

if sys.argv[1:] in (
    [], ["--help"], ["-h"], ["--version"], ["--list"]
):
    from .launcher import main as launcher_main
    raise SystemExit(launcher_main())

from .cli import main

raise SystemExit(main())
