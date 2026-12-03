Install AnaTractPy
==================

Use an isolated CPython environment. Obtain the wheel and its checksum manifest
from the same authorized release. Public PyPI and TestPyPI project lookups returned HTTP 404 for
`anatractpy` during release preparation on 2026-12-03. A lookup does not reserve
the name. Install the local candidate by filename before the first release. The Linux wheel tag, CPU architecture and glibc
baseline must match the host. On macOS use a compatible universal2 interpreter
or a supported architecture slice. Source installations need a C++ compiler.

.. code-block:: bash

   python3.12 -m venv .venv
   . .venv/bin/activate
   python -m pip install "$ANATRACTPY_WHEEL"
   python -c 'import anatractpy; print(anatractpy.__version__)'
   anatractpy_population_match --version
   anatractpy_population_match --help

For an offline installation, first provision a compatible wheelhouse that contains
the dependencies and a verified release wheel. Run
`python -m pip install --no-index --find-links "$WHEELHOUSE" "$ANATRACTPY_WHEEL"`.
A source archive can be installed by its local path. The build backend compiles
the matcher during installation. Runtime matching does not invoke a compiler.

MRtrix3 commands, ANTs, external scilpy commands, FSL and FreeSurfer are
provisioned by the selected scientific environment as required by each branch.
Installing a Python wheel does not install those operating-system executables.
MNE connectivity drawing has a separate environment and image. The version
locks and image recipes are included in the source repository. A reader using
a hospital workstation can request site-owned images and mount licensed inputs
read-only. Install and start Nextflow only when running the NeuroLines workflows.
