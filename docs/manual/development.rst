Develop and document AnaTractPy
===============================

The `src/anatractpy` package contains command parsers and scientific domains.
The population package holds the native matcher, single-stage file contracts,
resampling, support, microstructure, clustering and rendering. Changes to a
distance comparison, flip policy, missing-value rule or denominator need a
scientific regression test. Check an empty bundle, ties, flips, missing metrics,
and deterministic participant and streamline order where relevant. The native
extension is built by the package backend. Keep distributions independent of
Nextflow, example subject folders, personal paths and runtime compilers.

Define a console script in `pyproject.toml`, register its parser and point it
at a reusable scientific function. Document dimensions, units, reference
affine, missingness, accepted file encodings and exit behavior. Exercise the
installed command from an empty working directory with synthetic files. When
a dependency supplies a scientific function, record its version and the
values and tolerances that demonstrate equivalence.

Build the versioned HTML from a local checkout. Install the local release
dependency set first. Sphinx generates help by invoking the installed entry
points and compares that list to the source. It renders signatures from the
same revision without importing optional graphical backends.

.. code-block:: bash

   python -m pip install .
   python -m pip install -r docs/manual/requirements.txt
   python -m sphinx -W -b html docs/manual build/html
   python -m sphinx -b linkcheck docs/manual build/linkcheck

The public library begins at 0.6.0. Its version identifies the distribution,
import package and container contents. The separately versioned NeuroLines
pipeline provides compatible workflow interfaces. To consult its manual
offline, open the NeuroLines HTML index delivered beside this manual.
