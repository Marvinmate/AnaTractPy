AnaTractPy
==========

AnaTractPy (Tractography Analysis in Python) is a Python/C++ library for diffusion MRI,
streamline processing, tractography and structural connectivity. Its commands take
tractograms, spatial references, metric maps, label tables and explicit provenance.
NeuroLines uses these commands inside Nextflow processes. You can also run them in
a shell or import the numerical functions in an independent Python environment.

Quick start
-----------

Install AnaTractPy from PyPI:

.. code-block:: bash

   pip install anatractpy

Display the installed version and available commands:

.. code-block:: bash

   anatractpy --version
   anatractpy --help
   anatractpy --list

AnaTractPy provides 42 scientific commands covering
tractography, connectivity, microstructure, population
analysis, bootstrap and quality control.

Author: Marvin Penault

License: BSD-3-Clause

.. toctree::
   :maxdepth: 1

   install
   cookbook
   methods
   commands
   api
   validation
   development
   references

.. toctree::
   :maxdepth: 2
   :caption: High-level interface

   highlevel
