Python modules and signatures
=============================

The following index contains the module-level functions, classes and class methods
whose names have no leading underscore. Signatures and existing docstrings are
read directly from the versioned Python source. Helpers used internally by a
workflow may accept its validated argument object. The cookbook demonstrates
file-based and array-based interfaces that can be called independently.

.. anatractpy-api::

Reading the domains
-------------------

* **tractography, nuclei and nucleus_connectivity** translate physical vertices
  and labeled voxel grids into anatomical masks, ordered bundle assignments,
  connectivity vectors and counts. Preserve the atlas LUT and its order with
  the numeric image. A label integer has meaning only in that LUT.
* **microstructure, density and spatial_qc** read NIfTI arrays and affines,
  construct projection or anatomical support and summarize the input values.
  Scalars retain their physical units; counts and support explain NaN and
  zero denominators. Mismatched sampling grids require an explicit transform.
* **connectivity and cohort_connectivity** join matrix columns to ordered target
  labels, retain explicit row availability and calculate ranked targets,
  strengths and display matrices. Read the label tables with the matrix.
* **consensus and population.products** score eligible curves, build the
  cohort-specific centroid dictionary, sample participant maps and write TCK,
  TSV and TSF products. A TSF must accompany the exact TCK vertex sequence.
* **population.science, population.engine and population.stages** expose the
  float32 TCK reader and writer, the 24-point matcher and the disk-backed
  participant preparation and reduction steps. Use the nearest-neighbor tree
  as a context manager. It owns a native index that must be released.
* **population.bootstrap_common, bootstrap_fixed and bootstrap_reconstruction**
  translate thresholds to integer counts, draw participant multiplicities and
  quantify fixed versus reconstructed uncertainty. Preserve the row order,
  run seed, one-based replicate number and ordered support matrix.
* **visualization, qc_report and population.figures** turn measured arrays,
  aggregate tables and QC decisions into matrices, connectograms and image
  panels. The missing-value display class is distinct from low FA.
* **contracts, records, io, versions and population.inventory** validate
  identities, ledger membership, scientific file availability and provenance.
  These functions describe usable observations and scientific dependencies;
  callers must honor the returned exclusions and actual file hashes.
