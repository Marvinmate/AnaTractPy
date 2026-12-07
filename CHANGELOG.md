## 0.7.1

### Added
- New `anatractpy streamfa` command and Python API.
- Streamline-wise fractional anisotropy sampling.
- Uniform arclength sampling with 24 points by default.
- Trilinear interpolation in physical RAS+ coordinates.
- Automatic axial, coronal and sagittal PNG rendering.
- TCK, TSF, TSV and JSON exports.
- Reclassification of existing population FA products.

### Improved
- Five empirical FA visualization classes.
- New thresholds: 0.375, 0.400, 0.425 and 0.450.
- Backward-compatible rendering of legacy FA products.
- Missing FA values remain represented in white.
- Original streamline geometries and raw FA values preserved.

### Validation
- 195 tests passed, 97 subtests passed.
- One optional MNE test skipped.
- Population FA reclassification tested on GESTE.
- Individual ATR analysis tested on 8,533 streamlines,
  with complete FA sampling coverage.
- 31 high-level commands and 42 historical scientific
  entry points retained.

### Compatibility
- Existing NeuroLines installations may remain pinned
  to AnaTractPy 0.6.2.
- FA visualization classes are empirical display intervals,
  not clinical or biological thresholds.


## 0.7.0

### Added
- 30 high-level scientific CLI commands and a public Python API.
- Generic tractogram manipulation, geometric matching, spatial mapping,
  structural connectivity, microstructure, population and validation workflows.

### Performance
- Native C++ acceleration of density, extract and occurrence.
- Observed speedups: 47.85x for density (1 million synthetic streamlines),
  19.17x for extract (100,000 streamlines), and 25.05x for occurrence
  (three participants, 10,000 streamlines each).
- Exact output parity on the tested benchmark datasets. Timings are historical
  comparisons on the same workstation, not simultaneous measurements.

### Compatibility and validation
- All 42 historical scientific entry points retained; historical scientific
  modules and population matching engine unchanged.
- 192 tests and 97 subtests passed in the development environment; one optional
  historical MNE test was skipped.
- Independent synthetic numerical qualification completed. Real-cohort
  validation of the new population interfaces is not yet complete.
- Existing NeuroLines installations can remain pinned to 0.6.2.

## [0.6.2] - 2026-12-04

### Fixed
- Absolute affine tolerance and anatomical grid validation.
- Double precision MDF and endpoint calculations.
- Invalid anatomical labels and binary presence matrices.
- Native microstructure grid and density validation.
- Invalid matcher coordinates and lengths.
- Consensus projection streamline identity.
- Consensus quota diagnostics and centroid dependency status.

### Validation
- 81 tests passed across two specialized environments.
- 42 additional regression tests.
- Human matching comparison on 379 observations.
- All 12 nominal Stratified and Geometric selections preserved.
- Full HPC and microstructure qualification pending.

## [0.6.1] - 2026-12-03

### Added
- General command-line interface: anatractpy.
- Support for --help, --version and --list.
- Automatic discovery of all 42 scientific commands.
- Complete help interface through python -m anatractpy.

### Scientific compatibility
- No changes to scientific algorithms.
- All 42 existing scientific commands preserved.

# Release history

## 0.6.0

First public-release candidate under the name AnaTractPy (Tractography Analysis in Python). The validated implementation previously distributed as NeuroLines-tools 2.1.0 now uses the Python namespace `anatractpy` and the CLI prefix `anatractpy_`. The workflow integration is NeuroLines 0.6.0. NeuroLines 0.5.0 identifies the historical V1 pipeline. That number has no independent AnaTractPy release.

The microstructural panel explicitly labels positive-density rows where all FA observations are missing. Missing trajectories retain their white category. The population matching kernel, distance definitions, FA thresholds and treatment of nonfinite values are inherited from the validated implementation.
