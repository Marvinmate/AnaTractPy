## [0.6.2rc1] - 2026-12-04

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
