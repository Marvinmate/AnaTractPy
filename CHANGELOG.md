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
