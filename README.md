# AnaTractPy : Tractography Analysis in Python

## AnaTractPy 0.7.1

31 high-level scientific commands and a public Python API, with all 42
historical scientific entry points retained.

### Installation

```bash
pip install anatractpy==0.7.1
```

### Quick start

```bash
anatractpy --help
anatractpy info input.tck
anatractpy stats input.tck
anatractpy match A.tck B.tck --mdf 4 --endpoint 6
anatractpy density input.tck density.nii.gz --reference T1.nii.gz
```

```python
import anatractpy as atp
tractogram = atp.load("input.tck")
print(tractogram.count)
print(tractogram.mean_length)
```

See the documentation for scientific conventions, command-specific parameters
and external tool requirements. Real-cohort validation of the new population
interfaces is not yet complete.


[![Documentation Status](https://app.readthedocs.org/projects/anatractpy/badge/?version=latest)](https://anatractpy.readthedocs.io/en/latest/)
[![PyPI](https://img.shields.io/pypi/v/anatractpy)](https://pypi.org/project/anatractpy/)
[![License](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](https://github.com/Marvinmate/AnaTractPy/blob/main/LICENSE.txt)
[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)

**[Documentation](https://anatractpy.readthedocs.io/en/latest/)** | **[PyPI](https://pypi.org/project/anatractpy/)** | **[GitHub](https://github.com/Marvinmate/AnaTractPy)**


AnaTractPy (Tractography Analysis in Python) is a Python/C++ library for diffusion MRI, streamline processing, tractography and structural connectivity analysis. It runs independently of Nextflow. The reference scientific implementation is NeuroLines 772bcea. The package builds its C++ matcher once and loads the installed library through ctypes.

AnaTractPy is publicly available on PyPI.

## Quick installation

```bash
pip install anatractpy
```

## Quick start

```bash
anatractpy --version
anatractpy --help
anatractpy --list
```

AnaTractPy provides 42 scientific commands and a general command-line interface.

- **Author:** Marvin Penault
- **License:** BSD-3-Clause
- **Documentation:** https://anatractpy.readthedocs.io/



## Installing the source

Use a C++17 compiler and a CPython scientific environment. The validated native qualification used CPython 3.12.7 and the exact library versions in `environments/native-core.txt`. Install the pipeline’s native executable dependencies (including MRtrix3 and scilpy) on PATH when running outside the container.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r environments/native-core.txt
python -m pip install .
anatractpy_population_match --version
anatractpy_population_match --help
anatractpy_tool_versions anatractpy numpy nibabel
```

The build uses setuptools and compiles `population/matcher.cpp` once. Its C ABI is loaded with ctypes. Published wheels must match the Python ABI and operating system. The source archive can be rebuilt on Linux x86-64 or macOS with a compatible toolchain. Numerical stability depends on the pinned environment and compilation flags.

## Command-line interface

Each `anatractpy_*` process has `--help` and `--version`. Arguments accept explicit input/output paths. Commands that produce standardized filenames describe their output in help and write into their current working directory. Scientific commands consume the participant and session identifiers from their inputs. The package supports use from a shell, Python or Nextflow. Arguments and default policies remain available even when only the command-line metadata are being inspected.

```sh
anatractpy_contracts_input --help
anatractpy_tractography_classify --help
anatractpy_connectivity_cohort_matrix --help
anatractpy_microstructure_subject --help
anatractpy_population_inventory --help
anatractpy_population_bootstrap_reconstruction --help
anatractpy_tool_versions numpy nibabel anatractpy
```

The 15 population operations cover inventory, stage-specific inputs, participant preparation, master creation, the two geometric matching passes, stratified and geometric reductions, microstructure, two consensus products, bootstrap reference/fixed/reconstruction/summary, and rendering. The reconstruction command takes `--first` and `--count` so an external scheduler can allocate independent replicate ranges. Supply `--workers` only to operations with independent participant work. The container defaults to one OpenMP/BLAS thread and allows explicit allocation of process workers.

The whole-brain and regional tractography, hemispheric assignment, thalamic classification, cohort presence and DTI policies are maintained in their original domain modules. The package calls scilpy and MRtrix3 directly when they implement a step of the scientific contract. It uses the original double-ended matching criteria and tie breaking. A standard deviation or weighted mean must preserve the validated support, missing-value policy and population denominator.

The matching development checkout supplies the scientific test suite. From that checkout use `python -m unittest discover -s tests -v`. The distribution contains the installed scientific commands and build recipes.

## Building the tools images

These commands build locally on Linux x86-64 or in an explicitly selected amd64 Docker VM. Apple Silicon executes this target under emulation. The science base digest preserves the shipped CLI binaries and versions. The MNE renderer uses the reference renderer environment for its NumPy/MNE combination. `environments/container-core.txt` records the runtime actually measured in the historical science image (Python 3.12.3, MRtrix3 3.0.7, scilpy 2.2.0). The native development environment used Python 3.12.7, MRtrix3 3.0.8 and scilpy 2.3.0. Compare numerical results and timings within the same environment.

```sh
# Build the wheel from the checked-out sources.
docker build --platform linux/amd64 --network=none --provenance=false -t anatractpy:0.6.0 .
# Build using the exact manylinux wheel distributed with the release.
: "${WHEEL_CONTEXT:?Set the path of a new wheel context directory}"
: "${RELEASE_DIST:?Set the path of the verified release distributions}"
mkdir -p "$WHEEL_CONTEXT/wheels"
cp "$RELEASE_DIST/anatractpy-0.6.0-cp312-cp312-manylinux_2_24_x86_64.whl" "$WHEEL_CONTEXT/wheels/"
docker build --platform linux/amd64 --network=none --provenance=false \
  --build-context qualifiedwheel="$WHEEL_CONTEXT" --build-arg WHEEL_SOURCE=qualifiedwheel -t anatractpy:0.6.0 .
docker build --platform linux/amd64 --network=none --provenance=false -t anatractpy_mne:0.6.0 -f containers/MNE.Dockerfile .
docker run --rm --platform linux/amd64 --network=none anatractpy:0.6.0 sh /opt/anatractpy/verify-runtime.sh
docker run --rm --platform linux/amd64 --network=none anatractpy_mne:0.6.0 anatractpy_visualization_connectograms --help
```

For the release build, set `RELEASE_DIST` to the directory containing the checked wheel and `WHEEL_CONTEXT` to a new empty directory. Docker may need to fetch the two declared base images on the first build. The default build compiles the wheel in the image. The release build installs the verified manylinux wheel. The final runtime filesystem is reconstructed after dropping inherited neuroimaging examples, BIDS-like filenames and distribution caches. The Docker build context admits only the explicitly declared source files. Display maps, tracking data and participant selections are mounted only at execution.

## Preparing Apptainer locally

Build the Docker images once and save their local artifacts. From this directory, on a Linux system with Apptainer:

```sh
docker image save anatractpy:0.6.0 -o anatractpy-0.6.0-linux-amd64.tar
docker image save anatractpy_mne:0.6.0 -o anatractpy_mne-0.6.0-linux-amd64.tar
apptainer build anatractpy-0.6.0.sif containers/Apptainer.def
apptainer build anatractpy_mne-0.6.0.sif containers/MNE.Apptainer.def
apptainer test anatractpy-0.6.0.sif
apptainer test anatractpy_mne-0.6.0.sif
sha256sum anatractpy*.sif
```

The SIF build uses the exported local OCI/Docker content. The NF pipeline can use those local SIF paths on a shared filesystem. Keep full images on the site’s shared container storage and place only paths in the site profile.

## Scientific conditions

The population estimator resamples to 24 arc-length points, uses strictly MDF <4 mm and both endpoint distances ≤6 mm, and limits each participant to one contributing trajectory per anchor. It keeps deterministic ordering, the rounded arithmetic-mean master size, 50/75/90% support thresholds, 1,000 fixed-anchor bootstrap draws and 50 full reconstructions. FA tractograms reuse the coordinates and order of their corresponding stratified tractograms; TSF/TSV carry the metric information. Scalar zero and absence are distinct. Synthetic profiles permit numerical validation of interpolation and projection. Human FA qualification requires verified individual DTI inputs.

On the command line, every stage works in its own working directory and receives the necessary scientific artifacts explicitly. Geometry preparation, exact matching, DTI, consensus, bootstraps and figure production can therefore be qualified without a Nextflow installation. See [licenses and software providers](THIRD_PARTY.md).


### Streamline fractional anisotropy

    anatractpy streamfa input.tck FA.nii.gz output/ --reference T1w.nii.gz

Sample an aligned FA map along each streamline using trilinear interpolation and uniform arclength sampling.

Exports TCK, TSF, TSV, JSON and PNG files with five empirical FA classes.

FA thresholds: 0.375, 0.400, 0.425 and 0.450. These are visualization intervals, not clinical thresholds.
