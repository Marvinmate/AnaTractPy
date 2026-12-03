# StreamPy 0.6.0

StreamPy (Streamline Processing in Python) is a Python/C++ library for diffusion MRI, streamline processing, tractography and structural connectivity analysis. It runs independently of Nextflow. The reference scientific implementation is NeuroLines 772bcea. The package builds its C++ matcher once and loads the installed library through ctypes.

An unrelated project currently owns the name `streampy` on PyPI and has published version `0.6`, which is equivalent to `0.6.0` under PEP 440. Install this project from its verified local distribution or source. A public name and release decision remains with the rights holders.

## Installing the source

Use a C++17 compiler and a CPython scientific environment. The validated native qualification used CPython 3.12.7 and the exact library versions in `environments/native-core.txt`. Install the pipeline’s native executable dependencies (including MRtrix3 and scilpy) on PATH when running outside the container.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r environments/native-core.txt
python -m pip install .
streampy_population_match --version
streampy_population_match --help
streampy_tool_versions streampy numpy nibabel
```

The build uses setuptools and compiles `population/matcher.cpp` once. Its C ABI is loaded with ctypes. Published wheels must match the Python ABI and operating system. The source archive can be rebuilt on Linux x86-64 or macOS with a compatible toolchain. Numerical stability depends on the pinned environment and compilation flags.

## Command-line interface

Each `streampy_*` process has `--help` and `--version`. Arguments accept explicit input/output paths. Commands that produce standardized filenames describe their output in help and write into their current working directory. Scientific commands consume the participant and session identifiers from their inputs. The package supports use from a shell, Python or Nextflow. Arguments and default policies remain available even when only the command-line metadata are being inspected.

```sh
streampy_contracts_input --help
streampy_tractography_classify --help
streampy_connectivity_cohort_matrix --help
streampy_microstructure_subject --help
streampy_population_inventory --help
streampy_population_bootstrap_reconstruction --help
streampy_tool_versions numpy nibabel streampy
```

The 15 population operations cover inventory, stage-specific inputs, participant preparation, master creation, the two geometric matching passes, stratified and geometric reductions, microstructure, two consensus products, bootstrap reference/fixed/reconstruction/summary, and rendering. The reconstruction command takes `--first` and `--count` so an external scheduler can allocate independent replicate ranges. Supply `--workers` only to operations with independent participant work. The container defaults to one OpenMP/BLAS thread and allows explicit allocation of process workers.

The whole-brain and regional tractography, hemispheric assignment, thalamic classification, cohort presence and DTI policies are maintained in their original domain modules. The package calls scilpy and MRtrix3 directly when they implement a step of the scientific contract. It uses the original double-ended matching criteria and tie breaking. A standard deviation or weighted mean must preserve the validated support, missing-value policy and population denominator.

The matching development checkout supplies the scientific test suite. From that checkout use `python -m unittest discover -s tests -v`. The distribution contains the installed scientific commands and build recipes.

## Building the tools images

These commands build locally on Linux x86-64 or in an explicitly selected amd64 Docker VM. Apple Silicon executes this target under emulation. The science base digest preserves the shipped CLI binaries and versions. The MNE renderer uses the reference renderer environment for its NumPy/MNE combination. `environments/container-core.txt` records the runtime actually measured in the historical science image (Python 3.12.3, MRtrix3 3.0.7, scilpy 2.2.0). The native development environment used Python 3.12.7, MRtrix3 3.0.8 and scilpy 2.3.0. Compare numerical results and timings within the same environment.

```sh
docker build --platform linux/amd64 --network=none --provenance=false -t streampy:0.6.0 .
docker build --platform linux/amd64 --network=none --provenance=false -t streampy_mne:0.6.0 -f containers/MNE.Dockerfile .
docker run --rm --platform linux/amd64 --network=none streampy:0.6.0 sh /opt/streampy/verify-runtime.sh
docker run --rm --platform linux/amd64 --network=none streampy_mne:0.6.0 streampy_visualization_connectograms --help
```

Docker may need to fetch the two declared base images on the first build. The package installation itself uses the wheel built locally with the source compiler in the image. No participant data, licenses or results are required as build inputs. The final runtime filesystem is reconstructed after dropping inherited neuroimaging examples, BIDS-like filenames and distribution caches. The Docker build context admits only the explicitly declared source files. Display maps, tracking data and participant selections are mounted only at execution.

## Preparing Apptainer locally

Build the Docker images once and save their local artifacts. From this directory, on a Linux system with Apptainer:

```sh
docker image save streampy:0.6.0 -o streampy-0.6.0-linux-amd64.tar
docker image save streampy_mne:0.6.0 -o streampy_mne-0.6.0-linux-amd64.tar
apptainer build streampy-0.6.0.sif containers/Apptainer.def
apptainer build streampy_mne-0.6.0.sif containers/MNE.Apptainer.def
apptainer test streampy-0.6.0.sif
apptainer test streampy_mne-0.6.0.sif
sha256sum streampy*.sif
```

The SIF build uses the exported local OCI/Docker content. The NF pipeline can use those local SIF paths on a shared filesystem. Keep full images on the site’s shared container storage and place only paths in the site profile.

## Scientific conditions

The population estimator resamples to 24 arc-length points, uses strictly MDF <4 mm and both endpoint distances ≤6 mm, and limits each participant to one contributing trajectory per anchor. It keeps deterministic ordering, the rounded arithmetic-mean master size, 50/75/90% support thresholds, 1,000 fixed-anchor bootstrap draws and 50 full reconstructions. FA tractograms reuse the coordinates and order of their corresponding stratified tractograms; TSF/TSV carry the metric information. Scalar zero and absence are distinct. Synthetic profiles permit numerical validation of interpolation and projection. Human FA qualification requires verified individual DTI inputs.

On the command line, every stage works in its own working directory and receives the necessary scientific artifacts explicitly. Geometry preparation, exact matching, DTI, consensus, bootstraps and figure production can therefore be qualified without a Nextflow installation. See [licenses and software providers](THIRD_PARTY.md).
