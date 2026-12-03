# Local releases and publication

AnaTractPy (Tractography Analysis in Python) uses `anatractpy` for its distribution and import names. Public JSON endpoints returned HTTP 404 for this name on PyPI and TestPyPI on 2026-12-03. Install the local candidate by its verified filename until the owners approve a publication. Check both indexes again immediately before an upload.

## Install a checked file

Verify the SHA-256 against the release manifest. Create a new virtual environment and install the file by path. For an offline environment, supply the wheelhouse with the pinned scientific dependencies. A source install also needs the specified setuptools and a C++ compiler.

```sh
python3.12 -m venv ./env
./env/bin/python -m pip install --no-index --find-links /path/to/dependencies /path/to/anatractpy-0.6.0-PLATFORM.whl
./env/bin/python -I -c 'from importlib.metadata import version; import anatractpy; print(version("anatractpy"))'
./env/bin/anatractpy_population_inventory --version
```

Applications calling MRtrix3, scilpy or ANTs executables require the corresponding runtime, independent of the core Python install. Production versions and search paths appear in the repository README, frozen Dockerfiles and images. The optional `science` and `render` extras declare scilpy and MNE dependencies in Python packaging.

## Rebuild and review

Build the source release with `python -m build --sdist` and verify packages using `python -m twine check --strict dist/*`. The wheel workflow uses cibuildwheel with CPython 3.12 on Linux x86-64 and macOS universal2. It runs scientific tests against the installed distribution and uploads artifacts for local review. A matching tag and the manually triggered container workflow support further qualification. Build the science image first, then the smaller renderer. The container runner label `anatractpy-container-build` identifies a trusted Linux x86-64 runner with Docker BuildKit and room for the expanded upstream stages. Only the repository's default branch can run that private job.

## First publication

The historical notice and citation credit the NeuroLines contributors collectively. The package metadata omits author/maintainer and project URL fields pending confirmation for AnaTractPy. The copyright holders must approve redistribution terms and confirm the public attribution, URLs and repository ownership. For a first release, create a pending trusted publisher on each selected index for the exact project name, owner, repository, workflow and protected environment. A pending publisher reserves no name. Confirm authorization for the first upload using the index-specific repository variable described in the workflow. [Creating a project through OIDC](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)

Trusted Publishing uses GitHub's OIDC identity and protected environments named `testpypi` and `pypi`. Configure access to the reviewed repository, this exact `publish.yml` workflow, the tag and required human reviewers. Set the repository confirmation variable for each index only after the rights holder approves that destination and configures its trusted publisher. The manual job only accepts the matching reviewed tag and checks the confirmation for the selected index. Build/test CI has read-only repository permissions. Only the upload job receives the OIDC permission. Recheck candidate file hashes before release approval.

For isolated TestPyPI qualification after an approved first publication, download the exact candidate artifact from its verified project record, compare its hash, then install the file into a clean venv by path. Resolve dependencies from a reviewed wheelhouse. This avoids mixed-index name resolution.

[PyPA Trusted Publishers](https://docs.pypi.org/trusted-publishers/) · [PEP 440](https://peps.python.org/pep-0440/) · [cibuildwheel](https://cibuildwheel.pypa.io/)


## Container registry release and Apptainer retrieval

After the owner has selected a registry namespace, granted redistribution rights for the full images and approved publication, authenticate to that registry using its supported credential helper. Use the approved prefix (for example a chosen GHCR organization or Docker Hub namespace), verify the two local digests against `containers/image-lock.json`, then execute:

```sh
: "${REGISTRY_NAMESPACE:?Set the approved registry and namespace}"
for image in anatractpy anatractpy_mne; do
  docker image tag "$image:0.6.0" "$REGISTRY_NAMESPACE/$image:0.6.0"
  docker image push "$REGISTRY_NAMESPACE/$image:0.6.0"
  docker buildx imagetools inspect "$REGISTRY_NAMESPACE/$image:0.6.0"
done
```

Record each remote manifest digest after push. Use the verified remote manifest when a Linux workstation can access that registry:

```sh
apptainer pull --arch amd64 anatractpy-0.6.0.sif "docker://$REGISTRY_NAMESPACE/anatractpy@$SCIENCE_MANIFEST"
apptainer pull --arch amd64 anatractpy_mne-0.6.0.sif "docker://$REGISTRY_NAMESPACE/anatractpy_mne@$MNE_MANIFEST"
```

For an offline site, use the local tar recipes in `containers/offline`. A SIF has its own SHA-256. Record and verify it on the destination.
