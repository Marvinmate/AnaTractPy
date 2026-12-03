# AnaTractPy 0.6.0 offline containers

The local Docker build produces two Linux x86-64 images. The science and MNE tags, OCI manifests, configs, byte counts, base digests and Apptainer recipe hashes are in `images.json`. Allow at least 7 GiB on the export volume and additional space in Docker for unpacked images.

```sh
python3 -B export_images.py inspect
python3 -B export_images.py export /destination/Images-AnaTractPy-0.6.0
cd /destination/Images-AnaTractPy-0.6.0
python3 -B export_images.py verify .
docker image load --input anatractpy-0.6.0-linux-amd64.tar
docker image load --input anatractpy_mne-0.6.0-linux-amd64.tar
docker run --rm --network none --pull never anatractpy:0.6.0 anatractpy_population_inventory --version
docker run --rm --network none --pull never anatractpy_mne:0.6.0 anatractpy_visualization_connectograms --version
```

The exporter uses locally available images, reads each OCI blob, checks its SHA-256 and writes the archive set atomically. It supports a Docker engine with the containerd image store and manifest availability reporting. A recipient can verify the exported directory with standard-library Python on Linux or macOS. Transfer the release SHA256SUMS digest through a trusted channel.

On an x86-64 Linux host with Apptainer, select a suitable temporary volume for the expanded root filesystems, keep the TARs alongside the recipes and run:

```sh
apptainer build --disable-cache anatractpy-0.6.0.sif Apptainer.def
apptainer build --disable-cache anatractpy_mne-0.6.0.sif MNE.Apptainer.def
apptainer test anatractpy-0.6.0.sif
apptainer test anatractpy_mne-0.6.0.sif
sha256sum *.sif
```

Pass the resulting absolute SIF paths as the pipeline's `container_tools` and `container_mne`. Use the cluster's published launcher and bind paths for project inputs and outputs.
