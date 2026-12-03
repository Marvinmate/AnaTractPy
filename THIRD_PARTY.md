# Third-party software and provenance

The Python modules and C++ matcher originate from NeuroLines 772bcea0b767fbf665c6eea18ad43efcfe798b22. The original AnaTractPy code is licensed under BSD-3-Clause. See LICENSE.txt. Third-party components retain their respective licenses.

| Component | Distribution |
| --- | --- |
| scilpy | Installed as a separate scientific tool. [Repository and MIT license](https://github.com/scilus/scilpy) |
| MRtrix3 | External commands for tractography, maps and TSF validation. [Source and licensing](https://github.com/MRtrix3/mrtrix3) |
| NumPy, SciPy, pandas, DIPY, NiBabel, Matplotlib, PyYAML, Pillow | Python distributions with their respective license metadata and published source. Versions are recorded under environments/. |
| MNE-Connectivity | Separate rendering environment. [Project and BSD license](https://github.com/mne-tools/mne-connectivity) |
| Linux runtime | The Dockerfiles pin the existing images by OCI digest. Inherited packages retain their original terms. No FreeSurfer license is required to build this package. |
