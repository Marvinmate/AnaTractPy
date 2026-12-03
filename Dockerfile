ARG WHEEL_SOURCE=builder
FROM marvinp45/neurolines_scilus@sha256:d01a65dc58f0a5066d100f1f8fe82a0627543914ad7878cf449d404464b62398 AS builder
ENV SOURCE_DATE_EPOCH=1796169600 PYTHONDONTWRITEBYTECODE=1
WORKDIR /build
COPY pyproject.toml setup.py MANIFEST.in README.md LICENSE.txt THIRD_PARTY.md ./
COPY src ./src
RUN python3 setup.py --quiet bdist_wheel -d /wheels

FROM ${WHEEL_SOURCE} AS wheel_source

FROM marvinp45/neurolines_scilus@sha256:d01a65dc58f0a5066d100f1f8fe82a0627543914ad7878cf449d404464b62398 AS sanitized
COPY containers/clean-runtime.py /opt/clean-runtime.py
WORKDIR /
RUN touch /opt/neurolines-build-clean-rootfs && python3 -B /opt/clean-runtime.py && rm /opt/clean-runtime.py /opt/neurolines-build-clean-rootfs

COPY containers/prune-examples.py /opt/prune-examples.py
RUN touch /opt/neurolines-build-clean-rootfs && python3 -B /opt/prune-examples.py && rm /opt/prune-examples.py /opt/neurolines-build-clean-rootfs

FROM scratch
COPY --from=sanitized --exclude=human-data / /
ENV PATH=/scilpy/src/scilpy/cli:/opt/venvs/scilpy/bin:/root/.local/bin:/fsl/share/fsl/bin:/mrtrix3_install/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/ants/bin \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/fsl:/fsl/bin \
    FSLDIR=/fsl FSLOUTPUTTYPE=NIFTI_GZ ANTSPATH=/ants/bin/ \
    NUMBA_CACHE_DIR=/tmp/numba-cache MPLCONFIGDIR=/tmp/matplotlib \
    LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
CMD ["/bin/bash"]
LABEL org.opencontainers.image.title="AnaTractPy" org.opencontainers.image.version="0.6.0" org.opencontainers.image.description="Scientific tractography commands and precompiled exact matching engine" org.neurolines.science-reference="772bcea0b767fbf665c6eea18ad43efcfe798b22"
COPY --from=wheel_source /wheels/*.whl /opt/anatractpy/wheels/
COPY environments/container-core.txt /opt/anatractpy/container-core.txt
COPY containers/install-wheel.sh containers/verify-runtime.sh /opt/anatractpy/
RUN sh /opt/anatractpy/install-wheel.sh && sh /opt/anatractpy/verify-runtime.sh
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
