ARG TOOLS_IMAGE=anatractpy:0.6.0
FROM ${TOOLS_IMAGE} AS science
FROM marvin45700/neurolines-mne-connectograms@sha256:7aae37cc91b8881ab4129c3de5ba2ab7e283b8201f69bf815b0428a624b287bb AS sanitized
COPY containers/clean-runtime.py /tmp/clean-runtime.py
WORKDIR /
RUN touch /opt/neurolines-build-clean-rootfs && python -B /tmp/clean-runtime.py && rm /tmp/clean-runtime.py /opt/neurolines-build-clean-rootfs

COPY containers/prune-examples.py /opt/prune-examples.py
RUN touch /opt/neurolines-build-clean-rootfs && python3 -B /opt/prune-examples.py && rm /opt/prune-examples.py /opt/neurolines-build-clean-rootfs

FROM scratch
COPY --from=sanitized / /
ENV PATH=/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin LANG=C.UTF-8 MPLBACKEND=Agg
CMD ["python3"]
LABEL org.opencontainers.image.title="AnaTractPy MNE renderer" org.opencontainers.image.version="0.6.0"
COPY --from=science /opt/anatractpy/wheels /opt/anatractpy/wheels
RUN python -m pip install --no-deps --no-index /opt/anatractpy/wheels/*.whl && anatractpy_visualization_connectograms --version && python -c 'from anatractpy.visualization import connectograms; from importlib.metadata import version; assert version("mne-connectivity") == "0.9.0"'
ENV MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
