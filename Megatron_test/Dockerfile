ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.01-py3
FROM ${BASE_IMAGE}

ENV PIP_CONSTRAINT= \
    MAX_JOBS=4 \
    PYTHONUNBUFFERED=1

WORKDIR /workspace/Megatron_test
COPY scripts/install_megatron_in_container.sh /opt/Megatron_test/install_megatron_in_container.sh
RUN bash /opt/Megatron_test/install_megatron_in_container.sh
CMD ["bash"]
