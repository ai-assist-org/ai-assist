FROM registry.fedoraproject.org/fedora:44@sha256:cf8ee9c9b81ace2c8f9d8d61508bbced7deba4c98d683b5635633c2f8c796bf7

RUN dnf install -y \
        python3.14 python3.14-pip \
        jq git openssh-clients gnupg2 gh gitleaks iproute nftables libnetfilter_queue && \
    dnf clean all

COPY . /opt/ai-assist
RUN python3.14 -m pip install --no-cache-dir /opt/ai-assist && \
    rm -rf /opt/ai-assist

RUN mkdir -p /workspace /host-config && chmod 777 /workspace /host-config

WORKDIR /workspace
ENTRYPOINT ["ai-assist"]
