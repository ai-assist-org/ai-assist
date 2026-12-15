FROM registry.fedoraproject.org/fedora:44@sha256:c96e0cfbbc8d1b1b6822c593382f870d9f76abc98c88d60d16a5a7ec1af7658e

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
