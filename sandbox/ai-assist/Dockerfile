FROM registry.fedoraproject.org/fedora:44@sha256:297110caddf523473d9b74d44bbbeb8fcd23975054078b8dbbd5eeb72a24403c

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
