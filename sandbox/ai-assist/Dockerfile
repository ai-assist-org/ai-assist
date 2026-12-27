FROM registry.fedoraproject.org/fedora:44@sha256:ce6443be3796094b617f566ca7e94c1e11b29e9ebc9942c60b269d31d87fef5b

RUN dnf install -y \
        python3.14 python3.14-pip python3.14-devel gcc libjpeg-turbo-devel zlib-devel \
        jq git openssh-clients gnupg2 gh gitleaks iproute nftables libnetfilter_queue && \
    dnf clean all

COPY . /opt/ai-assist
RUN python3.14 -m pip install --no-cache-dir /opt/ai-assist && \
    rm -rf /opt/ai-assist

RUN mkdir -p /workspace /host-config && chmod 777 /workspace /host-config

WORKDIR /workspace
ENTRYPOINT ["ai-assist"]
