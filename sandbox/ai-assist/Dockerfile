FROM registry.fedoraproject.org/fedora:44@sha256:1b2d221135b763b7e77e6f0b0ff299eb57009791c1f92c944d55b840234eebd8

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
