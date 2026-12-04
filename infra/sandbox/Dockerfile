FROM mcr.microsoft.com/powershell:lts-debian-12

USER root

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash ca-certificates coreutils curl git jq passwd python3 python3-pip python3-venv zsh \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 sandbox \
    && useradd --uid 1000 --gid sandbox --home-dir /tmp --no-create-home --shell /bin/bash sandbox \
    && mkdir -p /workspace /skills \
    && chown sandbox:sandbox /workspace

ENV HOME=/tmp
WORKDIR /workspace
USER 1000:1000
ENTRYPOINT []
CMD ["sleep", "infinity"]

