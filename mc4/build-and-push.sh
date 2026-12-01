#!/bin/bash
# MC4: Image bauen und pushen, sobald das ROCm-Basis-Image lokal vorhanden ist.
# Voraussetzung: docker pull rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0
set -e
: "${TARGET:?set TARGET=<registry>/<user>/<repo>:<tag>}"
cd "$(dirname "$0")/mc4-agent"
docker build -t mc4-submission:v1 -f Dockerfile .
docker tag mc4-submission:v1 "$TARGET"
docker push "$TARGET"
echo "OK: $TARGET"
