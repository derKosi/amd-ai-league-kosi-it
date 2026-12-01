#!/bin/bash
# MC4: Image bauen und pushen, sobald das ROCm-Basis-Image lokal vorhanden ist.
# Voraussetzung: docker pull rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0
set -e
cd "$(dirname "$0")/mc4-agent"
docker build -t mc4-submission:v1 -f Dockerfile .
docker tag mc4-submission:v1 kosiit/mc4-submission:v1
docker push kosiit/mc4-submission:v1
echo "OK: kosiit/mc4-submission:v1"
