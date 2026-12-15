#!/bin/bash
# First boot of the GPU server: install tools, fetch code, run one session, sync, terminate.
set -euxo pipefail
shutdown -h +${max_minutes} # hard stop
trap 'shutdown -h +30' ERR  # setup failed: 30 min to look around (Session Manager), then the server is deleted
export HOME=/root HF_HOME=/opt/hf
dnf install -y git make gcc-gfortran tar gzip
curl -LsSf https://astral.sh/uv/0.13.5/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
mkdir -p /opt/gta && cd /opt/gta
aws s3 cp s3://${bucket}/code-gpu.tgz - | tar xz # own copy, so CPU and GPU runs never share code
aws s3 sync s3://${bucket}/results/gpu results/gpu
make fortran
echo /opt/gta/third_party/TourExec/bin > /etc/ld.so.conf.d/tourexec.conf && ldconfig
uv sync --frozen
# vLLM in its own environment: it is only the server, our code talks to it over HTTP
uv venv /opt/vllm --python 3.12
uv pip install --python /opt/vllm/bin/python vllm==0.35.0
/opt/vllm/bin/python -c 'import torch; assert torch.cuda.is_available(), "vLLM cannot see the GPU"'

trap - ERR
BUCKET=${bucket} REPEATS=${repeats} bash infra/gpu/session.sh ${session} > /var/log/session.log 2>&1 || true
aws s3 cp /var/log/session.log s3://${bucket}/results/gpu/logs/session-${session}-$(date +%s).log || true
shutdown -h now
