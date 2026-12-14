#!/bin/bash
# First boot: install tools, fetch code, start the pilot queue as a service.
set -euxo pipefail
shutdown -h +2880 # hard stop after 48 h, even if setup below fails
export HOME=/root
dnf install -y git make gcc-gfortran tar gzip
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
mkdir -p /opt/gta && cd /opt/gta
aws s3 cp s3://${bucket}/code.tgz - | tar xz
aws s3 sync s3://${bucket}/results results
make fortran
echo /opt/gta/third_party/TourExec/bin > /etc/ld.so.conf.d/tourexec.conf && ldconfig # where axelrod_fortran looks on Linux
uv sync --frozen

cat > /etc/systemd/system/pilots.service <<'UNIT'
[Unit]
Description=LLM pilot queue
After=network-online.target
StartLimitIntervalSec=86400
StartLimitBurst=10
[Service]
WorkingDirectory=/opt/gta
Environment=HOME=/root
Environment=BUCKET=${bucket}
ExecStart=/opt/gta/infra/runner/run_pilots.sh
Restart=on-failure
RestartSec=60
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now pilots
