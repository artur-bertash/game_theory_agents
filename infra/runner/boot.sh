#!/bin/bash
# First boot: install tools, fetch code, start the tournament entry as a service.
set -euxo pipefail
shutdown -h +4320 # hard stop after 72 h
trap 'shutdown -h +30' ERR # setup failed: 30 min to look around (Session Manager), then the server is deleted
export HOME=/root
dnf install -y git make gcc-gfortran tar gzip
curl -LsSf https://astral.sh/uv/0.13.5/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
mkdir -p /opt/gta && cd /opt/gta
aws s3 cp s3://${bucket}/code.tgz - | tar xz
aws s3 sync s3://${bucket}/results results
make fortran
echo /opt/gta/third_party/TourExec/bin > /etc/ld.so.conf.d/tourexec.conf && ldconfig # where axelrod_fortran looks on Linux
uv sync --frozen

cat > /etc/systemd/system/entry.service <<'UNIT'
[Unit]
Description=LLM tournament entry
After=network-online.target
StartLimitIntervalSec=86400
StartLimitBurst=10
StartLimitAction=poweroff # failing over and over: stop billing instead of idling to the 72 h stop
[Service]
WorkingDirectory=/opt/gta
Environment=HOME=/root
Environment=BUCKET=${bucket}
Environment="ENTRY_ARGS=${entry_args}"
ExecStart=/bin/bash /opt/gta/infra/runner/run.sh
Restart=on-failure
RestartSec=60
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now entry
