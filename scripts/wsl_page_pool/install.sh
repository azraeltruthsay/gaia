#!/bin/sh
# Install the WSL warm pool (run once, as root, on the WSL seat only):
#   sudo /gaia/GAIA_Project/scripts/wsl_page_pool/install.sh
# Remove: sudo systemctl disable --now gaia-page-pool && sudo rm /etc/systemd/system/gaia-page-pool.service
#
# 9w60: the daemon-reload below used to cut GPU access in running containers
# (Docker's systemd cgroup driver). Docker on WSL runs the cgroupfs driver
# since 2026-12-02 (docker_cgroupfs.sh), and a daemon-reload was verified
# harmless. If `docker info -f '{{.CgroupDriver}}'` says systemd again, run that
# script first. A code change needs only `sudo systemctl restart gaia-page-pool`.
set -e
[ -e /proc/sys/fs/binfmt_misc/WSLInterop ] || { echo "not WSL: Arch uses the tmpfs warm pool"; exit 1; }
install -m 644 "$(dirname "$0")/gaia-page-pool.service" /etc/systemd/system/gaia-page-pool.service
systemctl daemon-reload
systemctl enable --now gaia-page-pool
sleep 2
systemctl --no-pager status gaia-page-pool | head -12
