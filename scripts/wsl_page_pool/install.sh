#!/bin/sh
# Install the WSL warm pool (run once, as root, on the WSL seat only):
#   sudo /gaia/GAIA_Project/scripts/wsl_page_pool/install.sh
# Remove: sudo systemctl disable --now gaia-page-pool && sudo rm /etc/systemd/system/gaia-page-pool.service
#
# WARNING (9w60): the daemon-reload below cuts GPU access to running GPU
# containers (Docker systemd cgroups + NVIDIA). Park GAIA first, then restart
# the GPU containers afterwards (gaia-core, gaia-prime, gaia-audio,
# gaia-orchestrator, gaia-core-candidate). A code change needs only
# `sudo systemctl restart gaia-page-pool`, which is safe.
set -e
[ -e /proc/sys/fs/binfmt_misc/WSLInterop ] || { echo "not WSL: Arch uses the tmpfs warm pool"; exit 1; }
install -m 644 "$(dirname "$0")/gaia-page-pool.service" /etc/systemd/system/gaia-page-pool.service
systemctl daemon-reload
systemctl enable --now gaia-page-pool
sleep 2
systemctl --no-pager status gaia-page-pool | head -12
echo "Now restart the GPU containers (see the warning at the top)."
