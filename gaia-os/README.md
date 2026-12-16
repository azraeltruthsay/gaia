# GAIA-OS

GAIA as an operating system (bead `GAIA_Project-s2ut`): a NixOS flake with two
machines built from the same modules.

| Machine | What it is |
|---|---|
| `gaia-wsl` | A NixOS-WSL instance beside the Arch one. GUI apps open on the Windows desktop (WSLg). |
| `gaia-native` | Installed on the host, with the KDE Plasma desktop. |

| Module | What it does |
|---|---|
| `modules/base.nix` | The user (uid 1000, as on Arch), nix with flakes, time, ssh |
| `modules/gaia.nix` | The shared drives by UUID, Docker on the shared data root with the GPU, GAIA's compose stack as `gaia-stack.service`, the WSL page pool |
| `modules/tools.nix` | Claude Code, git, gh, Python, Node, ruff, dolt, a browser |
| `modules/desktop.nix` | KDE Plasma, sound, NetworkManager (native) |

## One source of truth

GAIA's code, models and data stay on the GAIA drive (`/gaia`), and her images
and containers on the Docker drive (`/mnt/dockerdata`), mounted at the same
paths as on Arch. Arch (native or in WSL) and GAIA-OS run the very same
containers: GAIA installs as an app or as the OS from the same branch.

Only one system may run Docker on the Docker drive at a time. Both hold a lock
on the drive while Docker runs (`gaia-docker-lock.service`), and Docker won't
start without it. Install Arch's half once, from `arch/` (see the comments in
`arch/gaia-docker-lock.service`).

The stack is always stopped at shutdown, never removed: `docker compose down`
deletes the containers (bead `6dua`).

## Trying it in WSL

1. On Arch: install the lock unit (`arch/`), and leave GAIA running.
2. In Windows: download `nixos.wsl` from the NixOS-WSL releases and import it:
   `wsl --import GAIA-OS C:\WSL\GAIA-OS nixos.wsl`
3. Open it (`wsl -d GAIA-OS`), mount the GAIA drive once by hand, and apply the flake:

       sudo mkdir -p /gaia
       sudo mount /dev/disk/by-uuid/6ea6de76-cd0d-42a7-b4b9-5cc899586d24 /gaia
       sudo nixos-rebuild boot --flake /gaia/GAIA_Project/gaia-os#gaia-wsl

   then restart the instance from Windows: `wsl -t GAIA-OS`, `wsl -d GAIA-OS`.
4. Hand GAIA over. On Arch:

       docker compose -p gaia_project -f docker-compose.yml -f docker-compose.override.yml stop
       sudo systemctl stop gaia-page-pool docker docker.socket

   In GAIA-OS: `sudo systemctl start gaia-stack`.
5. Hand it back: in GAIA-OS `sudo systemctl stop gaia-stack docker docker.socket`;
   on Arch `sudo systemctl start docker gaia-page-pool`.

`gaia-wsl` doesn't start the stack at boot until it has been shown to come up
there (`gaia.autostart`).

## Checking the config without NixOS

    docker run --rm -v $PWD:/f -w /f nixos/nix sh -c \
      'git config --global --add safe.directory /f; nix --extra-experimental-features "nix-command flakes" \
       eval --raw .#nixosConfigurations.gaia-wsl.config.system.build.toplevel.drvPath'

(The flake must be in a git repo; run it on a copy, as the container writes as root.)

## Native

`hosts/gaia-native.nix` boots with systemd-boot and NVIDIA's open kernel
modules (the RTX 5080 needs them). Its hardware file comes from
`nixos-generate-config` at install and stays on that machine (git-ignored).
Until then it evaluates against a placeholder root, the partition labelled
`GAIA-OS`.
