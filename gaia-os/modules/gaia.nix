# GAIA herself: the shared drives, Docker on the shared data root, the GPU in
# containers, and the compose stack as a service.
#
# One source of truth: GAIA's code, models and data are on the GAIA drive and
# her containers and images on the Docker drive, mounted by UUID, the same
# paths as on Arch. So Arch (native or in WSL) and GAIA-OS run the very same
# containers; only one of them may run Docker on that drive at a time.
{ config, lib, pkgs, ... }:
let
  cfg = config.gaia;
  compose = "${pkgs.docker}/bin/docker compose -p gaia_project"
    + " -f ${cfg.repo}/docker-compose.yml -f ${cfg.repo}/docker-compose.override.yml";
in {
  options.gaia = {
    enable = lib.mkEnableOption "GAIA";
    gaiaDrive = lib.mkOption {
      type = lib.types.str;
      default = "6ea6de76-cd0d-42a7-b4b9-5cc899586d24";
      description = "UUID of the ext4 partition mounted at /gaia.";
    };
    dockerDrive = lib.mkOption {
      type = lib.types.str;
      default = "259d5d91-48ba-4749-be9d-143b27d57c81";
      description = "UUID of the ext4 partition holding Docker's data root.";
    };
    repo = lib.mkOption { type = lib.types.str; default = "/gaia/GAIA_Project"; };
    autostart = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Bring the stack up at boot (it is always stopped, never removed, at shutdown).";
    };
    pagePool = lib.mkEnableOption "the WSL warm page pool for the next gear's model files";
  };

  config = lib.mkIf cfg.enable {
    fileSystems."/gaia" = {
      device = "/dev/disk/by-uuid/${cfg.gaiaDrive}";
      fsType = "ext4";
      options = [ "rw" "relatime" "nofail" "x-systemd.device-timeout=5s" ];
    };
    fileSystems."/mnt/dockerdata" = {
      device = "/dev/disk/by-uuid/${cfg.dockerDrive}";
      fsType = "ext4";
      options = [ "rw" "relatime" "nofail" "x-systemd.device-timeout=5s" ];
    };

    # Secrets stay on the GAIA drive, as on Arch; compose reads them by path.
    systemd.tmpfiles.rules = [
      "d /home/azrael/.gaia 0700 azrael azrael -"
      "L+ /home/azrael/.gaia/secrets - - - - /gaia/gaia-instance/secrets/host"
    ];

    virtualisation.docker = {
      enable = true;
      enableOnBoot = true;
      daemon.settings = {
        data-root = "/mnt/dockerdata";
        features = { containerd-snapshotter = false; cdi = true; };
        exec-opts = [ "native.cgroupdriver=cgroupfs" ];
        runtimes.nvidia.path = "${pkgs.nvidia-container-toolkit}/bin/nvidia-container-runtime";
      };
    };
    hardware.nvidia-container-toolkit.enable = true;

    # One Docker on the shared drive at a time. Distros in one WSL VM share a
    # kernel, so a lock on the drive is seen by both: this unit holds it for
    # as long as Docker runs, and Docker won't start without it. Arch needs
    # the same unit (gaia-os/arch/gaia-docker-lock.service) for the lock to
    # mean anything there.
    systemd.services.gaia-docker-lock = {
      description = "Hold the lock that says this system owns the Docker drive";
      unitConfig.RequiresMountsFor = [ "/mnt/dockerdata" ];
      serviceConfig = {
        ExecStart = "${pkgs.util-linux}/bin/flock --nonblock --conflict-exit-code 75 /mnt/dockerdata/.gaia-docker.lock ${pkgs.coreutils}/bin/sleep infinity";
        Restart = "no";
      };
    };
    systemd.services.docker = {
      bindsTo = [ "gaia-docker-lock.service" ];
      after = [ "gaia-docker-lock.service" ];
      unitConfig.RequiresMountsFor = [ "/mnt/dockerdata" ];
    };

    systemd.services.gaia-stack = {
      description = "GAIA (docker compose: up at start, stop - never down - at shutdown)";
      wantedBy = lib.optionals cfg.autostart [ "multi-user.target" ];
      requires = [ "docker.service" ];
      after = [ "docker.service" "network-online.target" ];
      wants = [ "network-online.target" ];
      unitConfig.RequiresMountsFor = [ "/gaia" "/mnt/dockerdata" ];
      environment = {
        GAIA_SECRETS_DIR = "/gaia/gaia-instance/secrets/host";
        HOME = "/home/azrael";
      };
      serviceConfig = {
        Type = "oneshot";
        RemainAfterExit = true;
        WorkingDirectory = cfg.repo;
        ExecStart = "${compose} up -d --no-build";
        # `down` deletes the containers (Arch's ExecStop did, 6dua): stop keeps them.
        ExecStop = "${compose} stop";
        TimeoutStartSec = 900;
        TimeoutStopSec = 300;
      };
    };

    systemd.services.gaia-page-pool = lib.mkIf cfg.pagePool {
      description = "GAIA WSL warm pool: keep the next gear's model files in RAM, clear other page cache";
      wantedBy = [ "multi-user.target" ];
      after = [ "docker.service" ];
      environment = {
        PAGE_POOL_DIR = "/gaia/gaia-instance/gaia-models";
        PAGE_POOL_HEADROOM_GB = "6";
        PAGE_POOL_INTERVAL = "600";
      };
      serviceConfig = {
        ExecStart = "${pkgs.python3}/bin/python3 -I ${cfg.repo}/scripts/wsl_page_pool/page_pool.py";
        LimitMEMLOCK = "infinity";
        Restart = "on-failure";
        RestartSec = 30;
      };
    };
  };
}
