# GAIA-OS installed on the host. The hardware file comes from
# `nixos-generate-config` at install time and stays on that machine.
{ config, lib, pkgs, ... }:
{
  imports = lib.optional (builtins.pathExists ./hardware-gaia-native.nix) ./hardware-gaia-native.nix;

  # Until installed, a placeholder root so the config evaluates and an
  # installer can be built: the partition labelled GAIA-OS.
  fileSystems."/" = lib.mkIf (!builtins.pathExists ./hardware-gaia-native.nix) {
    device = "/dev/disk/by-label/GAIA-OS";
    fsType = "ext4";
  };

  networking.hostName = "gaia";

  boot.loader.systemd-boot.enable = true;
  boot.loader.efi.canTouchEfiVariables = true;

  # RTX 5080 (Blackwell): only the open kernel modules support it.
  services.xserver.videoDrivers = [ "nvidia" ];
  hardware.graphics.enable = true;
  hardware.nvidia = {
    open = true;
    modesetting.enable = true;
    package = config.boot.kernelPackages.nvidiaPackages.latest;
  };

  gaia = {
    enable = true;
    autostart = true;
    desktop.enable = true;
  };
}
