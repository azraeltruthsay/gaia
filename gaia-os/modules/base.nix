# What every GAIA-OS machine has: the user, nix itself, the clock, ssh.
{ config, lib, pkgs, ... }:
{
  nix.settings = {
    experimental-features = [ "nix-command" "flakes" ];
    trusted-users = [ "root" "@wheel" ];
    auto-optimise-store = true;
  };
  nix.gc = { automatic = true; dates = "weekly"; options = "--delete-older-than 30d"; };

  # Claude Code and the NVIDIA bits are unfree; nothing else is let in.
  nixpkgs.config.allowUnfreePredicate = pkg: builtins.elem (lib.getName pkg) [
    "claude-code"
    "nvidia-x11" "nvidia-settings" "nvidia-persistenced"
    "cuda_cudart" "cuda_nvml_dev" "libcublas"
  ];

  # The same uid and gid as on Arch: the shared drives' files belong to 1000.
  users.mutableUsers = true;   # passwords are set on the machine, never in this public repo
  users.groups.azrael.gid = 1000;
  users.users.azrael = {
    isNormalUser = true;
    uid = 1000;
    group = "azrael";
    extraGroups = [ "wheel" "docker" "video" "render" ];
    shell = pkgs.bashInteractive;
  };

  time.timeZone = "America/Los_Angeles";
  i18n.defaultLocale = "en_US.UTF-8";
  services.timesyncd.enable = lib.mkDefault true;   # Arch-in-WSL drifted 8 h without it (6dua)

  services.openssh = {
    enable = true;
    settings = { PasswordAuthentication = false; PermitRootLogin = "no"; };
  };

  system.stateVersion = "26.11";   # the release first installed; never changed after
}
