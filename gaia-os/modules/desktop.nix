# A desktop for the native install. Off on WSL, where single windows appear on
# the Windows desktop instead.
{ config, lib, pkgs, ... }:
{
  options.gaia.desktop.enable = lib.mkEnableOption "the KDE Plasma desktop";

  config = lib.mkIf config.gaia.desktop.enable {
    services.displayManager.sddm = { enable = true; wayland.enable = true; };
    services.desktopManager.plasma6.enable = true;
    services.pipewire = { enable = true; pulse.enable = true; alsa.enable = true; };
    security.rtkit.enable = true;
    networking.networkmanager.enable = true;
    users.users.azrael.extraGroups = [ "networkmanager" "audio" ];
    environment.systemPackages = with pkgs; [ kdePackages.konsole kdePackages.dolphin ];
  };
}
