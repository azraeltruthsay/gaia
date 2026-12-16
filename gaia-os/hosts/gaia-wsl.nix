# GAIA-OS as a WSL instance beside the Arch one. The drives come from the WSL
# VM, which every distro shares; Windows' NVIDIA driver serves the GPU.
{ config, lib, pkgs, ... }:
{
  networking.hostName = "gaia-wsl";

  wsl = {
    enable = true;
    defaultUser = "azrael";
    useWindowsDriver = true;      # libcuda from /usr/lib/wsl
    interop.register = true;      # run Windows programs (wsl.exe, explorer.exe) from here
    wslConf.network.generateResolvConf = true;
  };

  # WSL has no NVIDIA kernel driver of its own: the toolkit uses Windows' one.
  hardware.nvidia-container-toolkit.suppressNvidiaDriverAssertion = true;

  # WSL keeps time from Windows; systemd-timesyncd isn't needed and can't set it.
  services.timesyncd.enable = false;

  gaia = {
    enable = true;
    pagePool = true;
    # Off until the first test has shown the stack comes up here: start it with
    # `sudo systemctl start gaia-stack` (after Arch's Docker is stopped).
    autostart = false;
  };
}
