# The working tools: gaia, Claude Code, git, the languages GAIA's scripts use, a
# browser (on WSL it opens on the Windows desktop through WSLg).
{ config, lib, pkgs, ... }:
{
  options.gaia.tools.browser = lib.mkOption {
    type = lib.types.bool;
    default = true;
    description = "Install a web browser.";
  };

  config = {
    programs.git.enable = true;
    programs.tmux.enable = true;
    environment.systemPackages = with pkgs; [
      (callPackage ../pkgs/gaia-cli.nix { })   # gaia, with its man pages and completion
      claude-code
      gh git-lfs
      python3 uv ruff
      nodejs
      jq ripgrep fd curl wget unzip
      htop nvtop
      docker-compose
      dolt   # bd (beads) keeps its database in dolt; bd itself goes in ~/.local/bin, as on Arch
    ] ++ lib.optionals config.gaia.tools.browser [ firefox ];
  };
}
