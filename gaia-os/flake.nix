{
  # GAIA-OS (GAIA_Project-s2ut): GAIA as an operating system. One flake, two
  # machines that share the same modules and the same drives:
  #   gaia-wsl     a NixOS-WSL instance beside the Arch one (one Docker at a time)
  #   gaia-native  installed on the host, with a desktop
  # GAIA itself stays on the shared /gaia drive, so the same branch runs as an
  # app (on Arch or WSL) or as the OS.
  description = "GAIA-OS: a sovereign AI agent as a NixOS system";

  inputs = {
    # Unstable until the first build; then pin to the stable release it used
    # (flake.lock records the exact revision either way).
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    nixos-wsl = {
      url = "github:nix-community/NixOS-WSL/main";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { self, nixpkgs, nixos-wsl, ... }:
    let
      system = "x86_64-linux";
      common = [
        ./modules/base.nix
        ./modules/gaia.nix
        ./modules/tools.nix
        ./modules/desktop.nix
      ];
    in {
      packages.${system}.gaia-cli = nixpkgs.legacyPackages.${system}.callPackage ./pkgs/gaia-cli.nix { };

      nixosConfigurations = {
        gaia-wsl = nixpkgs.lib.nixosSystem {
          inherit system;
          modules = common ++ [ nixos-wsl.nixosModules.default ./hosts/gaia-wsl.nix ];
        };
        gaia-native = nixpkgs.lib.nixosSystem {
          inherit system;
          modules = common ++ [ ./hosts/gaia-native.nix ];
        };
      };
    };
}
