self:
{
  config,
  lib,
  pkgs,
  ...
}:
let
  cfg = config.services.manikin;
  settingsFormat = pkgs.formats.toml { };
  # TOML has no null, so unset settings are left out.
  configFile = settingsFormat.generate "manikin.toml" (
    lib.filterAttrs (_: value: value != null) cfg.settings
  );
  tailscale = lib.getExe config.services.tailscale.package;
in
{
  options.services.manikin = {
    enable = lib.mkEnableOption "manikin, which turns phone photos into Rigify poses";

    package = lib.mkOption {
      type = lib.types.package;
      # manikin's own build keeps CUDA torch on cache.nixos-cuda.org; rebuilding
      # it against this system's nixpkgs would compile torch locally.
      default = self.packages.${pkgs.stdenv.hostPlatform.system}.manikin;
      defaultText = lib.literalExpression "manikin.packages.\${system}.manikin";
      description = "The manikin package.";
    };

    user = lib.mkOption {
      type = lib.types.str;
      description = ''
        User to run as. Saved poses and model weights default to this user's
        home directory, where a Flatpak Blender can read them.
      '';
    };

    openFirewall = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Open the port on the Tailscale interface only.";
    };

    settings = lib.mkOption {
      type = lib.types.submodule {
        freeformType = settingsFormat.type;
        options.port = lib.mkOption {
          type = lib.types.ints.between 1 65535;
          default = 8471;
          description = "Port to listen on.";
        };
        options.https_port = lib.mkOption {
          type = lib.types.nullOr (lib.types.ints.between 1 65535);
          default = null;
          example = 8449;
          description = ''
            Port on which to offer manikin over HTTPS with `tailscale serve`.
            Browsers require HTTPS for camera access, which recording with two
            cameras needs. The tailnet must have MagicDNS and HTTPS certificates
            enabled, and its policy must allow the port.
          '';
        };
      };
      default = { };
      example = {
        out_dir = "/home/alice/blender/poses";
        model_idle_timeout = 300;
      };
      description = ''
        manikin settings, written to a TOML config file. See the README for the
        available settings. Without `host`, manikin listens on this machine's
        tailnet IPv4 address.
      '';
    };
  };

  config = lib.mkIf cfg.enable {
    # Shared with the CLI: `manikin --config /etc/manikin/config.toml url`.
    environment.etc."manikin/config.toml".source = configFile;
    environment.systemPackages = [ cfg.package ];

    systemd.services.manikin = {
      description = "manikin pose capture";
      wantedBy = [ "multi-user.target" ];
      wants = [ "network-online.target" ];
      restartTriggers = [ configFile ];
      after = [
        "network-online.target"
        "tailscaled.service"
      ];
      # Finds the tailnet address with `tailscale status`.
      path = [ config.services.tailscale.package ];
      serviceConfig = {
        User = cfg.user;
        ExecStart = "${lib.getExe cfg.package} --config /etc/manikin/config.toml serve";
        # Retry while Tailscale has no address yet (exit 1) or the port is in use
        # (3). Bad settings (2) and missing model weights (4) need a person.
        Restart = "on-failure";
        RestartSec = 10;
        RestartPreventExitStatus = "2 4";
        # manikin replaces a pose worker killed to free memory.
        OOMPolicy = "continue";
      };
    };

    systemd.services.manikin-https = lib.mkIf (cfg.settings.https_port != null) {
      description = "manikin over Tailscale HTTPS";
      wantedBy = [ "multi-user.target" ];
      wants = [ "tailscaled.service" ];
      after = [ "tailscaled.service" ];
      serviceConfig = {
        # In the foreground, so stopping the unit stops serving.
        ExecStart = "${tailscale} serve --yes --https=${toString cfg.settings.https_port} http://127.0.0.1:${toString cfg.settings.port}";
        Restart = "always"; # Tailscale may not be connected yet.
        RestartSec = 10;
      };
    };

    networking.firewall.interfaces.${config.services.tailscale.interfaceName}.allowedTCPPorts =
      lib.mkIf cfg.openFirewall
        [ cfg.settings.port ];
  };
}
