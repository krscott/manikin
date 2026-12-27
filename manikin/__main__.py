import argparse
import contextlib
import logging
import sys
from importlib.resources import files
from pathlib import Path

from setproctitle import setproctitle

from manikin import __version__
from manikin.config import Config, ConfigError, default_config_path, load_config
from manikin.tailnet import Listen, TailnetError, resolve_listen

log = logging.getLogger("manikin")

BLENDER_SCRIPT = "manikin_rigify.py"

# Exit codes. The NixOS service does not restart on EXIT_CONFIG or EXIT_SETUP.
# uvicorn exits with 3 when it cannot listen, such as while the port is in use.
EXIT_RETRY = 1  # Tailscale is not up yet.
EXIT_CONFIG = 2  # Bad settings; argparse uses 2 for usage errors too.
EXIT_SETUP = 4  # Model weights are missing.


def main() -> None:
    setproctitle("manikin")
    args = _parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s"
    )
    sys.exit(args.command(args))


def serve(args: argparse.Namespace) -> int:
    config = _config(args)
    if config is None:
        return EXIT_CONFIG
    # out_dir is not checked here: it may be on a filesystem mounted after boot,
    # and Accept reports save errors with the path and keeps the pose for a retry.

    # Imported here so `url` and `blender-script` start without these modules.
    import uvicorn

    from manikin.server import create_app
    from manikin.weights import missing_weights_error
    from manikin.worker import sam_worker_backend

    weights_error = missing_weights_error(config.model_dir)
    if weights_error is not None:
        print(weights_error, file=sys.stderr)
        return EXIT_SETUP
    listen = _listen(config)
    if listen is None:
        return EXIT_RETRY

    backend = sam_worker_backend(
        model_dir=config.model_dir, idle_timeout=config.model_idle_timeout
    )
    app = create_app(
        backend=backend, out_dir=config.out_dir, https_url=listen.https_url
    )
    server_configs = [
        uvicorn.Config(
            app, host=host, port=config.port, log_config=None, access_log=False
        )
        for host in listen.bind_hosts
    ]
    # Exits if the port is in use. The app's startup deletes unfinished videos in
    # out_dir, which may belong to the instance using the port.
    sockets = [server_config.bind_socket() for server_config in server_configs]
    url = listen.https_url or listen.url
    log.info("manikin %s: open %s on your phone", __version__, url)
    log.info("Saving poses and animations to %s", config.out_dir)
    with contextlib.suppress(KeyboardInterrupt):  # uvicorn re-raises Ctrl-C.
        uvicorn.Server(server_configs[0]).run(sockets=sockets)
    return 0


def url(args: argparse.Namespace) -> int:
    import segno

    config = _config(args)
    if config is None:
        return EXIT_CONFIG
    listen = _listen(config)
    if listen is None:
        return EXIT_RETRY
    link = listen.https_url or listen.url
    print(link)
    segno.make(link).terminal(compact=True)
    return 0


def blender_script(args: argparse.Namespace) -> int:
    target: Path = args.path
    if target.is_dir():
        target = target / BLENDER_SCRIPT
    source = files("manikin") / "blender" / BLENDER_SCRIPT
    target.write_text(source.read_text())
    print(f"Wrote {target}")
    print(
        "Install it in Blender: Edit > Preferences > Add-ons > Install from Disk, "
        "then use File > Import > manikin pose (.json) or manikin animation (.json)."
    )
    return 0


def _config(args: argparse.Namespace) -> Config | None:
    overrides = {
        key: getattr(args, key, None)
        for key in ("host", "port", "out_dir", "model_dir")
    }
    config = load_config(args.config, overrides)
    if isinstance(config, ConfigError):
        print(config.message, file=sys.stderr)
        return None
    return config


def _listen(config: Config) -> Listen | None:
    listen = resolve_listen(config)
    if isinstance(listen, TailnetError):
        print(listen.message, file=sys.stderr)
        return None
    return listen


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="manikin",
        description=(
            "Capture poses and animations from phone photos and videos for "
            "Blender Rigify rigs."
        ),
        allow_abbrev=False,
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="show debug log messages"
    )
    parser.add_argument(
        "--config",
        type=Path,
        help=f"TOML config file (default: {default_config_path()}, if it exists)",
    )
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

    def listen_options(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--host", help="address to listen on (default: this machine's tailnet IP)"
        )
        command.add_argument("--port", type=int, help="port to listen on")

    serve_cmd = commands.add_parser(
        "serve", help="run the app for your phone", allow_abbrev=False
    )
    listen_options(serve_cmd)
    serve_cmd.add_argument(
        "--out-dir", type=Path, help="directory for accepted poses and animations"
    )
    serve_cmd.add_argument(
        "--model-dir", type=Path, help="directory with SAM 3D Body weights"
    )
    serve_cmd.set_defaults(command=serve)

    url_cmd = commands.add_parser(
        "url", help="print the phone URL and a QR code", allow_abbrev=False
    )
    listen_options(url_cmd)
    url_cmd.set_defaults(command=url)

    script_cmd = commands.add_parser(
        "blender-script",
        help=f"write the Blender add-on ({BLENDER_SCRIPT})",
        allow_abbrev=False,
    )
    script_cmd.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=Path(BLENDER_SCRIPT),
        help=f"file or directory to write (default: ./{BLENDER_SCRIPT})",
    )
    script_cmd.set_defaults(command=blender_script)

    return parser


if __name__ == "__main__":
    main()
