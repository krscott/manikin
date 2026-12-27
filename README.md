# manikin

Capture a pose from a phone photo, or an animation from a phone video, and
apply it to a Blender
[Rigify](https://docs.blender.org/manual/en/latest/addons/rigging/rigify/index.html)
character.

manikin runs on a machine with an NVIDIA GPU and serves a small web page over
[Tailscale](https://tailscale.com). On your phone, take a photo or video of one
person, check the estimated skeleton, and accept it. manikin saves a `pose.json`
or `animation.json`. A bundled Blender add-on then poses or animates any Rigify
rig to match.

Pose estimation uses Meta's
[SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) (ViT-H checkpoint)
locally on the GPU. See [Licensing](#licensing).

## Requirements

- x86_64 Linux with Nix and an NVIDIA GPU (about 4 GB of free VRAM while a
  photo or video is processed).
- The `cache.nixos-cuda.org` binary cache. Without it, Nix compiles CUDA PyTorch
  locally, which takes hours.
- Tailscale on the GPU machine and the phone.
- Blender 4.2 or newer with Rigify enabled.

## Model weights

The SAM 3D Body checkpoints are gated. Request access at
<https://huggingface.co/facebook/sam-3d-body-vith>. Once approved, download the
pinned revision with a Hugging Face read token:

```sh
read -rs HF_TOKEN && export HF_TOKEN  # Paste the token; it stays out of history.
nix shell nixpkgs#python3Packages.huggingface-hub -c \
  hf download facebook/sam-3d-body-vith \
  --revision f7f4ba4f67739e297f291639afb7c59041745367 \
  --local-dir ~/.local/share/manikin/models/sam-3d-body-vith
unset HF_TOKEN
```

The download is about 2.4 GB and is not needed again. manikin does not store
the token. If the weights are missing, `manikin serve` prints this command and
exits.

## Usage

```sh
nix run github:krscott/manikin -- serve
```

manikin listens on this machine's tailnet IPv4 address and logs the URL to open
on your phone, such as `http://myhost.example.ts.net:8471/`. `manikin url` prints
the URL with a QR code. The firewall must allow the port on the Tailscale
interface (`tailscale0` by default); the [NixOS module](#nixos-module) can
open it.

On the phone, for a still pose:

1. Tap **Take photo** (or **Choose photo**). Frame one person head to toe.
2. Check the preview: the skeleton drawn over the photo, and an orbitable 3D
   view. Warnings list joints that fall outside the photo.
3. Tap **Accept**, optionally with a name, or **Retake**.

For an animation:

1. Tap **Record video** (or **Choose video**). Keep the phone still, such as on
   a tripod, and frame one person head to toe throughout.
2. Choose up to 60 seconds with **Set start** and **Set end**, then tap
   **Animate**. The whole video is uploaded (up to 2 GB), so a long video takes
   a while over a slow connection.
3. manikin trims the video and estimates every frame, up to 30 per second
   (about 0.15 s per frame on an RTX 4080 SUPER). This continues if the page is
   closed or you tap **Back** to take photos meanwhile; the start page then
   offers to view it. A finished video waits 24 hours for Accept or Retake,
   and restarting manikin discards it.
4. Check the preview: step through the frames with the slider or **Play**, in
   the video or the 3D view. **Smooth distance** steadies movement toward and
   away from the phone, which is the hardest to estimate; compare its choices in
   the 3D view. **Hold feet** (the default) also keeps feet still while they are
   planted, which a white dot marks in the video. If dots appear on moving feet,
   choose **Smooth**. Then **Accept** or **Retake** the whole animation.

### Two cameras

A second device filming from the side fixes most of the error in movement toward
and away from the camera, for both the body and the limbs. Use any two
devices with a camera and a current browser, such as a laptop and a phone; only
Firefox has been tested. Browsers only allow camera access over HTTPS, so first
set up [HTTPS](#https).

1. Open manikin's HTTPS address on both devices. Tap **Main camera** on one and
   **Second camera** on the other, and allow camera access.
2. Place them about 90° apart around the subject, both still and roughly level.
   Each device shows both views until recording starts; check that one person is
   in both, head to toe.
3. Tap **Record** on the main camera, which starts both after 3 seconds, and
   **Stop** when done. Recordings stop by themselves after 3 minutes. Keep both
   pages open while the videos are sent.
4. Trim on the main camera, which applies to both videos, then tap **Animate**.
   If the second video doesn't arrive, tap **Don't wait** to go on without it.

manikin works out where the second camera was from the subject's body, so nothing
needs calibrating. The preview shows the main camera's video. If the two views
can't be matched, a warning says why and the animation uses the main camera only.
Another warning says if the second camera missed much of the movement.
Estimating takes twice as long as for one video.

### GPU memory

The model loads with the first photo or video (several seconds) and unloads
after `model_idle_timeout` seconds without use. It runs in a separate process,
so manikin uses no GPU memory before the first photo or after unloading. manikin
handles one video at a time; photos still work while a video is processed.

### Applying a pose in Blender

1. Write the add-on with `manikin blender-script`, then install
   `manikin_rigify.py` in Blender via Edit > Preferences > Add-ons > Install
   from Disk.
2. Select a Rigify-generated rig (not the metarig).
3. Use File > Import > manikin pose (.json) and pick a saved `pose.json`.
   Enable **Insert keyframe** to key the pose on the current frame.

The add-on switches the arms and legs to FK and rotates the FK controls, torso,
neck, and head. The rig keeps its own proportions, rest pose, and bone roll. It
keeps the character facing the forward direction of its `root` control and
does not move it, so adjust height and foot contact by hand. Reinstall the
add-on after upgrading manikin; it refuses `pose.json` and `animation.json`
versions it does not know.

To apply an animation, use File > Import > manikin animation (.json) and pick a
saved `animation.json`. The clip starts on the current frame and keeps its
original speed at any scene frame rate, extending the scene's end frame if
needed. Frames where no person was found get no key:

- **Key every N frames** (default 4): how many scene frames apart to key.
  Blender interpolates between keys. Importing again at the same frame and
  frame rate replaces the earlier import's keys, so you can change the density
  without capturing the video again.
- **Root motion** (default on): move the `torso` control so the hips move as
  the subject's did, scaled from the subject's leg length to the rig's. It
  moves relative to the rig's `root` control, so place the character with
  `root`. When off, the character stays in place: the import still removes
  the torso's location keys in its span, but adds none. The character turns
  as the subject turned either way.
- **Smooth distance** (default **As saved**): how to steady root motion toward and
  away from the camera. The selected file's choices are listed, including the raw
  movement (**Off**), so you can import again with another one.

For blocking, select the keys and set their interpolation to Constant
(<kbd>T</kbd> in the Dope Sheet) to see the poses as held keys.

The saved `clip.mp4` can be loaded as a reference, such as a camera background,
starting on the same frame. A reference clip plays one video frame per scene
frame, so set the scene's frame rate to the animation's `fps` to keep it in
step with the keys; the importer warns when they differ.

## Configuration

Settings come from a TOML file, then command-line flags. Without `--config`,
manikin reads `$XDG_CONFIG_HOME/manikin/config.toml` (usually
`~/.config/manikin/config.toml`) if it exists. Unknown keys are errors.

| Key | Default | Meaning |
|-----|---------|---------|
| `out_dir` | `~/manikin/poses` | Where accepted poses and animations are saved |
| `host` | tailnet IPv4 | Address to listen on and use in the URL |
| `port` | `8471` | Port to listen on |
| `https_port` | none | Port where `tailscale serve` offers manikin over [HTTPS](#https) |
| `model_dir` | `$XDG_DATA_HOME/manikin/models/sam-3d-body-vith` | SAM 3D Body weights |
| `model_idle_timeout` | `600` | Seconds without photos or videos before unloading the model |

```toml
out_dir = "~/blender/poses"
model_idle_timeout = 300
```

### HTTPS

Recording with [two cameras](#two-cameras) needs HTTPS, which `tailscale serve`
provides. The tailnet must have MagicDNS and
[HTTPS certificates](https://tailscale.com/kb/1153/enabling-https) enabled, and
its access policy must let your devices reach the port. Certificates put this
machine's name in public logs.

1. Set `https_port`, such as `https_port = 8449`. manikin then also listens on
   `127.0.0.1`, and prints the HTTPS address.
2. Forward that port to manikin's `port`. The [NixOS module](#nixos-module) does
   this by itself. Elsewhere, run this once:

   ```sh
   sudo tailscale serve --bg --https=8449 http://127.0.0.1:8471
   ```

## NixOS module

```nix
{
  inputs.manikin.url = "github:krscott/manikin";

  outputs = { nixpkgs, manikin, ... }: {
    nixosConfigurations.myhost = nixpkgs.lib.nixosSystem {
      modules = [
        manikin.nixosModules.default
        {
          services.manikin = {
            enable = true;
            user = "alice";
            openFirewall = true; # Opens the port on the Tailscale interface only.
            settings.out_dir = "/home/alice/blender/poses";
            settings.https_port = 8449; # Optional, for two cameras.
          };
        }
      ];
    };
  };
}
```

The service runs as `user`, so saved poses and model weights default to that
user's home directory, where a Flatpak Blender can read them. It uses manikin's
own package, built against manikin's locked nixpkgs, so CUDA PyTorch still comes
from the binary cache. `settings` accepts the [configuration](#configuration)
keys. The module writes them to `/etc/manikin/config.toml` and adds `manikin`
to the system `PATH`, so `manikin --config /etc/manikin/config.toml url` prints
the service's URL and QR code. The service exits without restarting on bad
settings or missing model weights; check `journalctl -u manikin`.

## Saved poses and animations

Each accepted pose is a directory `<out_dir>/<YYYYMMDD-HHMMSS>[-<name>]/`:

- `photo.jpg` (or `.png`, `.webp`): the photo as uploaded.
- `pose.json`: the pose.
- `overlay.png`: the photo with the estimated skeleton.

Each accepted animation is a directory with the same naming:

- `clip.mp4`: the trimmed video, upright, at most 1920 pixels on its longer
  side and 30 frames per second.
- `side.mp4`, with two cameras: the part of the same span that the second
  camera recorded.
- `animation.json`: the clip's `fps`, and one entry in `frames` per frame of
  `clip.mp4`: a pose, or `null` where no person was found.

`pose.json` uses character space: the axes of a Blender character at rest,
facing -Y with +Z up and +X on the subject's left. The subject's left maps to
Rigify's `.L` bones. Each entry under `bones` has:

- `direction`: the unit vector the bone points along.
- `reference`: where the bone's `reference_axis` (`forward`, the body's -Y, or
  `up`, +Z) points after posing, made perpendicular to `direction`. It fixes the
  bone's twist.

The subject's yaw relative to the camera is removed; lean is kept, assuming the
phone was held roughly level. `version` changes whenever the format changes
incompatibly.

An animation's poses use the same `bones`, but keep the subject's turns relative
to the first pose, which faces -Y. Each pose's `roots` hold the root motion from
each smoothing, in meters in the same axes. A root is how far the midpoint of
the hip joints is from standing: X and Y from where it was in the first pose,
and Z from the subject's standing hip height above the ground. A clip that
starts crouched therefore stays on the ground. manikin finds the ground from the
lowest foot points over the clip. `leg_length` is the subject's hip-to-ankle
length in meters, for scaling `roots` to a rig. All of this assumes the camera
did not move.

`smoothing` names the smoothing chosen in the preview, and `smoothings` has the
label and description of each one. `off` is the raw estimate. The others change
only the hips' distance from the camera. With two cameras, all of them and the
bones include the second camera's correction.

## Limitations

- One person per photo or video. With several people, the result is unpredictable.
  With two cameras, a second person in view of either can make the body jump or
  misplace it without a warning.
- A person who is small, partly hidden, or mostly outside the picture may not be
  found, especially in the first frame of a video. Frames where no person is
  found are gaps in the animation.
- The whole body should be in the photo; joints outside it are guesses.
- Rigify's spine gives two adjacent segments the same twist source, so spine
  twist can be off by a few degrees.
- Fingers and facial expression are not captured.
- Animations are estimated frame by frame, so the joints jitter slightly;
  keying every few frames hides most of it. Movement toward or away from the
  camera is the least accurate part of root motion, because it is inferred from
  the subject's apparent size. **Smooth distance** steadies it, but softens
  quick steps, and planted feet still slide a little, most during pivots.
  [Two cameras](#two-cameras) measure it instead.
- Without `https_port`, the page is plain HTTP on the tailnet. Browsers mark it
  "Not secure", which does not affect the native camera.

## Licensing

manikin is licensed under the GNU Affero General Public License v3.0 or later;
see `LICENSE`. Because the SAM License is not a free software license,
`SAM-EXCEPTION` permits conveying manikin combined with SAM 3D Body's code
and checkpoints. Contributions are accepted under these same terms, including
that permission. Third-party parts keep their own licenses:

- SAM 3D Body code and checkpoints: [SAM License](https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE).
  It allows commercial use and places no restrictions on outputs, but research
  publications must acknowledge SAM. It forbids activities subject to ITAR and
  end uses prohibited by trade controls, such as military, nuclear, espionage,
  or gun and illegal-weapon uses. Read it before use. Meta may change it.
  Include the copy of the SAM License that came with any SAM code or
  checkpoints, or derivatives of them, that you redistribute.
- The Momentum Human Rig (MHR) model in the checkpoint: Apache 2.0.
- three.js, vendored in `manikin/static/vendor/three`: MIT.
- FFmpeg, run as a separate program to trim videos: LGPL and GPL.
- `tests/data/kungfu.jpg`: CC0, and `tests/data/kettlebell.mp4`: CC BY-SA 4.0;
  see `tests/data/README.md`.

See `docs/adr/` for why manikin uses SAM 3D Body and its own pose format.

## Development

```sh
nix develop
just check          # mypy, pyright, unit tests
just format
```

To run a development build beside a running service, give it its own port and
folder. Starting manikin deletes unfinished videos in its `out_dir`, including
another instance's:

```sh
python -m manikin serve --port 8472 --out-dir /tmp/manikin-dev
```

Nix supplies all dependencies. sam-3d-body is packaged only in `nix/`, so manual
setup without Nix is not supported. On first use, the shell creates a separate
`.venv` for the checkout and installs only the local project in editable mode,
without resolving or downloading Python packages.

Declare Python dependencies in `pyproject.toml` and the corresponding Nix
packages in `default.nix` (runtime) or `flake.nix` (development tools). Exit and
re-enter `nix develop` after changing Nix dependencies. To refresh package
metadata or script entry points in an existing virtual environment, run:

```sh
python -m pip install --no-deps --no-build-isolation -e .
```

### Manual tests

These need hardware or large downloads, so CI and `nix flake check` skip them:

- `just test-gpu`: runs SAM 3D Body on `tests/data/kungfu.jpg` and
  `tests/data/kettlebell.mp4`, and compares the results with
  `tests/data/kungfu.pose.json` and `tests/data/kettlebell.animation.json`.
  Needs the model weights.
  `just regenerate-pose-fixture` rewrites the fixtures after an intended change.
- `just test-blender`: generates a rig from Rigify's human metarig in headless
  Blender (from the locked nixpkgs), applies the fixture through the add-on's
  import operator, and checks every bone's direction and twist.

### Updating flake inputs

```sh
nix flake update
just check-cuda-cache
```

`check-cuda-cache` checks that the locked CUDA PyTorch builds are on
`cache.nixos-cuda.org`. If any are missing, keep the previous `flake.lock`.

## Python compatibility

The minimum Python version is 3.13, the oldest with CUDA PyTorch on
`cache.nixos-cuda.org` in the locked nixpkgs.

Black's target controls the syntax it writes; it does not check compatibility.
Mypy and pyright target the minimum version to check standard-library use.
Pyright also checks syntax compatibility, including syntax mypy can miss.

`nix build` runs unit tests on nixpkgs' default Python, and `checks.python-minimum`
runs them on the minimum version. That catches runtime differences, such as eager
annotation evaluation, that type checking alone does not detect.

Runtime dependency floors match the minor versions tested by the locked nixpkgs.
Keep mypy unpinned in the dev extras to match Nix's version.

## Nix command isolation

The command built by `nix build` runs Python in [isolated mode (`-I`)](https://docs.python.org/3/using/cmdline.html#cmdoption-I).
It uses the packaged dependencies and ignores inherited `PYTHONPATH`,
`PYTHONHOME`, user site-packages, and the script directory for imports. Python
leaves the environment variables available to application code and subprocesses.

Development shells, editable installs, and library imports use the active Python
environment. For plugins deliberately loaded through `PYTHONPATH`, remove the
`postInstall` block that adds `-I` in `default.nix` and adapt
`tests/test_nix_cli.py` to the intended plugin behavior.

`nix flake check` tests the installed command with conflicting Python settings
through `checks.nix-cli`. To run those tests directly after `nix build`:

```sh
nix develop -c env MANIKIN_NIX_EXECUTABLE="$PWD/result/bin/manikin" python -m pytest tests/test_nix_cli.py
```
