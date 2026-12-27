# A second camera, located from the subject's body

One camera infers depth from apparent size and from what a pose looks like. In
testing, planted feet drifted 16-22 cm toward and away from the camera, and still
8-11 cm with **Hold feet**, which corrects only the hips and only during plants. A
second camera about 90° around the subject sees that direction directly and
brought the drift to about 3 cm.

The side camera is found from the body both cameras see, without a calibration
board or fixed positions. Each view's estimated body gives a starting point, and
a least-squares fit then makes the lines of sight to the joints meet. Leg length
and a typical lens set the scale, so distance from the camera is accurate to only
about 5%, but movement is much more accurate.

Both the hips and the limbs are corrected. Correcting only the hips left 10-15 cm
of drift, because a single view also misjudges which way the legs point in depth.
Bones keep their twist from the main camera, since joint positions don't show it.
Where the views disagree about a joint, the main camera's pose counts more. Where
the side camera can't correct a frame at all, the correction is interpolated from
its neighbors so that the body doesn't jump.

The result is an ordinary animation: `animation.json` and the Blender add-on don't
know about the second camera. If the views can't be matched, the animation uses
the main camera alone and the preview says why, rather than losing the take.

Both devices record in manikin's page, started by the main camera. That keeps
them within a fraction of a second, which matching the movement in both views
then refines, and lets one trim apply to both. Browsers require HTTPS for camera
access, so two cameras need `tailscale serve`.

## Considered options

- Uploading two files from camera apps: better picture control, but needs two
  trims and a search for the time offset, and moving files between devices.
- A calibration board: more accurate scale, but a setup step before every take.
- More than two cameras: little gain over two for one person, and much harder to
  set up and match.
- Averaging the two views' poses: each view is wrong along its own line of sight,
  so averaging halves the error instead of removing it.
