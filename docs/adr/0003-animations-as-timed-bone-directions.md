# Animations as timed bone directions, with root motion from a static camera

An animation is saved as `animation.json`: the same character-space bone
directions and twist references as `pose.json`, one entry per video frame, plus
the root's translation. The subject's turns are kept in the bone directions.
The Blender add-on keys these on the rig's FK controls and `torso`, as it does
for a single pose.

BVH is the usual format for motion capture, but the reasons ADR 0002 rejected it
for a pose apply equally to each frame of an animation: Blender cannot retarget
it to Rigify without a matching rest pose, a bone map, and a third-party
retargeter.

A still pose drops the subject's yaw and position because they are incidental to
the photo. In an animation they are the motion, so an animation keeps them: the
character starts where the rig's `root` control places and faces it, then turns
and moves as the subject did. This assumes a static, level camera. Translation
comes from the model's camera-relative body position and is scaled to the rig by
leg length; motion toward or away from the camera is the least accurate, because
it is inferred from apparent size. Height is measured from the ground, found
from the lowest foot points over the clip, rather than from the first frame, so
a clip that starts crouched does not leave the character floating.

Every frame is estimated, and the add-on chooses how densely to key it at
import. Estimation is fast enough (about 0.15 s per frame on an RTX 4080 SUPER),
and choosing the density in Blender, where the motion is seen, avoids
recapturing.

The distance from the camera is noisy enough to shake the whole body, so it is
smoothed. The file holds the root motion from every smoothing, including the raw
one, and marks the one chosen in the preview. It can be changed at import, again
without recapturing. Only distance is smoothed: smoothing the joints would
soften fast moves.

Distance also drifts slowly, so feet slide toward and away from the camera. A
planted foot stays still in the video whatever its estimated distance, so plants
can be found mostly without trusting distance and then used to correct it. By
default, the hips' smoothed distances are corrected so that each plant stays
near its own average position. Leg poses are kept as estimated, so a little
sliding remains.

## Considered options

- BVH: rejected as above.
- One `pose.json` per sampled frame: spreads the timing across files and needs a
  folder importer anyway.
- Sampling frames on the phone at capture time: faster, but fixes key density
  before the result can be seen.
- Saving only the chosen root motion: a poor choice on the phone could not be
  undone.
- Saving the raw root motion for the add-on to smooth: the add-on can't import
  manikin, so it would need a copy of every smoothing, and finding plants needs
  image positions that the file doesn't hold.
- Holding feet exactly with leg IK: it changes the estimated leg poses, and a foot
  wrongly taken as planted would bend the leg.
