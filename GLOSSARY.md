# manikin

Turns a phone photo of a person into a still pose, or a phone video into an
animation, that can be applied to a Blender Rigify character.

## Language

**Pose**:
The static body configuration of one person, estimated from one photo or one frame of a **Clip**. It does not depend on the estimation backend.
_Avoid_: frame, landmarks

**Clip**:
A video of one person that an **Animation** is estimated from.
_Avoid_: movie

**Two-camera recording**:
The same movement filmed by two devices at once, giving a **Main clip** and a **Side clip**.
_Avoid_: stereo, multi-camera

**Main clip**:
The **Clip** from the camera that controls a two-camera recording. It supplies the **Preview** and the bones' twist.
_Avoid_: primary, first camera

**Side clip**:
The **Clip** from the second camera, which the code calls the side camera. It only corrects the **Main clip**'s **Poses**.
_Avoid_: secondary, reference video

**Animation**:
The **Poses** estimated from a **Clip**, each at its time in the clip.
_Avoid_: clip, sequence, mocap

**Smoothing**:
A way to steady an **Animation**'s distance from the camera, such as holding feet still during each **Plant**. The motion from every smoothing is saved, including the raw one, with the chosen one marked.
_Avoid_: filter, stabilization

**Plant**:
A stretch of an **Animation** during which one foot stays in place on the ground.
_Avoid_: contact, foot lock, step

**Backend**:
The pose estimation model that turns a photo, or a frame of a **Clip**, into a pose.
_Avoid_: estimator, detector, model (when meaning the whole backend)

**Preview**:
The view of a **Pose** or **Animation** shown on the phone, so the user can choose Accept or Retake.

**Accept**:
The user's confirmation that a previewed **Pose** or **Animation** is correct, which saves it.

**Retake**:
The user's rejection of a previewed **Pose** or **Animation**. It discards it and asks for a new photo or **Clip**.

**Saved pose**:
What Accept writes: the original photo, the pose file, and an overlay image, kept together under one name.
_Avoid_: export, capture, take

**Saved animation**:
What Accept writes for an **Animation**: the trimmed **Clip** or clips and the animation file, kept together under one name.
_Avoid_: export, capture, take

**Character space**:
The axes of a character at rest: +X is its left, -Y is forward, +Z is up. Poses are expressed in it.
_Avoid_: world space, camera space

**Target rig**:
The Rigify-generated armature of a character that a saved pose is applied to.
_Avoid_: skeleton, armature, metarig
