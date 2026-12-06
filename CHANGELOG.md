# Changelog

## Unreleased — steadier, lighter tracking

- **Head lock:** tracking now smooths the visible centre of the rigid head and compensates translation when rotation is
  filtered, so the model no longer slides off the face during ordinary turns.
- **Jitter rejection:** isolated position, depth and rotation impulses are down-weighted before the existing motion
  smoother. It is a small linear-time browser calculation—no new model, GPU use or dependency.
- **Expressions:** confidence-weighted temporal filtering calms small/profile-face readings and isolated blendshape
  spikes while keeping one-frame blinks. The default expression pass uses MediaPipe's one-face temporal mode, which is
  both steadier and lighter; set `FACERIG3D_EXPRESSION_FACES=2` (up to 4) before starting ComfyUI for multi-face clips.
- **Low-resource path:** the Track source menu now calls out **Built-in (lightest)**: one MediaPipe pass, with no
  DWPose / OpenPose / ViTPose node required.

## v1.0.0 — Head swap (first public release)

- **Heads:** two ready-made, fully rigged heads (Woman and Man) with 23 expressions, built from public-domain data.
- **Line up:** Auto line-up from the face points; face maps for any model (with a check that rejects impossible maps).
- **Track:** "best of all" face points (MediaPipe on the frame, zoomed, mirrored, turned, plus your pose node), MediaPipe
  angle correction for bows and turns, gaps bridged by following the skin, reframes handled, hands over the face,
  several people; anchors, marks, hidden stretches; Turn / Move / Depth smooth and Keep distance.
- **Animate:** layers and keyframes; graph editor for the head's six curves (smooth, remove spikes, hold still,
  back to tracked, sculpt, zoom / pan).
- **Face:** expressions read from the video, neutral frame, fixes with keys, simple buttons and a face board.
- **Render:** head over video, head mask, depth, normal, face points, prompts; MiniMax H3 kit and workflow.
- **Shots:** each video keeps its own work; Reset shot ▾ (this shot / everything), undoable.

## Coming next

- **Face morph:** make a character from photos, or give your own 3D head model (Tripo, Trellis, scans, sculpts) a face rig.
