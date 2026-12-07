# JABS Viewer

`jabs-viewer` is a standalone player for checking pose estimation output. It plays a
video with its pose, segmentation, bounding boxes and arena landmarks drawn on top, or plays a pose
file on its own when there is no video. It uses the same video player as the main JABS application
but does not need a JABS project: open a file and watch.

## Launching the Viewer

```bash
jabs-viewer [file]
```

- `file`: Optional. A video file (`.mp4` or `.avi`) or a JABS pose file (`.h5`) to
  open on startup. Files ending in `.h5` are opened as pose files; anything else is
  opened as a video.

Without an argument the viewer starts empty. Open a file from the **File** menu or the
toolbar.

## Opening a Video

Use **File→Open Video...** (or the **Open Video** toolbar button). If a JABS pose file
is in the same directory as the video, it is opened as well and drawn over the video.
Two names are recognized: `<video name>_pose.h5` (the unified pose file) and the legacy
`<video name>_pose_est_v<N>.h5` (versions 2 to 8). When both are present the unified
file is used; among legacy files the highest version is used.

A legacy file is converted to the unified format when it is opened, so the first open
of a large legacy file can take a moment. The original file is not changed: the
converted copy is kept in a per-user cache and reused until the legacy file changes.

A video with no pose file beside it plays without overlays, and the status bar
reports that no pose file was found. If the pose file exists but cannot be opened,
or has a different number of frames than the video, the viewer says so and plays the
video without overlays.

## Opening a Pose File Without Video

Use **File→Open Pose File...** (or the **Open Pose File** toolbar button) to play a
pose file on its own. The pose is drawn over a solid dark gray background at the
frame rate recorded in the pose file, or 30 fps when it records none (legacy pose
files never do).

### Frame Size

Pose files do not record the size of the video they were produced from, so the
viewer estimates it from the pose coordinates: it takes the largest x and y of the
animals' keypoints and the arena landmarks (such as the arena corners), and rounds
each up to the next multiple of 100 pixels. For pose files that include arena corners
(version 5 and newer legacy files, and unified files with corners) this normally matches the original video, e.g. 800 x 800.
Older files without corners can come out smaller than the original video, since the
estimate only covers where the animals went. The status bar shows the frame size in
use and whether it was estimated or set by you.

To correct the frame size, use **View→Set Frame Size...**. The dialog starts at the
current size and shows the estimate for reference; **Use Estimate** restores it.
Applying a new size keeps the current frame position. This option is only available
while a pose file is open without a video; a video's frames are always the video's
own size.

## Overlays

All animals are drawn the same way. There is no selected animal in the viewer.

- **Overlay Pose** (`P`): Show or hide the pose keypoints and skeleton for every
  animal.
- **Overlay Segmentation** (`S`): Show or hide the segmentation contours. This is
  only available when the pose file contains segmentation data (for legacy files,
  version 6 or newer and generated with segmentation, which is optional).
- **Overlay Bounding Boxes** (`B`): Show or hide each animal's bounding box, labeled
  with its identity. This is only available when the pose file contains bounding
  boxes (for legacy files, version 8 or newer and generated with bounding boxes, which
  is optional).
- **Overlay Landmarks** (`L`): Show or hide the arena landmarks (static objects): the
  arena corners, the lixit and the food hopper. This is only available when the pose
  file records at least one of them (for legacy files, version 5 or newer); each is
  drawn only if the pose file records it.

All are on by default and can be toggled from the **View** menu or the toolbar.
They are unavailable when no pose file is open.

### Dynamic Objects

**View→Dynamic Objects** lists the dynamic objects the pose file records, such as
**Fecal Boli** (for legacy files, version 7 or newer and generated with the fecal
boli step, which is optional). Check an object to circle each one on the video. The
menu is unavailable when the pose file records no dynamic objects.

Dynamic objects are not detected on every frame, only on sampled frames (for fecal
boli, every 1,800th frame by default, which is once a minute at 30 fps). Each frame
shows the objects found at the most recent sample at or before it, so nothing is
drawn before the first sample, and an object that appears between samples is not
drawn until the next one. A video shorter than the sampling interval has no samples,
and its entry is listed as unavailable.

Dynamic objects are off by default, have no toolbar button, and stay switched on for
the next file you open that records them. They are not drawn in exports.

## Exporting

### Export Frame

**File→Export Frame...** (Ctrl+E / ⌘E) saves the current frame as a PNG image at the
video's native resolution. With a video open, the frame is saved without overlays,
and the **Also save a copy with the displayed overlays** checkbox saves a second
image, named `<name>-overlay.png`, with the overlays currently switched on in the
**View** menu. With a pose file open without a video, only the frame with the
overlays is saved, since the background alone is not worth a file. If the video is
playing it is paused first.

### Export Video with Overlays

**File→Export Video with Overlays...** writes an MP4 copy of the video with the
overlays drawn on every frame. A dialog first asks which overlays to include (pose,
segmentation, bounding boxes and landmarks), starting from those currently shown; overlays the
pose file does not have are disabled, with the reason as a tooltip. You then choose
where to save the file. The export runs in the background with a progress dialog
and can be cancelled, which removes the partial file.

With a pose file open without a video, the pose is drawn over the same dark gray
background, at the frame size in use, at the pose file's frame rate (30 fps when it
records none). Exporting a video needs a pose
file; it is unavailable for a video with no pose.

## Video Controls

The player has the same controls as the main JABS window: play/pause button,
position slider, previous/next frame buttons, and the controls that appear when the
mouse is over the video (playback speed, cropping, brightness, and contrast). You can
zoom directly from the full frame or a crop using the mouse scroll wheel, two-finger
trackpad scroll, or trackpad pinch, and click and drag to pan the field of view; both
zoom and pan work live while the video is playing. Auto-Follow Active Animal is not
shown in the standalone viewer because no project identity selection is loaded.

### Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| `Space` | Play / pause |
| `←` / `→` | Previous / next frame |
| `P` | Toggle pose overlay |
| `S` | Toggle segmentation overlay |
| `B` | Toggle bounding box overlay |
| `L` | Toggle landmark overlay |
| Ctrl+O / ⌘O | Open video |
| Ctrl+E / ⌘E | Export frame |
