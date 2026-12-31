# Labeling

This section describes how a user can add or remove labels. Labels are always applied to the subject mouse and the current subject can be changed at any time. A common way to approach labeling is to scan through the video for the behavior of interest, and then when the behavior is observed select the mouse that is showing the behavior. Scan to the start of the behavior, and begin selecting frames. Scan to the end of the behavior to select all of the frames that belong to the bout, and click the label button.

## Selecting Frames

When "Select Mode" is activated, JABS begins a new selection starting at that frame. The current selection is from the selection start frame through the current frame. Applying a label, or removing labels from the selection clears the current selection and leaves "Select Mode".

The current selection range is shown on the "Manual Labels" display:

<img src="imgs/selecting_frames.png" alt="Selecting Frames" width=900 />

Clicking the "Select Frames" button again or pressing the Escape key will deselect the frames and leave select mode without making a change to the labels.

## Applying Labels

The label **Behavior** button will mark the selected interval of frames as showing the current behavior. The label **Not Behavior** button will mark all the frames in the selected interval as not showing the behavior. The **New Timeline Annotation** button (shortcut `#`) opens the Timeline Annotation Editor dialog for the selected interval, or for the current single frame when no frame range is selected. Finally, the "Clear Labels" button will remove all labels from the currently selected frames.

## Timeline Annotations

Timeline annotations mark frame intervals that are not tied to a behavior label. They are never used for training and can apply to the entire video or to a specific animal (via an identity). Each annotation includes a short tag, an optional description (which can include inline `#hashtags`), and a display color. Press `#` or click **New Timeline Annotation** anytime a video is loaded to annotate the current frame (or the active frame selection); both the Tag field and `#hashtag` tokens in the Description field autocomplete from tags already used in the project.

Animal-specific annotations appear as colored marks along the top edge of that animal's manual label track (with 1-second ticks along the bottom edge), and whole-video annotations appear in a compact strip above the frame ruler that stays visible even in Predictions-only view. Clicking any mark on the timeline or tag overlay on the video opens the **Annotation Details** dialog, where you can edit or delete the annotation or click any `#hashtag` link to search for matching annotations across the project.

### Where They're Stored

Each video's annotations are saved with its labels: to `jabs/annotations/<video_name>.json` in a label format 1 project, and to `jabs/labels/<video_name>.jsonl` in label format 2 (see [Who Made Each Label](#who-made-each-label)).

Example annotation file (other top-level fields omitted for clarity):

```json
{
  "annotations": [
    {
      "start": 100,
      "end": 200,
      "tag": "identity",
      "identity": 0,
      "color": "#ff0000",
      "description": "identity is wrong"
    },
    {
      "start": 150,
      "end": 250,
      "tag": "obstructed",
      "identity": null,
      "color": "#0000ff",
      "description": "view is obstructed"
    }
  ]
}
```

### Fields

- start (int): first frame index (inclusive).
- end (int): last frame index (inclusive).
- tag (str): short label for quick identification (see Tag rules).
- identity (int | null): optional animal identity; if omitted or null, the annotation applies to the whole video.
- color (str): display color, e.g. `#RRGGBB` or an SVG color name.
- description (str, optional): free-text notes.

### Tag Rules

- Characters: letters, digits, underscores `_`, and hyphens `-`; **no whitespace**.
- Length: 1–32 characters.
- Matching/filtering is case-insensitive; display preserves your original casing.

### How They're Displayed

- Tag Overlay: the tag appears as a badge in the video.
- If identity is set, the tag follows that animal.
- If the pose file includes external identity mapping, the JABS identity is converted to the external ID for display.
- If pose is missing, the tag snaps to the upper-left corner and is prefixed with the identity (e.g., 1234: tag).
- Clicking a tag opens details.

## Identity Gaps

Identities can have gaps if the mouse becomes obstructed or the pose estimation failed for those frames. In the manual label visualization, these gaps are indicated with a pattern fill instead of the solid gray/orange/blue colors. In the predicted class visualization, the gaps are colored white (meaning no prediction exists for these frames).

<img src="imgs/identity_gaps.png" alt="Identity Gaps" width=900 />

Labels can be saved on frames where the identity is missing; however, these labels are excluded from classifier training. In the label timeline, labels applied to identity gaps are displayed with partial transparency, allowing the gap pattern fill to remain visible.

<img src="imgs/identity_gaps_with_label.png" alt="Identity Gaps with Labels" />

> **Note:** Gaps are excluded from classifier training but are still displayed in timelines. Labels applied in gap regions use partial transparency and won't bias the classifier.

## Who Made Each Label

A project in **label format 2** records who set every labeled frame: the person accountable for it and, when an AI assistant set the frames on that person's behalf, the assistant. Labels you make in JABS are attributed to you. The bottom right of the window shows the name they are recorded under (*Labeling as ...*); change it with **Labels > Labeler Name...**. The command line tools use the same name, and the `JABS_EDITOR` environment variable overrides it.

New projects use label format 2. A project created by an earlier version of JABS uses **label format 1**, which records nobody, and JABS offers once to migrate it when you open it. You can also migrate with **Labels > Migrate Labels to Format 2...** or `jabs-cli labels migrate <project>`. Migration is one way: earlier versions of JABS refuse to open a migrated project. The format 1 files are moved into `jabs/archive/`, not deleted. Labels that existed before the migration are marked *legacy*, because who made them is unknown.

In format 2, each video's labels are saved to `jabs/labels/<video_name>.jsonl`, one line per run of frames that share a label and an editor, and timeline annotations follow on lines of their own. The files are plain text, so they diff and merge well in git.

### Labels from AI Assistants

An assistant that labels through `jabs-cli labels` or an MCP server writes its labels as *proposals*: they name the assistant as well as you. An assistant never changes frames a person labeled unless told to with `--overwrite-human`.

- **Labels > Accept AI Proposals in This Video** confirms the proposals in the open video: they become your labels, and still record which assistant proposed them.
- **Labels > Remove AI Proposals in This Video...** removes the proposals no person has confirmed.
- Training leaves out AI labels no person has confirmed, and so do the label counts that enable the **Train** button. **Labels > Include Unconfirmed AI Labels in Training** includes them.

When another program, such as an assistant, saves labels for the video you have open, JABS loads them within a few seconds. If you and the other program changed the same video at the same time, the changes are merged frame by frame; where you both changed the same frames, a person's label is kept over an assistant's, and otherwise yours. The other version of anything that conflicted is kept in `jabs/label-conflicts/`.

### Labels Made Against Another Pose File

Format 2 labels record which pose file they were made against, by a hash of its coordinates. If a video's pose file has been replaced by one with different coordinates, its labels may be on the wrong animals, so JABS refuses to open the video with them. Put back the pose file the labels were made with. To use the new pose file, put it in another folder and then run `jabs-cli update-pose`, which needs both files: it moves the labels to the right animals and replaces the pose file.

## Keyboard Shortcuts

Keyboard controls are the fastest way to label behaviors. The most commonly used shortcuts are:

- **z, x, c** - Start selecting frames (if not in select mode)
- Modify selected frames:
    - **z** - Apply "behavior" label to selected frames.
    - **x** - Clear label from selected frames.
    - **c** - Apply "not behavior" label to selected frames.
- **← / →** - Navigate one frame backward/forward
- **↑ / ↓** - Skip 10 frames backward/forward
- **#** - Add a new timeline annotation at the current frame (or active selection)
- **Esc** - Exit select mode without applying labels

For a complete list of all keyboard shortcuts, see the [Keyboard Shortcuts Reference](keyboard-shortcuts.md).
