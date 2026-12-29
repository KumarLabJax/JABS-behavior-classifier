# GUI

## Main Window

<img src="imgs/main_window.png" alt="JABS Main Window" width=1150 />

- **Behavior Selection:** Select current behavior to label
- **Add New Behavior Button:** Add new behavior label to project
- **Identity Selection:** Select subject mouse to label (subject can also be selected by pressing `0`-`9`, clicking on the mouse in the video, clicking an animal's ethogram track or header in All Animals timeline mode, or clicking the `Animal:` bar below the timeline)
- **Classifier Controls:** Configure and train classifier. Use trained classifier to infer classes for unlabeled frames. See "Classifier Controls" section for more details.
- **Label Summary:** Counts of labeled frames and bouts for the subject identity in the current video and across the whole project.
- **Label "Behavior" Button:** Label current selection of frames as showing behavior. This button is labeled with the current behavior name.
- **Label "Not Behavior" Button:** Label current selection of frames as not showing behavior. This button is labeled with `Not <current behavior name>`.
- **Clear Selection Button:** remove labels from current selection of frames
- **Toggle Select Mode Button:** toggle select mode on/off (turning select mode on will begin selecting frames starting from that point)
- **Video Playlist:** list of videos in the current project. Click a video name to make it the active video.
- **Video Player:** Displays the current video. See "Video Player" section for more information.
- **Manual Label and Predicted Label Visualizations:** see "Label Visualizations" for more information.
- **Status Bar:** Displays periodic status messages.

## Project Videos

The **Project Videos** list shows every video in the current project. Click a video name to make it the active video, or use the filter box above the list to find a video by name.

Right-click a video name to open a context menu:

<img src="imgs/video-context-menu.png" alt="Video list context menu" width=300 />

- **Get Info:** Open a dialog showing details about the video, its associated pose file, and its cached features (the cache directory, cached window sizes, storage format, size on disk, and whether the cache is out of date).
- **Copy Video Name:** Copy the video's filename to the clipboard.
- **Classify Video:** Run the trained classifier for the current behavior on just this video, rather than every video the way the **Classify** button does. This item is only available once a classifier has been trained for the current behavior (if none is ready, JABS prompts you to train one first). When classification finishes, JABS displays the new predictions, switching to the video if it is not already the active one.
- **Exclude from Training:** Toggle whether the video is held out of classifier training (unchecked by default). When a video is excluded:
    - its labels are **not** used to train the classifier,
    - its labels are left out of exported training data (**File→Export Training Data** and `jabs-cli export-training`), and
    - it does **not** count toward the labeling thresholds that enable the **Train** button, so excluding too many videos can disable training.

    Excluded videos may still be selected as the held-out group during leave-one-group-out cross validation, so they continue to contribute to performance evaluation. Exclusion applies to individual videos: with **Filename Pattern** grouping, a group can hold both excluded and included videos, and only the included ones are used for training. Excluded videos appear dimmed and in italics in the video list.

## Classifier Controls

<img src="imgs/classifier_controls.png" alt="JABS Classifier Controls" width=900 />

- **Train Button:** Train the classifier with the current parameters. This button is disabled until a minimum number of frames have been labeled in a minimum number of cross validation groups (see the cross validation grouping strategy in [Project Settings](project-setup.md)). With the cross validation slider set to zero no data is held out for testing, so grouping does not matter and it is enough to have the minimum number of labeled frames of each class anywhere in the project; cross validation needs at least two groups that individually meet the minimum, since one has to be held out as the test set, and k iterations need at least k of them. When training completes, a training report dialog will display performance metrics including cross-validation results and feature importance rankings.
- **Classify Button:** Infer class of unlabeled frames for every video in the project. Disabled until classifier is trained. Changing classifier parameters may require retraining before the Classify button becomes active again. To classify a single video instead, use **Classify Video** in the video list's right-click menu.
- **Classifier Type Selection:** Users can select from a list of supported classifiers.
- **Window Size Selection:** Number of frames on each side of the current frame to include in window feature calculations for that frame. A "window size" of 5 means that 11 frames are included into the window feature calculations for each frame (5 previous frames, current frame, 5 following frames).
- **New Window Size:** Add a new window size to the project.
- **Label Balancing Toggle:** Balances the training data by downsampling the class with more labels such that the distribution is equal.
- **Symmetric Behavior Toggle:** Tells the classifier that the behavior is symmetric. A symmetric behavior is when left and right features are interchangeable.
- **All k-fold Toggle:** Uses the maximum number of cross validation folds. Useful when you wish to compare classifier performance and may have an outlier that can be held-out.
- **Cross Validation Slider:** Number of "Leave One Out" cross validation iterations to run while training.

### Feature Computation

Training and classification both need extracted features for the selected window size. When a project is opened, JABS scans the project's feature cache in the background to find out which videos already have them. If features are missing when you click **Train** or **Classify**, JABS warns you first: the run will still work, but the features are computed as it goes, which can take several minutes per video. You can continue anyway, or cancel and precompute features for the whole project with the `jabs-init` command line tool (`jabs-init -w <window size> <project directory>`).

Training needs features only for the subjects you have labeled, while classification needs them for every subject in every video it processes, so **Classify** may warn when **Train** does not. Computed features are cached, so the warning goes away once a run has computed them. Use **Get Info** in the video list's right-click menu to see exactly what is cached for a video.

### Choosing a Classifier Type

JABS offers several choices for the underlying classifier implementation. See the [Classifier Types guide](classifier-types.md) for more information.


### Training Reports

When training completes, JABS displays a training report in a modal dialog. The report includes:

- **Training summary** - behavior name, classifier type, distance unit, and training time
- **Label counts** - Number of labeled frames and bouts for both behavior and not-behavior classes
- **Cross-validation results** - Performance metrics (accuracy, precision, recall, F1 score) for each leave-one-out iteration, along with which video/identity was held out as the test set
- **Feature importance** - Top 20 most important features from the final trained classifier (omitted when the selected algorithm, such as HistGradientBoosting, does not expose native feature importances)

The training report is also saved as a Markdown file in the `jabs/training_logs` directory within your project. The filename includes the behavior name and timestamp (e.g., `Grooming_20260102_143022_training_report.md`). These reports provide a permanent record of your training sessions and can be useful for:

- Comparing different classifier configurations
- Identifying problematic videos or identities with poor cross-validation performance
- Understanding which features contribute most to behavior classification
- Documenting your analysis workflow

## Timeline Visualizations

<img src="imgs/label_viz.png" alt="JABS Label Visualizations" width=900 />

- **Manual Labels (sliding window):** Displays manually assigned labels for a sliding window of frames. The window range is the current frame +/-50 frames. Orange indicates frames labeled as showing the behavior, blue indicates frames labeled as not showing the behavior. Unlabeled frames are colored gray.
- **Manual Labels (global view):** Displays a zoomed out view of the manual labels for the entire video
- **Predicted Classes (sliding window):** Displays predicted classes (if the classifier has been run). Color opacity indicates prediction probability for the predicted class.
- **Predicted Class (global view):** Displays a zoomed out view of the predicted classes for the entire video.
- **Sliding Window Indicator:** highlights the section of the global views that correspond to the frames displayed in the "sliding window" views.

By default, the Timeline shows manual labels and predicted behaviors for the current subject animal. The Timeline can be toggled to show all subjects by selecting View->Timeline->All Animals in the menu bar. In "All Animals" mode, clicking anywhere on an animal's ethogram track or track header (or clicking the `Animal:` strip beneath the timeline, or pressing `0`-`9`) switches the active subject. You can also **double-click** anywhere on a timeline overview bar, sliding-window detail bar (manual labels or predictions), or the frame ruler to jump the video directly to that frame; if playback is running it pauses automatically, and any active label selection is preserved so you can extend a bout directly to the double-clicked frame. The Timeline can also be configured to show only manual labels or only predicted labels. If "All Animals" is selected, the Timeline will show which set of labels and predictions belong to the subject animal by drawing a colored border around them. By default, the timeline shows raw predictions. It can also be configured to show post-processed predictions by selecting View->Timeline->Post-Processed Predictions in the menu bar.

### Timeline Menu

<img src="imgs/timeline_menu.png" alt="Timeline visualization options" />

<br /><br />

### Example Timeline with "Labels & Predictions" and "All Animals" selected

<img src="imgs/stacked_timeline.png" alt="Timeline with all animals" width=900 />

## Video Controls

<img src="imgs/video-control-overlay.png" alt="Video Control Overlay" width=900 />

Mousing over the video player will display a control overlay with the following controls:

- **Video Playback Speed Controls:** Controls the speed of video playback. Clicking this control will open a menu with options for playback speed. The default speed is 1x.
- **Video Cropping, Panning, and Follow:** Zoom in directly from the full video frame using the mouse scroll wheel, two-finger trackpad scroll, or trackpad pinch-to-zoom (around the cursor), or click the cropping control to click and drag a rectangular region of interest; zooming all the way out resets to the full frame. Both zooming (wheel, two-finger scroll, or pinch) and panning (click and drag directly on the video) work live while the video is playing without pausing playback, while a short click without dragging still selects a mouse. Switching to another animal (`[0-9]`, clicking on the timeline, or using the Subject selector) while zoomed automatically re-centers the view on the newly selected animal at the current zoom level. Clicking the crosshair badge in the bottom-right video overlay controls toggles **Auto-Follow Active Animal**, which keeps the zoomed view following the active animal (`[0-9]` or timeline click) during playback while smoothing pose jitter and brief keypoint dropouts, holding the view steady during small in-place movements, and re-centering immediately on timeline seeks or animal switches. While Auto-Follow is active, zooming stays centered on the active animal rather than the cursor, and dragging to pan manually hands back control by turning Auto-Follow off. Auto-Follow resets automatically if a video without pose data is opened. While zoomed or cropped, the cropping control becomes "Reset Cropping" to return to the full video frame, and you can configure **Keep zoom/crop when switching videos** in **JABS Preferences** (`Video Player`).
- **Brightness Adjustment:** Allows the user to adjust the brightness of the video. Clicking this control will open a slider that can be used to adjust the brightness. The slider retains its last-used value when reopened; a reset button at the top of the slider restores the default brightness.
- **Contrast Adjustment:** Allows the user to adjust the contrast of the video. Clicking this control will open a slider that can be used to adjust the contrast. The slider retains its last-used value when reopened; a reset button at the top of the slider restores the default contrast.

Clicking the video or moving the mouse off the video frame will dismiss the slider control.

## Menu

- **JABS→About:** Display About Dialog
- **JABS→JABS Preferences:** Open JABS Preferences Dialog
- **JABS→Project Settings:** Open Project Settings Dialog
- **JABS→User Guide:** Open User Guide
- **JABS→Check for Updates:** Check PyPI for JABS updates
- **JABS→View License Agreement:** Display License Agreement
- **JABS→Quit JABS:** Quit Program
- **File→Open Project:** Select a project directory to open. If a project is already opened, it will be closed and the newly selected project will be opened.
- **File→Open Recent:** Submenu to open recently opened projects.
- **File→Export Frame:** Export the current paused video frame as a PNG image at the original video resolution. A checkbox on the save dialog optionally saves a second copy, suffixed `-overlay.png`, with the pose and (when available) segmentation overlays. The export is disabled during playback and remembers the last export directory and the overlay-copy setting. Shortcut: Ctrl+E / ⌘E.
- **File→Export Video with Overlays:** Export a copy of the current video with the JABS overlays drawn on every frame, at the original video resolution. A dialog asks which overlays to include - pose skeleton, segmentation contours, manual labels, behavior predictions - and clicking **Save** then asks where to write the video. At least one overlay must be selected.
    - The segmentation checkbox is disabled when the pose file has no segmentation data to draw - either because it predates version 6, or because it is a version 6 or newer file that was generated without segmentation, which is optional. The tooltip says which applies.
    - Manual labels and behavior predictions are independent checkboxes, so an export can carry either or both. The markers match **View→Label Overlay**: a colored square beside each animal, showing the same behavior and the same raw or post-processed predictions the timeline is currently showing, whether or not the overlay is switched on in the player. With both ticked each animal gets two squares, the manual label on the left and the prediction on the right, as in the player. Because an exported video is watched away from JABS, a caption naming what is drawn and a legend for the marker colors are burned into the top-left corner.
    - The manual labels checkbox is always available for a loaded video, whether or not anything has been labeled yet: an export of a partly labeled video shows a gray marker on the frames that have no label.
    - The predictions checkbox is disabled until the current video has been classified. In multi-class projects it is also disabled when the saved predictions were generated for a different behavior list, since their class numbers no longer line up with the project's behaviors; re-classifying the video makes the export available again. The manual labels stay available in that case, since they are read from the project's current behavior list rather than the saved record.
    - The pose and segmentation overlays are rendered by the same code as **Export Frame**, so a still and a frame of the exported video match. **Export Frame** does not draw the label or prediction markers. The export runs in the background with a progress dialog and can be cancelled, which removes the partial file. The last export directory and the overlay selections are remembered.
- **File→Export Training Data:** Create a file with the information needed to share a classifier. This exported file is written to the project directory and has the form `<Behavior_Name>_training_<YYYYMMDD_hhmmss>.h5`. This file is used as one input for the `jabs-classify` script.
- **File→Export Classifier:** Save a copy of the trained classifier to a file (`.h5`) that `jabs-classify classify --classifier` can use, on this or another computer, without retraining. The classifier must be trained first. See [Using a classifier on another computer](cli-tools.md#using-a-classifier-on-another-computer) for what has to match there.
- **File→Archive Behavior:** Remove behavior and its labels from project. Labels are archived in the `jabs/archive` directory.
- **File→Prune Project:** Remove videos and pose files that are not labeled.
- **Tools:**
    - **Tools→Search Behaviors:** Open Behavior Search dialog.
    - **Tools→Prediction Postprocessing:** Open dialog to configure prediction postprocessing settings for the current behavior.
- **View:** Menu to control various display options.
    - **View→View Playlist:** can be used to hide/show video playlist
    - **View→Timeline:** Menu to control the timeline display.
    - **View→Label Overlay:** Control the floating display of manual labels, predicted classes, or both at once. "Labels and Predictions" draws two markers beside each animal: the manual label first, then the prediction, so you can compare them frame by frame.
    - **View→Identity Overlay:** Configure the identity overlay mode.
    - **View→Show Track:** show/hide track overlay for the subject. The track overlay shows the nose position for the previous 5 frames and the next 10 frames. The nose position for the next 10 frames is colored red, and the previous 5 frames it is a shade of pink.
    - **View→Overlay Pose:** toggle the overlay of the pose on top of the subject mouse
    - **View→Overlay Landmarks:** toggle the overlay of arena landmarks over the video.
    - **View→Segmentation:** options for the segmentation contours drawn over each animal. Requires a pose file with segmentation data (version 6 or newer, generated with segmentation); the overlay draws nothing otherwise.
        - **Show Segmentation:** toggle the overlay of segmentation contours.
        - **Color by Identity:** the selected animal's contours are red and the others blue (the default).
        - **Color by Prediction:** each animal's contours are colored by its prediction for the current frame: orange for behavior, blue for not behavior, and white where there is no prediction. Follows the raw/post-processed choice under View→Timeline. In a multi-class project, each animal is drawn in its predicted class's timeline color.
- **Features:** Menu item for controlling per-behavior classifier settings. Menu items are disabled when at least 1 pose file in the project does not contain the data to calculate features.
    - **Features→CM Units:** toggle using CM or pixel units (Warning! Changing this will require features to be re-calculated)
    - **Features→Enable Window Features:** toggle using statistical window features
    - **Features→Enable Signal Features:** toggle using fft-based window features
    - **Features→Enable Social Features:** toggle using social features (projects whose pose files can all hold more than one animal: legacy v3+ files, or unified files with more than one slot)
    - **Features→Enable Corners Features:** toggle using arena corner features (v5+ projects with arena corner static object)
    - **Features→Enable Lixit Features:** toggle using lixit features (v5+ projects with lixit static object)
    - **Features→Enable Food_hopper Features:** toggle using food hopper features (v5+ projects with food hopper static object)
    - **Features→Enable Segmentation Features:** toggle using segmentation features (projects whose pose files all have segmentation)
- **Window:** Menu for managing JABS windows.
    - **Window→Minimize:** Minimize the main window (⌘M on macOS, Ctrl+M on other platforms)
    - **Window→Zoom:** Toggle between normal and maximized window state
    - **Window→Bring All to Front:** Bring all JABS windows to the front
    - The Window menu also displays a list of all open JABS windows (main window, user guide, training reports, etc.) with a checkmark (✓) next to the currently active window. Click any window in the list to activate and bring it to the front.

## JABS Preferences Dialog
The **JABS Preferences Dialog**, available from the JABS menu, allows you to configure application-wide settings. These settings affect behavior of the JABS application and are not specific to any single project. These preferences are saved across application restarts, and apply regardless of which project is opened.

Preferences are designed to be easily discoverable; preferences are grouped into logical sections, and each section includes built-in documentation, making it easy to understand the purpose and effect of each option directly within the dialog. Users should explore this dialog and customize preferences as needed. For example, the **Video Player** section lets you choose whether to keep your current zoom/crop region when switching videos.


## Project Settings Dialog

The **Project Settings Dialog**, available from the JABS menu, allows you to configure project-wide settings. Settings are designed to be easily discoverable; each settings group includes built-in documentation, making it easy to understand the purpose and effect of each option directly within the dialog. Users should explore this dialog and customize project settings as needed.

Project settings are saved within the project directory and apply only to the currently opened project.

### Settings Overview

| Setting                        | Description                                                      |
|-------------------------------|------------------------------------------------------------------|
| Cross Validation Grouping      | Determines how cross-validation groups are defined. Options are "Individual Animal" (default), "Video", or "Filename Pattern". See [Cross-Validation Grouping](#cross-validation-grouping) below. |

As new settings are added, they will appear in this dialog with inline documentation.

### Cross-Validation Grouping

The **Cross Validation Grouping** setting controls how labeled data is partitioned into groups for leave-one-group-out cross-validation:

- **Individual Animal** (default): each group is a single animal identity within a single video.
- **Video**: each group is a single video; all identities within a video are held out together.
- **Filename Pattern**: groups are defined by a regular expression applied to each video's filename. All videos whose filenames produce the same key are placed in the same group, which is useful for grouping videos by an identifier embedded in their names (for example, a cage ID). If the pattern contains a capture group, the captured text is used as the key; otherwise the entire match is used. Videos that do not match the pattern are each placed in their own group.

When you select **Filename Pattern**, a text field appears for the regular expression. For example, if your videos are named like `cage_0042_2026-06-16.mp4`, the pattern `cage_(\d+)` extracts the cage number (`0042`) so that every video recorded from the same cage forms a single cross-validation group. A live preview below the field shows how your project's videos partition into groups under the current pattern (videos excluded from training are marked), so you can confirm the pattern before saving.


## Overlays

### Track Overlay Example

<img src="imgs/track_overlay.png" alt="Track Overlay" width=400 />

### Pose Overlay Example

<img src="imgs/pose_overlay.png" alt="Pose Overlay" />

### Pose Overlay Keypoint Legend

<img src="imgs/keypoint_legend.png" alt="Pose Keypoint Legend" width="500"/>

### Identity Overlay

JABS offers several ways to overlay mouse identities on the video. Choose a mode from View → Identity Overlay.

Identity labels, label markers, annotations, and the closest-animal markers attach to the center of the animal's segmentation mask when the pose file has segmentation for that frame, and to the center of the convex hull of its body keypoints (excluding the tail) otherwise. When the mask has more than one separate part, the largest part is used; when a curled animal's mask puts its center outside the mask, a point inside the mask is used instead. Which animal is closest is still measured from the keypoint convex hulls, and Auto-Follow still centers on the hull.

In all modes, you can select the subject directly in the video: click inside the convex hull of body keypoints (excluding the tail) to select that animal. You can also click the floating identity label. With the Bounding Box overlay, clicking the tab selects the animal. These options are in addition to the Identity dropdown in the main window and the Shift+↑ / Shift+↓ keyboard shortcuts.

#### Floating

<img src="imgs/floating-identity-overlay.png" alt="Floating Identity Overlay" />

#### Centroid

<img src="imgs/centroid-identity-overlay.png" alt="Centroid Identity Overlay" />

#### Minimalist

<img src="imgs/minimalist-identity-overlay.png" alt="Minimalist Identity Overlay" />

#### Bounding Box

<img src="imgs/bbox-identity-overlay.png" alt="Bounding Box Identity Overlay" width="600"/>
