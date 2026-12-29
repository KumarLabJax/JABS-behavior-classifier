# BALE (Bout & Label Explorer)

**BALE (Bout & Label Explorer)** is an interactive companion window built into JABS that helps you audit manual labels, review classifier predictions, discover movement sub-types, and screen whole videos across an entire project without leaving the GUI.

BALE opens as a non-modal side-by-side window alongside the main JABS player. Selecting any bout or video in BALE can jump the main JABS video player, active animal identity, and timeline selection to that exact frame span and bring the main JABS window to the front (both toggleable under **Settings ▾**). Manual navigation in the main JABS window never overwrites your current triage queue in BALE.

## Quick Start

1. Open any Binary or Multi-Class JABS project.
2. Open BALE from the **Tools → BALE (Bout & Label Explorer)…** menu, or press **`Ctrl+Shift+B`** (**`Cmd+Shift+B`** on macOS).
3. Select the behavior you want to inspect in the top bar (or **All Classes (Multi-Class)** in Multi-Class projects).
4. Pick one of the four workflow tabs in the top navigation bar:

    - **Labels** — find likely mislabeled bouts and uneven start/end boundaries in your manual annotations.
    - **Predictions** — inspect uncertain, surprising, or outlier predicted bouts and promote them directly into training labels.
    - **Groups** — cluster bouts by posture and movement features to inspect behavioral variants and explore the interactive 2D map.
    - **Videos** — screen whole videos across the project by total behavior time, bout count, zero-behavior status, timeline `#hashtags`, or cohort outlier presets.

5. Click any row (or press **`Space`** to play/stop the clip in the main JABS window) and use the right-hand **Inspector** card or single-key shortcuts (**`Z`**, **`C`**, **`X`**, **`V`**, **`1`**, **`2`**, **`T`**) to confirm, flip, trim, split, promote, or delete labels directly on disk.

Hover over any entry in **Settings ▾**, **Focus ▾**, or **More ▾** for a brief pause (`0.22 s`) to read a word-wrapped explanation card beside the menu before clicking. Every edit made in BALE immediately updates the project's annotation JSON files, refreshes JABS's timeline and label counts, preserves up to 200 steps of **`Ctrl+Z` / `Cmd+Z` Undo**, and guards against dropping below JABS's dual-class cross-validation track threshold (`20` labeled frames of each class).

---

## Mode 1: Audit Labels

Use the **Labels** tab whenever you want to clean up an annotation set before training or after importing labels.

- **Queue Tabs & Persistent Progress:** Step through **To Do**, **Done**, or **All** in the compact 5-column queue (**Status**, **Label**, **Clip**, **Duration**, **Seen**). Reviewed and Seen progress persists across sessions in `jabs/session/bale_reviewed.json`.
- **Mislabel & Confusion Ranking:** BALE computes leave-one-animal-out cross-validated predictions and nearest-neighbor agreement across all labeled bouts in the project. Bouts whose movement profile resembles the opposite class (or a different behavior in Multi-Class mode) rise to the top of the table.
- **Boundary Slop Detection:** BALE flags bouts whose opening or closing frames diverge from the bout core and suggests tighter start/end trim bounds (shown in a collapsible **Details ▾** drawer).
- **Fast Single-Key Triage & Auto-Advance:**

    - **`Z` (Behavior) / `C` (Not-Behavior or None):** Label or relabel the selected bout directly, using neutral styling on both buttons to avoid bias.
    - **`1` (Confirm / Apply) / `2` (Flip Class):** Keep a verified label (or apply the selected Multi-Class target) or flip it to the opposite class.
    - **`T` (Trim):** Apply the suggested boundary trim (or use **More ▾ → Split Chimeric Bout** to split a merged bout at its weakest midpoint).
    - **`X` / `Delete` / `Backspace`:** Remove the labeled bout cleanly without deleting the recording.
    - **`V` (Seen):** Mark or unmark a bout as Seen without modifying annotations.
    - **Auto-Advance (Optional):** Enable **Settings ▾ → Auto-Advance to Next Bout After Edit** so finishing an edit (either in BALE or directly in the main JABS window) pauses briefly (~0.4 s) to let you see the updated label on the ethogram before automatically selecting the next bout in your queue and seeking JABS to it.

- **Dual-Class CV Guard:** The header badge reports how many animal tracks currently meet JABS's dual-class cross-validation threshold (`20` frames of both classes). If a relabel or deletion would break a dual-class track, BALE warns you before applying the edit.

---

## Mode 2: Review Predictions

Use the **Predictions** tab after running **Classify** in JABS to turn informative predictions into round-2 training labels.

- **Active-Learning Queue:** BALE extracts predicted bouts from `jabs/predictions/*.h5` (using postprocessed predictions when available) and scores each bout by model uncertainty near the decision boundary, novelty relative to labeled bouts, and neighbor disagreement.
- **Direct Label Promotion:**

    - **`Z` or `1` (Confirm Behavior):** Promote the predicted bout directly into a verified positive training label.
    - **`C` or `2` (Mark Not-Behavior / None):** Promote a false positive directly into a hard-negative training label.
    - **`V` (Seen):** Record the bout as Seen without modifying annotations.

- **Labeled Context Backdrop:** Toggle **Settings ▾ → Show Labeled Context Backdrop in Prediction Map** to display your existing human labels faintly behind predicted bouts on the 2D map.
- **Zero Human-Label Leakage:** Predictions mode isolates unlabeled predictions so already-labeled bouts do not clutter your active-learning review queue.
- **Batch Labeling Across Views (With Safeguards):** In **Labels**, **Predictions**, or **Groups**, highlight multiple rows in the bout table (`Shift+Click` / `Cmd+Click`), **Box** or **Lasso** a region on **Cage Map** or **Similarity** (`PCA`, `MDS`, `t-SNE`), choose a **Focus ▾** cohort, or filter the visible queue, then choose **Batch Label** from the active chip bar, right-click menu, or **More ▾ → Batch Label Selected / Visible** (`Mark as Behavior...`, `Mark as Not-Behavior...`, or `Remove Manual Labels...`). Three safeguards protect your training set:

    - **Manual Labels Protected by Default:** Batch positive/negative actions apply only to unlabeled predictions unless you explicitly check the manual-label overwrite box (removing labels always requires explicit opt-in).
    - **Confirmation Summary & CV Check:** Displays exact bout, video, animal track, duration, spot-checked counts, a reminder to spot-check 2-3 clips first, and any cumulative Dual-Class CV impact warning.
    - **Once-Per-Video Writes & 1-Step Undo (`⌘Z` / `Ctrl+Z`):** Writes each video's annotation file once per batch and reverts the entire batch in one **Undo** press.

---

## Mode 3: Sub-Types

Use the **Groups** tab to explore behavioral diversity, check whether a behavior contains distinct biological variants, and inspect how bouts cluster in feature space.

- **Default Overhead Cage Map & Interactive 2D Views:** **Labels** and **Predictions** open on the physical overhead **Cage Map** (`x, y` animal centroid overlaid on a representative arena image with cage walls, interior boundary, hopper, and lixit landmarks), while **Groups** opens on **Similarity** projection (`PCA`, `MDS`, or `t-SNE`). Switch between **Cage Map** and **Similarity** in one click (or press **`A`**).
- **Zoom, Pan & Non-Covering Legend:** Zoom with the mouse wheel, trackpad pinch gesture, or **`+` / `-` / `0`**, pan by dragging, press **`M`** to expand or collapse the map, click any point to jump JABS directly to that video and animal, press **`N`** to select the 15 closest bouts, or use **Box** / **Lasso** selection (`Shift+Drag` to add) to isolate a cohort. The color legend sits in compact columns above the plot frame and can be toggled from the toolbar **Legend** button or **Settings ▾**.
- **Unified Filter, Focus & Search:** Combine **Filter** categories (behavior class, review status, active selection cohort, and `#hashtag` / comment tags), **`Focus ▾`** cohorts (such as **Borderline Confidence (35%-65%)**, **Short Flickers (<0.5 s)**, **Long Bouts (>5.0 s)**, **Movement Group**, or **Same Animal Track**), and live search text. Active filters appear as one-click dismissible chips (**Reset all** / **`Esc`**).
- **Scopes & Feature Lenses:** Choose **Positive Only** or **All Labeled (Pos + Neg)** and switch cleanly between six lenses:

    - **All Movement**,
    - **Speed & Turning**,
    - **Body Posture**,
    - **Social Distance**,
    - **Model-Weighted** (weighted by the saved classifier), and
    - **Model Similarity** (Random Forest tree leaf proximity when a Random Forest model is saved).

- **Automatic Sub-Type Clustering:** BALE chooses the optimal cluster count (`k = 2..6`) via silhouette score (**Auto** or manual `2..6`) and displays a compact feature heatmap distinguishing each group.

---

## Mode 4: Videos

Use the **Videos** tab to rank and screen whole recordings (`1` minute / `1,800` frames at `30 fps`) across the project without scanning bout-by-bout first.

- **Zero-Parquet Screening Table:** Scans every non-excluded recording using compact prediction HDF5s and annotation JSONs to display total behavior time (`%`), bout count, longest bout, `To Do / Done` **Seen (`V`)** state, and cohort outlier tags.
- **Quick Filter Presets & Timeline `#Hashtag` Index:** Filter immediately across **All Videos**, **Unusual Videos (All)**, **High Behavior Time (%)**, **High Bout Count**, **Long Bout**, **Uncertain Bouts**, **Possible Missed Bouts**, **Borderline Filter Shift**, **Zero Behavior**, **Zero (High Conf)**, **Unlabeled w/ Behavior**, **Labeled Only**, and **Has Hashtag / Comment**, plus an **Unlabeled Only** toggle, **Tags ▾** multi-select filter (including **Untagged**), and full-text comment search.
- **Whole-Video Ethogram & Per-Animal Click Scrubbing:** Selecting a video draws a multi-animal timeline (`Animal 0..N`) showing predicted bouts, positive/negative labels, timeline `#hashtag` / comment markers, the focal jump line, and the current scrub cursor. Click anywhere along the timeline to jump JABS directly to that frame and animal track, or click **`Open @ f... (Space)`** to bring JABS to the front and inspect from the focal event (**Start** opens at frame `0`).
- **One-Click Bout Triage Jump:** Click **Predictions** or **Labels** in the Video Inspector (or via right-click) to open BALE's bout queue filtered immediately to that recording, or push filtered videos into JABS's top Search Bar.

---

## Right-Hand Single-Bout Inspector

Selecting any bout opens its diagnostic readout and nearest-match comparison in the right-hand pane:

- **Probability & Trace Plots (**`Timeline`** / **`Motion`** / **`Path`**):** Switch between the frame-by-frame classifier probability trace (click anywhere to scrub JABS to that exact frame), the top movement features deviating from typical bouts, and the animal's physical trajectory inside the cage.
- **Closest Bouts Panel (Bottom Right):** Lists up to 10 closest matching bouts (with similarity percentage, class/status, recording, and duration) so you can verify edge cases against existing examples. Single-clicking any row previews that bout in JABS while keeping the Closest Bouts list pinned to your current working bout; explicit preview clicks still jump JABS even when **Auto-Seek JABS Player on Selection** is turned off. In **Predictions** mode, labeled references in this list are preview-only (double-clicking previews without recentering, and **Select and Recenter** is not shown in their right-click menu). For all other rows, double-click, right-click and choose **Select and Recenter**, or enable **Settings ▾ → Recenter Closest Bouts on Click** to switch your active working bout and recenter the list around that neighbor. Right-click any row for quick actions, or click **Filter (15)** (or **Similar Preds (15)** in **Predictions** mode, shortcut **`N`**) to restrict the main queue and map to the nearest matches.
- **Clip Playback (`Space`):** Plays the bout in the main JABS player with a short pre/post context buffer and brings JABS to the front when enabled.
- **Clipboard Copy Actions:** Right-click any bout row, video row, Closest Bouts row, scatter point, or inspector header to copy tab-separated bout rows (`Copy Bout Info`), focal or full-video bout tables (`Copy Video Info`, `Copy All Video Bouts`), the scrubbed frame span (`Copy Scrubbed Frame`), or the video filename (`Copy Video Name`) for spreadsheets and batch workflows.

---

## Exporting Results

- **Bout Tabs (`Labels`, `Predictions`, `Groups`):** Open **Settings ▾ → Export CSV + Summary Figure (PNG & SVG)…** to save the filtered per-bout metrics CSV alongside a 4-panel summary figure in both `.png` and editable vector `.svg`.
- **Videos Tab (`Videos`):** Click **Export CSV** in the Videos toolbar (or in **Settings ▾**) to export the visible whole-video screening table (preserving your current filters, tags, and sort order).

---

## Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| **`Ctrl+Shift+B`** / **`Cmd+Shift+B`** | Open or focus BALE from the main JABS window |
| **`Space`** | Play / stop the selected bout or video focal clip in JABS |
| **`Up`** / **`K`** and **`Down`** / **`J`** | Move to the previous / next row in the current table |
| **`Enter`** | Jump and seek the main JABS player to the selected bout or video |
| **`Z`** | Label selected bout as **Behavior** (`Labels`, `Predictions`, `Groups`) |
| **`C`** | Label selected bout as **Not-Behavior / None** (`Labels`, `Predictions`, `Groups`) |
| **`X`** / **`Delete`** / **`Backspace`** | Remove the selected human label cleanly (`Labels`, `Predictions`, `Groups`) |
| **`V`** | Toggle **Seen** status for the selected bout or video |
| **`1`** | Primary action: Confirm / apply target class (`Labels`) or Confirm Behavior (`Predictions`) |
| **`2`** | Secondary action: Flip class (`Labels`) or Mark Not-Behavior / None (`Predictions`) |
| **`T`** | Apply suggested boundary trim (when flagged) |
| **`A`** | Switch between overhead **Cage Map** and **Similarity** projection (`Labels`, `Predictions`, `Groups`) |
| **`N`** | Select the 15 nearest similar bouts in feature space |
| **`M`** | Expand or collapse the 2D bout map |
| **`+`** / **`-`** / **`0`** | Zoom in, zoom out, or reset the 2D map view (or use trackpad pinch) |
| **`Esc`** | Clear box/lasso or `#tag` filter, collapse expanded map, or reset zoom |
| **`R`** | Refresh analysis (or rescan whole-video summary in `Videos`) |
| **`Ctrl+Z`** / **`Cmd+Z`** | Undo the most recent BALE label edit (`Labels`, `Predictions`, `Groups`) |
