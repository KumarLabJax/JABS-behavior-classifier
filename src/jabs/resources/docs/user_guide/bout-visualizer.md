# Bout-Visualizer (BV)

**Bout-Visualizer (BV)** is an interactive multi-clip comparison window built into JABS. It displays many behavior bouts side by side in synchronized slow motion with every mouse centered and rotated nose-up (`12 o'clock`), making it easy to judge behavior boundaries, spot outliers or likely mislabels, and relabel bouts directly.

BV runs as a non-modal window alongside both the main JABS player and **BALE (Bout & Label Explorer)**. When both BALE and BV are open on the same project, clicking a bout in either window highlights the same bout in the other.

## Quick Start

1. Open any Binary or Multi-Class JABS project.
2. Open Bout-Visualizer from **Tools -> Bout-Visualizer (BV)...**, or press **`Ctrl+Shift+K`** (**`Cmd+Shift+K`** on macOS).
3. Choose a provenance source (**Labels**, **Predictions**, **Labels + Preds**, or **Bookmarks / #Tags**) and select one of the three viewing modes (**Review**, **Continuum**, or **Grid**).
4. Press **`Space`** to play or pause all clips together, scrub along the bottom timeline or press **`Left`** / **`Right`** to step single frames (`-1f` / `+1f`), or adjust zoom and grid layout in **View**.
5. Click a tile (or **`Cmd+Click` / `Ctrl+Click`** and **`Shift+Click`** to select multiple bouts) and use the bottom **Relabel** menu or right-click menu to reassign classes, clear manual labels, flag ambiguous cases (**`F`**), or jump directly to BALE or JABS (**`Enter`**).

---

## Viewing Modes

- **Review:** Pages through all bouts of a single behavior (or **All Behaviors**), letting you verify every labeled, predicted, or bookmarked bout at comfortable tile sizes or fixed tile sizes with scrolling. Use **`< Prev` / `Next >`** (**`[` / `]`** or **`PgUp` / `PgDn`**) to step pages.
- **Continuum:** Compares two behaviors side by side (**Behavior A vs Behavior B**), ordered along BALE's shared classifier axis, similarity projection, confidence, duration, or kinematic outlier score—especially useful near the transition zone where two behaviors blur together.
- **Grid:** Displays up to several behaviors simultaneously using vertical row tabs along the left side (for example comparing three twitch/startle classes in parallel). Toggle **Matched Twins** on 2-row grids to pair visually closest bouts vertically across rows.
- **Nearest Neighbors (`N`):** Press **`N`** (or click **Neighbors (N)**) on any bout to open its closest kinematic neighbors ranked from nearest to farthest in the selected feature space. Click **Back** or press **`Esc`** to return.

---

## Alignment, Timing & Blind Inspection

- **Pose Centering (`12h` vs `Spine-Locked`):** Open **View** in the secondary toolbar to switch between locking mouse heading upright at the active sync anchor (`12h` — bout start under **Bout Start** sync, or peak frame under **Peak Motion** sync) or continuously tracking body heading per frame (`Spine-Locked`). In both modes the picture follows the mouse as it moves, so it stays in the tile for the whole clip wherever it has a tracked pose. `12h` ignores tracking jumps that last only one or two frames. Hold **`A`** (or toggle **Arena (A)**) to temporarily widen the crop and inspect surrounding cage context without losing your place.
- **Bout Timing & Buffer:** Align tiles either on **Bout Start** (`onset`, default) or **Peak Motion**, and adjust pre-bout and post-bout context padding in seconds (default **`0.2 s`** before and after each bout).
- **Zero-Lag Zoom:** Adjust **Zoom** (`0.75x` to `3.0x`) or press **`+`** / **`-`** / **`0`** to zoom all tiles simultaneously without re-decoding video clips.
- **Blind Inspection (`B`):** Toggle **Blind (B)** to hide class color dots, badges, timeline colors, and the current-class checkmark while keeping destination choices in the **Relabel** menu so blind bouts can still be labeled objectively.

---

## Shared BALE Filters & `#Hashtags`

- Use **Filter** in the top bar to narrow the active behavior(s) using the same diagnostic checks and timeline `#hashtags` as BALE: **Likely Mislabels**, **Borderline Grey-Zone** (`0.55-0.65`), **Kinematic Outliers (3+/5)**, **Boundary / Split**, **Unseen Kinematics**, **Has Comment / #Tag**, **Flagged in BV**, **Unlabeled Only**, and individual project `#tags`.
- Filters stay sticky across behavior switches: if a behavior has zero matching bouts for an active filter (for example `#r2_remaining (0)`), BV keeps that filter selected and shows zero clips until you pick another filter or switch back to a behavior with matches.

---

## Relabeling, Clipboard Copy & BALE Linking

- **Single & Batch Relabeling:** Select one tile or multiple tiles (`Cmd+A` selects every tile on the page), then choose a target class or **Clear Manual Label(s)** from either the bottom-bar **Relabel** dropdown or right-click menu. Every edit updates project annotations immediately, keeps **`Ctrl+Z` / `Cmd+Z`** Undo and Redo synchronized, and refreshes JABS and BALE.
- **Copy Bout Information:** Right-click any single tile or multi-selection to copy BALE-compatible tab-separated bout rows (**Copy Bout Info**) or video filenames (**Copy Video Name**).
- **Linked JABS & BALE Navigation:** Double-click a tile (or press **`Enter`**) to seek the main JABS video player and timeline directly to that bout. Right-click any tile and choose **Show in BALE** to raise BALE and highlight that bout, or click any row in open BALE to highlight it in BV (auto-jumping to its page in **Review** mode, or showing a status hint in **Continuum** and **Grid** so comparison layouts stay intact).

---

## Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| **`Ctrl+Shift+K`** / **`Cmd+Shift+K`** | Open Bout-Visualizer from the main JABS window |
| **`Space`** | Play or pause all displayed bout clips together |
| **`Left`** / **`Right`** | Pause and step all tiles backward or forward by 1 frame |
| **`[` / `]`** or **`PgUp`** / **`PgDn`** | Previous or next page in Review mode |
| **`Enter`** | Jump the main JABS player to the selected bout |
| **`A`** (hold) / **Arena (A)** | Peek wider unrotated cage context around each mouse |
| **`B`** | Toggle Blind mode (hide class names and color bars) |
| **`F`** | Flag or unflag selected bout(s) for review |
| **`N`** | View nearest similar neighbors around the selected bout |
| **`S`** | Toggle `12h` onset alignment vs per-frame `Spine-Locked` alignment |
| **`T`** | Toggle temporal sync between Bout Start and Peak Motion |
| **`R`** | Resample deterministic bout subset |
| **`+`** / **`-`** / **`0`** | Zoom all tiles in, out, or reset to `1x` |
| **`Ctrl+A`** / **`Cmd+A`** | Select all loaded tiles on the current page or grid |
| **`Esc`** | Clear multi-selection (or exit Nearest Neighbors view) |
| **`Ctrl+Z`** / **`Cmd+Z`** | Undo the most recent single or batch relabel edit |
