# Command Line Tools

## jabs-classify

JABS includes a script called `jabs-classify`, which can be used to classify a single video from the command line.

```text
usage: jabs-classify COMMAND COMMAND_ARGS

commands:
 classify   classify a pose file
 train      train a classifier that can be used to classify multiple pose files

See `jabs-classify COMMAND --help` for information on a specific command.
```

### Classify Command

```text
usage: jabs-classify classify [-h] [--catboost | --hist-gradient-boosting |
                              --lightgbm | --random-forest | --xgboost]
                              (--training TRAINING | --classifier CLASSIFIER)
                              [--no-pickle] --input-pose INPUT_POSE
                              --out-dir OUT_DIR [--fps FPS]
                              [--feature-dir FEATURE_DIR]
                              [--skip-window-cache] [--use-pose-hash]
                              [--cache-dir CACHE_DIR] [-j N]

options:
  -h, --help            show this help message and exit
  --no-pickle           Refuse a --classifier file that is a pickle. A pickle
                        can run code when it is loaded, so use this for
                        classifiers from an untrusted source.
  --fps FPS             deprecated and ignored, the frame rate is read from
                        the pose file
  --feature-dir FEATURE_DIR
                        Feature cache dir. If present, look here for features
                        before computing. If features need to be computed,
                        they will be saved here.
  --skip-window-cache   Default will cache all features when --feature-dir is
                        provided. Providing this flag will only cache per-
                        frame features, reducing cache size at the cost of
                        needing to re-calculate window features.
  --use-pose-hash       Include the pose file hash as a subdirectory level in
                        the feature cache path (e.g. <feature-
                        dir>/<video>/<pose-hash>/<identity>). Prevents
                        collisions when multiple pipelines share a feature
                        cache directory and different pose files happen to
                        share the same video name.
  --cache-dir CACHE_DIR
                        Directory to keep conversions of legacy
                        *_pose_est_v<N>.h5 pose files in, so later runs reuse
                        them. By default a legacy file is converted into a
                        temporary directory removed when the command finishes,
                        so a batch run does not fill the per-user cache.
  -j, --n-jobs N        Maximum number of CPU threads for classifier training
                        and prediction. Defaults to all available cores; set
                        it when sharing a machine, such as an HPC node (e.g.
                        -j $SLURM_CPUS_PER_TASK).

required arguments:
  --input-pose INPUT_POSE
                        input HDF5 pose file.
  --out-dir OUT_DIR     directory to store classification output

optionally override the classifier specified in the training file:
 Ignored if trained classifier passed with --classifier option.
 (the following options are mutually exclusive):
  --catboost            Use CatBoost
  --hist-gradient-boosting
                        Use HistGradientBoosting
  --lightgbm            Use LightGBM
  --random-forest       Use Random Forest
  --xgboost             Use XGBoost

Classifier Input (one of the following is required):
  --training TRAINING   Training data h5 file exported from JABS
  --classifier CLASSIFIER
                        Classifier file produced from the `jabs-classify
                        train` command or saved or exported by the JABS GUI.
                        Pickle files saved by earlier JABS releases also work.
```

> Note: HistGradientBoosting (`--hist-gradient-boosting`) and Random Forest (`--random-forest`) are always available via scikit-learn. XGBoost (`--xgboost`) may be unavailable on macOS if `libomp` isn't installed, and CatBoost (`--catboost`) and LightGBM (`--lightgbm`) are only shown when JABS is installed with the `extra-classifiers` extra. See `jabs-classify classify --help` output for the exact flags supported in the current execution environment.

When `--feature-dir` is provided, `jabs-classify` automatically detects the existing cache format (HDF5 or Parquet) and reads from it. New cache files are always written in Parquet format. If the directory already contains an HDF5 cache, it is read as-is and any new window features are added to the existing HDF5 file — no conversion takes place.

### Legacy pose files and the conversion cache

JABS reads every pose file in the unified pose format, so a legacy `*_pose_est_v<N>.h5`
file is converted when it is opened. The legacy file is never modified.

- **Batch commands.** `jabs-classify`, `jabs-cli compute-features`, `jabs-cli export-video`
  and `jabs-pose-file convert-to-nwb` convert a legacy file into a temporary directory that is
  removed when the command finishes, so a batch run over many files does not fill a cache
  with copies it will not reuse; each run converts again. The temporary directory is under
  the system temporary directory (`TMPDIR`); on a cluster with a small `/tmp`, point
  `TMPDIR` at scratch space. Pass `--cache-dir <DIR>` to keep the converted copies in
  `<DIR>/converted/` instead, so later runs on the same files skip the conversion.
  Like a project's cache, `<DIR>` is used as given: there is no temporary-directory
  fallback when it is read-only or full.
- **Other tools** that open a pose file outside a project (such as the pose viewer) keep
  the converted copy in the per-user cache, so the next open skips the conversion.
- **Location.** The per-user cache is the directory named by the `JABS_CACHE_DIR` environment
  variable when it is set, otherwise the per-user cache directory for `jabs`
  (`~/.cache/jabs` on Linux, `~/Library/Caches/jabs` on macOS,
  `%LOCALAPPDATA%\jabs\jabs\Cache` on Windows). Converted copies are under its
  `converted/` subdirectory.
- **Size.** A converted copy is about 2-4x the size of its legacy file, and copies are
  not evicted automatically. Delete the `converted/` directory to reclaim the space; files
  are converted again when next opened. On a cluster, point `JABS_CACHE_DIR` at scratch
  space rather than a home directory with a quota.
- **Read-only or full cache.** If the cache directory cannot be written (for example a
  read-only home directory in a container), each file is converted into a temporary
  directory that is removed when the run finishes, and a warning is logged once.
  Conversions are then repeated on every run. The same happens, with a warning per file,
  when the cache's disk or quota fills up during a conversion.
- **Lenient and strict conversion.** By default the conversion is lenient, as the
  legacy readers were: an item they ignored is left out of the converted copy, with a
  warning, instead of making the file unusable. That covers an unrecognized dataset under
  `poseest`, an unrecognized top-level group or static object, a malformed dynamic object
  (for example one missing its `counts`), and an `external_identity_mapping` whose length
  differs from the number of identities. What was left out, and why, is recorded in the
  converted copy's history. Set the `JABS_STRICT_POSE_CONVERSION` environment variable to
  `1` (or `true`, `yes`) to refuse such files instead, as the converter does on its own;
  strict copies are cached separately (`...-strict.h5`), so a strict run never uses a
  lenient copy. Files that cannot be converted in either mode, such as two animals given
  the same identity in one frame or one track shared by two animals, are always refused.
  The variable applies to projects too.

A pose file that cannot be opened (for example a legacy file the converter refuses) ends
`jabs-classify` with an error naming the file and the reason, and a nonzero exit status.

### Train Command

```text
usage: jabs-classify train [-h] [-j N] training_file out_file

positional arguments:
  training_file   Training h5 file exported by JABS
  out_file        output filename

options:
  -h, --help      show this help message and exit
  -j, --n-jobs N  Maximum number of CPU threads for classifier training and
                  prediction. Defaults to all available cores; set it when
                  sharing a machine, such as an HPC node (e.g. -j
                  $SLURM_CPUS_PER_TASK).
```

`jabs-classify train` trains whichever classifier type is recorded in `training_file`.

The trained classifier is saved to `out_file`, an HDF5 file (conventionally `.h5`) that can be copied to another computer and used there without retraining. See [Using a classifier on another computer](#using-a-classifier-on-another-computer).

> Note: XGBoost may be unavailable on macOS if `libomp` isn't installed, and CatBoost and LightGBM are only available when JABS is installed with the `extra-classifiers` extra. See `jabs-classify classify --help` output for the list of classifiers supported in the current execution environment, and see [Choosing a Classifier Type](classifier-types.md).

> Note: `--fps` is deprecated and ignored (a warning is logged). Speed and velocity features are scaled from "per frame" to "per second" with the frame rate recorded in the pose file, or 30 when the file records none.

### Limiting CPU use on shared machines

`jabs-classify classify`, `jabs-classify train`, `jabs-cli cross-validation` and `jabs-cli evaluate` train and run classifiers on all available CPU cores. On a machine shared with other jobs, such as an HPC node, pass `-j N` (or `--n-jobs N`) to limit classifier training and prediction to `N` threads, for example the job's allocation under SLURM:

```bash
jabs-classify classify -j "$SLURM_CPUS_PER_TASK" --classifier model.h5 \
    --input-pose video_pose.h5 --out-dir results/
```

The limit also applies to a classifier loaded with `--classifier`: it predicts with this run's thread count, whatever count it was trained with.

### Using a classifier on another computer

A trained classifier is one file, whether it was saved by `jabs-classify train`, by the
GUI in the project's `jabs/classifiers/` directory, or with **File→Export Classifier**.
Copy it to the other computer and pass it to `--classifier`:

```bash
jabs-classify classify --classifier Grooming.h5 \
    --input-pose video_pose.h5 --out-dir results/
```

This works for every classifier type, binary and multi-class. The other computer can have
a different operating system, processor, Python version, library versions or JABS release.
Three things must match:

- **File format.** JABS releases that save classifiers as `.pickle` files cannot read these `.h5` files. Update JABS there.
- **Feature version.** Both JABS installations must compute the same [feature version](features.md). Otherwise the classifier is refused and has to be retrained.
- **Classifier type.** CatBoost and LightGBM classifiers need JABS installed with the `extra-classifiers` extra on both computers.

The file holds the model itself, the feature and behavior names, and the training
settings, which [`jabs-cli classifier-info`](#jabs-cli-classifier-info) prints. It contains
no training data, and opening it does not run code. When JABS loads
a classifier, it first checks that the model reproduces predictions stored in the file,
and refuses it if it does not.

Earlier JABS releases saved classifiers as Python pickles (`.pickle`). JABS still loads
those where the library versions match the ones that wrote them, and replaces a project's
pickle the next time the classifier is trained. To convert one without retraining, use
[`jabs-cli export-classifier`](#jabs-cli-export-classifier). A pickle can run code when it
is opened, so only load pickles from people you trust. `jabs-classify classify
--no-pickle` refuses them, and JABS never opens a file named `.h5` as a pickle.

## jabs-features

**Deprecated.** `jabs-features` has been replaced by [`jabs-cli compute-features`](#jabs-cli-compute-features). The command still works, but it prints a deprecation warning, translates its arguments, and runs `jabs-cli compute-features` for you. Update existing pipelines to call the new command directly.

The legacy options map onto the new command as follows:

| `jabs-features` | `jabs-cli compute-features` |
| --- | --- |
| `--pose-file` | `--pose-file` (unchanged) |
| `--pose-version` | Ignored. The features computed follow what the pose file contains. |
| `--feature-dir` | `--feature-dir` (unchanged) |
| `--use-cm-distances` | Not needed. Distances default to cm when the pose file provides a pixel-to-cm scale. Omitting `--use-cm-distances` maps to `--use-pixel-distances`, preserving the legacy pixel default. |
| `--window-size N` | `-w N` (repeatable for multiple window sizes) |
| `--fps` | Ignored, with a deprecation warning. The frame rate is read from the pose file. |
| `--use-pose-hash` | `--use-pose-hash` (unchanged) |

## jabs-cli

`jabs-cli` is a command line interface that provides access to multiple JABS command line tools. To get a listing of current commands, run:

```bash
jabs-cli --help
```

```bash
Usage: jabs-cli [OPTIONS] COMMAND [ARGS]...

  JABS CLI.

Options:
  --verbose  Enable verbose output.
  --help     Show this message and exit.

Commands:
  behavior-tables        Write bout and binned summary tables of one video's behavior predictions.
  classifier-info        Print what a trained classifier is and how it was trained, as JSON.
  compute-features       Compute and cache JABS features for a pose file.
  convert-from-sleap     Convert SLEAP tracking to a JABS pose file.
  convert-parquet        Convert a parquet pose table to a JABS pose file.
  convert-to-nwb         DEPRECATED: use jabs-pose-file convert-to-nwb.
  cross-validation       Run leave-one-group-out cross-validation for a JABS project.
  draw-path              Draw where each identity went in a video over its first frame.
  evaluate               Evaluate a trained JABS classifier against a densely labeled JABS project.
  export-classifier      Convert a classifier pickle from an earlier JABS release to a portable file.
  export-training        Export training data for a JABS project directory.
  export-video           Export a copy of a video with the JABS pose overlay drawn on every frame.
  labels                 Read, change, migrate and check a JABS project's labels.
  link-nwb-video         DEPRECATED: use jabs-pose-file link-nwb-video.
  merge                  Merge one JABS project into another.
  merge-behavior-tables  Merge the behavior tables of many videos into one table per behavior.
  postprocess            Apply a postprocessing pipeline to an existing JABS prediction HDF5 file.
  prune                  Prune unused videos from a JABS project directory.
  rename-behavior        Rename a behavior in a JABS project.
  sample-frames          Sample frames from a JABS project filtered by a behavior label.
  sample-pose-intervals  Sample contiguous intervals from a batch of JABS pose and video files.
  update-labels          Update a JABS project in place to replace labels with labels remapped from another project.
  update-pose            Update a JABS project in place to use an updated pose set while remapping labels.
```

`jabs-cli convert-to-nwb` is deprecated: it logs a warning and runs
`jabs-pose-file convert-to-nwb`, which takes the same arguments and options. For full
documentation of NWB conversion, including output modes, subjects and session metadata
JSON formats, and NWB file structure, see [NWB Export](nwb-export.md).
`jabs-cli link-nwb-video` is deprecated the same way, in favor of
`jabs-pose-file link-nwb-video`. To add the videos to NWB files before uploading them to
DANDI, see [Link the videos](nwb-export.md#3-link-the-videos).

To get help for a specific command, run:

```bash
jabs-cli <command> --help
```

## jabs-cli labels

Read, change, migrate and check a project's labels. The commands that change labels need a project in label format 2 (see [Who Made Each Label](labeling.md#who-made-each-label)).

```text
jabs-cli labels list <project> [--video V] [--behavior B] [--editor NAME] [--agent NAME] [--runs] [--json]
jabs-cli labels blame <project> <video> --behavior B --identity I [--frames START-END]
jabs-cli labels summary <project>
jabs-cli labels export <project> --format {v1,jsonl,csv} --out PATH
jabs-cli labels set <project> --video V --identity I --behavior B --start S --end E [--value not-behavior]
jabs-cli labels clear <project> --video V --identity I --behavior B --start S --end E
jabs-cli labels apply <project> --edits edits.jsonl
jabs-cli labels remove <project> --by-agent NAME | --by-editor NAME | --ai-only
jabs-cli labels confirm <project> --video V [--proposals-of NAME]
jabs-cli labels reassign <project> --from OLD --to NEW
jabs-cli labels migrate <project> [--assume-editor NAME]
jabs-cli labels check <project> [--fix]
jabs-cli labels git-setup [<repository>]
```

Every command that changes labels takes `--editor` (by default `JABS_EDITOR`, the Labeler name set in the GUI, then your user name) and `--agent` (by default `JABS_AGENT`). An AI assistant running these commands should name itself with `--agent`, such as `--agent claude-code/claude-opus-5-5`; its labels are then proposals that a person can accept or remove. When a command sees that it runs in an assistant's shell (Claude Code sets `CLAUDECODE=1`, for example) and no agent is named, it refuses to change labels unless given `--as-human`. An assistant's change skips frames a person labeled unless given `--overwrite-human`, and says how many it skipped. `labels reassign` changes whose name is on a person's labels, so an assistant can only run it with `--overwrite-human`. `labels set` and `labels apply` refuse a behavior the project does not have.

`labels export --format v1` leaves out a video whose labels were made against another pose file, because a format 1 file can't say so. `labels export`, `labels remove` and `labels reassign` go on after a video they can't handle, name it, and exit with status 1.

`apply` reads a JSON list or JSON Lines file of edits, each with a `video` key, such as `{"video": "v.mp4", "op": "set", "behavior": "grooming", "identity": 0, "start": 10, "end": 20, "value": "behavior"}`. Every edit is checked before anything is saved.

`export --format v1` writes format 1 files for tools that still read that format, such as JABS-postprocess.

To track a project's labels in git, run `jabs-cli labels git-setup` once in each clone. It registers a merge driver that merges label files frame by frame, so two people's work on the same video merges without conflicts unless they changed the same frames.

`export-training`, `cross-validation` and `evaluate` leave out AI labels no person has confirmed. Their `--agents {include,exclude,only}`, `--only-editor`, `--exclude-editor` and `--exclude-legacy` options choose which labels to use, and they print how many labels came from each source.

## jabs-cli classifier-info

The `jabs-cli classifier-info` command prints what a trained classifier is and how it was
trained, as JSON. It does not load the model, so it also describes a classifier this JABS
installation cannot use. With `--verify` it loads the model too, and checks that it works
here: a pipeline can use this to check a classifier once, before any video is processed.

**Usage:**

```bash
jabs-cli classifier-info [--verify] <classifier>
```

- `<classifier>`: An `.h5` file saved by the GUI or by `jabs-classify train`. Required. Pickles from earlier releases are refused without being opened; they have to be [converted](#jabs-cli-export-classifier) first.
- `--verify`: Also load the model and check that it reproduces the predictions stored in the file. If this JABS installation cannot use the classifier, for example because of its feature version or a missing package, the command prints the reason and exits with a nonzero status.

**Example output:**

```json
{
  "behavior_names": ["Rearing (supported)"],
  "prediction_name": "Rearing_supported",
  "classifier_mode": "binary",
  "classifier_type": "XGBoost",
  "feature_version": 21,
  "jabs_feature_version": 21,
  "settings": {
    "cm_units": true,
    "segmentation": false,
    "social": true,
    "static_objects": {"corners": true, "food_hopper": false, "lixit": false},
    "window_size": 60
  },
  "training": {
    "seed": 42,
    "labeled_frames": {"not_behavior": 5210, "behavior": 1874},
    "videos": 12,
    "identities": 31,
    "training_file_hash": "0b1f4d1c0f0f2f6f3f0c4a5b8e6d7c9a1b2c3d4e"
  },
  "app_version": "0.55.0",
  "library_versions": {"xgboost": "2.1.4"}
}
```

- `feature_version` is the feature version the classifier was trained with, and `jabs_feature_version` the one this JABS installation computes. They must be equal to use the classifier.
- `settings` holds every setting the classifier was trained with; the example is shortened. `cm_units` is `true` for distances in cm and `false` for pixels.
- `prediction_name` is the name of the group that `jabs-classify` writes the classifier's predictions under. It can differ from the behavior name, which may hold characters that are not used in file names.
- `training` is what the classifier was trained on, or `null` where that is not known. `labeled_frames` counts the labeled frames of each class before any balancing. `videos`, `identities` (animals, counted separately in each video) and `training_file_hash` are recorded when `jabs-classify train` trains from an exported training file, and the first two only if the file was exported with cross-validation grouped by individual animal.
- `classifier_mode` is `binary` or `multiclass`. A multi-class classifier lists all its behaviors in `behavior_names`.

## jabs-cli export-classifier

The `jabs-cli export-classifier` command converts a classifier pickle saved by an earlier
JABS release to the portable file current releases save, without retraining. Classifiers
trained with a current release need no conversion; see
[Using a classifier on another computer](#using-a-classifier-on-another-computer).

**Usage:**

```bash
jabs-cli export-classifier [--outfile OUTFILE] <classifier>
```

- `<classifier>`: The `.pickle` file to convert. Required. Run the command where the pickle still loads, with the library versions that wrote it. A classifier trained with another feature version has to be retrained instead.
- `--outfile`: File to write. Defaults to `<classifier>` with the suffix `.h5`, unless that file already exists.

**Example:**

```bash
jabs-cli export-classifier my_project/jabs/classifiers/Grooming.pickle
```

## jabs-cli export-video

The `jabs-cli export-video` command writes a copy of a video with the JABS pose
overlay drawn on every frame. It is the batch equivalent of the GUI's
**File→Export Video with Overlays**, and renders with the same code, so the
output matches what the player shows.

It works on any video and pose file pair and does not need a JABS project. The
GUI's label and prediction markers have no equivalent here: labels and
predictions live inside a JABS project, which this command does not take.

**Usage:**

```bash
jabs-cli export-video [OPTIONS] <video_path>
```

- `<video_path>`: Path to the video to render. Required.
- `--output`, `-o`: Output video path. Defaults to `<video>_overlay.mp4` beside the source video.
- `--pose-file`: Pose file to use. Defaults to the `<video>_pose.h5` file beside the video, else the highest-version `<video>_pose_est_v*.h5`.
- `--segmentation` / `--no-segmentation`: Whether to include segmentation contours alongside the pose skeleton. Defaults to `--segmentation`. Segmentation needs a pose file that actually contains it: version 6 or newer *and* generated with segmentation, which is optional even in v6+. When the pose file has none, the command reports that and exports the pose overlay only. Use `--no-segmentation` to get a pose-only video from a file that does have it.
- `--landmarks` / `--no-landmarks`: Whether to include the arena landmarks (corners, lixit and food hopper) that pose v5+ files can record. Defaults to `--no-landmarks`. Ignored when the pose file records none.
- `--codec`: FourCC codec for the output. By default the export uses `avc1` (H.264), which produces much smaller files, and falls back to `mp4v` when this OpenCV build lacks H.264. Naming a codec uses only that codec, and the export fails if the writer cannot be opened with it.
- `--force`, `-f`: Overwrite the output file if it already exists.
- `--cache-dir <DIR>`: Keep the conversion of a legacy pose file in `<DIR>` for later runs. By default it is converted into a temporary directory removed when the command finishes (see [Legacy pose files and the conversion cache](#legacy-pose-files-and-the-conversion-cache)).

**Examples:**

```bash
# pose + segmentation, written to clip_overlay.mp4 beside the source
jabs-cli export-video /data/videos/clip.avi

# pose only, to a chosen path
jabs-cli export-video /data/videos/clip.avi -o /tmp/pose_only.mp4 --no-segmentation
```

Every identity is drawn the same way, at full opacity. Unlike the live player, an
export has no active identity, so no animal is singled out.

## jabs-init

The `jabs-init` command initializes a JABS project directory and computes features for all videos in parallel. This is much faster than computing features through the GUI during training. It also validates the project directory and can accept a metadata file describing the project and videos.

**Usage:**

```bash
jabs-init <project_dir> [--metadata <metadata.json>] [--force] [--processes <N>]
          [-w WINDOW_SIZE] [--cache-format {hdf5,parquet}] [--skip-feature-generation]
          [--timing-report <report.md> [--timing-top-n <N>]]
```

- `<project_dir>`: Path to the JABS project directory containing video and pose files.
- `--metadata <metadata.json>`: Optional path to a JSON metadata file describing the project and videos.
- `--force`: Recompute features even if cache files already exist.
- `--processes <N>`: Number of parallel workers to use for feature computation. If omitted, this defaults to the logical CPU count.
- `-w WINDOW_SIZE`: Window size(s) to pre-compute. Can be repeated (e.g. `-w 2 -w 5`). Defaults to 5 if omitted.
- `--cache-format {hdf5,parquet}`: Feature cache storage format. If omitted, the existing project setting is preserved. New projects default to `parquet`; projects created before this option existed default to `hdf5`. Pass `--cache-format` explicitly only when you want to change or set the format — use `--force` alongside it to rewrite existing cache files in the new format.
- `--skip-feature-generation`: Validate and initialize the project without computing features.
- `--timing-report <report.md>`: Write a Markdown report listing how long each feature took to compute, sorted from slowest to fastest. Times are summed across all identities, worker processes, and window sizes. Features loaded from the cache are not timed, so combine with `--force` to time every feature.
- `--timing-top-n <N>`: Only list the `N` slowest features in the timing report. Requires `--timing-report`.

**Examples:**

```bash
# Initialize a project with default settings (Parquet cache, window size 5)
jabs-init /path/to/project

# Initialize with metadata, 8 workers, and explicit window sizes
jabs-init /path/to/project --metadata project_metadata.json --processes 8 -w 2 -w 5

# Migrate an existing HDF5 cache to Parquet (recomputes all features)
jabs-init /path/to/project --cache-format parquet --force

# Recompute all features and report the 10 slowest
jabs-init /path/to/project --force --timing-report feature_timing.md --timing-top-n 10
```

See the [Project Setup Guide](project-setup.md#initialization-jabs-init) for a brief overview and [Feature Cache Format](project-setup.md#feature-cache-format) for migration guidance.

## jabs-cli compute-features

The `jabs-cli compute-features` command computes and caches JABS features for a single pose file, without requiring a JABS project. This is intended for batch and HPC pipelines that process pose files individually. It replaces the deprecated [`jabs-features`](#jabs-features) script.

**Usage:**

```bash
jabs-cli compute-features --pose-file <POSE_FILE> --feature-dir <FEATURE_DIR> [--use-pixel-distances]
                          [-w WINDOW_SIZE] [--use-pose-hash]
                          [--cache-format {hdf5,parquet}] [--force] [--cache-dir <DIR>]
```

- `--pose-file <POSE_FILE>`: Pose file to compute features for, a unified `*_pose.h5` or a legacy `*_pose_est_v<N>.h5` file. The features computed follow what the file contains (a format that can hold more than one animal, legacy v3+ or a unified file with more than one slot, for social features, segmentation for segmentation features, static objects for landmark features).
- `--feature-dir <FEATURE_DIR>`: Directory to write output features.
- `--use-pixel-distances`: Force pixel distance units. By default, cm units are used when the pose file provides a pixel-to-cm scale, and pixel units otherwise.
- `-w`, `--window-size <N>`: Window size for window features. Repeat to compute multiple window sizes (e.g. `-w 5 -w 10`). Omit to compute per-frame features only.
- `--fps <FPS>`: Deprecated and ignored (a warning is logged). Time-based features are scaled from "per frame" to "per second" with the frame rate recorded in the pose file, or 30 when it records none.
- `--use-pose-hash`: Include the pose file hash as a subdirectory level in the feature cache path (e.g. `<feature-dir>/<video>/<pose-hash>/<identity>`). Use this when building a shared feature cache for multiple pipelines where video filenames may collide.
- `--cache-format {hdf5,parquet}`: Storage format for the feature cache. Default: `parquet`.
- `--force`: Recompute features and overwrite the cache even when a valid cache exists.
- `--cache-dir <DIR>`: Keep the conversion of a legacy pose file in `<DIR>` for later runs. By default it is converted into a temporary directory removed when the command finishes (see [Legacy pose files and the conversion cache](#legacy-pose-files-and-the-conversion-cache)).

**Examples:**

```bash
# Per-frame features only
jabs-cli compute-features --pose-file session_pose_est_v6.h5 --feature-dir /path/to/features

# Per-frame plus two window sizes
jabs-cli compute-features --pose-file session_pose_est_v6.h5 --feature-dir /path/to/features \
    -w 5 -w 10

# Shared cache across pipelines, forcing recomputation
jabs-cli compute-features --pose-file session_pose_est_v6.h5 --feature-dir /shared/features \
    --use-pose-hash --force
```

## jabs-cli draw-path

The `jabs-cli draw-path` command shows where each animal went in a video, over the
video's first frame, and writes it as a PNG: either the path it took or a heat map of
where it spent its time. It works on any video and pose file pair and does not need a
JABS project.

**Usage:**

```bash
jabs-cli draw-path --pose-file <POSE_FILE> --video <VIDEO> --output <IMAGE.png>
                   [--point <POINT>] [--style {path,heatmap}] [--per-identity]
                   [--force] [--cache-dir <DIR>]
```

- `--pose-file <POSE_FILE>`: Pose file to draw the paths from, a unified `*_pose.h5` or a legacy `*_pose_est_v<N>.h5` file.
- `--video <VIDEO>`: The pose file's video. Its first frame is the background, and its frame count must match the pose file's.
- `--output`, `-o <IMAGE.png>`: PNG file to write. Missing parent directories are created.
- `--point <POINT>`: The point to trace. `hull-centroid` (the default) is the centroid of the convex hull of the animal's keypoints other than the mid and tip of the tail, which is where the GUI places an identity's label on frames without segmentation (on frames with segmentation, the GUI uses the center of the segmentation mask instead). Any keypoint can be traced instead, by its lowercase name: `nose`, `left_ear`, `right_ear`, `base_neck`, `left_front_paw`, `right_front_paw`, `center_spine`, `left_rear_paw`, `right_rear_paw`, `base_tail`, `mid_tail` or `tip_tail`.
- `--style {path,heatmap}`: What to draw. `path` (the default) draws the line the traced point followed. `heatmap` colors the frame by how much time the traced point spent at each spot, from dark purple through red to pale yellow (the most), using the perceptually uniform *inferno* colormap. Where no time was spent the overlay is clear, so the video shows through.
- `--per-identity`: Write one image per identity instead of one image covering every identity. Each is named `<output stem>_<identity>.png`, beside `--output`; for example, `-o paths/clip_path.png` writes `paths/clip_path_0.png`, `paths/clip_path_1.png`, and so on. `--output` itself is not written.
- `--force`, `-f`: Overwrite output files that already exist.
- `--cache-dir <DIR>`: Keep the conversion of a legacy pose file in `<DIR>` for later runs. By default it is converted into a temporary directory removed when the command finishes (see [Legacy pose files and the conversion cache](#legacy-pose-files-and-the-conversion-cache)).

Each identity is drawn in its own color, and an identity keeps that color in both
output modes. A frame where the traced point is missing (the animal is absent, the
keypoint was not detected, or too few keypoints were detected to form a hull) breaks
the path: the line stops there and starts again where the point next appears, instead
of jumping across the gap.

A heat map counts the frames the traced point spent on each pixel, blurs the counts
so that the area around where the animal was shows as warm, not just the exact
pixels it crossed, and colors the result on a square-root scale. The top of the scale
is the 99th percentile of the visited area's time, not its single most-visited spot,
because animals rest: in a long session, the spot where a mouse sleeps can hold more
time than the rest of the arena put together, so a scale topped at that spot would
show it bright and everything else the same dark color. Instead the top 1% of the
visited area, usually where the animal rested, saturates at the brightest color, and
the square root spreads the rest over the scale. (A log scale compresses too much:
after an hour of exploring, nearly the whole floor ends up near its top.) The colors
are relative to the image's own visited area, so they cannot be compared between
images. Frames
where the traced point is missing add no time. Without `--per-identity`, every
identity's time is pooled into one heat map.

The overlay fades to clear where the time spent drops below 1/100 of the top of the
scale, and is fully clear where no time was spent. The fade gives the
edge of the visited area a soft boundary; below 1/100, the faintest colors are
partly tinted by the video beneath. Anything the animals never went near, such as the area
outside the arena or the bedding in a part of the cage they avoided, stays visible
as it is in the video.

A heat map image has a legend below the video frame: a color bar from "no time" to
"most time", captioned "time spent (square-root scale)". The bar's "no time" end fades onto a
checkerboard, the usual sign for transparency. The image is therefore taller than
the video; the frame itself is unchanged in size.

**Examples:**

```bash
# every identity's path in one image, tracing the hull centroid
jabs-cli draw-path --pose-file clip_pose.h5 --video clip.mp4 -o clip_path.png

# one image per identity, tracing the nose
jabs-cli draw-path --pose-file clip_pose.h5 --video clip.mp4 -o clip_path.png \
    --point nose --per-identity

# a heat map of where the animals spent their time
jabs-cli draw-path --pose-file clip_pose.h5 --video clip.mp4 -o clip_heatmap.png \
    --style heatmap
```

## jabs-cli update-pose

The `jabs-cli update-pose` command updates an existing JABS project to use updated pose files for the same videos while remapping existing labels onto the updated poses. This is intended for keeping labels when pose files have been regenerated or otherwise updated.

**Usage:**

```bash
jabs-cli update-pose <project_dir> <updated_pose_dir> [--match-by {auto,segmentation,bbox}] [--min-mask-iou <FLOAT>] [--min-iou-thresh <FLOAT>] [--split-blocks | --no-split-blocks] [--min-run-frames <N>] [-p <N>] [--verbose] [--annotate-failures] [--drop-timeline-annotations] [--skip-feature-gen] [--tolerate-orphan-identities]
```

- `<project_dir>`: Path to the JABS project to update in place.
- `<updated_pose_dir>`: Directory containing updated pose files for the project videos. For each video, the pose file JABS would pick is used: the unified `<video>_pose.h5` if present, otherwise the highest-version legacy `<video>_pose_est_v<N>.h5`. Every video must resolve to the same format (all unified files, or all legacy files of one version), and the pose files must include bounding boxes. Only the picked file is copied into the project.
- `--match-by {auto,segmentation,bbox}`: Which score decides each label block's identity (see [Identity matching](#identity-matching-for-label-remapping)). Default: `auto`.
- `--min-mask-iou <FLOAT>`: Minimum acceptable median segmentation mask IoU for a match decided by segmentation. Blocks below this threshold are skipped. Default: `0.5`.
- `--min-iou-thresh <FLOAT>`: Minimum acceptable median bounding box IoU for a match decided by bounding boxes. Blocks below this threshold are skipped. Default: `0.5`.
- `--split-blocks` / `--no-split-blocks`: Split a label block where its best-matching identity changes (default), or assign each whole block to one identity.
- `--min-run-frames <N>`: When splitting, fold parts shorter than `N` frames into a neighboring part. Default: `3`.
- `-p`, `--processes <N>`: Number of worker processes used to check pose files and remap videos in parallel (and, for `update-pose`, to regenerate features). Defaults to the logical CPU count; `1` processes videos one at a time. Each video's messages are printed together, in video order.
- `--verbose`: Print successful label remap assignments, with both match scores, in addition to warnings.
- `--annotate-failures`: Add timeline annotations to the project for blocks whose label remap fails, blocks that were split across identities, and blocks where segmentation and bounding boxes pick different identities.
- `--drop-timeline-annotations`: Discard existing timeline annotations from the source project instead of copying or remapping them.
- `--skip-feature-gen`: Skip automatic feature regeneration after a successful pose update.
- `--tolerate-orphan-identities`: Continue past orphan-identity references in the live project's annotations (warn instead of erroring at preflight). Affected `(identity, behavior)` pairs are skipped during remap; all other labels are remapped normally. By default the command aborts at preflight when orphans are detected.

Before modifying the project, the command validates the updated pose files (and the current pose file of each labeled video, which its labels are remapped from; an unlabeled video's current pose file is not opened, so an unusable one can be replaced). Validation reads each pose file's frame count, identities, bounding boxes and model metadata without converting a legacy file; model metadata that is not a JSON object is an error. The staged update then converts each replacement (and each labeled video's current pose file) once and stops, before any pose file, label or setting of the project is changed, if any of them cannot be converted or opened. It then runs the pose update and label remap in disposable staging projects, and creates a timestamped backup zip under `<project_dir>/.backup`. By default, existing timeline annotations are also carried forward: video-level annotations are copied as-is, and identity-scoped annotations are remapped by the same interval-matching logic used for label blocks. Use `--drop-timeline-annotations` if you want to discard existing timeline annotations instead. Only after the staged pose update succeeds are annotations, project metadata, and pose files copied back into the project.

**Orphan identity check.** Preflight rejects projects whose annotation files reference identity indices that the corresponding pose file no longer supplies — typically a sign the pose was regenerated with fewer identities, leaving stale label entries that can no longer be matched against pose data. The command lists every offending video and identity, then exits without modifying anything. Clean up the affected annotation files (drop the orphan identity entries from each `.json`) and re-run, or pass `--tolerate-orphan-identities` to warn-and-skip the affected entries instead of aborting.

After a successful live pose update, features are regenerated automatically only when `--skip-feature-gen` is not passed and the existing `jabs/project.json` already contains explicit `window_sizes`. If the project file has no `window_sizes` entry, there is nothing to regenerate and feature generation is skipped. If you want more control over feature regeneration, use `--skip-feature-gen` and run `jabs-init` manually, or generate features from the GUI.

**Example:**

```bash
jabs-cli update-pose /path/to/project /path/to/updated_pose_dir --min-iou-thresh 0.5
```

If instead you want to import labels from another JABS project while keeping the target's pose untouched, see [`jabs-cli update-labels`](#jabs-cli-update-labels).

In a project in label format 2 (see [Who Made Each Label](labeling.md#who-made-each-label)), every remapped frame keeps who labeled it, and the labels record the new pose file's hash. The notes the command adds to the timeline, such as `behavior-remap-failed`, are attributed to the agent `jabs-cli/update-pose` acting for the person who ran it. If another program saves a video's labels while the command runs, that video keeps those labels and its old pose file, the command says so, and it exits with an error after updating the other videos.

### Identity matching for label remapping

`update-pose` and `update-labels` move each block of labels (a contiguous run of behavior or not-behavior frames for one identity) to the identity in the other pose file that overlaps it best over the block's frames. Two scores are computed for every candidate identity:

- **mask IoU**: the median, over frames where both identities have a segmentation mask, of the intersection over union of their filled segmentation contours.
- **bbox IoU**: the median, over frames where both identities have a bounding box, of the intersection over union of their bounding boxes.

With `--match-by auto` (the default), the mask IoU decides when both identities have masks on any frame of the block, and the bbox IoU decides otherwise. Masks follow the mouse's actual outline, so they separate animals that are close together better than bounding boxes do. `--match-by segmentation` uses only masks (blocks without masks are skipped), and `--match-by bbox` uses only bounding boxes. Each score has its own threshold: `--min-mask-iou` and `--min-iou-thresh`.

**Splitting blocks.** A new pose file can hand one animal from one identity to another partway through a labeled block, for example after a segmentation failure splits one mouse into two. By default, the match is therefore made frame by frame: on each frame, every candidate identity is scored (a candidate with no mask or box on that frame scores 0), the block is split into runs where the best-scoring identity stays the same, and runs shorter than `--min-run-frames` are folded into a neighboring run so brief flickers do not fragment the block. Each run is checked against the threshold and written on its own. Split blocks are reported on a `SPLIT:` line, and with `--annotate-failures` they get a `remap-split` timeline annotation. A block split into more than 4 parts also gets a warning and, with `--annotate-failures`, a `remap-ambiguous-split` annotation instead: its best match keeps changing, which usually means overlapping animals rather than a clean identity handoff, so it is worth reviewing. Identity-scoped timeline annotations are split the same way. Use `--no-split-blocks` to assign each whole block to the single identity with the best median score.

When both scores are available and choose different identities, the command warns and uses the deciding score. With `--annotate-failures`, it also adds a `remap-metric-disagreement` timeline annotation over the block so it can be reviewed. Use `--verbose` to print both scores for every match.

## jabs-cli update-labels

The `jabs-cli update-labels` command is the inverse of [`update-pose`](#jabs-cli-update-pose): instead of keeping the target's labels and replacing its pose, it keeps the target's pose and replaces its labels with labels imported from another JABS project. The source project provides both the labels and the pose used for IoU-based identity matching.

**Usage:**

```bash
jabs-cli update-labels <project_dir> <source_project_dir> [--match-by {auto,segmentation,bbox}] [--min-mask-iou <FLOAT>] [--min-iou-thresh <FLOAT>] [--split-blocks | --no-split-blocks] [--min-run-frames <N>] [-p <N>] [--verbose] [--annotate-failures] [--drop-timeline-annotations] [--tolerate-orphan-identities]
```

- `<project_dir>`: Path to the target JABS project whose labels will be replaced in place. The target's pose is unchanged. If `<project_dir>` is a directory of videos + pose files with no `jabs/` subdirectory, a minimal JABS project is scaffolded automatically — features are not generated, so you may want to run `jabs-init` separately afterwards.
- `<source_project_dir>`: Path to a JABS project providing the replacement labels and the pose used for IoU matching. Must already be a valid JABS project; every source-labeled video must also exist in the target.
- `--match-by {auto,segmentation,bbox}`: Which score decides each label block's identity (see [Identity matching](#identity-matching-for-label-remapping)). Default: `auto`.
- `--min-mask-iou <FLOAT>`: Minimum acceptable median segmentation mask IoU for a match decided by segmentation. Blocks below this threshold are skipped. Default: `0.5`.
- `--min-iou-thresh <FLOAT>`: Minimum acceptable median bounding box IoU for a match decided by bounding boxes. Blocks below this threshold are skipped. Default: `0.5`.
- `--split-blocks` / `--no-split-blocks`: Split a label block where its best-matching identity changes (default), or assign each whole block to one identity.
- `--min-run-frames <N>`: When splitting, fold parts shorter than `N` frames into a neighboring part. Default: `3`.
- `-p`, `--processes <N>`: Number of worker processes used to remap videos in parallel. Defaults to the logical CPU count; `1` remaps videos one at a time. Each video's messages are printed together, in video order.
- `--verbose`: Print successful label remap assignments in addition to warnings.
- `--annotate-failures`: Add timeline annotations to the target for blocks whose label remap fails. Annotations use the same `behavior-remap-failed` / `not-behavior-remap-failed` tags as `update-pose`; the description text distinguishes the originating operation.
- `--drop-timeline-annotations`: Discard source timeline annotations instead of copying or remapping them.
- `--tolerate-orphan-identities`: Continue past orphan-identity references in the source's annotations (warn instead of erroring at preflight). Affected `(identity, behavior)` pairs are skipped during remap; all other labels are imported normally. By default the command aborts at preflight when orphans are detected.

Before modifying the project, the command validates both inputs, runs the label remap in disposable staging projects, and creates a timestamped backup zip under `<project_dir>/.backup` covering `jabs/project.json`, annotations, and predictions (pose files are not touched). Labels are processed block by block, matched to the target's existing identities as described in [Identity matching](#identity-matching-for-label-remapping), and written to the staged destination label track. By default, source timeline annotations are also carried forward and remapped the same way as label blocks; use `--drop-timeline-annotations` to discard them.

Existing target labels for videos that the source does not cover are left untouched (per-video replace). Behaviors named in the source's `project.json` but not present in the target are merged into the target's `project.json` so the imported labels are usable in the GUI; behaviors already configured in the target keep their existing settings.

**Orphan identity check.** Preflight rejects the run if any source annotation file references identity indices that the source's own pose file no longer supplies. This typically means the source's pose was regenerated with fewer identities and the affected label entries are stranded — there is no source-side bounding-box data to anchor the IoU match against. The command lists every offending video and identity, then exits without modifying the target. Clean up the source annotation files (drop the orphan identity entries from each `.json`) and re-run, or pass `--tolerate-orphan-identities` to warn-and-skip the affected entries instead of aborting.

The target's pose is unchanged, so the feature cache stays valid and is **not** regenerated. Predictions are cleared because they are stale relative to the new labels; classifiers, the performance cache, and feature files are all left in place. If you need to retrain after a label import, run training from the GUI or via `jabs-classify`.

If a failure occurs after the live apply begins, the command prints the backup path plus cleanup and manual restore instructions instead of restoring automatically.

**Example:**

```bash
jabs-cli update-labels /path/to/target_project /path/to/source_project --min-iou-thresh 0.5
```

If instead you want to replace the target's pose while keeping its labels, see [`jabs-cli update-pose`](#jabs-cli-update-pose).

A source project in label format 2 cannot be copied into a target in label format 1, which cannot record who made each label: migrate the target first with `jabs-cli labels migrate`. Labels from a format 1 source arrive in a format 2 target as legacy labels.

## jabs-cli merge

The `jabs-cli merge` command merges a source JABS project into a destination JABS project. Videos, pose files, behaviors, and labels from the source project are imported into the destination project, which is modified in place. The source project is left unchanged.

Note: this command was previously the standalone `jabs-project-merge` script, which has been removed.

**Usage:**

```bash
jabs-cli merge <destination_project> <source_project> --merge-strategy <STRATEGY>
```

- `<destination_project>`: Path to the destination JABS project. This project is modified by importing videos and labels from the source project.
- `<source_project>`: Path to the source JABS project. Not modified.
- `--merge-strategy <STRATEGY>`: Required. How to resolve conflicting labels, i.e. frames labeled differently in both projects for the same video, identity, and behavior:
    - `behavior-wins`: Keep the label with the behavior annotation.
    - `not-behavior-wins`: Keep the label without the behavior annotation.
    - `destination-wins`: Keep the label from the destination project.

Videos present only in the source project are copied into the destination project along with their pose files, and behaviors defined only in the source project are added to the destination project's `project.json`. Labels for videos already in the destination project are merged annotation by annotation using the selected strategy.

Labels are merged only if both projects have the same pose for the video: the same coordinates for the same identities. Otherwise the video's labels are skipped, with a warning, because an identity could be a different animal in each project. The pose files themselves can differ, for example because each project converted the same file. The exception is a Parquet table that one project converted with an earlier release, to a `_pose_est_v8.h5` file: see [`jabs-cli convert-parquet`](#jabs-cli-convert-parquet). If a pose file cannot be used, only labels of identical pose files are merged, and only if they cover the same number of frames in both projects. A video is also skipped, with a warning, if its labels in either project name an identity that the pose file does not have, or cover a different number of frames than the pose file.

Both paths must already be valid JABS project directories, and they must be different directories.

**Example:**

```bash
jabs-cli merge /path/to/destination_project /path/to/source_project --merge-strategy destination-wins
```

## jabs-cli sample-frames

The `jabs-cli sample-frames` command extracts individual video frames as PNG images
from a JABS project, filtered to frames annotated with a specific behavior label.
The primary use case is building targeted training datasets for the keypoint/pose
model — particularly for behaviors where pose estimation quality is known to be
degraded.

**Usage:**

```bash
jabs-cli sample-frames --behavior <label> \
    (--num-frames N | --frames-per-bout N) \
    [--out-dir <path>] \
    <project_dir>
```

- `<project_dir>`: Path to the JABS project directory.
- `--behavior`: Behavior label name to sample frames for (required). Must match a behavior defined in the project. In multi-class projects, `None` samples frames labeled as the None (background) class.
- `--num-frames N`: Sample a total of N frames distributed uniformly at random across all labeled bouts in the project. Mutually exclusive with `--frames-per-bout`.
- `--frames-per-bout N`: Sample up to N frames from each individual labeled bout. If a bout contains fewer than N frames, all frames in that bout are used. Mutually exclusive with `--num-frames`.
- `--out-dir`: Directory to write PNG files. Defaults to the current working directory. Created (including intermediate directories) if it does not exist.

Exactly one of `--num-frames` or `--frames-per-bout` must be provided.

**Output filenames** follow the JABS GUI "Export Frame" convention:

```
{video_stem}_frame{frame_number:06d}.png
```

For example, frame 1234 from `session_2024.mp4` is written as `session_2024_frame001234.png`.

Frames are deduplicated across identities: if multiple identities overlap in the
same bout, each unique video frame is written only once.

**Examples:**

```bash
# Sample 200 frames total, distributed uniformly across all walking bouts
jabs-cli sample-frames --behavior walking --num-frames 200 /path/to/project

# Sample up to 10 frames from each individual walking bout
jabs-cli sample-frames --behavior walking --frames-per-bout 10 /path/to/project

# Write frames to a specific output directory
jabs-cli sample-frames --behavior walking --num-frames 100 \
    --out-dir /data/frames /path/to/project

# Sample None (background) frames from a multi-class project
jabs-cli sample-frames --behavior None --num-frames 200 /path/to/project
```

## jabs-cli sample-pose-intervals

The `jabs-cli sample-pose-intervals` command clips a contiguous interval from each
video and pose file in a batch, writing the results to an output directory. It is
useful for creating smaller representative subsets of large datasets for annotation
or testing. The pose file version is inferred automatically from the filename —
the highest version available for each video is used.

**Usage:**

```bash
jabs-cli sample-pose-intervals \
    --batch-file <batch.txt> \
    --root-dir <root_dir> \
    --out-dir <out_dir> \
    --out-frame-count <N> \
    [--start-frame <F>] \
    [--only-pose]
```

- `--batch-file`: Path to a plain-text file listing video filenames to process, one per line (see [Batch file format](#batch-file-format) below).
- `--root-dir`: Root directory. All filenames in the batch file are interpreted as relative to this directory.
- `--out-dir`: Output directory for clipped pose and video files. Created automatically if it does not exist.
- `--out-frame-count`: Number of frames in each clipped output. At 30 fps, 1800 ≈ one minute.
- `--start-frame`: 1-based start frame index. If omitted, a random start frame is chosen independently for each video.
- `--only-pose`: Write only the clipped pose HDF5 file; skip video output.

**Example:**

```bash
jabs-cli sample-pose-intervals \
    --batch-file batch.txt \
    --root-dir /data/videos \
    --out-dir /data/sampled \
    --out-frame-count 9000 \
    --start-frame 54000
```

### Batch file format

The batch file is a plain-text file with one video filename per line, relative to
`--root-dir`. Blank lines are ignored. Subdirectory separators (`/` or `\`) are
replaced with `+` in output filenames to keep the output directory flat.

```
experiment1/mouse_a.avi
experiment1/mouse_b.avi
experiment2/mouse_c.avi
```

For each video, the corresponding pose file is located beside the video the same
way JABS picks it: the unified `<stem>_pose.h5` if present, otherwise the
highest-version legacy `<stem>_pose_est_v<N>.h5`. Only legacy pose files can be
clipped: if the picked file is a unified file, the video is skipped with a warning,
even when a legacy file is also beside it. If no pose file is found the video is
skipped with a warning.

### Output files

For each successfully processed video, two files are written to `--out-dir`
(or one file with `--only-pose`):

- `<flat_video_name>_<start_frame>_pose_est_v*.h5` — clipped pose HDF5 file
- `<flat_video_name>_<start_frame>.avi` — clipped video (MJPEG, 30 fps)

where `<flat_video_name>` is the video filename with path separators replaced
by `+` and the extension removed, and `<start_frame>` is the 1-based index of
the first frame included in the clip.

### Dynamic object handling

Pose v7+ files may contain dynamic objects (e.g. fecal boli) stored as sparse
predictions indexed by `sample_indices` rather than by frame. When clipping:

- The last prediction strictly before the clip start is included and clamped to
  clip-relative frame 0, so the most recent pre-clip state is carried into the clip.
- All predictions whose `sample_indices` fall within `[start, stop)` are included
  and rebased by subtracting `start`.
- Predictions at or after `stop` are excluded.

If no predictions exist within or before the clip window, empty arrays are written
for that dynamic object.

## jabs-cli postprocess

The `jabs-cli postprocess` command applies a postprocessing pipeline to an
existing JABS prediction HDF5 file. It reads the raw predicted classes, runs the
configured pipeline stages, and writes the results back as
`predicted_class_postprocessed` datasets alongside the original predictions. The raw
predictions are never modified.

**Usage:**

```bash
jabs-cli postprocess PREDICTION_FILE \
    --config CONFIG_FILE \
    [--behavior BEHAVIOR] \
    [--output OUTPUT_FILE]
```

- `PREDICTION_FILE`: Path to the JABS prediction HDF5 file to process.
- `--config CONFIG_FILE`: Path to a JSON or YAML pipeline config file (see [Config file format](#config-file-format) below). Required unless `--list-behaviors` is used.
- `--behavior BEHAVIOR`: Restrict processing to a single named behavior. Required when the config file is a list of stages. When the config is a dict, filters to only the specified behavior.
- `--output OUTPUT_FILE`: Path for the output file. If omitted, the input file is updated in place.
- `--list-behaviors`: Print the behavior names present in the prediction file and exit. Useful for finding the correct behavior names to use in a config dict.

To inspect which behaviors are stored in a prediction file before writing a config:

```bash
jabs-cli postprocess /path/to/predictions.h5 --list-behaviors
```

**Examples:**

Apply a single-behavior pipeline (config is a list of stages):

```bash
jabs-cli postprocess /path/to/predictions.h5 \
    --config grooming_pipeline.json \
    --behavior grooming
```

Apply a multi-behavior pipeline and write to a new file:

```bash
jabs-cli postprocess /path/to/predictions.h5 \
    --config all_behaviors_pipeline.yaml \
    --output /path/to/predictions_postprocessed.h5
```

### Config file format

The config file is a JSON or YAML file in one of two formats.

#### List format (single behavior)

A top-level list of stage configurations applied in order to a single behavior.
`--behavior` is required when this format is used.

```json
[
  {
    "stage_name": "GapInterpolationStage",
    "parameters": {"max_interpolation_gap": 5}
  },
  {
    "stage_name": "BoutDurationFilterStage",
    "parameters": {"min_duration": 10},
    "enabled": true
  }
]
```

#### Dict format (multiple behaviors)

A top-level object mapping behavior names to lists of stage configurations.
Behavior names must match the safe names stored in the HDF5 file (special characters
are replaced with underscores). Use `--list-behaviors` to check the names in a file.

```json
{
  "grooming": [
    {"stage_name": "GapInterpolationStage", "parameters": {"max_interpolation_gap": 5}},
    {"stage_name": "BoutDurationFilterStage", "parameters": {"min_duration": 10}}
  ],
  "rearing": [
    {"stage_name": "BoutStitchingStage", "parameters": {"max_stitch_gap": 3}}
  ]
}
```

#### Stage schema

Each stage entry has the following fields:

| Field | Required | Description |
|---|---|---|
| `stage_name` | Yes | Name of the postprocessing stage class (see [Available stages](#available-stages) below). |
| `parameters` | Yes | Object of stage-specific parameters, or `null` if the stage takes no parameters. |
| `enabled` | No | Boolean; defaults to `true`. Set to `false` to skip the stage without removing it from the config. |

#### Available stages

| Stage name | Parameter | Description |
|---|---|---|
| `GapInterpolationStage` | `max_interpolation_gap` (int > 0) | Fill short gaps of no-prediction frames between behavior bouts. Gaps up to this length (inclusive) are filled in. |
| `BoutStitchingStage` | `max_stitch_gap` (int > 0) | Merge behavior bouts separated by short not-behavior gaps. Gaps up to this length (inclusive) are stitched over. |
| `BoutDurationFilterStage` | `min_duration` (int > 0) | Remove behavior bouts shorter than the specified duration (in frames). |

Stages are applied in the order they appear in the list. A typical pipeline runs
`GapInterpolationStage` or `BoutStitchingStage` before `BoutDurationFilterStage` so
that short gaps are merged prior to duration filtering.

## jabs-cli behavior-tables

The `jabs-cli behavior-tables` command turns one video's behavior predictions into
two CSV tables per behavior, in the layout the JABS-postprocess package's
`generate-tables` command wrote:

- `<prefix>_<behavior>_bouts.csv`: one row per bout per animal.
- `<prefix>_<behavior>_summaries.csv`: statistics per animal in fixed-size time bins.

The tables use the postprocessed predictions that [`jabs-cli postprocess`](#jabs-cli-postprocess)
writes, so run it first, or pass `--raw-predictions` to use the classifier's
predictions as they are. Only binary predictions are supported.

**Usage:**

```bash
jabs-cli behavior-tables PREDICTION_FILE \
    [--pose-file POSE_FILE] \
    [--feature-dir FEATURE_DIR] \
    [--config CONFIG_FILE] \
    [--behavior BEHAVIOR] \
    [--bin-size MINUTES] \
    [--start-time TIME] \
    [--out-dir OUT_DIR] \
    [--out-prefix PREFIX]
```

- `PREDICTION_FILE`: The JABS prediction file, `<video>_behavior.h5`.
- `--pose-file POSE_FILE`: The pose file the predictions came from, unified
  `*_pose.h5` or legacy `*_pose_est_v<N>.h5`. By default, the one beside the
  prediction file for the same video. Its frame rate times the bins.
- `--feature-dir FEATURE_DIR`: The `--feature-dir` given to
  [`jabs-cli compute-features`](#jabs-cli-compute-features). Adds the distance
  each animal traveled to both tables, from the Parquet feature cache in
  `<feature-dir>/<video>/<identity>/`. Distances are in cm when the pose file has a
  pixel-to-cm scale, otherwise in pixels; the cache must have been computed from
  this pose file with this version of JABS.
- `--config CONFIG_FILE`: The config given to `jabs-cli postprocess`. Its settings
  are recorded in each table's header, which is otherwise left empty. Without
  `--behavior`, the behaviors in the config are the ones tabled.
- `--behavior BEHAVIOR`: Write tables for this behavior only. By default, every
  behavior in `--config`, or else in the prediction file.
- `--raw-predictions`: Use the classifier's predictions, not the postprocessed ones.
  Cannot be combined with `--config`.
- `--bin-size MINUTES`: Length of the summary table's time bins (default 5).
- `--start-time TIME`: The recording start time, in ISO 8601 with a UTC offset or
  `Z`, such as `2026-12-11T19:51:59Z`. It is converted to UTC and overrides the
  timestamp in the video name.
- `--out-dir OUT_DIR`: Where to write the tables. By default, the prediction file's
  directory.
- `--out-prefix PREFIX`: Table file name prefix. By default, the video name.
- `--overwrite`: Replace existing tables.

**Example:**

```bash
jabs-cli postprocess LL1_2023-05-01_08-00-00_behavior.h5 --config postprocess.yaml
jabs-cli behavior-tables LL1_2023-05-01_08-00-00_behavior.h5 \
    --config postprocess.yaml \
    --feature-dir features \
    --out-dir tables
```

### Table file layout

Each file starts with a one-row header recording the behavior, the
postprocessing settings and the distance unit, followed by the table, so `pandas.read_csv(path, skiprows=2)`
reads the table:

```text
Behavior,Interpolate Size,Stitch Gap,Min Bout Length,Distance Unit
grooming,5,300,90,cm
exp_prefix,video_name,time,animal_idx,longterm_idx,start,duration,is_behavior,...
```

A header setting is 0 when its stage was not used, and empty when the settings
are unknown (no `--config`). `Distance Unit` is `cm` or `pixel`, and empty without
`--feature-dir`.

The video name gives two columns, as in JABS-postprocess: a name holding a
`YYYY-MM-DD_HH-MM-SS` recording time is split there, into `exp_prefix` (the part
before it) and the start time; a name without one is its own `exp_prefix`, with a
start time of 1970-01-01 00:00:00. `--start-time` replaces the start time but not
`exp_prefix`. A start time from `--start-time` is in UTC; one from the video name is
in whatever clock the recorder used.

### Bout table columns

| Column | Description |
|---|---|
| `exp_prefix`, `video_name` | The video. |
| `time` | The video's recording start time. |
| `animal_idx` | Identity index in the pose file. |
| `longterm_idx` | `animal_idx + 1`. |
| `start`, `duration` | First frame and length of the bout, in frames. |
| `is_behavior` | 1 behavior, 0 not behavior, -1 no prediction. Every frame is in one bout. |
| `distance` | Distance traveled during the bout, from the centroid speed (with `--feature-dir`). |
| `distance_threshold` | Like `distance`, counting only frames faster than 5 distance units per second. |
| `distance_seg` | Distance from the segmentation centroid speed; empty without segmentation. |

### Summary table columns

Bins start at the first frame of the video; the last bin ends with the video. A
bout that crosses a bin boundary is split between the bins, and each part counts
as the fraction of the bout it holds.

| Column | Description |
|---|---|
| `exp_prefix` | The video. |
| `longterm_idx` | Identity index in the pose file plus 1. |
| `time` | Start of the bin: the recording start time plus the bin's offset. |
| `time_no_pred`, `time_not_behavior`, `time_behavior` | Frames in the bin without a prediction, not behavior, and behavior. |
| `bout_behavior` | Behavior bouts in the bin, counting a split bout by its fraction. |
| `_stats_sample_count` | Behavior bouts and parts of bouts in the bin. |
| `avg_bout_duration`, `bout_duration_std`, `bout_duration_var` | Statistics of the behavior bout durations in frames, each bout weighted by its fraction in the bin. The deviation and variance need two bouts. |
| `latency_to_first_prediction`, `latency_to_last_prediction` | First behavior frame in the bin, and the frame after the last, counted from the start of the video. |
| `not_behavior_dist`, `behavior_dist` | Distance traveled in the bin's not behavior and behavior frames (with `--feature-dir`). |
| `behavior_dist_threshold`, `behavior_dist_seg` | `distance_threshold` and `distance_seg` in the bin's behavior frames. |

## jabs-cli merge-behavior-tables

The `jabs-cli merge-behavior-tables` command merges the tables
`jabs-cli behavior-tables` wrote for many videos into one table per behavior and
kind, like JABS-postprocess's `merge-multiple-tables`:

- `<prefix>_<behavior>_bouts_merged.csv`
- `<prefix>_<behavior>_summaries_merged.csv`

**Usage:**

```bash
jabs-cli merge-behavior-tables TABLES... [--out-dir OUT_DIR] [--out-prefix PREFIX] [--overwrite]
```

- `TABLES`: Table files, or directories standing for the `*_bouts.csv` and
  `*_summaries.csv` tables in them.
- `--out-dir OUT_DIR`: Where to write the merged tables (default: the current directory).
- `--out-prefix PREFIX`: Merged table file name prefix (default `merged`).
- `--overwrite`: Replace existing tables.

The tables of one behavior must have the same header and columns, so tables made
with different postprocessing settings, with distances in different units (cm and
pixels), or some with `--feature-dir` and some without, are never mixed. Rows keep the order of their tables, sorted by path.

## jabs-cli convert-from-sleap

The `jabs-cli convert-from-sleap` command converts SLEAP tracking (`.slp`) to a JABS pose file.
It needs the `sleap` extra; see [Optional Extras](optional-extras.md).

### Usage

```bash
jabs-cli convert-from-sleap INPUT.slp OUTPUT_pose.h5 [OPTIONS]
```

JABS finds a pose file by its name, so name the output after the video: `mice.mp4` needs
`mice_pose.h5`.

JABS recognizes a pose file by its contents, and the file records when it was converted.
Converting the same SLEAP file again therefore gives JABS a different pose file, and cached
features are recomputed. To avoid that, convert a SLEAP file once and share the pose file. Labels
are not affected: [`jabs-cli merge`](#jabs-cli-merge) compares the poses, not the files.

### Options

| Option | Default | Description |
|---|---|---|
| `--video PATH` | - | The tracked video. Its frame count, frame rate, and frame size are recorded in the pose file. Without it, the details recorded in the SLEAP file are used, if it has them. Recommended. |
| `--num-animals INT` | - | Number of animals in the video. Needed when the file has more than one track, unless `--track-map` is given. |
| `--keypoints NAME_OR_PATH` | detected | `jabs`, `mice_hc`, `mice_hc_clip`, or a JSON file that maps JABS keypoints to SLEAP nodes. |
| `--track-map PATH` | - | JSON file that says which SLEAP tracks are each animal. |
| `--fps FLOAT` | from `--video` or the SLEAP file | Frame rate. |
| `--num-frames INT` | from `--video` or the SLEAP file | Number of video frames. |
| `--cm-per-pixel FLOAT` | - | Scale of the video. |
| `--overwrite` | off | Replace an existing output file. |

`--video` must be the video SLEAP tracked: a video of another size is refused, because the keypoints
would not fit it. If SLEAP tracked a crop of a video, keypoints are moved to their place in the whole
video.

### Keypoints

JABS uses 12 mouse keypoints. Nodes are matched by name, never by position. Skeletons that use the
JABS names, even if they lack some of them, the SLEAP `mice_hc` skeleton, and the `mice_hc` example clip are detected. For any other skeleton, write a JSON file:

```json
{"NOSE": "snout", "LEFT_EAR": "ear_l", "RIGHT_EAR": "ear_r", "BASE_TAIL": "tail_base"}
```

The JABS keypoints are `NOSE`, `LEFT_EAR`, `RIGHT_EAR`, `BASE_NECK`, `LEFT_FRONT_PAW`,
`RIGHT_FRONT_PAW`, `CENTER_SPINE`, `LEFT_REAR_PAW`, `RIGHT_REAR_PAW`, `BASE_TAIL`, `MID_TAIL`, and
`TIP_TAIL`. Leave out the ones your skeleton lacks: they are written as missing, and features that
need them have no values. At least three keypoints other than `MID_TAIL` and `TIP_TAIL` are required.

### Tracks

Each track becomes one identity. If there are more tracks than animals, some are fragments or false
detections, and the command stops and lists them rather than guess. Fix the tracks in SLEAP, or write
a track map:

```json
{"male": ["track_0", "track_4"], "female": ["track_1"]}
```

Tracks that are not listed are dropped and reported. The tracks of one animal must not overlap in time.
If there are fewer tracks than `--num-animals`, the file is converted with a warning.

### Example

```bash
jabs-cli convert-from-sleap mice.slp mice_pose.h5 --video mice.mp4 --num-animals 2 --cm-per-pixel 0.0526
```

## jabs-cli convert-parquet

The `jabs-cli convert-parquet` command converts a parquet pose table to a JABS pose file.
The output file is named after the input with `.parquet` replaced by `_pose.h5`, and JABS
opens it without converting it first. Earlier releases wrote a legacy `_pose_est_v8.h5` file
instead.

The same conversion is available without the JABS application, from the `jabs-io` package with
its `parquet` extra (`pip install "jabs-io[parquet]"`): `jabs-pose-file convert-parquet
POSES.parquet OUT.h5` takes the same options, apart from `--out-dir` and `--overwrite` (it
replaces an existing `OUT.h5`).

JABS recognizes a pose file by its contents, and by default the file records when it was
converted. Converting the same table again therefore gives JABS a different pose file, and cached
features are recomputed. To avoid that, convert a table once and share the pose file, or give
every conversion the same `--created` time and use the same JABS version. Labels are not
affected: [`jabs-cli merge`](#jabs-cli-merge) compares the poses, not the files.

The exception is a `_pose_est_v8.h5` file that an earlier release converted from the table. Its
coordinates were cut to whole pixels, so unless the table has only whole-pixel coordinates,
converting it again gives a different pose, and `jabs-cli merge` skips the video's labels.

### Usage

```bash
jabs-cli convert-parquet PARQUET_PATH [OPTIONS]
```

### Options

| Option | Default | Description |
|---|---|---|
| `--lixit-parquet PATH` | - | Summary parquet with lixit keypoints, one row only. The `keypoints` value contains `(x, y)` pairs; each consecutive group of 3 keypoints (`tip`, `left_side`, `right_side`) defines one lixit. 6 keypoints = 2 lixits; an empty list = no lixit. Every keypoint needs a coordinate. |
| `--num-frames INT` | 1800 | Total number of frames in the video. The table lists only frames with a detection, so it cannot say how long the video is; a row past the last frame is refused. |
| `--width INT`, `--height INT` | - | Video frame size, in pixels, recorded in the pose file. |
| `--fps FLOAT` | - | Video frame rate, recorded in the pose file. |
| `--created TIME` | now | Creation time recorded in the pose file, ISO 8601 (for example `2026-01-31T12:00:00Z`). |
| `--overwrite` | off | Replace the output file if it exists. Without it, the command stops. |
| `--out-dir PATH` | same as input | Output directory for the converted HDF5 file. Created if it does not exist. |

### Input format

The input parquet file has one row per detected animal per frame, with the following columns:

- `frame` - frame number
- `eartag_code` - external identity string; each distinct code is one identity, and the pose file records the codes as its external identities. Rows with empty, `"00"`, or `"01"` values are treated as no-reads and excluded, as are 0 and 1 in a numeric column. An identity with two rows in one frame is refused.
- `kpt_1_x` / `kpt_1_y` - nose
- `kpt_2_x` / `kpt_2_y` - left ear
- `kpt_3_x` / `kpt_3_y` - right ear
- `kpt_4_x` / `kpt_4_y` - base of tail
- `kpt_5_x` / `kpt_5_y` - tip of tail
- `bb_left`, `bb_top`, `bb_right`, `bb_bottom` - bounding box

Keypoint coordinates are in pixels; a missing keypoint is `NaN` or null. The table records no
keypoint confidence, so every keypoint with a coordinate is written with confidence 1. Other
columns are ignored.

### Examples

```bash
# Basic conversion
jabs-cli convert-parquet session_poses.parquet

# With lixit landmarks, custom frame count, and custom output directory
jabs-cli convert-parquet session_poses.parquet \
    --lixit-parquet lixit_summary.parquet \
    --num-frames 3600 \
    --out-dir /path/to/output
```

## jabs-cli cross-validation

The `jabs-cli cross-validation` command runs leave-one-group-out cross-validation in a JABS project and, for classifiers that expose native feature importances, trains a final model on all labeled data from videos not excluded from training to report feature importance. It prints per-iteration metrics to the console and writes a training report file (the same report produced by the GUI). Use it to estimate how well a classifier generalizes before committing to a trained model.

For a binary project, cross-validation is run for a single behavior chosen with `--behavior`. For a [multi-class](multi-class.md) project, all behaviors (plus the None class) are cross-validated together as one classifier, exactly as in the GUI, and the report gives macro- and micro-averaged metrics and per-class counts. `--behavior` is not needed for multi-class projects and is ignored if given.

Videos marked **Exclude from Training** in the GUI are left out of every training fold and of the final model, but can still be the held-out group, as in the GUI. `jabs-cli export-training` leaves their labels out of the exported file too.

Features must already be computed for the project (for example via [`jabs-init`](#jabs-init)); if they are missing this command will compute them, which can be slow.

**Usage:**

```bash
jabs-cli cross-validation DIRECTORY [--behavior BEHAVIOR] \
    [-k SPLITS] \
    [--grouping-strategy {video|individual|filename}] \
    [--grouping-pattern REGEX] \
    [--classifier {catboost|hist_gradient_boosting|lightgbm|random_forest|xgboost}] \
    [--postprocessing | --no-postprocessing] \
    [--report-file FILE] \
    [--mlflow [ENV_FILE]] [--mlflow-experiment NAME] [--mlflow-tag KEY=VALUE] \
    [--mlflow-no-report] [--mlflow-no-annotations]
```

- `DIRECTORY`: Path to the JABS project directory.
- `--behavior BEHAVIOR`: Behavior to evaluate. Required for binary projects; quote it if it contains spaces; must match an existing behavior in the project. Ignored for multi-class projects.
- `-k SPLITS`: Number of cross-validation iterations. `0` (the default) uses the maximum number of splits supported by the data and grouping strategy.
- `--grouping-strategy {video|individual|filename}`: How labeled frames are grouped into cross-validation folds (see [Grouping strategies](#grouping-strategies)). If omitted, the project's saved setting is used.
- `--grouping-pattern REGEX`: Regular expression applied to each video filename to derive a grouping key. Only used with `--grouping-strategy filename`. If omitted, the pattern saved in the project is used.
- `--classifier {catboost|hist_gradient_boosting|lightgbm|random_forest|xgboost}`: Classifier to evaluate. Defaults to `xgboost` when available, otherwise `random_forest`. The available choices depend on which classifier libraries are installed; see [Classifier Types](classifier-types.md).
- `--postprocessing` / `--no-postprocessing`: Whether to also report metrics with the behavior's prediction postprocessing pipeline applied. If omitted, the behavior's saved **Evaluate in Cross-Validation** setting is used. Evaluating postprocessing re-predicts each held-out animal's full track, so it costs roughly one extra classification pass over the labeled animals. Binary classifiers only; on a multi-class project the evaluation is skipped with a warning.
- `--report-file FILE`: Where to write the training report. The format is chosen by extension: `.md` (Markdown) or `.json` (JSON). If omitted, a timestamped Markdown file is written to the current directory (`<behavior>_<timestamp>_training_report.md`, or `multiclass_<timestamp>_training_report.md` for a multi-class project).
- `--mlflow`, `--mlflow-experiment`, `--mlflow-tag`, `--mlflow-no-report`, `--mlflow-no-annotations`: Optional MLflow logging (see [MLflow logging](#mlflow-logging)).

### Grouping strategies

Cross-validation holds out one *group* of labeled data per iteration and trains on the rest, so groups define what "generalization" means for the score. JABS supports three strategies:

| Strategy | Each group is... | Use when |
|---|---|---|
| `individual` | one (video, identity) pair | you want to measure generalization across individual animals |
| `video` | one whole video (all identities in it) | you want to measure generalization across videos/sessions |
| `filename` | all videos whose filename yields the same key under `--grouping-pattern` | videos from the same cage/cohort/day share a filename component and should not be split across train and test |

For the `filename` strategy, the pattern is applied with `re.search`, so it matches anywhere in the filename. If the pattern has a capturing group, the first captured group is the key; otherwise the whole match is the key. Videos that do not match the pattern are placed in their own single-video group. For example, `--grouping-pattern '^(\w+?)_'` groups `cage12_2024-01-01.mp4` and `cage12_2024-01-02.mp4` together under the key `cage12`.

### Training report

The report includes:

- Per-iteration accuracy, precision and recall for both classes, and F1 for the behavior class, plus the held-out test group label for each iteration.
- The top features (by importance) from a final model trained on all labeled data from videos not excluded from training, when supported by the classifier (skipped for classifiers without native feature importances, such as `HistGradientBoosting`).
- Labeled frame and bout counts, the window size, distance unit, classifier type, and the grouping strategy/pattern used.
- When postprocessing evaluation is enabled, a second set of per-iteration metrics with the postprocessing pipeline applied, next to the raw ones, and the stage configuration that was evaluated. The console shows only the postprocessed accuracy and F1 per iteration; the full postprocessed metrics and the stage configuration are in the report. If the postprocessed pass does not reproduce an iteration's raw labels and predictions frame for frame, the two are not measuring the same thing, and the report and console say so rather than presenting the comparison as sound.

**Examples:**

```bash
# Cross-validate "grooming" with default settings (project grouping, all splits, xgboost)
jabs-cli cross-validation /path/to/project --behavior grooming

# 5-fold, grouped by individual animal, with a CatBoost classifier
jabs-cli cross-validation /path/to/project --behavior grooming \
    -k 5 --grouping-strategy individual --classifier catboost

# Group videos by a shared filename prefix and write a JSON report
jabs-cli cross-validation /path/to/project --behavior grooming \
    --grouping-strategy filename --grouping-pattern '^(\w+?)_' \
    --report-file grooming_cv.json
```

### MLflow logging

The cross-validation command can optionally log each run to an [MLflow](https://mlflow.org/) tracking server, recording aggregate metrics, run parameters, descriptive tags, and — as artifacts — the training report and a zip of the project's annotations. This is opt-in and off by default.

#### Installing the MLflow extra

MLflow is an optional dependency. Install it with the `mlflow` extra:

```bash
pip install 'jabs-behavior-classifier[mlflow]'
```

If you request MLflow logging (`--mlflow`) without the extra installed, the command fails immediately with an error and exits `1` (before running the cross-validation), so you can install the extra and re-run rather than discovering after a long run that nothing was logged.

#### Enabling logging

Add the `--mlflow` flag:

```bash
# Use connection settings from the ambient environment
jabs-cli cross-validation /path/to/project --behavior grooming --mlflow

# Use connection settings from a .env file
jabs-cli cross-validation /path/to/project --behavior grooming --mlflow settings.env
```

`--mlflow` optionally takes the path to a `.env` file. With no path, connection settings are read from the current environment.

#### Connection configuration

Connection details — tracking server URI, experiment, authentication, TLS — are **not** passed as command-line options. They come from standard `MLFLOW_*` environment variables, either exported in your shell or written to the `.env` file you pass to `--mlflow`. Only keys beginning with `MLFLOW_` are read from the `.env` file; everything else is ignored.

Common variables:

| Variable                                                | Purpose                                                                                           |
|---------------------------------------------------------|---------------------------------------------------------------------------------------------------|
| `MLFLOW_TRACKING_URI`                                   | URL (or local path) of the tracking server, e.g. `https://mlflow.example.org`                     |
| `MLFLOW_EXPERIMENT_NAME`                                | Overrides the default experiment name (see [Selecting the experiment](#selecting-the-experiment)) |
| `MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD` | HTTP basic-auth credentials                                                                       |
| `MLFLOW_TRACKING_TOKEN`                                 | Bearer-token auth (alternative to username/password)                                              |

Example `.env` file:

```
MLFLOW_TRACKING_URI=https://mlflow.example.org
MLFLOW_TRACKING_USERNAME=jabs
MLFLOW_TRACKING_PASSWORD=hunter2
```

#### Selecting the experiment

Each behavior is logged to its **own experiment** by default, named `jabs-<behavior>` (for example `jabs-grooming`). This keeps comparisons meaningful: an experiment's runs table is effectively a leaderboard, and you want to rank runs of the *same* behavior over time rather than mix behaviors, whose metrics are not comparable. The experiment is created automatically if it does not exist. A multi-class project cross-validates all behaviors together, so its experiment is named for the whole set of behaviors joined with `+` (for example `jabs-Walk+Run`); projects with different behavior sets get different experiments.

To override the experiment name, in order of precedence:

1. `--mlflow-experiment NAME` (highest) — use a specific experiment for this run.
2. `MLFLOW_EXPERIMENT_NAME` (in your shell or the `.env` file).
3. The default `jabs-<behavior>`.

```bash
# Default: logs to experiment "jabs-grooming"
jabs-cli cross-validation /path/to/project --behavior grooming --mlflow

# Override the experiment for this run
jabs-cli cross-validation /path/to/project --behavior grooming --mlflow \
    --mlflow-experiment grooming-hyperparam-sweep
```

#### Comparing runs (leaderboard)

The aggregate scores below (`cv_f1_behavior_mean`, `cv_accuracy_mean`, etc.) are logged as MLflow **metrics**, so an experiment's runs table doubles as a leaderboard — sort by the `cv_f1_behavior_mean` column to rank a behavior's runs by mean F1. The full per-fold breakdown rides along as the training-report artifact.

#### What gets logged

Each invocation creates one MLflow run named `<behavior>-cv-<timestamp>`. For a multi-class project the run is named for all of its behaviors joined with `+` (for example `Walk+Run-cv-<timestamp>`).

**Metrics** (aggregated across cross-validation iterations):

- `cv_accuracy_mean`, `cv_accuracy_std`
- `cv_precision_behavior_mean` / `_std`, `cv_recall_behavior_mean` / `_std`, `cv_f1_behavior_mean` / `_std`
- `cv_iterations` — number of folds run
- `frames_behavior`, `frames_not_behavior`, `bouts_behavior`, `bouts_not_behavior` — dataset composition
- `training_time_ms`

**Parameters:** `behavior`, `classifier`, `window_size`, `balance_labels`, `symmetric_behavior`, `distance_unit`, `cv_grouping_strategy`, and `cv_grouping_regex` (only for the `filename` strategy).

**Tags:** auto-derived `behavior`, `classifier`, `cv_grouping_strategy`, and `jabs_git` (the short git SHA of the JABS checkout, when available). Any `--mlflow-tag` entries are merged on top, so a user tag wins over an auto tag with the same key.

**Artifacts:**

- The generated training report file, unless `--mlflow-no-report` is passed.
- `annotations.zip` — a zip of the project's `jabs/annotations` directory, unless `--mlflow-no-annotations` is passed. This captures the label set the run was computed from, so a run's metrics can be traced back to (and reproduced from) the exact annotations. Unpacking it recreates an `annotations/` directory. If the project has no annotations directory, or it holds no archivable files, no artifact is uploaded and a warning is logged. Symlinks are not archived (zipping one would store the target's content, publishing files from outside the project); any that are skipped are logged.

#### Free-form tags

Add searchable tags to the run with `--mlflow-tag`, which is repeatable:

```bash
jabs-cli cross-validation /path/to/project --behavior grooming --mlflow settings.env \
    --mlflow-tag purpose=baseline --mlflow-tag cohort=2024Q1
```

Each entry is `KEY=VALUE`; only the first `=` splits the entry, so values may contain `=`.

#### Skipping artifacts

Each artifact has its own opt-out flag. To log metrics and parameters only:

```bash
jabs-cli cross-validation /path/to/project --behavior grooming --mlflow \
    --mlflow-no-report --mlflow-no-annotations
```

Pass only `--mlflow-no-annotations` to keep the report but skip the annotations upload — worth doing for a project with a very large annotations directory, since the archive is uploaded on every run.

Archiving the annotations is best-effort: if the zip cannot be written, a warning is logged and the run still gets its metrics, parameters, and report artifact.

#### Exit codes and failure handling

MLflow logging happens **after** the cross-validation results are printed and the report is saved, so a logging failure never costs you the results:

- **Extra not installed:** the command fails fast with an error and exits `1` before running the cross-validation, since logging was explicitly requested but cannot be honored. Install the extra (or drop `--mlflow`) and re-run.
- **Env file not found:** if the path passed to `--mlflow` does not exist, the command fails fast and exits `1` before running the cross-validation. The path is validated up front (with a leading `~` expanded), so a typo or missing file is caught immediately rather than after the run.
- **Logging fails** (for example the tracking server is unreachable or authentication fails): the results and report are preserved, a warning is printed, and the command exits with code **`3`** — distinct from the generic error code `1`, so automation can tell a push failure apart from a cross-validation failure.

#### Full example

```bash
# settings.env contains:
#   MLFLOW_TRACKING_URI=https://mlflow.example.org
#   MLFLOW_EXPERIMENT_NAME=mouse-grooming
jabs-cli cross-validation /path/to/project \
    --behavior grooming \
    --grouping-strategy individual \
    --classifier xgboost \
    --mlflow settings.env \
    --mlflow-tag purpose=baseline
```

## jabs-cli evaluate

The `jabs-cli evaluate` command runs a trained binary classifier over every pose file in a JABS project and compares the predictions against that project's own labels. It is intended for a **densely labeled** project - one where every frame, or nearly every frame, is labeled for the behavior - so that the labels can stand in as ground truth.

This is a different question from [`cross-validation`](#jabs-cli-cross-validation). Cross-validation estimates how well a classifier *would* generalize, using held-out folds of the training project. `evaluate` takes a classifier you already trained and scores it against a separate, fully labeled project.

Features must already be computed for the project, or they will be computed on the fly, which can be slow. The project's own feature cache is used by default.

**Usage:**

```bash
jabs-cli evaluate DIRECTORY --classifier CLASSIFIER \
    [--behavior BEHAVIOR] \
    [--postprocess-config FILE] \
    [--min-overlap FRAMES] [--iou-threshold FLOAT] \
    [--max-sweep-combinations N] \
    [--feature-dir DIR] [--fps FPS] \
    [--save-predictions DIR] \
    [--out-dir DIR] [--json-out FILE] [--csv-out FILE] [--report-out FILE] \
    [--per-video]
```

- `DIRECTORY`: Path to the JABS project holding the ground-truth labels and pose files.
- `--classifier CLASSIFIER` (required): Trained classifier, as produced by [`jabs-classify train`](#train-command) or saved by the GUI. Multi-class classifiers are rejected; see [Limitations](#limitations).
- `--behavior BEHAVIOR`: Behavior whose project labels are the ground truth. Defaults to the behavior name recorded in the classifier. Use this when the project names the behavior differently.
- `--postprocess-config FILE`: JSON or YAML postprocessing pipeline config. When given, the postprocessed predictions are compared against the ground truth alongside the raw ones, and both appear side by side in every table. Same format as [`jabs-cli postprocess --config`](#config-file-format).
- `--min-overlap FRAMES`: Frames two bouts must share to match under the frame-overlap criterion. Defaults to `1`.
- `--iou-threshold FLOAT`: Intersection-over-union two bouts must reach to match under the IoU criterion. Defaults to `0.5`. Must be greater than 0 and at most 1.
- `--max-sweep-combinations N`: Ceiling on the number of parameter combinations a swept config may expand to (default 256). See [Sweeping postprocessing parameters](#sweeping-postprocessing-parameters).
- `--feature-dir DIR`: Feature cache directory. Defaults to the project's own feature cache.
- `--fps FPS`: Deprecated and ignored (a warning is logged). Each pose file's frame rate is used.
- `--save-predictions DIR`: Write one prediction HDF5 file per video into this directory, in the same format [`jabs-classify classify`](#classify-command) produces (see [Saving predictions](#saving-predictions)).
- `--out-dir DIR`: Write all three output files into this directory using generated, timestamped filenames.
- `--json-out FILE`, `--csv-out FILE`, `--report-out FILE`: Write individual outputs to explicit paths.
- `--per-video`: Also print a per-video breakdown to the console. The written outputs always include per-video detail regardless of this flag.

### What is compared

The comparison is reported two ways.

**Frame-level** agreement is a straight frame-by-frame comparison, reported as accuracy, precision, recall and F1 for the behavior class. Two kinds of frame are excluded from it rather than counted as errors, and reported as their own totals:

- Frames the ground truth leaves **unlabeled**. A classifier is not wrong for predicting behavior where nothing was labeled.
- Frames that are labeled but that the classifier could not **score**, normally because the identity has no pose there. A missing pose is not a missed detection.

**Bout-level** agreement asks whether each labeled bout was found at all, allowing the predicted start and end frames to disagree with the labeled ones. A bout is a contiguous run of frames labeled (or predicted) as the behavior.

### Bout match criteria

Two bouts count as the same occurrence when they satisfy a match criterion. Both criteria are always reported, in their own table, so you can see how much of the detection rate survives a boundary-quality requirement:

| Criterion | Matches when | Reads as |
|---|---|---|
| `overlap >= N frames` | the bouts share at least N frames (N = `--min-overlap`, default 1) | did the classifier notice the bout at all |
| `IoU >= T` | intersection-over-union of the two frame ranges is at least T (T = `--iou-threshold`, default 0.5) | did it also get the extent roughly right |

A classifier that fires a two-frame blip inside every labeled bout scores a perfect detection rate under the overlap criterion and a poor one under IoU. A large gap between the two tables is the signal that boundaries, not detection, are the problem.

### Fragmentation and merging

Matching is **many-to-many**: a labeled bout is detected when *any* predicted bout matches it, and a predicted bout is a hit when it matches *any* labeled bout. A labeled bout the classifier split into several predictions is therefore still counted as detected, and each fragment still counts as a hit, rather than the split being charged against precision.

The two ways the segmentation can go wrong are reported as their own columns:

- **Fragmented**: labeled bouts matched by two or more predicted bouts - the classifier broke one bout into several.
- **Merged**: predicted bouts matching two or more labeled bouts - the classifier ran several bouts together.

Bouts that cannot be judged are excluded from the rates and reported separately: a labeled bout lying entirely in unscored frames is excluded from the detection rate, and a predicted bout lying entirely in unlabeled frames is excluded from precision.

### Output files

| Option | Contents |
|---|---|
| `--json-out` | Metrics nested overall → per-video → per-identity, for each stage. Rates whose denominator is empty are `null`, not `0`. |
| `--csv-out` | One row per labeled bout and per predicted bout: video, identity, stage, source, start/end frames, duration, whether it was evaluable, how many opposing bouts it overlaps, its best overlap and IoU, and whether it matched under each criterion. Sort by `matched_overlap` to find the bouts that were missed. |
| `--report-out` | A Markdown report with the same tables as the console plus a per-video breakdown, in the style of the cross-validation training report. |

**Examples:**

```bash
# Console report only
jabs-cli evaluate /path/to/dense_project --classifier grooming.h5

# Compare raw and postprocessed predictions, writing all three output files
jabs-cli evaluate /path/to/dense_project --classifier grooming.h5 \
    --postprocess-config pipeline.yaml --out-dir results/

# Require a stricter boundary match and a 5-frame minimum overlap
jabs-cli evaluate /path/to/dense_project --classifier grooming.h5 \
    --min-overlap 5 --iou-threshold 0.75

# Find the missed bouts
jabs-cli evaluate /path/to/dense_project --classifier grooming.h5 \
    --csv-out bouts.csv
```

### Sweeping postprocessing parameters

Tuning a postprocessing pipeline means trying several values for a parameter and comparing the results. In a config passed to **this command**, a parameter holding a *list* is a sweep axis:

```yaml
Seizure:
  - stage_name: BoutStitchingStage
    enabled: true
    parameters:
      max_stitch_gap: [15, 30, 45]
  - stage_name: BoutDurationFilterStage
    enabled: true
    parameters:
      min_duration: [5, 10, 15, 30]
```

That expands to 12 combinations. Because a pipeline is a pure function of the predictions it is given, **the project is classified once** and every combination is applied to those cached predictions - the grid costs stage arithmetic, not feature extraction. Sweeping is therefore far cheaper than invoking this command once per combination.

> **The list syntax is specific to `jabs-cli evaluate`.** Everywhere else a postprocessing config is consumed - [`jabs-cli postprocess`](#jabs-cli-postprocess), the GUI - a parameter holds exactly one value, and a list is rejected. Keep a swept config separate from the single-valued one you run in production.

Each swept parameter becomes a column in a sweep table, one table per match criterion, with every combination as a row sorted by that criterion's bout F1:

```
Postprocessing sweep - overlap >= 1 (sorted by bout F1)
 max_stitch_gap  min_duration | bout F1  detect  precision  frag  merged  frame F1
             45            10 |  0.734    0.841      0.651     2       4     0.579
             30            10 |  0.721*   0.825      0.640     3       1     0.588
             15            10 |  0.689    0.794      0.608     7       0     0.571
             ...

Postprocessing sweep - IoU >= 0.5 (sorted by bout F1)
 max_stitch_gap  min_duration | bout F1  detect  precision  frag  merged  frame F1
             30            10 |  0.612*   0.714      0.536     3       1     0.588
             45            10 |  0.601    0.730      0.511     2       4     0.579
             15            10 |  0.564    0.667      0.489     7       0     0.571
             ...

Each table is sorted by bout F1 under its own criterion. * marks the one combination
the detailed tables below describe, chosen by bout F1 under IoU >= 0.5 (the strictest
criterion) with frame F1 breaking ties - so it is not necessarily the top row of every
table.
```

The `*` is a single global choice, not one per table. It lands on the top row of the
strictest criterion's table by construction, but not necessarily anywhere else: above,
`max_stitch_gap: 45` wins under `overlap >= 1`, while `30` is the combination the
detailed sections go on to describe.

Axes are taken only from **enabled** stages, so a list on a disabled stage adds no combinations. A grid larger than `--max-sweep-combinations` is refused before any classification happens, naming the axis sizes.

Two things narrow when sweeping, because they have no single answer across a grid:

- The detailed frame-level and bout-level tables cover the raw predictions plus the one combination marked `*`, chosen by bout F1 under the strictest criterion with frame F1 breaking ties. The sweep tables carry every combination, and so does the JSON summary.
- `--save-predictions` writes the raw predictions only, with no postprocessed dataset. Re-run with your chosen values as scalars to save a postprocessed file.

Setting the value ranges is easier from evidence than from intuition. Run once with no postprocessing and `--csv-out`, then look at the ground-truth bout durations (the floor for `min_duration`) and the gaps between consecutive predicted bouts that overlap the same true bout (the range for `max_stitch_gap`). Note that the cost of `min_duration` is only interpretable *after* stitching: fragments that a duration filter would delete on their own survive once stitching has merged them into one bout, which is why the stage order in the config matters.

### Saving predictions

`--save-predictions DIR` writes the predictions themselves, one HDF5 file per video named `<pose stem>_behavior.h5`, in the same format [`jabs-classify classify`](#classify-command) produces. Classifying a project is the expensive part of this command, so saving lets you reuse the result:

```bash
# classify once, keeping the predictions
jabs-cli evaluate /path/to/dense_project --classifier grooming.h5 \
    --save-predictions predictions/

# then iterate on postprocessing without recomputing features
jabs-cli postprocess predictions/video_behavior.h5 --config pipeline.yaml \
    --behavior grooming
```

Notes on what gets written:

- The saved vectors cover the **whole pose file**, not just the labeled region. If the labels and the pose file disagree on frame count, the comparison is truncated but the saved file is not.
- Identities that could not be classified keep a no-prediction value (`-1`) for every frame, rather than being written as not-behavior.
- A video where no identity could be classified is not written at all, so an all-unscored file never appears.
- When `--postprocess-config` is also given, the file carries **both** the raw and the postprocessed predictions, the same as a file written by [`jabs-cli postprocess`](#jabs-cli-postprocess).
- If a file cannot be written, the failure is reported at the end of the run and in the output files, but the evaluation itself still completes and its metrics are still printed and saved.

### Limitations

- **Binary classifiers only.** Bout comparison treats one class as the behavior and everything else as background, which has no meaning for multi-class predictions. A multi-class classifier is rejected with an error. This matches [`jabs-cli postprocess`](#jabs-cli-postprocess), which is also binary-only.
- Videos that cannot be opened, have no annotations, or whose frame rate cannot be read are skipped and listed at the end of the report rather than aborting the run.
- If a video's label count and pose frame count disagree, the comparison is truncated to the shorter of the two and a warning is logged.
