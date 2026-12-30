# JABS Development Guide

Welcome to the JABS (JAX Animal Behavior System) development guide. This document provides detailed technical information about the software architecture, development setup, code organization, and implementation details.

**📝 Looking to contribute?** See the [Contributing Guide](https://kumarlabjax.github.io/JABS-behavior-classifier/development/contributing/) for contribution guidelines, copyright information, and how to submit pull requests.

**👤 End user?** See the [User Guide](../user-guide/overview.md) for instructions on using JABS.

## Quick Start (5 Minutes)

**New to JABS development? Start here:**

```bash
# 1. Install uv (Python package manager)
curl -LsSf https://astral.sh/uv/install.sh | sh   # macOS/Linux
# OR: powershell -c "irm https://astral.sh/uv/install.ps1 | iex"  # Windows

# 2. Clone the repository
git clone https://github.com/KumarLabJax/JABS-behavior-classifier.git
cd JABS-behavior-classifier

# 3. Set up development environment (creates venv, installs dependencies, sets up pre-commit)
uv sync
source .venv/bin/activate  # macOS/Linux (or .venv\Scripts\activate on Windows)
pre-commit install

# 4. Verify installation
jabs --version            # Should print JABS version number
jabs                      # should launch the JABS GUI

# 5. Run tests to ensure everything works
pytest
```

**Note:** The first time you run JABS, it may take a few moments to initialize the GUI.

✅ **If all tests pass, you're ready to develop!**

💡 **Recommended Python version**: 3.13 or 3.14 (though 3.11-3.14 are all supported)

📖 For detailed explanations of each step, continue reading the full guide below.

---

## Table of Contents

1. [Quick Start](#quick-start-5-minutes)
2. [Common Development Tasks](#common-development-tasks) (Quick Reference)
3. [Development Environment Setup](#development-environment-setup)
4. [Project Structure](#project-structure)
5. [Software Architecture](#software-architecture)
6. [Development Workflow](#development-workflow)
7. [Testing](#testing)
8. [Code Style and Standards](#code-style-and-standards)
9. [Building and Distribution](#building-and-distribution)
10. [CI/CD and Release Management](#cicd-and-release-management)
11. [Tips for Developers](#tips-for-developers)
12. [Getting Help](#getting-help)

**Note:** For contribution guidelines, copyright information, and how to submit pull requests, see the [Contributing Guide](https://kumarlabjax.github.io/JABS-behavior-classifier/development/contributing/).

---

## Common Development Tasks

**Quick reference guide for frequent operations:**

### "How do I...?"

**Add a new behavioral feature**
→ See [Adding a New Individual Feature](#adding-a-new-individual-feature)

**Fix a bug or make changes**
→ See [Development Workflow](#development-workflow)

**Run tests**
```bash
pytest                    # Run the main (application) test suite
pytest -v                 # Verbose output
pytest tests/specific/    # Run a specific test directory or file
# Library packages have separate suites, e.g.: pytest packages/jabs-core/tests
```

**Fix code style issues**
```bash
ruff check --fix .        # Auto-fix linting issues
ruff format .             # Format code
# OR run both:
ruff check --fix . && ruff format .
```

**My commit was rejected by pre-commit**
1. Run `ruff check --fix . && ruff format .` to fix style issues
2. Run `git add -u` to stage the fixes
3. Run `pytest` to ensure tests still pass
4. Try committing again

**Create a pull request**
1. Create branch: `git checkout -b feature/my-feature`
2. Make changes and commit
3. Push: `git push origin feature/my-feature`
4. Open PR on GitHub to `main` branch

**Bump FEATURE_VERSION after adding/modifying features**
- Edit `FEATURE_VERSION` in `src/jabs/feature_extraction/features.py`
- See [Feature Version Management](#feature-version-management-and-cache-invalidation) for details

**Create a new release**
→ See [Creating a New Release](#creating-a-new-release)

### Common Errors & Solutions

**Error: `uv sync` fails with "lock file out of date"**
```bash
uv lock          # Regenerate lock file
uv sync          # Try again
```

**Error: `ImportError: No module named 'jabs'`**
```bash
uv pip install -e ".[dev]"   # Reinstall in editable mode
```

**Error: Pre-commit hooks fail**
```bash
ruff check --fix .     # Fix issues manually
ruff format .
git add -u             # Stage fixes
git commit             # Try again
```

**Error: Tests fail with "cannot find pose file"**
- Ensure you're running tests from the project root directory
- Check that test fixtures in `tests/` are intact

---

## Development Environment Setup

### Prerequisites

- Python 3.11 or later (currently supports 3.11-3.14)
- [uv](https://docs.astral.sh/uv/) - Modern Python package and project manager (recommended)
- Git

### Installing uv

Install uv using the official installer:

```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Or via pip:

```bash
pip install uv
```

### Setting Up the Development Environment

1. **Clone the repository:**

```bash
git clone https://github.com/KumarLabJax/JABS-behavior-classifier.git
cd JABS-behavior-classifier
```

2. **Create and activate a virtual environment with uv:**

```bash
# Create a virtual environment
uv venv

# Activate the environment
# macOS/Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

3. **Install JABS in development mode with all dependencies:**

```bash
# Install using lockfile (recommended - ensures exact versions)
uv sync

# Alternative: Install from pyproject.toml (gets latest compatible versions)
uv pip install -e ".[dev]"
```

`uv sync` is recommended because:
- Uses `uv.lock` to install exact dependency versions
- Ensures all developers have identical environments
- Faster than resolving dependencies from scratch
- Automatically installs the project in editable mode

This installs:
- Core dependencies (required for running JABS)
- Test dependencies (pytest)
- Lint dependencies (ruff)
- Development utilities (matplotlib for script to update keypoint legend for user guide)
- Pre-commit hooks package

It does **not** install the optional extras (`nwb`, `sleap`, `mlflow`, `extra-classifiers`) or
the `jabs-vision` package, which is a workspace member but not a dependency of the root
project. That is enough to run JABS and the main `tests/` suite, but not every package
suite - see [Optional Dependencies and the Test Environment](#optional-dependencies-and-the-test-environment).

4. **Install pre-commit hooks:**

```bash
pre-commit install
```

This activates the hooks to run automatically before each commit.

**What the pre-commit hook does:**

The pre-commit hook automatically runs two checks before allowing a commit:

1. **`ruff check`** - Lints your code for errors and style violations
2. **`ruff format --check`** - Verifies code is properly formatted

**Important:** The hook will **block your commit** if:
- Ruff finds any linting errors
- Code doesn't conform to Ruff's formatting standards

If your commit is blocked, you'll need to fix the issues:
```bash
ruff check --fix .    # Auto-fix linting issues
ruff format .         # Format code
git add -u            # Stage the fixes
git commit            # Try again
```

This ensures all committed code meets JABS quality standards.

### Alternative: Using Standard pip

If you prefer not to use uv:

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -e ".[dev]"
pre-commit install
```

## Project Structure

JABS is currently transitioning from a monolithic structure to a monorepo with multiple
sub-packages. Production code is split between `src/jabs/` (the main application)
and `packages/` (reusable library components).

```
JABS-behavior-classifier/
├── src/jabs/               # Main source code
│   ├── behavior_search/    # Behavior search and query functionality
│   ├── classifier/         # Machine learning classifier implementations
│   ├── feature_extraction/ # Feature extraction from pose data
│   │   ├── base_features/      # Core feature classes
│   │   ├── landmark_features/  # Body landmark-based features
│   │   ├── segmentation_features/  # Spatial segmentation features
│   │   ├── social_features/    # Multi-animal social features
│   │   └── window_operations/  # Temporal window operations
│   ├── overlay_drawing/    # Pose/segmentation overlay rendering
│   ├── pose_estimation/    # Re-exports jabs.io.pose_estimation (shim)
│   ├── project/            # Project management and data organization
│   ├── resources/          # Static resources (icons, docs, etc.)
│   ├── schema/             # JSON schemas for validation
│   ├── scripts/            # Command-line interface scripts
│   ├── ui/                 # PySide6-based GUI components
│   ├── utils/              # Re-exports of jabs-core helpers (shim)
│   ├── version/            # Version information
│   ├── video_export/       # Video clip export
│   └── video_reader/       # Video file reading and processing
├── packages/               # Sub-packages
│   ├── jabs-core/          # Shared types, enums, abstract base classes
│   ├── jabs-io/            # File I/O (HDF5, JSON, Parquet, NWB) and the Pose class
│   ├── jabs-behavior/      # Event processing & postprocessing filters
│   └── jabs-vision/        # Deep-learning inference (PyTorch, HRNet, timm)
├── tests/                  # Root project tests
├── dev/                    # Development utilities and scripts
├── build/                  # Build artifacts (generated)
├── pyproject.toml          # Workspace configuration
├── uv.lock                 # Lock file for exact dependency versions
├── ruff.toml               # Ruff linter/formatter configuration
└── .pre-commit-config.yaml # Pre-commit hooks configuration
```

### The Monorepo Transition

We are in the process of refactoring the original monolithic codebase by migrating core
logic into independent, headless-capable packages in the `packages/` directory.

- **`jabs-core`**: Lightweight shared infrastructure - constants, enums, exceptions, the
  canonical data models (e.g. `PoseData`), abstract base classes and small pure helpers.
  Depends on no other JABS package.
- **`jabs-io`**: The reusable file I/O layer - HDF5, JSON, Parquet and NWB - plus the
  adapter registry that maps a storage format and data model to a reader/writer. It is not
  yet the only I/O in the repo: parts of `src/jabs/` still read and write HDF5 and JSON
  directly, and migrating those is part of the transition. Depends on `jabs-core`.
- **`jabs-behavior`**: Behavior event processing (run-length encoded bouts), the
  postprocessing filter pipeline and bout-level evaluation metrics. Depends on no other
  JABS package.
- **`jabs-vision`**: Heavy deep-learning work (pose estimation inference with PyTorch,
  HRNet and timm). Depends on `jabs-core` and `jabs-io`.

**Developers should prefer adding new reusable logic to the appropriate sub-package rather than the root `src/` tree.** 

### Key Directories Explained

- **`src/jabs/`**: The GUI application, project management, feature extraction, classifiers
  and CLI entry points. This is a "src layout" which keeps source separate from tests and
  build artifacts. Reusable, headless library code lives in `packages/` instead.

- **`feature_extraction/`**: The heart of JABS - extracts behavioral features from pose estimation data. Features are modular and extensible.

- **`project/`**: Manages JABS projects, including:
  - `Project`: Main project class. `Project(path, read_only=True)` opens a project without
    writing to its folder, and every method that would save raises `ProjectReadOnlyError`.
  - `VideoManager`, `FeatureManager`, `PredictionManager`: Resource management
  - `TimelineAnnotations`, `TrackLabels`, `VideoLabels`: Annotation data structures

  What needs only the project's files is in `jabs.io.project` (jabs-io): `ProjectPaths`
  (where each kind of file lives), the `project.json` codec, the pose attribute cache, label
  format detection, and `ProjectReader`, which lists and reads a project's files without
  writing anything or opening a pose file.

- **`ui/`**: PySide6-based GUI components.

- **`classifier/`**: Implements machine learning classifiers (scikit-learn Random Forest and HistGradientBoosting, XGBoost, CatBoost, and LightGBM).

- **`scripts/`**: Entry points for command-line tools (installed as console scripts).

- **`dev/`**: Development utilities. These are not installed as part of the package, but might be useful for developers.

## Software Architecture

> **⚠️ Transition Note**: JABS is currently being refactored into a library-based architecture. While the descriptions below accurately reflect the current `src/jabs` structure, core logic (like Feature Extraction and Classifiers) is gradually moving to the `packages/` directory.

### Core Design Principles

1. **Separation of Concerns**: GUI, business logic, and data layers are separated.
2. **Modularity**: Features and classifiers are plugin-based and extensible.
3. **Data Validation**: JSON schemas validate project files and configurations.
4. **Type Safety**: Type hints are used throughout for better IDE support and error checking.

### Key Components

#### Project Management

The `Project` class is the central coordinator:

```python
from jabs.project import Project

# Create/open a project (initialization automatically loads videos, poses, annotations, etc.)
project = Project(project_path="/path/to/project")

# The project is ready to use immediately after instantiation
videos = project.videos
```

Projects are organized with this structure:
```
project_directory/
├── video1.mp4
├── video1_pose_est_v6.h5
├── video2.mp4
├── video2_pose_est_v6.h5
└── jabs/                    # JABS metadata directory
    ├── project.json         # Project configuration
    ├── annotations/         # User annotations
    ├── features/            # Extracted features
    ├── predictions/         # Classifier predictions
    ├── classifiers/         # Trained classifier models
    ├── archive/             # Archived data
    ├── session/             # Session logging
    └── cache/               # Performance cache
```

#### Behavior Annotation Storage

A project's behavior labels live one JSON document per labeled video under
`jabs/annotations/`. Nothing outside `jabs.io` opens those files directly — every read
and write goes through the project's `AnnotationStore`
(`packages/jabs-io/src/jabs/io/annotations/`):

```python
store = project.annotation_store           # shared with project.video_manager

document = store.load_document("video1.avi")   # -> AnnotationDocument | None
if document is not None:
    labels = VideoLabels.load(document.content, pose)

store.save_document("video1.avi", labels.as_dict(pose))
```

`LocalAnnotationStore` is the only implementation today: it writes each document into the
project's annotations directory through a uniquely named temporary file that is then
renamed into place, so a reader never sees a half-written document and two writers cannot
interleave into one. (The rename is not fsynced — the GUI saves on every label edit, and
disk latency does not belong in that path.) Because a project directory keeps no version
history, it reports every document at the `UNVERSIONED` sentinel and ignores the
`base_version` argument; that argument exists so a store that *does* detect concurrent
writes can be added without changing these signatures.

The unit of storage is the **serialized document dict**, not a `VideoLabels` object.
Building a `VideoLabels` requires pose data, so serialization stays in
`src/jabs/project/video_labels.py` and the store only moves dicts. Keeping that boundary
is what allows the store to live in `jabs-io` at all.

Three rules when adding code that touches labels:

- **Go through the store**, not through `project_paths.annotations_dir`. Use
  `has_document()` / `document_path()` when you only need to know whether a document
  exists or where it would be, and `load_document()` when you need its content.
- **Delete through `delete_document()`**, never by unlinking `document_path()`. On a
  store that is a cache over a remote authority, unlinking the local file removes the
  copy and leaves the original to come back on the next sync.
- **Worker processes get a path, not a store.** Call `store.ensure_local(video)` in the
  parent to materialize the document, pass the returned path into the job spec, and parse
  it in the child with `jabs.io.annotations.read_document()`. A store may be backed by
  something a child process cannot reach.

New implementations should be covered by adding them to the `store` fixture in
`packages/jabs-io/tests/annotations/test_store_contract.py`, which runs the
interface-level expectations against every backend.

#### Feature Extraction

Features are modular and inherit from base classes:

- `Feature`: Base class for individual feature modules (e.g., angles, distances, velocities)
- `FeatureGroup`: Base class for organizing related features into groups

##### Feature System Architecture

The feature extraction system has a hierarchical structure:

```
IdentityFeatures (per identity/video)
    └── FeatureGroup instances (e.g., BaseFeatureGroup, SocialFeatureGroup)
        └── Feature instances (e.g., Angles, PointSpeeds, CentroidVelocityMag)
```

**How it works:**

1. **`IdentityFeatures`** (in `features.py`) is the top-level class that manages all features for a single identity in a video.
   - Instantiated with pose data, identity, and project directory
   - Automatically loads/creates all relevant `FeatureGroup` instances based on the pose capabilities
   - Handles caching of computed features (HDF5 or Parquet, see [Feature Version Management and Cache Invalidation](#feature-version-management-and-cache-invalidation))
   - Provides methods like `get_per_frame()` and `get_window_features()`

2. **`FeatureGroup`** subclasses organize related features:
   - `BaseFeatureGroup`: Core features (angles, distances, velocities) - always available
   - `SocialFeatureGroup`: Multi-animal social features (requires `PoseCapability.SOCIAL`: a pose format that can hold more than one animal, see `jabs.io.pose_estimation.pose.is_social`)
   - `SegmentationFeatureGroup`: Spatial segmentation features (requires `PoseCapability.SEGMENTATION`)
   - `LandmarkFeatureGroup`: Static object/landmark features (extended features)

3. **`Feature`** subclasses compute actual feature values:
   - Each implements `per_frame(identity)` to compute per-frame values
   - Inherits `window()` method for temporal window operations
   - Can specify required pose capabilities and dependencies

##### Feature Registration

Feature groups are registered in `src/jabs/feature_extraction/features.py`:

```python
# Core feature groups (always loaded if the pose capabilities support them)
_FEATURE_MODULES = [BaseFeatureGroup, SocialFeatureGroup, SegmentationFeatureGroup]

# Extended feature groups (optional, loaded separately)
_EXTENDED_FEATURE_MODULES = [LandmarkFeatureGroup]
```

When `IdentityFeatures` is instantiated, it automatically creates instances of all applicable feature groups based on the pose capabilities (`Pose.has_social`, `Pose.has_segmentation`, and the static objects the file holds).

##### Adding a New Individual Feature

To add a new feature to an existing group (e.g., a new base feature):

1. **Create the feature class** in the appropriate subdirectory (e.g., `base_features/`)

   Look at existing examples like `src/jabs/feature_extraction/base_features/centroid_velocity.py` for reference.
   
   Key requirements:
   - Set `_name` class attribute (unique identifier)
   - Set `_requires` if the feature needs pose capabilities (e.g. `frozenset({PoseCapability.SOCIAL})`); the default is none
   - Implement `per_frame(identity)` returning `dict[str, np.ndarray]`
   - Optionally set `_use_circular = True` for angular features

2. **Register the feature in its group** (e.g., `base_features/base_group.py`)

   Add your feature class to the `_features` dictionary:
   ```python
   _features: typing.ClassVar[dict[str, type[Feature]]] = {
       # ...existing features...
       MyNewFeature.name(): MyNewFeature,
   }
   ```

3. **The feature is now available!** It will automatically:
   - Be computed when features are generated
   - Have window operations applied (mean, std, etc.)
   - Be saved/loaded from cache
   - Be available for classifier training

##### Adding a New Feature Group

To create an entirely new feature group:

1. **Create the group directory** under `src/jabs/feature_extraction/`:

   ```bash
   mkdir src/jabs/feature_extraction/my_feature_group
   ```

2. **Create feature classes** in the new directory (see existing examples in `base_features/`, `social_features/`, etc.)

3. **Create the group class** following the pattern in `base_features/base_group.py`:
   - Inherit from `FeatureGroup`
   - Define `_name` and `_features` class attributes
   - Implement `_init_feature_mods(identity)` to instantiate feature classes

4. **Register the group in `features.py`**:
   - Add to `_FEATURE_MODULES` (core features, always loaded)
   - Or add to `_EXTENDED_FEATURE_MODULES` (optional features)

##### Special Feature Types

**Circular/Angular Features:**

For features that represent angles, set `_use_circular = True`. See `src/jabs/feature_extraction/base_features/angles.py` for a complete example.

Key points:
- Override `_circular_range` (a `(low, high)` tuple) if your angles are in a different range than the default `[-180, 180)`
- Provide sine/cosine transformations for non-circular window operations
- Example: The `Angles` class uses `[0, 360)` for joint angles

**Note:** The base `Feature` class provides defaults for the range `[-180, 180)`, which is appropriate for bearings and most JABS directional features. You only need to override if your angular feature uses a different range.

**Features with Dependencies:**

Features can specify required pose capabilities and static objects via class attributes:
- `_requires`: Pose capabilities every pose file must provide (`jabs.core.enums.PoseCapability`), e.g. `_requires = frozenset({PoseCapability.SOCIAL})` for features that need a pose format that can hold more than one animal
- `_static_objects`: List of required static objects (e.g., `["water_bottle", "food_hopper"]`)

See `src/jabs/feature_extraction/landmark_features/` for examples.

##### Detailed Initialization and Execution Flow

Understanding when and how features are initialized is key to extending the feature extraction system.

**Key Concepts:**

1. **`IdentityFeatures.__init__()` creates `FeatureGroup` instances**
   - Each `FeatureGroup` stores *class references* to `Feature` classes (not instances)
   - See `base_features/base_group.py` for the `_features` dictionary structure
   - Per-frame features are **eagerly loaded or computed** during initialization

2. **Two paths for per-frame features:**
   - **Cache hit**: `__load_from_file()` reads numpy arrays from the cache - no Feature instances created
   - **Cache miss**: `__initialize_from_pose_estimation()` creates Feature instances, computes values, then discards instances

3. **Feature instances are transient:**
   - Created only when needed (during computation or window operations)
   - `FeatureGroup._init_feature_mods()` instantiates Feature classes from the `_features` dict
   - Immediately discarded after extracting values
   - Only computed numpy arrays persist in `self._per_frame`

4. **Window features are computed on-demand:**
   - By loading on demand, new window sizes can be added at any time
   - `get_window_features()` creates fresh Feature instances each time
   - Applies statistical operations (mean, std, etc.) to cached per-frame values
   - Can also be loaded from cache if available

**Data Structure:**

`self._per_frame` is a nested dict: `dict[str, dict[str, np.ndarray]]`
- Outer keys: feature group names 
- Inner keys: feature names 
- Values: numpy arrays of per-frame feature values

**Complete Flow Diagram:**

```
Project opened
    └── When training/classifying:
        └── IdentityFeatures.__init__(pose_est, identity=0)
            ├── Create FeatureGroup instances
            │   ├── BaseFeatureGroup(pose_est, pixel_scale)
            │   ├── SocialFeatureGroup(pose_est, pixel_scale)  [if SOCIAL]
            │   └── SegmentationFeatureGroup(pose_est, pixel_scale)  [if SEGMENTATION]
            │
            └── Load or compute per-frame features (EAGERLY, during __init__)
                ├── PATH 1: Cache hit → __load_from_file()
                │   ├── Read numpy arrays from the feature cache
                │   ├── Populate self._per_frame with loaded arrays
                │   └── NO Feature instances created!
                │
                └── PATH 2: Cache miss → __initialize_from_pose_estimation()
                    └── For each FeatureGroup:
                        └── group.per_frame(identity)
                            ├── _init_feature_mods() → Create Feature instances
                            ├── Call feature.per_frame(identity) on each
                            │   └── Returns dict: {"feature_name": numpy_array}
                            └── Feature instances discarded after use
                    ├── self._per_frame now populated with computed arrays
                    └── Save to cache (if directory provided)
            
            → __init__ completes with self._per_frame populated (either way)
        
        └── Later: features.get_per_frame()
            └── Simply returns self._per_frame (already loaded/computed!)
        
        └── Later: features.get_window_features(window_size=5)
            ├── Try to load window features from cache
            └── If cache miss: __compute_window_features()
                └── For each FeatureGroup:
                    └── group.window(identity, window_size, self._per_frame)
                        ├── _init_feature_mods() → Create Feature instances (fresh)
                        ├── Call feature.window(...) on each
                        │   └── Applies statistical ops to per-frame values
                        └── Feature instances discarded after use
```


**Why this design?**

- **Eager per-frame loading**: Per-frame features are loaded/computed during `__init__` so they're immediately available
- **Transient Feature instances**: Feature instances are only created during computation (cache miss), then immediately discarded after values are extracted
- **Cache bypasses Feature creation**: When loading from cache, Feature instances are never created - just numpy arrays loaded from the cache
- **Memory efficiency**: Feature instances don't persist; only the computed numpy arrays are kept in memory
- **Caching**: Expensive computations are cached to disk (HDF5 or Parquet files) and loaded once
- **Flexibility**: Feature groups can be enabled/disabled based on pose capabilities
- **Stateless features**: Each time Features are instantiated, they compute fresh values without carrying state

##### Feature Version Management and Cache Invalidation

The `FEATURE_VERSION` constant in `src/jabs/feature_extraction/features.py` is critical for managing
the feature cache. `IdentityFeatures._version` is set from it, and it is recorded in every cache
JABS writes.

**Cache formats:**

JABS supports two on-disk feature cache formats, selected per project by the `cache_format` setting
in `project.json` (see `CacheFormat` in `jabs-core`). New projects default to Parquet; projects
created before the setting existed keep HDF5 for backward compatibility. The rationale and
migration details are in `docs/development/adr/0001-parquet-feature-cache.md`.

Reading and writing is handled by the backends in `packages/jabs-io/src/jabs/io/feature_cache/`
(`FeatureCacheReader` / `FeatureCacheWriter` in `base.py`, with `hdf5.py` and `parquet.py`
implementations). `IdentityFeatures` never touches h5py or pyarrow directly — it calls
`detect_cache_format()` on the identity's cache directory so that reader and writer always agree on
the format of an existing cache, and only falls back to the requested `cache_format` when no cache
is present.

Per-frame features are loaded through `load_cached_per_frame()` in
`src/jabs/feature_extraction/per_frame_cache.py`, both by `IdentityFeatures` and by BALE (and the
Bout Visualizer, which is built on it). It decides whether a cache can be used and which columns the
behavior settings keep, and returns either the features or the reason there are none
(`CacheStatus.MISSING`, `STALE` or `UNREADABLE`). It never computes features and never changes the
cache: `IdentityFeatures` recomputes on a miss, while BALE reports the track as stale or missing.
Put any new rule about when a cache is valid there, not in a caller.

**What it does:**

When features are computed, they're cached in a per-identity directory under the project's
feature directory:
```
project/jabs/features/
    video1/     # video name, with any _pose_est_vN suffix stripped
        0/      # identity 0: one cache, in whichever format the project uses
        1/      # identity 1
```

Each identity directory holds one cache, in one format, never both:

| Format  | Files in the identity directory                                        |
|---------|------------------------------------------------------------------------|
| Parquet | `metadata.json` (sentinel + metadata), `per_frame.parquet`, `window_<size>.parquet` (one per cached window size) |
| HDF5    | `features.h5` (all features plus metadata in file attributes)          |

`jabs-classify` and `jabs-cli compute-features` can optionally insert a pose-hash directory level
(`features/<video>/<pose hash>/<identity>/`); both layouts are handled by
`Project.clear_feature_cache()`.

Each cache records the `FEATURE_VERSION` it was computed with (an HDF5 file attribute, or the
`feature_version` key in `metadata.json`). Every read validates that value, along with the pose
hash and distance scale factor, in `FeatureCacheReader._validate()`:

```python
# packages/jabs-io/src/jabs/io/feature_cache/base.py
if metadata.feature_version != self._expected_feature_version:
    raise FeatureVersionException  # Forces recomputation!
```

**When to bump FEATURE_VERSION:**

You must increment `FEATURE_VERSION` whenever you make changes that would make cached features incompatible or incorrect. This includes:

1. **Adding a new base feature** to `BaseFeatureGroup`, `SocialFeatureGroup`, etc.
   - Example: Adding a new distance metric or angle calculation
   - Why: Old cache files won't have the new feature

2. **Modifying an existing feature's computation**
   - Example: Changing how angles are calculated, fixing a bug in distance computation
   - Why: Cached values would be wrong/outdated

3. **Changing feature names or structure**
   - Example: Renaming features, changing dict structure
   - Why: Loading code expects new structure

4. **Modifying window operations or signal processing**
   - Example: Adding new statistical operations, changing FFT bands
   - Why: Window features would be incomplete

5. **Changing how features are stored in the HDF5 cache**
   - Example: Modifying the HDF5 layout, adding/removing HDF5 metadata
   - Why: Loading/saving logic wouldn't match. HDF5 has no separate format version, so its
     layout changes ride on `FEATURE_VERSION`. A Parquet schema or encoding change bumps
     `PARQUET_FORMAT_VERSION` in `jabs-io` instead — see the constant ownership table in
     `docs/development/adr/0001-parquet-feature-cache.md`.

**How to bump:**

Simply increment the version number in `features.py` (both cache formats read the same constant,
so one bump invalidates every cache):

```python
# Before
FEATURE_VERSION = N

# After
FEATURE_VERSION = N + 1
```

**What happens after bumping:**

1. Next time `IdentityFeatures` is instantiated, it tries to load cached features
2. The reader sees a version mismatch between the cached metadata and `FEATURE_VERSION`
3. Raises `FeatureVersionException`
4. `load_cached_per_frame()` catches it and reports the cache as stale, which triggers
   recomputation:
   ```python
   if self._reader is None or not self.__load_from_file(detected):
       # Recompute features with new version
       self.__initialize_from_pose_estimation(pose_est)
   ```
5. New features are computed and cached with the new version
6. Users see one-time delay as all features are recomputed
7. Saved classifiers trained on the old version are refused: every classifier records the
   `FEATURE_VERSION` it was trained on (`_feature_version`), and `load()`/`from_file()` raise
   `ClassifierFeatureVersionError` (a `ValueError`, in `jabs.classifier`) when the recorded
   version is missing or differs. Training from an exported training file likewise refuses an
   export whose `feature_version` attribute differs (older exports record it only in the
   deprecated `file_version` attribute, which holds the same value and is not a file format
   version; the format version is `format_version`). The user has to retrain (and re-export
   training data).

**Additional cache invalidation mechanisms:**

Beyond version checking, `FeatureCacheReader._validate()` also invalidates the cache when:

- **Pose file changes**: `pose_hash` mismatch raises `PoseHashException`
- **Converter changes**: for a converted legacy pose file, a `converter_revision` mismatch
  (jabs-io's `CONVERTER_REVISION`, bumped when converter output changes) raises
  `PoseHashException`; unified pose files record none
- **Distance scale changes**: switching between pixel/cm units changes
  `distance_scale_factor` and raises `DistanceScaleException`

The Parquet reader adds one more check: `metadata.json` also stores a `format_version`
(`PARQUET_FORMAT_VERSION`, owned by `jabs-io`), and a mismatch there raises
`FeatureVersionException` as well. That version tracks the Parquet cache *layout* and is bumped
independently of `FEATURE_VERSION`, which tracks the feature *values*. See the constant ownership
table in `docs/development/adr/0001-parquet-feature-cache.md` for which change bumps which.

**Best practices:**

1. **Increment conservatively**: When in doubt, bump the version
2. **Document in commits**: Note version bumps in commit messages
3. **Communicate to users**: Feature version bumps may cause long recomputation times
4. **Test thoroughly**: Ensure new features work correctly
5. **Consider backwards compatibility**: If possible, design features to be additive rather than breaking

**Summary:**

This versioning system ensures that users never accidentally use stale or incorrect cached features, maintaining data integrity throughout the analysis pipeline.

##### Feature Filtering and Column Ordering

**What the cache stores**

The feature cache always stores **all computed features**, regardless of which feature groups the
user has enabled or disabled in the GUI or classifier settings. The enabled/disabled state is not
written to the cache.

**How filtering works**

`op_settings` (the user's enabled/disabled choices for social features, landmark features, signal
processing features, etc.) is passed to `IdentityFeatures` at construction time. Filtering happens
on the way *out* of the cache, inside `get_per_frame()` and `get_window_features()`, via the
private methods `_filter_base_features_by_op()` and `_filter_window_features_by_op()`. These
operate on the nested feature dict *before* it is converted to a DataFrame and passed to the
classifier. This means the cache never needs to be invalidated when the user changes which feature
groups are enabled.

Which feature modules the `social`, `segmentation` and `static_objects` settings turn off is defined
once, by `disabled_modules()` in `src/jabs/feature_extraction/feature_settings.py`. BALE filters with
it too, so it shows the features a classifier with those settings sees. A module belongs to the
setting of the feature group that computes it: `huddle_features` is part of `SocialFeatureGroup`, so
only the `social` setting turns it off, even though some of its values use segmentation when the pose
file has it.

Features that were never computed (e.g., social features for a v2 pose file, whose format holds one animal) are
simply absent from both the cache and the nested dict. Prediction does not fill them in: before computing features,
`jabs-classify`, `jabs-cli evaluate` and the GUI's Classify check the classifier's `social` and `segmentation`
settings against the pose's capabilities (`jabs.feature_extraction.require_pose_capabilities`) and refuse the file
with `PoseCapabilityError` (the GUI skips the video with a warning).

**Column ordering**

There is no explicit sorting of feature columns in the feature extraction or training code.
Column ordering in the DataFrames used for training comes from the cache backend, and both
backends end up alphabetical:

- **HDF5**: implicitly, via **h5py's alphabetical iteration** of group keys — iterating
  `features_h5["features/per_frame"]` yields dataset names in alphabetical order. This is an
  implementation detail of h5py, not an intentional JABS design decision.
- **Parquet**: explicitly — `ParquetFeatureCacheWriter` sorts feature columns before writing, and
  the reader preserves the file's column order, deliberately matching the HDF5 backend.

At classification time, `BaseClassifier._get_features_to_classify()` explicitly reorders the input
DataFrame to match the column names the classifier was trained on (`feature_names_in_` for
scikit-learn models, `get_booster().feature_names` for XGBoost). This means the column order
in the cache does not need to match the training order for correctness — the classifier is the
authoritative source of column ordering during inference.

**Implication for additional cache formats**

Any new cache backend that does not yield feature columns in alphabetical order would produce
different column orderings in training DataFrames than the existing backends. This would not
affect correctness (due to `_get_features_to_classify`), but sorting on write — as the Parquet
backend does — keeps caches consistent and easier to debug.

##### Testing New Features

Add tests in `tests/feature_extraction/`. See existing feature tests for examples of how to:
- Test per-frame feature computation
- Verify feature output shapes and data types
- Test with sample pose estimation data
- Handle edge cases (missing keypoints, invalid frames, etc.)

#### Classifiers

Classifiers wrap scikit-learn, XGBoost, LightGBM, or CatBoost models:

- Support for the classifier types in `ClassifierType` (Random Forest, HistGradientBoosting, XGBoost, LightGBM, CatBoost)
- K-fold cross-validation
- Model persistence and versioning

#### GUI Architecture

- **Main Window** (`main_window.py`): Application shell
- **Central Widget** (`central_widget.py`): Main workspace
- **Player Widget**: Video playback controls
- **Timeline Widget**: Behavior timeline visualization
- **Video List Widget**: Project video management

The GUI uses Qt's signal/slot mechanism for communication between components.

##### MessageDialog - Custom Error/Warning/Info/Confirm Dialogs

JABS provides a custom `MessageDialog` class for displaying errors, warnings, informational messages and Yes/No confirmations throughout the application. This dialog should be **preferred over PySide6's default dialogs** (`QMessageBox`) for consistency and enhanced functionality.

**Location:** `src/jabs/ui/dialogs/message_dialog.py`

**Why use MessageDialog instead of QMessageBox?**

1. **Consistent branding**: Matches JABS visual design and theming
2. **Expandable details**: Supports collapsible stack traces and debug information
3. **Rich text support**: Messages can include HTML formatting
4. **Custom icons**: Can display JABS-specific icons with tooltips

**Qt-Style API:**

The MessageDialog follows Qt's classmethod pattern (like `QMessageBox.critical()`):

```python
from jabs.ui.dialogs import MessageDialog

# Error dialog
MessageDialog.error(
    self,  # parent widget
    title="Load Error",
    message="Failed to load the project file.",
)

# Error with expandable stack trace
import traceback
try:
    load_project(path)
except Exception as e:
    MessageDialog.error(
        self,
        title="Project Load Error",
        message=f"An error occurred: {str(e)}",
        details=traceback.format_exc(),  # Expandable section
    )

# Warning dialog
MessageDialog.warning(
    self,
    title="Feature Recomputation Required",
    message="The selected window size has not been used before. Features will be computed during training.",
)

# Info dialog
MessageDialog.information(
    self,
    title="Success",
    message="Project loaded successfully!",
)

# Yes/No confirmation - returns True when the user clicks Yes
if MessageDialog.confirm(
    self,
    title="Delete Behavior",
    message="Remove this behavior and its predictions from the project?",
):
    delete_behavior()
```

**When to use each type:**

- **`MessageDialog.error()`**: Critical errors that prevent operation (file not found, invalid data, exceptions)
- **`MessageDialog.warning()`**: Non-critical issues that the user should be aware of (performance impacts, missing optional data)
- **`MessageDialog.information()`**: Successful operations, status updates, helpful tips
- **`MessageDialog.confirm()`**: Yes/No questions before a destructive or irreversible action. Unlike the other three, this returns a `bool` rather than a dialog result code

**Features:**

1. **Automatic title defaults**: If no title is provided, defaults based on message type ("Error", "Warning", "Information", "Confirm")

2. **Expandable details section**: 
   - Initially collapsed to keep dialog compact
   - Toggle button: "▶ Show Details" / "▼ Hide Details"
   - Monospace font suitable for stack traces and logs
   - Scrollable if content is long

3. **Rich text messages**:
   ```python
   MessageDialog.warning(
       self,
       message="Window size <b>60 frames</b> has not been used.<br><br>First training may be slow."
   )
   ```

4. **Custom icons with tooltips**:
   - Icons can display tooltips on hover
   - Configured in the `_get_icon_data()` method, which maps a message type to an
     image and an optional tooltip
   - Only `ERROR` has an image today; the other types fall back to the emoji in
     `_get_fallback_icon()`

**Migration from QMessageBox:**

**Before:**
```python
QMessageBox.critical(self, "Error", "Something went wrong")
QMessageBox.warning(self, "Warning", "Be careful")
QMessageBox.information(self, "Info", "Success!")
QMessageBox.question(self, "Confirm", "Are you sure?")
```

**After:**
```python
MessageDialog.error(self, title="Error", message="Something went wrong")
MessageDialog.warning(self, title="Warning", message="Be careful")
MessageDialog.information(self, title="Info", message="Success!")
MessageDialog.confirm(self, title="Confirm", message="Are you sure?")  # -> bool
```

**Best Practices:**

1. **Always include parent widget**: Pass `self` as first parameter for proper dialog centering and modality

2. **Use details for technical info**: Put user-friendly messages in `message`, technical details (stack traces, debug info) in `details`

3. **Be concise in messages**: Keep main message short and actionable; use `details` for verbose information

4. **Provide context in titles**: Use specific titles like "Project Load Error" instead of just "Error"

5. **Include actionable information**: Tell users what went wrong AND what they can do about it

**Testing MessageDialog:**

A test/demo script is available:

```bash
python -m jabs.ui.dialogs.message_dialog
```

This opens a window with buttons demonstrating the error, error-with-details,
warning and information dialogs.

### Data Flow

1. **Input**: Video files + Pose estimation HDF5 files
2. **Feature Extraction**: Compute behavioral features from pose keypoints
3. **Annotation**: User labels behaviors in the GUI
4. **Training**: Train classifiers on annotated data
5. **Prediction**: Apply trained classifiers to new data
6. **Visualization**: Display predictions in timeline

## Development Workflow

### Making Changes

1. **Create a feature branch:**

```bash
git checkout -b feature/my-new-feature
```

2. **Make your changes**

3. **Run tests:**

```bash
pytest
```

4. **Check code style:**

```bash
ruff check .
ruff format .
```

Pre-commit hooks will automatically run these checks, but you can run them manually.

5. **Commit your changes:**

```bash
git add .
git commit -m "Add new feature: description"
```

Pre-commit hooks will run automatically. Fix any issues before committing.

6. **Push and create a pull request**

### Running JABS During Development

After installing in development mode, you can run JABS commands:

```bash
# Launch GUI
jabs

# Initialize a JABS project
jabs-init /path/to/project

# Generate features for a pose file without requiring a JABS project (for batch processing)
jabs-cli compute-features --pose-file /path/to/pose_file.h5 --feature-dir /path/to/features

# Train a classifier from a training file exported by JABS
jabs-classify train /path/to/training.h5 my_classifier.h5

# Run batch classification
jabs-classify classify --classifier my_classifier.h5 --input-pose /path/to/pose_file.h5 \
    --out-dir /path/to/output

# Cross-validation report for a JABS project (the same report as the GUI's)
jabs-cli cross-validation /path/to/project

# View a video or pose file without a JABS project
jabs-viewer /path/to/video.mp4

# Access unified CLI
jabs-cli --help
```

### About `jabs-cli`: The Unified Command-Line Interface

**What is `jabs-cli`?**

`jabs-cli` is a unified command-line interface that consolidates smaller JABS utilities under a single entry point. Instead of having many separate standalone scripts, `jabs-cli` uses Click's group/command pattern to organize related functionality.

**Current commands:**

The set of commands changes often, so this guide does not list them. The
authoritative list is the one `jabs-cli` itself reports:

```bash
jabs-cli --help
jabs-cli <command> --help  # Get help for specific command
```

In the source, every command is registered on the `cli` group in
`src/jabs/scripts/cli/cli.py`. Each command is also documented for users in
[CLI Tools](../user-guide/cli-tools.md).

**Why use `jabs-cli` for new utilities?**

A command that needs only pose files, and nothing from the JABS application, belongs in
jabs-io's `jabs-pose-file` instead, so a pipeline can run it with only `jabs-io` installed.
Add it as an argparse subcommand in `jabs.io.internal.pose_file.cli`.

When adding other command-line functionality, prefer adding it to `jabs-cli` rather than creating a new standalone script because:

1. **Better organization**: Related commands are grouped under a single namespace
2. **Discoverability**: Users can find all utilities with `jabs-cli --help`
3. **Consistency**: Shared options (like `--verbose`) work across all commands
4. **Easier maintenance**: One codebase to maintain instead of many separate scripts
5. **Modern CLI patterns**: Uses Click for robust argument parsing and help text

**How to add a new command to `jabs-cli`:**

`jabs-cli` lives in the `src/jabs/scripts/cli/` package, not in a single module.
Each command gets its own module there, and `cli.py` is the group that ties them
together.

1. Create `src/jabs/scripts/cli/my_command.py` with a `click.command()`:
   ```python
   @click.command(name="my-command")
   @click.argument("project_dir", type=click.Path(...))
   @click.option("--my-option", help="Description")
   def my_command_entry(project_dir: str, my_option: str) -> None:
       """Brief description of what this command does."""
       # Implementation here
   ```
2. Import it in `src/jabs/scripts/cli/cli.py` and register it on the group:
   ```python
   from .my_command import my_command_entry

   cli.add_command(my_command_entry)
   ```
3. The command is now available as `jabs-cli my-command`

See `src/jabs/scripts/cli/compute_features.py` and its registration in `cli.py`
for a complete example. A few small commands are still defined inline in `cli.py`
with `@cli.command()`; prefer a separate module for new ones.

**Future direction:**

Some standalone scripts may be deprecated in favor of expanding `jabs-cli`. Candidates (non-exhaustive) for consolidation include:
- `jabs-init` → `jabs-cli init-project`

The former `jabs-project-merge` script has already been consolidated as `jabs-cli merge`; the standalone entry point was removed.

This consolidation would provide a more cohesive user experience and easier maintenance.

**When to create a standalone script:**

Create a standalone script (like `jabs` or `jabs-classify`) only if:
- It's a primary, frequently-used command that warrants top-level access
- It needs to be extremely simple to invoke (e.g., `jabs` to launch GUI)
- It has significantly different requirements or dependencies

For most utilities, adding to `jabs-cli` is the better choice.

### Debugging

- Use PyCharm, VS Code, or your preferred Python debugger
- Set breakpoints in source code
- Run scripts with debugger attached
- GUI debugging: Use Qt Creator's tools for widget inspection

## Testing

### Running Tests

```bash
# Run the main (application) test suite
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest tests/test_pose_file.py

# Run specific test
pytest tests/test_pose_file.py::test_function_name

# Run with coverage
pytest --cov=src/jabs --cov-report=html

# The reusable library packages have their own test suites; run them separately:
pytest packages/jabs-core/tests
pytest packages/jabs-io/tests
pytest packages/jabs-behavior/tests
pytest packages/jabs-vision/tests
```

### Optional Dependencies and the Test Environment

A plain `uv sync` installs neither the optional extras (`nwb`, `sleap`, `mlflow`,
`extra-classifiers`) nor `jabs-vision`, which is a workspace member but not a root
dependency. The main `tests/` suite runs fine that way, but some package suites do not.
To get the environment CI uses, run the same command CI runs
(see `.github/workflows/_run-tests-action.yml`):

```bash
uv sync --all-packages --all-extras --all-groups
```

Without it, these suites are partially or wholly unrunnable locally even though they
pass in CI:

| Suite | Plain `uv sync` | Needs |
|---|---|---|
| `packages/jabs-io/tests` | the NWB and SLEAP test modules skip; the rest pass | `--extra nwb` for the NWB tests, `--extra sleap` for the SLEAP tests |
| `packages/jabs-vision/tests` | every test module errors at collection | `--all-packages` (installs `jabs.vision` and torch) |
| `tests/scripts/test_convert_from_sleap.py` | skipped | `--extra sleap` |
| `packages/jabs-io/tests/internal/pose/test_convert_to_nwb_dandi_validation.py` | skipped | `--extra nwb --group nwb-test` (nwbinspector) |

A collection error is the one to watch for: pytest aborts the **entire** directory run
when a module fails to import, so a single missing extra takes every other test in that
package with it. If `pytest packages/jabs-vision/tests` reports
`ModuleNotFoundError: No module named 'jabs.vision'`, the environment is incomplete -
the tests are not broken.

#### Guard Optional Imports in Tests

For the same reason, a new test module that imports an optional dependency must guard
it. Use `pytest.importorskip("<module>")` before the guarded imports (see
`packages/jabs-io/tests/internal/pose/test_nwb.py` for the pattern) and add an `E402`
per-file ignore in `ruff.toml` for the imports that have to follow it. Qt imports in UI
tests use the existing `try`/`except ImportError` plus `pytest.mark.skipif` pattern
instead; keep non-Qt imports out of those blocks.

### Writing Tests

- Place tests in the `tests/` directory, mirroring the structure of `src/jabs/`
- Use pytest fixtures for common setup
- Use `tmp_path` fixture for temporary file operations
- See existing tests for patterns and examples

## Code Style and Standards

### Linting and Formatting: Ruff

JABS uses [Ruff](https://docs.astral.sh/ruff/) for both linting and formatting. Ruff is extremely fast and replaces multiple tools (flake8, isort, black, etc.).

#### Configuration

See `ruff.toml` for the complete configuration. Key settings:

- **Python version target**: 3.11
- **Line length**: 99 characters
- **Enabled rules**:
  - `E`: pycodestyle errors
  - `F`: pyflakes
  - `D`: pydocstyle (Google-style docstrings)
  - `I`: isort (import sorting)
  - `UP`: pyupgrade (modern Python syntax)
  - `B`: flake8-bugbear (common bugs)
  - `C4`: flake8-comprehensions
  - `SIM`: flake8-simplify
  - `RUF`: Ruff-specific rules

#### Running Ruff

```bash
# Check for issues
ruff check .

# Auto-fix issues
ruff check --fix .

# Format code
ruff format .

# Check and format in one go
ruff check --fix . && ruff format .
```

#### Pre-commit Hooks

JABS uses pre-commit hooks to enforce code quality automatically. After running `pre-commit install`, the hooks will run before every commit.

**What happens during a commit:**

1. `ruff check` runs to detect linting errors
2. `ruff format --check` runs to verify formatting

**If the hook fails:**
- Your commit will be **blocked**
- You'll see error messages indicating what needs to be fixed
- Fix the issues and try committing again

**Common workflow when hook fails:**
```bash
# Attempt commit (fails due to hook)
git commit -m "My changes"

# Fix issues automatically
ruff check --fix .
ruff format .

# Stage the fixes
git add -u

# Commit again (should succeed now)
git commit -m "My changes"
```

**Bypassing the hook (not recommended):**
```bash
git commit --no-verify -m "Skip pre-commit checks"
```

Note: Bypassing hooks is discouraged as it may cause CI/CD failures.

### Documentation Standards

- **Docstrings**: Use Google-style docstrings for all public functions and classes
- **Type hints**: Always use type hints for function parameters and return values
- **Comments**: Explain "why", not "what" (code should be self-documenting)

See existing code in `src/jabs/` for examples of well-documented functions and classes.

**User guide**: edit `src/jabs/resources/docs/user_guide/`, the only copy. It ships in the
package for the in-app help viewer, and `dev/docs.sh` copies it to the gitignored
`docs/user-guide/` when the online docs are built (`./dev/docs.sh build` or
`./dev/docs.sh serve` to preview locally). See `docs/DOCS_README.md`.

### Naming Conventions

- **Classes**: `PascalCase` (e.g., `VideoManager`, `FeatureExtractor`)
- **Functions/Methods**: `snake_case` (e.g., `load_project`, `compute_features`)
- **Constants**: `UPPER_SNAKE_CASE` (e.g., `MAX_WINDOW_SIZE`, `DEFAULT_FPS`)
- **Private members**: Prefix with `_` (e.g., `_internal_state`, `_helper_function`)
- **File names**: `snake_case` (e.g., `video_manager.py`, `feature_extraction.py`)

### Import Organization

Ruff's isort integration automatically organizes imports into three groups:

1. Standard library imports
2. Third-party imports
3. Local application imports

See `ruff.toml` for configuration details.


## Building and Distribution

### Version Management

Version is managed in `pyproject.toml`:

```toml
[project]
version = "0.38.1"
```

The version module (`src/jabs/version/`) reads this at runtime.

**Note:** For complete release instructions, see the [CI/CD and Release Management](#cicd-and-release-management) section below.

## CI/CD and Release Management

JABS uses GitHub Actions for continuous integration and automated releases to PyPI. The CI/CD pipeline is defined in `.github/workflows/` and automatically manages package building, testing, and publishing.

### Pull Request Checks

Pull requests to the `main` branch trigger automated checks to ensure code quality and functionality:

1. **Code Formatting and Linting**: Ensures code adheres to style guidelines using ruff
2. **Test Execution**: Runs the full test suite to verify functionality

### Automated Release Process

The release process is triggered automatically when the version number in `pyproject.toml` is changed on the `main` branch:

1. **Version Detection**: The workflow monitors changes to `pyproject.toml` and extracts the version number
2. **Pre-release Detection**: Versions containing letters (e.g., `1.0.0a1`, `2.1.0rc1`) are automatically marked as pre-releases
3. **Build Pipeline**: If version changed, the system runs:
   - Code formatting and linting checks
   - Test execution
   - Package building with `uv build`
4. **PyPI Publishing**: Successfully built packages are automatically published to PyPI
5. **GitHub Release**: A corresponding GitHub release is created with build artifacts

### Release Workflow Files

- **`.github/workflows/release.yml`**: Main release workflow that orchestrates the entire process
- **`.github/workflows/_format-lint-action.yml`**: Reusable workflow for code quality checks
- **`.github/workflows/_run-tests-action.yml`**: Reusable workflow for test execution
- **`.github/workflows/pull-request.yml`**: CI checks for pull requests

### Creating a New Release

To create a new release:

1. Update the version number in the root `pyproject.toml`:
   ```toml
   version = "X.Y.Z"  # for stable releases
   version = "X.Y.Za1" # for alpha pre-releases
   version = "X.Y.Zrc1" # for release candidates
   ```

2. Sync the version to all sub-packages and update README URLs:
   ```bash
   ./dev/sync-versions.sh          # propagate root version to all packages/* and rewrite README.md URLs
   # ./dev/sync-versions.sh --dry-run  # preview without writing
   # ./dev/sync-versions.sh --no-readme  # skip README URL rewrite
   ```

   By default, `sync-versions.sh` also rewrites all GitHub URLs in `README.md` from
   the previous release tag to `blob/vX.Y.Z/`, so the PyPI README
   links to files at the exact release tag rather than `main`. This should only be done 
   immediately prior to releasing a new JABS version, otherwise these will be broken links.

3. Re-lock the uv lock file:
   ```bash
   uv lock
   ```

4. Commit and push the change:
   ```bash
   git add pyproject.toml packages/*/pyproject.toml uv.lock README.md
   git commit -m "Bump version to X.Y.Z"
   ```

5. Merge your changes into the `main` branch via a pull request

6. The CI/CD pipeline will automatically:
   - Detect the version change
   - Run all quality checks and tests
   - Build and publish the package to PyPI
   - Create a GitHub release with generated release notes

### Environment Requirements

The release workflow requires:
- **PyPI API Token**: Stored as `PYPI_API_TOKEN` in GitHub repository secrets

## Tips for Developers

### Adding a New Feature Type

See the detailed [Feature Extraction](#feature-extraction) section in Software Architecture for a complete guide.

**Quick steps:**

1. Create a new class inheriting from `Feature` in `src/jabs/feature_extraction/`
2. Implement `per_frame(identity)` method to compute feature values
3. Register the feature in its `FeatureGroup` (e.g., `BaseFeatureGroup`)
4. Add tests in `tests/feature_extraction/`
5. Bump `FEATURE_VERSION` in `src/jabs/feature_extraction/features.py`

**Example locations:**
- Individual features: `src/jabs/feature_extraction/base_features/angles.py`
- Feature groups: `src/jabs/feature_extraction/base_features/base_group.py`
- Registration: `src/jabs/feature_extraction/features.py`

### Adding a New Classifier

1. Add the enum value to `ClassifierType` in `packages/jabs-core/src/jabs/core/enums/classifier_types.py`
2. Add a factory and register it in `_BINARY_FACTORIES` and `_MULTICLASS_FACTORIES` in `src/jabs/classifier/factories.py`
3. Update `clean_features()` in `src/jabs/classifier/classifier_utils.py` if the classifier handles missing values natively
4. Ensure scikit-learn compatibility and empty feature-importance handling in `training_report.py` / `cross_validation.py` if needed (the GUI dropdown populates dynamically from `Classifier().classifier_choices()`)
5. Add an encode/decode pair to `MODEL_CODECS` in `src/jabs/classifier/model_codecs.py`, so trained classifiers of the type can be saved, and a small saved classifier to `tests/classifier/saved_classifiers/`, which checks that later releases still load it. Use the library's own model format if it has one that is stable across versions; never pickle
6. Add unit and integration tests and update `classifier-types.md` / `cli-tools.md` in `src/jabs/resources/docs/user_guide/`

### Extending the GUI

1. Create new widget classes in `src/jabs/ui/`
2. Use Qt Designer for complex layouts (optional, all existing widgets are hand-coded)
3. Connect signals and slots for communication
4. Follow existing widget patterns
5. Test with various data scenarios

### Adding New CLI Utilities

**Prefer adding to `jabs-cli` over creating standalone scripts.** A command that needs only
pose files goes in jabs-io's `jabs-pose-file` (`jabs.io.internal.pose_file.cli`) instead.

See the detailed [`jabs-cli` section](#about-jabs-cli-the-unified-command-line-interface) in Development Workflow for:
- Why `jabs-cli` is the preferred approach
- How to add a new command
- When standalone scripts are appropriate

**Quick example:**
1. Add a module under `src/jabs/scripts/cli/` holding a `@click.command()` function
2. Use Click decorators for arguments and options
3. Register it with `cli.add_command()` in `src/jabs/scripts/cli/cli.py`
4. Command is immediately available as `jabs-cli <your-command>`

## Getting Help

### Resources

- **Main Repository**: https://github.com/KumarLabJax/JABS-behavior-classifier
- **Issue Tracker**: https://github.com/KumarLabJax/JABS-behavior-classifier/issues
- **User Guide**: [User Guide (Markdown)](../user-guide/overview.md)
- **Contact**: jabs@jax.org

### How to Get Support

- Check existing issues on GitHub
- Review the user guide and documentation
- Contact the development team at jabs@jax.org
- Review code comments and docstrings for implementation details

---

This guide is maintained alongside the code; `git log docs/development/development.md`
shows when it last changed.


