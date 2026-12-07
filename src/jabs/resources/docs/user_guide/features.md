# Per-Frame Features

> **Rotation- and scale-invariant segmentation moments (`FEATURE_VERSION = 21`):**
>
> 1. **Heading-aligned moments (`Moments`):** The 14 central (`mu*`) and normalized central
>    (`nu*`) segmentation image moments are now analytically rotated into the animal's egocentric
>    bearing frame (`+x'` along the animal's heading, `+y'` perpendicular) rather than fixed
>    camera `(x, y)` axes. Mask area (`m00`) is unchanged and remains finite whenever
>    segmentation is present; rotated `mu*` and `nu*` moments are `NaN` on frames where the
>    animal's bearing is missing.
> 2. **Dimensionless `nu*` and `HuMoments`:** `MomentInfo.get_pixel_power` now returns `0` for
>    the dimensionless normalized central moments (`nu20..nu03`), which were previously multiplied
>    by `pixel_scale**(p + q + 2)`. This keeps both `nu*` and `HuMoments` (`hu1..hu7`) invariant
>    to `cm_per_pixel` across rigs with different resolutions or camera heights.
>
> Together, these changes make segmentation features invariant across both arena orientation
> (for example, bottom- vs. right-hopper layouts such as DAX2 and DAX3) and pixel-scale
> differences. Because cached moment and Hu moment values change, existing feature caches are
> recomputed and classifiers trained on earlier versions must be retrained.

> **Unified pose file semantics (`FEATURE_VERSION = 20`):** JABS now reads every pose file, legacy
> or unified, through the unified pose file format, and features follow that format's rules.
> Feature names do not change, but values can, so every feature cache is recomputed and
> **classifiers trained with earlier versions must be retrained** (JABS refuses to load them, and
> training data exported with earlier versions must be exported again). The user-visible changes:
>
> 1. **A social classifier refuses a file without social features:** social features follow the
>    pose file's format, as before: a file that can hold several animals has them even when it
>    holds one mouse (its closest distances are `NaN`, contact count 0, group size 1). That is
>    every legacy v3+ file, and a unified file with more than one slot. A v2 file, or a unified
>    file with one slot, has none, and a classifier trained with social features now refuses to
>    classify it with a message naming the file (`jabs-classify` exits, the GUI skips the video
>    with a warning) instead of failing with a `KeyError`.
> 2. **Social features are project-wide:** a project offers social features only if every usable
>    video's pose file has them (the intersection of the pose files' capabilities across the
>    project's videos, as for segmentation and landmarks), so a project with a v2 video has none,
>    as before.
> 3. **v3 bearings:** the bearing of a v3 identity (and features built on it, such as angular
>    velocity) is `NaN` in frames where its base neck or base tail keypoint is invalid, as for
>    other versions.
> 4. **v4 and later identities:** an instance whose embedding id is 0 (not assigned to an
>    identity) goes to a tail slot, which is never a JABS identity; such files could not be
>    opened before. An identity is present in a frame when the pose file marks it usable or,
>    when the file does not say, when it has at least 3 valid keypoints other than the mid and
>    tip of the tail.
> 5. **Frame rate from the file:** velocities and signal (frequency) features use the frame rate
>    recorded in the pose file, falling back to 30 fps when it records none. Converted legacy
>    files record none, so legacy projects keep 30 fps.
>
> Invalid keypoints (by the format's point validity rule) are `NaN` throughout, and
> segmentation contours are paired with identities by pose slot.

## Egocentric Animal Features

142 features from 12 animal keypoints

* point mask (boolean, 12 values)
* pairwise distances between all points (66 values)
* angles between a subset of connected points (11 values)
    * nose, base neck, right front paw
    * nose, base neck, left front paw
    * right front paw, base neck, center spine
    * left front paw, base neck, center spine
    * base neck, center spine, base tail
    * right rear paw, base tail, center spine
    * left rear paw, base tail, center spine
    * right rear paw, base tail, mid tail
    * left rear paw, base tail, mid tail
    * center spine, base tail, mid tail
    * base tail, mid tail, tip tail
* angular velocity (using base tail → base neck bearing)
* velocities (each velocity listed below consists of four features – the direction and magnitude components as well as the sine and cosine of the direction component)
    * centroid
    * 12 keypoints

## Social features (pose files that can hold several animals)

37 features from social context (available when every pose file in the project can hold more than one animal: legacy v3+ files, and unified files with more than one slot, even when a file holds one mouse; with automatic segmentation-contour refinement when the pose files have segmentation, such as legacy v6+ files):

* **Nearest-neighbor & coat-contact distances (`closest_distances`, 5 values):**
    * `closest social distance`: Euclidean distance between the subject's skeletal body convex hull and the nearest cagemate's skeletal convex hull (scaled by `pixel_scale` to `cm` when `cm_per_pixel` is set, or `px` otherwise).
    * `second closest social distance`: Euclidean distance between the subject's skeletal convex hull and the second-nearest cagemate's skeletal convex hull (distinguishes 2-animal pairs from 3-animal groups).
    * `closest social segmentation distance`: Minimum fur-to-fur boundary distance between the subject's outer segmentation mask contour (`seg_data` in v6+ pose files) and the nearest cagemate's segmentation contour (falls back to `closest social distance` when segmentation masks are absent). Because skeletal keypoints sit *inside* the body while huddling animals press their outer soft flanks together, measuring the outer coat contour captures physical fur contact directly.
    * `second closest social segmentation distance`: Minimum outer segmentation contour distance to the second-nearest cagemate.
    * `closest social segmentation distance body units`: Dimensionless, camera-height-invariant coat distance normalized by the subject's characteristic body length ($\text{closest segmentation distance} / \max(0.25 \times \text{Perimeter}, \sqrt{\text{Hull Area}}, 1.0)$), where $0.25 \times \text{Perimeter}$ provides the primary body-length scale for elongated mouse hulls (and remains stable when 3 nearly-collinear spine keypoints cause polygon area to collapse toward zero) while $\sqrt{\text{Hull Area}}$ bounds compact/curled postures, so classifiers generalize across arena zoom levels and juvenile vs. adult body sizes without requiring `cm_per_pixel` calibration.
* **Multi-animal huddling topology, torso-blob morphology & partner quiescence (`huddle_features`, 10 values):**
    * `social contact count`: Number of other animals currently in physical body contact with the subject (`0`, `1`, `2`, ...), evaluated on a symmetric per-frame pairwise contact graph so all animals in a cluster agree.
    * `social connected group size`: Total number of animals in the subject's connected contact cluster (`1` = isolated, `2` = dyadic pair, `3` = 3-animal group), computed via breadth-first search (BFS) on the symmetric frame contact graph so both triangular piles and side-by-side linear chains (`A–B–C`, where outer mice `A` and `C` touch opposite flanks of middle mouse `B`) are recognized as a 3-animal group by every member.
    * `social chain bottleneck distance`: Threshold-free continuous single-linkage (minimax) coat distance connecting the subject and its two nearest cagemates into a 3-animal cluster, computed as the second-smallest edge of the 3-animal triangle (`sorted(d_1, d_2, d_12)[1]`, the maximum edge of the 3-node minimum spanning tree). Across 298 three-mouse huddles (`71.1%` triangular heaps + `28.9%` linear `A–B–C` chains), `99.7%` (`297 / 298`) have `sorted(d_1, d_2, d_12)[1]` $\le 3\text{ px}$, allowing tree classifiers (`XGBoost` / `RandomForest`) to learn 3-animal huddling without any hard-coded pixel threshold.
    * `closest neighbor speed`: Centroid speed of the nearest cagemate (via `identity_centroids`), allowing classifiers to separate **mutual quiescence** (both partners sleeping/resting in a huddle) from **unilateral contact** (an active cagemate walking past or sniffing a stationary mouse).
    * `second closest neighbor speed`: Centroid speed of the second-nearest cagemate, allowing classifiers to distinguish 3-animal huddles where all 3 animals are asleep from piles where 2 animals sleep while the 3rd grooms or shifts posture.
    * `torso blob distance`: Minimum boundary distance (`cm` when calibrated, `px` otherwise) between resolution-invariant morphologically opened torso blobs (stripping tails cleanly on both standard open-field and 4K home-cage cameras, and falling back to tail-free skeletal torso hulls on keypoint-only `v3–v5` files).
    * `torso blob centroid distance`: Minimum centroid-to-centroid distance between tail-stripped torso blobs.
    * `torso connected group size`: Effective animal count in the connected torso-blob cluster, preserving full group headcount when deep piles occlude/bury cagemates.
    * `torso group blob hull area`: Convex hull area per animal (`torso_hull_area / effective_group_size`, in `cm^2` when calibrated) of the connected torso cluster.
    * `torso group blob solidity`: Compactness ratio (`union_area / convex_hull_area`) of the connected torso cluster.
* **Field-of-view (FoV) social metrics (4 values):**
    * `closest social distance in FoV`: Distance to the nearest cagemate within the subject's $240^\circ$ visual field of view ($\pm 120^\circ$ from the `BASE_NECK` $\to$ `NOSE` heading vector; scaled by `pixel_scale` to `cm` when `cm_per_pixel` is set).
    * `angle of closest social distance in FoV` (plus `sine` and `cosine` components).
* **Pairwise keypoint social distances (18 values):**
    * `pairwise_social_distances` (9 values): All $3 \times 3$ pairwise distances between (`NOSE`, `BASE_NECK`, `BASE_TAIL`) of the subject and the closest cagemate.
    * `pairwise_social_fov_distances` (9 values): All $3 \times 3$ pairwise distances between (`NOSE`, `BASE_NECK`, `BASE_TAIL`) of the subject and the closest cagemate inside the field of view.

> **Unit Consistency, Resolution-Invariant Torso Blobs & Occlusion Resilience (`FEATURE_VERSION = 19`):**
>
> 1. **Unit Alignment (`pixel_scale`):** `closest social distance`, `closest social distance in FoV`, and `torso blob*` features apply `pixel_scale` (`cm` when `cm_per_pixel` is configured, `px` otherwise), matching `pairwise_social_distances`. Existing classifiers using these features will see `cm`-scaled values when retrained on calibrated projects.
> 2. **Nose Occlusion Decoupling:** Nearest-neighbor identity and body-hull distances depend only on valid body hulls (`>= 3` body keypoints), while `NOSE` and `BASE_NECK` are required only for directional Field-of-View (`FoV`) features. When a sleeping mouse tucks its nose under a cagemate, social distance and huddling features remain valid instead of dropping to `NaN`.
> 3. **Segmentation-Contour Hull Fallback & Resolution-Invariant Torso Blobs (v6+):** If a mouse buried at the bottom of a 3-animal pile has fewer than 3 confident skeletal keypoints (`confidence > 0.30`), hull-based social distance and group features use a fallback convex hull built from its visible segmentation contour (`seg_data`), with zero additional fur margin so the coat is not double-counted, while centroid speeds continue to use skeletal `identity_centroids` to avoid boundary jumps. Five `torso*` features strip tails via morphological opening scaled dynamically to each video's characteristic body length, attribute occluded cagemates across arbitrary group sizes, use exact `unary_union` cluster areas, and despike 1–2 frame mask dropouts within contiguous non-`NaN` segments.
> 4. **Point Velocity Direction Convention:** Every `<KEYPOINT> velocity direction` value (and its `sine` and `cosine`) is rotated by 180 degrees compared with earlier versions. A keypoint moving along the animal's bearing now reads `0` (it previously read `-180`), the same convention as `centroid_velocity_dir`. Retrain classifiers that use these features; exported feature values from earlier versions are not comparable.

![Visual Guide to Multi-Animal Social & Huddle Features](imgs/social_huddle_features_explainer.png)

![Social Chain Bottleneck Distance: Solving the 3-Mouse Sandwich Row Problem](imgs/social_chain_bottleneck_explainer.png)

## Static object features (pose files with landmarks, such as legacy v5+)

### Arena Corners

9 features from arena corners

* distance to corner using the convex hull center
* distance to nearest wall using the convex hull center
* distance to arena center using the convex hull center
* bearing to corner using angle of the base neck - nose vector
    * bearing to corner sine
    * bearing to corner cosine
* bearing to arena center using angle of the base neck - nose vector
    * bearing to arena center sine
    * bearing to arena center cosine

### Water Spout (Lixit)

15 feature from lixit

* distance from each keypoint to nearest lixit (12 values)
* bearing to lixit
* bearing to lixit sine
* bearing to lixit cosine

When more than one lixit is present, the nearest lixit is selected per frame using the distance
from the mouse centroid to each lixit tip. Using the centroid rather than a single keypoint (such
as the nose) keeps this selection stable when individual keypoints are missing from the pose.

### Water Spout (Lixit) extended (experimental)

Optionally supports extended set of lixit features if the lixit is labeled with three keypoints (tip, left side, right side).

2 additional extended features: 

* cosine of angle between the vector going from the tip of the lixit to the middle of the two sides
    and the vector going from the mouse's centroid to the nose
* cosine of angle between the vector going from the tip of the lixit to the middle of the two sides
    and the vector going from the mouse's base tail to the centroid

### Food Hopper

10 features from food hopper

* signed distance from keypoint to food hopper border (positive = inside, negative = outside)
    * nose
    * left ear
    * right ear
    * base neck
    * left front paw
    * right front paw
    * center spine
    * left rear paw
    * right rear paw
    * base tail

## Segmentation (pose files with segmentation, such as legacy v6+)

32 features from segmentation data

* 15 egocentric (translation- and rotation-invariant) image moments aligned to the animal's bearing (`nu*` dimensionless and scale-invariant)
* 7 scale- and rotation-invariant hu image moments
* 10 shape descriptors

# Window Features

Window features describe how a specific per-frame feature may be changing over time. We use a centered window around the frame of interest. These calculated features are added to the total feature vector. Window features calculated are different whether or not the per-frame feature is non-circular or circular.

## Non circular measurements

### Standard Statistical Summaries

* Mean
* Median
* Standard Deviation
* Skew
* Kurtosis
* Maximum
* Minimum

### Signal Processing Summaries

Since signal processing features use the same window size as the standard statistics, some frequency bands may not contain any observable values. When this occurs, the feature is padded with zeros and is ignored by the classifier. We do not zero-pad the input feature vector to a specific size so that we can observe frequencies.

* Power Spectral Density Sum
* Power Spectral Density Maximum Power
* Power Spectral Density Minimum Power
* Power Spectral Density Mean Power
* Power Spectral Density Mean Power in a Band
    * 0.1Hz to 1Hz
    * 1Hz to 3Hz
    * 3Hz to 5Hz
    * 5Hz to 8Hz
    * 8Hz to 15Hz
* Power Spectral Density Standard Deviation
* Power Spectral Density Skew
* Power Spectral Density Kurtosis
* Power Spectral Density Median
* Frequency with Maximum Power

## Circular measurements

These features contain ciruclar measurements and need to be treated differently. As such, different window features are calculated for them.

### Statistical Summaries

* Circular Standard Deviation
* Circular Mean

#### Circular Feature List

* Angles
* Bearings

# Methods of handling Missing or Infinite Data

Features only propagate NaN (not a number) values forward to indicated missing or invalid data. Infinity and negative infinity values are converted to NaNs. Different parts of the software will handle NaN values differently, described below.

## Classifiers

### XGBoost Classifier

XGBoost classifiers support handling missing data.

### Random Forest and Gradient Boosting Classifiers

These classifiers do not support missing data. Feature vectors are padded with zeros where missing data is found.

## Per-Frame Features

When the input prediction required to calculate the feature is missing, the feature value for that frame stores a NaN value.

## Window Features

When a feature in a window is not present, the missing value is masked out for the window operation. For example, a mean operation of window size 5 (11 values) with 1 missing value will simply calculate the mean of 10 values.

This may have adverse effects for skew and kurtosis estimates, as the window may shift based on where the data is missing, providing a wrong estimate for the central frame.

## Signal Features

Per-frame features fill missing values with zeros before passing into the FFT.

# Extra Features calculated, but not used in a classifier

These features are calculated and stored in cached feature files outside the `features` folder. These features are excluded from being available features during classifier training. Features present here are either allocentric or otherwise represent information that may be useful when postprocessing behavior calls. For example, if you train a chase classifier, one may be interested in inspecting which other mouse the individual is chasing. Inspecting the closest mouse in field of view during each chase bout would provide that information.

## Closest Objects

For calculating distances and bearings to nearby items, sometimes there are multiple items to choose from. For the following objects, we identify which object is closest by using the current mouses convex hull centroid and the other object.

* Closest mouse index
* Closest mouse index in field of view
* Closest arena corner index
* Closest water spout (lixit) index

## Wall Distances

When calculating the nearest arena wall distance, we also calculate the perpendicular distance from the animal centroid to every wall.

* Perpendicular distance to all 4 walls
* Average wall length
