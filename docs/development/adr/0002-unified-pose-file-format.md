# ADR 0002: Unified Pose File Format

## Status

Proposed

## Context

The pose format has been extended seven times. Each extension was reasonable in isolation; the
accumulated result is that every consumer must know which version it is reading, and the version is
encoded in the *filename*. Reading a pose file today means dispatching to one of seven classes
(`pose_est_v2.py` … `pose_est_v8.py`), each of which knows a slightly different dialect of the same
idea.

The dialect differences are not cosmetic:

- **Coordinate order is per-dataset.** `poseest/points` is (y, x); `static_objects/corners` is
  (x, y); `poseest/seg_data` is (x, y); `dynamic_objects/fecal_boli/points` is (y, x). The
  producer's own specification says of dynamic objects that "x,y or y,x sorting may be different
  per-static object."
- **Padding collides with data.** `poseest/points` pads with `0`, which is a valid pixel
  coordinate. Validity is therefore recovered from `confidence > 0`, and then re-derived a second
  time by each consumer applying its own threshold — JABS uses `MINIMUM_CONFIDENCE = 0.3`.
- **One integer carries three meanings.** In `poseest/instance_embed_id`, `0` means invalid,
  `1…N` means identity, and `> N` means "valid instance we could not assign to an identity."
- **The coordinate space is not recorded.** No version stores frame width or height. A pose file
  cannot state the pixel space its own coordinates live in, so it cannot be validated, rendered or
  sanity-checked without the video beside it.

### The tell: one transform, written three times

Because slots in `points` are detector order rather than identity, every consumer that wants
per-animal data performs the same scatter-and-flip. That code exists independently in three
repositories:

| Location | What it does |
|---|---|
| `src/jabs/pose_estimation/pose_est_v4.py` | scatters by `instance_embed_id`, flips (y,x)→(x,y), NaNs sub-threshold points |
| `src/jabs/pose_estimation/pose_est_v4.py` (`_cache_poses`) | writes the result to a second HDF5 file per video |
| `JABS-postprocess/.../analysis_utils/clip_utils.py` | reimplements the same scatter and flip |

JABS additionally maintains an entire per-video cache file whose only purpose is to memoize that
transform, plus `jabs/cache/pose_attribute_cache.json` to memoize the small attributes that a
project-load scan would otherwise reread from every pose file.

### What the files actually contain

Measured from a one-hour single-mouse `pose_est_v6.h5` (108,150 frames, 33 MB on disk):

| dataset | stored | uncompressed | read by |
|---|---:|---:|---|
| `poseest/points` | 5.19 MB | 5.19 MB | everything |
| `poseest/confidence` | 5.19 MB | 5.19 MB | everything |
| `poseest/id_mask` | 0.11 MB | 0.11 MB | everything (v4+) |
| `poseest/instance_embed_id` | 0.43 MB | 0.43 MB | everything (v4+) |
| `poseest/instance_id_center` | <0.01 MB | <0.01 MB | JABS (shape only); JABS-postprocess (data) |
| `poseest/identity_embeds` | 0.43 MB | 0.43 MB | JABS-postprocess (`attrs["network"]`) |
| `poseest/instance_track_id` | 0.43 MB | 0.43 MB | clip utilities (v3 path) |
| `poseest/instance_embedding` | 5.19 MB | 5.19 MB | nothing outside producer tests |
| `poseest/seg_data` | 16.52 MB | **1,184 MB** | segmentation features |

Two observations shaped this design. `instance_embedding` is 5.19 MB per mouse-hour that no
consumer reads — but `identity_embeds` and `instance_id_center`, which look equally vestigial from
inside JABS, are read by `JABS-postprocess` for cross-video identity linking. A redesign that
trusted one repository's usage would have deleted them.

And `seg_data` expands 72× on read, because the array's shape must accommodate the single longest
contour in the whole video:

| file | real data | dense uncompressed | stored |
|---|---:|---:|---:|
| v6 · 1 mouse · 1 hour | 7.3% | 1,184 MB | 16.5 MB |
| v8 · 3 mice · 60 seconds | 0.82% | 1,123 MB | 3.4 MB |

### Identity slots are often not aligned — and the format never promised it

| file | version | slots | valid instances in the wrong slot |
|---|---|---:|---|
| 1-mouse 1 hr (JABS-pose) | v6 | 1 | 0 / 108,150 |
| 3-mouse clips ×3 (JABS-pose) | v8 | 3 | 0 / ~3,600 each |
| multi-mouse test file | v6 | 5 | 1,102 / 2,444 |
| multi-mouse samples ×2 | v5 | 5 | 10,914 / 14,393 |
| JABS Hub dev, `spal_seg_and_pose_multihead_effv2s_fpn_12kp_2026-06-04_v1` ×62 | v8 | 1–4 | 121,945 / 275,114 (44%) |
| JABS Hub dev, `pose_v4` ×52 | v8 | 2–6 | 161,058 / 266,343 (60%) |
| one clip, `spal_seg_and_pose_multihead_effv2s_fpn_12kp_2026-10-22_dax3_pseudo_v1_60ep` | v8 | 5 | 1,903 / 5,002 (38%) |

In the last three rows, measured by the JABS Hub in 2026-11 (the first two by its census of dev
uploads, the third by a probe of one file), "wrong slot" means a valid instance (`id_mask == 0`)
whose `instance_embed_id` *e* is not at index *e − 1*; the earlier rows were measured before that
definition was written down. The JABS-pose clips are reported aligned. Files from three other
models, all v8, are not: the census found 52% of 541,457 valid instances out of slot. Alignment is
therefore a property of a particular pipeline, never of the format version. Because
the format never guaranteed it, every consumer scatters defensively, and it genuinely must. The
converter scatters unconditionally (Conversion).

### Requirements

Hard requirements, agreed with the JABS tech lead:

1. Readable on HPC with `h5py` alone — no service, no special runtime.
2. Partial / range reads over cloud object storage, for the in-browser pose overlay.
3. One file per video.
4. Efficient whole-file sequential reads for training and feature extraction.

Nice to have: a community-standard archival form (satisfied by an NWB converter, lossy accepted —
see `docs/development/jabs-nwb-format.md`), and enough self-description that a collaborator
without JABS can find the keypoints.

Requirements 2 and 4 pull in opposite directions and together decide the chunking policy.
Requirement 1 plus "one file" rules out a directory-based store such as Zarr.

## Decision

**One format, one reader, forever additive.** A file declares its contents in a manifest; a reader
asks what a file *contains*, never how old it is. Data JABS does not understand is a first-class
citizen with declared axes, not an escape hatch.

### Design goals

1. **Scope is the per-video pose file.** Inference output only, read-only once written. Labels,
   features, predictions and classifiers stay where they are.
   Extended by ADR 0003 (embedding components).
2. **One HDF5 file**, readable with `h5py` and nothing else.
3. **Identified by root attributes, never by filename.** `<video>_pose.h5` is a recommended
   convention that carries no meaning.
4. **Additive-only, with a declared contents manifest.** Components may be added; never removed,
   renamed or re-meaninged. `schema_revision` is diagnostic — **no reader may branch on it**.
5. **Wrong data is corrected by regenerating files.** Files are read-only and reproducible from
   video, so a semantic error is fixed by re-running rather than by mutation or version-gating.
   Deprecate-in-place stays available case by case.
6. **Two tiers of extension.** First-class components declare axes, dtype, units and missing-value
   policy in the manifest. Tier-1 *attachments* declare nothing; any tool that transforms the file
   preserves them verbatim and records the transformation, and never silently drops them.
7. **`jabs.*` is reserved; everyone else uses reverse-DNS.** JABS's own optional data —
   segmentation, static objects, dynamic objects — are components like any other.
8. **Keypoints are frame-major with identity-aligned slots.** Slot *k* means identity *k*. Instances
   the identity step could not assign live in tail slots, so the pre-identity view survives and
   identity resolution never becomes a one-way door.
9. **Identity ids are slot indices, zero-based, with no sentinel.** Presence is a mask.
10. **The skeleton is declared in the file, and required.** Arbitrary keypoint sets are legal;
    multiple skeletons in one file are not precluded.
11. **Absence is stated, never encoded in-band.** Floats use `NaN`; everything else uses an explicit
    mask or an explicit length. Sentinels are banned. Keypoint validity is *both* raw confidence and
    a producer mask, with the threshold recorded.
12. **Each component kind has one baseline encoding.** Readers must implement the baseline and may
    implement others; producers are strongly encouraged to write it and may override per run. A
    component may also carry named **alternates**: derived copies of its data in another encoding,
    which a reader may use and a tool may drop.
13. **Keypoint-scale data is uncompressed and chunked along frames**; segmentation-scale data is
    chunked and compressed.
14. **The file knows its video and its time base**, including frame width and height.
15. **Provenance is per-component, with an append-only history** that records what a converter had
    to invent.
16. **A valid file is a well-formed manifest.** Every component is optional; consumers declare their
    own requirements. `jabs-io` owns the specification, the validator and the conformance fixtures.

## Specification

Revision 1. All paths are absolute HDF5 paths. All JSON documents are UTF-8.

### File identification

Root group attributes:

| attribute | HDF5 type | value |
|---|---|---|
| `jabs_format` | variable-length UTF-8 string scalar | `"jabs.pose-file"` |
| `schema_revision` | `int32` scalar | `1` |

A reader identifies the format by `jabs_format` alone. `schema_revision` is recorded for
diagnostics and provenance; **branching on it is a specification violation**. Legacy files are
distinguishable in the same header read by the presence of `poseest/version` and the absence of
`jabs_format`.

### Top-level layout

```
/                                   attrs: jabs_format, schema_revision
/manifest                           scalar UTF-8 string — contents declaration (JSON)
/provenance                         scalar UTF-8 string — provenance + history (JSON)
/jabs/pose/…                        ┐
/jabs/identity/…                    │
/jabs/segmentation/…                │ first-class components
/jabs/static_objects/…              │
/jabs/dynamic_objects/…             │
/jabs/time/…                        ┘
/org.example.thing/…                foreign first-class components (reverse-DNS)
/attachments/…                      tier-1 opaque payloads
```

### Component identifiers and namespaces

A component id is a dot-separated lowercase path with at least two segments:

```
^[a-z0-9]([a-z0-9_-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9_-]*[a-z0-9])?)+$
```

The first segment is the namespace root. `jabs` is reserved for components defined by this
specification. Any other producer **must** use a reverse-DNS root of at least two segments
(`org.jax.gait.stride_length`, `edu.example.lab.whisker_angle`). This rule is what makes
"add a component" a safe operation for a party that has never spoken to the JABS maintainers.

### The manifest

`/manifest` is a scalar dataset holding one JSON object.

#### JSON Schema

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://jabs.jax.org/schema/pose-file/manifest/1",
  "title": "JABS pose file manifest",
  "type": "object",
  "required": ["format", "schema_revision", "dimensions", "video", "components"],
  "additionalProperties": false,
  "properties": {
    "format": { "const": "jabs.pose-file" },
    "schema_revision": { "type": "integer", "minimum": 1 },
    "created": { "type": "string", "format": "date-time" },
    "dimensions": {
      "type": "object",
      "required": ["frame", "slot", "identity"],
      "properties": {
        "frame": { "type": "integer", "minimum": 0 },
        "slot": { "type": "integer", "minimum": 0 },
        "identity": { "type": "integer", "minimum": 0 }
      },
      "additionalProperties": { "type": "integer", "minimum": 0 }
    },
    "video": { "$ref": "#/$defs/video" },
    "skeletons": {
      "type": "object",
      "propertyNames": { "$ref": "#/$defs/componentId" },
      "additionalProperties": { "$ref": "#/$defs/skeleton" }
    },
    "components": { "type": "array", "items": { "$ref": "#/$defs/component" } },
    "attachments": { "type": "array", "items": { "$ref": "#/$defs/attachment" } },
    "extra": { "type": "object" }
  },

  "$defs": {
    "componentId": {
      "type": "string",
      "pattern": "^[a-z0-9]([a-z0-9_-]*[a-z0-9])?(\\.[a-z0-9]([a-z0-9_-]*[a-z0-9])?)+$"
    },
    "hdf5Path": { "type": "string", "pattern": "^/[^\\0]*$" },
    "dtype": {
      "enum": ["float32", "float64", "int8", "int16", "int32", "int64",
               "uint8", "uint16", "uint32", "uint64", "bool", "string"]
    },

    "video": {
      "type": "object",
      "required": ["frame_count", "width", "height", "fps"],
      "additionalProperties": false,
      "properties": {
        "frame_count": { "type": "integer", "minimum": 0 },
        "width":  { "type": ["integer", "null"], "minimum": 1 },
        "height": { "type": ["integer", "null"], "minimum": 1 },
        "fps": { "type": ["number", "null"], "exclusiveMinimum": 0 },
        "cm_per_pixel": { "type": ["number", "null"], "exclusiveMinimum": 0 },
        "cm_per_pixel_source": {
          "enum": ["corner_detection", "manually_set", "default_alignment", null]
        },
        "start_time": { "type": ["string", "null"], "format": "date-time" },
        "filename": { "type": ["string", "null"] },
        "content_hash": { "type": ["string", "null"] },
        "clip_of": {
          "type": "object",
          "required": ["frame_offset"],
          "additionalProperties": false,
          "properties": {
            "frame_offset": { "type": "integer", "minimum": 0 },
            "content_hash": { "type": ["string", "null"] },
            "filename": { "type": ["string", "null"] }
          }
        }
      }
    },

    "skeleton": {
      "type": "object",
      "required": ["body_parts", "edges"],
      "additionalProperties": false,
      "properties": {
        "body_parts": {
          "type": "array", "minItems": 1,
          "items": { "type": "string", "minLength": 1 }
        },
        "edges": {
          "type": "array",
          "items": {
            "type": "array", "minItems": 2, "maxItems": 2,
            "items": { "type": "integer", "minimum": 0 }
          }
        },
        "description": { "type": "string" }
      }
    },

    "encoding": {
      "oneOf": [
        {
          "type": "object", "required": ["kind"], "additionalProperties": false,
          "properties": { "kind": { "const": "dense" } }
        },
        {
          "type": "object",
          "required": ["kind", "group_offsets", "instance_offsets"],
          "additionalProperties": false,
          "properties": {
            "kind": { "const": "ragged" },
            "group_offsets": { "$ref": "#/$defs/hdf5Path" },
            "instance_offsets": { "$ref": "#/$defs/hdf5Path" },
            "level": { "enum": ["leaf", "group"] }
          }
        },
        {
          "type": "object",
          "required": ["kind", "instance_offsets"],
          "additionalProperties": false,
          "properties": {
            "kind": { "const": "rle" },
            "instance_offsets": { "$ref": "#/$defs/hdf5Path" },
            "order": { "enum": ["column-major", "row-major"] }
          }
        }
      ]
    },

    "missing": {
      "oneOf": [
        { "type": "object", "required": ["policy"], "additionalProperties": false,
          "properties": { "policy": { "enum": ["none", "nan"] } } },
        { "type": "object", "required": ["policy", "mask"], "additionalProperties": false,
          "properties": { "policy": { "const": "mask" },
                          "mask": { "$ref": "#/$defs/componentId" } } },
        { "type": "object", "required": ["policy", "length"], "additionalProperties": false,
          "properties": { "policy": { "const": "length" },
                          "length": { "$ref": "#/$defs/componentId" } } }
      ]
    },

    "sparse": {
      "type": "object",
      "required": ["index"],
      "additionalProperties": false,
      "properties": { "index": { "$ref": "#/$defs/componentId" } }
    },

    "layout": {
      "type": "object",
      "additionalProperties": false,
      "properties": {
        "storage": { "enum": ["contiguous", "chunked"] },
        "chunks": { "type": "array", "items": { "type": "integer", "minimum": 1 } },
        "compression": { "enum": ["none", "gzip", "lzf", "szip"] },
        "compression_opts": { "type": ["integer", "null"] }
      }
    },

    "component": {
      "type": "object",
      "required": ["id", "path", "axes", "dtype", "shape", "encoding", "missing"],
      "additionalProperties": false,
      "allOf": [
        {
          "if": {
            "required": ["axes"],
            "properties": { "axes": { "contains": { "const": "coord" } } }
          },
          "then": { "required": ["units", "coord_order"] }
        },
        {
          "if": {
            "required": ["axes"],
            "properties": { "axes": { "contains": { "const": "keypoint" } } }
          },
          "then": { "required": ["skeleton"] }
        },
        {
          "if": {
            "required": ["missing"],
            "properties": {
              "missing": {
                "properties": { "policy": { "const": "nan" } },
                "required": ["policy"]
              }
            }
          },
          "then": { "properties": { "dtype": { "enum": ["float32", "float64"] } } }
        },
        {
          "if": {
            "required": ["encoding"],
            "properties": {
              "encoding": {
                "properties": { "kind": { "const": "rle" } },
                "required": ["kind"]
              }
            }
          },
          "then": {
            "properties": {
              "dtype": { "enum": ["uint8", "uint16", "uint32", "uint64"] },
              "axes": { "const": ["run"] }
            }
          }
        },
        {
          "if": {
            "required": ["axes"],
            "properties": { "axes": { "contains": { "const": "sample" } } }
          },
          "then": { "required": ["sparse"] }
        },
        {
          "if": { "required": ["sparse"] },
          "then": {
            "properties": { "axes": { "contains": { "const": "sample" } } }
          }
        }
      ],
      "properties": {
        "id": { "$ref": "#/$defs/componentId" },
        "path": { "$ref": "#/$defs/hdf5Path" },
        "axes": { "type": "array", "minItems": 1, "items": { "type": "string" } },
        "dtype": { "$ref": "#/$defs/dtype" },
        "shape": { "type": "array", "items": { "type": "integer", "minimum": 0 } },
        "units": { "enum": ["pixel", "cm", "second", "frame", "radian", "unitless"] },
        "coord_order": { "enum": ["xy", "yx"] },
        "encoding": { "$ref": "#/$defs/encoding" },
        "missing": { "$ref": "#/$defs/missing" },
        "sparse": { "$ref": "#/$defs/sparse" },
        "layout": { "$ref": "#/$defs/layout" },
        "skeleton": { "$ref": "#/$defs/componentId" },
        "geometry": { "enum": ["point", "polyline", "polygon"] },
        "provenance": { "type": "string" },
        "description": { "type": "string" },
        "alternates": { "type": "array", "items": { "$ref": "#/$defs/alternate" } },
        "extra": { "type": "object" }
      }
    },

    "alternateName": { "type": "string", "pattern": "^[a-z0-9]([a-z0-9_-]*[a-z0-9])?$" },

    "alternate": {
      "type": "object",
      "required": ["name", "path", "axes", "dtype", "shape", "encoding", "missing"],
      "additionalProperties": false,
      "allOf": [
        {
          "if": {
            "required": ["axes"],
            "properties": { "axes": { "contains": { "const": "coord" } } }
          },
          "then": { "required": ["units", "coord_order"] }
        },
        {
          "if": {
            "required": ["missing"],
            "properties": {
              "missing": {
                "properties": { "policy": { "const": "nan" } },
                "required": ["policy"]
              }
            }
          },
          "then": { "properties": { "dtype": { "enum": ["float32", "float64"] } } }
        },
        {
          "if": {
            "required": ["encoding"],
            "properties": {
              "encoding": {
                "properties": { "kind": { "const": "rle" } },
                "required": ["kind"]
              }
            }
          },
          "then": {
            "properties": {
              "dtype": { "enum": ["uint8", "uint16", "uint32", "uint64"] },
              "axes": { "const": ["run"] }
            }
          }
        }
      ],
      "properties": {
        "name": { "$ref": "#/$defs/alternateName" },
        "path": { "$ref": "#/$defs/hdf5Path" },
        "axes": { "type": "array", "minItems": 1, "items": { "type": "string" } },
        "dtype": { "$ref": "#/$defs/dtype" },
        "shape": { "type": "array", "items": { "type": "integer", "minimum": 0 } },
        "units": { "enum": ["pixel", "cm", "second", "frame", "radian", "unitless"] },
        "coord_order": { "enum": ["xy", "yx"] },
        "encoding": { "$ref": "#/$defs/encoding" },
        "missing": { "$ref": "#/$defs/missing" },
        "layout": { "$ref": "#/$defs/layout" },
        "description": { "type": "string" },
        "extra": { "type": "object" }
      }
    },

    "attachment": {
      "type": "object",
      "required": ["path"],
      "additionalProperties": false,
      "properties": {
        "path": { "$ref": "#/$defs/hdf5Path" },
        "description": { "type": "string" },
        "content_type": { "type": "string" }
      }
    }
  }
}
```

`extra` exists on the manifest root and on every component so that a producer can attach
namespaced metadata without the manifest failing validation. It is the manifest's own extension
point, and it is why `additionalProperties` can safely be `false` everywhere else.

#### Axes

`axes` names each dimension of the array in order. The axis vocabulary defined by this revision:

| axis | meaning |
|---|---|
| `frame` | video frame index; an axis named `frame` **always** has length `dimensions.frame` |
| `sample` | index into a sparse component's own samples; its mapping to frames is `sparse.index` |
| `slot` | instance slot; slot *k* is identity *k* for *k* < `dimensions.identity` |
| `identity` | assigned identity, used by per-identity arrays that have no frame axis |
| `keypoint` | index into the referenced skeleton's `body_parts` |
| `coord` | coordinate pair, ordered by `coord_order` |
| `point` | a point within a contour or polygon |
| `contour` | a contour within an instance |
| `object` | an instance of a static or dynamic object |
| `corner` | the two corners of a bounding box |
| `embedding` | identity-embedding dimension |
| `run` | a run in an RLE encoding |

A foreign component may introduce its own axis names. Tooling that subsets a frame range operates
on any component whose `axes` contains `frame` (slice the axis) or `sample` (filter the samples
whose `sparse.index` value falls in range, and rewrite the index), regardless of namespace — which
is what makes extensions survive clipping.

`frame` and `sample` are deliberately distinct. A sparse component's data axis is `sample`, and the
index component that maps samples to frame numbers has axes `["sample"]` with `units: "frame"` — it
holds frame *numbers*, not per-frame values, so slicing it by a frame range would be meaningless.

### Dimensions

| name | meaning |
|---|---|
| `frame` | number of video frames |
| `slot` | number of instance slots, ≥ `identity` |
| `identity` | number of assigned long-term identities |

Slots `[0, identity)` are the assigned identities, in identity order. Slots
`[identity, slot)` hold **unassigned instances** — detections that pose inference produced but
identity resolution could not assign. There is no sentinel and no separate "unassigned" marker: a
slot's meaning is its index, and whether anything is in it on a given frame is
`jabs.pose.slot_occupied`.

The occupancy mask is named for the slot rather than the identity on purpose. A tail slot never
holds an identity, so a mask called `identity_present` would be asserting something false about
exactly the slots that motivated keeping them. **`slot_occupied` is defined as: pose inference
placed an instance in this slot on this frame.** It is a statement about detection, not about
quality — it says nothing about how many keypoints were localized or how confident they were.

### Skeletons

```json
"skeletons": {
  "jabs.mouse12": {
    "description": "JABS 12-keypoint mouse skeleton",
    "body_parts": [
      "NOSE", "LEFT_EAR", "RIGHT_EAR", "BASE_NECK",
      "LEFT_FRONT_PAW", "RIGHT_FRONT_PAW", "CENTER_SPINE",
      "LEFT_REAR_PAW", "RIGHT_REAR_PAW",
      "BASE_TAIL", "MID_TAIL", "TIP_TAIL"
    ],
    "edges": [
      [4, 6], [6, 5],
      [7, 9], [9, 8],
      [0, 3], [3, 6], [6, 9], [9, 10], [10, 11],
      [1, 0], [0, 2]
    ]
  }
}
```

The 11 edges are `PoseEstimation.FULL_CONNECTED_SEGMENTS` expanded from polylines into pairs.
Rendering an edge if and only if both endpoints are valid produces output identical to today's
`gen_line_fragments`, which exists solely to split a polyline at missing keypoints — so that helper
becomes unnecessary.

Multiple skeletons are legal in one file, and each keypoint component names the one it uses.
`PoseEstimation.NVSN_CONNECTED_SEGMENTS` — the reduced skeleton for the Envision Hydra model —
is the case that already exists.

> **Note (2026-11):** `PoseEstimation` has since been removed. `FULL_CONNECTED_SEGMENTS`,
> `NVSN_CONNECTED_SEGMENTS` and `KeypointIndex` now live in `jabs.core.pose_skeleton`.

### Object geometry

A component whose last three axes are `object, point, coord` (every static object, every dynamic
object's `.points`, and any foreign component built the same way) may declare `geometry`: what
each object's points, taken in `point` order, trace.

| `geometry` | meaning | points per object |
|---|---|---:|
| `point` | nothing joins the points; each is a separate location | ≥ 1 |
| `polyline` | an open line: point *i* joins point *i* + 1 | ≥ 2 |
| `polygon` | a closed outline, in boundary order: point *i* joins point *i* + 1, and the last joins the first | ≥ 3 |

`point` is the default: omitting `geometry` means the same thing, and a producer may write it to
say so explicitly.

Without it, an outline can be stated only in a component's `description`, which code cannot
read, so a reader has to know the object by name. Object names are open, so a reader meeting a
new or foreign object would draw its outline as unconnected points.

`geometry` states a fact about the data, not how to draw it: the points form a line or bound a
region. A renderer draws a `polygon` as an outline in whatever style it likes, and a consumer that
draws nothing, such as a test of whether an animal is inside a region, relies on the same
declaration.

- **One geometry per component.** Every object in every sample shares it, as it shares the
  `point` axis length.
- **Every point of a valid `polyline` or `polygon` object is real.** Such a component marks only
  whole objects missing: its missing policy is `none`, a `mask` whose axes stop before `point`, or
  a `length` that bounds an axis before `point` (`.points`' `length` → `.counts` bounds `object`).
  `nan` is not allowed, since a NaN can fall on a single point. Every point of a valid object is
  also a finite number, which `validate()` checks against the values, not only the declared
  policy: a component can declare `none` and still hold a NaN. The valid objects are those the
  missing policy does not mark missing: every object for `none`, the objects a `mask` marks present,
  and for `.points` the first `.counts` of each sample. The others may hold anything. Unlike vertex
  order, this is checked, since it is one cheap pass over the values and a non-finite vertex
  breaks every consumer of the outline. A `point` component may mark single points missing, as it
  may without `geometry`, since nothing joins them.
- **Vertex order is the producer's obligation.** A `polygon`'s outline does not cross itself; its
  orientation, clockwise or counterclockwise, is unspecified. Neither is validated: finiteness
  looks at each point once, but checking that an outline is simple means testing its segments
  against each other, which grows faster than its number of vertices.

Of the objects this revision defines, `corners`, `lixit` and `fecal_boli` are `point` objects,
and `food_hopper` is a `polygon` (`jabs.static_objects`).

> **Note (2026-12, not yet implemented):** this revision of the format is ahead of the code. Until
> the following land together, a file that follows it is refused or misread:
>
> - `jabs-io`'s manifest schema (`schemas/manifest-1.json`) has no `geometry` property and allows
>   no unknown ones on a component, so `validate()` rejects a file that declares it;
> - the converter still writes the legacy `food_hopper` layout with no `geometry`. It must fold the
>   hopper (Conversion), with its revision bumped, and readers must fold files it already wrote
>   (`jabs.static_objects`);
> - a lenient conversion leaves behind a malformed dynamic object, but still refuses the whole file
>   for a malformed static one (Conversion);
> - `validate()` has none of the four geometry rows (Validation), and the geometry fixtures and
>   their invalid files do not exist yet;
> - JABS's `Pose` drops the `point` axis only from one-point objects, so the folded hopper reaches
>   its consumers as 1×4×2, where the landmark overlay, BALE's trajectory plot and NWB export
>   expect one point per row. `Pose` must give a single `polygon` object to them as P×2, or each of
>   them must change;
> - the rendering rules (Rendering) are not built.

### Rendering

The file states what an object's points trace (Object geometry) and nothing about how to draw
them: no colors, sizes, line widths or marker shapes. How an object is drawn is up to the client.

A client that has no rule for an object draws it from its geometry:

| `geometry` | drawn as |
|---|---|
| `point` | a marker at each point |
| `polyline` | line segments, each point joined to the next |
| `polygon` | an outline: line segments, each point joined to the next and the last to the first |

Missing points and objects are not drawn.

A client may have its own style rules for objects it knows. `jabs-behavior-classifier` and its
standalone viewer, `jabs-viewer`, will build in rules for the objects this revision defines:
`corners`, `lixit`, `food_hopper` and `fecal_boli`. A rule can draw an object differently from
the default. Fecal boli, for example, will be circled, large enough to enclose each bolus, rather
than marked with a dot. A rule matches a whole component id, such as
`jabs.dynamic_objects.fecal_boli.points`, so a foreign object that shares a name gets the default.
Today JABS draws `corners`, `lixit` and `food_hopper` by name, and does not draw `fecal_boli`.

Rendering hints were left out of the file on purpose. A size has no single meaning across clients:
JABS draws on screen at display scale, growing with zoom, and draws exports at the video's native
resolution with markers scaled to the frame size, and a size written in the file could suit only
one of them. Pose files are read-only, so a style written in one could change only by
regenerating the file, and because the format is additive-only, every style key would stay in the
specification for good.

### Encodings

Each component kind declares a **baseline** encoding. A conforming reader must implement the
baseline for every `jabs.*` component it claims to support, and may implement the alternatives. A
producer should write the baseline unless explicitly configured otherwise for a run. `jabs-io`
implements all defined encodings and normalizes them on read, so the plurality is invisible to
anyone using the reference library.

| kind | baseline for | notes |
|---|---|---|
| `dense` | every component defined here | a plain N-dimensional array |
| `ragged` | — | two-level CSR, see below |
| `rle` | — | run-length masks; loses contour hierarchy |

**A component's payload lives at its `path`**, whatever the encoding, and an alternate's payload
lives at the alternate's own `path` (Alternate encodings, below). `dtype` and `shape` describe the
dataset at that path. An encoding object names only its *index* datasets, never the payload — so
for each declared encoding there is exactly one place a validator looks for its data.

**Ragged.** Two CSR arrays index a two-level structure of leaf items grouped into groups.
`group_offsets` is a CSR index into the leaf items; `instance_offsets` is a CSR index into the
groups, in row-major `(frame, slot)` order. Both are `uint64` and carry one trailing element:
`len(group_offsets) == num_groups + 1` and `len(instance_offsets) == F*S + 1`. No cap on group
count or group length exists.

The encoding's `level` says what the payload at `path` holds:

- **`leaf`** (the default when `level` is omitted): every leaf item, concatenated. For
  segmentation, every contour point. Decoding, precisely:

  ```
  group g          spans payload[group_offsets[g] : group_offsets[g + 1]]
  instance (f, s)  owns groups g for g in [instance_offsets[f*S + s], instance_offsets[f*S + s + 1])
  ```

  Note the index spaces: `instance_offsets` holds **group indices**, and `group_offsets` holds
  **payload indices**. Applying `group_offsets[...]` to an instance's group range would yield
  payload offsets, not the groups themselves — a formula that reads naturally and decodes wrongly,
  so it is spelled out here. `group_offsets` ends at `shape[0]`, and `instance_offsets` ends at
  `len(group_offsets) - 1`.

- **`group`**: one value per group, in group order. For segmentation, one value per contour.
  Instance `(f, s)` owns `payload[instance_offsets[f*S + s] : instance_offsets[f*S + s + 1]]`
  directly, because the payload is indexed by group. `shape[0] == len(group_offsets) - 1`, and
  `instance_offsets` ends at `shape[0]`. A group-level component still names `group_offsets`, and it
  must be the same dataset a leaf-level component in the same file names: that shared pair of
  offsets is what makes the association between them machine-readable.

The level is **declared, not inferred**. When every group holds exactly one leaf, the number of
leaves equals the number of groups, and no length check can tell the two levels apart.

**RLE.** The payload at `path` holds concatenated run lengths in the given `order` (default
`column-major`, the COCO convention); `instance_offsets` is a `uint64` CSR index into it, in
row-major `(frame, slot)` order, with `len(instance_offsets) == F*S + 1`. Mask dimensions come from
`video.width` / `video.height`, which must therefore be non-null for a file using this encoding.

Three further constraints, without which two conforming readers decode the same file differently:

- The payload dtype is an **unsigned integer** (`uint8`…`uint64`). A run length is a count, and a
  float or string payload — which the general component schema would otherwise admit — has no
  defined meaning. Enforced by a schema conditional on `encoding.kind`.
- **Each instance's runs begin with background.** A mask whose first pixel is foreground therefore
  starts with a zero-length run. Without this, alternation is ambiguous and every implementation
  guesses.
- **Each instance's runs sum to exactly `video.width * video.height`.** A short or long run list
  decodes to a mask of the wrong size, which no shape check catches because the payload is a flat
  buffer.

#### Alternate encodings

A component may declare **alternates**: derived copies of its data in another encoding, each under
a name. The baseline stays at the component's `path` and remains the component's data. An alternate
exists so a reader with different access needs — a browser reading a frame window over HTTP — can
read the same data without decoding the baseline.

```json
{ "id": "jabs.segmentation.contours", "path": "/jabs/segmentation/contours",
  "axes": ["frame", "slot", "contour", "point", "coord"],
  "dtype": "int32", "shape": [1800, 5, 5, 1108, 2],
  "units": "pixel", "coord_order": "xy",
  "encoding": { "kind": "dense" },
  "missing": { "policy": "length", "length": "jabs.segmentation.contour_length" },
  "alternates": [
    { "name": "ragged", "path": "/jabs/segmentation/ragged/contours",
      "axes": ["point", "coord"], "dtype": "int32", "shape": [3845301, 2],
      "units": "pixel", "coord_order": "xy", "missing": { "policy": "none" },
      "encoding": { "kind": "ragged", "level": "leaf",
                    "group_offsets": "/jabs/segmentation/ragged/contour_offsets",
                    "instance_offsets": "/jabs/segmentation/ragged/instance_offsets" } }
  ] }
```

The rules:

- **Fields.** An alternate carries every field a component requires except `id`, which it shares
  with its component, plus `units` and `coord_order` wherever it has a `coord` axis. It does not
  repeat `skeleton`, `geometry` or `provenance`; it has the component's.
- **One name, one encoding.** Alternates with the same `name` on different components of one file
  are one encoding. A reader looks an encoding up by name, and a tool keeps or drops them together.
  `jabs.segmentation.external_flag`, for instance, carries a group-level `ragged` alternate naming
  the same two offset datasets.
- **Paths.** An alternate's path is distinct from every component's and every other alternate's.
  An alternate of a `jabs.*` component lives in that component's group, under its name, so
  `/jabs/segmentation/ragged/` holds the `ragged` alternates of `jabs.segmentation`.
- **The baseline wins.** An alternate is derived. A tool that changes a baseline's payload must drop
  or regenerate that baseline's alternates, and a reader that finds them disagreeing trusts the
  baseline.
- **Alternates are droppable.** A tool that does not implement an alternate's encoding drops the
  whole named set and lists it in its history entry's `dropped`, as `alternate:<name>`. This is the
  one place a tool may drop data without refusing: what it drops is derived, and the baseline it
  keeps can regenerate it.
- **Adding one writes a derived file.** History is written once and never edited, so a tool that
  adds alternates writes a new file and appends an `encode` entry (Provenance).

Defined by this revision: the **`ragged`** alternate of `jabs.segmentation.contours` (leaf level)
and `jabs.segmentation.external_flag` (group level), at `/jabs/segmentation/ragged/`, with offsets
`contour_offsets` and `instance_offsets` there. A producer writing it should lay its offsets, flags
and payload out so they occupy one contiguous byte range, with the payload chunked along `point`.
That is a property a writer guarantees and tests, not a validation rule.

### Component catalog

Extended by ADR 0003 (embedding components).

Shapes use `F` = frames, `S` = slots, `I` = identities, `K` = keypoints, `E` = embedding
dimension. Every component below is optional.

#### `jabs.pose`

| id | path | axes | shape | dtype | units | missing |
|---|---|---|---|---|---|---|
| `jabs.pose.points` | `/jabs/pose/points` | frame, slot, keypoint, coord | F×S×K×2 | float32 | pixel | `nan` |
| `jabs.pose.confidence` | `/jabs/pose/confidence` | frame, slot, keypoint | F×S×K | float32 | unitless | `none` |
| `jabs.pose.point_valid` | `/jabs/pose/point_valid` | frame, slot, keypoint | F×S×K | bool | — | `none` |
| `jabs.pose.slot_occupied` | `/jabs/pose/slot_occupied` | frame, slot | F×S | bool | — | `none` |
| `jabs.pose.slot_usable` | `/jabs/pose/slot_usable` | frame, slot | F×S | bool | — | `none` |
| `jabs.pose.bbox` | `/jabs/pose/bbox` | frame, slot, corner, coord | F×S×2×2 | float32 | pixel | mask → `slot_occupied` |
| `jabs.pose.tracklet_id` | `/jabs/pose/tracklet_id` | frame, slot | F×S | uint32 | — | mask → `slot_occupied` |

**Every component with a `keypoint` axis names its skeleton**, not only `points`: `confidence`,
`point_valid` and any future per-keypoint array declare the same reference. It is redundant for a
file whose components all share one skeleton, and it is what makes each component self-describing
when they do not — a reader holding one component's entry never has to look at a sibling's to learn
what its keypoint axis means. A schema conditional enforces it.

`points` uses `coord_order: "xy"` and carries a `skeleton` reference. `point_valid` is the
producer's recommendation; the threshold that produced it is recorded in that component's
provenance as `parameters.confidence_threshold`. A consumer may ignore the mask and re-threshold
`confidence` itself — that is the entire reason both are present.

**`NaN` in `points` means no coordinate, never low confidence.** A producer writes `NaN` only where
it has no coordinate: confidence 0, or a source coordinate that is already `NaN`. A point with
confidence above 0 and at or below the threshold keeps its coordinates, with `point_valid` false.
Writing `NaN` wherever `point_valid` is false would make the threshold permanent, which is the very
thing keeping both arrays exists to avoid. It matters in practice: in the JABS Hub's dev corpus
(2026-11), 18.5% of the valid keypoints written by the `pose_v4` model have confidence in
(0, 0.3], and 97.4% of those lie inside their instance's bounding box.

`tracklet_id` values are gap-free intervals: a tracklet occupies a contiguous run of frames with no
breaks. This invariant is **normative** here rather than a footnote in a producer document, because
JABS depends on it.

**`slot_usable` is a declared quality gate, and it is not `slot_occupied`.** JABS today computes
`identity_mask` as `sum(point_mask[..., :-2]) >= 3` (`pose_est_v4.py:159-172`) — at least three
keypoints above `MINIMUM_CONFIDENCE`, excluding `MID_TAIL` and `TIP_TAIL`, because the convex hull
needs three points. That is a *consumer requirement*, not a property of the data: it becomes
`_frame_valid` in `features.py:335`, gates centroid velocity, lixit and every window operation, and
forces labels to `NONE` where false (`parallel_workers.py:352`), which decides what is trainable.

Three frame states make the difference concrete — an instance is present, and JABS still treats the
frame as unusable:

| frame state | `slot_occupied` | `slot_usable` |
|---|---|---|
| 2 confident body keypoints | true | false |
| 5 body keypoints, all confidence 0.2 | true | false |
| tail keypoints only, high confidence | true | false |

So the two masks are both present and neither substitutes for the other. `slot_usable` is optional;
its rule is declared in provenance as `parameters` — `confidence_threshold`, `min_valid_keypoints`
and `excluded_keypoints` — which is the same argument this ADR makes about `MINIMUM_CONFIDENCE`
being silently re-derived by every consumer. A consumer that disagrees with the producer's rule can
recompute from `confidence` and knows exactly what it is departing from. A consumer reading a file
where it is absent derives it itself.

#### `jabs.identity`

| id | path | axes | shape | dtype | notes |
|---|---|---|---|---|---|
| `jabs.identity.embeddings` | `/jabs/identity/embeddings` | frame, slot, embedding | F×S×E | float32 | per-instance identity embedding |
| `jabs.identity.centers` | `/jabs/identity/centers` | identity, embedding | I×E | float32 | cluster center per identity; used for cross-video linking |
| `jabs.identity.external_ids` | `/jabs/identity/external_ids` | identity | I | string | optional display names |

`jabs.identity.centers` replaces `poseest/instance_id_center`. It is the component
`JABS-postprocess` reads, and its length — not a separate field — gives the identity count, which
is also stated as `dimensions.identity`.

#### `jabs.segmentation`

Dense baseline:

| id | path | axes | shape | dtype | missing |
|---|---|---|---|---|---|
| `jabs.segmentation.contours` | `/jabs/segmentation/contours` | frame, slot, contour, point, coord | F×S×C×P×2 | int32 | `length` → `contour_length` |
| `jabs.segmentation.contour_count` | `/jabs/segmentation/contour_count` | frame, slot | F×S | uint32 | `none` |
| `jabs.segmentation.contour_length` | `/jabs/segmentation/contour_length` | frame, slot, contour | F×S×C | uint32 | `none` |
| `jabs.segmentation.external_flag` | `/jabs/segmentation/external_flag` | frame, slot, contour | F×S×C | bool | `none` |

`jabs.segmentation.contours` carries `units: "pixel"` and `coord_order: "xy"`, like every other
coordinate component in this specification. The schema requires both whenever a `coord` axis is
present; stating the values here means a producer does not have to guess and cannot emit a
schema-valid manifest that disagrees with everyone else's.

Note what changed even in the dense case: validity comes from `contour_count` and
`contour_length`, **not** from `-1` padding. Padding bytes become unspecified rather than
meaningful, which is what brings the dense encoding into line with design goal 11.

Under the ragged encoding, `jabs.segmentation.contours` has `axes: ["point", "coord"]` and its
`path` holds the concatenated contour points; `group_offsets` is
`/jabs/segmentation/contour_offsets` and `instance_offsets` is
`/jabs/segmentation/instance_offsets`. `contour_count` and `contour_length` are then derivable from
the offsets and must be omitted.

`external_flag` becomes a flat `contour`-axis array that declares the same ragged encoding at
**`level: "group"`**, naming the same two offset datasets; `contours` is at `level: "leaf"`. That is
what makes its relationship to the contours machine-readable: a tool holding the manifest can see
that the two components are indexed by one pair of offsets, and the level says which index the
payload follows. It reuses the mechanism already there instead of adding a sidecar-association
field. The same holds when ragged segmentation is carried as the `ragged` alternate rather than as
the baseline.

There is no `instance_seg_id` and no `longterm_seg_id`. Segmentation is indexed by the same
`(frame, slot)` as pose, so the pose↔segmentation link **is** the slot, and the matching step those
two datasets existed to record disappears.

#### `jabs.static_objects`

`jabs.static_objects.<name>` at `/jabs/static_objects/<name>`, axes `object, point, coord`, shape
O×P×2, `float32`, `pixel`, `coord_order: "xy"`. Names defined by this revision: `corners`
(O=4, P=1), `lixit` (P=1 or 3), `food_hopper` (O=1, P=4). Others may be added without a schema
change.

The uniform `object, point, coord` shape replaces today's per-object shapes and per-object
coordinate orders. `corners` carries no ordering guarantee, stated in the component's
`description`.

A static object may declare `geometry` (Object geometry). `corners` and `lixit` are separate
points, so their geometry is `point`, declared or omitted. `food_hopper` is one object whose four
points are the hopper's corners in boundary order, and it declares `geometry: "polygon"`.

Legacy files store the hopper as four one-point objects, with its outline running across the
`object` axis, which `geometry` does not describe; the converter folds them into one object
(Conversion). That changes the layout of a released `jabs.*` component, which design goal 4
otherwise rules out: since JABS 0.52.0, `jabs-pose-file convert` and JABS's conversion cache have
written `food_hopper` as four one-point objects with no `geometry`. The layout changes anyway, so
that the hopper is not the one outline a reader knows only by name, and two rules keep the files
already written readable:

- **Readers fold the old layout.** A `food_hopper` that declares no `geometry` and has shape
  4×1×2 is read as one four-point `polygon`, in `object` order, as the converter now writes it.
  Any other `food_hopper` without `geometry` is read as it is.
- **The converter's revision is bumped** (`CONVERTER_REVISION`) with the fold, so JABS rebuilds the
  conversions it has cached. A file written by `jabs-pose-file convert` is not rewritten; the
  reader rule covers it.

#### `jabs.dynamic_objects`

Objects predicted on a subset of frames. `jabs.dynamic_objects.<name>.*` at
`/jabs/dynamic_objects/<name>/`:

| id suffix | axes | shape | dtype | units | coord_order | missing | sparse.index |
|---|---|---|---|---|---|---|---|
| `.frame_index` | sample | M | uint32 | frame | — | `none` | **itself** |
| `.points` | sample, object, point, coord | M×O×P×2 | float32 | pixel | `xy` | `length` → `.counts` | `.frame_index` |
| `.counts` | sample | M | uint32 | unitless | — | `none` | `.frame_index` |

All three use the `sample` axis, not `frame`. Keeping those axes distinct is what stops a generic
clip tool from slicing an index array as though it were one value per video frame, and it
generalizes `dynamic_objects/*/sample_indices` into the mechanism any component may use — which is
how the format expresses "not predicted" without padding.

`.points` declares `missing: {"policy": "length", "length": "<name>.counts"}`: `.counts` is exactly
the number of object slots valid on each sample, which is what a length policy means. Stating it
here, along with the coordinate order, is what lets a producer build a complete manifest without
guessing.

**`.frame_index` names itself as its own sparse index.** Every component with a `sample` axis must
declare `sparse` — the pairing is required in both directions, so that a `sample` axis can never
appear without the mapping that gives it meaning — and the index is itself sample-shaped. The
self-reference is not a curiosity: it is what makes the generic clipping rule apply to the index as
well, so a clip tool filters and rewrites it by the same rule it uses for everything else, rather
than needing a special case for the one component that describes the others.

`fecal_boli` (P=1) is defined by this revision; its geometry is `point`, declared or omitted. Any
dynamic object may declare `geometry` on `.points` (Object geometry); `.frame_index` and
`.counts` hold no points and never do.

#### `jabs.time`

| id | path | axes | shape | dtype | units |
|---|---|---|---|---|---|
| `jabs.time.timestamps` | `/jabs/time/timestamps` | frame | F | float64 | second |

Seconds from the start of the video. Frame index remains the canonical time axis; timestamps exist
so a producer that knows frames were dropped can say so, instead of every consumer computing
`frame / fps` and being quietly wrong. Absolute wall-clock start, when known, is
`video.start_time`.

### Example manifest

```json
{
  "format": "jabs.pose-file",
  "schema_revision": 1,
  "created": "2026-08-26T14:02:11Z",
  "dimensions": { "frame": 108150, "slot": 4, "identity": 3 },
  "video": {
    "frame_count": 108150,
    "width": 800,
    "height": 800,
    "fps": 30.0,
    "cm_per_pixel": 0.13082914,
    "cm_per_pixel_source": "default_alignment",
    "start_time": "2026-03-06T18:00:04Z",
    "filename": "cage_7412.2026-03-06.18.00.mp4",
    "content_hash": "blake2b:9f3c1d…"
  },
  "skeletons": {
    "jabs.mouse12": {
      "description": "JABS 12-keypoint mouse skeleton",
      "body_parts": ["NOSE", "LEFT_EAR", "RIGHT_EAR", "BASE_NECK",
                     "LEFT_FRONT_PAW", "RIGHT_FRONT_PAW", "CENTER_SPINE",
                     "LEFT_REAR_PAW", "RIGHT_REAR_PAW",
                     "BASE_TAIL", "MID_TAIL", "TIP_TAIL"],
      "edges": [[4,6],[6,5],[7,9],[9,8],[0,3],[3,6],[6,9],[9,10],[10,11],[1,0],[0,2]]
    }
  },
  "components": [
    { "id": "jabs.pose.points", "path": "/jabs/pose/points",
      "axes": ["frame", "slot", "keypoint", "coord"],
      "dtype": "float32", "shape": [108150, 4, 12, 2],
      "units": "pixel", "coord_order": "xy",
      "encoding": { "kind": "dense" },
      "missing": { "policy": "nan" },
      "layout": { "storage": "contiguous", "compression": "none" },
      "skeleton": "jabs.mouse12",
      "provenance": "jabs.pose" },

    { "id": "jabs.pose.confidence", "path": "/jabs/pose/confidence",
      "axes": ["frame", "slot", "keypoint"],
      "dtype": "float32", "shape": [108150, 4, 12], "units": "unitless",
      "encoding": { "kind": "dense" }, "missing": { "policy": "none" },
      "skeleton": "jabs.mouse12",
      "provenance": "jabs.pose" },

    { "id": "jabs.pose.point_valid", "path": "/jabs/pose/point_valid",
      "axes": ["frame", "slot", "keypoint"],
      "dtype": "bool", "shape": [108150, 4, 12],
      "encoding": { "kind": "dense" }, "missing": { "policy": "none" },
      "skeleton": "jabs.mouse12",
      "provenance": "jabs.pose" },

    { "id": "jabs.pose.slot_occupied", "path": "/jabs/pose/slot_occupied",
      "axes": ["frame", "slot"],
      "dtype": "bool", "shape": [108150, 4],
      "encoding": { "kind": "dense" }, "missing": { "policy": "none" },
      "provenance": "jabs.pose" },

    { "id": "jabs.pose.slot_usable", "path": "/jabs/pose/slot_usable",
      "axes": ["frame", "slot"],
      "dtype": "bool", "shape": [108150, 4],
      "encoding": { "kind": "dense" }, "missing": { "policy": "none" },
      "provenance": "jabs.pose.slot_usable" },

    { "id": "jabs.identity.centers", "path": "/jabs/identity/centers",
      "axes": ["identity", "embedding"],
      "dtype": "float32", "shape": [3, 1],
      "encoding": { "kind": "dense" }, "missing": { "policy": "none" },
      "provenance": "jabs.identity" }
  ],
  "attachments": []
}
```

### Provenance

`/provenance` is a scalar dataset holding one JSON object with two members: `records`, keyed by an
identifier that components reference, and `history`, an ordered list.

```json
{
  "records": {
    "jabs.pose": {
      "producer": "JABS-pose",
      "version": "2026-06-04_17203557_7",
      "created": "2026-03-07T02:14:55Z",
      "model": {
        "name": "spal_seg_and_pose_multihead_effv2s_fpn_12kp",
        "uri": "mlflow://jabs/models/spal-effv2s/17",
        "git_commit": "3f0163f52a169806068bdf08edfa9abbfa6e9968"
      },
      "parameters": { "confidence_threshold": 0.3, "max_instances": 3 },
      "extra": {}
    },
    "jabs.identity": {
      "producer": "JABS-pose",
      "version": "2026-06-04_17203557_7",
      "created": "2026-03-07T02:31:02Z",
      "algorithm": { "name": "embedding-cluster", "tracklet_stitch": "greedy" },
      "parameters": { "recycle_instance_ids": true }
    },
    "jabs.pose.slot_usable": {
      "producer": "jabs-io",
      "version": "0.9.0",
      "created": "2026-08-26T14:02:11Z",
      "algorithm": { "name": "min-confident-keypoints" },
      "parameters": {
        "confidence_threshold": 0.3,
        "min_valid_keypoints": 3,
        "excluded_keypoints": ["MID_TAIL", "TIP_TAIL"]
      }
    }
  },
  "history": [
    { "operation": "infer", "tool": "JABS-pose", "version": "1.4.0",
      "time": "2026-03-07T02:14:55Z" },
    { "operation": "convert", "tool": "jabs-io", "version": "0.9.0",
      "time": "2026-08-26T14:02:11Z",
      "source": { "format": "pose_est_v6", "content_hash": "blake2b:7ab2…" },
      "synthesized": ["skeletons.jabs.mouse12", "jabs.pose.point_valid",
                      "video.width", "video.height"] }
  ]
}
```

#### JSON Schema

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://jabs.jax.org/schema/pose-file/provenance/1",
  "title": "JABS pose file provenance",
  "type": "object",
  "required": ["records", "history"],
  "additionalProperties": false,
  "properties": {
    "records": {
      "type": "object",
      "additionalProperties": { "$ref": "#/$defs/record" }
    },
    "history": {
      "type": "array",
      "items": { "$ref": "#/$defs/historyEntry" }
    },
    "extra": { "type": "object" }
  },

  "$defs": {
    "reference": {
      "type": "object",
      "required": ["name"],
      "properties": {
        "name": { "type": "string", "minLength": 1 },
        "uri": { "type": "string" },
        "git_commit": { "type": "string", "pattern": "^[0-9a-f]{7,40}$" },
        "version": { "type": "string" }
      },
      "additionalProperties": true
    },
    "record": {
      "type": "object",
      "required": ["producer", "version", "created"],
      "additionalProperties": false,
      "properties": {
        "producer": { "type": "string", "minLength": 1 },
        "version": { "type": "string", "minLength": 1 },
        "created": { "type": "string", "format": "date-time" },
        "model": { "$ref": "#/$defs/reference" },
        "algorithm": { "$ref": "#/$defs/reference" },
        "parameters": { "type": "object" },
        "extra": { "type": "object" }
      }
    },
    "historyEntry": {
      "type": "object",
      "required": ["operation", "tool", "version", "time"],
      "additionalProperties": false,
      "properties": {
        "operation": { "enum": ["infer", "convert", "clip", "merge", "annotate", "encode"] },
        "tool": { "type": "string", "minLength": 1 },
        "version": { "type": "string", "minLength": 1 },
        "time": { "type": "string", "format": "date-time" },
        "source": {
          "type": "object",
          "properties": {
            "format": { "type": "string" },
            "content_hash": { "type": ["string", "null"] },
            "filename": { "type": ["string", "null"] }
          },
          "additionalProperties": false
        },
        "synthesized": { "type": "array", "items": { "type": "string" } },
        "dropped": { "type": "array", "items": { "type": "string" } },
        "notes": { "type": "string" },
        "extra": { "type": "object" }
      },
      "allOf": [
        {
          "if": { "properties": { "operation": { "const": "convert" } },
                  "required": ["operation"] },
          "then": { "required": ["source", "synthesized"] }
        },
        {
          "if": { "properties": { "operation": { "const": "encode" } },
                  "required": ["operation"] },
          "then": { "required": ["synthesized"] }
        }
      ]
    }
  }
}
```

`model.uri` should be resolvable — an MLflow run or registry reference — but is never required. The
`convert` conditional is what makes design goal 5 enforceable rather than aspirational: a converted
file cannot validate without saying where it came from and what was invented.

`synthesized` is **required on any `convert` entry** and lists what the converter had to invent
rather than read. This is what keeps design goal 5 honest: a converted file must be
distinguishable from a natively produced one, or a skeleton the converter assumed and a validity
mask it derived by thresholding both read as ground truth.

The history is written once at creation and never edited. A tool producing a *derived* file
appends its own entry to the copy.

**`encode`** is the entry a tool appends when it adds alternates to a copy of a file (Alternate
encodings). Its `synthesized` is required, and names each alternate it added as
`<component id>:alternate:<name>` — for example `jabs.segmentation.contours:alternate:ragged`.

### Attachments

`/attachments/<name>` may hold anything. An attachment declares no axes, so no tool can subset it
correctly. Therefore:

- A tool that copies or transforms a file **must** carry attachments through verbatim.
- A tool that subsets a file **must** record the transformation in `history`, so a consumer can see
  that an attachment may no longer correspond to the file's frame range.
- Silently dropping an attachment is a specification violation. Dropping is irrecoverable;
  preserving with a recorded caveat is not.
- A declared attachment **must exist**, must live under `/attachments/`, and must be declared once.
  The reverse direction — a payload under `/attachments/` that the manifest never declared — is only
  a warning, because it costs nothing and loses nothing; a *declaration* with no payload is an error,
  because a copy tool is required to preserve something that is not there.

Anything that needs to survive subsetting correctly should be a first-class component instead.

### Clipping

The generic rule stated with the axis vocabulary — slice a `frame` axis, filter a `sample` axis
through its index — covers every **dense** component, whatever its namespace. It does not cover a
non-dense one, and that gap is worth stating rather than leaving to be discovered: a ragged
`contours` component has neither a `frame` nor a `sample` axis, because frame ownership lives in
`instance_offsets`. A tool that sliced only what it recognised would leave stale offsets behind,
now describing more frames than `dimensions.frame` claims.

So:

- **A tool that does not implement a component's encoding must refuse to clip the file**, naming the
  component and its encoding. It must not drop the component, and it must not copy it through with
  its offsets untouched.
- **A tool that does not implement an alternate's encoding drops that alternate's whole named set**
  and lists it in the `clip` entry's `dropped`. It does not refuse: an alternate is derived, and the
  baseline it keeps can regenerate it (Alternate encodings).
- **A tool that does implement the encoding** clips it as follows. `instance_offsets` is row-major
  over `(frame, slot)`, so frames `[a, b)` are rows `[a*S, b*S]`: take that row range, rebase it to
  zero, slice `group_offsets` over the group range those rows span and rebase it likewise, and slice
  the payload over the point range the groups span. Group-level components sharing those offsets —
  `external_flag` above — are sliced by the group range itself.
- Either way the operation appends a `clip` entry to `history` recording the frame offset, as
  `video.clip_of` records it structurally.

Whether ragged clipping is worth implementing before a producer writes a ragged file is an open
question, not a requirement of this revision.

### Validation

`jabs-io` ships `validate(path) -> list[Finding]`. Checks:

| check | severity |
|---|---|
| root attributes present, `jabs_format` correct | error |
| `/manifest` parses and validates against the JSON Schema | error |
| `/provenance` parses and validates against the provenance JSON Schema | error |
| every component `path` exists in the file and holds that component's payload | error |
| declared `dtype` and `shape` match the dataset at `path` | error |
| `len(axes) == len(shape)` | error |
| a `mask` or `length` reference resolves to an existing component with a compatible shape | error |
| a component with a `sample` axis declares `sparse`, and vice versa | error |
| `sparse.index` resolves to a 1-D `sample`-axis component, strictly increasing, within `[0, video.frame_count)` | error |
| `sparse.index` length equals the `sample`-axis length of every component referencing it | error |
| ragged `group_offsets` is non-decreasing, starts at 0, has length `num_groups + 1`, and ends at `shape[0]` of a leaf-level payload | error |
| a group-level ragged payload has `shape[0] == len(group_offsets) - 1` | error |
| ragged/RLE `instance_offsets` is non-decreasing, starts at 0, has length `frame*slot + 1`, and ends at `len(group_offsets) - 1` (ragged) or `shape[0]` of the payload (RLE) | error |
| a group-level ragged component or alternate names the same two offset datasets as a leaf-level one in the same file | error |
| an offsets dataset has one partner, in one role: ragged components and alternates that name the same `group_offsets` or `instance_offsets` dataset name the same pair | error |
| every component `provenance` id resolves to a record in `/provenance` | error |
| a component whose `axes` contain `coord` declares `units` and `coord_order` | error |
| an RLE component's file has non-null `video.width` and `video.height` | error |
| `skeleton` references resolve; every edge index `< len(body_parts)` | error |
| every keypoint component's `keypoint` axis length equals its skeleton's `body_parts` length | error |
| `dimensions.identity <= dimensions.slot` | error |
| `dimensions.frame == video.frame_count` — the same fact, stated twice, must agree | error |
| every axis that names a dimension (`frame`, `slot`, `identity`) has that dimension's length | error |
| a `missing.policy` of `nan` appears only on a `float32`/`float64` component | error |
| a component with a `keypoint` axis declares a `skeleton` | error |
| every skeleton edge index is `< len(body_parts)` | error |
| a `mask`/`length` reference's axes are the target's leading axes, not merely the same lengths | error |
| ragged `group_offsets` / `instance_offsets`, and RLE `instance_offsets`: present, one-dimensional, non-decreasing, starting at 0, ending at the terminal value for the declared `level`, with `frame*slot+1` instance entries | error |
| every alternate is checked as a component is: its `path` exists and holds its payload, `dtype` and `shape` match, `len(axes) == len(shape)`, and its encoding's offsets pass the rows above | error |
| alternate names are unique within a component, and every alternate's `path` is distinct from every component and alternate path | error |
| every dataset path (component, alternate, offsets, attachment) is canonical: no empty segment (`//`) and no trailing slash, either of which HDF5 resolves to another spelling of a path | error |
| **opt-in deep check:** each alternate decodes to its baseline, per `(frame, slot)` | error when requested |
| an RLE instance's runs sum to `video.width * video.height` | error |
| a sparse index is integer-typed | error |
| a `coord` axis has length exactly 2 — `coord_order` describes two values and nothing else | error |
| a component that declares `geometry` has `object`, `point`, `coord` as its last three axes | error |
| a `polyline`'s `point` axis has length at least 2, and a `polygon`'s at least 3 | error |
| a `polyline` or `polygon` component has a missing policy of `none`, a `mask` whose axes stop before `point`, or a `length` that bounds an axis before `point` | error |
| every point of a valid `polyline` or `polygon` object is finite; the valid objects are those the missing policy does not mark missing (every object for `none`, those a `mask` marks present, and for `.points` the first `.counts` of each sample) | error |
| offset datasets are `uint64`, as the encoding text requires; a float offset cannot index an array, a signed one admits negatives, and a narrower unsigned one is not the declared type | error |
| a `mask` reference is boolean, and a `length` reference is a non-negative integer no larger than the axis it bounds | error |
| dense segmentation's `contour_count` is a non-negative integer no larger than the `contour` axis of `jabs.segmentation.contours` — it is not a `length` reference, so the row above does not cover it | error |
| an RLE payload is one-dimensional with a single `run` axis | error |
| every declared attachment exists, lives under `/attachments/`, and is declared once | error |
| the file is self-contained: every link is a hard link, and no dataset uses external raw storage or a virtual layout. Checked first, before any data is read, because HDF5 resolves those against other files and a file from an upload must not reach them | error |
| component ids are unique and namespace-well-formed | error |
| a non-`jabs` namespace has a reverse-DNS root of ≥2 segments | error |
| `video.width` / `video.height` non-null | warning |
| every component declares a `provenance` record | warning |
| declared `layout` matches the dataset's actual HDF5 storage and filters | warning |
| an `/attachments` member has no manifest entry | warning |

**Why per-component provenance is a warning and not a requirement.** Design goal 15 says provenance
is *per-component* — that is a statement about where records attach, not that every component must
carry one. Making `provenance` mandatory in the schema would contradict design goal 16, under which
a valid file is a well-formed manifest and consumers declare their own requirements: a
segmentation-only file from a third party would become invalid for omitting a field JABS cares
about. A warning says the same thing without deciding it for every producer, and a consumer that
needs provenance can require it.

**The deep check is opt-in** because it decodes every alternate in full, which costs as much as
reading the payload. A tool that writes or ingests alternates runs it; a reader need not.

**Conformance fixtures ship with the specification** in `packages/jabs-io/tests/data/pose-format/`:
a minimal valid file, one file per defined encoding, one with a sparse component, one with a
foreign component and an attachment, one with a static and a dynamic object that each declare a
`geometry`, one with the `ragged` segmentation alternate — including an instance whose every
contour has exactly one point, the case in which the two ragged levels have equal lengths — and a
set of deliberately invalid files, one per error check above. Three repositories have
independently reimplemented the identity scatter; fixtures are the cheapest available defense
against a fourth.

## Consequences

### Storage layout and chunking

| component scale | layout | rationale |
|---|---|---|
| keypoint-scale — points, confidence, masks, identity, bbox | **contiguous, uncompressed** where the frame count is known at write time; otherwise chunked along `frame` in time-sized chunks (≈1,800 frames), uncompressed | contiguous storage is the only layout under which a frame range really is one byte range; these arrays are ≤ ~48 MB at the worst realistic size, so compression buys little and costs the access pattern |
| segmentation-scale | chunked **and compressed** | the padding is what makes it enormous, and gzip is what removes it |

This is the one place where the format is constrained by a decision made outside this repository.
The JABS Hub's in-browser pose overlay reads a frame window as a byte range; that works today only
because `points` and `confidence` happen to be stored contiguous and uncompressed. The policy turns
that accident into a stated intent.

**What chunking does and does not guarantee.** HDF5 chunks are individually located and need not be
adjacent or in order on disk, so a frame window over a *chunked* dataset is **not** one byte range.
It touches `ceil(w / c) + 1` chunks in the worst case for a window of `w` frames and a chunk of `c`,
plus chunk-index metadata — bounded read amplification, not a single range. Only *contiguous*
storage gives the single-range property, which is why it is the recommendation for keypoint-scale
components whenever the frame count is known when the file is written, as it is for a completed
inference run.

> **Note (2026-11, segmentation storage):** `ceil(w / c) + 1` assumes each chunk spans the
> trailing axes. The writer now chunks a compressed component as frames of one item run
> (`writer.chunk_shape`): dense contours are chunked `(k, 1, 1, point, 1)`, one along slot,
> contour and coord. A frame window over them touches about `(ceil(w / k) + 1) × S × C × 2`
> chunks for `S` slots and `C` contours. This does not touch the byte-range read described
> above, which only reads the contiguous, uncompressed keypoint-scale data.

A component's `layout` field records `storage`, `chunks`, `compression` and `compression_opts`, so a
reader can tell which case it is in before deciding how to read. That field is advisory metadata
about the HDF5 layout, and `validate()` warns when it disagrees with the file.

### What disappears

- `pose_attribute_cache.json` — every attribute it memoizes (frame count, identity count, static
  object names, lixit keypoint count, the `cm_per_pixel` flag) is in the manifest, readable in one
  small read without opening any array.
- The identity scatter in `pose_est_v4.py`, the cache writer, and `clip_utils.py`.
- The per-video `*_cache.h5` file, **with a caveat**. It holds three datasets: `points`,
  `point_mask` and `identity_mask`. The first two become free. `identity_mask` is a JABS policy no
  producer computes, so it is either declared as `jabs.pose.slot_usable` or derived at load — and
  deriving it is cheap: `point_valid[..., :-2].sum(-1) >= 3` over a 108,150-frame 3-identity mask
  measures **3.2 ms**, against **629 ms** for the current `np.vectorize` + `fromfunction`
  implementation (199×, identical output). The cache existed for the scatter; this array never
  needed it.
- `poseest/instance_seg_id` and `poseest/longterm_seg_id`.
- `poseest/instance_count`. Its replacement is the row-sum of `slot_occupied`, defined by the
  confidence rule directly. The field's documented meaning is "instances containing at least one
  non-zero keypoint confidence", but measured files count `id_mask == 0` instances instead (947
  frames in 41 files disagree in the JABS Hub's dev corpus, 2026-11), and some v8 files have no
  `instance_count` at all. So the converter never reads it. Note this is *not* the count JABS uses
  anywhere; JABS counts usable identities, which is `slot_usable`.
- `gen_line_fragments`, replaced by edges drawn when both endpoints are valid.
- Filename version parsing, and the `*_pose_est_v*.h5` glob in `ProjectPaths`.
- `poseest/instance_embedding`, which no consumer reads.

### Conversion

| source | conversion |
|---|---|
| v4–v8 | the rules below; write `jabs.mouse12` explicitly; carry embeddings, centers, tracklets and bbox forward; segmentation as the dense baseline with `contour_count` / `contour_length` computed from the `-1` padding |
| v2 | single animal → one slot; `slot_occupied` derived from confidence > 0 |
| v3 | tracklets only: `tracklet_id` populated, `dimensions.identity = 0`, no long-term identity. The file is valid and honest; JABS declines it for identity-requiring work |

> **Note (2026-11, JABS adopts the unified pose file):** v3 conversion is the one exception to
> "the converter never reads `instance_count`": it reads `poseest/instance_count` from a v3 file,
> because only the first `instance_count` instances of a frame hold tracks. Each concurrent
> track gets its own slot for its whole run (a free slot is assigned when the track starts and
> released when it ends, as the v3 reader did), legacy track ids are stored as `id + 1`, and JABS
> treats every slot of a v3 conversion as an identity rather than declining the file. JABS
> recognizes a v3 conversion by the `tracklet_id_offset` its convert entry records, not by
> `source.format`, and maps tracklet ids back through `tracklet_splits` to the legacy track ids.

**v4–v8 rules.** Each of these was measured against real files, and each is a place where a
plausible converter goes wrong:

- **Identity count.** The number of rows of `poseest/instance_id_center` when it has at least one,
  otherwise the largest valid `instance_embed_id`.
- **Scatter, unconditionally.** A valid instance (`id_mask == 0`) whose `instance_embed_id` *e* is
  in `1..identity` goes to slot *e − 1*, whatever the file's model or version (Context).
- **Tail slots.** Every other instance with anything to place — a valid instance with *e* = 0 or
  *e* > identity, or a masked instance with any confidence above 0 or any contour — goes to a tail
  slot, in legacy index order. `dimensions.slot` is the identity count plus the most tail instances
  in any frame.
- **Duplicates are refused.** If two valid instances in one frame share an *e* in `1..identity`, the
  converter stops with an error naming the frame and identity, rather than choose which one the
  identity follows.
- **A masked duplicate loses its tracklet.** A masked instance whose tracklet id a valid instance of
  the same frame holds keeps its pose in its tail slot, with no tracklet; the `convert` entry lists
  each one under `tracklets_cleared`. Any other tracklet id in two slots of a frame is refused.
- **Coordinates.** `poseest/points` is `(y, x)` and is flipped to `(x, y)`. `poseest/seg_data` and
  `poseest/bbox` are already `(x, y)` and are **not** flipped: applying the keypoint flip to them
  transposes every outline and box.
- **Contours follow the instance.** A slot's contours come from `seg_data` at the same legacy
  instance index as the pose instance placed there. `longterm_seg_id` is not used to find them; it
  is ambiguous when ids repeat, and is only checked against `instance_embed_id`.
- **The segmentation axis can be wider.** `seg_data`, `seg_external_flag`, `instance_seg_id` and
  `longterm_seg_id` share their own instance axis, which real v6 files make one row wider than
  `points`'. Rows past the last pose instance are not converted. They must hold no contour: one that
  does has no instance to follow, and is refused, or left behind and recorded by a lenient
  conversion. An axis narrower than `points`' is refused.
- **`slot_occupied`** is true where any of the slot's confidences is above 0 — stated directly,
  never read from `instance_count`. A valid instance with every confidence 0 keeps its contours, with
  `slot_occupied` false.
- **`point_valid`** is true where confidence is above 0.3. **`NaN`** is written only where confidence
  is 0 or the source coordinate is already `NaN` (`jabs.pose`). Raw confidences are always kept.
- **`food_hopper`**'s four one-point objects become one four-point object, in their legacy
  order, with `geometry: "polygon"` (`jabs.static_objects`). The legacy dataset must be 4×2;
  otherwise the object is malformed. The fold comes first, before the `geometry` attribute below
  is read: on `food_hopper` that attribute describes the folded object, so it must be `"polygon"`,
  and any other value is ignored.
- **Object geometry** cannot otherwise be stated by a legacy file, so none is written, except from
  an optional `geometry` attribute (`"point"`, `"polyline"` or `"polygon"`) on a static object's
  dataset or a dynamic object's `points` dataset, which the converter copies as it reads
  `axis_order` beside it. The detection pipeline writes legacy files until it writes this format,
  and the attribute lets a multi-point object carry its geometry through conversion. An unknown
  value, too few points per object for it, or a non-finite point in a valid `polyline` or
  `polygon` object, makes the object malformed.
- **A malformed object**, static or dynamic, is refused, or left behind whole and recorded by a
  lenient conversion, which converts the rest of the file.

`jabs-io`'s conformance fixtures must include real legacy files of both kinds in the table above —
aligned and unaligned, with and without segmentation — so a fourth reimplementation has something
to be checked against.

Every conversion writes a `convert` history entry naming what it synthesized.

**Frame dimensions** are the awkward case: required for the file to be self-contained, and present
in no legacy file. The converter reads them from the video when it can; when it cannot, it writes
`null` and records why. An explicit unknown is recoverable; a plausible default is not.

**NWB export** remains a converter, lossy by design — it drops segmentation, as the current one
does — and records what it dropped.

### Positive

- One reader. No consumer asks how old a file is, only what it contains.
- A pose file is interpretable on its own: coordinate space, skeleton, scale and source video are
  all in the file.
- Foreign data can be subset, validated and carried correctly by tools that know nothing about its
  meaning.
- Adding a component is data, not a format revision, and requires no reader change anywhere.
- Arbitrary keypoint sets and multiple skeletons are supported without a format change, which the
  Envision Hydra model already needs.

### Negative and trade-offs

- Every consumer must be rewritten once and every existing file converted. There is no incremental
  path; that is the cost of ending version dispatch.
- Per-identity whole-video reads become strided rather than contiguous. Cheap on HPC, where that
  access pattern lives; wasteful over a network.
- Permitting multiple encodings reintroduces a variant axis. The baseline rule contains it, but
  "baseline plus optional" is a promise that needs enforcing in review.
- Uncompressed keypoint arrays make files larger on disk than they need to be, deliberately.
- The manifest is a second source of truth about shapes and dtypes and can disagree with the
  arrays. `validate()` exists because of this.

### Risks

- **The identity-alignment guarantee rests on a small sample** — three v8 clips from one model, and
  a v6 file with a single slot. It is specified as a requirement on producers, not as an observed
  property, but a producer that violates it silently corrupts identity.
- **Converters become load-bearing.** Every historical file's fidelity depends on one
  implementation, including the parts it must synthesize.
- **Optional-everything can drift into unusable-in-practice** if producers omit components that
  consumers assume. Named profiles are the escape hatch if that happens.

## Alternatives considered

**Keep versioning, promise compatibility within a major version.** The familiar option, and the one
that reproduces the current situation the first time someone bumps. Seven versions is the evidence.

**Zarr or another chunked store.** Better cloud semantics and native partial reads, rejected on the
single-file and `h5py`-only requirements.

**NWB with a JABS extension as the native form.** Attractive for archival and interoperability, and
an `ndx-pose` adapter already exists. Rejected as the *native* form: segmentation does not survive,
the dependency footprint is heavy for a file read by shell scripts on a cluster, and the archival
requirement is a nice-to-have that a converter satisfies.

Reconsidered after `ndx-jabs` (2026-10), which stores contours as a per-animal `ContourSeries`, and
rejected again. `ndx-jabs` removes the first objection. The others stand, and its layout adds one:
a series per animal is the identity-major layout rejected below, so a time window costs one read
per animal and unassigned instances have no place, and its contours are dense and padded to
per-file maxima. NWB with `ndx-pose` and `ndx-jabs` is the archival export, which can now carry
segmentation.

**Identity-major keypoint layout** (`[identity][frame][keypoint][coord]`). Matches what every
consumer builds in memory and makes per-identity reads contiguous. Rejected: a time window costs N
ranges, and unassigned instances have no lane — retaining them needs a duplicate component costing
up to +31 MB per 3-mouse hour, and dropping them makes identity resolution a one-way door.

**Ragged segmentation as the baseline.** Measurement showed it does not reduce stored size — gzip
already compresses runs of `-1` to almost nothing, so ragged's ~87 MB of real int32 points for a
mouse-hour is *larger* than the 16.5 MB the padded array occupies. Its real gains are a 13× smaller
uncompressed footprint, per-frame random access, and the removal of shape-baked caps. Permitted,
not mandated.

**Bake validity into `points` and drop `confidence`.** Smallest files, simplest readers. Rejected:
it makes one threshold permanent and destroys the ability to re-evaluate it.

**Object geometry from skeleton edges, `extra`, or rules per object name.** Skeleton edges can
describe any connection, but a skeleton names the parts of a `keypoint` axis, and an outline's
vertices are anonymous: a producer would invent names, and an edge list that restates "each to the
next, and the last to the first" still cannot say whether the ring bounds a region. Nothing
validates `extra`, so JABS would depend on a name this specification does not define. Rules per
object name work only for names defined here, and leave a reader meeting any other object where it
started.

## Open questions

1. **Do the recording devices drop frames in practice?** If they do, `jabs.time.timestamps` should
   probably become required for natively produced files — and the current format has been hiding a
   data-integrity issue rather than recording it.
2. **Is the v3 conversion policy right?** A tracklets-only file with no long-term identity is
   honest, but it may be more useful to refuse conversion than to produce files most tooling will
   reject downstream.
3. **Frame dimensions for archived poses whose video is gone.** Explicit `null` is specified;
   whether that is acceptable, or whether conversion should simply require the video, is a call for
   whoever runs the migration.
4. **Should the validity masks be bit-packed?** One byte per keypoint per frame is ~3.9 MB per
   mouse-hour; bit-packed it is ~0.5 MB. Worth the reader complexity, or not?
5. **How lossy may the NWB converter be, and is DANDI publication a goal?** The answer decides
   whether the loss must be enumerated in this specification or merely logged.
6. **Does identity re-resolution tooling exist, or is it planned?** Retaining unassigned instances
   in tail slots is justified by it. If nothing will ever re-run identity assignment, that is dead
   weight by the same standard this ADR applies to `instance_embedding`.
7. **Should producers be required to write `jabs.pose.slot_usable`, or is deriving it at load the
   expected path?** It is optional here, which means two consumers can still disagree about which
   frames are usable — the very problem the component exists to fix. Requiring it pushes a JABS
   consumer policy onto every producer, including foreign ones.
8. **Is `slot_usable` the right name?** The review proposed `identity_usable`; this draft renamed it
   for consistency with `slot_occupied`, since the mask is slot-indexed and tail slots hold no
   identity. The rule it encodes is really "enough confident non-tail keypoints to compute shape
   features", which neither name says.
9. **Should an RLE instance's runs be validated against `video.width * video.height` by every
   reader, or only by `validate()`?** The coverage rule is now normative, but checking it means
   summing every run of every instance, which is the one validation rule whose cost scales with the
   payload rather than the manifest.
10. **Is ragged clipping worth implementing before a producer writes a ragged baseline?** The
    semantics are now specified. A tool that does not implement them drops a ragged *alternate* and
    refuses a ragged *baseline*. Since the first ragged segmentation written is an alternate, whether
    `jabs-io` should implement ragged clipping now is a scheduling call rather than a specification
    one.
11. **Does `jabs.identity.embeddings` need its network name preserved as a first-class field?**
   `JABS-postprocess` reads `identity_embeds.attrs["network"]`; this ADR puts it in provenance as
   `model.name`, which is a rename that consumer will have to follow.
12. **Should the NWB export carry object geometry?** It writes an object's skeleton as one node per
    slot and point, with no edges. A `polyline` or `polygon` could be written as edges, but
    whether import should recover `geometry` from them, or from `jabs_metadata`, is open.
13. **Should an object component allow a different number of points per object?** Every object
    has as many points as the `point` axis is long, so a producer whose outlines vary in vertex
    count, such as a nest that changes shape as the mouse builds it, must resample each outline to
    a fixed count. Segmentation's pattern would lift that: an optional `.point_counts`
    (`sample, object`) as `.points`' `length` reference, with `.counts` kept as the object count
    the way `contour_count` is, and the whole-object rule in Object geometry relaxed to let a
    `length` bound `point` as long as every valid object meets its geometry's minimum. Both are
    additive, so this can wait for a producer that needs exact contours.

## References

- `docs/pose/file_format.md` in `mouse-tracking-runtime` — the current (v7) producer specification
- `docs/development/jabs-nwb-format.md` — the existing NWB export
- `src/jabs/pose_estimation/pose_est_v2.py` … `pose_est_v8.py` — the seven readers this replaces
- `packages/jabs-core/src/jabs/core/abstract/pose_est.py` — `KeypointIndex`,
  `FULL_CONNECTED_SEGMENTS`, `NVSN_CONNECTED_SEGMENTS`, `MINIMUM_CONFIDENCE`
- `packages/jabs-core/src/jabs/core/types/pose.py` — the `PoseData` prototype, which anticipated
  much of this model and is reviewed here as a candidate rather than treated as a baseline
- `JABS-postprocess/src/jabs_postprocess/utils/project_utils.py` — cross-video identity linking,
  the consumer of `instance_id_center` and `identity_embeds`

**Measurement provenance.** v6 figures come from a one-hour single-mouse `pose_est_v6.h5`
(108,150 frames) inspected with `h5py`. v8 dtype, layout and identity-alignment figures come from
three 3-animal 1,800-frame clips in one seizure dataset, produced by one model. Segmentation
occupancy is extrapolated from 500 sampled frames (v6) and 20 (v8); the ragged estimate counts
contour points only and excludes the offset arrays. Three-animal hour figures are extrapolated from
measured per-frame sizes rather than measured directly.
