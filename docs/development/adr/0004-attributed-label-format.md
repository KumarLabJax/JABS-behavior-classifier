# ADR 0004: Line-Oriented Label Files with Per-Frame Attribution

## Status

Adopted

Replaces the on-disk format of `jabs/annotations/<video>.json` (`SERIALIZED_VERSION = 1`,
`src/jabs/project/video_labels.py:16`). It does not change what a label *is*: for each behavior,
each frame of each identity is unlabeled, behavior, or not-behavior. It changes how labels are
stored, records who set each frame, and puts all label access behind a new `jabs.io.labels` API.

ADR 0005 (Label Stores, still Proposed) builds on this one. It covers keeping labels outside the
project, in a git repository or JABS Hub.

## Context

### The requirement

From the product requirements (3.7, *Knowing Who Changed a Label*):

> I need to tell apart labels created or confirmed by a person from labels proposed or edited by an
> AI assistant, and see which person provided each human label. I want to use this during
> training, Bout Viewer review, paper writing, and quality audits, including excluding one
> person's labels so multiple people can work together on the same project.
>
> *Observable outcome:* On any project, I can tell whether each bout came from an AI assistant or a
> specific person, isolate or remove systematically wrong AI labels, exclude a specific
> annotator's labels when needed, and trace label sources for papers and audits.

The motivating incident: in the past month, labels written by an AI assistant were systematically
wrong, and nothing in the project could separate them from human labels.

Engineering requirements added to it:

1. **Diffable.** A small labeling change is a small, readable diff.
2. **Git-friendly.** A project's labels can be tracked in git. Independent work by two people
   merges without conflicts, and history stays compact.
3. **Per-frame attribution ("jabs blame").** For any frame, the file says who last set its label.
4. **Human or agent.** The editor is the current user (the GUI default), or an AI agent that is
   proposing labels on behalf of a named user.
5. **Efficient in every client.** The GUI (dense arrays, a save on every edit) and API, MCP, and
   CLI clients (sparse reads and batched writes) are both first-class. Size on disk is weighed
   against speed.
6. **One comprehensive API in `jabs.io`**, so the GUI, CLI, MCP servers, JABS Hub client, and
   external tools such as JABS-postprocess share one implementation.

### What the file is today

`VideoLabels.as_dict()` produces one JSON document per video. `LocalAnnotationStore` rewrites it
in full, atomically, with `indent=2`, and the GUI saves after every label edit
(`src/jabs/ui/main_window/central_widget.py`):

```json
{
  "version": 1,
  "file": "video1.mp4",
  "num_frames": 10000,
  "labels":              { "0": { "grooming": [ {"start": 25, "end": 40, "present": true} ] } },
  "unfragmented_labels": { "0": { "grooming": [ {"start": 25, "end": 50, "present": true} ] } },
  "metadata": { "project": {}, "video": {} },
  "external_identities": { "0": "mouse_a" },
  "annotations": [ {"start": 10, "end": 20, "tag": "odd", "color": "#FF0000", "identity": 0} ],
  "labeler": "gbeane"
}
```

### Why it diffs and merges badly

1. **Every save stamps the whole file with one name.** `Project._annotation_document` sets
   `document["labeler"] = getpass.getuser()` (`src/jabs/project/project.py:1162`). That is the
   last person who saved *any* label in the video, not the author of any frame. When two people
   save the same video, their changes conflict on that line no matter what they labeled. Deleting
   or renaming a behavior also stamps it (`project.py:1496`, `:2208`), so a mechanical rename
   re-attributes every label in the project to whoever ran it.
2. **The file stores data derived from other files.** `labels` is `unfragmented_labels` masked by
   the pose file's identity mask. `external_identities` is copied from the pose file, and
   `metadata.project` and `metadata.video` are copied from `project.json`. Every label edit appears
   twice in a diff, and annotation files change when the pose file or project metadata changes,
   even though nobody labeled anything.
3. **Nested JSON works against line-based tools.** At `indent=2` a block takes five lines, and
   appending one adds a comma to the line before it. Older JABS wrote compact JSON: all 1,253 files
   in the local `grooming` project are a single line each, so every edit rewrites the only line.
4. **Nothing is attributed below the file, and nothing marks an AI.** An agent that writes labels
   through `jabs-cli` or an MCP server is recorded as the OS user who started it. Its labels cannot
   be told apart from that person's, which is exactly the failure in the requirement.
5. **Concurrent writers overwrite each other.** The GUI keeps the open video's labels in memory
   and rewrites the file on every edit, and `LocalAnnotationStore` ignores `base_version`. If an
   agent proposes labels for the video a person has open, the next GUI edit silently erases them
   (or the agent's write erases the person's). Before agents, this took two people sharing one
   project directory. With agents it is the normal case.

Most existing labels are not attributed at all. Neither local project examined has a `labeler`
field in any file (`grooming`: 1,253 files; `jabs-vivek`: 42 files). Those files predate the
field.

### Measurements

All encodings below hold the same labels with per-run attribution: an editor on every run, and an
agent on about 20% of them. Two inputs were used. The first is the largest real file available
(`jabs-vivek`, 225 runs, 9,000 frames), with synthetic attribution added. The second is a
synthetic worst case: a 1-hour, 3-mouse video with every frame labeled for 10 behaviors, a mean
bout length of 60 frames, and runs split wherever the editor changes (53,921 runs). The worst
case is about 240× the largest real file. Timings are single-threaded on a developer laptop
(macOS). "Decode" means parsing all the way to the dense per-frame arrays the GUI uses.

**Largest real file (225 runs).** Every candidate reads and writes it in under 0.3 ms, except
Parquet at 5.6 ms to encode and 1.5 ms to decode. Size is the only real difference:

| encoding                                    |      bytes |   gzip -6 |
| ------------------------------------------- | ---------: | --------: |
| v1 JSON, `indent=2` (today's writer)        |     43,651 |     2,445 |
| v1 JSON, compact                            |     21,715 |     1,981 |
| **v2 JSONL, one object per run (this ADR)** | **25,963** | **2,261** |
| v2 JSONL, one array per run                 |     11,956 |     1,956 |
| v2 TSV                                      |      8,489 |     1,848 |
| v2 JSONL, gzipped                           |      2,261 |       n/a |
| v2 Parquet, zstd                            |      3,955 |       n/a |

Encoding and decoding the whole `jabs-vivek` project (42 files, 3,336 runs) takes 8 ms in total.

**Synthetic worst case (53,921 runs):**

| encoding                             |         bytes |     gzip -6 | encode ms | decode ms |
| ------------------------------------ | ------------: | ----------: | --------: | --------: |
| v1 JSON, `indent=2` (today's writer) |    10,510,287 |     858,779 |        31 |        49 |
| v1 JSON, compact                     |     5,332,935 |     734,741 |        23 |        45 |
| **v2 JSONL objects (this ADR)**      | **6,206,059** | **431,893** |    **60** |    **53** |
| v2 JSONL arrays                      |     2,888,374 |     378,733 |        47 |        42 |
| v2 TSV                               |     2,047,435 |     355,355 |         9 |        35 |
| v2 JSONL, gzipped                    |       431,893 |         n/a |        89 |        55 |
| v2 Parquet, zstd                     |       442,737 |         n/a |        13 |        96 |

The v1 encode column covers only `json.dumps`. Today's save path also builds its block lists with
`itertools.groupby`, twice (masked and unmasked), which takes **283 ms** on this input. That
puts a real v1 save at about 314 ms. A vectorized run-length pass over the dense arrays
(`np.diff` + `np.flatnonzero`) takes **5 ms**, so a full v2 save is about 65 ms. With the
per-track line cache described under the API section, a single edit re-encodes one of the 30
tracks: a few milliseconds.

**In git: 40 commits, each a single small edit to the worst-case file** (`git gc --aggressive`):

| encoding             | working file | `.git` after 40 commits | diff per edit                        |
| -------------------- | -----------: | ----------------------: | ------------------------------------ |
| v1 JSON, `indent=2`  |      10.5 MB |                 0.92 MB | 10 lines                             |
| v1 JSON, compact     |       5.3 MB |                 0.80 MB | 2 lines, i.e. the entire 5.3 MB file |
| **v2 JSONL objects** |   **6.2 MB** |             **0.50 MB** | **3 lines**                          |
| v2 TSV               |       2.0 MB |                 0.41 MB | 3 lines                              |
| v2 JSONL, gzipped    |      0.43 MB |             **9.98 MB** | binary                               |
| v2 Parquet, zstd     |      0.44 MB |             **9.56 MB** | binary                               |

Git compresses and delta-encodes plain text itself. A file that is already compressed defeats
both: each small edit stores a near-complete new copy, so history grows 20× faster than with
plain text, and the diff is unreadable.

**Git merges: two branches, each with one edit by a different person:**

| encoding                                       | different behaviors | same behavior, different mice | same track, far-apart bouts | same track, adjacent bouts |
| ---------------------------------------------- | ------------------- | ----------------------------- | --------------------------- | -------------------------- |
| v1 JSON, `indent=2` (labeler stamped per save) | conflict            | conflict                      | conflict                    | conflict                   |
| v1 JSON, compact                               | conflict            | conflict                      | conflict                    | conflict                   |
| **v2 JSONL objects**                           | **clean**           | **clean**                     | **clean**                   | conflict                   |
| v2 TSV                                         | clean               | clean                         | clean                       | conflict                   |

Today, any two people who label the same video in parallel get a git conflict. In v2, a line
merge conflicts only when both edits touch neighboring lines: neighboring bouts of one track, or
the boundary between two behaviors' blocks of lines (see *Canonical form*). These edits were
inside existing tracks. Decision 9's frame-level merge driver resolves both kinds.

### Relationship to existing decisions

- **ADR 0002 (unified pose file), design goal 1**, keeps labels out of the pose file. This ADR is
  the labels side of that split.
- **The JABS Hub plan** (`docs/development/plans/jabs-hub-backed-projects-plan.md`) makes the
  annotation document a client-owned schema that Hub stores opaquely (Hub ADR-0015, Decisions 2
  and 3). That stays true. Appendix A.1 of the plan is replaced by this ADR's document form, and
  §10.1's per-edit operation events correspond one to one to this ADR's `LabelEdit`.
- **Hub ADRs 0021, 0023, and 0028** cover keypoint frame labels, a different domain, but they face
  the same provenance questions. Where an answer carries over, this ADR uses it: `labeler` there
  and `editor` here both mean "whose label this is". A model draft there and an `agent` run here
  both mean "written by a model for this person". Hub's `UNMODIFIED`, a draft accepted as it was,
  is this ADR's `proposed_by`. Hub's `CORRECTED` has no counterpart: a label whose value a person
  changed is simply that person's.
- **`jabs.io.annotations.AnnotationStore`** (Phase 0 of the Hub plan) is the seam this ADR builds
  on. It gains `LabelDocument` methods and an opaque version token (Decision 10).

## Decision

**A video's labels are stored as a canonical JSON Lines file. Each line is one run of frames that
share a label and an editor, and lines are sorted so that independent work mostly lands on
different lines. Attribution is part of the label state: every labeled frame records who last
set it, as a person and, when an AI acted for them, the agent. The file holds current state only;
history belongs to git (or JABS Hub). All reading, writing, querying, and merging goes through
`jabs.io.labels`.**

1. **One line, one fact.** Each run line stands on its own: behavior, identity, frame range,
   value, editor, and optional agent. `grep`, `jq`, DuckDB, and `git blame` all work on single
   lines.
2. **Canonical bytes.** The same label state always serializes to the same bytes: fixed record
   order, fixed key order, no whitespace choices, and no fields that change on every save
   (timestamps, app version, last saver). This is what keeps diffs minimal and merges clean.
3. **No derived data.** The file holds only what a person or agent decided. The identity-masked
   blocks, external identities, and project and video metadata are computed from their own source
   files when needed.
4. **Attribution is stored per frame, as runs.** A run is a maximal span of frames with the same
   value and attribution. An edit by a different editor splits a run. Adjacent runs that agree
   are merged.
5. **Two attribution fields, not one.** `editor` is the person accountable for the frames and is
   always present. `agent` is present only when an automated agent set them on that person's
   behalf. An agent never writes without a person. (Two more keys describe a label without
   changing who is accountable for it: `legacy` marks frames converted from v1, whose attribution
   is unknown, and `proposed_by` names the agent that proposed a label a person has confirmed.)
6. **A person's write confirms; an agent's does not.** Any write by a person without an agent
   re-stamps those frames as theirs, even when the value is unchanged. Confirming an AI proposal
   therefore turns it into a human label, which is the "created or confirmed by a person" category
   in the requirement. It keeps the agent's name in `proposed_by`, so that a paper or an audit can
   still count the labels an AI proposed and a person confirmed. An agent cannot confirm. By
   default, an agent's write skips frames that a person has labeled and reports how many it skipped,
   because removing the agent's labels later would not bring the person's back. Overwriting them
   takes an explicit option, and even then only frames whose value changes are re-stamped.
7. **Mechanical transforms preserve attribution.** Renaming or deleting a behavior, merging
   projects, remapping identities for a pose update, undoing an edit, and migrating formats never
   re-stamp the runs they move.
8. **Plain, uncompressed UTF-8 text.** Compression is git's job (see Measurements).
9. **A frame-level three-way merge is part of the API.** It resolves concurrent edits for the
   local store, the git merge driver, and Hub conflict handling. Where a person and an agent
   labeled the same frames, the person's label is kept, whichever side it is on.
10. **The store is the only way in.** No code opens a label file directly. `update-pose` and
    `update-labels` still build `<video>.json` paths themselves, and must move onto the store
    before any project can migrate (Migration, step 0). `AnnotationStore` gains `LabelDocument`
    methods and an opaque version token, and the local store uses that token for a locked
    compare-and-swap, so the GUI and an agent can safely edit the same video. After a conflict, an
    open document is merged. An agent or a CLI command applies its edit again instead, so that it
    skips whatever a person has labeled in the meantime.
11. **Clearing a label is recorded.** The cleared frames keep a marker that names who cleared them.
    They are unlabeled for every purpose except attribution, merging, and recovery from history.
12. **Training leaves out unconfirmed AI labels by default.** Including them is an option. Wherever
    JABS trains, it says how many frames came from people, from AI labels, and from `legacy` runs,
    and which of them it used.

## Specification

### File naming and identification

- Path: `jabs/labels/<video_stem>.jsonl`. Version 1 files stay in `jabs/annotations/`, so the two
  formats never share a directory. Which one a project uses is decided by `project.json` (see
  Migration).
- In a v2 project, `jabs/annotations` is a small text **file**, not a directory. It says that the
  labels are in `jabs/labels/` and which JABS version can read them. Older versions create that
  directory when they open a project, so they fail with an error instead of showing the project as
  unlabeled (Migration, step 4).
- Encoding: UTF-8 without a BOM, LF line endings, and a final newline. Readers accept CRLF, since
  a Windows git client may have converted the line endings. Writers always emit LF.
- JABS writes `jabs/labels/.gitattributes` containing `*.jsonl text eol=lf merge=jabs-labels`
  when it creates or migrates a v2 project, so git never rewrites line endings and uses the label
  merge driver (see *Three-way merge*) wherever it is registered.

### Line 1: the header

```json
{"jabs_labels":2,"video":"video1.mp4","num_frames":108150,"pose":"points-blake2b:<64 hex digits>"}
```

| key | type | meaning |
|---|---|---|
| `jabs_labels` | int | Format version. Identifies the file. Readers refuse a version newer than they support. |
| `video` | string | Video filename, with extension. |
| `num_frames` | int | Frame count. Every run satisfies `0 <= start <= end < num_frames`. |
| `pose` | string, optional | Hash of the pose the labels were made against, `points-blake2b:<64 hex digits>` (see *The pose hash*). Absent after migration until the next save. |
| `migrated_from` | object, optional | Written once by migration and never changed afterward: `{"version":1,"labeler":<string or null>}`. Tells an audit that runs older than the migration commit are attributed per file, not per frame. |
| `editors` | object, optional | Maps editor names to JABS Hub user IDs, `{"gbeane":"<uuid>"}`, for the editors in this file that have one (see *Editor identity*). Only a Hub-backed store adds entries; every writer keeps them. |

The header changes only when the pose does, and a pose update rewrites the labels anyway, or when
the `editors` map gains or loses a name. Only Hub-backed projects add to that map, and Hub merges
documents with `merge3`, not git's line merge. It has no timestamp, application version, or last
saver. A field that changed on every
save would turn every pair of concurrent sessions into a git conflict on line 1.

#### The pose hash

`pose` identifies the pose by its data and not by its file. It is `Pose.data_hash`, also available
as `pose_data_hash(path)` in `jabs.io.pose_estimation`: a 256-bit BLAKE2b hash of

1. the number of frames F, identities I, and keypoints K, as three little-endian 64-bit integers,
   and then
2. the first I identity slots of `jabs.pose.points`, an array of shape `(F, I, K, 2)` (frame,
   identity slot, keypoint, then x and y as the file stores them), as little-endian 32-bit floats
   in C order. Every `NaN` is written as `0x7FC00000`, and -0.0 as 0.0.

I is `Pose.num_identities`: the file's `dimensions.slot` when its tracks are its identities, as in
a legacy file's conversion, and otherwise `dimensions.identity`. Coordinates are hashed as stored.
Point validity and confidence are not applied, so a coordinate the file marks invalid still counts.
The digest is written in lowercase hex.

A label belongs to an identity in a frame, so it fits any pose file that has the same coordinates in
the same identity slots. A legacy `pose_est_v*.h5` file and its conversion have one pose hash. So do
two conversions of one Parquet or SLEAP file, although their bytes differ, because each records when
it was made. Changing the scale, objects, segmentation, or metadata does not change the hash either.
Nor does a change to the identity mask, because labels are stored without it, and it is applied when
they are used. If a later version of the converter places the animals of a legacy file differently,
the hash does change, and the labels are checked as for any other new pose.

The prefix names this rule. A different rule needs a different prefix and a higher `jabs_labels`
version. The pose hash is not `Pose.hash`, which covers the whole file and decides when features are
computed again.

JABS checks the pose hash whenever it takes labels from the store: when it opens a video, reloads
the open one, or continues from a merged document. If the labels name a pose other than the one in
memory, JABS first loads the pose file again, because `update-pose` may have replaced both. If they
still differ, the labels are not used. Neither a person nor an agent can label the video, and it is
left out of training, with the reason shown. It counts as labeled for pruning. The user can:

- put back the pose file that the labels were made with;
- remap the labels with `update-pose`, which needs both the old and the new pose file, with bounding
  boxes in each (a file converted from SLEAP has none); or
- override the mismatch for that video and pose, if the identities are known to be the same. An
  override is stored only on that machine and does not change the recorded hash.

Labels without a hash are accepted, and the next save adds it. ADR 0005 has a stricter rule for
external stores.

### Run lines

```json
{"behavior":"grooming","identity":0,"start":4048,"end":4600,"present":true,"editor":"gbeane"}
{"behavior":"grooming","identity":0,"start":4601,"end":5048,"present":true,"editor":"gbeane","agent":"claude-code/claude-opus-5-5"}
```

| key | type | meaning |
|---|---|---|
| `behavior` | string | Behavior name exactly as the project defines it (not `to_safe_name()`). Multi-class projects' reserved `"None"` track is an ordinary behavior here. |
| `identity` | int | JABS identity index (pose slot), `>= 0`. External identities are resolved through the pose file. |
| `start`, `end` | int | Inclusive frame range. |
| `present` | bool | `true` = behavior, `false` = not behavior. Same meaning as v1 blocks, Hub Appendix A.1, and JABS-postprocess's `is_behavior`. Absent on a cleared run. |
| `cleared` | `true`, in place of `present` | A label on these frames was removed, and `editor` removed it (see *Cleared runs*). |
| `editor` | string | The accountable person (see *Editor identity*). |
| `agent` | string, optional | The automated agent that set these frames on `editor`'s behalf. Omitted, never `null`, for human edits. |
| `proposed_by` | string, optional | The agent whose proposal `editor` confirmed (see *Confirmation and the requirement's categories*). Never on a run that has an `agent` or is cleared. |
| `legacy` | `true`, optional | The frames were converted from v1 and no write has re-stamped them since, so whether a person or an AI set them is unknown (Migration, step 2). Omitted otherwise. |

### Cleared runs

```json
{"behavior":"grooming","identity":0,"start":100,"end":200,"cleared":true,"editor":"gbeane"}
```

A cleared run marks frames that had a label until someone removed it. Every run line has exactly
one of `present` and `cleared`.

- **It is not a label.** Cleared frames are unlabeled for training, label counts, bouts, pruning,
  and v1 export, exactly like frames that were never labeled.
- **Only removing a label creates one.** Clearing a frame that is unlabeled or already cleared
  changes nothing, so the marker keeps naming whoever removed the label.
- **A new label replaces it.** Replacing one label with another leaves no marker, because the new
  label names its editor. The same holds across tracks in a multi-class project: when a write
  removes another behavior's label, that behavior's track gets no marker, because the new label on
  the same frames says who replaced it.
- **One per frame in multi-class projects.** In an exclusive document, any write also drops markers
  on the identity's other tracks over the same frames.
- **Markers that nothing depends on can be dropped.** `drop_unshared_clears(reference)` removes
  markers from frames that have neither a label nor a marker in `reference`, the last committed or
  synced version. Painting a label by mistake and erasing it then leaves nothing behind. Nothing
  drops markers automatically in a project without such a version.

`cleared` is a separate key, not `"present":null`, so that a careless reader fails instead of being
wrong. In Python, `if not run["present"]` would treat `null` as *not behavior*. With the key
missing, it raises an error.

Deleting a timeline annotation leaves no marker.

### Timeline annotation lines

Timeline annotations (`TimelineAnnotations`) follow the runs and carry the same attribution:

```json
{"annotation":"0b6c2f9e-5f0e-4a7c-9a39-2f1b4c8f2d11","start":10,"end":20,"identity":0,"tag":"odd_posture","color":"#FF0000","description":"tail out of frame","editor":"gbeane"}
```

Keys, in order: `annotation` (the annotation's id, required in v2: any non-empty string, which JABS
makes a UUID; migration assigns a deterministic one where v1 had none, see Migration step 2),
`start`, `end`, `identity` (omitted for video-wide annotations), `tag`, `color`, `description`
(optional), `extras` (optional object holding unknown fields that v1 carried at top level),
`editor`, `agent` (optional), `proposed_by` (optional), `legacy` (optional). Attribution belongs to
the last create or edit of the annotation as a whole.

A line is a run if it has `behavior` and an annotation if it has `annotation`. Any other shape
after line 1 is a format error in version 2.

### Canonical form (normative)

A writer must produce exactly this; `decode` followed by `encode` returns a canonical file
unchanged, byte for byte.

1. Line 1 is the header. Run lines follow, sorted by `(behavior, identity, start)`, with behavior
   compared by Unicode code point and identity as an integer. Annotation lines come last, sorted
   by `(start, end, annotation)`.
2. Each line is `json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))`,
   with keys in the documented order, keys inside `extras` sorted by code point at every level,
   keys inside `editors` sorted by code point, and optional keys omitted rather than written as
   `null`. This is the same text `jq -c` produces, so `jq -c . file` returns a canonical file
   unchanged.
3. Runs are coalesced: two runs of the same track where `a.end + 1 == b.start` and `present`,
   `cleared`, `editor`, `agent`, `proposed_by`, and `legacy` all match are written as one. `cleared`
   takes the place of `present` in the key order.
4. Frame numbers are JSON integers.
5. `editors` holds exactly the names that some run or annotation names as `editor`. A writer drops
   the other entries, and omits the key when none is left. User IDs are lowercase UUIDs.

Sorting by behavior first is deliberate. The common way to split work on a shared project is by
behavior, and behavior-major order keeps each behavior's labels in one contiguous block of lines,
so most edits to different behaviors touch different lines. It cannot keep them apart at the
boundary: the last run of one behavior sits directly above the first run of the next. A run
appended to the end of one behavior's block and a run inserted at the start of the next, or the
first runs of two new behaviors in a file that has only a header, are adjacent changes, and a
line merge reports a conflict. The frame-level merge driver resolves these, which is why it is
part of the core plan rather than optional.

### Validation

Readers raise `LabelFormatError` (a `ValueError` with the offending line number) for: a missing or
unparseable header; a version newer than supported; missing or mistyped keys; a number that is
`NaN` or infinite; frames out of range or `start > end`; **overlapping runs within one track**
(both line numbers are reported); a run with both or neither of `present` and `cleared`;
`proposed_by` or `legacy` on a cleared run; `proposed_by` beside an `agent`; duplicate annotation
ids; an `editors` map whose keys are not valid editor names or whose values are not lowercase
UUIDs; and unrecognized record shapes. Cleared runs count as runs in the overlap check. A JSON
boolean is not an integer, an optional key may not be `null`, a behavior name may not hold control
characters, and no string may hold a lone UTF-16 surrogate such as `\ud800`, which JSON can escape
but UTF-8 cannot store. A file that reads can therefore always be written again.

**Changing the format.** Readers reject unknown keys and unknown record types. Ignoring them would
be worse, because the next save would erase them for everyone. Any new key or record type therefore
needs a higher `jabs_labels` version. A writer uses the lowest version that can hold the document,
so a file becomes unreadable to older versions only when it uses something they lack.

Readers **accept** non-canonical but valid input: uncoalesced runs, out-of-order lines, CRLF, a
BOM, and `editors` entries for names that no line uses. A clean git merge can produce these, and
the next save canonicalizes them. `jabs-cli labels
check [--fix]` validates files and rewrites them in canonical form.

A clean line-level git merge of two valid files cannot produce overlapping runs. Two runs of one
track can only overlap if their ranges are adjacent in sort order, which makes their lines
adjacent too. A valid file has no unchanged line in between, and git treats edits to adjacent
lines as a conflict. The overlap check guards against hand edits and bad conflict resolutions.

A line merge *can* break a multi-class project's rule of at most one behavior per frame, because
that rule spans tracks: Alice labels mouse 0 frames 10-20 as grooming while an agent labels them
as rearing, and the two tracks merge cleanly. `jabs-cli labels check` and
`LabelDocument.validate()` report such frames when the document is `exclusive` (see the API), and
training already refuses them.

### Attribution model

#### Editor identity

`editor` is a stable, case-sensitive string of 1 to 128 Unicode characters with no control
characters and no leading or trailing whitespace, e.g. `gbeane`. OS user names, and the v1 `labeler`
values taken from them, therefore work as-is, with no normalization. A `labeler` that breaks the
rule, which only a hand-edited file should have, counts as missing in a migration (step 2), and
`migrated_from` keeps it as it was. The GUI, CLI, and API all resolve the current editor in one
order:

1. An explicit value (`--editor`, or an API argument).
2. The `JABS_EDITOR` environment variable.
3. For labels in an external store, the labeler ID the user confirmed for that store (ADR 0005,
   *Labeler identity*).
4. The **Labeler name** preference (new; shown in the status bar as *Labeling as gbeane*). It is
   saved in a Qt-free user file, `<user config dir>/jabs/editor.json`, not in `QSettings`, so
   `Editor.from_environment` in `jabs.io` reads the same value the GUI shows.
5. `getpass.getuser()`, which is what `Project.labeler` uses today.
6. The reserved editor `unknown`.

For Hub-backed projects, the editor is always the signed-in user's labeler ID in that project. Hub
accounts have no user name, so ADR 0005 asks Hub to provide one ID per project member.

**Hub user IDs.** A labeler ID is unique only within one Hub project: the same ID can be two
different people in two projects, and one person can label under two names. The header's optional
`editors` map ties names to Hub user IDs, so that the file itself says which account made each
label wherever it is read or copied. The Hub store adds the signed-in member's entry when it
saves, and Hub checks it (*Editors in JABS Hub*). Several names may map to one user ID, but a name
maps to only one. Runs keep the name: filters, `blame`, and the CLI select by name, and a file
without the map, or with names that have no entry, such as legacy labels or labels made in a
project folder, is just as valid. JABS never writes a user ID it did not get from Hub.

The same person can appear under different tokens, for example `gbeane` on a laptop and
`glen.beane` on the cluster. `JABS_EDITOR` prevents this, and
`jabs-cli labels reassign --from X --to Y` repairs it as an explicit, recorded operation.

#### Agents

`agent` matches `[A-Za-z0-9][A-Za-z0-9._@+:/-]{0,127}`. The recommended form is
`<tool>/<model-or-version>`, e.g. `claude-code/claude-opus-5-5` or `jabs-mcp/claude-opus-5-5`.
An agent writes with `Editor(user=<the person it acts for>, agent=<agent id>)`. The API has no
way to express an agent write without a person. `confirm()` and `EditOp.CONFIRM` raise `ValueError`
for an agent editor.

An agent's set, clear, or removal skips frames labeled by a person, meaning runs with no `agent`,
unless the caller passes `overwrite_human=True` (`--overwrite-human` in the CLI). Legacy runs count
as a person's, because they may be. Cleared frames are not labels, so an agent may label them. In a
multi-class project, a frame is skipped if a person labeled the identity with any behavior there.

The rule also holds when a person labels the frames while the agent is working. An agent's save
that conflicts is not merged: the edit is applied again to the labels as they are now (see *Storage
and concurrency*). A merge that does meet both kinds of label, such as a git merge of two branches,
keeps the person's (see *Three-way merge*).

The worst outcome is an agent silently writing as a person, because that is exactly what the
requirement exists to prevent. Writing `jabs-cli` commands therefore take `--agent` (or
`JABS_AGENT`). When they detect a known agent environment marker (Claude Code sets
`CLAUDECODE=1`, for example) and no agent is given, they refuse to write and ask for `--agent`, or
for `--as-human` to state explicitly that a person directed the edit. The GUI ignores `JABS_AGENT`,
because labels painted in it are a person's even when an agent launched it, and shows a warning if
the variable is set. Detection is best effort. It
catches the honest mistake, not a determined one.

#### Confirmation and the requirement's categories

| category in 3.7 | how it appears in the file |
|---|---|
| created by a person | run with `editor`, no `agent` |
| confirmed by a person | an agent run that the person re-wrote (any value-preserving write, e.g. *Accept* in the Bout Viewer), now a run with `editor`, no `agent`, and the agent's name in `proposed_by` |
| proposed by an AI assistant | run with `editor` (the person it acted for) and `agent` |
| edited by an AI assistant | run with `editor` and `agent`: the agent's write re-stamped only the frames whose value it changed |
| which person provided each human label | `editor` |
| unknown: converted from v1 and not written since | run with `legacy` |

A bout can span several runs, for example when an agent extended a person's bout. Bouts are
therefore not runs: `bouts()` joins neighboring runs with the same value whatever their editors,
so bout counts and durations match v1 blocks. A bout's attribution is the set of its runs'
editors, and the Bout Viewer shows a bout as *mixed* if they name more than one person or agent. A
confirmed proposal beside the same person's own label is not mixed.

`proposed_by` is set when a person's write keeps the value an agent proposed, and it stays for as
long as people's writes keep that value. A write that changes the value drops it, because the label
is then that person's own. A confirmed label is a human label everywhere: in filters, in training,
and for the rule that agents skip people's labels. `proposed_by` exists for counting and audits, so
that a paper can report how many labels an AI proposed and a person confirmed, also in a project
kept outside git and Hub. The cost is that a confirmed proposal stays a separate run beside frames
the person labeled directly.

#### What attribution is not

- **Not proof.** In a local project, anyone who can edit a text file can change `editor`. Blame
  records claims, much as git commit authors do. In a Hub-backed project the server checks them
  (see *Editors in JABS Hub*).
- **Not history.** The file records the *last* editor of each frame, including who cleared it.
  Earlier values and the time of each edit live in git or Hub history.
- **Excluding is not reverting.** If Bob overwrote Alice's frames, excluding Bob leaves those
  frames unlabeled rather than restoring Alice's labels (Alternative 11). ADR 0005's
  `labels rebuild` recovers them from git or Hub history when they are wanted.

### Hub document form

Hub stores a JSON object (Hub ADR-0015, Decision 2), not JSON Lines. The same document converts
losslessly into that form, with the same record objects:

```json
{"jabs_labels":2,"video":"video1.mp4","num_frames":108150,
 "runs":[{"behavior":"grooming","identity":0,"start":4048,"end":5048,"present":true,"editor":"gbeane"}],
 "annotations":[]}
```

The header's keys, `editors` included, are top-level keys of the object. `LabelDocument.to_dict()`
and `from_dict()` produce and read this form. A Hub annotation store
sends it, the local store writes JSONL, and nothing above the store can tell the difference.

### Editors in JABS Hub

This ADR asks Hub to check attribution, so that in a Hub-backed project it is more than a claim. Hub
compares a document `PUT` with the stored version. Every run and annotation that changed must name
the caller as `editor`, alone or with an `agent` acting for them. One that names someone else is
accepted in two cases only:

- **It was there before.** An earlier version of the document had the same value and attribution on
  those frames. That is what undo and `labels rebuild` (ADR 0005) put back.
- **The caller is a curator of the project.** `reassign`, renaming a behavior, remapping labels to a
  new pose, and importing a project's existing labels all rewrite runs that name other people.

The same rules cover the `editors` map. An entry for the caller's labeler ID must name the caller's
user ID, and an entry for anyone else must have been there before or come from a curator.

Anything else is rejected, with the runs at fault listed. Hub then has to read `runs` and
`annotations`, which is an exception to storing the document opaquely (Hub ADR-0015), so it needs a
decision there.

### Example: an agent proposes, a person confirms

gbeane has labeled frames 4048-4600 as grooming. An agent working for gbeane proposes that the
bout continues through frame 5048:

```diff
 {"behavior":"grooming","identity":0,"start":3828,"end":4045,"present":false,"editor":"gbeane"}
 {"behavior":"grooming","identity":0,"start":4048,"end":4600,"present":true,"editor":"gbeane"}
+{"behavior":"grooming","identity":0,"start":4601,"end":5048,"present":true,"editor":"gbeane","agent":"claude-code/claude-opus-5-5"}
```

gbeane reviews the proposal in the Bout Viewer and accepts it. It is now gbeane's label, and still
says where it came from:

```diff
-{"behavior":"grooming","identity":0,"start":4601,"end":5048,"present":true,"editor":"gbeane","agent":"claude-code/claude-opus-5-5"}
+{"behavior":"grooming","identity":0,"start":4601,"end":5048,"present":true,"editor":"gbeane","proposed_by":"claude-code/claude-opus-5-5"}
```

`bouts()` returns frames 4048-5048 as one bout, before and after.

`jabs-cli labels blame`, before the acceptance:

```text
$ jabs-cli labels blame <project> video1.mp4 --behavior grooming --identity 0 --frames 3800-5300
  3828-4045  not behavior  gbeane
  4048-4600  behavior      gbeane
  4601-5048  behavior      gbeane  via claude-code/claude-opus-5-5
```

## The `jabs.io.labels` API

The API is Qt-free and pose-free (callers pass identity masks as arrays) and depends only on
`jabs-core` and numpy, which `jabs-io` already requires. The GUI, `jabs-cli`, MCP servers, the Hub
client, and JABS-postprocess all use it. `TrackLabels` and `VideoLabels` in the root package
become thin adapters over it, and are eventually replaced.

### Package layout

```text
packages/jabs-io/src/jabs/io/labels/
├── __init__.py     # public API, re-exported below
├── model.py        # LabelValue, Editor, TrackKey, LabelRun, TimelineAnnotation, LabelEdit
├── track.py        # AttributedTrack: dense values + editor index, vectorized RLE, blame
├── document.py     # LabelDocument: one video's labels; queries and edits
├── filters.py      # LabelFilter, AgentPolicy: selection by provenance
├── codec.py        # canonical JSONL v2 encode/decode, validation, read_labels/write_labels
├── legacy.py       # v1 JSON reader (from_v1) and exporter (to_v1)
├── merge.py        # frame-level three-way merge
└── query.py        # project-level iteration, run tables, attribution summaries
```

`jabs.io.annotations` keeps the storage seam (`AnnotationStore`, `LocalAnnotationStore`), which
gains `LabelDocument` methods beside today's dict-level ones (see *Storage and concurrency*).

### Core types (`model.py`)

```python
class LabelValue(enum.IntEnum):
    """Per-frame label value; identical to TrackLabels.Label, which becomes an alias."""

    NONE = -1
    NOT_BEHAVIOR = 0
    BEHAVIOR = 1


@dataclass(frozen=True, slots=True)
class Editor:
    """Who set a label: the accountable person, and the agent if one acted for them."""

    user: str
    agent: str | None = None
    proposed_by: str | None = None  # the agent whose proposal this person confirmed
    legacy: bool = False  # converted from v1 and not written since; only from_v1 sets it

    @property
    def is_agent(self) -> bool: ...

    @classmethod
    def human(cls, user: str) -> Editor: ...

    @classmethod
    def agent_for(cls, *, agent: str, user: str) -> Editor: ...

    @classmethod
    def from_environment(
        cls, *, user: str | None = None, agent: str | None = None, store_user: str | None = None
    ) -> Editor:
        """Resolve the editor in the one documented order (see Editor identity), and the agent
        from JABS_AGENT. A caller with an external store passes that store's labeler ID."""


UNKNOWN_EDITOR: Final = Editor("unknown")


@dataclass(frozen=True, slots=True)
class TrackKey:
    behavior: str
    identity: int


@dataclass(frozen=True, slots=True)
class LabelRun:
    """A maximal span of one track's frames sharing a value and an editor."""

    behavior: str
    identity: int
    start: int  # inclusive
    end: int  # inclusive
    value: LabelValue  # NONE only for a cleared run, which is returned only on request
    editor: Editor  # for a cleared run, who cleared it


@dataclass(frozen=True, slots=True)
class Bout:
    """A maximal span of one track's frames sharing a value, whatever their editors.

    Bouts are what v1 blocks were, so counts and durations computed from them match today's.
    """

    behavior: str
    identity: int
    start: int  # inclusive
    end: int  # inclusive
    value: LabelValue
    editors: frozenset[Editor]  # more than one person or agent among them: a mixed bout


class EditOp(enum.StrEnum):
    SET = "set"
    CLEAR = "clear"
    CONFIRM = "confirm"  # re-stamp existing labels without changing them; people only


@dataclass(frozen=True, slots=True)
class LabelEdit:
    """One edit, as data. Agents and MCP tools send batches of these; Hub §10.1 events carry them."""

    op: EditOp
    behavior: str
    identity: int
    start: int
    end: int
    value: LabelValue | None = None  # required for SET


@dataclass(frozen=True, slots=True)
class EditResult:
    frames_changed: int
    frames_skipped: int  # labeled by a person, so an agent's write left them alone
    annotations_deleted: int = 0  # remove_where only


class LabelPatch:
    """An opaque copy of one identity's labels over some spans, from LabelDocument.capture.

    It holds Editor values, not indices into the document's editor table, which are valid only
    for that document in memory. BALE's undo loads the video again before restoring.
    """
```

### One track in memory (`track.py`)

`AttributedTrack` stores two dense arrays per `(behavior, identity)`: `values` (int8, as
`TrackLabels` does today) and `editor_index` (int16, an index into the document's editor table,
`-1` where never labeled). A cleared frame has the value `NONE` and the index of whoever cleared
it, so labels are always selected by `values`, never by `editor_index` alone. That is 3 bytes per
frame per track: about 10 MB for the worst case above. Every GUI operation is O(1) per frame or a
numpy slice, and run extraction is one vectorized pass.

```python
class AttributedTrack:
    @property
    def key(self) -> TrackKey: ...
    def values(self) -> npt.NDArray[np.int8]: ...  # read-only view
    def editor_index(self) -> npt.NDArray[np.int16]: ...  # read-only view
    def runs(self, *, include_cleared: bool = False) -> list[LabelRun]: ...
    def blame(self, frame: int) -> LabelRun | None: ...  # includes cleared runs
    def blame_range(self, start: int, end: int) -> list[LabelRun]: ...  # includes cleared runs
```

Edits go through the owning `LabelDocument`, which holds the editor table, so a track cannot be
mutated without an editor.

### One video (`document.py`)

```python
class LabelDocument:
    """All labels and timeline annotations for one video, with per-frame attribution."""

    @classmethod
    def new(cls, video: str, num_frames: int, *, exclusive: bool = False) -> LabelDocument: ...

    video: str
    num_frames: int
    pose: str | None  # the header's pose hash
    editor_ids: Mapping[str, str]  # the header's editors map: editor name -> Hub user ID
    # True in multi-class projects: at most one behavior per (identity, frame). A project
    # setting, not stored in the file; whoever loads the document passes it.
    exclusive: bool
    # Set by the store that loaded or last saved the document. Neither is part of its content.
    version: str  # the stored version it matches, or ABSENT
    base: LabelDocument | None  # an unchanging copy of that version, the base for merge3

    # ---- reading ----------------------------------------------------------
    def behaviors(self) -> list[str]: ...
    def identities(self, behavior: str | None = None) -> list[int]: ...
    def track(self, behavior: str, identity: int) -> AttributedTrack | None: ...
    def runs(
        self,
        behavior: str | None = None,
        identity: int | None = None,
        *,
        label_filter: LabelFilter | None = None,
        mask: npt.NDArray[np.bool_] | None = None,  # identity mask: the old masked "labels" view
        include_cleared: bool = False,
    ) -> Iterator[LabelRun]: ...
    def labels(
        self,
        behavior: str,
        identity: int,
        *,
        label_filter: LabelFilter | None = None,
        mask: npt.NDArray[np.bool_] | None = None,
    ) -> npt.NDArray[np.int8]:
        """Dense per-frame values; frames the filter rejects or the mask excludes read NONE."""
    def bouts(
        self,
        behavior: str | None = None,
        identity: int | None = None,
        *,
        label_filter: LabelFilter | None = None,
        mask: npt.NDArray[np.bool_] | None = None,
    ) -> Iterator[Bout]:
        """Join neighboring runs with the same value, after the filter and mask are applied.

        Used wherever v1 blocks were: to_v1, JABS-postprocess, BALE, and the summaries.
        """
    def blame(self, behavior: str, identity: int, frame: int) -> LabelRun | None:
        """The run holding the frame, or None if it was never labeled. A cleared run has value
        NONE, so callers can tell who set a label from who removed one."""
    def editors(self) -> dict[Editor, int]:
        """Labeled-frame count per editor, across all tracks."""
    def validate(self) -> list[str]:
        """Problems a line merge can leave: in an exclusive document, frames that are
        BEHAVIOR on more than one track of one identity."""

    # ---- editing: every write names its editor ----------------------------
    def set_label(
        self, behavior: str, identity: int, start: int, end: int,
        value: LabelValue, editor: Editor, *, mask: npt.NDArray[np.bool_] | None = None,
        overwrite_human: bool = False,
    ) -> EditResult:  # frames changed, and frames skipped because a person labeled them
        """A person's write re-stamps every frame; an agent's only frames whose value changes.
        An agent skips frames labeled by a person unless overwrite_human is set. The same
        applies to clear, apply, and remove_where.

        In an exclusive document, a BEHAVIOR write first removes the labels and markers on the
        identity's other tracks over the range, as the GUI's multi-class labeling does today, and
        leaves no markers there. A NOT_BEHAVIOR write raises ValueError (see below).
        """
    def clear(
        self, behavior: str, identity: int, start: int, end: int, editor: Editor,
        *, overwrite_human: bool = False,
    ) -> EditResult:
        """Remove labels and mark those frames as cleared by the editor."""
    def drop_unshared_clears(self, reference: LabelDocument | None) -> int:
        """Drop markers on frames with neither a label nor a marker in the reference. None means
        that the video is not in the last committed or synced version, so all of them go."""
    def confirm(self, behavior: str, identity: int, start: int, end: int, editor: Editor) -> int:
        """Re-stamp existing labels, not cleared runs, as the editor's, and name the agent of a
        confirmed proposal in proposed_by. Raises ValueError for an agent editor."""
    def capture(
        self, identity: int, spans: Sequence[tuple[int, int]], *,
        behaviors: Collection[str] | None = None,
    ) -> LabelPatch:
        """Copy the values and editors over the spans, for undo: of these behaviors, or of every
        behavior if None."""
    def restore(self, patch: LabelPatch, *, expected: LabelPatch | None = None) -> bool:
        """Put a captured patch back exactly, with its original editors and cleared runs. If the
        frames no longer hold `expected`, in values and editors, change nothing and return False.
        Behaviors the patch was not captured for are neither compared nor changed."""
    def apply(
        self, edits: Sequence[LabelEdit], editor: Editor, *, overwrite_human: bool = False
    ) -> EditResult:
        """Validate every edit first, then apply all of them; on any invalid edit, apply none."""
    def remove_where(
        self, label_filter: LabelFilter, editor: Editor, *, behavior: str | None = None,
        overwrite_human: bool = False,
    ) -> EditResult:
        """Clear every labeled frame whose editor the filter selects, e.g. one agent's proposals,
        and, unless a behavior is given, delete the timeline annotations it selects.
        `editor` is who is removing them, and is named on the markers. Raises ValueError for
        a filter that selects everything."""
    def reassign(self, old_user: str, new_user: str) -> int:
        """Rename a person on every run and annotation. Each keeps its agent, proposed_by, and
        legacy values, so this cannot turn an agent's label into a person's. The person's
        editors entry moves with them. Raises ValueError if both names have entries that name
        different user IDs."""
    def set_editor_id(self, name: str, user_id: str) -> None:
        """Record the Hub user ID of an editor name. Raises ValueError if the name already
        has another."""

    # ---- mechanical transforms: attribution preserved ---------------------
    def rename_behavior(self, old: str, new: str) -> None: ...
    def delete_behavior(self, behavior: str) -> LabelDocument: ...  # returns removed tracks for archiving
    def remap_identities(
        self,
        remap_bout: Callable[[Bout], Sequence[tuple[int, int, int]]],
        remap_annotation: Callable[[TimelineAnnotation], Sequence[TimelineAnnotation]],
    ) -> None:
        """Pose update. Each bout becomes (start, end, new identity) pieces, so it can split where
        its best-matching identity changes, as update-pose matches each block today. The pieces
        are then applied to the runs inside the bout, which keep their editors. Matching whole
        bouts means that who labeled a frame never affects which animal it goes to. Cleared
        spans are matched the same way. Each annotation becomes zero or more annotations."""
    def merge_from(self, other: LabelDocument, strategy: MergeStrategy) -> None:
        """Project merge. Cleared runs in `other` are not copied: to a strategy they are unlabeled
        frames. In an exclusive document, a BEHAVIOR label from `other` is not copied where another
        behavior is BEHAVIOR, since no strategy prefers one behavior over another. An annotation
        both hold is not copied: one with the same id, or, if either id is a `uuid5` made for an
        annotation without one, one with the same frames, tag and identity."""

    # ---- timeline annotations ----------------------------------------------
    def annotations(
        self, *, label_filter: LabelFilter | None = None
    ) -> list[TimelineAnnotation]: ...
    def upsert_annotation(self, annotation: TimelineAnnotation, editor: Editor) -> None:
        """Raises AgentEditError if an agent changes an annotation a person made."""
    def delete_annotation(self, annotation_id: str, editor: Editor) -> bool:
        """Raises AgentEditError if an agent deletes an annotation a person made."""
    def confirm_annotation(self, annotation_id: str, editor: Editor) -> None: ...  # people only

    # ---- serialization (see codec.py / legacy.py) --------------------------
    def to_dict(self) -> dict[str, Any]: ...  # Hub document form
    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> LabelDocument: ...
```

Mechanical transforms and `reassign` treat cleared runs like any other run: they move with their
track, and their editor is kept or renamed the same way. `Project.archive_behavior` stores the
documents that `delete_behavior` returns, in the Hub document form, so an archive keeps attribution.
It deletes through `edit_labels`, and archives what `delete_behavior` returned in the attempt that
was saved, so labels saved meanwhile are archived too. `Project.rename_behavior` also renames
through `edit_labels`.

**"Not behavior" in a multi-class project.** `set_label` and `apply` raise `ValueError` for
`NOT_BEHAVIOR` in an exclusive document. "Not walking" does not say which class the frames belong
to, since the animal could be running, so turning it into the background class would invent a
label. A caller that means the background labels the reserved `"None"` behavior. The GUI's
negative-label button already does exactly that in a multi-class project, and keeps doing it.
`NOT_BEHAVIOR` runs from before a project was switched to multi-class stay valid and are kept. One
beside another behavior's `BEHAVIOR` on the same frame is not a clash for `merge3` or `validate()`:
it does not contradict that label, and multi-class training reads only `BEHAVIOR` frames.

### Selecting by provenance (`filters.py`)

Each use in the requirement (training, Bout Viewer review, papers, audits) is a filter over
editors:

```python
class AgentPolicy(enum.StrEnum):
    INCLUDE = "include"  # people's labels and agents' proposals
    EXCLUDE = "exclude"  # only human-created or human-confirmed labels
    ONLY = "only"  # only agent proposals (isolate an AI's work)


@dataclass(frozen=True, slots=True)
class LabelFilter:
    users: frozenset[str] | None = None  # None: every person
    exclude_users: frozenset[str] = frozenset()
    agents: AgentPolicy = AgentPolicy.INCLUDE
    only_agents: frozenset[str] | None = None  # set: select only runs made by these agents
    exclude_agents: frozenset[str] = frozenset()
    legacy: bool = True  # False: drop runs converted from v1 whose author is unknown
    exclude: LabelFilter | None = None  # reject everything this nested filter selects

    def accepts(self, editor: Editor) -> bool: ...
    def to_dict(self) -> dict[str, Any]: ...  # recorded in classifiers and training exports
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LabelFilter: ...
```

A run is accepted only if it passes every field. `only_agents` therefore rejects runs made by
people, whatever `agents` says, so `remove_where(LabelFilter(only_agents={...}), editor)` cannot
touch their labels. Combining it with `agents=EXCLUDE` raises `ValueError`.

`exclude_users={"bob"}` also excludes agent proposals made on Bob's behalf, because Bob is
accountable for them. To exclude only the agent runs made for Bob, nest the selection:
`LabelFilter(exclude=LabelFilter(users={"bob"}, agents=AgentPolicy.ONLY))`. Passing
`LabelFilter(users={"bob"}, agents=AgentPolicy.ONLY)` itself selects exactly those runs, which
suits `remove_where` but, as a training filter, would train on nothing else; `exclude_agents` drops
an agent's runs for every person. Filters select labels. Excluding whoever cleared a frame does not
bring its label back, because the file no longer holds it. A filter is applied per frame as a
lookup over the editor table followed by one vectorized mask over `editor_index`.

**Training leaves out unconfirmed AI labels by default.** `LabelFilter()` itself accepts every
label, which suits reading and summaries. Everything that fits or scores a model on labels
(training, cross-validation, `export-training`, `evaluate`, and BALE's own models) uses
`LabelFilter(agents=AgentPolicy.EXCLUDE)` unless told otherwise, so an agent's proposal counts only
once a person has confirmed it. The same filter decides the label counts that enable training and
the number of cross-validation splits. No existing project changes: migrated labels have no `agent`,
so none of them is left out. A project that labels in bulk with agents on purpose includes them with
one option.

Labels must never be left out silently. The training dialog, the CLI output, the training report,
and the metadata saved with the classifier and in MLflow all give the number of frames and bouts
that people labeled, that people confirmed from an agent's proposal, that are unconfirmed AI labels,
and that are `legacy`, and say which were used. A v1 label written by an AI under a person's name
cannot be told apart after migration, so the dialog also offers leaving out `legacy` runs
(`legacy=False`).

One `LabelFilter`, the project's, is used by everything a training run reads, so that an unconfirmed
label cannot reach a model by another way:

- both feature collections of cross-validation, for the folds and for the final model;
- `Project.counts` where it enables training or is reported as what was trained on;
- `Project.labeled_identities`, which decides whose features are extracted;
- the ground truth that postprocessed predictions are scored against; and
- BALE's own models, clusters and feature scales. BALE still lists an agent's proposals, and scores
  them with models that have not learned from them. A bout that joins a person's frames and an
  agent's counts as the person's if at least half of its frames are.

### Project-level queries (`query.py`)

```python
def iter_runs(
    store: AnnotationStore,
    *,
    videos: Iterable[str] | None = None,
    behaviors: Iterable[str] | None = None,
    label_filter: LabelFilter | None = None,
    include_cleared: bool = False,
) -> Iterator[tuple[str, LabelRun]]: ...


def runs_table(store: AnnotationStore, **selection: Any) -> dict[str, npt.NDArray[Any]]:
    """Columnar runs: video, behavior, identity, start, end, present, editor, agent, proposed_by,
    legacy.

    Labels only. With include_cleared=True, cleared runs are added and a `cleared` column tells
    them apart.

    Ready for pandas.DataFrame(...) or pyarrow.table(...) without adding either as a dependency.
    """


def annotations_table(store: AnnotationStore, **selection: Any) -> dict[str, npt.NDArray[Any]]:
    """Columnar timeline annotations: video, id, identity, start, end, tag, editor, agent,
    proposed_by, legacy."""


def attribution_summary(store: AnnotationStore, **selection: Any) -> dict[str, npt.NDArray[Any]]:
    """Per (behavior, editor, agent, proposed_by, legacy): videos, labeled frames, behavior frames,
    and bouts.

    Bouts come from bouts(). A bout counts toward every editor with frames in it, and mixed
    bouts are also counted on their own row, so per-editor bout counts can sum to more than
    the total.
    """
```

**Label counts.** A v1 file holds the labels twice, so `Project.load_counts` gets both of its counts
without opening the pose file. A v2 file holds them once:

- **Counts that need no pose** come from the document alone: whether a video is labeled, and the
  notices about videos that are skipped. A video whose pose is unusable is still counted, so it
  never looks unlabeled.
- **Counts that leave out frames where the identity is missing**, such as the ones that enable
  training, need the identity mask. They are cached in `jabs/cache/` by the label file's hash, the
  pose file's own hash and converter revision, and the `LabelFilter`, so that opening a project
  opens pose files only for videos that changed. The pose hash would not do here, because it does
  not cover the mask. For a video whose pose is unusable, or is not the one the labels were made
  against, these counts are unknown. `load_counts` reports them as zero, so the video does not help
  to enable training, which leaves it out, and the user is told which videos these are and why.
  Nothing else may take that zero to mean that the video has no labels.

**Pruning** deletes a video, its pose file and its labels, so it asks only the document, never a
count, and no label filter applies. A video stays if it has a label, whoever or whatever made it.
That includes labels of a video whose pose is unusable or does not match, and labels of a behavior
the project does not have, such as a misspelled one. A video whose label file cannot be read stays
too. Only leftover labels of the reserved `"None"` class in a binary project do not keep a video.

These functions back `jabs-cli labels summary`, the training dialog's counts, the classifier's
recorded training provenance, and MCP's `label_summary` tool. `labels summary` also counts timeline
annotations per editor and agent.

### Three-way merge (`merge.py`)

```python
@dataclass(frozen=True, slots=True)
class MergeConflict:
    track: TrackKey
    start: int
    end: int
    ours: LabelRun | None
    theirs: LabelRun | None
    other_track: TrackKey | None = None  # two behaviors clashed: the one that was not kept


@dataclass(frozen=True, slots=True)
class AnnotationMergeConflict:
    annotation_id: str
    base: TimelineAnnotation | None
    ours: TimelineAnnotation | None  # None: deleted on our side
    theirs: TimelineAnnotation | None  # None: deleted on their side


@dataclass(frozen=True, slots=True)
class PoseMergeConflict:
    """The two sides may number the animals differently, so nothing was merged."""

    ours: str | None  # None: that side's header has no pose hash
    theirs: str | None
    ours_frames: int
    theirs_frames: int


@dataclass(frozen=True, slots=True)
class EditorMergeConflict:
    """The two sides' editors maps give one name different Hub user IDs."""

    name: str
    ours: str
    theirs: str


@dataclass(frozen=True, slots=True)
class MergeResult:
    document: LabelDocument  # conflicts resolved as described below
    conflicts: list[
        MergeConflict | AnnotationMergeConflict | PoseMergeConflict | EditorMergeConflict
    ]


def merge3(
    base: LabelDocument | None,
    ours: LabelDocument,
    theirs: LabelDocument,
    *,
    assume_same_pose: bool = False,
) -> MergeResult:
    """Three-way merge of labels (per frame) and timeline annotations (per id).

    Labels, over (value, editor) pairs: for each frame, if ours == base take theirs; if
    theirs == base take ours; if ours == theirs take it; otherwise record a conflict. If a person
    set or cleared the frame on one side and an agent on the other, the person's is kept, and
    otherwise ours. Legacy runs count as a person's. Vectorized per track. A cleared frame is a
    value of its own here, distinct from one that was never labeled, so clearing against changing
    is a conflict, and so is clearing against a label when base is None. If both sides cleared the
    frame, it is not a conflict: a person's marker is kept over an agent's, and otherwise the one
    whose (user, agent) sorts first, so that the result does not depend on which side is ours.

    If either side is exclusive, a frame that then is BEHAVIOR on two tracks of one identity is one
    conflict between both tracks. A person's label is kept over an agent's, then ours over theirs,
    and then, if one side already had both, the behavior that sorts first. The other label is
    removed without a marker. Then, without a conflict, each frame keeps at most one marker per
    identity: none where any track is BEHAVIOR, and otherwise a person's over an agent's, then the
    one whose (user, agent, behavior) sorts first.

    Annotations, keyed by id: added on one side, kept; deleted on one side and unchanged on the
    other, deleted; changed on one side, that change; changed differently on both sides, a
    conflict resolved to ours; changed on one side and deleted on the other, a conflict that
    keeps the changed annotation.

    If one side is the same as base, the other is the result, whatever their poses. Otherwise, if
    ours and theirs name different poses, or only one of them names a pose, or their frame counts
    differ, identity 0 may be a different animal in each. Nothing is merged then: the result is
    ours, with one PoseMergeConflict covering the whole document, and the caller decides which side
    to keep. Two documents without a pose hash are merged. assume_same_pose=True merges in spite
    of the hashes, for a user who has confirmed the pose. It does not allow different frame counts.

    The editors maps are joined, then cut down to the names the merged document uses. A name
    that the two sides map to different user IDs is an EditorMergeConflict, resolved to ours.

    base=None means an empty document (no labels, no annotations), so two first saves of a
    never-labeled video merge as two sets of additions. If both sides have moved to a pose or a
    frame count other than base's, identity 0 may be a different animal in base, so they are merged
    as if base were None.

    The result is exclusive if either side is. Its pose hash is ours, or theirs if ours has none,
    also when assume_same_pose merges two different hashes. Raises ValueError if the two sides
    are for different videos.
    """
```

Because the merge works per frame, it resolves what a line-based git merge cannot: neighboring
bouts of one track, and runs added at the boundary between two behaviors' blocks. It has three
uses: the local store's compare-and-swap (below), the git merge driver, and Hub's conflict
handling, where it replaces whole-document last-write-wins for disjoint edits (Hub plan §4.8,
post-MVP).

A merge cannot see that a behavior was renamed. If one side renames `groom` to `grooming` while the
other adds a `groom` bout, the merged file has both. Opening a project and `labels check` therefore
report labels whose behavior the project does not define, and offer to rename or add it.

The git merge driver is part of the core plan. Git does not version merge-driver definitions, so
`jabs-cli labels git-setup` registers `jabs-cli labels git-merge-driver %O %A %B %P` as
`merge.jabs-labels.driver` in the clone's git config, and migration's `.gitattributes` maps
`*.jsonl` to it. Git passes the first three as temporary files with no extension, so the driver
reads them as JSONL whatever their names. An empty `%O` means that both sides added the file, and is
`base=None`. `%P` is the file's path in the repository. The driver uses it to find the project or
store and learn whether it is multi-class, and refuses to merge if it cannot. The driver writes the
merged file to `%A`. On genuine conflicts it exits non-zero and prints the conflicting frame ranges
and annotation ids, leaving a valid file with each conflict resolved as `merge3` describes. A clone
without the driver registered falls back to git's line merge.

### Codecs (`codec.py`, `legacy.py`)

```python
def read_labels(path: Path, *, exclusive: bool = False) -> LabelDocument:
    """Read a v2 file, or a v1 file through from_v1, told apart by content and not by name.

    Raises FileNotFoundError if there is no file, and LabelFormatError if it is neither. A caller
    that needs a v1 file's MigrationReport calls from_v1 itself.
    """

def write_labels(path: Path, document: LabelDocument) -> None:
    """Atomic canonical v2 write (unique temp file + replace, as write_document does today)."""

def encode_jsonl(document: LabelDocument) -> str: ...
def decode_jsonl(
    text: str, *, source: str | None = None, exclusive: bool = False
) -> LabelDocument: ...

def from_v1(
    document: Mapping[str, Any], *, assume_editor: Editor | None = None, exclusive: bool = False
) -> tuple[LabelDocument, MigrationReport]:
    """Convert a v1 document; the report lists every clip, overlap, and drop (Migration step 2)."""
def to_v1(
    document: LabelDocument, *, identity_masks: Mapping[int, npt.NDArray[np.bool_]] | None = None
) -> dict[str, Any]:
    """Export v1 JSON from bouts(), with masked `labels`, for tools that still read it."""

class LabelFormatError(ValueError):
    line: int | None
```

The encoder keeps a cache of encoded lines per track, invalidated by edits to that track. A GUI
save therefore re-encodes only the track the user just edited and concatenates the rest.

### Storage and concurrency (`jabs.io.annotations`)

`AnnotationStore` keeps its dict-level methods and gains two for v2:

- **`load_labels` / `save_labels` take a `LabelDocument`**, used when the project's `label_format`
  is 2. For an external store, the format comes from the store's own manifest (ADR 0005), because
  several projects can share the store. Each store chooses its own encoding: JSONL locally,
  `to_dict()` for Hub. A v1 project keeps today's dict-level `load_document` / `save_document` path
  unchanged until it migrates. `Project` still builds the v1 dict from `VideoLabels` with the
  pose's identity masks, external identities, and metadata, so v1 files stay correct for
  JABS-postprocess. The dict path, and its last-write-wins behavior, is removed when v1 support is.
  On a v2 project the dict methods raise an error. `ensure_local` returns the `.jsonl` path, which
  feature-loading workers open with `read_labels`.
- **A store knows its project.** It is created with the project's format and with whether the
  project is multi-class, and `Project` tells it when the mode changes. `load_labels(video)` can
  then set `exclusive`, and returns None for a video without a document.
- **Its errors are not `OSError`s.** `AnnotationConflict`, `LabelStoreBusy`, and `PoseConflictError`
  derive from `AnnotationStoreError`, a `RuntimeError` in `jabs.io.annotations`, and so does
  `AgentEditError` in `jabs.io.labels`. Existing code treats an `OSError` as a disk failure.
- **The v2 version is an opaque `str` token.** For the local store it is the SHA-256 of the
  file's bytes; for Hub it is `str(version)`. A video with no document has the version
  `ABSENT`, a constant distinct from every content token.
- **The token belongs to the loaded document, not to `Project`.** `load_labels` sets `version` and
  `base` on the document it returns. `save_labels(document)` raises
  `AnnotationConflict(current=<document or None>, version=<token>)` when the stored version is no
  longer `document.version`. With `ABSENT`, that means the file now exists. A successful save
  updates both. The main window, BALE, and the Bout Visualizer can hold the same video at the same
  time, loaded at different times, so one token per project would let each of them overwrite the
  others' edits. `save_labels(document, unconditional=True)` skips the check, and is used only by
  migration and `labels check --fix`.
- **Every JABS save names its pose.** A document without a pose hash gets one before it is saved or
  merged, so in practice only files from other tools lack it, and a merge does not stop over a hash
  that JABS could have written. JABS replaces one hash with another only when it remaps the labels.
  Saving a document that names a pose other than the loaded one raises `PoseConflictError`, unless
  the user has overridden the mismatch. Whatever stands in for a pose when labels are saved, such as
  BALE's `_AnnotationPoseProxy`, needs `data_hash` too. A save that has no pose, for example a
  rename in a video whose pose is unusable, keeps the hash that is there.
- **The local check-and-replace is locked.** Reading the current hash, comparing it, and the
  `replace` all happen while the writer holds `<stem>.jsonl.lock`, and it removes the lock after the
  replace. The lock holds a random token, the host, the pid, and an id of the machine or container
  that the pid belongs to. The writer puts them in a temporary file in the same directory and then
  creates the lock from it with `os.link`, which fails if the lock exists. The lock therefore never
  exists without its contents. Where hard links are not supported, the lock is created with `O_CREAT
  | O_EXCL`, and one that is still empty counts as held. An empty lock has no token, so a waiting
  writer goes by its modification time instead. Both are atomic on local filesystems and on NFSv3
  and later. On a filesystem where neither is, two simultaneous writers can still lose one of the
  writes. Such filesystems are not supported for concurrent editing.
- **A busy lock is not a conflict.** A writer that cannot take the lock within one second raises
  `LabelStoreBusy`, and nothing is merged. The GUI keeps the edit in memory and shows *Labels not
  saved*. A timer in the GUI's own thread tries again, without waiting for the lock, and each
  attempt saves the labels as they are by then. No second thread reads labels that are still being
  edited. Until a save succeeds, the video is not loaded again from disk, and other windows are not
  told of the change, because they read it from there. Switching video or project, training,
  exporting, pruning, and closing JABS first save the labels. If the lock is still held, training,
  exporting and pruning do not start, since they read the label files. Switching and closing let the
  user try again, or have the labels written to `jabs/label-conflicts/`. An action in BALE or the
  Bout Visualizer that changes several videos saves each in turn, and lists any it could not save.
  CLI commands retry for up to a minute and then fail.
- **Stale locks.** A save holds the lock for well under a second. A lock is stale if its process is
  gone, or if a waiting writer has seen the same token in it, or the same empty file, for 30 seconds
  by its own monotonic clock. Whether the process is gone is only looked up on the same machine and
  in the same container, which can share a host name with others. Clocks on different hosts are
  never compared. That time is counted across retries, so both the GUI and the CLI wait long enough
  to notice. It starts over while there is a `.reclaim` file (see below), because the lock's owner
  can't renew the lock then.
- **Breaking a stale lock.** The writer first creates `<stem>.jsonl.lock.reclaim`, in the same way
  as the lock. It then reads the lock again, deletes it only if it is still the one judged
  stale, deletes the reclaim file, and competes for the lock like any other writer. Only one writer
  at a time can be deciding, so a slower one finds a different token and leaves the new lock alone.
  A reclaim file left by a crash is never broken automatically: `LabelStoreBusy` names it, so that
  the user can delete it.
- **A writer that lost its lock does not save.** A process can be suspended for longer than 30
  seconds, for example when a laptop sleeps. Just before the replace, and before removing the lock,
  a writer checks that the lock still holds its own token. If not, it starts the save again. If the
  lock can't be read, because Windows refuses or a network drive fails, it still counts as the
  writer's own until held for 30 seconds: nobody breaks a running program's lock before seeing it
  for that long. What remains uncovered is a writer that is suspended, or wakes, in the instant
  between one of these checks and the step right after it.

What happens after `AnnotationConflict` depends on what the writer holds:

- **An open document** (the main window, BALE, and the Bout Visualizer) is merged.
  `Project.save_annotations` runs `merge3` with the in-memory document as ours, the stored one as
  theirs, and the document's own `base`, which is the document **as last loaded or saved**, or None
  if there was none. Using the document as first loaded would be wrong: a label added, saved, and
  then cleared in one session would look untouched on our side and come back. The result is saved
  against the new token.
- **An edit** (`jabs-cli`, MCP tools, and every agent) is applied again. `edit_labels` runs the edit
  on the stored document and saves that, up to five times. It never merges, so an agent's edit skips
  the frames a person labeled in the meantime and reports them, exactly as if the person had been
  first.
- **An undo or redo** in BALE or the Bout Visualizer is applied again, like an edit. `restore` runs
  on the stored document with the same `expected`. If that returns False, someone has changed the
  frames since, and the undo is refused and the user told. It is never merged, because `merge3`
  resolves a clash between two people to ours, which would overwrite the other person's work. A busy
  lock is reported as such, and the undo can be tried again.
- **A `PoseMergeConflict`** never resolves to the in-memory document. The stored labels may just
  have been remapped by `update-pose`, and saving over them would undo that. JABS writes the
  in-memory document to `jabs/label-conflicts/`, and `save_annotations` raises `PoseConflictError`.
  The window that made the edit loads the video's pose and labels again, and tells the user.

```python
def edit_labels(
    store: AnnotationStore,
    video: str,
    edit: Callable[[LabelDocument], EditResult],
    *,
    new_document: Callable[[], LabelDocument] | None = None,
) -> EditResult:
    """Load a video's labels, change them, and save them, starting again after a conflict.

    `edit` changes the document it is given and may be called more than once. `new_document` makes
    the document for a video that has none, because its frame count and pose hash come from the
    pose file. Raises AnnotationConflict if the fifth attempt conflicts too.
    """
```

`save_annotations` returns the saved document, which can hold labels merged from someone else. It
returns nothing today, so each caller has to change to continue from the returned document: the main
window, BALE and the Bout Visualizer (through `bale/relabel_guard.py`), project merge, and
`update-pose`.

Genuine conflicts in an open document resolve as `merge3` describes: to a person's label over an
agent's, and otherwise to the GUI's version. The other version is written to
`jabs/label-conflicts/<video>-<timestamp>.jsonl` for review, the same "never block, never lose"
approach as Hub plan D23.

The GUI checks the open video's file every few seconds and reloads it if its token changed, so an
agent's proposals appear without reopening the video. A reload checks the pose hash too, so labels
that `update-pose` has remapped are never shown or edited on the old pose. The GUI polls because
file-change notifications generally do not report another machine's writes on a network filesystem,
and `QFileSystemWatcher` stops watching a file that is replaced, as every save does.

### Surfaces built on the API

- **GUI.** `Project.labeler` becomes `Project.editor: Editor`, and every label action passes it. The
  timeline gains an optional attribution overlay (agent runs hatched, editors color-coded, cleared
  frames marked so that they cannot be mistaken for labels), and the Bout Viewer and BALE gain
  editor and agent filters, *Accept proposals*, and *Remove proposals by agent*. BALE's undo and
  redo use `capture` and `restore`, and so does the Bout Visualizer, which has its own undo stack of
  the same kind. Today they repaint the old values, which would attribute other people's labels to
  whoever pressed Undo. They pass what the edit left behind as `expected`, so that an undo never
  removes someone else's later work. In a binary project they capture only the behaviors the edit
  names, so an agent's proposal for another behavior on the same frames neither blocks the undo nor
  is changed by it. In a multi-class project an edit can remove any other class, so they capture
  every behavior. If the save of an edit was merged with labels someone saved meanwhile, its patches
  are captured again: `expected` from the merged labels, and what undo puts back from the other
  person's. An edit whose save was refused is not added to the stack. Their existing promote and
  relabel actions are human actions and attribute to the user. The training
  dialog shows frame counts per editor and agent. It offers *Include unconfirmed AI labels*, which
  is off by default, and an editor filter, and the trained classifier records the resulting
  `LabelFilter` next to its training metadata, as JSON, because a filter can hold another one. The
  session log names the editor and agent of each action. Anything that caches labels, or results
  that depend on them, uses the document's version and the filter in its key, and anything that
  looks for changed labels compares attribution as well as values. Otherwise confirming a proposal,
  which changes no value, would look like nothing had happened.
- **CLI.** A new `jabs-cli labels` group:
  - *Reading:* `list`, `blame`, `summary`, and `export --format {v1,jsonl,csv}`. `list` prints
    bouts, or runs with `--runs`, filtered by video, behavior, identity, editor, and agent. It adds
    cleared runs with `--include-cleared`.
  - *Changing labels:* `set` and `clear` for one span, `apply` for many, and `remove`, `confirm`,
    and `reassign`. `set` and `clear` take `--video`, `--identity`, `--behavior`, `--start`, and
    `--end`, and `set` also takes `--value {behavior,not-behavior}`.
  - *Files:* `migrate`, `check [--fix]`, `git-setup`, and `git-merge-driver`.

  `apply <project> --edits FILE` reads a JSON or JSONL list of `LabelEdit` records, each with a
  `video` key. It is the counterpart of MCP's `propose_labels`, so an assistant proposing dozens of
  bouts makes one call. Every edit is checked first, and any invalid one stops the command before
  anything is saved. Each video is then saved on its own, all of its edits or none. If one fails,
  the output says which videos were saved.

  Without these commands, an assistant that works through the CLI would have no attributed way to
  add a label, and would go on writing as the person who started it.

  The API does not open pose files, so `set`, `clear`, and `apply` check every identity and frame
  range against the video's pose file. For a video without labels they make a new document with the
  pose's frame count and hash. In a multi-class project they refuse `not-behavior` and point to
  `--behavior None`.

  Every command except `git-merge-driver` takes `--json`. Every command that changes labels takes
  `--editor`, `--agent`, and `--overwrite-human`, follows the rules under *Agents*, and prints how
  many frames it changed and skipped.

  `export-training`, `cross-validation`, and `evaluate` take `--exclude-editor`, `--only-editor`,
  `--agents {include,exclude,only}`, where `exclude` is the default, and `--exclude-legacy`. They
  print the counts described in *Selecting by provenance*.
- **MCP.** Tools are thin wrappers over the same functions: `get_labels`, `blame`, `label_summary`,
  `propose_labels` (always attributed as an agent: the agent id comes from server configuration,
  the person from configuration or the request), and `remove_labels`. The ones that write use
  `edit_labels`. The MCP server itself is out of scope for this ADR. The API makes it a thin layer.

## Migration

0. **Prerequisite.** Everything that reads label files by path, or reads the v1 dict, moves to the
   store and `LabelDocument` before any project can migrate. When this is done, nothing outside
   `jabs.io` opens a file in `jabs/annotations/` or `jabs/labels/` or looks up a key of the v1 dict,
   and a test fails if something does. The full list of callers is kept with the implementation,
   since it changes with the code. These are the ones that would go wrong without an error, or that
   need more than a new call:
   - `Project.__init__`, which creates the project's directories, `jabs/annotations` among them,
     before it reads `project.json`. On a migrated project that path is a file, so the new version
     would fail to open it just as older ones do (step 4). It has to read `label_format` first, and
     create only the directories that format uses;
   - `update-pose` and `update-labels`, which build `<video>.json` paths themselves (Hub plan
     §4.4.1). On a migrated project, `update-pose` would swap the pose files and leave the labels
     on the old identities, with no error;
   - the feature-loading workers (`parallel_workers.py`), which parse the file as one JSON
     document, so training would fail;
   - code that reads the `labels` and `unfragmented_labels` keys: `Project` (label counts, archive,
     behavior rename and delete), `project_merge.py`, `behavior_search/`, `bale/` (bout and
     prediction extractors, comment tags, screener), and `continuum/cohort.py`. Some of these would
     report no labels and no error;
   - `classifier/mlflow_logging.py`, which logs a run without its `annotations.zip` when
     `jabs/annotations` is not a directory, and pruning, which uses the annotation file's path;
   - `_KNOWN_SIDE_EXTS` in `bale/bout_extractor.py`, which needs `.jsonl`;
   - `MergeStrategy`, which `LabelDocument.merge_from` needs. It is defined in the root package
     (`project/project_merge.py`), which `jabs-io` cannot import, so it moves to `jabs-core`;
   - `Project.rename_behavior`, which changes classifiers and predictions before it saves labels. A
     v2 save can fail with `LabelStoreBusy` or `AnnotationConflict`, so labels are saved first. A
     rename or archive that stopped part way can be run again: a video that has labels only under
     the new name counts as done, and only one with labels under both names is refused. Today the
     second run fails on the first video that was already renamed.
1. **Detection.** `project.json`'s `"label_format"` (absent means 1) chooses the format. A v2
   project reads and writes only `jabs/labels/<stem>.jsonl`, and a v1 project only
   `jabs/annotations/<stem>.json`. New projects start at 2. The one exception is a project with a
   `jabs/labels/` directory but no `"label_format": 2`: its migration was interrupted, or an older
   session rewrote `project.json`, and step 3 describes how it is finished. Any other value, such as
   a higher number or a string, is an error that names the value and asks for a newer JABS. It is
   never read as 1, which would show the project as unlabeled. In the same way, a release that
   supports format 2 but not external stores refuses a project whose `project.json` has a
   `label_store` key (ADR 0005), because the labels are somewhere it cannot look.
2. **Conversion** (`from_v1`). Runs are rebuilt through the dense per-frame arrays, exactly as
   `TrackLabels.load` reads a v1 file today: from `unfragmented_labels`, or `labels` for files that
   predate it; where v1 blocks overlap the later block wins; and frames past `num_frames` are
   clipped. Frames before 0 are clipped too. Today a negative start counts from the end of the
   video, as Python slices do. A block that is reversed or whose frames are not integers is dropped.
   Timeline annotations are clipped to the video in the same way, and one with no frame in it is
   dropped. Entries that today's loader skips, such as one with an invalid tag, are dropped, and so
   is an unknown field that holds `NaN` or an infinity. An identity the loader cannot read is kept
   in `extras` as `raw_identity`, as today. The returned `MigrationReport` lists every overlap,
   clip, and drop per video, and any `labeler` that is not a valid editor, and `labels migrate`
   prints it. Attribution is the file's `labeler` if it is a valid editor, otherwise
   `--assume-editor`, otherwise `unknown`. Every converted run and annotation is marked `legacy`,
   because a v1 label written by an AI under a person's name cannot be told apart, and filters and
   `blame` can select them. The header records `migrated_from`. The masked `labels`,
   `external_identities`, and `metadata` are dropped, since each is recomputed from its source. An
   annotation keeps its own `id`, without surrounding whitespace, if that is not empty and not
   already used. Otherwise it gets a deterministic one: a `uuid5` in the namespace
   `a43690c5-4e7b-51b9-8754-90477fb09351` of the text `<video>\n<fields>\n<n>`. `<fields>` is the
   v1 entry as read, before any field is checked or dropped, without its `id`, as
   `json.dumps(fields, sort_keys=True, ensure_ascii=False, separators=(",", ":"))`. `<n>` counts
   the earlier entries in the file with the same `<fields>`, from 0, and goes up by one while the
   id it gives is in use. The namespace and this rule never change once released, and a test pins
   the ids they give. The report lists every annotation whose own id was used twice. Today's loader
   gives annotations without an id random ones, so migration does not use it. Separate migrations
   of the same project, and repeated reads of an unmigrated file, therefore assign the same ids.
3. **Trigger.** Migration is explicit, project-wide, and one time, because older JABS cannot read
   v2. The GUI offers it once when opening a v1 project, and `jabs-cli labels migrate <project>
   [--assume-editor NAME]` does the same from the CLI.

   One session at a time can migrate or recover a project. It holds `jabs/.migrate.lock` from
   before step 1 until after step 5, by the rules for a label file's lock (*Storage and
   concurrency*). A migration can take longer than the 30 seconds after which a lock counts as
   stale, so the session puts a new token in it every few seconds. Before each renewal and each
   step, it checks that the lock is still its own. If it is not, for example after the computer
   slept, the session stops without touching the lock, and whoever holds it recovers the migration.
   A renewal holds the lock's `.reclaim` file, which a writer must hold to break a stale lock, so a
   renewal and a break cannot interleave. Any other session that opens the project meanwhile waits,
   and says that the project is being migrated. No v2 label can therefore be saved before step 5 is
   done. The steps are:
   1. Convert every video into `jabs/labels.staging/`, record each v1 file's hash in
      `jabs/migration-v1.json`, and validate all of it. Any failure stops here and changes nothing.
   2. Rename the staging directory to `jabs/labels/`. **This is the point of no return.**
   3. Move `jabs/annotations/` to `jabs/archive/annotations-v1-<UTC time>-<random>/`, and write the
      `jabs/annotations` file in its place. An older JABS version can create the directory again in
      between. It is then moved to the archive in the same way, and the file is written after that.
   4. Compare the archived files with the recorded hashes. Convert again any that differ or are not
      in the record, because another session saved them in the meantime, and list them in the
      report. If a video is in more than one archived directory, the newest counts.
   5. Write `"label_format": 2`, and delete the hash record.

   An interrupted migration is recovered when the project is next opened, before anything creates
   directories. If only `jabs/labels.staging/` exists, it is deleted with the hash record, and the
   project is still v1. If `jabs/labels/` exists, the remaining steps are run, and a
   `jabs/annotations/` directory that an older version created in between is handled as in steps 3
   and 4. The v2 labels are in place before the v1 labels move, so a project never opens without
   labels. If the hash record is already gone, only `label_format` needs restoring.

   A session that still has the project open as v1 checks for `jabs/labels/` before each save. If
   it is there, the session does not save, keeps the edit in memory, and asks the user to reopen
   the project. An older JABS version gets an error, because it cannot write into a file. Until a
   project is migrated, JABS keeps reading and writing v1, records no attribution, and says so in
   the status bar.
4. **Older JABS on a migrated project** fails to open it, because `jabs/annotations` is a file.
   This matters because a project that only *looks* unlabeled invites harm: Prune would offer to
   delete its videos, and people would label it again. Every sampled release from 0.28.0 to
   0.55.0.dev1 creates that directory on open, and the current code was tested and refuses. The
   error those versions show is a generic *File exists*, but the file it names explains the reason.
5. **External readers.** JABS-postprocess
   (`src/jabs_postprocess/utils/project_utils.py:732`, `from_jabs_annotation_file`) reads the
   masked `labels` key. It moves to `jabs.io.labels.read_labels` plus `bouts(mask=...)`, which
   keeps today's bout counts and durations, since `jabs-io` is on PyPI. Until then,
   `jabs-cli labels export --format v1` produces what it reads. Hub plan Appendix A.1 is replaced
   by the Hub document form above. Lab scripts that read `jabs/annotations/` directly must change
   before the projects they use are migrated. One that copies it, for example with `rsync`, would
   copy the small text file and report no error.
6. **Copying labels between projects.** `jabs-cli merge` and `update-labels` refuse to copy from a
   v2 project into a v1 one, which has nowhere to record editors or agents: AI labels would become
   the labels of whoever ran the command. The user migrates the destination first. A v1 source is
   read through `from_v1`, so its labels arrive as `legacy`. `jabs-cli merge` compares the pose
   hashes of the two projects, where today it compares the pose files' own hashes.
7. **Classifiers and features are unaffected.** Labels are not features, so `FEATURE_VERSION` does
   not change. Training exports record the `LabelFilter` they used.

## Consequences

### Positive

- **Every labeled frame names its editor and any agent.** That covers every observable outcome in
  3.7: tell AI from person per bout (`blame`, the overlay), isolate and remove an AI's labels
  (`LabelFilter(agents=ONLY)`, `remove_where`), exclude an annotator (`exclude_users`), and trace
  sources for papers (`attribution_summary`, the filter recorded in each classifier).
- **Independent work merges.** Edits to different behaviors, different mice, and distant bouts
  merged cleanly in the tests above, where today every case conflicts. Git's line merge still
  conflicts on neighboring bouts and at behavior-block boundaries, and the frame-level merge
  driver resolves those.
- **Diffs show only label changes.** No stamps, no duplicated masked copy, and no copies of
  metadata, so a commit's diff reads as the labeling it records.
- **Faster saves** than today, even in the worst case (about 65 ms against about 314 ms), and
  only a few milliseconds per edit with the line cache.
- **The GUI and an agent can work on the same video**, through compare-and-swap plus merge.
- **One supported reader and writer** for JABS, JABS Hub, MCP, CLI, and JABS-postprocess,
  published in `jabs-io`.

### Negative and trade-offs

- **A format migration** that older JABS cannot read. It is explicit and backed up, but it is a
  one-way door for each project.
- **Larger than the positional encodings.** At the worst case, v2 is 6.2 MB against 2.9 MB for
  JSON arrays and 2.0 MB for TSV; it is 40% smaller than today's `indent=2` files but 16% larger
  than compact v1. The extra bytes pay for lines that describe themselves. At real sizes (26 KB
  for the largest real file) the difference does not matter, and in git, v2 history is about half
  the size of today's.
- **Attribution is a claim, not proof**, in local projects (see *What attribution is not*).
- **Legacy labels are attributed per file, or `unknown`.** Both projects examined have no
  `labeler`, so their history cannot be recovered.
- **Cleared runs add lines that are not labels.** Scripts that read the file directly must skip
  them, and `jq` and DuckDB return a missing `present` as null. `drop_unshared_clears` limits their
  number.
- **Unconfirmed AI labels do nothing for training until someone confirms or includes them.** A
  person who labels in bulk with an agent has to know that, which is why the counts are shown
  everywhere.
- **Confirming proposals leaves more lines.** A confirmed run does not join the person's own runs
  beside it.
- **Exclusion is not reversion** (Alternative 11).
- **JABS-postprocess must change** to keep reading labels from migrated projects.

### Risks

- **Editor-token drift** (one person, several tokens) quietly breaks per-person exclusion.
  Mitigations: `JABS_EDITOR`, the status-bar display, `labels summary` showing every token, and
  `labels reassign`.
- **Agents not identifying themselves.** The CLI's agent detection is best effort. The durable
  mitigation is configuration: MCP servers always set `agent`, and agent instruction files for
  JABS projects set `JABS_AGENT`.
- **Hand-resolved git conflicts can produce invalid files.** Validation names the lines involved,
  `labels check` finds such files across a project, and the merge driver avoids most hand
  resolution.

## Alternatives considered

1. **Keep v1 and add `editor` to each block.** The smallest change, but the per-save `labeler`
   stamp, the duplicated masked blocks, comma churn in JSON arrays, and the derived fields would
   all remain, and with them every merge conflict above. Rejected.
2. **TSV/CSV.** The smallest and fastest text option, and the strongest runner-up. Rejected
   because adding a column rewrites every line of every file (a whole-project diff for a schema
   change), behavior names and free-text annotation descriptions need escaping, there is no
   standard place for header metadata, and runs and timeline annotations do not fit one table. In
   JSONL an optional field appears only on the lines that use it. TSV remains an export format
   (`labels export --format csv`).
3. **Positional JSON arrays per line** (`["grooming",0,25,50,1,"gbeane",null]`). Half the size of
   objects, but lines no longer describe themselves, and reading a diff requires knowing the
   column order. The saving matters only at sizes no real file approaches. Rejected.
4. **Compressed text, or binary columnar formats (gzipped JSONL, Parquet, HDF5).** 14× smaller
   working files, but git can neither diff nor merge them and cannot delta-compress them: after
   40 small edits, history was about 20× larger than with plain text. Parquet is also the slowest
   to decode into dense arrays. Rejected as the source of truth. A project-level Parquet export is
   a fine derived artifact for analysis.
5. **SQLite.** Transactional and queryable, but a binary file that git cannot diff or merge, and
   locking is unreliable on the network filesystems HPC users share projects over. Rejected. The
   query API covers the use cases.
6. **One line per frame.** Blame becomes trivial, but a 1-hour track has 108,000 lines and
   relabeling a 1,000-frame bout is a 1,000-line diff. Rejected. Runs carry the same information.
7. **An append-only edit log as the file (event sourcing).** Full history and per-action
   provenance in the file itself, matching Hub §10.1. Rejected for the local file: every session
   appends at the end of the file, so any two concurrent sessions conflict in git (a union merge
   driver would then need cross-machine ordering). The log also grows without bound and needs
   compaction, reads require a replay, and diffs show operations rather than state. Git and Hub
   already provide history, and `LabelEdit` is already the event shape, so Hub can stream events
   without any change to the file.
8. **One file per (video, behavior, identity).** Finer git granularity, but 300 videos × 10
   behaviors × 3 mice is 9,000 files, which is slow on NFS and Lustre. Behavior-major order in one
   file per video isolates the same work. Rejected.
9. **An editor table in the header, with runs referencing short indices.** Smaller, but two
   branches that each add a new editor conflict on the table, and lines stop standing on their
   own. Rejected. The optional `editors` map is different: runs still carry the name, so every
   line stands on its own, and only Hub-backed projects, which Hub merges with `merge3` rather than
   git, add entries.
10. **A single combined editor string** (`agent:claude@gbeane`). Every query would have to parse
    it, and nothing in the format would require the person. Rejected in favor of two fields.
11. **Per-annotator label layers** (Hub ADR-0023's model for keypoints: each annotator keeps a full
    label set, reconciled by consensus). Excluding Bob would then restore Alice's labels instead
    of leaving frames unlabeled. Rejected for now: JABS trains on one label per frame, layers need
    a consensus policy and a layer-aware GUI, and the requirement asks for last-editor
    attribution. The format can grow a layer field later if inter-annotator agreement becomes a
    goal.
12. **A timestamp on each run.** Two edits by the same person at different times would no longer
    merge into one run, and every confirmation would churn lines. Time already lives in git and Hub
    history. Rejected.
13. **Leave cleared frames empty, and let git show who cleared them.** Keeps the file smaller. But
    a commit names whoever committed, not the agent that did the clearing. A merge without a common
    base cannot tell a removed label from one never made, so removed labels come back. And
    recovering earlier labels from history cannot look behind an excluded person's deletions.
    Rejected.
14. **A name and a Hub user ID in each run's `editor`** (`{"name":"gbeane","id":"<uuid>"}`).
    Every reader would have to handle two shapes of `editor`, and files that move between a
    project folder and Hub would mix them. Each line grows by about 60 characters. If the user ID
    is the identity, the name is a copy that goes stale when the person's name changes, unless
    every run is rewritten, and two runs that differ only in that copy cannot coalesce. Rejected
    in favor of the header's `editors` map.

## Implementation phases

1. **`jabs.io.labels` core:** model, track, document, filters, codecs, `merge3`. Tests include
   canonical round-trip property tests (decode then encode returns the input), v1 conversion over
   real projects, overlap and validation errors, cleared runs (never counted as labels,
   and dropped only when unshared), `proposed_by` through confirming and changing a proposal, and
   merge cases: a person against an agent on either side, different and missing poses, and the same
   result for two cleared frames in either direction.
2. **Store:** `load_labels` and `save_labels` beside the unchanged v1 dict path, the format chosen
   by `label_format`, the opaque version token with `ABSENT`, the locked compare-and-swap,
   `edit_labels`, and `AnnotationConflict` and `LabelStoreBusy`. Tests include several processes
   writing at once, breaking a stale lock, empty or not, while others wait for it, and two sessions
   migrating or recovering one project.
3. **Root package:** `TrackLabels` and `VideoLabels` become adapters. `Project.editor` is threaded
   through every edit path. Every remaining consumer moves off paths and the v1 dict (Migration,
   step 0). Mechanical transforms preserve attribution. Training, cross-validation,
   `export-training`, and `evaluate` accept a `LabelFilter`, leave out unconfirmed AI labels by
   default, and record the filter and the counts. Labels are checked against the pose hash
   whenever they are loaded, and the user guide explains how to resolve a mismatch.
4. **Migration:** the staged CLI command and its recovery on open, the GUI prompt and backup, v2
   as the default for new projects, `.gitattributes`, and the git merge driver with
   `labels git-setup`.
5. **CLI `labels` group and MCP tools.**
6. **GUI:** the editor setting and display, BALE undo, the attribution overlay, Bout Viewer and
   BALE filters and Accept/Remove, the training-dialog filter, and polling for changes.
7. **Outside this repo:** JABS-postprocess reader, Hub plan Appendix A.1, and Hub's check of
   editors.

## Open questions

1. **Should clearing a label leave a marker?** *Resolved: yes* (Decision 11, *Cleared runs*). It is
   in the first release of version 2, because readers without it would reject files that use it.
2. **Should a label remember that it came from an AI after a person confirms it?** *Resolved: yes*,
   as the optional `proposed_by` key. It is in the first release of version 2 for the same reason as
   `cleared`: readers without it would reject files that use it.
3. **Should Hub verify editors?** *Resolved: yes* (*Editors in JABS Hub*). The editor token is a
   labeler ID per project member (ADR 0005), and the header's `editors` map ties it to the
   member's Hub user ID.
4. **An editor registry for papers.** *Resolved:* ADR 0005 adds an optional `people` list to an
   external store's manifest, where each person may add their own name and ORCID.
5. **A pose hash in the header.** *Resolved: yes*, as the header's `pose` key. It covers the pose
   data and not the file, so converting a file again does not change it.
6. **Should a file record Hub user IDs?** *Resolved: yes*, as the header's optional `editors` map
   (*Editor identity*). It is in the first release of version 2 for the same reason as `cleared`:
   readers without it would reject files that use it.

## References

- `src/jabs/project/video_labels.py` (`as_dict`, `load`, `SERIALIZED_VERSION`),
  `src/jabs/project/track_labels.py`, `src/jabs/project/timeline_annotations.py`
- `src/jabs/project/project.py` (`labeler`, `_annotation_document`, behavior delete and rename)
- `packages/jabs-io/src/jabs/io/annotations/` (`AnnotationStore`, `LocalAnnotationStore`)
- `docs/development/plans/jabs-hub-backed-projects-plan.md` (§4.8, §10.1, Appendix A.1)
- JABS Hub ADR-0015 (annotation storage and concurrency), ADR-0021, ADR-0023, ADR-0028
- JABS-postprocess `src/jabs_postprocess/utils/project_utils.py` (`from_jabs_annotation_file`)
- Product requirement 3.7, *Knowing Who Changed a Label*
