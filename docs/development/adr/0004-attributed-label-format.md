# ADR 0004: Line-Oriented Label Files with Per-Frame Attribution

## Status

Proposed

Replaces the on-disk format of `jabs/annotations/<video>.json` (`SERIALIZED_VERSION = 1`,
`src/jabs/project/video_labels.py:16`). It does not change what a label *is*: for each behavior,
each frame of each identity is unlabeled, behavior, or not-behavior. It changes how labels are
stored, records who set each frame, and puts all label access behind a new `jabs.io.labels` API.

ADR 0005 (Label Stores, also Proposed) builds on this one. It covers keeping labels outside the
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
  both mean "written by a model for this person". Hub's split between `UNMODIFIED` and
  `CORRECTED` is deliberately left out of v2 (Open question 2).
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
   value, editor, and agent. An edit by a different editor splits a run. Adjacent runs that agree
   are merged.
5. **Two attribution fields, not one.** `editor` is the person accountable for the frames and is
   always present. `agent` is present only when an automated agent set them on that person's
   behalf. An agent never writes without a person. (`legacy` is not a third attribution field;
   it marks frames converted from v1, whose attribution is unknown.)
6. **A person's write confirms; an agent's does not.** Any write by a person without an agent
   re-stamps those frames as theirs, even when the value is unchanged. Confirming an AI proposal
   therefore turns it into a human label, which is the "created or confirmed by a person"
   category in the requirement. An agent cannot confirm. By default, an agent's write skips frames
   that a person has labeled and reports how many it skipped, because removing the agent's labels
   later would not bring the person's back. Overwriting them takes an explicit option, and even
   then only frames whose value changes are re-stamped.
7. **Mechanical transforms preserve attribution.** Renaming or deleting a behavior, merging
   projects, remapping identities for a pose update, undoing an edit, and migrating formats never
   re-stamp the runs they move.
8. **Plain, uncompressed UTF-8 text.** Compression is git's job (see Measurements).
9. **A frame-level three-way merge is part of the API.** It resolves concurrent edits for the
   local store, the git merge driver, and Hub conflict handling.
10. **The store is the only way in.** No code opens a label file directly. `update-pose` and
    `update-labels` still build `<video>.json` paths themselves, and must move onto the store
    before any project can migrate (Migration, step 0). `AnnotationStore` gains `LabelDocument`
    methods and an opaque version token, and the local store uses that token for a locked
    compare-and-swap, so the GUI and an agent can safely edit the same video.
11. **Clearing a label is recorded.** The cleared frames keep a marker that names who cleared them.
    They are unlabeled for every purpose except attribution, merging, and recovery from history.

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
{"jabs_labels":2,"video":"video1.mp4","num_frames":108150,"pose":"blake2b:<64 hex digits>"}
```

| key | type | meaning |
|---|---|---|
| `jabs_labels` | int | Format version. Identifies the file. Readers refuse a version newer than they support. |
| `video` | string | Video filename, with extension. |
| `num_frames` | int | Frame count. Every run satisfies `0 <= start <= end < num_frames`. |
| `pose` | string, optional | Hash of the pose file the labels were made against, `blake2b:<64 hex digits>`. ADR 0005, *The pose check*, defines it and what happens on a mismatch. Absent after migration until the next save. |
| `migrated_from` | object, optional | Written once by migration and never changed afterward: `{"version":1,"labeler":<string or null>}`. Tells an audit that runs older than the migration commit are attributed per file, not per frame. |

The header changes only when the pose does, and a pose update rewrites the labels anyway. It has no
timestamp, application version, or last saver. A field that changed on every
save would turn every pair of concurrent sessions into a git conflict on line 1.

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
  label names its editor. That includes a multi-class write that clears another behavior's track.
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

Keys, in order: `annotation` (the annotation's UUID, required in v2; migration assigns a
deterministic one where v1 had none, see Migration step 2), `start`, `end`, `identity` (omitted
for video-wide annotations), `tag`, `color`, `description` (optional), `extras` (optional object
holding unknown fields that v1 carried at top level), `editor`, `agent` (optional), `legacy`
(optional). Attribution belongs to the last create or edit of the annotation as a whole.

A line is a run if it has `behavior` and an annotation if it has `annotation`. Any other shape
after line 1 is a format error in version 2.

### Canonical form (normative)

A writer must produce exactly this; `decode` followed by `encode` returns a canonical file
unchanged, byte for byte.

1. Line 1 is the header. Run lines follow, sorted by `(behavior, identity, start)`, with behavior
   compared by Unicode code point and identity as an integer. Annotation lines come last, sorted
   by `(start, end, annotation)`.
2. Each line is `json.dumps(record, ensure_ascii=False, separators=(",", ":"))`, with keys in the
   documented order and optional keys omitted rather than written as `null`. This is the same text
   `jq -c` produces, so `jq -c . file` returns a canonical file unchanged.
3. Runs are coalesced: two runs of the same track where `a.end + 1 == b.start` and `present`,
   `cleared`, `editor`, `agent`, and `legacy` all match are written as one. `cleared` takes the
   place of `present` in the key order.
4. Frame numbers are JSON integers.

Sorting by behavior first is deliberate. The common way to split work on a shared project is by
behavior, and behavior-major order keeps each behavior's labels in one contiguous block of lines,
so most edits to different behaviors touch different lines. It cannot keep them apart at the
boundary: the last run of one behavior sits directly above the first run of the next. A run
appended to the end of one behavior's block and a run inserted at the start of the next, or the
first runs of two new behaviors in a file that has only a header, are adjacent changes, and a
line merge reports a conflict. The frame-level merge driver resolves these, which is why it is
part of the core plan rather than optional.

### Validation

Readers raise `LabelFormatError` (a `ValueError` with the offending line number) for: a missing
or unparseable header; a version newer than supported; missing or mistyped keys; frames out of
range or `start > end`; **overlapping runs within one track** (both line numbers are reported);
a run with both or neither of `present` and `cleared`; duplicate annotation ids; and unrecognized
record shapes. Cleared runs count as runs in the overlap check.

**Changing the format.** Readers reject unknown keys and unknown record types. Ignoring them would
be worse, because the next save would erase them for everyone. Any new key or record type therefore
needs a higher `jabs_labels` version. A writer uses the lowest version that can hold the document,
so a file becomes unreadable to older versions only when it uses something they lack.

Readers **accept** non-canonical but valid input: uncoalesced runs, out-of-order lines, and CRLF.
A clean git merge can produce these, and the next save canonicalizes them. `jabs-cli labels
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
characters and no leading or trailing whitespace, e.g. `gbeane`. Any OS user name and any v1
`labeler` value therefore works as-is, with no normalization. The GUI, CLI, and API all resolve
the current editor in one order:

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
| confirmed by a person | an agent run that the person re-wrote (any value-preserving write, e.g. *Accept* in the Bout Viewer), now a run with `editor` and no `agent` |
| proposed by an AI assistant | run with `editor` (the person it acted for) and `agent` |
| edited by an AI assistant | run with `editor` and `agent`: the agent's write re-stamped only the frames whose value it changed |
| which person provided each human label | `editor` |
| unknown: converted from v1 and not written since | run with `legacy` |

A bout can span several runs, for example when an agent extended a person's bout. Bouts are
therefore not runs: `bouts()` joins neighboring runs with the same value whatever their editors,
so bout counts and durations match v1 blocks. A bout's attribution is the set of its runs'
editors, and the Bout Viewer shows a bout with more than one as *mixed*.

#### What attribution is not

- **Not proof.** In a local project, anyone who can edit a text file can change `editor`. Blame
  records claims, much as git commit authors do. In a Hub-backed project the server can
  authenticate them (Open question 3).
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

`LabelDocument.to_dict()` and `from_dict()` produce and read this form. A Hub annotation store
sends it, the local store writes JSONL, and nothing above the store can tell the difference.

### Example: an agent proposes, a person confirms

gbeane has labeled frames 4048-4600 as grooming. An agent working for gbeane proposes that the
bout continues through frame 5048:

```diff
 {"behavior":"grooming","identity":0,"start":3828,"end":4045,"present":false,"editor":"gbeane"}
 {"behavior":"grooming","identity":0,"start":4048,"end":4600,"present":true,"editor":"gbeane"}
+{"behavior":"grooming","identity":0,"start":4601,"end":5048,"present":true,"editor":"gbeane","agent":"claude-code/claude-opus-5-5"}
```

gbeane reviews the proposal in the Bout Viewer and accepts it, so the runs merge:

```diff
-{"behavior":"grooming","identity":0,"start":4048,"end":4600,"present":true,"editor":"gbeane"}
-{"behavior":"grooming","identity":0,"start":4601,"end":5048,"present":true,"editor":"gbeane","agent":"claude-code/claude-opus-5-5"}
+{"behavior":"grooming","identity":0,"start":4048,"end":5048,"present":true,"editor":"gbeane"}
```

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
    editors: frozenset[Editor]  # more than one: a mixed bout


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
    """An opaque copy of one identity's labels over some spans, from LabelDocument.capture."""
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
    # True in multi-class projects: at most one behavior per (identity, frame). A project
    # setting, not stored in the file; whoever loads the document passes it.
    exclusive: bool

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

        In an exclusive document, a BEHAVIOR write first clears the identity's other behavior
        tracks over the range, as the GUI's multi-class labeling does today.
        """
    def clear(
        self, behavior: str, identity: int, start: int, end: int, editor: Editor,
        *, overwrite_human: bool = False,
    ) -> EditResult:
        """Remove labels and mark those frames as cleared by the editor."""
    def drop_unshared_clears(self, reference: LabelDocument | None) -> int:
        """Drop markers on frames with neither a label nor a marker in the reference."""
    def confirm(self, behavior: str, identity: int, start: int, end: int, editor: Editor) -> int:
        """Re-stamp existing labels, not cleared runs, as the editor's. Raises ValueError for an
        agent editor."""
    def capture(self, identity: int, spans: Sequence[tuple[int, int]]) -> LabelPatch:
        """Copy every behavior's values and editors over the spans, for undo."""
    def restore(self, patch: LabelPatch) -> None:
        """Put a captured patch back exactly, with its original editors and cleared runs."""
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
        """Rename a person on every run and annotation. Each keeps its agent and legacy values,
        so this cannot turn an agent's label into a person's."""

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
    def merge_from(self, other: LabelDocument, strategy: MergeStrategy) -> None: ...  # project merge

    # ---- timeline annotations ----------------------------------------------
    def annotations(
        self, *, label_filter: LabelFilter | None = None
    ) -> list[TimelineAnnotation]: ...
    def upsert_annotation(self, annotation: TimelineAnnotation, editor: Editor) -> None:
        """Raises PermissionError if an agent changes an annotation a person made."""
    def delete_annotation(self, annotation_id: str, editor: Editor) -> bool:
        """Raises PermissionError if an agent deletes an annotation a person made."""
    def confirm_annotation(self, annotation_id: str, editor: Editor) -> None: ...  # people only

    # ---- serialization (see codec.py / legacy.py) --------------------------
    def to_dict(self) -> dict[str, Any]: ...  # Hub document form
    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> LabelDocument: ...
```

Mechanical transforms and `reassign` treat cleared runs like any other run: they move with their
track, and their editor is kept or renamed the same way.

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

**Training uses every label by default.** The default `LabelFilter()` accepts all editors and
agents, so training, cross-validation, and `export-training` see the same labels they see today,
AI proposals included. Excluding unverified AI labels (agent runs that no person has confirmed) is
an option: `LabelFilter(agents=AgentPolicy.EXCLUDE)`. Projects that use agents to label in bulk
on purpose therefore train exactly as before, and a project that wants only human-created or
human-confirmed labels turns on that one option. Because a v1 label written by an AI under a
person's name cannot be told apart after migration, the option also offers dropping `legacy`
runs (`legacy=False`).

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
    """Columnar runs: video, behavior, identity, start, end, present, editor, agent, legacy.

    Labels only. With include_cleared=True, cleared runs are added and a `cleared` column tells
    them apart.

    Ready for pandas.DataFrame(...) or pyarrow.table(...) without adding either as a dependency.
    """


def annotations_table(store: AnnotationStore, **selection: Any) -> dict[str, npt.NDArray[Any]]:
    """Columnar timeline annotations: video, id, identity, start, end, tag, editor, agent, legacy."""


def attribution_summary(store: AnnotationStore, **selection: Any) -> dict[str, npt.NDArray[Any]]:
    """Per (behavior, editor, agent, legacy): videos, labeled frames, behavior frames, and bouts.

    Bouts come from bouts(). A bout counts toward every editor with frames in it, and mixed
    bouts are also counted on their own row, so per-editor bout counts can sum to more than
    the total.
    """
```

These back `jabs-cli labels summary`, the training dialog's counts, the classifier's recorded
training provenance, and MCP's `label_summary` tool. `labels summary` also counts timeline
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


@dataclass(frozen=True, slots=True)
class AnnotationMergeConflict:
    annotation_id: str
    base: TimelineAnnotation | None
    ours: TimelineAnnotation | None  # None: deleted on our side
    theirs: TimelineAnnotation | None  # None: deleted on their side


@dataclass(frozen=True, slots=True)
class PoseMergeConflict:
    ours: str
    theirs: str


@dataclass(frozen=True, slots=True)
class MergeResult:
    document: LabelDocument  # conflicts resolved as described below
    conflicts: list[MergeConflict | AnnotationMergeConflict | PoseMergeConflict]


def merge3(base: LabelDocument | None, ours: LabelDocument, theirs: LabelDocument) -> MergeResult:
    """Three-way merge of labels (per frame) and timeline annotations (per id).

    Labels, over (value, editor) pairs: for each frame, if ours == base take theirs; if
    theirs == base take ours; if ours == theirs take it; otherwise record a conflict and keep
    ours. Vectorized per track. A cleared frame is a value of its own here, distinct from one that
    was never labeled, so clearing against changing is a conflict, and so is clearing against a
    label when base is None. If both sides cleared the frame, it is not a conflict and ours is
    kept. When ours.exclusive, a frame that ends up BEHAVIOR on two tracks
    of one identity is also a conflict, resolved to ours.

    Annotations, keyed by id: added on one side, kept; deleted on one side and unchanged on the
    other, deleted; changed on one side, that change; changed differently on both sides, a
    conflict resolved to ours; changed on one side and deleted on the other, a conflict that
    keeps the changed annotation.

    If ours and theirs name different poses, identity 0 may be a different animal in each, so
    nothing is merged: the result is ours, with one conflict covering the whole document. A
    missing pose hash matches any pose.

    base=None means an empty document (no labels, no annotations), so two first saves of a
    never-labeled video merge as two sets of additions.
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
reads them as JSONL whatever their names. An empty `%O` means that both sides added the file, and
is `base=None`. `%P` is the file's path in the repository. The driver uses it to find the project
or store and learn whether it is multi-class, and refuses to merge if it cannot. The driver writes
the merged file to `%A`. On genuine conflicts it exits non-zero and prints the conflicting frame
ranges and annotation ids, leaving a valid file that holds our side. A clone without the driver
registered falls back to git's line merge.

### Codecs (`codec.py`, `legacy.py`)

```python
def read_labels(path: Path, *, exclusive: bool = False) -> LabelDocument:
    """Read a v2 .jsonl file, or a v1 .json file through from_v1."""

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
- **The v2 version is an opaque `str` token.** For the local store it is the SHA-256 of the
  file's bytes; for Hub it is `str(version)`. A video with no document has the version
  `ABSENT`, a constant distinct from every content token. `save_labels(..., base_version=token)`
  raises `AnnotationConflict(current=<document or None>, version=<token>)` when the stored
  version is no longer `token`. With `ABSENT`, that means the file now exists. `base_version=None`
  is a deliberate unconditional write, used only by migration and `labels check --fix`.
- **The local check-and-replace is locked.** Reading the current hash, comparing it, and the
  `replace` all happen while the writer holds `<stem>.jsonl.lock`, created with
  `O_CREAT | O_EXCL` and removed after the replace. The lock records host, pid, and time.
  Exclusive create is atomic on local filesystems and on NFSv3 and later. On a filesystem where it
  is not, two simultaneous writers can still lose one of the writes. Such filesystems are not
  supported for concurrent editing.
- **A busy lock is not a conflict.** A writer that cannot take the lock within one second raises
  `LabelStoreBusy`, and nothing is merged. The GUI keeps the edit in memory, retries in the
  background without freezing, and shows *Labels not saved* until it succeeds. If the user closes
  JABS first, it writes the labels to `jabs/label-conflicts/` and says so. CLI commands retry for
  up to a minute and then fail.
- **Stale locks.** A save holds the lock for well under a second. A lock is stale if its process is
  gone (same host) or it is more than 30 seconds old. To break one, a writer renames it to a unique
  name and checks that it is the lock it judged stale, so two writers cannot both break it.

`Project.save_annotations` handles a conflict by running `merge3` with the in-memory document as
ours and the stored one as theirs. The base is the document **as last loaded or saved**, meaning
the one its version token refers to, or None if there was none. It is replaced after every save and
merge. Using the document as first loaded would be wrong: a label added, saved, and then cleared in
one session would look untouched on our side and come back. The result is saved against the new
token and handed back to the GUI, which refreshes the open video.

Genuine conflicts resolve to the GUI's version, and the other version is written to
`jabs/label-conflicts/<video>-<timestamp>.jsonl` for review, the same "never block, never lose"
approach as Hub plan D23.

The GUI checks the open video's file every few seconds and reloads it if its token changed, so an
agent's proposals appear without reopening the video. It polls because file-change notifications
generally do not report another machine's writes on a network filesystem, and `QFileSystemWatcher`
stops watching a file that is replaced, as every save does.

### Surfaces built on the API

- **GUI.** `Project.labeler` becomes `Project.editor: Editor`, and every label action passes it.
  The timeline gains an optional attribution overlay (agent runs hatched, editors color-coded,
  cleared frames marked so that they cannot be mistaken for labels), and the Bout Viewer and BALE
  gain editor and agent filters, *Accept proposals*, and *Remove proposals by agent*. BALE's undo
  and redo use `capture` and `restore`. Today they repaint the old values, which would attribute
  other people's labels to whoever pressed Undo. Their existing promote and relabel actions are
  human actions and attribute to the user. The training dialog shows frame counts per editor and
  agent. By default it trains on every label. It offers an *Exclude unverified AI labels* option
  and an editor filter, and the trained classifier records the resulting `LabelFilter` next to its
  training metadata.
- **CLI.** A new `jabs-cli labels` group: `blame`, `summary`, `remove`, `confirm`, `reassign`,
  `migrate`, `check [--fix]`, `export --format {v1,jsonl,csv}`, `git-setup`, and
  `git-merge-driver`.
  Every writing command takes `--editor` and `--agent`. `jabs-cli export-training` and
  `cross-validation` take `--exclude-editor`, `--only-editor`, and
  `--agents {include,exclude,only}`, where `include` is the default, and `--exclude-legacy`.
- **MCP.** Tools are thin wrappers over the same functions: `get_labels`, `blame`, `label_summary`,
  `propose_labels` (always attributed as an agent: the agent id comes from server configuration,
  the person from configuration or the request), and `remove_labels`. The MCP server itself is
  out of scope for this ADR. The API makes it a thin layer.

## Migration

0. **Prerequisite.** Everything that reads label files by path, or reads the v1 dict, moves to the
   store and `LabelDocument` before any project can migrate:
   - `update-pose` and `update-labels`, which build `<video>.json` paths themselves (Hub plan
     §4.4.1). On a migrated project, `update-pose` would swap the pose files and leave the labels
     on the old identities, with no error;
   - the feature-loading workers (`parallel_workers.py`), which parse the file as one JSON
     document, so training would fail;
   - code that reads the `labels` and `unfragmented_labels` keys: `Project` (label counts, archive,
     behavior rename and delete), `project_merge.py`, `behavior_search/`, `bale/` (bout and
     prediction extractors, comment tags, screener), and `continuum/cohort.py`. Some of these would
     report no labels and no error;
   - `classifier/mlflow_logging.py` and pruning, which use the annotations directory or file path.
1. **Detection.** `project.json`'s `"label_format"` (absent means 1) chooses the format. A v2
   project reads and writes only `jabs/labels/<stem>.jsonl`, and a v1 project only
   `jabs/annotations/<stem>.json`. New projects start at 2. The one exception is a project with a
   `jabs/labels/` directory but no `"label_format": 2`: its migration was interrupted, or an older
   session rewrote `project.json`, and step 3 describes how it is finished.
2. **Conversion** (`from_v1`). Runs are rebuilt through the dense per-frame arrays, exactly as
   `TrackLabels.load` reads a v1 file today: from `unfragmented_labels`, or `labels` for files that
   predate it; where v1 blocks overlap the later block wins; and frames past `num_frames` are
   clipped. Timeline annotations are clipped to the video, and one that starts past the last frame
   is dropped. The returned `MigrationReport` lists every overlap, clip, and drop per video, and
   `labels migrate` prints it. Attribution is the file's `labeler` if present, otherwise
   `--assume-editor`, otherwise `unknown`. Every converted run and annotation is marked `legacy`,
   because a v1 label written by an AI under a person's name cannot be told apart, and filters and
   `blame` can select them. The header records `migrated_from`. The masked `labels`,
   `external_identities`, and `metadata` are dropped, since each is recomputed from its source. A
   timeline annotation without an id gets a deterministic one: a `uuid5` in a fixed JABS namespace
   over the video name, the annotation's canonical v1 fields, and its ordinal among exact
   duplicates. If several annotations share an id, the first in the file keeps it, the others get
   ids made the same way, and the report lists them. Today's loader gives them random ids, so
   migration does not use it. Separate migrations of the same project, and repeated reads of an
   unmigrated file, therefore assign the same ids.
3. **Trigger.** Migration is explicit, project-wide, and one time, because older JABS cannot read
   v2. The GUI offers it once when opening a v1 project, and `jabs-cli labels migrate <project>
   [--assume-editor NAME]` does the same from the CLI. The steps are:
   1. Convert every video into `jabs/labels.staging/`, with a file recording each v1 file's hash,
      and validate all of it. Any failure stops here and changes nothing.
   2. Rename the staging directory to `jabs/labels/`. **This is the point of no return.**
   3. Move `jabs/annotations/` to `jabs/archive/annotations-v1-<date>/`, and write the
      `jabs/annotations` file in its place.
   4. Compare the archived files with the recorded hashes. Convert again any that another session
      saved in the meantime, and list them in the report.
   5. Write `"label_format": 2`, and delete the hash record.

   An interrupted migration is recovered when the project is next opened, before anything creates
   directories. If only `jabs/labels.staging/` exists, it is deleted and the project is still v1.
   If `jabs/labels/` exists, the remaining steps are run, and an empty `jabs/annotations/`
   directory that an older version created in between is replaced by the file. The v2 labels are in
   place before the v1 labels move, so a project never opens without labels. If the hash record is
   already gone, only `label_format` needs restoring.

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
   by the Hub document form above.
6. **Copying labels between projects.** `jabs-cli merge` and `update-labels` refuse to copy from a
   v2 project into a v1 one, which has nowhere to record editors or agents: AI labels would become
   the labels of whoever ran the command. The user migrates the destination first. A v1 source is
   read through `from_v1`, so its labels arrive as `legacy`.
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
   own. Rejected.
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

## Implementation phases

1. **`jabs.io.labels` core:** model, track, document, filters, codecs, `merge3`. Tests include
   canonical round-trip property tests (decode then encode returns the input), v1 conversion over
   real projects, overlap and validation errors, cleared runs (never counted as labels,
   and dropped only when unshared), and merge cases.
2. **Store:** `load_labels` and `save_labels` beside the unchanged v1 dict path, the format chosen
   by `label_format`, the opaque version token with `ABSENT`, the locked compare-and-swap, and
   `AnnotationConflict` and `LabelStoreBusy`.
3. **Root package:** `TrackLabels` and `VideoLabels` become adapters. `Project.editor` is threaded
   through every edit path. Every remaining consumer moves off paths and the v1 dict (Migration,
   step 0). Mechanical transforms preserve attribution. Training,
   cross-validation, and `export-training` accept a `LabelFilter` and record it.
4. **Migration:** the staged CLI command and its recovery on open, the GUI prompt and backup, v2
   as the default for new projects, `.gitattributes`, and the git merge driver with
   `labels git-setup`.
5. **CLI `labels` group and MCP tools.**
6. **GUI:** the editor setting and display, BALE undo, the attribution overlay, Bout Viewer and
   BALE filters and Accept/Remove, the training-dialog filter, and polling for changes.
7. **Outside this repo:** JABS-postprocess reader and Hub plan Appendix A.1.

## Open questions

1. **Should clearing a label leave a marker?** *Resolved: yes* (Decision 11, *Cleared runs*). It is
   in the first release of version 2, because readers without it would reject files that use it.
2. **Should a label remember that it came from an AI after a person confirms it?** Hub keeps
   `UNMODIFIED` (accepted untouched) separate from `CORRECTED` for keypoints. An optional
   `proposed_by` would let an audit find "AI-originated, human-confirmed" labels without git, at
   the cost of more run fragmentation. The requirement treats confirmed labels as human, so v2
   leaves this out.
3. **Should Hub verify editors?** The editor token itself is settled: a labeler ID per project
   member (ADR 0005). Should Hub also reject a document `PUT` whose changed runs name someone other
   than the caller, or an agent acting for the caller? That would turn local claims into
   authenticated attribution.
4. **An editor registry for papers.** *Resolved:* ADR 0005 adds an optional `people` list to an
   external store's manifest, where each person may add their own name and ORCID.
5. **A pose hash in the header.** *Resolved: yes*, as the header's `pose` key.

## References

- `src/jabs/project/video_labels.py` (`as_dict`, `load`, `SERIALIZED_VERSION`),
  `src/jabs/project/track_labels.py`, `src/jabs/project/timeline_annotations.py`
- `src/jabs/project/project.py` (`labeler`, `_annotation_document`, behavior delete and rename)
- `packages/jabs-io/src/jabs/io/annotations/` (`AnnotationStore`, `LocalAnnotationStore`)
- `docs/development/plans/jabs-hub-backed-projects-plan.md` (§4.8, §10.1, Appendix A.1)
- JABS Hub ADR-0015 (annotation storage and concurrency), ADR-0021, ADR-0023, ADR-0028
- JABS-postprocess `src/jabs_postprocess/utils/project_utils.py` (`from_jabs_annotation_file`)
- Product requirement 3.7, *Knowing Who Changed a Label*
