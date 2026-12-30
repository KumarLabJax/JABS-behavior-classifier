# ADR 0005: Label Stores: Project Folder, Git Repository, and JABS Hub

## Status

Proposed

Builds on ADR 0004 (Line-Oriented Label Files with Per-Frame Attribution), which is itself still
Proposed (PR #725). External stores hold only ADR 0004's version 2 labels.

Revises two confirmed decisions in the
[Hub plan](../plans/jabs-hub-backed-projects-plan.md): D1 ("no hybrid") and D15 (library and media
before annotations). See *Relationship to existing decisions*.

## Context

A JABS project keeps its labels in `jabs/annotations/`, inside the project directory. That
directory also holds the videos and pose files, so it is large, lives on one machine or share, and
is rarely under version control. Labels are the opposite: small, made by hand, expensive to
recreate, and the one part of a project that several people need to change and exchange.

We want two other places to keep them:

1. **A git repository of all our projects' labels.** Each project has a directory in the
   repository. A user clones it, points a JABS project at that directory, and commits and pushes
   label changes. This gives history, review, backup, and sharing with tools we already have.
2. **JABS Hub.** Labels are stored in Hub, which requires signing in. Hub also supplies the pose
   files, so that pose and labels cannot drift apart. Videos stay on the user's machine.

### What makes this practical

- Label reads and writes in the GUI and training go through `AnnotationStore`
  (`jabs.io.annotations`), and `Project.__init__` constructs the store in one place. Some CLI
  commands still build paths themselves (see *Code that bypasses the store*).
- `Project` already accepts a `pose_dir` separate from the project directory.
- ADR 0004 gives labels a format that diffs and merges, plus a frame-level three-way merge.
- Hub already has versioned annotation documents with optimistic concurrency and history, project
  membership, and per-video pinned poses (checked against jabs-hub `e7ff2e53`, 2026-12-21).
  Section 5.1 of the Hub plan, which lists these as not built, is out of date.

### The main hazard: labels are only meaningful with their pose file

A label names an identity by its index in the pose file. Paired with a different pose file, it can
land on a different animal, and nothing in the label file shows it. Today the pose and labels sit
in the same project directory, which hides the problem. Moving the labels elsewhere exposes it, so
every external store must know which pose its labels were made against.

## Decision

1. **A project uses exactly one label store**: its own folder (the default, unchanged), an external
   directory, or a Hub project. Labels are never read from two stores and combined.
2. **An external directory is an ordinary `LocalAnnotationStore` at another path.** Git is a sync
   feature on top of it, not a separate kind of store. A plain shared directory works too.
3. **The project records which store it uses. Each machine records where that store is.** If a
   machine cannot find the store, JABS asks. It never falls back to the project's own folder.
4. **External stores require label format 2.** A v1 project is migrated in place first.
5. **Every label file records the hash of the pose it was made against**, in the header's `pose`
   key, which ADR 0004 defines (*The pose hash*). JABS checks it before using the labels.
6. **Git sync is explicit.** Saving a label only writes a file. A *Sync Labels* action commits the
   project's directory, merges, and pushes.
7. **A Hub store supplies pose and labels together.** JABS uses Hub's pinned pose files, never a
   local pose, for a project whose labels are in Hub. Videos stay local.
8. **Labels never wait for the network.** Every edit is saved locally first.
9. **A pose never changes underneath labels.** Changing it is an explicit operation that remaps the
   labels.
10. **Shared labels name their labeler by a short ID that each person confirms once per store.** No
    profile or email address is required, and JABS never puts an email address in a label file on
    its own.
11. **Label files hold only current labels. History stays in git or Hub.** A label that someone has
    since replaced can be recovered from there with an explicit command.
12. **Independent labeling uses separate stores, one per person**, not several labels per frame in
    one file.

## Specification

### Choosing a store

`project.json` gains one key. A project without it keeps its labels in its own
folder: `jabs/labels/`, or `jabs/annotations/` until it is migrated to format 2 (ADR 0004).

```json
"label_store": {"type": "directory", "id": "7d0c6c1e-5a0b-4f0e-9a43-0a2f6b0d9e11"}
```

```json
"label_store": {"type": "hub", "url": "https://hub.example.org", "project_id": "<uuid>"}
```

```json
"label_store": {"type": "project", "id": "<uuid>"}
```

The `project` type keeps the labels in the project's own folder, as a project without the key does.
It exists only to give the project an `id` that label sets can name as their `parent` (see
*Independent label sets and annotator agreement*), and JABS writes it when the first set is
created. There is no manifest for it, so its `id` is checked only against the `parent` of a set.

For a directory store, `id` matches the one in the store's manifest. The path is not in
`project.json`, because the same project may be opened from several machines, each with its own
clone. The mapping from `id` to path lives in the user's JABS settings. `jabs-cli` commands also
accept `--label-store PATH`, and the `JABS_LABEL_STORE` environment variable covers batch jobs. The
order is option, environment variable, user settings. In every case the manifest's `id` must match
the project's, or its `parent` must (see *Independent label sets and annotator agreement*).

If the store cannot be resolved, the GUI asks the user to locate it, and `jabs-cli` stops with an
error. Falling back to `jabs/labels/` would show old labels, or none, and would accept new
ones that nobody else ever sees.

When a project moves to an external store, its `jabs/labels/` is moved to
`jabs/archive/labels-<date>/`, so that only one copy looks live.

### Directory store layout

```text
jabs-labels/                    the git repository
  .gitattributes
  .gitignore
  grooming-study/               one project's label store
    label-store.json
    video1.jsonl
    video2.jsonl
  open-field-2026/
    ...
```

JABS needs only the store directory. Its depth in the repository does not matter, and one
repository per project works the same way.

`label-store.json` is the manifest:

```json
{
  "jabs_label_store": 1,
  "id": "7d0c6c1e-5a0b-4f0e-9a43-0a2f6b0d9e11",
  "name": "grooming-study",
  "label_format": 2,
  "classifier_mode": "multiclass",
  "behaviors": [
    "grooming",
    "rearing"
  ],
  "people": {
    "asmith": {"name": "A. Smith", "orcid": "0000-0000-0000-0000"}
  }
}
```

- **`label_format`** is authoritative for an external store. ADR 0004 keeps it in `project.json`,
  which is right only while the labels are inside the project. Several projects or clones can share
  one external store, and they must agree on its format.
- **`classifier_mode`** tells a merge whether a frame may hold more than one behavior. A project in
  a different mode cannot connect.
- **`behaviors`** is sorted, one per line. Behaviors are defined in `project.json`, so without this
  list a pulled label could name a behavior that the project does not know.
- **`people`** is optional and describes labeler IDs (see *Labeler identity*).

The manifest changes only when one of these changes. It has no timestamps or per-video entries, so
that it does not become a file everyone conflicts on. During *Sync Labels*, JABS merges it by key
and not by line, so two people who each add a behavior or a `people` entry do not conflict. Only
different values for the same key do, and the user chooses between them.

**Behaviors.** On open and after each sync, JABS adds any behavior the manifest has and the project
lacks, with default settings. Behavior settings such as window size stay in `project.json` and are
not shared in this version. Connecting a project adds its behaviors to the manifest, and adding,
renaming or deleting a behavior updates the manifest (and, for a rename or delete, the label files)
in one operation. JABS keeps a copy of the manifest as it last read it, in the project's `jabs/`
directory. A behavior counts as removed only if that copy has it and the current manifest does
not. If one is removed while the local project still has it, JABS reports it and asks. It does not
guess that one name replaced another. A behavior that the project has and neither copy lists is
added to the manifest, not reported as removed.

**Files that are not labels.** Lock files (`*.lock`) must sit beside the label file, because every
writer has to find them, so `.gitignore` excludes them. Conflict copies go to the project's
`jabs/label-conflicts/`, not into the store. `.gitattributes` holds ADR 0004's line-ending and
merge rules. JABS creates both files at the repository root, or adds the missing lines if they
exist.

**Videos.** A store may hold labels for videos the local project does not have. They are left
alone, so two people can work on different subsets. Removing a video from a project that uses an
external store leaves its labels in the store by default. Pruning today deletes the annotation
file, which here would delete it for everyone.

### Labeler identity

Every label run names its labeler in ADR 0004's `editor` field. In a project folder, that is the
*Labeler name* preference or the OS user name, with no setup. In a shared store it must also be
distinct from everyone else's, so connecting to one adds a single step.

**Confirming an ID.** The first time a user connects to a directory store on a machine, JABS asks
*What ID should your labels use?* The field is filled in with the current labeler name.

- If the ID is already used in the store, in a label or in `people`, JABS asks *Is this you?* and
  shows the matching name, if there is one. This catches two people with the same user name.
- If it is new, JABS lists the IDs already in use, so that someone who labeled as `asmith` on
  another machine can choose it instead of creating a second identity.
- Labels being copied in from the project keep their labelers. If some carry the user's old name,
  JABS offers to change them, as `labels reassign` does.

The answer is saved with the store's location in the user's JABS settings. For that store it
replaces the *Labeler name* preference. ADR 0004's order already places it: explicit value,
`JABS_EDITOR`, the ID for this store, the *Labeler name* preference, the OS user name. `jabs-cli`
does not prompt. Its commands that write labels to a directory store stop with an error if only the
last two are available.

Two people who choose the same new ID before either has synced are not detected. `labels reassign`
cannot separate them afterward, but git history can.

**`people`** maps an ID to an optional `name`, `orcid`, and `email`. It exists for readers of the
data, for example to list labelers in a paper. JABS works the same without it. A user adds only
their own entry, by choice, and JABS says that it will be visible to everyone with access to the
repository and will stay in git history even if it is later removed.

**Why not email.** An email address in `editor` would be repeated in every run and could not be
removed from git history, which matters if a repository is ever published. It changes when someone
moves institution, which would split one person into two labelers. It is also no better verified
than any other ID in a local store. For contact details, git commits already carry the author's
configured address.

### The pose check

ADR 0004 (*The pose hash*) defines the header's `pose` key, the hash it holds, and what JABS does
when the labels name another pose. The hash covers the coordinates in each identity slot and not
the file. A legacy `pose_est_v*.h5` file and its unified conversion therefore share one, and so do
two conversions of one Parquet or SLEAP file. JABS caches it by path, size, and modification time,
so that checking every video does not mean opening every pose file.

An external store adds three rules, because its labels no longer sit beside the pose files:

- **The hash is in each label file and not in the manifest.** Labels and hash must change together,
  and a pose update rewrites both in one atomic replace.
- **Labels never enter an external store without a hash.** Copying them into a store, or connecting
  a project to one, writes the hash of the pose they were paired with.
- **A header without `pose`,** written by hand or by another tool, is a mismatch until the user
  confirms that their pose is the one the labels were made with, which writes its hash. In a
  project folder such labels are accepted. Here, the first person to save would record their own
  pose as the right one, whichever animals it puts the labels on.

### Git sync

JABS runs the user's installed `git`, so existing credentials, SSH keys, hooks, and commit identity
all apply. JABS stores no git credentials. Git runs outside the GUI thread with
`GIT_TERMINAL_PROMPT=0`, which covers only git's own prompts. `ssh` asks for a key passphrase or an
unknown host key on the terminal itself, so JABS also adds `-o BatchMode=yes` to the ssh command git
would use, and gives every git command a timeout. A missing credential is then an error and not a
hang.

If the store is inside a git work tree, **Sync Labels** (and `jabs-cli labels sync`) does this:

1. **Check.** Stop with an explanation if a merge or rebase is in progress, HEAD is detached, the
   branch has no upstream, or the index holds staged changes outside this store. `git merge`
   refuses to start while the index differs from HEAD, so JABS asks the user to commit or unstage
   those changes first rather than commit them itself.
2. **Tidy, then commit.** Drop markers for cleared labels that were never in a commit (ADR 0004,
   `drop_unshared_clears`, compared with HEAD), because history holds nothing to recover for them.
   Commit only this store's directory, and the two root files if JABS changed them. Other
   projects' unstaged changes are left as they are. The default message names the project and the
   number of videos changed. The user can edit it.
3. **Fetch and merge** the upstream branch with `--no-commit`, so that the merge is committed only
   after step 5. ADR 0004's merge driver is supplied on the command line, so a clone that never ran
   `labels git-setup` still merges correctly. `.gitattributes` applies the driver to every
   project's label files, so JABS passes it this store's path, and for a file outside the store it
   reports a conflict without resolving it.
4. **Handle conflicts.** In this store, frames that truly conflict keep a person's label over an
   agent's, and otherwise the local value. The other version is saved to `jabs/label-conflicts/`. A
   file whose two sides name different poses is never resolved that way, because keeping the local
   file would undo a collaborator's `update-pose`: JABS takes the upstream file, saves the local
   one to `jabs/label-conflicts/`, and reports it, so that the user can remap their edits. If
   anything outside this store conflicts, the merge is aborted and reported. JABS does not resolve
   another project's labels.
5. **Validate** every file the merge changed, as `labels check` does. A clean text merge can still
   be invalid, for example with two behaviors on one frame in a multi-class project. If validation
   fails, JABS undoes the merge and returns the branch to the commit it started from
   (`git merge --abort`, or `git reset --keep` after a fast-forward), so nothing invalid stays on
   the branch to be pushed by a later sync. It reports the invalid files and does not reload the
   GUI.
6. **Commit and push.** Commit the merge, then push. If someone else pushed first, repeat from step
   3, up to three times. Never force-push.
7. **Reload** changed videos in the GUI, and report what was sent, received, and in conflict.

Label saves that arrive during steps 3 to 5 are held until the merge is committed or undone. They
are then applied, through ADR 0004's compare-and-swap, against the merged files or the files as
they were before the merge.

The status bar shows whether the store has unsynced changes. JABS does not commit on every save,
because a save happens on every label edit. Users who prefer their own git workflow can ignore the
button. Everything on disk is an ordinary file, and `jabs-cli labels check` can run in CI.

**Access.** Git hosts generally grant read access per repository, not per directory. Everyone who
can clone the repository can read every project in it. A project with a narrower audience needs its
own repository.

### Hub store

#### What Hub provides

| need | Hub today |
|---|---|
| list a project's videos with pinned pose | `GET /projects/{id}/videos`: name, video hash, frame count, pinned artifacts with hash and state |
| download a pose | `GET /videos/{videoId}/artifacts/{artifactId}/download-url` |
| read and write labels | `GET` and `PUT` on `.../annotations`, with `If-Match` and `409` on conflict |
| earlier versions | `GET .../annotations/history` |
| keep the pose fixed | re-pinning a pose is refused (`pose_repin_requires_migration`) once labels exist |
| a labeler ID for each project member | **missing** |
| the user name from a member's SSO sign-in, to suggest as their labeler ID | **missing** |
| upgrade a pose with its labels | **missing** (Hub spec 0006 section 5.7 describes it) |
| reject labels made against another pose | **missing** |
| check that the editors in a document match the signed-in user | **missing** (ADR 0004 asks for it) |

#### Local files

```text
jabs/hub/
  pose/video1_pose.h5       pinned pose files; the project's pose_dir
  labels/video1.jsonl       working copy of the labels
  base/video1.jsonl         labels as last synced, the base for merge3
  sync.json                 per video: Hub version, pose artifact id, artifact hash and pose hash,
                            unsent changes
```

These are not under `jabs/cache/`, which users may delete, because `labels/` can hold work that has
not been sent. Credentials are never stored here.

#### Pose files

JABS downloads each pinned pose to a temporary file, verifies its hash, and renames it into place.
The name follows Hub's rule: the video's stem plus the artifact's `nameSuffix`, falling back to
`_pose_est_v{poseVersion}.h5` and then `_pose.h5`. `jabs/hub/pose/` becomes the project's
`pose_dir`. Pose files beside the videos are left alone and not used.

Both parts of the name come from the server, and a client must not write wherever a response tells
it to. JABS refuses, rather than cleans, a `nameInProject` or `nameSuffix` that holds a path
separator, a backslash, `..`, an absolute path, or a control character, and shows the video as
unusable. Hub's own CLI checks the same way.

When a video's pin changes, or its file name does, JABS deletes the video's other pose files in
`jabs/hub/pose/` once the new one is in place. JABS picks a pose file by name and prefers
`<stem>_pose.h5` to any `_pose_est_v*.h5`, so a stale file could otherwise still be the one used.

A video is usable only when its pinned pose is present and verified. If Hub has no `READY` pose for
it, or it is not in the Hub project, it is shown as unusable with the reason. JABS does not fall
back to a local pose. Features and predictions stay local, and existing hash checks recompute them
if the pose changes.

#### Matching local videos

Videos are matched by filename against `nameInProject`. Hub allows a name with folders, such as
`cohort-a/cage_4489.mp4`, but a JABS project keeps its videos in one directory, so such names are
not supported in this version and those videos are shown as unusable. Matching them by file name
alone could pair two Hub videos with one local file. The right pose on the wrong video is still
wrong, so JABS also checks:

- the video's content hash, where Hub has one. A mismatch makes the video unusable, because a
  re-encoded file may have different frames;
- otherwise the frame count, against the pose file itself, which is always available locally.

Hub has no content hash for its own recordings, so those get only the frame-count check.
Associations that are clips of a longer video are not supported in this version and are shown as
unusable.

#### Label sync

This follows the Hub plan's section 4.8, with one improvement: conflicts are merged by frame
instead of last-write-wins.

- A save writes `labels/` at once. A background worker sends the document shortly afterward with
  the last known version. It first drops cleared-label markers that `base/` shows were never sent.
- On `409`, JABS fetches Hub's document, runs `merge3` with `base/`, sends the result, and shows
  it. Frames that truly conflict are resolved as in git sync, and Hub's version goes to
  `jabs/label-conflicts/`. If Hub's document names another pose, nothing is merged or sent: as in
  git sync, JABS takes Hub's document and saves the local one to `jabs/label-conflicts/`.
- If the `409` says that no document exists any more, JABS does not send the labels again. It keeps
  them locally and asks the user, because the video may have been re-linked with another pose.
- Offline edits stay in `labels/`, are marked unsent, and are sent on reconnect.
- The status bar shows *synced*, *syncing*, *offline (N unsent)*, or *conflict*.
- Hub has no route that deletes a label document. `delete_document` sends an empty one, and history
  keeps the earlier version.

#### Signing in

Signing in happens only when the user opens or connects a Hub project, never at startup. Local and
git projects make no Hub requests and do not import the Hub client.

The first version uses the OAuth device flow, which Hub's own CLI already uses. It works for both
the GUI and `jabs-cli` on a cluster login node. The Hub plan specifies a browser flow with PKCE,
which can be added for the GUI later without affecting the store. Tokens are kept in the operating
system's keyring. Where there is none, as on many cluster nodes, they go in a file only the user
can read. JABS should have its own Auth0 client ID.

Hub enforces permissions. If the user may only read a project, JABS opens it read-only.

#### Attribution

Hub records the signed-in user as the author of each document version, whatever the document says.
The `editor` on each run is written by the client.

A Hub user record has a subject, a display name, and an email address, but no user name. None of
these suits `editor`: the subject is unreadable, display names are not unique and change, and email
has the problems described under *Labeler identity*. Signing in with SSO verifies a corporate email
address, but that solves none of those problems, and Hub's check of editors verifies a labeler ID
just as well. Each project member should therefore have a **labeler ID**, unique within the
project, that Hub links to their subject. A member confirms it when they first open the project
for labeling. It cannot be reused after the member leaves.

**The suggested ID is the SSO user name.** When the identity provider sends the member's account
name, such as OIDC's `preferred_username` or a user principal name without its `@` domain, Hub
keeps it and JABS fills the ID in with it. An SSO user name is readable and unique within its
organization. At many institutions it is also the OS user name, which is ADR 0004's default editor,
so labels made in a project folder before it was connected already carry the member's ID and need
no reassigning. The member can replace the suggestion with any valid editor name, such as a name
they labeled under before, or their email address if they want it in the labels: JABS just never
suggests an email address itself. If the identity provider sends no user name, the field starts
empty, with the display name as a hint. If another member of the project already holds the ID, as
can happen when people from two organizations share a user name, Hub refuses it and the member
chooses another. Once confirmed, the ID stays the same even if the user name later changes, because
Hub links it to the subject.

JABS always uses that ID for a Hub project. An explicit `--editor` or `JABS_EDITOR` that names
someone else is an error. When it saves, the Hub store also records the member's Hub user ID for
that ID in the label file's `editors` map (ADR 0004, *Editor identity*). The files then say which
account made each label even after they leave Hub, and a labeler ID that two projects gave to
different people can be told apart. Names for papers come from Hub, so `people` is not used. ADR
0004 (*Editors in JABS Hub*) asks Hub to check the `editor` values in a document against that ID.

Labels that arrive when a project is connected keep the labelers they have, including IDs that
belong to no Hub member. Once Hub checks editors, only a curator of the Hub project can send labels
that name other people. The user can first reassign their own old name to their labeler ID.

### Independent label sets and annotator agreement

A project's shared labels hold one label per frame, which suits people who divide up the work.
Measuring how well annotators agree needs the opposite: several people labeling the same frames
without seeing each other's work. Each of them gets a separate store, a **label set**:

```text
jabs-labels/
  grooming-study/               shared working labels
  grooming-study-agreement/
    asmith/
    bjones/
```

A label set is an ordinary directory store whose manifest also has `"parent": "<id>"`, the ID of
the project's own store. `jabs-cli labels new-set` creates an empty one with the parent's behaviors
and classifier mode. If the project still keeps its labels in its own folder, the command first
gives it an ID, by writing `"label_store": {"type": "project", "id": ...}` to `project.json`.

- **Opening one.** *Open Label Set* in the GUI, or `--label-store` on the command line, uses the
  set for that session only. `project.json` does not change, so people who share a project
  directory can each work in their own set. A store is accepted if its `id` or its `parent` matches
  the project's store. While a set is open, its name is always visible, so that nobody labels in
  the wrong one.
- **Independence.** While a set is open, JABS shows no labels from another store and hides
  predictions by default, because those may come from a classifier trained on someone else's
  labels. This prevents accidents. It does not stop anyone from opening another set.
- **Hub.** Labels there already belong to one project, so a label set is a separate Hub project
  with the same videos and pinned poses, opened as its own project.

**Comparing.** `jabs-cli labels agreement <store> <store> [...]` compares each pair of stores and
reports, per behavior:

- frames labeled by both, by only one, and by neither (cleared frames are unlabeled);
- percent agreement and Cohen's kappa, on frames labeled by both;
- bout agreement at a stated overlap threshold.

It shows all of these side by side. An unlabeled frame is not a "not behavior" label, so it never
counts as agreement or disagreement. Kappa from a few shared frames says little, which is why the
coverage is always shown. A proper study should have everyone label the same agreed frames
completely. For a multi-class project, each frame is compared as one choice among all behaviors.
Videos whose labels name different poses are refused.

**Resolving.** The sets can be combined into the shared labels with `merge3` and no base, which
lists every disagreement. A label that one person cleared and the other kept is listed too. Agreed
frames keep the labeler of the first store given. A frame that someone decides is attributed to
that person.

### Recovering replaced and cleared labels

Excluding a labeler with ADR 0004's `LabelFilter` leaves their frames unlabeled, even where they
replaced or cleared someone else's label. When the earlier label is wanted, it can be found in
history:

```text
jabs-cli labels rebuild <project> --exclude-editor asmith --output <directory>
```

It takes the same labeler and agent options as `export-training`, with the same defaults.
Unconfirmed AI labels therefore count as excluded unless `--agents include` is given. For each
frame:

1. If it was set by an accepted editor, keep the label. If it was cleared by an accepted editor,
   leave it unlabeled.
2. If it was set or cleared by an excluded editor, look at the same frame in the version before,
   and repeat from step 1.
3. If it was never labeled, leave it unlabeled.
4. At a git merge, look at both parents. If they lead to different results, leave the frame
   unlabeled and report it. A parent where the frame was never labeled does not count as a
   different result.

In a multi-class project, the steps look at the identity's label or marker across all behaviors,
not one behavior at a time. Changing grooming to rearing clears the grooming label, so looking only
at rearing would never find it.

The result is written to a new directory store, never over the shared labels. Labels keep their
original attribution. The new store's manifest gets a new `id`, and a `parent` set to the id of the
project's store, so `--label-store` accepts it as it does a label set. It also records the source
store, revision, and filter, so training on it with `--label-store` is reproducible. JABS opens it
read-only.

**Limits.** The command reports how many frames each of these affects, where it can tell:

- Only synced versions exist. A label replaced before it was committed or sent is lost.
- Labels cleared by hand-editing the file, or by a tool that leaves no marker, stay cleared.
- It cannot look past a pose change or a behavior rename, because identities or names differ on
  either side. Those frames are left unlabeled.
- A project whose labels are in its own folder has no history, unless that folder is in git.
- If the excluded person was correcting a mistake, the mistake returns. This is why recovery is a
  separate command and not how `LabelFilter` works.

**Agents.** The most likely loss is an agent replacing a person's labels, and both edits can fall
between two commits, where history never sees them. That is why ADR 0004 makes an agent's write
skip frames that a person has labeled, unless it is explicitly told to overwrite them.

### Connecting a project

#### To a directory

The user picks a directory, and JABS confirms their labeler ID. If the directory has no manifest,
JABS offers to create a store there and copy in the project's labels. If it has one, JABS checks
the format and classifier mode, runs the pose check on each video, and shows what will happen
before changing anything.

If both the project and the store have labels, they are combined with `merge3` and no base, so
labels on only one side are kept and disagreements are listed. The user chooses which side wins.

#### To Hub

The Hub project, with its videos and pinned poses, must already exist. Creating it and uploading
files stays in the Hub web UI and CLI. For each video with local labels, JABS compares the local
pose to the pinned one:

| comparison | action |
|---|---|
| same pose hash | send the labels as they are |
| different hash, equivalent identities | send the labels with the pinned pose's pose hash |
| different identities | remap the labels, or stop and pin the local pose in Hub instead |

The first row covers the common case. Hub accepts only unified pose files as uploads, so a legacy
`pose_est_v*.h5` is converted before upload, and a pose that a pipeline registered can still be a
legacy file. The pose hash is the same either way. The second row covers files whose coordinates
are the same apart from rounding, for example because another tool wrote one of them. JABS compares
the two files directly: they are equivalent if the number of frames and identities match and every
identity has the same keypoints in every frame, within floating-point tolerance.

"Pose hash" here always means ADR 0004's hash of the pose data, computed from the downloaded pinned
file. It is not Hub's artifact hash, which covers the whole file. Writing the artifact hash would
make every connected video a mismatch on the next open. `sync.json` keeps both: the artifact hash
to verify downloads, and the pose hash for the check.

Remapping uses the matching from `update-pose`. JABS writes the result to a staging directory and
shows what could not be matched. The user accepts it before anything is sent.

Because the pose file changes, cached features are recomputed after connecting even when the
identities are equivalent.

#### Disconnecting

JABS copies the labels back into `jabs/labels/` and removes `label_store`. For a Hub project it
also copies the Hub pose files beside the videos, after moving any existing ones to
`jabs/archive/`. Otherwise the labels would be paired with the old pose again.

### Changing the pose file

- **Project folder or directory store.** `jabs-cli update-pose` remaps the labels and writes the
  new pose hash with them. Collaborators who pull the change see the pose mismatch until they have
  the new pose files, which is the intended result.
- **Hub.** `update-pose` refuses to run on the project. The upgrade must be one Hub operation that
  re-pins the pose and stores the remapped labels together, or neither. Until Hub has it, the pose
  of a labeled video stays fixed.

### Code that bypasses the store

These use the project's own label directory and must change before a project can use an external
store. ADR 0004 (Migration, step 0) already requires the first three. The last is new here:

- `scripts/cli/update_pose.py` and `scripts/cli/update_labels.py`;
- `classifier/mlflow_logging.py`, which archives the annotations directory, through
  `cross_validation.py`;
- pruning (`project/project_pruning.py`, `jabs-cli prune`, and the prune action in
  `ui/main_window/menu_handlers.py`), which deletes the label file by path;
- `Project.annotation_dir` and `ProjectPaths.create_directories`, which assume the directory is
  inside the project.

### Older versions of JABS

An older JABS ignores `label_store`, so it could show the project as unlabeled, and someone could
label it again or prune its videos. ADR 0004 prevents this for every format 2 project, by putting a
file where older versions expect the `jabs/annotations` directory, so that they fail to open it.
External stores require format 2, so they are covered too.

A version that supports ADR 0004 but not this one would have the same problem. `label_store` must
therefore be recognized, at least well enough to refuse the project, in the first release that
supports format 2.

### Requests to JABS Hub

1. **A pose precondition on label writes.** `PUT .../annotations` should accept the pose artifact
   ID the labels were made against and reject the write if a different one is pinned. The existing
   re-pin check does not cover a video's *first* labels: the pin can change after JABS downloads
   the pose and before it sends them.
2. **An atomic pose upgrade**, as described above.
3. **A labeler ID for each project member**, unique within the project, linked to the member's
   subject, and returned with the member list. The Hub store needs this before it can write labels.
   Hub should also keep the user name from each member's SSO sign-in, where the identity provider
   sends one, so that JABS can suggest it as the ID.
4. **A check of editors** on label writes, including the `editors` map, as ADR 0004 describes
   (*Editors in JABS Hub*).

## Relationship to existing decisions

- **ADR 0004.** It defines the file format, the merge, cleared runs, and how agents treat people's
  labels. It already includes what this ADR needs from it: the format version read from the store's
  manifest, the pose hash and its check, conflict copies in `jabs/label-conflicts/`, and the
  store's labeler ID in the order that resolves the editor. Its migration steps apply only to a
  project's own folder, because external stores never hold v1 files.
- **Hub plan D1, "no hybrid".** The plan rejected keeping media local because labels could then be
  paired with the wrong pose. That concern was about pose, not video. With pose and labels both
  from Hub, it is met without moving the largest files.
- **Hub plan D15, build order.** Pose and labels come first, and video download is added later. The
  sign-in, API client, pose cache, and sync engine are all needed by the full plan too, so none of
  the work is thrown away.
- **Hub plan section 4.5.** The Hub client stays in its own package, `jabs-hub-client`. It now also
  depends on `jabs-io`, for `AnnotationStore` and `merge3`.

## Consequences

### Positive

- Labels get history, review, backup, and sharing without moving videos.
- Git and Hub use the same label format, merge, and pose check.
- Pairing labels with the wrong pose is detected for every store and prevented for Hub.
- Annotator agreement can be measured without changing the label format.
- Projects that use neither feature are not affected.

### Negative and trade-offs

- `project.json` alone no longer says where the labels are. Moving a project to a new machine needs
  one extra step.
- Joining a shared store asks one extra question, about the labeler ID. In Hub, the suggested SSO
  user name is usually the answer.
- Git users must get matching pose files themselves. JABS detects a mismatch but cannot fix it.
- Recovering a replaced or cleared label depends on it having been synced.
- Git users need git installed and some understanding of it when a sync stops.
- Hub users need their videos and poses registered in Hub before connecting.
- Connecting to Hub recomputes features for projects that used legacy pose files.

### Risks

| risk | mitigation |
|---|---|
| A merge produces labels that are wrong but valid | Merge by frame, keep conflict copies, and validate before pushing. Git or Hub keeps every synced version |
| A user believes labels were shared when they were not | Unsynced state is always shown, and JABS warns on close |
| The pose check blocks valid work | The hash covers the pose and not the file, so converting a file again does not change it. The user can override the check per video |
| A large repository becomes slow | Labels are small text. A project can move to its own repository without changes to JABS |

## Alternatives considered

1. **Symlink `jabs/annotations` into the clone.** Needs little or no code. It has no pose check, no
   behavior list, and no protection from pruning, and symlinks are awkward on Windows. It is
   reasonable for a trial.
2. **Make each project directory a git repository** that ignores everything but the labels. This
   gives one repository per project copy and no single place for all labels. It is still possible,
   because a store can be any directory.
3. **JABS owns a hidden clone, configured by URL.** Simpler for people who do not know git, but it
   hides the files from people who do. It can be added later on top of this design.
4. **Commit and push on every save.** Produces thousands of tiny commits and ties labeling to the
   network.
5. **Rebase instead of merge when syncing.** Gives linear history, but can stop at each local
   commit for the same conflict, which is hard to present in a GUI.
6. **Keep pose files in the git repository**, directly or with Git LFS. Pose files are large
   binaries that would dominate every clone. A hash is enough to detect a mismatch.
7. **Labels in Hub with a local pose.** Needs every collaborator to hold an identical pose file,
   which is the problem Hub can remove.
8. **Use Hub as a git remote.** Hub already has versions, conflicts, and permissions for label
   documents. Hosting git would duplicate them.
9. **Require a user profile with an email address.** Adds setup for every user, including those who
   never share labels, and puts personal data in every label file. See *Labeler identity*.
10. **Keep every person's label for each frame in one file.** Excluding someone would reveal the
    label underneath, and agreement could be computed from one file. But every reader would need a
    rule for which label counts, files would grow, and independent labeling would still need the
    others' labels hidden. ADR 0004 rejected it (Alternative 11), and most projects divide up the
    work.
11. **Record the previous label in each run.** Goes back only one step, so excluding two people in
    a row finds nothing, and it splits runs wherever the previous labels differ.
12. **Use the Hub email address as the editor in Hub projects.** It is unique and, with SSO,
    verified. But it puts a personal address in every run of files that may be published, changes
    when someone changes institution or name, and has aliases and case variants that would split
    one person into several editors. Labels made in a project folder would also need reassigning
    before they could be sent. A labeler ID linked to the sign-in is verified by Hub's check of
    editors without these costs. See *Attribution*.

## Implementation phases

Phases 1 to 3 deliver the git store, and 4 to 6 the Hub store. All of them follow ADR 0004's store
and migration phases.

1. **Store selection:** the `label_store` key, manifest, per-machine location, labeler ID, and
   `--label-store`. `Project` reads the key before it builds its paths, because a Hub store also
   sets `pose_dir`. Move the code listed above onto the store.
2. **Pose check for external stores:** the rule for a header without a hash, and the check of every
   video when a project is connected. The rest of the check, including the override and the GUI
   state for a mismatched video, comes from ADR 0004. Users can already manage git themselves at
   this point.
3. **Git sync:** `jabs-cli labels sync` first, then the GUI action and status. Tests use local bare
   repositories and cover concurrent pushes, conflicts, and changes in other projects.
4. **Hub client:** the package, device sign-in, and token storage, with a test that local projects
   make no Hub imports or requests.
5. **Hub store:** pose download, video matching, the equivalence check, connecting, label
   sync, and offline edits. Needs the labeler ID from Hub.
6. **Pose upgrades** for Hub projects, once Hub has the operation.
7. **Label sets and agreement:** `labels new-set`, *Open Label Set*, and `labels agreement`. Needs
   only phases 1 and 2.
8. **Recovery:** `labels rebuild`, for git first and then Hub. Needs phase 3 or 5.
9. **Later:** video download, which completes the Hub plan.

## Open questions

1. **Should Hub accept labels without a pinned pose?** This ADR says no.
2. **Should behavior settings be shared?** Window size and similar settings affect training. Hub
   projects have a settings document that could hold them, and the manifest could too. Leaving them
   out keeps this version small but lets collaborators train with different settings.
3. **How is a project moved from git to Hub?** Disconnecting and reconnecting works but leaves the
   git history behind. Is importing that history worth the effort?
4. **Should a label set record which frames to label?** A list of videos and frame ranges in the
   manifest would let JABS show what is left to do and let `labels agreement` flag gaps.

## References

- ADR 0004, *Line-Oriented Label Files with Per-Frame Attribution* (PR #725)
- [ADR 0002](0002-unified-pose-file-format.md), *Unified Pose File Format*
- [Hub-backed projects plan](../plans/jabs-hub-backed-projects-plan.md), sections 2.4, 4.5, 4.7,
  4.8, 5.1 and decisions D1, D15, D20
- `packages/jabs-io/src/jabs/io/annotations/` (`AnnotationStore`, `LocalAnnotationStore`)
- `packages/jabs-io/src/jabs/io/pose_estimation/` (`Pose.data_hash`, `pose_data_hash`)
- `src/jabs/project/project.py`, `src/jabs/project/project_paths.py`
- JABS Hub ADR-0015 (annotation storage), ADR-0029 (uploaded poses are unified files), and spec
  0006 section 5.7 (pose upgrades)
