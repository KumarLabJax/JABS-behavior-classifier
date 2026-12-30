"""The ``jabs-pose-file`` command: convert, validate and QC pose files, and export them to NWB.

::

    jabs-pose-file convert LEGACY.h5 OUT.h5 [--width W --height H --fps F] [--block-mb N]
        [--max-memory-gb G]
    jabs-pose-file convert-parquet POSES.parquet OUT.h5 [--num-frames N]
        [--lixit-parquet LIXIT.parquet] [--width W --height H --fps F]
        [--created TIME]
    jabs-pose-file convert-to-nwb POSE.h5 OUT.nwb --subjects SUBJECTS.json [--multisubject]
        [--session-description TEXT] [--session-metadata SESSION.json]
        [--no-segmentation] [--cache-dir DIR]
    jabs-pose-file link-nwb-video NWB_DIR VIDEO_DIR [--dry-run] [--no-verify] [--verbose]
    jabs-pose-file validate FILE.h5 [--deep]
    jabs-pose-file qc FILE.h5 -o qc_verdict.json [--threshold T]
        [--corners [--corners-aspect-ratio R [--corners-max-deviation F]]]
        [--fecal-boli [--fecal-boli-interval N] [--fecal-boli-max-outside F]
        [--fecal-boli-max-decrease N]]
        [--label-candidates [--max-label-candidates N] [--label-candidates-skip-seconds S]]

Exit codes: 0 on success, 1 when a conversion is refused, a file has a
validation error, or ``qc`` cannot read its input, 2 on a usage error
(argparse's own). A refusal is the user's input being outside what the
converter accepts, so it is reported as one ``error:`` line, never a
traceback. Refusals include a file with a link or storage outside itself, and
one whose estimated peak memory, from its declared shapes, is above
``--max-memory-gb``. ``convert-parquet`` refuses a table that lacks a required
column, a frame outside ``--num-frames``, and an animal with two rows in one
frame, and exits 1 when pyarrow (the ``parquet`` extra) is not installed.
``convert-to-nwb`` exits 1 when the pose file cannot be read or has no
identities, the output is not named ``.nwb``, a JSON file is not a JSON object,
the session metadata has a value of the wrong type, the subject metadata fails
DANDI's checks, or the ``nwb`` extra is not installed. ``link-nwb-video`` exits
1 when any file could not be linked, a directory does not exist or holds no
``.nwb`` file, or the ``nwb`` extra is not installed. Any other exception is a
bug and is left to raise.

``qc`` exits 0 whenever it writes a verdict, whatever its checks found: QC
never fails a run (jabs-hub ADR-0010). It exits 1, with one ``error:`` line
and no verdict, only when it cannot read the file, the file holds more than
one identity, the output is the pose file itself, or the verdict cannot be
written.
"""

import argparse
import json
import logging
import math
import os
import sys
import uuid
from pathlib import Path

from jabs.core.exceptions import MissingOptionalDependencyError
from jabs.io.internal.pose.convert_to_nwb import require_nwb_support, run_conversion
from jabs.io.internal.pose.link_nwb_video import (
    LinkResult,
    find_nwb_files,
    format_result,
    link_videos,
    require_link_support,
    summarize,
)
from jabs.io.internal.pose_file.convert import (
    ConversionReport,
    LegacyConversionError,
    ParquetConversion,
    ParquetConversionError,
    VideoOverrides,
    convert_legacy,
    convert_parquet,
)
from jabs.io.internal.pose_file.convert.convert import DEFAULT_MAX_MEMORY
from jabs.io.internal.pose_file.qc import (
    DEFAULT_THRESHOLD,
    CornerLimits,
    FecalBoliLimits,
    LabelCandidateLimits,
    PoseQCError,
    qc_pose_file,
)
from jabs.io.internal.pose_file.reader import PoseFileError
from jabs.io.internal.pose_file.validate import validate
from jabs.io.pose_estimation import PoseOpenError

logger = logging.getLogger(__name__)

_MEBIBYTE = 2**20
_GIBIBYTE = 2**30


def _one_line(message: object) -> str:
    """Return a message with its line breaks and runs of whitespace collapsed to single spaces."""
    return " ".join(str(message).split())


def _positive_int(text: str) -> int:
    """Parse a positive integer option value."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
    if value <= 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not positive")
    return value


def _positive_float(text: str) -> float:
    """Parse a positive, finite number option value."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive, finite number")
    return value


def _path(text: str) -> Path:
    """Parse a path option value, refusing an empty one, such as from an unset variable."""
    if not text:
        raise argparse.ArgumentTypeError("the path is empty")
    return Path(text)


def _confidence_threshold(text: str) -> float:
    """Parse a confidence threshold, a number in (0, 1]."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not in (0, 1]")
    return value


def _fraction(text: str) -> float:
    """Parse a fraction option value, a number in [0, 1]."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not in [0, 1]")
    return value


def _non_negative_float(text: str) -> float:
    """Parse a non-negative, finite number option value."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a non-negative, finite number")
    return value


def _non_negative_int(text: str) -> int:
    """Parse a non-negative integer option value."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text!r} is negative")
    return value


def _parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        prog="jabs-pose-file",
        description=(
            "Convert legacy JABS pose files and parquet pose tables, validate and QC "
            "jabs.pose-file files, and convert pose files to NWB and link them to their videos."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    convert = commands.add_parser(
        "convert",
        help="convert a legacy pose_est_v2..v8 file to a jabs.pose-file",
        description=(
            "Convert a legacy pose_est_v2..v8 HDF5 file to a jabs.pose-file. The legacy "
            "file is only read; the output is written atomically and deep-checked."
        ),
    )
    convert.add_argument("source", metavar="LEGACY.h5", help="the legacy pose file")
    convert.add_argument("destination", metavar="OUT.h5", help="where to write the pose file")
    convert.add_argument("--width", type=_positive_int, help="video frame width, in pixels")
    convert.add_argument("--height", type=_positive_int, help="video frame height, in pixels")
    convert.add_argument("--fps", type=_positive_float, help="video frame rate")
    convert.add_argument(
        "--block-mb",
        type=_positive_int,
        default=64,
        metavar="N",
        help="memory budget for one block of the widest component, in MiB (default: 64)",
    )
    convert.add_argument(
        "--max-memory-gb",
        type=_positive_float,
        default=DEFAULT_MAX_MEMORY / _GIBIBYTE,
        metavar="G",
        help=(
            "refuse a file whose estimated peak memory, from its declared shapes, is above "
            f"this many GiB (2^30 bytes) (default: {DEFAULT_MAX_MEMORY // _GIBIBYTE})"
        ),
    )

    from_parquet = commands.add_parser(
        "convert-parquet",
        help="convert a parquet pose table to a jabs.pose-file",
        description=(
            "Convert a parquet pose table, one row per identified animal per frame, to a "
            "jabs.pose-file. The tables are only read; the output is written atomically and "
            "deep-checked."
        ),
    )
    from_parquet.add_argument("source", metavar="POSES.parquet", help="the pose table")
    from_parquet.add_argument("destination", metavar="OUT.h5", help="where to write the pose file")
    from_parquet.add_argument(
        "--num-frames",
        type=_positive_int,
        default=1800,
        metavar="N",
        help="frames in the video; the table lists only frames with a detection (default: 1800)",
    )
    from_parquet.add_argument(
        "--lixit-parquet",
        metavar="LIXIT.parquet",
        help="a summary table whose one row lists the lixit keypoints, three per lixit",
    )
    from_parquet.add_argument("--width", type=_positive_int, help="video frame width, in pixels")
    from_parquet.add_argument("--height", type=_positive_int, help="video frame height, in pixels")
    from_parquet.add_argument("--fps", type=_positive_float, help="video frame rate")
    from_parquet.add_argument(
        "--created",
        metavar="TIME",
        help=(
            "the creation time to record, ISO 8601 (default: now); converting a table again "
            "with the same time and jabs-io version gives an identical file"
        ),
    )

    to_nwb = commands.add_parser(
        "convert-to-nwb",
        help="convert a pose file to NWB for publication on DANDI",
        description=(
            "Convert a JABS pose file, a unified *_pose.h5 file or a legacy "
            "*_pose_est_v<N>.h5 file (v2-v8), to NWB. By default one file per identity is "
            "written, named {OUT stem}_{identity}.nwb beside OUT; with --multisubject one "
            "combined file is written to OUT. --subjects is required: the DANDI archive "
            "rejects output without it. Needs the nwb extra."
        ),
    )
    to_nwb.add_argument("source", metavar="POSE.h5", help="the pose file")
    to_nwb.add_argument(
        "destination",
        metavar="OUT.nwb",
        help="the NWB file, or with one file per identity the naming template",
    )
    to_nwb.add_argument(
        "--multisubject",
        action="store_true",
        help=(
            "write one multi-subject NWB file (ndx-multisubjects) instead of one file per identity"
        ),
    )
    to_nwb.add_argument(
        "--session-description",
        metavar="TEXT",
        help="the NWB session description (default: 'JABS PoseEstimation Data')",
    )
    to_nwb.add_argument(
        "--subjects",
        type=_path,
        metavar="SUBJECTS.json",
        help=(
            "per-animal biological metadata, a JSON object keyed by identity name: the "
            "pose file's external ids, or subject_1, subject_2, ... without them. Each "
            "needs species (e.g. 'Mus musculus'), sex (M, F, O or U) and age (ISO 8601 "
            "duration, e.g. P70D) or date_of_birth; optional fields are subject_id, "
            "genotype, strain, weight (e.g. '25 g'), description, name (renames the "
            "identity) and the study fields cfi, cfi_norm, pll, diet, housing_id and "
            "test_chamber"
        ),
    )
    to_nwb.add_argument(
        "--session-metadata",
        type=_path,
        metavar="SESSION.json",
        help=(
            "NWB session metadata, a JSON object with any of session_start_time (ISO "
            "8601), experimenter (a string or a list), lab, institution, "
            "experiment_description, session_id, keywords (a list), batch and tester"
        ),
    )
    to_nwb.add_argument(
        "--segmentation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "include instance segmentation contours when the pose file has them "
            "(default: --segmentation)"
        ),
    )
    to_nwb.add_argument(
        "--cache-dir",
        type=_path,
        metavar="DIR",
        help=(
            "keep the conversion of a legacy pose file here, so later runs reuse it; by "
            "default it is made in a temporary directory removed when done"
        ),
    )

    link = commands.add_parser(
        "link-nwb-video",
        help="link NWB pose files to their videos so DANDI accepts the videos",
        description=(
            "Link JABS pose NWB files to their source videos. DANDI accepts a video only "
            "when an NWB file points to it, so each NWB file in NWB_DIR gets an ImageSeries "
            "referencing the video with the same name and an .mp4 extension in VIDEO_DIR "
            "(session1.nwb is linked to session1.mp4). A file convert-to-nwb wrote for one "
            "identity, such as session1_mouse_a.nwb, is linked to session1_mouse_a.mp4 or else "
            "to session1.mp4. The two directories may be the same. "
            "The video is referenced, not copied, by a path relative to the NWB file, which "
            "is how dandi organize --update-external-file-paths finds it, so keep both "
            "directories where they are until dandi organize has run. Files already linked "
            "to their video are skipped, so the command can be run again. A file is left "
            "unchanged if its video is missing, cannot be opened, or has a different frame "
            "count or frame rate than the pose data; the exit status is 1 if any file could "
            "not be linked. Needs the nwb extra."
        ),
    )
    link.add_argument("nwb_dir", type=_path, metavar="NWB_DIR", help="the directory of NWB files")
    link.add_argument("video_dir", type=_path, metavar="VIDEO_DIR", help="the directory of videos")
    link.add_argument(
        "--dry-run",
        action="store_true",
        help="list what would be linked without modifying any NWB file",
    )
    link.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "open each video and check that its frame count and frame rate match the pose "
            "data (default: --verify)"
        ),
    )
    link.add_argument(
        "--verbose",
        action="store_true",
        help="list every file, not only those that could not be linked",
    )

    check = commands.add_parser(
        "validate",
        help="validate a jabs.pose-file",
        description="Validate a jabs.pose-file. Prints one line per finding.",
    )
    check.add_argument("path", metavar="FILE.h5", help="the pose file")
    check.add_argument(
        "--deep",
        action="store_true",
        help="also decode every alternate and compare it with its baseline",
    )

    qc = commands.add_parser(
        "qc",
        help="write a single-pose QC verdict for a jabs.pose-file",
        description=(
            "Grade a single-identity jabs.pose-file's keypoints and write a QC verdict "
            "(jabs-hub ADR-0010 Appendix A). Exits 0 whenever it writes a verdict, "
            "whatever the checks found."
        ),
    )
    qc.add_argument("path", metavar="FILE.h5", help="the pose file")
    qc.add_argument(
        "-o",
        "--output",
        required=True,
        metavar="VERDICT.json",
        help="where to write the verdict",
    )
    qc.add_argument(
        "--corners",
        action="store_true",
        help="also check that the file has four arena corners",
    )
    corner_limits = CornerLimits()
    qc.add_argument(
        "--corners-aspect-ratio",
        type=_positive_float,
        metavar="R",
        help=(
            "with --corners, also check that the corners form a rectangle of this width "
            "over length (1 for a square)"
        ),
    )
    qc.add_argument(
        "--corners-max-deviation",
        type=_fraction,
        default=None,
        metavar="F",
        help=(
            "fail the shape check when a corner is farther than this share of the arena's "
            "size from the best-fitting rectangle "
            f"(default: {corner_limits.max_shape_deviation})"
        ),
    )
    qc.add_argument(
        "--threshold",
        type=_confidence_threshold,
        default=DEFAULT_THRESHOLD,
        metavar="T",
        help=(
            "a keypoint below this confidence is lost, for the checks "
            f"(default: {DEFAULT_THRESHOLD:.2f})"
        ),
    )
    limits = FecalBoliLimits()
    qc.add_argument(
        "--fecal-boli",
        action="store_true",
        help=(
            "also check the fecal-boli detections: every sample is present, detections are "
            "inside the arena, and the count rarely drops"
        ),
    )
    qc.add_argument(
        "--fecal-boli-interval",
        type=_positive_int,
        default=None,
        metavar="N",
        help=f"frames between fecal-boli samples (default: {limits.frame_interval})",
    )
    qc.add_argument(
        "--fecal-boli-max-outside",
        type=_fraction,
        default=None,
        metavar="F",
        help=(
            "fail when more than this share of detections are outside the arena "
            f"(default: {limits.max_outside_fraction})"
        ),
    )
    qc.add_argument(
        "--fecal-boli-max-decrease",
        type=_non_negative_int,
        default=None,
        metavar="N",
        help=(
            "fail when the count decreases by more than this in total from one sample "
            f"to the next (default: {limits.max_count_decrease})"
        ),
    )
    candidate_limits = LabelCandidateLimits()
    qc.add_argument(
        "--label-candidates",
        action="store_true",
        help=(
            "also list frames worth labeling, best first, each with the pose's prediction "
            "(metrics.label_candidates)"
        ),
    )
    qc.add_argument(
        "--max-label-candidates",
        type=_positive_int,
        default=None,
        metavar="N",
        help=(
            "with --label-candidates, list at most this many frames "
            f"(default: {candidate_limits.max_candidates})"
        ),
    )
    qc.add_argument(
        "--label-candidates-skip-seconds",
        type=_non_negative_float,
        default=None,
        metavar="S",
        help=(
            "with --label-candidates, take no frame from the first S seconds, e.g. while "
            f"the mouse is placed (default: {candidate_limits.skip_seconds:g})"
        ),
    )
    return parser


def _describe(report: ConversionReport) -> str:
    """Render a conversion report as one paragraph."""
    dimensions = ", ".join(f"{name}={size}" for name, size in report.dimensions.items())
    dropped = ", ".join(report.dropped) if report.dropped else "nothing"
    return (
        f"Converted {report.source} ({report.format}) to {report.destination} "
        f"in {report.seconds:.1f} s, dimensions {dimensions}. "
        f"{report.tail_slots} instance(s) placed in tail slots, "
        f"{report.tracklet_splits} tracklet split(s), "
        f"{report.longterm_mismatches} longterm_seg_id mismatch(es), "
        f"{report.tracklets_cleared} tracklet id(s) cleared from masked instances. "
        f"Left behind: {dropped}."
    )


def _convert(args: argparse.Namespace) -> int:
    """Run ``convert``."""
    video = VideoOverrides(width=args.width, height=args.height, fps=args.fps)
    try:
        report = convert_legacy(
            args.source,
            args.destination,
            video=video,
            block_bytes=args.block_mb * _MEBIBYTE,
            max_memory=int(args.max_memory_gb * _GIBIBYTE),
        )
    except (LegacyConversionError, OSError) as error:
        # One line per error: a deep-check refusal lists its findings on
        # separate lines, and a reader of stderr takes one line per error.
        print(f"error: {_one_line(error)}", file=sys.stderr)
        return 1
    print(_describe(report))
    return 0


def _describe_parquet(conversion: ParquetConversion) -> str:
    """Render a parquet conversion as one paragraph."""
    identities = ", ".join(conversion.identities) or "none"
    return (
        f"Converted {conversion.source} to {conversion.destination}: "
        f"{conversion.frames} frames, identities {identities}, {conversion.lixits} lixit(s). "
        f"Dropped {conversion.dropped_rows} row(s) with no identified animal."
    )


def _convert_parquet(args: argparse.Namespace) -> int:
    """Run ``convert-parquet``."""
    try:
        conversion = convert_parquet(
            args.source,
            args.destination,
            frame_count=args.num_frames,
            lixit=args.lixit_parquet,
            video=VideoOverrides(width=args.width, height=args.height, fps=args.fps),
            created=args.created,
        )
    except (ParquetConversionError, MissingOptionalDependencyError, OSError) as error:
        print(f"error: {_one_line(error)}", file=sys.stderr)
        return 1
    print(_describe_parquet(conversion))
    return 0


def _json_object(path: Path, what: str) -> dict:
    """Read a JSON file that must hold an object.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If it is not JSON, or not a JSON object.
    """
    with path.open(encoding="utf-8") as stream:
        try:
            document = json.load(stream)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ValueError(f"{path}: the {what} file is not JSON: {error}") from error
    if not isinstance(document, dict):
        raise ValueError(
            f"{path}: the {what} file must hold a JSON object, not {type(document).__name__}"
        )
    return document


def _convert_to_nwb(args: argparse.Namespace) -> int:
    """Run ``convert-to-nwb``."""
    destination = Path(args.destination)
    try:
        # First, since reading a large legacy pose file takes a while.
        require_nwb_support(multisubject=args.multisubject)
        subjects = None if args.subjects is None else _json_object(args.subjects, "subjects")
        session_metadata = (
            None
            if args.session_metadata is None
            else _json_object(args.session_metadata, "session metadata")
        )
        run_conversion(
            input_path=Path(args.source),
            output_path=destination,
            multisubject=args.multisubject,
            session_description=args.session_description,
            subjects=subjects,
            session_metadata=session_metadata,
            segmentation=args.segmentation,
            cache_dir=args.cache_dir,
        )
    except (
        ValueError,
        OSError,
        PoseOpenError,
        # Segmentation is read after the file is opened, so its damage is not a PoseOpenError.
        PoseFileError,
        NotImplementedError,
        MissingOptionalDependencyError,
    ) as error:
        print(f"error: {_one_line(error)}", file=sys.stderr)
        return 1
    if args.multisubject:
        print(f"Wrote {destination}")
    else:
        print(f"Wrote per-identity NWB files to {destination.parent}")
    return 0


def _print_progress(line: str) -> None:
    """Print a line of a batch's progress; the batch goes on when it cannot be printed."""
    try:
        try:
            print(line, flush=True)
        except UnicodeEncodeError:
            # A file name the output's encoding lacks, such as in a C locale.
            encoding = sys.stdout.encoding
            print(line.encode(encoding, "backslashreplace").decode(encoding), flush=True)
    except OSError:
        # Whatever read the output, such as head, is gone, or the disk it went to is full.
        # Send the rest nowhere, or Python fails again when it flushes stdout on exit.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())


def _link_nwb_video(args: argparse.Namespace) -> int:
    """Run ``link-nwb-video``."""
    nwb_dir, video_dir = args.nwb_dir, args.video_dir
    for directory in (nwb_dir, video_dir):
        if not directory.is_dir():
            print(f"error: {directory} is not a directory", file=sys.stderr)
            return 1
    nwb_files = find_nwb_files(nwb_dir)
    if not nwb_files:
        print(f"error: no .nwb files found in {nwb_dir}", file=sys.stderr)
        return 1
    try:
        require_link_support(verify=args.verify)
    except ImportError as error:
        print(f"error: {_one_line(error)}", file=sys.stderr)
        return 1

    # A dry run lists every file: that list is what it is for.
    listed = args.verbose or args.dry_run

    def report(result: LinkResult) -> None:
        """Print a file's line as soon as its result is known."""
        if listed or result.status.is_problem:
            _print_progress(format_result(result))

    results = link_videos(
        nwb_files, video_dir, dry_run=args.dry_run, verify=args.verify, on_result=report
    )
    _print_progress(summarize(results))
    return 1 if any(result.status.is_problem for result in results) else 0


def _validate(args: argparse.Namespace) -> int:
    """Run ``validate``."""
    # validate never raises for a malformed file, a non-HDF5 one included:
    # every problem comes back as a finding.
    findings = validate(args.path, deep=args.deep)
    for finding in findings:
        print(f"{finding.severity} {finding.check}: {_one_line(finding.message)}")
    return 1 if any(finding.severity == "error" for finding in findings) else 0


def _write_json(document: dict, path: Path) -> None:
    """Write a JSON document atomically: to a temporary file, then moved into place."""
    text = json.dumps(document, indent=2, allow_nan=False) + "\n"
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    # Created with the mode open() would give it (0o666 less the umask), not
    # mkstemp's owner-only 0o600; O_EXCL never reuses an existing file.
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _given(**options: object) -> dict[str, object]:
    """Return the options given on the command line: those not None."""
    return {name: value for name, value in options.items() if value is not None}


def _qc(args: argparse.Namespace) -> int:
    """Run ``qc``."""
    output = Path(args.output)
    try:
        # Replacing the output would replace the pose file with its own verdict.
        if output.exists() and os.path.samefile(args.path, output):
            print(f"error: {args.path}: the output {output} is the pose file", file=sys.stderr)
            return 1
        fecal_boli = (
            FecalBoliLimits(
                **_given(
                    frame_interval=args.fecal_boli_interval,
                    max_outside_fraction=args.fecal_boli_max_outside,
                    max_count_decrease=args.fecal_boli_max_decrease,
                )
            )
            if args.fecal_boli
            else None
        )
        corners = (
            CornerLimits(
                aspect_ratio=args.corners_aspect_ratio,
                **_given(max_shape_deviation=args.corners_max_deviation),
            )
            if args.corners
            else None
        )
        candidates = (
            LabelCandidateLimits(
                **_given(
                    max_candidates=args.max_label_candidates,
                    skip_seconds=args.label_candidates_skip_seconds,
                )
            )
            if args.label_candidates
            else None
        )
        verdict = qc_pose_file(
            args.path,
            threshold=args.threshold,
            corners=corners,
            fecal_boli=fecal_boli,
            candidates=candidates,
        )
        _write_json(verdict, output)
    except (PoseQCError, PoseFileError, NotImplementedError, OSError) as error:
        print(f"error: {_one_line(error)}", file=sys.stderr)
        return 1
    failed = [check["name"] for check in verdict["checks"] if not check["passed"]]
    print(
        f"QC grade {verdict['metrics']['grade']}, "
        f"{'pass' if verdict['pass'] else 'failed: ' + ', '.join(failed)}; "
        f"wrote {args.output}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the ``jabs-pose-file`` command.

    Args:
        argv: The arguments, without the program name. Defaults to
            ``sys.argv[1:]``.

    Returns:
        The exit code: 0 on success, 1 on a refused conversion, a file
        with a validation error, a file ``qc`` cannot read, or an NWB file that
        could not be linked to its video. A usage error exits 2 through
        argparse.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "qc":
        if args.corners_aspect_ratio is not None and not args.corners:
            parser.error("--corners-aspect-ratio needs --corners")
        if args.corners_max_deviation is not None and args.corners_aspect_ratio is None:
            parser.error("--corners-max-deviation needs --corners-aspect-ratio")
        boli_options = (
            args.fecal_boli_interval,
            args.fecal_boli_max_outside,
            args.fecal_boli_max_decrease,
        )
        if not args.fecal_boli and any(option is not None for option in boli_options):
            parser.error("--fecal-boli-* options need --fecal-boli")
        candidate_options = (args.max_label_candidates, args.label_candidates_skip_seconds)
        if not args.label_candidates and any(option is not None for option in candidate_options):
            parser.error(
                "--max-label-candidates and --label-candidates-skip-seconds need "
                "--label-candidates"
            )
    if args.command == "convert":
        return _convert(args)
    if args.command == "convert-parquet":
        return _convert_parquet(args)
    if args.command == "convert-to-nwb":
        return _convert_to_nwb(args)
    if args.command == "link-nwb-video":
        return _link_nwb_video(args)
    if args.command == "qc":
        return _qc(args)
    return _validate(args)


if __name__ == "__main__":
    sys.exit(main())
