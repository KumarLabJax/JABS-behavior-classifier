"""Rules for naming and finding a video's pose file.

A video's pose file is named after it: the unified ``<video stem>_pose.h5`` or
a legacy ``<video stem>_pose_est_v<N>.h5``. Project scans, the pose conversion
cache, pose metadata, source formats and feature cache directories all go by
these names, so they are defined once here and those places cannot drift apart
about which files are pose files. The matching rule for which files are videos
is in :mod:`jabs.core.utils.video_files`.
"""

import re
from pathlib import Path

__all__ = [
    "LEGACY_VERSIONS",
    "POSE_FILE_GLOBS",
    "UNIFIED_POSE_SUFFIX",
    "find_pose_file",
    "is_legacy_pose_file",
    "is_pose_file",
    "is_unified_pose_file",
    "legacy_pose_version",
    "pose_file_stem",
]

# The two accepted pose file name patterns: unified, then legacy.
POSE_FILE_GLOBS = ("*_pose.h5", "*_pose_est_v*.h5")

# Legacy pose format major versions JABS opens, newest first.
LEGACY_VERSIONS = tuple(range(8, 1, -1))

# The stem suffixes of a unified file and of a legacy file (capturing N).
_UNIFIED_STEM_SUFFIX = "_pose"
_LEGACY_STEM_SUFFIX = r"_pose_est_v(\d+)"

# How a unified pose file's name ends.
UNIFIED_POSE_SUFFIX = f"{_UNIFIED_STEM_SUFFIX}.h5"

_LEGACY_NAME_RE = re.compile(rf"{_LEGACY_STEM_SUFFIX}\.h5$")
# pose_file_stem strips the legacy suffix from any stem, and on an .h5 path the
# unified suffix too, once
_LEGACY_STEM_RE = re.compile(rf"{_LEGACY_STEM_SUFFIX}$")
_H5_POSE_STEM_RE = re.compile(rf"({_LEGACY_STEM_SUFFIX}|{_UNIFIED_STEM_SUFFIX})$")


def _is_dotfile(path: Path) -> bool:
    """Return True for a hidden file, including macOS AppleDouble ``._*`` files."""
    return path.name.startswith(".")


def legacy_pose_version(path: Path) -> int | None:
    """Return the version ``N`` in a legacy ``*_pose_est_v<N>.h5`` name.

    Only the name's pattern is checked: any ``N`` is returned, including
    versions JABS does not open (see :data:`LEGACY_VERSIONS`), and dotfiles are
    not excluded. Use :func:`is_legacy_pose_file` to ask whether JABS opens the
    file.

    Args:
        path: Any path; only its name is inspected.

    Returns:
        The version, or None when the name is not a legacy pose file name.
    """
    match = _LEGACY_NAME_RE.search(path.name)
    return int(match.group(1)) if match is not None else None


def is_unified_pose_file(path: Path) -> bool:
    """Return True if ``path`` is named like a unified pose file, ``*_pose.h5``.

    Args:
        path: Any path; only its name is inspected.

    Returns:
        Whether the name is a unified pose file name and not a dotfile.
    """
    return not _is_dotfile(path) and path.name.endswith(UNIFIED_POSE_SUFFIX)


def is_legacy_pose_file(path: Path) -> bool:
    """Return True if ``path`` is named like a legacy pose file JABS opens.

    That is ``*_pose_est_v<N>.h5`` with ``N`` in 2..8.

    Args:
        path: Any path; only its name is inspected.

    Returns:
        Whether the name is a supported legacy pose file name and not a dotfile.
    """
    return not _is_dotfile(path) and legacy_pose_version(path) in LEGACY_VERSIONS


def is_pose_file(path: Path) -> bool:
    """Return True if ``path`` is named like a pose file JABS opens.

    Unified ``*_pose.h5`` files and legacy ``*_pose_est_v<N>.h5`` files, ``N``
    in 2..8. Dotfiles (``._*`` AppleDouble files) never are. The file's
    contents are not inspected.

    Args:
        path: Any path; only its name is inspected.

    Returns:
        Whether the name is a pose file name.
    """
    return is_unified_pose_file(path) or is_legacy_pose_file(path)


def find_pose_file(video_path: Path, pose_dir: Path | None = None) -> Path | None:
    """Return the pose file of a video, or None when it has none.

    The unified ``<video stem>_pose.h5`` wins over legacy files; among legacy
    ``<video stem>_pose_est_v<N>.h5`` files the highest ``N`` wins. Names are
    built from the video's stem rather than globbed, so another video whose
    name extends this one's is never matched.

    Args:
        video_path: The video file.
        pose_dir: Directory to search; defaults to the video's directory.

    Returns:
        The pose file's path, or None.
    """
    search_dir = pose_dir if pose_dir is not None else video_path.parent
    stem = video_path.stem
    candidates = [search_dir / f"{stem}{UNIFIED_POSE_SUFFIX}"]
    candidates += [search_dir / f"{stem}_pose_est_v{v}.h5" for v in LEGACY_VERSIONS]
    for candidate in candidates:
        if is_pose_file(candidate) and candidate.is_file():
            return candidate
    return None


def pose_file_stem(path: str | Path) -> str:
    """Return the base name of a pose file with its pose suffix removed.

    ``"video_pose_est_v6.h5"`` and ``"video_pose.h5"`` both become ``"video"``.
    The unified ``_pose`` suffix is stripped only from ``.h5`` paths, so a video
    named ``"trial_pose.mp4"`` keeps its stem ``"trial_pose"``; the legacy
    ``_pose_est_vN`` suffix is stripped from any path. Other stems are returned
    unchanged, so callers can pass either a pose file path or a video file path
    and get a consistent identifier.

    Args:
        path: A pose file path (or any path-like value) whose stem may include
            a pose suffix.

    Returns:
        The stem with one trailing pose suffix stripped.
    """
    path = Path(path)
    pattern = _H5_POSE_STEM_RE if path.suffix == ".h5" else _LEGACY_STEM_RE
    return pattern.sub("", path.stem)
