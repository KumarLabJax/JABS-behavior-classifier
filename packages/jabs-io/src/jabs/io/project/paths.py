"""Where a JABS project keeps each kind of file, under its ``jabs/`` directory.

Nothing here reads a file's content. :meth:`ProjectPaths.create_directories` is the only
method that writes.
"""

from __future__ import annotations

from pathlib import Path

from jabs.core.constants import LEGACY_CLASSIFIER_SUFFIX, MULTICLASS_CLASSIFIER_FILENAME
from jabs.core.enums import ClassifierMode
from jabs.core.utils import POSE_FILE_GLOBS, find_video_files, is_pose_file, to_safe_name


class ProjectPaths:
    """The paths of a JABS project's directories and files.

    Args:
        base_path: The project directory.
        use_cache: Whether the project has a cache directory. Without one,
            :attr:`cache_dir` and :attr:`pose_attribute_cache_file` are None.
        video_dir: Directory holding the project's videos. Defaults to ``base_path``.
        pose_dir: Directory holding the project's pose files. Defaults to ``base_path``.
    """

    __JABS_DIR = "jabs"
    __PROJECT_FILE = "project.json"

    def __init__(
        self,
        base_path: Path,
        use_cache: bool = True,
        video_dir: Path | None = None,
        pose_dir: Path | None = None,
    ) -> None:
        self._base_path = base_path
        self._video_dir = video_dir if video_dir is not None else base_path
        self._pose_dir = pose_dir if pose_dir is not None else base_path

        self._jabs_dir = base_path / self.__JABS_DIR
        self._annotations_dir = self._jabs_dir / "annotations"
        self._feature_dir = self._jabs_dir / "features"
        self._prediction_dir = self._jabs_dir / "predictions"
        self._classifier_dir = self._jabs_dir / "classifiers"
        self._archive_dir = self._jabs_dir / "archive"
        self._session_dir = self._jabs_dir / "session"
        self._cache_dir = self._jabs_dir / "cache" if use_cache else None
        self._training_log_dir = self._jabs_dir / "training_logs"

        self._project_file = self._jabs_dir / self.__PROJECT_FILE

    @property
    def project_dir(self) -> Path:
        """Get the base path of the project."""
        return self._base_path

    @property
    def video_dir(self) -> Path:
        """Get the directory containing project video files."""
        return self._video_dir

    @property
    def pose_dir(self) -> Path:
        """Get the directory containing project pose files."""
        return self._pose_dir

    @property
    def jabs_dir(self) -> Path:
        """Get the path to the JABS directory."""
        return self._jabs_dir

    @property
    def annotations_dir(self) -> Path:
        """Get the path to the annotations directory."""
        return self._annotations_dir

    @property
    def labels_dir(self) -> Path:
        """Get the path where a project in label format 2 (ADR 0004) keeps its labels."""
        return self._jabs_dir / "labels"

    @property
    def labels_staging_dir(self) -> Path:
        """Get the path where ADR 0004's migration stages labels before moving them in."""
        return self._jabs_dir / "labels.staging"

    @property
    def label_conflicts_dir(self) -> Path:
        """Get the path where versions of labels that conflicted on saving are kept for review."""
        return self._jabs_dir / "label-conflicts"

    @property
    def feature_dir(self) -> Path:
        """Get the path to the features directory."""
        return self._feature_dir

    @property
    def prediction_dir(self) -> Path:
        """Get the path to the predictions directory."""
        return self._prediction_dir

    @property
    def project_file(self) -> Path:
        """Get the path to the project file."""
        return self._project_file

    @property
    def classifier_dir(self) -> Path:
        """Get the path to the classifiers directory."""
        return self._classifier_dir

    @property
    def archive_dir(self) -> Path:
        """Get the path to the archive directory."""
        return self._archive_dir

    @property
    def cache_dir(self) -> Path | None:
        """Get the path to the cache directory."""
        return self._cache_dir

    @property
    def pose_attribute_cache_file(self) -> Path | None:
        """Get the path to the per-video pose-attribute cache file.

        Returns ``None`` when the project has no cache directory
        (``use_cache=False``), in which case pose attributes are not persisted
        and every load performs a full pose scan.
        """
        return self._cache_dir / "pose_attribute_cache.json" if self._cache_dir else None

    @property
    def session_dir(self) -> Path:
        """Get the path to the session directory."""
        return self._session_dir

    @property
    def training_log_dir(self) -> Path:
        """Get the path to the training logs directory."""
        return self._training_log_dir

    def classifier_file(self, behavior: str | None, mode: ClassifierMode) -> Path:
        """Return the path a classifier is saved to.

        An older release may have saved it as a pickle beside this path instead (see
        :func:`saved_classifier_files`).

        Args:
            behavior: Behavior name. Ignored in multi-class mode, where the project has
                one classifier.
            mode: The project's classifier mode.

        Returns:
            Path to the classifier file, which need not exist.

        Raises:
            ValueError: If ``mode`` is binary and ``behavior`` is None.
        """
        if mode == ClassifierMode.MULTICLASS:
            return self._classifier_dir / MULTICLASS_CLASSIFIER_FILENAME
        if behavior is None:
            raise ValueError("behavior is required when saving or loading binary classifiers")
        return self._classifier_dir / f"{to_safe_name(behavior)}.h5"

    def prediction_file(self, video: str) -> Path:
        """Return the path of a video's prediction file.

        Args:
            video: Video file name.

        Returns:
            Path to the prediction file, which need not exist.
        """
        return self._prediction_dir / Path(video).with_suffix(".h5").name

    def validate(self) -> None:
        """Check that a directory without a ``jabs`` directory can become a project.

        A directory that already has a ``jabs`` directory passes without being checked.

        Raises:
            ValueError: If the directory has no ``jabs`` directory, and its video
                directory has no video or its pose directory has no pose file.
        """
        if self._jabs_dir.exists():
            return
        has_video = bool(find_video_files(self._video_dir))
        # Skip dotfiles (e.g. macOS AppleDouble "._*" sidecars created on
        # exFAT/NTFS external drives), which are not valid pose HDF5 files and
        # must not make a directory look like a project. find_video_files
        # applies the same rule to the video files.
        has_pose = any(
            is_pose_file(p) for pattern in POSE_FILE_GLOBS for p in self._pose_dir.glob(pattern)
        )
        if not has_video or not has_pose:
            raise ValueError(
                f"{self._base_path} does not appear to be a valid JABS project. "
                "(both video and pose files are required but were not found)"
            )

    def create_directories(self, validate: bool = True, label_format: int = 1) -> None:
        """Create all necessary directories for the project.

        If the jabs directory does not exist, it will be created. Optionally,
        validate that the project directory looks like a valid (contains videos and poses)
        before creating a jabs directory.

        Args:
            validate (bool): Whether to validate the project directory before creating
                the jabs directory. Defaults to True.
            label_format: The project's label format. Only that format's label
                directory is created: in format 2, ``jabs/annotations`` is a file that
                keeps older releases from opening the project.

        Raises:
            ValueError: If ``validate`` is True and :meth:`validate` fails.
        """
        if validate:
            self.validate()

        if label_format == 1:
            self._annotations_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.labels_dir.mkdir(parents=True, exist_ok=True)
        self._feature_dir.mkdir(parents=True, exist_ok=True)
        self._prediction_dir.mkdir(parents=True, exist_ok=True)
        self._classifier_dir.mkdir(parents=True, exist_ok=True)
        self._archive_dir.mkdir(parents=True, exist_ok=True)
        self._session_dir.mkdir(parents=True, exist_ok=True)
        self._training_log_dir.mkdir(parents=True, exist_ok=True)

        if self._cache_dir:
            self._cache_dir.mkdir(parents=True, exist_ok=True)


def saved_classifier_files(path: Path) -> list[Path]:
    """Return the files that hold the classifier saved to ``path``, newest first.

    Both files exist when an earlier JABS release trained the classifier again after
    this one saved it, or when ``jabs-cli export-classifier`` converted the pickle in
    place.

    Args:
        path: Path the classifier is saved to (see :meth:`ProjectPaths.classifier_file`).
            An older pickle of it can be there too.

    Returns:
        The files that exist, newest first. A file that cannot be examined, such as one
        removed meanwhile or one whose name is too long for the file system, is left out.
    """
    found: list[tuple[float, Path]] = []
    for candidate in (path, path.with_suffix(LEGACY_CLASSIFIER_SUFFIX)):
        try:
            found.append((candidate.stat().st_mtime, candidate))
        except OSError:
            continue
    return [file for _, file in sorted(found, key=lambda item: item[0], reverse=True)]
