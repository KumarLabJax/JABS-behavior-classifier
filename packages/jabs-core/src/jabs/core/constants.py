ORG_NAME = "JAX"
APP_NAME = "JABS"
APP_NAME_LONG = f"{ORG_NAME} Animal Behavior System"

# a hard coded random seed used for the final training
# This is not used during cross-validation, but to ensure that final classifier is reproducible
# we use this fixed seed when training the final model after cross validation.
FINAL_TRAIN_SEED = 0xAB3BDB

# some defaults for compressing hdf5 output
COMPRESSION = "gzip"
COMPRESSION_OPTS_DEFAULT = 6

# window size, in frames on each side of a frame, used when a project sets none
DEFAULT_WINDOW_SIZE = 5

# top-level keys of a project's jabs/project.json file
BEHAVIORS_KEY = "behavior"
DEFAULT_BEHAVIOR_SETTINGS_KEY = "defaults"
PROJECT_SETTINGS_KEY = "settings"
WINDOW_SIZES_KEY = "window_sizes"
SELECTED_BEHAVIOR_KEY = "selected_behavior"
VIDEO_FILES_KEY = "video_files"
PROJECT_METADATA_KEY = "metadata"
PROJECT_VERSION_KEY = "version"
# format of the project's label files (ADR 0004, proposed): absent means 1, the
# jabs/annotations/<video>.json files; 2 is jabs/labels/<video>.jsonl
LABEL_FORMAT_KEY = "label_format"

# keys of each entry under VIDEO_FILES_KEY
VIDEO_IDENTITIES_KEY = "identities"
VIDEO_METADATA_KEY = "metadata"
# per-video metadata key marking a video as held out of classifier training
EXCLUDE_FROM_TRAINING_KEY = "exclude_from_training"

# settings keys for project settings stored in the project.json file
CV_GROUPING_KEY = "cv_grouping"
# regex used when CV_GROUPING_KEY is the "Filename Pattern" strategy
CV_GROUPING_REGEX_KEY = "cv_grouping_regex"
CLASSIFIER_MODE_KEY = "classifier_mode"
CACHE_FORMAT_KEY = "cache_format"

# behavior-scoped settings keys stored under the "behavior" section of project.json
# ordered list of prediction postprocessing stage configurations
POSTPROCESSING_KEY = "postprocessing"
# when true, cross-validation also reports metrics with the postprocessing pipeline applied
EVALUATE_POSTPROCESSING_IN_CV_KEY = "evaluate_postprocessing_in_cv"

# file names of saved classifiers under a project's jabs/classifiers directory: a
# multi-class project's one classifier, and the suffix of the pickles earlier releases
# saved, which JABS reads but no longer writes
MULTICLASS_CLASSIFIER_FILENAME = "_multiclass.h5"
LEGACY_CLASSIFIER_SUFFIX = ".pickle"

# frame rate assumed for a video or pose file that does not record one
DEFAULT_FPS = 30

# reserved behavior name used in multi-class mode to store explicit negative labels
MULTICLASS_NONE_BEHAVIOR = "None"

# behavior recorded for a label edit that applies to every behavior at once (clearing
# labels in a multi-class project clears every behavior's track). It starts with a NUL
# character, which neither the New Behavior dialog nor a command line can produce, so
# it never collides with a real behavior name, even one named "*".
ALL_BEHAVIORS_EDIT_MARKER = "\x00*"
