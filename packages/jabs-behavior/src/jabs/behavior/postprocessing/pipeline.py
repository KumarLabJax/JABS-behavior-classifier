"""Assembly and execution of a configured postprocessing stage pipeline."""

import logging
from collections.abc import Sequence
from typing import Any

import jsonschema
import numpy as np

from .stages import PostprocessingStage, stage_registry

logger = logging.getLogger("jabs.behavior.postprocessing.pipeline")

CONFIG_SCHEMA = {
    "type": "object",
    "properties": {
        "enabled": {"type": "boolean"},
        "parameters": {"anyOf": [{"type": "object"}, {"type": "null"}]},
        "stage_name": {"type": "string"},
    },
    "required": ["stage_name", "parameters"],
    "additionalProperties": False,
}


def stage_enabled(stage: dict[str, Any]) -> bool:
    """Return whether a stage configuration asks for the stage to run.

    A configuration may list stages the user has turned off, and the ``"enabled"``
    key is optional: a stage that does not carry one is enabled. This is the one
    definition of that rule - :class:`PostprocessingPipeline` applies it when it
    builds its stages, and callers that need to know what a pipeline *would* do
    apply the same function rather than re-deriving the default.

    Args:
        stage: A single stage configuration dict.

    Returns:
        ``True`` when the stage should run, ``False`` when it is disabled.
    """
    return stage.get("enabled", True)


def enabled_stage_configs(config: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the stage configurations that are enabled.

    Lets a caller tell whether a pipeline would do anything at all, or report the
    stages it ran, without instantiating one.

    Args:
        config: Ordered list of stage configuration dicts.

    Returns:
        The subset of ``config`` whose stages are enabled, in order. The dicts are
        the caller's own, not copies.
    """
    return [stage for stage in config if stage_enabled(stage)]


class PostprocessingPipeline:
    """Pipeline for applying a series of post-processing stages.

    Args:
        config list[dict[str, str | dict | None]]: Configuration listing the
          pipeline stages to execute and their parameters.
    """

    def __init__(self, config: list[dict[str, Any]]) -> None:
        self._stages: list[PostprocessingStage] = []

        # validate the config against the schema
        for i, stage in enumerate(config):
            try:
                jsonschema.validate(stage, CONFIG_SCHEMA)
            except jsonschema.ValidationError as e:
                raise ValueError(f"Invalid config for stage {i}: {e.message}") from e

        registry = stage_registry()
        for stage in config:
            # config can include disabled stages, so check if stage is enabled before
            # adding it to the pipeline
            if not stage_enabled(stage):
                logger.debug("Skipping stage %s", stage["stage_name"])
                continue
            logger.debug("Adding stage %s", stage["stage_name"])

            stage_name = stage["stage_name"]
            if stage_name not in registry:
                raise ValueError(f"Stage '{stage_name}' is not recognized.")

            stage_class = registry[stage_name]
            params = stage.get("parameters", {})

            # instantiate the stage, handle case where params is None
            stage_instance = stage_class(**params) if params else stage_class()
            self._stages.append(stage_instance)

    @property
    def stages(self) -> list[PostprocessingStage]:
        """Return the active (enabled) pipeline stages in execution order."""
        return list(self._stages)

    def run(self, classes: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
        """Run the post-processing pipeline on the predicted classes.

        Args:
            classes (np.ndarray): The predicted classes.
            probabilities (np.ndarray): The predicted probabilities.

        Returns:
            np.ndarray: Classes after applying all filters in the pipeline.

        """
        for filter_instance in self._stages:
            classes = filter_instance.apply(classes, probabilities)
        return classes
