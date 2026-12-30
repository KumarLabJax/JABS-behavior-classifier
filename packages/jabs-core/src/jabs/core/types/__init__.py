"""Type definitions for JABS data structures."""

from .feature_cache import FeatureCacheMetadata, PerFrameCacheData
from .inference import AggregationSpec, InferenceSampling
from .keypoints import FrameKeypoints, FrameKeypointsData, KeypointAnnotation
from .model import ModelInfo
from .pose import DynamicObjectData, PoseData, SegmentationData, SegmentationWindow
from .prediction import BehaviorPrediction, ClassifierMetadata
from .project_settings import (
    BehaviorSettings,
    ProjectSettings,
    ProjectSettingsError,
    ProjectVideo,
    behavior_settings_problems,
    new_settings_problems,
)
from .results import InferenceRunMetadata, KeypointInferenceResult
from .video import VideoInfo

__all__ = [
    "AggregationSpec",
    "BehaviorPrediction",
    "BehaviorSettings",
    "ClassifierMetadata",
    "DynamicObjectData",
    "FeatureCacheMetadata",
    "FrameKeypoints",
    "FrameKeypointsData",
    "InferenceRunMetadata",
    "InferenceSampling",
    "KeypointAnnotation",
    "KeypointInferenceResult",
    "ModelInfo",
    "PerFrameCacheData",
    "PoseData",
    "ProjectSettings",
    "ProjectSettingsError",
    "ProjectVideo",
    "SegmentationData",
    "SegmentationWindow",
    "VideoInfo",
    "behavior_settings_problems",
    "new_settings_problems",
]
