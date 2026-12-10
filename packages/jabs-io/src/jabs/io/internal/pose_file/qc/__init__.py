"""Single-pose QC: grade one identity's keypoints and write a jabs-hub QC verdict.

Typical use::

    from jabs.io.internal.pose_file.qc import (
        CornerLimits,
        FecalBoliLimits,
        LabelCandidateLimits,
        qc_pose_file,
    )

    verdict = qc_pose_file(path)   # {"pass": ..., "checks": [...], "metrics": {...}}
    verdict = qc_pose_file(path, corners=CornerLimits(), fecal_boli=FecalBoliLimits())
    # Also metrics["label_candidates"]: frames worth labeling, with predictions.
    verdict = qc_pose_file(path, candidates=LabelCandidateLimits())

The verdict follows jabs-hub ADR-0010 Appendix A. The keypoint checks and
metrics are pose-qc-dashboard's (KumarLabJax/pose-qc-dashboard at ``02278cbc``);
the corner shape check expects a rectangular arena floor of a given aspect
ratio, and the fecal-boli checks follow
the fecal-boli step's sampling (KumarLabJax/jabs2-object-detector).
"""

from jabs.io.internal.pose_file.qc.corners import CornerLimits
from jabs.io.internal.pose_file.qc.fecal_boli import FecalBoliLimits
from jabs.io.internal.pose_file.qc.inputs import FecalBoli, PoseQCError, QCInput, load_qc_input
from jabs.io.internal.pose_file.qc.label_candidates import LabelCandidateLimits
from jabs.io.internal.pose_file.qc.metrics import THRESHOLDS
from jabs.io.internal.pose_file.qc.verdict import DEFAULT_THRESHOLD, build_verdict, qc_pose_file

__all__ = [
    "DEFAULT_THRESHOLD",
    "THRESHOLDS",
    "CornerLimits",
    "FecalBoli",
    "FecalBoliLimits",
    "LabelCandidateLimits",
    "PoseQCError",
    "QCInput",
    "build_verdict",
    "load_qc_input",
    "qc_pose_file",
]
