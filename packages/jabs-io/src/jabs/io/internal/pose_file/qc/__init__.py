"""Single-pose QC: grade one identity's keypoints and write a jabs-hub QC verdict.

Typical use::

    from jabs.io.internal.pose_file.qc import qc_pose_file

    verdict = qc_pose_file(path, corners=True)   # {"pass": ..., "checks": [...], "metrics": {...}}

The verdict follows jabs-hub ADR-0010 Appendix A. The checks and metrics are
pose-qc-dashboard's (KumarLabJax/pose-qc-dashboard at ``02278cbc``).
"""

from jabs.io.internal.pose_file.qc.inputs import PoseQCError, QCInput, load_qc_input
from jabs.io.internal.pose_file.qc.metrics import THRESHOLDS
from jabs.io.internal.pose_file.qc.verdict import DEFAULT_THRESHOLD, build_verdict, qc_pose_file

__all__ = [
    "DEFAULT_THRESHOLD",
    "THRESHOLDS",
    "PoseQCError",
    "QCInput",
    "build_verdict",
    "load_qc_input",
    "qc_pose_file",
]
