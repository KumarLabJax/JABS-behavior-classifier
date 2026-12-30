"""Tests for TimmBackboneConfig."""

from jabs.vision.timm.backbone import TimmBackboneConfig


def test_timm_backbone_config_defaults() -> None:
    """Test default values of TimmBackboneConfig."""
    config = TimmBackboneConfig()

    assert config.name == "mobilenetv3_large_100"
    assert config.pretrained is True
    assert config.out_indices == (0, 1, 2, 3, 4)
