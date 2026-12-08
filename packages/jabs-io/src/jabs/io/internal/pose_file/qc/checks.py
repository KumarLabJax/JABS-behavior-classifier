"""The ``checks`` entries of a QC verdict (jabs-hub ADR-0010 Appendix A)."""


def make_check(
    name: str, passed: bool, value: float | None, threshold: float
) -> dict[str, object]:
    """Build one ``checks`` entry.

    Args:
        name: The check's name; a failed check becomes a flag of this name.
        passed: Whether the check passed.
        value: What was measured, or None when it could not be.
        threshold: The limit ``value`` was compared with.

    Returns:
        The entry: ``name``, ``passed``, ``value`` and ``threshold``.
    """
    return {"name": name, "passed": passed, "value": value, "threshold": threshold}
