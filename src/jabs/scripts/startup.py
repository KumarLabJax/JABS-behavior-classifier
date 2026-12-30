"""Startup steps the JABS GUI entry points share.

``jabs`` (:mod:`jabs.scripts.gui_entrypoint`) and ``jabs-viewer``
(:mod:`jabs.scripts.viewer_entrypoint`) both have to configure logging and the
QtWebEngine environment before they import ``jabs.ui``, and both have to do it
the same way. They kept their own copies of that setup, which is how the two
launchers drift apart: a Chromium flag added to one of them is a flag the other
window never gets.

This module imports nothing outside the standard library, so importing it pulls
in neither Qt nor the rest of JABS. Both entry points rely on that: they defer
their own non-stdlib imports into ``main()`` (see the entry points' module
docstrings), and on macOS the ``forkserver`` server process imports
:mod:`jabs.scripts.gui_entrypoint` without ever running ``main()``.
"""

import logging
import os

logger = logging.getLogger(__name__)


def configure_logging() -> None:
    """Configure root logging from the ``JABS_LOG_LEVEL`` env var (default WARNING)."""
    log_level_str = os.environ.get("JABS_LOG_LEVEL", "WARNING").upper()
    log_level = getattr(logging, log_level_str, None)
    if not isinstance(log_level, int):
        logging.basicConfig(level=logging.WARNING)
        logger.warning("Invalid JABS_LOG_LEVEL '%s', defaulting to WARNING.", log_level_str)
        return
    logging.basicConfig(level=log_level)


def configure_qtwebengine_environment() -> None:
    """Set the QtWebEngine environment variables JABS launches with.

    Must be called before importing anything that pulls in QtWebEngine
    (``jabs.ui`` does): QtWebEngine reads these variables as it initializes, so
    setting them afterwards has no effect.
    """
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = (
        "--disable-skia-graphite --disable-logging --log-level=3"
    )
    os.environ["QT_LOGGING_RULES"] = "qt.webenginecontext=false"
