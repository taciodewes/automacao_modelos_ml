# tests/conftest.py
import os
import logging
import pytest
from typing import List

# Prevent borb from spinning its usage-statistics thread if borb is imported later
os.environ["BORB_DISABLE_USAGE_STATISTICS"] = "1"

NOISY_LIBS: List[str] = [
    "urllib3",
    "requests",
    "choreographer",
    "kaleido",
    "borb",
    "PIL",  # vezes aparece em logs
]


@pytest.fixture(scope="session", autouse=True)
def session_logger():
    """
    Initialize the project's logger for the test session and ensure
    that, at the very end of the session, external loggers are muted
    and logging.shutdown() runs to avoid 'closed file' errors.
    """
    # Import lazily to avoid import-time side-effects
    try:
        # ajuste o import conforme seu package layout
        from src.pylogcfg.pylogcfg import get_logger
    except Exception:
        # fallback safe: use root logger
        logging.getLogger().info("Could not import project logger; using root logger.")
        yield
        return

    log = get_logger("pytest-session")
    log.info("Logger initialized for test session.")

    yield  # run the tests

    # --- Teardown: make sure late logs won't fail because stderr/stdout closed ---
    # Replace handlers for noisy libs with NullHandler and stop propagation
    for lib in NOISY_LIBS:
        gl = logging.getLogger(lib)
        gl.handlers = [logging.NullHandler()]
        gl.propagate = False
        gl.setLevel(logging.CRITICAL)

    # Also replace root handlers with NullHandler to be extra-safe (only during tests teardown)
    root = logging.getLogger()
    root.handlers = [logging.NullHandler()]

    # Ensure proper shutdown of logging system (flush & close handlers)
    try:
        logging.shutdown()
    except Exception:
        # If shutdown itself fails, swallow — it's teardown
        pass
