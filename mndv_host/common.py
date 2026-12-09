"""Shared host state: paths, logger, child-process output helpers."""

import logging
import pathlib as pl

from mndv_constants import DEFAULT_N_POINTS

# Same logger object mndv.setup_logger() configures (handlers attached in mndv.main()).
log = logging.getLogger("host")

N_POINTS = DEFAULT_N_POINTS

SCRIPT_DIR = pl.Path(__file__).parent.parent.resolve()   # repo root
LOG_DIR = SCRIPT_DIR / "logs"

# Datasets directory (relative to repo root)
DATASETS_DIR = SCRIPT_DIR / 'datasets'


def _child_output(name):
    """Open logs/<name>.out for a child's stdout+stderr (keeps the host terminal quiet).

    Catches what the child's own logger can't: native warnings, crashes, starter errors.
    The caller closes its handle right after Popen (the child keeps its own copy).
    """
    LOG_DIR.mkdir(exist_ok=True)
    return open(LOG_DIR / f"{name}.out", 'w', encoding='utf-8', errors='replace')


def _read_child_output(proc, tail=4000):
    """Last part of a child's .out file (see _child_output)."""
    try:
        return pl.Path(proc.out_path).read_text(encoding='utf-8', errors='replace')[-tail:]
    except Exception as e:
        return f"<no output: {e}>"

