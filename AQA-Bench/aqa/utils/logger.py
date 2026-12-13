import os.path as osp
from loguru import logger

from .file import ensure_dir


def setup_logger(output=None):
    """Add one removable file sink and return its Loguru sink ID."""
    if output is None:
        return None
    if output.endswith(".txt") or output.endswith(".log"):
        filename = output
    else:
        filename = osp.join(output, "log.txt")
    ensure_dir(osp.dirname(filename))
    return logger.add(filename)
