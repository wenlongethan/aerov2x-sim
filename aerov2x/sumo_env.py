"""Locate SUMO binaries on Windows / macOS / Linux.

Order: $SUMO_HOME, then the pip package `eclipse-sumo`, then PATH.
"""
import os
import shutil
import sys


def sumo_home():
    if os.environ.get("SUMO_HOME"):
        return os.environ["SUMO_HOME"]
    try:
        import sumo  # provided by `pip install eclipse-sumo`
        os.environ["SUMO_HOME"] = sumo.SUMO_HOME
        return sumo.SUMO_HOME
    except ImportError:
        return None


def binary(name):
    """Return the full path of a SUMO tool (sumo, sumo-gui, netconvert)."""
    exe = name + (".exe" if sys.platform.startswith("win") else "")
    home = sumo_home()
    if home:
        cand = os.path.join(home, "bin", exe)
        if os.path.exists(cand):
            return cand
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(
        f"Cannot find '{name}'. Install with `pip install eclipse-sumo` "
        "or set SUMO_HOME.")
