"""Shared set-up for the parameter sweeps of the user manual: the practice data,
its configuration, and fibra's own functions (no reimplementation unless noted)."""
import contextlib
import io
import json
import os
import sys

import numpy as np
# Inputs of the build; set these environment variables to rebuild elsewhere.
_HERE = os.path.dirname(os.path.abspath(__file__))
FIBRA_SRC = os.environ.get("FIBRA_SRC", os.path.abspath(os.path.join(_HERE, "..", "..")))   # fibra checkout
FIBRA_PRACTICE = os.environ.get("FIBRA_PRACTICE", "fibra_practice")                       # practice data set
FIBRA_PRACTICE_MANUAL = os.environ.get("FIBRA_PRACTICE_MANUAL", os.path.join(FIBRA_SRC, "docs", "practice_manual"))        # Practice Manual project
FIBRA_USER_MANUAL = os.environ.get("FIBRA_USER_MANUAL", os.path.join(FIBRA_SRC, "docs", "user_manual"))

sys.path.insert(0, FIBRA_SRC)
from fibra.config import ReductionConfig                       # noqa: E402
from fibra.containers import RSS, Image2D, Spectrum, FiberMap  # noqa: E402
from fibra.instrument import get_spectrograph                  # noqa: E402

PR = FIBRA_PRACTICE
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
os.makedirs(DATA, exist_ok=True)
os.chdir(PR)
SCI = "out/science/mbxgpP202604250156"
STD = "out/standard/mbxgpP202604250165"


def cfg(target="science"):
    c = ReductionConfig.load("practice.yaml")
    c.apply_target(target)
    return c


def spec(c):
    return get_spectrograph(c.instrument)


@contextlib.contextmanager
def quiet():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield buf


def save(name, obj):
    path = os.path.join(DATA, f"sw_{name}.json")
    json.dump(obj, open(path, "w"), indent=1, default=float)
    print(f"wrote {path}")


def r(v, n=4):
    return None if v is None or not np.isfinite(v) else round(float(v), n)
