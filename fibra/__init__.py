"""
fibra -- instrument-agnostic, Python-only reduction for fiber-fed IFUs.

Tier-1 foundation. The package is organised around three ideas:

1. Typed data containers (``fibra.containers``) that always carry, alongside
   the flux, a *variance* and a *mask* array plus provenance.  Variance is
   originated at the cosmic-ray / detector stage and propagated all the way into
   the cube.

2. A safe, YAML-backed configuration (``fibra.config``) -- no ``eval`` -- with
   one parameter block per stage.  Interactive GUIs *write* this file; the bulk
   driver *reads* it.  That is what makes "tune once, batch many" possible.

3. Every reduction stage is split into a *pure core* (``fibra.core.*``) with
   no GUI and no global state, and an *optional interactive shell*
   (``fibra.gui.*``) that calls the same core and saves the chosen parameters
   back to the config.
"""

__version__ = "0.2.10"

from .containers import Image2D, RSS, Cube, Spectrum, FiberMap  # noqa: F401
from .config import ReductionConfig  # noqa: F401
from .instrument import (Spectrograph, get_spectrograph, list_instruments,  # noqa: F401
                         register_spectrograph)
from .pipeline import run_pipeline  # noqa: F401
from .provenance import ProductStore  # noqa: F401
