"""pigment — a paint for coders. Code drives the painting; the painting is performed, not generated."""
from .canvas import Canvas
from .painter import Painter, Stroke
from . import tools, rules
from .tools import (Round, Flat, Filbert, Rigger, Fan, Sponge, Knife, Mop,
                    Watercolor, Ink, Charcoal, Chalk, Gouache, Oil, GoldLeaf, Light, Luminous)

import os as _os
if _os.environ.get("PIGMENT_ACCEL", "1") != "0":          # v4.3: review-proven fast paths (pigment/accel.py)
    from . import accel as _accel
    _accel.apply(set(_os.environ.get("PIGMENT_ACCEL_FLAGS", "sprite,lit,alloc,type").split(",")))
