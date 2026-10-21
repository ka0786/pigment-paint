"""pigment — a paint for coders. Code drives the painting; the painting is performed, not generated."""
from .canvas import Canvas
from .painter import Painter, Stroke
from . import tools, rules
from .tools import (Round, Flat, Filbert, Rigger, Fan, Sponge, Knife, Mop,
                    Watercolor, Ink, Charcoal, Chalk, Gouache, Oil, GoldLeaf, Light, Luminous)
