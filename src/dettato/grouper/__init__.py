"""Stage 3: the grouper (kobimusic/dettato-grouper): notes -> instrument-named tracks."""
from .core import Grouper
from .instruments import FAMILIES, INSTRUMENTS, PROGRAM, PROGRAMS, parse_instruments

__all__ = ["Grouper", "INSTRUMENTS", "PROGRAM", "PROGRAMS", "FAMILIES", "parse_instruments"]
