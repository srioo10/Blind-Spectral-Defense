"""
Blind Spectral Defense System
A deployable, modular adversarial defense system using spectral analysis.
"""
from .pipeline import BlindDefenseSystem
from .filters import apply_filter, FILTERS
from .selector import select_filter

__version__ = "1.0.0"
__all__ = ["BlindDefenseSystem", "apply_filter", "FILTERS", "select_filter"]