"""
Blind Spectral Defense System
Cleans adversarial images before the classifier sees them, without knowing the attack.
"""
from .pipeline import BlindDefenseSystem
from .filters import apply_filter, FILTERS
from .selector import select_filter
from .vote import vote

__version__ = "1.0.0"
__all__ = ["BlindDefenseSystem", "apply_filter", "FILTERS", "select_filter", "vote"]