"""SWAP: equal-weight transport between two point clouds."""

from ._core import SwapOTResult
from ._api import solve

__version__ = "1.0.0"
__all__ = ["solve", "SwapOTResult"]
