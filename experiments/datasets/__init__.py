"""The benchmarks. Each has the task numbers ``ids``, the true effects ``truth`` and ``load``."""

from .news import News
from .peerread import PeerRead
from .simulation import Simulation
from .tracebench import TraceBench

__all__ = ["News", "PeerRead", "Simulation", "TraceBench"]
