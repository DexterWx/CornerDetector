"""
Losses for Corner Detection
"""

from .awing_loss import AWingLoss, AdaptiveWingLoss
from .edge_loss import EdgeLoss

__all__ = ['AWingLoss', 'AdaptiveWingLoss', 'EdgeLoss']
