"""
Optical flow algorithms module.

Provides implementations of optical flow estimation algorithms:
- Lucas-Kanade (sparse and dense)
- Farneback (dense)
- Multi-scale pyramidal refinement
"""

from .lucas_kanade import (
    compute_sparse_optical_flow,
    compute_dense_optical_flow,
    visualize_optical_flow,
    farneback_optical_flow,
    # Backward compatibility aliases
    lukas_kanade_grid,
    lukas_kanade_dense,
    opt_flow_to_imgs,
    optical_flow_cvdense,
)
from .multiscale import (
    refine_optical_flow_grid,
    compute_multiscale_optical_flow,
    # Backward compatibility aliases
    opt_flow_refine_grid,
    opt_flow_multiscale_grid,
)

__all__ = [
    # Lucas-Kanade sparse
    "compute_sparse_optical_flow",
    "lukas_kanade_grid",  # Backward compatibility
    # Lucas-Kanade dense
    "compute_dense_optical_flow",
    "lukas_kanade_dense",  # Backward compatibility
    # Flow visualization
    "visualize_optical_flow",
    "opt_flow_to_imgs",  # Backward compatibility
    # OpenCV Farneback
    "farneback_optical_flow",
    "optical_flow_cvdense",  # Backward compatibility
    # Multi-scale refinement
    "refine_optical_flow_grid",
    "opt_flow_refine_grid",  # Backward compatibility
    "compute_multiscale_optical_flow",
    "opt_flow_multiscale_grid",  # Backward compatibility
]
