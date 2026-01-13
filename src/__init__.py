"""
Optical flow and motion estimation package.

This package provides a comprehensive implementation of optical flow estimation
and motion tracking algorithms with modular, well-documented functions.

Module Structure
================

config (config.py)
    Centralized configuration management using dataclasses.
    - ProjectConfig: Main configuration container
    - HarrisDetectorConfig, ShiTomasiDetectorConfig: Corner detection params
    - LucasKanadeConfig, MultiScaleConfig: Optical flow params
    - DatasetConfig, VisualizationConfig: Data and display params

common (common/)
    Utility functions for image processing and flow I/O.
    - flow_io: Read/write .flo files, visualize flow
    - image_normalization: Rescale images to different ranges

corner_detection (corner_detection/)
    Corner detection algorithms for keypoint selection.
    - harris: Harris corner detector (ground truth + OpenCV implementations)
    - shi_tomasi: Shi-Tomasi corner detector (ground truth + OpenCV)

optical_flow (optical_flow/)
    Optical flow estimation algorithms.
    - lucas_kanade: Sparse and dense Lucas-Kanade implementation
    - multiscale: Coarse-to-fine multi-scale refinement

Main Usage Example
==================

from config import CONFIG
from corner_detection import detect_harris_corners
from optical_flow import compute_sparse_optical_flow, compute_multiscale_optical_flow
import cv2 as cv

# Load images
img1 = cv.imread('frame1.png', cv.IMREAD_GRAYSCALE)
img2 = cv.imread('frame2.png', cv.IMREAD_GRAYSCALE)

# Detect corners
corners = detect_harris_corners(img1, **CONFIG.harris.__dict__)

# Compute optical flow
positions, flow, evals = compute_sparse_optical_flow(
    img1, img2, 
    window_height=CONFIG.lucas_kanade.window_height,
    window_width=CONFIG.lucas_kanade.window_width
)

# Multi-scale refinement
refined_coords, refined_flow = compute_multiscale_optical_flow(
    cv.cvtColor(cv.imread('frame1.png'), cv.COLOR_BGR2GRAY),
    cv.cvtColor(cv.imread('frame2.png'), cv.COLOR_BGR2GRAY),
    num_levels=CONFIG.multiscale.num_levels,
    window_height=CONFIG.lucas_kanade.window_height,
    window_width=CONFIG.lucas_kanade.window_width
)

Backward Compatibility
======================

All original function names are maintained as aliases:
- detect_harris_corners() <-> harris_corner_detector()
- detect_shi_tomasi_corners() <-> shi_tomasi_corner_detector()
- compute_sparse_optical_flow() <-> lukas_kanade_grid()
- compute_dense_optical_flow() <-> lukas_kanade_dense()
- visualize_optical_flow() <-> opt_flow_to_imgs()
- farneback_optical_flow() <-> optical_flow_cvdense()
- refine_optical_flow_grid() <-> opt_flow_refine_grid()
- compute_multiscale_optical_flow() <-> opt_flow_multiscale_grid()

Naming Conventions
==================

Function Names:
    - Use descriptive verbs: compute_, detect_, refine_, visualize_
    - Avoid abbreviations: window_height not win_h
    - Full words for clarity: eigenvalue_threshold not ev_thresh

Parameters:
    - Use full parameter names for API functions
    - Internal variables can be more compact
    - Follow: underscore_separated (snake_case)

Classes:
    - Config classes: ModuleNameConfig (e.g., HarrisDetectorConfig)
    - Use @dataclass decorator for clean initialization
    - Provide sensible defaults for each parameter

Files:
    - One main class/algorithm per file
    - Logical grouping into subdirectories (corner_detection/, optical_flow/)
    - Shared utilities in common/
"""

from .config import (
    CONFIG,
    ProjectConfig,
    HarrisDetectorConfig,
    ShiTomasiDetectorConfig,
    LucasKanadeConfig,
    MultiScaleConfig,
    ImageProcessingConfig,
    DatasetConfig,
    VisualizationConfig,
    get_config,
    update_config,
)

from .common import (
    # Flow I/O
    read_flow,
    show_flow,
    flow_to_image,
    compute_color,
    make_color_wheel,
    UNKNOWN_FLOW_THRESH,
    # Image normalization
    normalize_to_uint8,
    normalize_to_unit,
    imrescale_uint8,  # Backward compatibility
    imrescale_unit,   # Backward compatibility
)

from .corner_detection import (
    # Harris
    detect_harris_corners,
    detect_harris_corners_opencv,
    harris_corner_detector,  # Backward compatibility
    harris_corner_opencv,    # Backward compatibility
    # Shi-Tomasi
    detect_shi_tomasi_corners,
    detect_shi_tomasi_corners_opencv,
    shi_tomasi_corner_detector,  # Backward compatibility
    shi_tomasi_corner_opencv,     # Backward compatibility
)

from .optical_flow import (
    # Lucas-Kanade sparse
    compute_sparse_optical_flow,
    lukas_kanade_grid,  # Backward compatibility
    # Lucas-Kanade dense
    compute_dense_optical_flow,
    lukas_kanade_dense,  # Backward compatibility
    # Visualization
    visualize_optical_flow,
    opt_flow_to_imgs,  # Backward compatibility
    # Farneback
    farneback_optical_flow,
    optical_flow_cvdense,  # Backward compatibility
    # Multi-scale
    refine_optical_flow_grid,
    opt_flow_refine_grid,  # Backward compatibility
    compute_multiscale_optical_flow,
    opt_flow_multiscale_grid,  # Backward compatibility
)

__version__ = "2.0"
__author__ = "Computer Vision Project"
__all__ = [
    # Config
    "CONFIG",
    "ProjectConfig",
    "HarrisDetectorConfig",
    "ShiTomasiDetectorConfig",
    "LucasKanadeConfig",
    "MultiScaleConfig",
    "ImageProcessingConfig",
    "DatasetConfig",
    "VisualizationConfig",
    "get_config",
    "update_config",
    # Common utilities
    "read_flow",
    "show_flow",
    "flow_to_image",
    "compute_color",
    "make_color_wheel",
    "UNKNOWN_FLOW_THRESH",
    "normalize_to_uint8",
    "normalize_to_unit",
    "imrescale_uint8",  # Backward compatibility
    "imrescale_unit",   # Backward compatibility
    # Corner detection
    "detect_harris_corners",
    "detect_harris_corners_opencv",
    "harris_corner_detector",  # Backward compatibility
    "harris_corner_opencv",    # Backward compatibility
    "detect_shi_tomasi_corners",
    "detect_shi_tomasi_corners_opencv",
    "shi_tomasi_corner_detector",  # Backward compatibility
    "shi_tomasi_corner_opencv",     # Backward compatibility
    # Optical flow
    "compute_sparse_optical_flow",
    "lukas_kanade_grid",  # Backward compatibility
    "compute_dense_optical_flow",
    "lukas_kanade_dense",  # Backward compatibility
    "visualize_optical_flow",
    "opt_flow_to_imgs",  # Backward compatibility
    "farneback_optical_flow",
    "optical_flow_cvdense",  # Backward compatibility
    "refine_optical_flow_grid",
    "opt_flow_refine_grid",  # Backward compatibility
    "compute_multiscale_optical_flow",
    "opt_flow_multiscale_grid",  # Backward compatibility
]
