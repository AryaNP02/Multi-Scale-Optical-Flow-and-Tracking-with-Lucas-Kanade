"""
Common utilities module for optical flow and image processing.

Exports utility functions for:
- I/O operations (reading/writing optical flow files)
- Flow visualization (color-coded flow)
- Image normalization and rescaling
"""

# Image normalization
from .image_normalization import (
    normalize_to_uint8,
    normalize_to_unit,
    imrescale_uint8,  # Backward compatibility
    imrescale_unit,   # Backward compatibility
)

# Flow I/O and visualization
from .flow_io import (
    read_flow,
    show_flow,
    flow_to_image,
    compute_color,
    make_color_wheel,
    UNKNOWN_FLOW_THRESH
)

__all__ = [
    # Image normalization
    "normalize_to_uint8",
    "normalize_to_unit",
    "imrescale_uint8",  # Backward compatibility
    "imrescale_unit",   # Backward compatibility
    # Flow I/O
    "read_flow",
    "show_flow",
    "flow_to_image",
    "compute_color",
    "make_color_wheel",
    "UNKNOWN_FLOW_THRESH",
]
