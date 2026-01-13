"""
Corner detection module.

Provides implementations of common corner detection algorithms:
- Harris corner detector
- Shi-Tomasi corner detector

Both algorithms are provided in two versions:
- Custom implementations (from first principles)
- OpenCV optimized implementations
"""

from .harris import (
    detect_harris_corners,
    detect_harris_corners_opencv,
    harris_corner_detector,  # Backward compatibility
    harris_corner_opencv,    # Backward compatibility
)

from .shi_tomasi import (
    detect_shi_tomasi_corners,
    detect_shi_tomasi_corners_opencv,
    shi_tomasi_corner_detector,  # Backward compatibility
    shi_tomasi_corner_opencv,     # Backward compatibility
)

__all__ = [
    # Harris corner detection
    "detect_harris_corners",
    "detect_harris_corners_opencv",
    "harris_corner_detector",  # Backward compatibility
    "harris_corner_opencv",    # Backward compatibility
    # Shi-Tomasi corner detection
    "detect_shi_tomasi_corners",
    "detect_shi_tomasi_corners_opencv",
    "shi_tomasi_corner_detector",  # Backward compatibility
    "shi_tomasi_corner_opencv",     # Backward compatibility
]
