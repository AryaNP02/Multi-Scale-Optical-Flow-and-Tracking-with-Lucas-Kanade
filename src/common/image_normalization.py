"""
Image normalization and rescaling utilities.

Provides functions to normalize and scale images to different ranges
and data types for processing and visualization.
"""

import numpy as np


def normalize_to_uint8(img: np.ndarray) -> np.ndarray:
    """
    Normalize image to uint8 format (0-255).
    
    Rescales image values to the standard 8-bit unsigned integer range,
    which is the common format for display and image I/O.
    
    Parameters
    ----------
    img : np.ndarray
        Input image with any numeric dtype
        
    Returns
    -------
    np.ndarray
        Normalized image as uint8 in range [0, 255]
    """
    img_r = ((img - img.min()) / img.ptp()) * 255
    return np.array(img_r, np.uint8)


def normalize_to_unit(img: np.ndarray) -> np.ndarray:
    """
    Normalize image to unit range [0, 1].
    
    Rescales image values to the unit interval, which is common for
    processing and numerical computations.
    
    Parameters
    ----------
    img : np.ndarray
        Input image with any numeric dtype
        
    Returns
    -------
    np.ndarray
        Normalized image as float in range [0, 1]
    """
    img_r = (img - img.min()) / img.ptp()
    return np.array(img_r, float)


# Backward compatibility aliases
imrescale_uint8 = normalize_to_uint8
imrescale_unit = normalize_to_unit
