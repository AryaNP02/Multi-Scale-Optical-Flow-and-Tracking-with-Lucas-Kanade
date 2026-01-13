"""
Image utility functions for rescaling and normalization
"""

import numpy as np


def imrescale_uint8(img: np.ndarray) -> np.ndarray:
    """
    Scale image to uint8 format (0-255).
    
    Useful for displaying images in proper format.
    
    Parameters
    ----------
    img : np.ndarray
        Input image with any numeric dtype
        
    Returns
    -------
    np.ndarray
        Scaled image as uint8 in range [0, 255]
    """
    img_r = ((img - img.min()) / img.ptp()) * 255
    return np.array(img_r, np.uint8)


def imrescale_unit(img: np.ndarray) -> np.ndarray:
    """
    Scale image to unit range [0, 1] as float.
    
    Parameters
    ----------
    img : np.ndarray
        Input image with any numeric dtype
        
    Returns
    -------
    np.ndarray
        Scaled image as float in range [0, 1]
    """
    img_r = (img - img.min()) / img.ptp()
    return np.array(img_r, float)
