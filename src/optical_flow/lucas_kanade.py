"""
Lucas-Kanade optical flow algorithm implementation.

Implements the Lucas-Kanade algorithm as described in [1], for optical 
flow computation at sparse and dense levels.

Both sparse grid-based and dense pixel-level implementations are provided.

Official OpenCV tutorial for Optical Flow at [2]

References:
    [1]: Lucas, B.D. & Kanade, T. (1981). "An iterative image 
         registration technique with an application to stereo vision." 
         IJCAI.
    [2]: https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html
    [3]: https://docs.opencv.org/4.x/dc/d6b/group__video__track.html#ga5d10ebbd59fe09c5f650289ec0ece5af
    [4]: https://docs.opencv.org/4.x/dc/d6b/group__video__track.html#ga473e4b886d0bcc6b65831eb88ed93323
"""

import numpy as np
import cv2 as cv
from common import normalize_to_unit, normalize_to_uint8, imrescale_unit, imrescale_uint8


def compute_sparse_optical_flow(img_f: np.ndarray, img_g: np.ndarray, 
                               window_height: int = 25, window_width: int = 25,
                               eigenvalue_threshold: float = 1.0) -> tuple:
    """
    Compute sparse optical flow using Lucas-Kanade algorithm on a grid.
    
    Returns optical flow on a sparse grid where grid spacing is determined
    by the window size. Much faster than dense computation.
    
    Parameters
    ----------
    img_f : np.ndarray
        First image in grayscale with shape (H, W)
    img_g : np.ndarray
        Second image in grayscale with shape (H, W)
    window_height : int, optional
        Window height (default: 25)
    window_width : int, optional
        Window width (default: 25)
    eigenvalue_threshold : float, optional
        Minimum eigenvalue threshold for flow validity (default: 1.0)
        
    Returns
    -------
    positions : np.ndarray
        Grid positions with shape (N, 2) in format [height, width]
    optical_flow : np.ndarray
        Optical flow vectors with shape (N, 2) in format [X, Y]
    eigenvalues : np.ndarray
        Eigenvalue thresholds with shape (N,)
    """
    # Rescale to [0, 1]
    img_f = imrescale_unit(img_f)
    img_g = imrescale_unit(img_g)
    
    # Differential image
    dimg = img_g - img_f
    
    # Compute image gradients via Sobel
    Ifx = cv.Sobel(img_f, -1, 1, 0)
    Ify = cv.Sobel(img_f, -1, 0, 1)
    
    # Compute gradient products
    Ifx2 = (Ifx * Ifx)
    Ify2 = (Ify * Ify)
    Ifxy = (Ifx * Ify)
    
    # Structure tensor components
    A = Ifx2
    B = Ify2
    C = Ifxy
    D = dimg * Ifx
    E = dimg * Ify
    
    # Optical flow calculations
    positions = []
    optical_flow = []
    thresh_val = []
    nf = window_height * window_width  # Normalization factor
    imH, imW = dimg.shape
    
    for i in range(0, imH // window_height, 1):
        for j in range(0, imW // window_width, 1):
            # Window ranges
            r_st, r_en = i * window_height, (i + 1) * window_height
            c_st, c_en = j * window_width, (j + 1) * window_width
            
            # Numerator (right-hand side)
            nx = np.sum(D[r_st:r_en, c_st:c_en])
            ny = np.sum(E[r_st:r_en, c_st:c_en])
            n = np.array([[nx, ny]])
            
            # Denominator (structure tensor)
            dxx = np.sum(A[r_st:r_en, c_st:c_en])
            dyy = np.sum(B[r_st:r_en, c_st:c_en])
            dxy = np.sum(C[r_st:r_en, c_st:c_en])
            mat_A = np.array([[dxx, dxy], [dxy, dyy]])
            
            # Compute eigenvalues for validity check
            evals, _ = np.linalg.eig(mat_A.T @ mat_A)
            min_ev = np.min(evals)
            tc = min_ev / nf
            
            # Optical flow computation
            h_val = [0, 0]
            thresh_val.append(tc)
            
            if tc > eigenvalue_threshold:
                h_val = (n @ np.linalg.inv(mat_A)).flatten().tolist()
            
            positions.append([i * window_height + window_height // 2, j * window_width + window_width // 2])
            optical_flow.append(h_val)
    
    positions_np = np.array(positions)
    optical_flow_np = np.array(optical_flow)
    thresh_val_np = np.array(thresh_val)
    
    # Invert Y component (then invert whole vector)
    optical_flow_np[:, 0] *= -1
    
    return positions_np, optical_flow_np, thresh_val_np


# Backward compatibility alias
lukas_kanade_grid = compute_sparse_optical_flow


def compute_dense_optical_flow(img_f: np.ndarray, img_g: np.ndarray,
                               window_height: int = 25, window_width: int = 25,
                               eigenvalue_threshold: float = 1.0) -> tuple:
    """
    Compute dense optical flow using Lucas-Kanade algorithm.
    
    Computes optical flow at every pixel location using a sliding window.
    
    Parameters
    ----------
    img_f : np.ndarray
        First image in grayscale with shape (H, W)
    img_g : np.ndarray
        Second image in grayscale with shape (H, W)
    window_height : int, optional
        Window height (default: 25)
    window_width : int, optional
        Window width (default: 25)
    eigenvalue_threshold : float, optional
        Minimum eigenvalue threshold for flow validity (default: 1.0)
        
    Returns
    -------
    optical_flow : np.ndarray
        Dense optical flow with shape (H, W, 2) where [..., 0] is X
        and [..., 1] is Y
    eigenvalues : np.ndarray
        Eigenvalue map with shape (H, W)
    """
    # Rescale to [0, 1]
    img_f = imrescale_unit(img_f)
    img_g = imrescale_unit(img_g)
    
    # Differential image
    dimg = img_g - img_f
    
    # Compute image gradients
    Ifx = cv.Sobel(img_f, -1, 1, 0)
    Ify = cv.Sobel(img_f, -1, 0, 1)
    
    # Compute gradient products
    Ifx2 = (Ifx * Ifx)
    Ify2 = (Ify * Ify)
    Ifxy = (Ifx * Ify)
    
    # Structure tensor components
    A = Ifx2
    B = Ify2
    C = Ifxy
    D = dimg * Ifx
    E = dimg * Ify
    
    # Dense optical flow calculations
    nf = window_height * window_width
    imH, imW = dimg.shape
    opt_flow = np.zeros((imH, imW, 2), float)
    th_img = np.zeros((imH, imW), float)
    
    for i in range(0, imH - window_height, 1):
        for j in range(0, imW - window_width, 1):
            # Window ranges
            r_st, r_en = i, i + window_height
            c_st, c_en = j, j + window_width
            
            # Numerator
            nx = np.sum(D[r_st:r_en, c_st:c_en])
            ny = np.sum(E[r_st:r_en, c_st:c_en])
            n = np.array([[nx, ny]])
            
            # Denominator
            dxx = np.sum(A[r_st:r_en, c_st:c_en])
            dyy = np.sum(B[r_st:r_en, c_st:c_en])
            dxy = np.sum(C[r_st:r_en, c_st:c_en])
            mat_A = np.array([[dxx, dxy], [dxy, dyy]])
            
            # Eigenvalues for validity
            evals, _ = np.linalg.eig(mat_A.T @ mat_A)
            min_ev = np.min(evals)
            tc = min_ev / nf
            
            # Optical flow
            h_val = [0, 0]
            if tc > eigenvalue_threshold:
                h_val = (n @ np.linalg.inv(mat_A)).flatten().tolist()
            
            # Store at center of window
            opt_flow[i + window_height // 2, j + window_width // 2] = h_val
            th_img[i + window_height // 2, j + window_width // 2] = tc
    
    # Invert Y component
    opt_flow[..., 0] *= -1
    
    return opt_flow, th_img


# Backward compatibility alias
lukas_kanade_dense = compute_dense_optical_flow


def visualize_optical_flow(optical_flow: np.ndarray, 
                          magnitude_threshold: float = 0.05) -> tuple:
    """
    Convert optical flow to HSV and BGR images for visualization.
    
    Hue is mapped to angle, Saturation is 255, and Value is magnitude.
    Uses the standard flow visualization color-coding scheme.
    
    Parameters
    ----------
    optical_flow : np.ndarray
        Optical flow with shape (H, W, 2) where [..., 0] is X
        and [..., 1] is Y
    magnitude_threshold : float, optional
        Magnitude threshold for pruning noise (default: 0.05)
        
    Returns
    -------
    hsv_image : np.ndarray
        HSV image with shape (H, W, 3) and uint8 dtype
    bgr_image : np.ndarray
        BGR image with shape (H, W, 3) and uint8 dtype
    """
    imH, imW, _ = optical_flow.shape
    hsv_image = np.zeros((imH, imW, 3), np.uint8)
    
    # Convert Cartesian to polar coordinates
    mag, ang = cv.cartToPolar(optical_flow[..., 0], optical_flow[..., 1])
    
    # Prune magnitude
    mag[mag < magnitude_threshold] = 0
    mag_ui8 = imrescale_uint8(mag)  # Scale to [0, 255]
    ang_180 = ang * (180 / (2 * np.pi))  # Scale to [0, 180]
    
    # Fill HSV image
    hsv_image[..., 0] = ang_180.astype(np.uint8)  # Hue
    hsv_image[..., 1] = 255  # Saturation
    hsv_image[..., 2] = mag_ui8  # Value
    
    # Convert to BGR
    bgr_image = cv.cvtColor(hsv_image.copy(), cv.COLOR_HSV2BGR)
    
    return hsv_image, bgr_image


# Backward compatibility alias
opt_flow_to_imgs = visualize_optical_flow


def farneback_optical_flow(img_f: np.ndarray, img_g: np.ndarray,
                           prior_flow: np.ndarray = None,
                           pyr_scale: float = 0.5, levels: int = 3,
                           winsize: int = 15, iters: int = 3,
                           poly_n: int = 5, poly_sigma: float = 1.2,
                           flags: int = 0) -> np.ndarray:
    """
    Farneback optical flow algorithm from OpenCV (dense).
    
    A fast and accurate dense optical flow implementation based on
    polynomial expansion.
    
    Parameters
    ----------
    img_f : np.ndarray
        First image in grayscale with shape (H, W)
    img_g : np.ndarray
        Second image in grayscale with shape (H, W)
    prior_flow : np.ndarray, optional
        Prior optical flow with shape (H, W, 2) or None
    pyr_scale : float, optional
        Pyramid scale factor (default: 0.5)
    levels : int, optional
        Number of pyramid levels (default: 3)
    winsize : int, optional
        Window size for averaging (default: 15)
    iters : int, optional
        Number of iterations at each level (default: 3)
    poly_n : int, optional
        Pixel neighborhood for polynomial expansion (default: 5)
    poly_sigma : float, optional
        Standard deviation of Gaussian (default: 1.2)
    flags : int, optional
        Algorithm flags (default: 0)
        
    Returns
    -------
    optical_flow : np.ndarray
        Dense optical flow with shape (H, W, 2)
        
    References
    ----------
    https://docs.opencv.org/4.x/dc/d6b/group__video__track.html#ga5d10ebbd59fe09c5f650289ec0ece5af
    """
    prior = None
    if prior_flow is not None:
        prior = np.array(prior_flow, np.float32)
    
    flow_cv = cv.calcOpticalFlowFarneback(
        img_f, img_g, prior,
        pyr_scale, levels, winsize, iters, poly_n, poly_sigma, flags
    ).astype(float)
    
    return flow_cv


# Backward compatibility alias
optical_flow_cvdense = farneback_optical_flow
