"""
Shi-Tomasi Corner Detector implementation.

Implements the Shi-Tomasi Corner Detector as described in [1].
Uses the minimum eigenvalue of the structure tensor as corner strength.

Both custom and OpenCV-based implementations are provided.

References:
    [1]: Shi, J. & Tomasi, C. (1994). "Good features to track." 
         IEEE Conference on Computer Vision and Pattern Recognition.
    [2]: https://docs.opencv.org/4.x/d8/dd8/tutorial_good_features_to_track.html
"""

import numpy as np
import cv2 as cv


def detect_shi_tomasi_corners(img: np.ndarray, gaussian_kernel_size: int = 5,
                              eigenvalue_threshold: float = 0.1, 
                              filter_duplicates: bool = True,
                              pixel_distance_threshold: int = 5) -> np.ndarray:
    """
    Detect corners using Shi-Tomasi corner detector.
    
    Implements the Shi-Tomasi corner detector from first principles.
    Uses the minimum eigenvalue of the structure tensor as corner strength.
    
    Parameters
    ----------
    img : np.ndarray
        Grayscale image with shape (H, W)
    gaussian_kernel_size : int, optional
        Size of Gaussian kernel for smoothing gradients (default: 5)
    eigenvalue_threshold : float, optional
        Minimum eigenvalue threshold for corner detection (default: 0.1)
    filter_duplicates : bool, optional
        If True, remove nearby duplicate corners (default: True)
    pixel_distance_threshold : int, optional
        Minimum pixel distance between corners (default: 5)
        
    Returns
    -------
    np.ndarray
        Detected corner points with shape (N, 2) in format [x, y]
    """
    # Sobel operation (for dx, dy)
    Ix = cv.Sobel(img, cv.CV_16S, 1, 0)
    Iy = cv.Sobel(img, cv.CV_16S, 0, 1)
    
    # Compute products of derivatives
    Ix2 = (Ix.astype(float) * Ix.astype(float))
    Iy2 = (Iy.astype(float) * Iy.astype(float))
    IxIy = (Ix.astype(float) * Iy.astype(float))
    
    # Gaussian Blur to gradients (for window)
    kernel = (gaussian_kernel_size, gaussian_kernel_size)
    A = cv.GaussianBlur(Ix2, kernel, 0)
    B = cv.GaussianBlur(Iy2, kernel, 0)
    C = cv.GaussianBlur(IxIy, kernel, 0)
    
    # Generalized matrix formation (structure tensor)
    gen_mat = np.zeros([*A.shape, 2, 2])
    h, w, _, _ = gen_mat.shape
    for i in range(h):
        for j in range(w):
            gen_mat[i, j, 0, 0] = A[i, j]
            gen_mat[i, j, 0, 1] = C[i, j]
            gen_mat[i, j, 1, 0] = C[i, j]
            gen_mat[i, j, 1, 1] = B[i, j]
    
    # Get eigenvalues
    eig_vals, _ = np.linalg.eig(gen_mat)
    min_ev = np.min(eig_vals, axis=2)  # Minimum eigenvalue
    
    # Normalize to [0, 1]
    R_corners = (min_ev - min_ev.min()) / min_ev.ptp()
    
    # Points passing threshold
    all_c = np.where(R_corners > eigenvalue_threshold)  # [y, x]
    
    if filter_duplicates:
        fpts = [[all_c[0][0], all_c[1][0]]]  # [Y, X]
        
        eu_dist = lambda p1, p2: (((p2[1]-p1[1])**2) + ((p2[0]-p1[0])**2))**0.5
        
        # Filtering process
        for py, px in zip(*all_c):
            dpx = np.array(fpts) - np.array([[py, px]])
            dist_vals = np.linalg.norm(dpx, axis=1)
            cl_ind = np.argmin(dist_vals)
            
            if eu_dist(fpts[cl_ind], [py, px]) > pixel_distance_threshold:
                # New point, far from existing
                fpts.append([py, px])
            else:
                # Close to existing point
                ay, ax = fpts[cl_ind]
                if R_corners[py, px] > R_corners[ay, ax]:
                    # Replace with stronger corner
                    fpts[cl_ind] = [py, px]
        
        res = np.array(fpts)[:, [1, 0]]  # [X, Y]
    else:
        res = np.stack((all_c[1], all_c[0])).T  # [X, Y]
    
    return res


# Backward compatibility alias
shi_tomasi_corner_detector = detect_shi_tomasi_corners


def detect_shi_tomasi_corners_opencv(img: np.ndarray, eigenvalue_threshold: float = 0.005,
                                    block_size: int = 3, kernel_size: int = 3, 
                                    filter_duplicates: bool = True,
                                    pixel_distance_threshold: int = 5) -> np.ndarray:
    """
    Detect corners using OpenCV's Shi-Tomasi corner detection.
    
    Uses OpenCV's optimized eigenvalue computation for corner detection.
    
    Parameters
    ----------
    img : np.ndarray
        Grayscale image with shape (H, W)
    eigenvalue_threshold : float, optional
        Minimum eigenvalue threshold (default: 0.005)
    block_size : int, optional
        Block size for eigenvalue computation (default: 3)
    kernel_size : int, optional
        Kernel size (default: 3)
    filter_duplicates : bool, optional
        If True, filter points to remove duplicates (default: True)
    pixel_distance_threshold : int, optional
        Minimum pixel distance between corners (default: 5)
        
    Returns
    -------
    np.ndarray
        Corner points with shape (N, 2) in format [x, y]
    """
    # Get eigenvalues and eigenvectors
    dst = cv.cornerEigenValsAndVecs(img, block_size, kernel_size)
    eig_vals = dst[..., 0:2]  # Eigenvalues
    min_ev = np.min(eig_vals, axis=2)  # Minimum eigenvalue
    
    all_c = np.where(min_ev > eigenvalue_threshold)  # [y, x]
    
    if filter_duplicates:
        fpts = [[all_c[0][0], all_c[1][0]]]  # [Y, X]
        
        eu_dist = lambda p1, p2: (((p2[1]-p1[1])**2) + ((p2[0]-p1[0])**2))**0.5
        
        R_corners = min_ev  # Response for corners
        
        # Filtering process
        for py, px in zip(*all_c):
            dpx = np.array(fpts) - np.array([[py, px]])
            dist_vals = np.linalg.norm(dpx, axis=1)
            cl_ind = np.argmin(dist_vals)
            
            if eu_dist(fpts[cl_ind], [py, px]) > pixel_distance_threshold:
                fpts.append([py, px])
            else:
                ay, ax = fpts[cl_ind]
                if R_corners[py, px] > R_corners[ay, ax]:
                    fpts[cl_ind] = [py, px]
        
        res = np.array(fpts)[:, [1, 0]]  # [X, Y]
    else:
        res = np.stack((all_c[1], all_c[0])).T  # [X, Y]
    
    return res


# Backward compatibility aliases
shi_tomasi_corner_opencv = detect_shi_tomasi_corners_opencv
