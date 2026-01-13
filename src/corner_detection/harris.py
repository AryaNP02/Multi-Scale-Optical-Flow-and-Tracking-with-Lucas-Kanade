"""
Harris Corner Detector implementation.

Implements the Harris Corner Detector as described in [1]. Aims to answer
part '(i)' in section 2.1: "Keypoint Selection: Selecting Pixels to Track"

The following are implemented through OpenCV:
- Sobel [4][5]: To get the image gradients (X and Y).
- GaussianBlur [2][3]: Applied to the gradients (window).

Official OpenCV tutorial at [6]

References:
    [1]: Harris, Chris, and Mike Stephens. "A combined corner and edge 
         detector." Alvey vision conference. Vol. 15. No. 50. 1988.
    [2]: https://docs.opencv.org/4.x/dc/dd3/tutorial_gausian_median_blur_bilateral_filter.html
    [3]: https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html#gaabe8c836e97159a9193fb0b11ac52cf1
    [4]: https://docs.opencv.org/4.x/d2/d2c/tutorial_sobel_derivatives.html
    [5]: https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html#gacea54f142e81b6758cb6f375ce782c8d
    [6]: https://docs.opencv.org/4.x/dc/d0d/tutorial_py_features_harris.html
"""

import numpy as np
import cv2 as cv


def detect_harris_corners(img: np.ndarray, k: float = 0.04, 
                          gaussian_kernel_size: int = 5,
                          filter_duplicates: bool = True, 
                          response_threshold: float = 0.02, 
                          pixel_distance_threshold: int = 5) -> np.ndarray:
    """
    Detect corners using Harris corner detector.
    
    Implements the Harris corner detector [1] from first principles.
    Detects corners by analyzing eigenvalues of the structure tensor.
    
    Parameters
    ----------
    img : np.ndarray
        Grayscale image with shape (H, W)
    k : float, optional
        Harris response weight for trace² term (default: 0.04)
    gaussian_kernel_size : int, optional
        Size of Gaussian kernel for smoothing gradients (default: 5)
    filter_duplicates : bool, optional
        If True, remove nearby duplicate corners (default: True)
    response_threshold : float, optional
        Minimum Harris response threshold (default: 0.02)
    pixel_distance_threshold : int, optional
        Minimum pixel distance between corners (default: 5)
        
    Returns
    -------
    np.ndarray
        Detected corner points with shape (N, 2) in format [x, y]
        
    References
    ----------
    [1]: Harris, C. & Stephens, M. (1988). "A combined corner and edge 
         detector." Alvey Vision Conference.
    """
    # Sobel operation (for dx, dy)
    Ix = cv.Sobel(img, cv.CV_16S, 1, 0)
    Iy = cv.Sobel(img, cv.CV_16S, 0, 1)
    
    # Compute products of derivatives
    Ix2 = (Ix.astype(float) * Ix.astype(float))
    Iy2 = (Iy.astype(float) * Iy.astype(float))
    IxIy = (Ix.astype(float) * Iy.astype(float))
    
    # Gaussian Blur to the gradients (for window)
    kernel = (gaussian_kernel_size, gaussian_kernel_size)
    A = cv.GaussianBlur(Ix2, kernel, 0)
    B = cv.GaussianBlur(Iy2, kernel, 0)
    C = cv.GaussianBlur(IxIy, kernel, 0)
    
    # Corner response
    M_det = A * B - (C ** 2)
    M_tr = A + B
    R = M_det - k * (M_tr) ** 2
    
    # Get corners only
    R_corners = R.copy()
    R_corners[R_corners < 0] = 0  # Only positive will remain
    
    # Normalize to [0, 1]
    R_corners = (R_corners - R_corners.min()) / R_corners.ptp()
    
    # All corner points above threshold
    all_c = np.where(R_corners >= response_threshold)  # [y, x]
    
    if filter_duplicates:
        # Filter to remove nearby duplicates
        fpts = [[all_c[0][0], all_c[1][0]]]  # Start with first point [Y, X]
        
        # Euclidean distance function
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
        
        res = np.array(fpts)[:, [1, 0]]  # Convert [Y, X] to [X, Y]
    else:
        res = np.stack((all_c[1], all_c[0])).T  # [X, Y]
    
    return res


# Backward compatibility alias
harris_corner_detector = detect_harris_corners


def detect_harris_corners_opencv(img: np.ndarray, block_size: int = 3, 
                                 kernel_size: int = 3,
                                 filter_duplicates: bool = True, 
                                 response_threshold: float = 0.15,
                                 pixel_distance_threshold: int = 5) -> np.ndarray:
    """
    Detect corners using OpenCV's Harris corner detection.
    
    Uses OpenCV's optimized eigenvalue computation for corner detection.
    
    Parameters
    ----------
    img : np.ndarray
        Grayscale image with shape (H, W)
    block_size : int, optional
        Block size for eigenvalue computation (default: 3)
    kernel_size : int, optional
        Kernel size (default: 3)
    filter_duplicates : bool, optional
        If True, filter points to remove duplicates (default: True)
    response_threshold : float, optional
        Minimum detection threshold (default: 0.15)
    pixel_distance_threshold : int, optional
        Pixel threshold for clustering (default: 5)
        
    Returns
    -------
    np.ndarray
        Corner points with shape (N, 2) in format [x, y]
    """
    # Get eigenvalues and eigenvectors
    dst = cv.cornerEigenValsAndVecs(img, block_size, kernel_size)
    eig_vals = dst[..., 0:2]  # Eigenvalues
    
    # Harris operator
    f = np.prod(eig_vals, axis=2) / (np.sum(eig_vals, axis=2) + 1e-5)
    R_corners = (f - f.min()) / f.ptp()  # Normalize
    
    all_c = np.where(R_corners >= response_threshold)  # [y, x]
    
    if filter_duplicates:
        fpts = [[all_c[0][0], all_c[1][0]]]  # [Y, X]
        
        eu_dist = lambda p1, p2: (((p2[1]-p1[1])**2) + ((p2[0]-p1[0])**2))**0.5
        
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


# Backward compatibility alias
harris_corner_opencv = detect_harris_corners_opencv
