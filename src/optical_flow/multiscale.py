"""
Multi-scale optical flow refinement.

Contains functions for refining optical flow and performing multi-scale
computations of optical flow in image pyramids using coarse-to-fine strategy.
"""

import numpy as np
import cv2 as cv
from .lucas_kanade import compute_dense_optical_flow, compute_sparse_optical_flow


def refine_optical_flow_grid(img_f: np.ndarray, img_g: np.ndarray,
                             window_height: int, window_width: int,
                             prior_optical_flow: tuple, scale_factor: float = 15,
                             eigenvalue_threshold: float = 1.0) -> np.ndarray:
    """
    Refine optical flow using priors (grid-based technique).
    
    Warps the second image according to prior optical flow, then computes
    refinement flow on the warped image.
    
    Parameters
    ----------
    img_f : np.ndarray
        First image with shape (H, W) or (H, W, 3)
    img_g : np.ndarray
        Second image with shape (H, W) or (H, W, 3)
    window_height : int
        Window height for flow computation
    window_width : int
        Window width for flow computation
    prior_optical_flow : tuple
        Tuple of (positions, optical_flow) each with shape (N, 2)
    scale_factor : float, optional
        Scaling factor for optical flow (default: 15)
    eigenvalue_threshold : float, optional
        Eigenvalue threshold for flow validity (default: 1.0)
        
    Returns
    -------
    refined_flow : np.ndarray
        Refined optical flow with shape (N, 2)
    """
    
    def get_mod_img(img1, positions_np, optical_flow_np, scale_factor, 
                   window_height, window_width):
        """Generate modified image based on optical flow prior."""
        # Scale and round optical flow
        opt_flow_filtered = np.rint(optical_flow_np * scale_factor).astype(int)
        # Apply flow to positions (note: [1,0] converts X,Y to W,H)
        pos_filtered_np = positions_np + opt_flow_filtered[:, [1, 0]]
        
        img_modified = img1.copy()
        imH, imW = img1.shape[:2]
        
        for i in range(len(pos_filtered_np)):
            # Source patch bounds
            spxmin = positions_np[i, 1] - window_width // 2
            spxmax = positions_np[i, 1] + window_width // 2
            spymin = positions_np[i, 0] - window_height // 2
            spymax = positions_np[i, 0] + window_height // 2
            
            # Destination patch bounds
            dpxmin = pos_filtered_np[i, 1] - window_width // 2
            dpxmax = pos_filtered_np[i, 1] + window_width // 2
            dpymin = pos_filtered_np[i, 0] - window_height // 2
            dpymax = pos_filtered_np[i, 0] + window_height // 2
            
            # Shifts for window clipping
            sxmin, sxmax, symin, symax = 0, 0, 0, 0
            
            # Handle out-of-bounds destinations
            if dpxmin < 0:
                sxmin = 0 - dpxmin
            if dpxmax > imW:
                sxmax = imW - dpxmax
            if dpymin < 0:
                symin = 0 - dpymin
            if dpymax > imH:
                symax = imH - dpymax
            
            # Update bounds
            dpxmin += sxmin
            dpxmax += sxmax
            dpymin += symin
            dpymax += symax
            
            # Copy patch to modified image
            img_modified[dpymin:dpymax, dpxmin:dpxmax] = \
                img1[spymin+symin:spymax+symax,
                     spxmin+sxmin:spxmax+sxmax]
        
        return img_modified
    
    # Extract prior optical flow
    pos_np, opt_flow_np = prior_optical_flow
    
    # Generate modified image using prior
    img_f_modified = get_mod_img(img_f, pos_np, opt_flow_np, scale_factor,
                                window_height, window_width)
    
    # Convert to grayscale if needed
    imgf = img_f_modified.copy()
    if len(img_f.shape) == 3:
        imgf = cv.cvtColor(imgf, cv.COLOR_BGR2GRAY)
    
    imgg = img_g.copy()
    if len(img_g.shape) == 3:
        imgg = cv.cvtColor(imgg, cv.COLOR_BGR2GRAY)
    
    # Compute optical flow on modified images
    _, noflow_np, _ = compute_sparse_optical_flow(imgf, imgg, window_height, window_width,
                                                   eigenvalue_threshold)
    
    # Add refinement to prior
    refined_flow = noflow_np + opt_flow_np
    
    return refined_flow


# Backward compatibility alias
opt_flow_refine_grid = refine_optical_flow_grid


def compute_multiscale_optical_flow(img_f: np.ndarray, img_g: np.ndarray,
                                   num_levels: int, window_height: int, 
                                   window_width: int,
                                   scale_factor: float = 7,
                                   eigenvalue_threshold: float = 0.05) -> tuple:
    """
    Multi-scale optical flow computation in image pyramid.
    
    Computes optical flow at the coarsest level, then refines at progressively
    finer levels using a coarse-to-fine strategy.
    
    Parameters
    ----------
    img_f : np.ndarray
        First image with shape (H, W, 3)
    img_g : np.ndarray
        Second image with shape (H, W, 3)
    num_levels : int
        Number of pyramid levels
    window_height : int
        Window height for flow computation
    window_width : int
        Window width for flow computation
    scale_factor : float, optional
        Scaling factor for pyramid (default: 7)
    eigenvalue_threshold : float, optional
        Eigenvalue threshold for flow validity (default: 0.05)
        
    Returns
    -------
    output_coordinates : np.ndarray
        Output coordinates with shape (N, 2)
    output_optical_flow : np.ndarray
        Output optical flow with shape (N, 2)
    """
    
    def interp_opflow(old_img, new_img, old_flow):
        """Interpolate optical flow to finer level."""
        old_img = old_img.copy()
        new_img = new_img.copy()
        old_flow = old_flow.copy()
        
        # Reshape flow to grid
        flow1 = old_flow.reshape(
            old_img.shape[0] // window_height,
            old_img.shape[1] // window_width, 2
        )
        
        # New flow grid (double size)
        dst_coords = np.zeros((
            new_img.shape[0] // window_height,
            new_img.shape[1] // window_width, 2
        ))
        
        # Fill new grid with old values at corners
        for i in range(flow1.shape[0]):
            for j in range(flow1.shape[1]):
                dst_coords[2*i, 2*j] = flow1[i, j]
        
        # Get coordinates
        coords = []
        for i in range(new_img.shape[0] // window_height):
            for j in range(new_img.shape[1] // window_width):
                coords.append([i*window_height + window_height//2, 
                             j*window_width + window_width//2])
        
        coords_np = np.array(coords)
        new_flow = dst_coords.reshape(-1, 2)
        
        return coords_np, new_flow
    
    # Start at coarsest level
    img1_s = cv.resize(img_f, None, None,
                      0.5**(num_levels-1), 0.5**(num_levels-1),
                      cv.INTER_LINEAR)
    img2_s = cv.resize(img_g, None, None,
                      0.5**(num_levels-1), 0.5**(num_levels-1),
                      cv.INTER_LINEAR)
    
    # Initial optical flow at coarsest level
    coords, oflow, _ = compute_sparse_optical_flow(
        cv.cvtColor(img1_s.copy(), cv.COLOR_BGR2GRAY),
        cv.cvtColor(img2_s.copy(), cv.COLOR_BGR2GRAY),
        window_height, window_width, eigenvalue_threshold
    )
    
    # Refine at coarsest level
    noflow = refine_optical_flow_grid(img1_s, img2_s, window_height, window_width,
                                     (coords, oflow), scale_factor, eigenvalue_threshold)
    
    # Multi-level refinement
    for levels in range(num_levels-1, 0, -1):
        # New scale (finer level)
        img1_ns = cv.resize(img_f, None, None,
                           0.5**(levels-1), 0.5**(levels-1),
                           cv.INTER_LINEAR)
        img2_ns = cv.resize(img_g, None, None,
                           0.5**(levels-1), 0.5**(levels-1),
                           cv.INTER_LINEAR)
        
        # Interpolate prior optical flow
        coords_np, oflow_np = interp_opflow(img1_s, img1_ns, noflow)
        
        # Refine at this level
        nflow = refine_optical_flow_grid(img1_ns, img2_ns, window_height, window_width,
                                        (coords_np, oflow_np), scale_factor,
                                        eigenvalue_threshold)
        
        # Update for next iteration
        img1_s = img1_ns.copy()
        img2_s = img2_ns.copy()
        noflow = nflow.copy()
    
    output_coordinates = coords_np
    output_optical_flow = nflow
    
    return output_coordinates, output_optical_flow


# Backward compatibility alias
opt_flow_multiscale_grid = compute_multiscale_optical_flow
