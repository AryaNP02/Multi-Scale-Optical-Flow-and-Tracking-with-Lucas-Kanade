"""
Centralized configuration file for optical flow and tracking project.

This module contains all configurable parameters for:
- Corner detection (Harris and Shi-Tomasi)
- Lucas-Kanade optical flow (single-scale and multi-scale)
- Image processing and visualization
"""

from dataclasses import dataclass
from typing import Tuple


# ============================================================================
# CORNER DETECTION CONFIGURATION
# ============================================================================

@dataclass
class HarrisDetectorConfig:
    """Harris corner detector parameters."""
    
    # Harris response computation
    k: float = 0.04  # Harris weight parameter (trace² term)
    sobel_kernel_size: int = 3  # Sobel derivative kernel size
    gaussian_kernel_size: int = 5  # Gaussian smoothing kernel for gradients
    
    # Non-maximum suppression
    use_nms: bool = True  # Apply non-maximum suppression
    nms_min_threshold: float = 0.02  # Minimum Harris response threshold
    nms_pixel_distance: int = 5  # Minimum pixel distance between corners
    
    # Filtering parameters
    filter_eigvals: bool = True  # Filter corners by eigenvalue threshold
    eigenvalue_threshold: float = 0.01  # Minimum eigenvalue ratio


@dataclass
class ShiTomasiDetectorConfig:
    """Shi-Tomasi corner detector parameters."""
    
    # Corner response computation
    sobel_kernel_size: int = 3  # Sobel derivative kernel size
    gaussian_kernel_size: int = 5  # Gaussian smoothing kernel
    
    # Non-maximum suppression
    use_nms: bool = True
    nms_min_threshold: float = 0.02
    nms_pixel_distance: int = 5
    
    # Filtering
    filter_eigvals: bool = True
    eigenvalue_threshold: float = 0.01


# ============================================================================
# LUCAS-KANADE OPTICAL FLOW CONFIGURATION
# ============================================================================

@dataclass
class LucasKanadeConfig:
    """Single-scale Lucas-Kanade optical flow parameters."""
    
    # Window configuration
    window_height: int = 25
    window_width: int = 25
    window_stride: int = 1  # Stride for computing flow (1=dense, >1=sparse grid)
    
    # Convergence and validation
    eigenvalue_threshold: float = 1.0  # Minimum eigenvalue for valid flow
    max_iterations: int = 100  # Maximum iterations for convergence
    convergence_threshold: float = 0.01  # Convergence criterion
    
    # Gradient computation
    sobel_kernel_size: int = 3  # For computing image gradients
    gaussian_kernel_size: int = 5  # For smoothing gradients


@dataclass
class MultiScaleConfig:
    """Multi-scale pyramidal Lucas-Kanade parameters."""
    
    # Pyramid configuration
    num_levels: int = 3  # Number of pyramid levels
    scale_factor: float = 0.5  # Downsampling factor between levels
    
    # Refinement
    num_refinement_iterations: int = 5  # Iterations at each level
    
    # Gaussian smoothing for pyramid
    gaussian_kernel_size: int = 5
    gaussian_sigma: float = 1.0


# ============================================================================
# IMAGE PROCESSING CONFIGURATION
# ============================================================================

@dataclass
class ImageProcessingConfig:
    """Image processing and normalization parameters."""
    
    # Image preprocessing
    normalize_to_unit: bool = True  # Normalize images to [0, 1]
    
    # Visualization
    use_hsv_colormap: bool = True  # Use HSV color mapping for flow visualization
    colormap_scale: float = 10.0  # Scale factor for flow magnitude visualization


# ============================================================================
# DATASET CONFIGURATION
# ============================================================================

@dataclass
class DatasetConfig:
    """Dataset and file paths configuration."""
    
    # Middlebury dataset paths
    color_frames_dir: str = "../data/all-frames-colour"
    ground_truth_flow_dir: str = "../data/ground-truth-flow"
    interpolated_flow_dir: str = "../data/ground-truth-interp"
    results_output_dir: str = "../results"
    
    # Dataset sequences
    sequences: Tuple[str, ...] = ("Grove3", "RubberWhale", "Urban2")
    
    # Frame configuration
    frame_numbers: Tuple[int, ...] = (8, 9, 10)  # Frames to process
    
    # Evaluation
    unknown_flow_threshold: float = 1e7  # Threshold for invalid flow values


# ============================================================================
# VISUALIZATION CONFIGURATION
# ============================================================================

@dataclass
class VisualizationConfig:
    """Visualization and output parameters."""
    
    # Display settings
    show_intermediate_results: bool = True
    figure_dpi: int = 100
    figure_size: Tuple[int, int] = (12, 8)
    
    # Flow visualization
    flow_color_saturation: float = 1.0
    flow_magnitude_scale: float = 10.0
    
    # Output format
    save_figures: bool = True
    figure_format: str = "png"  # Format: png, pdf, jpg
    figure_quality: int = 300  # DPI for saved figures


# ============================================================================
# PROJECT-WIDE CONFIGURATION
# ============================================================================

@dataclass
class ProjectConfig:
    """Main project configuration container."""
    
    # Sub-configurations
    harris: HarrisDetectorConfig = HarrisDetectorConfig()
    shi_tomasi: ShiTomasiDetectorConfig = ShiTomasiDetectorConfig()
    lucas_kanade: LucasKanadeConfig = LucasKanadeConfig()
    multiscale: MultiScaleConfig = MultiScaleConfig()
    image_processing: ImageProcessingConfig = ImageProcessingConfig()
    dataset: DatasetConfig = DatasetConfig()
    visualization: VisualizationConfig = VisualizationConfig()
    
    # General settings
    random_seed: int = 42  # For reproducibility
    verbose: bool = True  # Print debug information
    device: str = "cpu"  # Device for computation: "cpu" or "cuda"


# ============================================================================
# SINGLETON INSTANCE
# ============================================================================

# Global configuration instance
CONFIG = ProjectConfig()


def get_config() -> ProjectConfig:
    """Get the global project configuration."""
    return CONFIG


def update_config(**kwargs) -> None:
    """
    Update configuration parameters.
    
    Parameters
    ----------
    **kwargs : dict
        Configuration parameters to update.
        Supports nested updates via dot notation: e.g., "harris.k=0.05"
    """
    for key, value in kwargs.items():
        if "." in key:
            # Handle nested updates
            parts = key.split(".")
            obj = CONFIG
            for part in parts[:-1]:
                obj = getattr(obj, part)
            setattr(obj, parts[-1], value)
        else:
            setattr(CONFIG, key, value)
