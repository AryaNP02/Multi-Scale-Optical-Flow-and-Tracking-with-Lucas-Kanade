<<<<<<< HEAD
# Multi-Scale Optical Flow and Tracking with Lucas-Kanade

A comprehensive implementation of optical flow estimation using Lucas-Kanade method with multi-scale pyramidal refinement and inverse compositional tracking for robust motion estimation in video sequences.

## 🎯 What This Project Does

**Core Problem**: Estimating pixel-level motion between consecutive frames in video sequences

Optical flow is the pattern of apparent motion of objects in a visual scene caused by relative movement between the observer and the scene. This project solves the fundamental computer vision challenge of **tracking where each pixel moves from one frame to the next**, which is essential for understanding dynamic scenes.

### The Challenge
Given two consecutive images, determine:
- **Where did each pixel move?** (displacement vector)
- **How fast is it moving?** (magnitude)
- **In what direction?** (angle)

### What Makes It Hard?
- Pixels can move in any direction with varying speeds
- Objects can occlude each other
- Lighting conditions change
- Textureless regions provide no trackable features
- Large displacements violate standard assumptions

### Our Solution
This implementation provides a **multi-method approach**:
1. **Single-scale Lucas-Kanade**: Fast, accurate for small motions
2. **Multi-scale pyramidal refinement**: Handles large displacements (10+ pixels)
3. **Inverse compositional tracking**: Efficient template-based tracking with drift correction

**Key Innovation**: By combining these methods, we achieve robust motion estimation across diverse scenarios—from natural scenes to challenging medical imaging applications where tissues undergo non-rigid deformation.

---

## 📋 Overview

This project implements dense and sparse optical flow estimation algorithms based on the classic Lucas-Kanade method with several advanced extensions:

- **Single-Scale Lucas-Kanade**: Forward-additive sparse optical flow with Harris and Shi-Tomasi corner detection
- **Multi-Scale Coarse-to-Fine**: Pyramidal refinement for handling large displacements
- **Inverse Compositional**: Efficient template tracking with drift correction for medical imaging applications

## 🎯 Features

- ✅ Harris and Shi-Tomasi corner detectors for robust keypoint selection
- ✅ Single-scale Lucas-Kanade optical flow with structure tensor validation
- ✅ Multi-resolution pyramidal refinement (3+ levels)
- ✅ Inverse compositional alignment for efficient tracking
- ✅ Template drift correction for long sequence tracking
- ✅ Average End Point Error (EPE) evaluation on Middlebury dataset
- ✅ HSV color-coded flow visualization
- ✅ Medical imaging application (ultrasound vessel tracking)

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    INPUT IMAGE SEQUENCE                      │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              PREPROCESSING & FEATURE DETECTION               │
│  • Grayscale conversion & normalization [0,1]                │
│  • Harris Corner Detector (λ₁, λ₂ analysis)                  │
│  • Shi-Tomasi Corner Detector (min eigenvalue)               │
└──────────────────────┬──────────────────────────────────────┘
                       │
        ┌──────────────┴──────────────┐
        │                             │
        ▼                             ▼
┌──────────────────┐        ┌──────────────────────┐
│  SINGLE-SCALE    │        │   MULTI-SCALE        │
│  LUCAS-KANADE    │        │   LUCAS-KANADE       │
└────────┬─────────┘        └──────────┬───────────┘
         │                              │
         │  ┌───────────────────────────┘
         │  │
         ▼  ▼
┌─────────────────────────────────────────────────────────────┐
│              OPTICAL FLOW COMPUTATION                        │
│                                                               │
│  Forward-Additive Method:                                    │
│  • Structure tensor A^T A computation                        │
│  • Rank-2 validation (eigenvalue threshold τ=0.01)           │
│  • Minimize: Σ[F(x+h) - G(x)]² over window R                │
│  • Solve: h = [Σ(∂F/∂x, ∂F/∂y)^T (G-F)] · (A^T A)^(-1)     │
│                                                               │
│  Multi-Scale Refinement:                                     │
│  • Level L: Gaussian smooth + downsample by 2^(1-L)          │
│  • Compute flow at coarsest level                            │
│  • For each level: upscale flow by 2×, refine with           │
│    OpticalFlowRefine(I₁, I₂, w, u₀, v₀)                      │
│  • u = u₀ + Δu, v = v₀ + Δv (iterative refinement)          │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│         INVERSE COMPOSITIONAL TRACKING (OPTIONAL)            │
│  • Template-based tracking with single reference frame       │
│  • Iterative minimization: A·Δp = b where Δp = (u,v)^T      │
│  • Sub-pixel interpolation using OpenCV                      │
│  • Drift correction: weighted template update                │
│  • Application: Ultrasound vessel tracking (100 frames)      │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              OUTPUT & VISUALIZATION                          │
│  • Flow vectors (u, v) per pixel/keypoint                    │
│  • HSV color-coded flow (hue=direction, value=magnitude)     │
│  • Quiver plots overlaid on frames                           │
│  • Average EPE computation against ground truth              │
│  • Video compilation of flow sequences                       │
└─────────────────────────────────────────────────────────────┘
```

## 📐 Mathematical Foundation

### Brightness Constancy Constraint
```
I(x, y, t) = I(x + u, y + v, t + 1)
```

### Optical Flow Equation (First-order Taylor expansion)
```
Iₓ·u + Iᵧ·v + Iₜ = 0
∇I · [u, v]^T = -Iₜ
```

### Lucas-Kanade Objective Function
```
E(u, v) = Σ [F(x + h) - G(x)]²  over window R
        x∈R
```

### Structure Tensor (Must be rank-2 for invertibility)
```
A^T A = [ Σ(∂F/∂x)²      Σ(∂F/∂x·∂F/∂y) ]
        [ Σ(∂F/∂x·∂F/∂y) Σ(∂F/∂y)²      ]
```

### Solution
```
h = [hₓ, hᵧ]^T = [Σ(∂F/∂x, ∂F/∂y)^T(G(x) - F(x))] · (A^T A)^(-1)
```

## 🔬 Key Algorithms

### 1. Harris Corner Detector
- Computes structure tensor eigenvalues λ₁, λ₂
- Corner response: R = λ₁·λ₂ - k(λ₁ + λ₂)² where k ≈ 0.04-0.06
- Selects pixels where R > threshold

### 2. Shi-Tomasi Corner Detector  
- Uses minimum eigenvalue: R = min(λ₁, λ₂)
- Better corner detection than Harris for tracking
- Threshold: τ = 0.01 (typical value)

### 3. Single-Scale Lucas-Kanade
```python
def LukasKanadeForwardAdditive(Img1, Img2, windowSize):
    # Compute image gradients Iₓ, Iᵧ, Iₜ
    # For each window:
    #   - Build structure tensor A^T A
    #   - Check rank-2 condition (eigenvalues)
    #   - Solve linear system for (u, v)
    return u, v
```

### 4. Multi-Scale Coarse-to-Fine
```python
def MultiScaleLucasKanade(Img1, Img2, windowSize, numLevels):
    # Step 1: Build Gaussian pyramid (downsample by 2^(1-L))
    # Step 2: Compute flow at coarsest level
    # Step 3: For each level L from coarse to fine:
    #   - Upscale previous flow by 2×
    #   - Refine with OpticalFlowRefine(I₁, I₂, w, u₀, v₀)
    return u, v
```

### 5. Inverse Compositional Tracker
```python
def LukasKanadeInverseCompositional(Img1, Img2, rect):
    # Initialize template from Img1[rect]
    # Iterate until convergence:
    #   - Warp Img2 to template space
    #   - Compute gradient on template (precomputed)
    #   - Solve A·Δp = b for parameter update
    #   - Update warp: W(x; p) ← W(x; p) ∘ W(x; Δp)^(-1)
    return u, v
```

## 📊 Evaluation Metrics

### Average End Point Error (EPE)
```
EPE = (1/N) Σ sqrt((u_gt - u_pred)² + (v_gt - v_pred)²)
```

### Structure Tensor Conditioning
- Eigenvalue ratio: σ₁/σ₂ ≈ 1 (well-conditioned)
- Threshold τ eliminates poorly conditioned regions

## 🗂️ Dataset

**Middlebury Optical Flow Dataset**
- `all-frames-colour/`: Color image sequences
- `ground-truth/`: Ground truth flow fields (.flo format)
- `ground-truth-interp/`: Interpolated ground truth
- `usseq.mat`: Medical ultrasound sequence (100 frames, 3D matrix)

## 🚀 Usage

### Single-Scale Optical Flow
```python
import cv2
import numpy as np

# Load images
img1 = cv2.imread('frame1.png', cv2.IMREAD_GRAYSCALE) / 255.0
img2 = cv2.imread('frame2.png', cv2.IMREAD_GRAYSCALE) / 255.0

# Detect corners
corners = ShiTomasiCornerDetector(img1, maxCorners=500, qualityLevel=0.01)

# Compute optical flow
u, v = LukasKanadeForwardAdditive(img1, img2, windowSize=(15, 15))

# Visualize
flow_hsv = flow_to_hsv_visualization(u, v)
cv2.imshow('Optical Flow', flow_hsv)
```

### Multi-Scale Tracking
```python
# Multi-resolution flow
u, v = MultiScaleLucasKanade(img1, img2, windowSize=(15, 15), numLevels=3)

# Evaluate
epe = compute_average_epe(u_pred, v_pred, u_gt, v_gt)
print(f'Average EPE: {epe:.3f}')
```

### Ultrasound Vessel Tracking
```python
import scipy.io

# Load ultrasound sequence
data = scipy.io.loadmat('usseq.mat')
frames = data['frames']  # Shape: (height, width, num_frames)

# Initial bounding box
rect = [255, 105, 310, 170]  # [x1, y1, x2, y2]

# Track with drift correction
tracked_rects = TrackUsSequenceWithTemplateCorrection(frames, rect)
```

## 📈 Results & Analysis

### Window Size Trade-offs
- **Small window (5×5)**: High accuracy, more false matches, longer computation
- **Large window (25×25)**: Faster, robust to noise, but violates constant motion assumption
- **Optimal**: 15×15 to 21×21 for most scenes

### Multi-Scale Benefits
- Handles displacements > 10 pixels effectively
- Reduces aperture problem through hierarchical refinement
- 2× upsampling per level with 3-5 pyramid levels

### Failure Cases
1. **Occlusions**: Corners disappear, no patch correspondence
2. **In-plane rotations**: Violates small motion assumption at high angular velocities
3. **Lack of texture**: Planar surfaces with uniform illumination
4. **Fast shadows**: Moving illumination creates false motion

## 🎨 Visualization

### HSV Color Coding
- **Hue (0-180°)**: Flow direction
- **Saturation**: Fixed at maximum
- **Value**: Flow magnitude (bright = fast motion, dark = slow/static)

This representation allows intuitive understanding of motion patterns in a single image.

## 🛠️ Dependencies

```
numpy>=1.19.0
opencv-python>=4.5.0
scipy>=1.5.0
matplotlib>=3.3.0
```

## 📝 Implementation Details

### Assumptions
1. **Brightness constancy**: Pixel intensity remains constant across frames
2. **Spatial coherence**: Neighboring pixels have similar motion
3. **Small motion**: Displacement < window size (relaxed in multi-scale)
4. **Gaussian noise**: Error distribution is Gaussian (L2 minimization)

### Threshold τ Selection
- τ = 0.01 (typical): Eliminates ~10-20% of unreliable points
- Lower τ: More points tracked, but with potential instability
- Higher τ: Fewer but more reliable flow estimates

### Template Drift Correction
```python
# Weighted update to prevent drift
T_new = α · T_current + (1-α) · T_initial
# where α ≈ 0.9-0.95
```

## 🔍 Technical Highlights

- **Sub-pixel accuracy**: Bilinear interpolation for fractional pixel movements
- **Iterative refinement**: Converges when ||Δp|| < 0.01 pixels
- **Rank-2 validation**: Ensures structure tensor is invertible (det(A^T A) ≠ 0)
- **Pyramidal decomposition**: Factor of 2 downsampling per level
- **Medical imaging**: Handles non-rigid deformation in ultrasound sequences

## 📚 References

1. Lucas & Kanade (1981): "An Iterative Image Registration Technique with an Application to Stereo Vision"
2. Harris & Stephens (1988): "A Combined Corner and Edge Detector"
3. Shi & Tomasi (1994): "Good Features to Track"
4. Bouguet (2001): "Pyramidal Implementation of the Affine Lucas Kanade Feature Tracker"
5. Baker & Matthews (2004): "Lucas-Kanade 20 Years On: A Unifying Framework"

## 🎯 Applications

- Video frame interpolation (slow motion effects)
- Motion segmentation and object tracking
- Visual odometry for robotics
- Medical imaging analysis (ultrasound, MRI)
- Action recognition and gesture analysis
- Video stabilization

## ⚙️ Configuration

Key parameters for optimal performance:

| Parameter | Value | Description |
|-----------|-------|-------------|
| windowSize | 15×15 | Spatial neighborhood for flow computation |
| τ (threshold) | 0.01 | Eigenvalue threshold for stability |
| numLevels | 3-5 | Pyramid levels for multi-scale |
| maxCorners | 500 | Maximum corners to track (Shi-Tomasi) |
| qualityLevel | 0.01 | Corner quality threshold |

##  Use Cases

### 1. **Cardiac Motion Analysis**
**Application**: Tracking heart wall movement in echocardiography
- **Problem**: Assess myocardial contractility and detect regional wall motion abnormalities
- **Solution**: Multi-scale Lucas-Kanade tracks tissue displacement frame-by-frame
- **Clinical Value**: Early detection of ischemia, infarction, or cardiomyopathy
- **Implementation**: Apply to 2D/3D ultrasound sequences with template drift correction to handle respiratory motion

### 2. **Vascular Flow Quantification**
**Application**: Blood vessel tracking in ultrasound imaging (as demonstrated in this project)
- **Problem**: Monitor vessel diameter changes during cardiac cycle for arterial stiffness assessment
- **Solution**: Inverse compositional tracker with 100-frame stability maintains vessel boundary through pulsatile motion
- **Clinical Value**: Non-invasive assessment of atherosclerosis risk, endothelial function
- **Metrics**: Measure intima-media thickness (IMT) changes, flow-mediated dilation (FMD)

---
=======
# Multi-Scale-Optical-Flow-and-Tracking-with-Lucas-Kanade
>>>>>>> d9f3f6ab1ba02f103b3ced9396b8ac17de9efd90
