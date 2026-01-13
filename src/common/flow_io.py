"""
Optical flow I/O and visualization utilities.

Source: https://github.com/sampepose/flownet2-tf/blob/master/src/flowlib.py
"""

import matplotlib.pyplot as plt
import numpy as np


UNKNOWN_FLOW_THRESH = 1e7


def show_flow(filename: str) -> None:
    """
    Visualize optical flow map using matplotlib.
    
    Parameters
    ----------
    filename : str
        Path to optical flow .flo file
    """
    flow = read_flow(filename)
    img = flow_to_image(flow)
    plt.imshow(img)
    plt.show()


def read_flow(filename: str) -> np.ndarray:
    """
    Read optical flow from Middlebury .flo file.
    
    Parameters
    ----------
    filename : str
        Path to the .flo file
        
    Returns
    -------
    np.ndarray
        Optical flow data with shape (H, W, 2)
    """
    with open(filename, 'rb') as f:
        magic = np.fromfile(f, np.float32, count=1)
        
        if 202021.25 != magic:
            print('Magic number incorrect. Invalid .flo file')
            return None
            
        w = int(np.fromfile(f, np.int32, count=1)[0])
        h = int(np.fromfile(f, np.int32, count=1)[0])
        
        data2d = np.fromfile(f, np.float32, count=2 * w * h)
        # Reshape to (height, width, 2)
        data2d = np.resize(data2d, (h, w, 2))
        
    return data2d


def flow_to_image(flow: np.ndarray) -> np.ndarray:
    """
    Convert optical flow to Middlebury color code image.
    
    Parameters
    ----------
    flow : np.ndarray
        Optical flow with shape (H, W, 2)
        
    Returns
    -------
    np.ndarray
        RGB image representation of optical flow
    """
    u = flow[:, :, 0]
    v = flow[:, :, 1]

    maxu = -999.
    maxv = -999.
    minu = 999.
    minv = 999.

    idxUnknow = (abs(u) > UNKNOWN_FLOW_THRESH) | (abs(v) > UNKNOWN_FLOW_THRESH)
    u[idxUnknow] = 0
    v[idxUnknow] = 0

    maxu = max(maxu, np.max(u))
    minu = min(minu, np.min(u))

    maxv = max(maxv, np.max(v))
    minv = min(minv, np.min(v))

    rad = np.sqrt(u ** 2 + v ** 2)
    maxrad = max(-1, np.max(rad))

    u = u / (maxrad + np.finfo(float).eps)
    v = v / (maxrad + np.finfo(float).eps)

    img = compute_color(u, v)

    idx = np.repeat(idxUnknow[:, :, np.newaxis], 3, axis=2)
    img[idx] = 0

    return np.uint8(img)


def compute_color(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Compute optical flow color map.
    
    Parameters
    ----------
    u : np.ndarray
        Horizontal flow component
    v : np.ndarray
        Vertical flow component
        
    Returns
    -------
    np.ndarray
        Color-coded optical flow image
    """
    [h, w] = u.shape
    img = np.zeros([h, w, 3])
    nanIdx = np.isnan(u) | np.isnan(v)
    u[nanIdx] = 0
    v[nanIdx] = 0

    colorwheel = make_color_wheel()
    ncols = np.size(colorwheel, 0)

    rad = np.sqrt(u**2 + v**2)

    a = np.arctan2(-v, -u) / np.pi

    fk = (a + 1) / 2 * (ncols - 1) + 1

    k0 = np.floor(fk).astype(int)

    k1 = k0 + 1
    k1[k1 == ncols + 1] = 1
    f = fk - k0

    for i in range(0, np.size(colorwheel, 1)):
        tmp = colorwheel[:, i]
        col0 = tmp[k0 - 1] / 255
        col1 = tmp[k1 - 1] / 255
        col = (1 - f) * col0 + f * col1

        idx = rad <= 1
        col[idx] = 1 - rad[idx] * (1 - col[idx])
        notidx = np.logical_not(idx)

        col[notidx] *= 0.75
        img[:, :, i] = np.uint8(np.floor(255 * col * (1 - nanIdx)))

    return img


def make_color_wheel() -> np.ndarray:
    """
    Generate color wheel according to Middlebury color code.
    
    Returns
    -------
    np.ndarray
        Color wheel with shape (ncols, 3)
    """
    RY = 15
    YG = 6
    GC = 4
    CB = 11
    BM = 13
    MR = 6

    ncols = RY + YG + GC + CB + BM + MR

    colorwheel = np.zeros([ncols, 3])

    col = 0

    # RY
    colorwheel[0:RY, 0] = 255
    colorwheel[0:RY, 1] = np.transpose(np.floor(255 * np.arange(0, RY) / RY))
    col += RY

    # YG
    colorwheel[col:col+YG, 0] = 255 - np.transpose(np.floor(255 * np.arange(0, YG) / YG))
    colorwheel[col:col+YG, 1] = 255
    col += YG

    # GC
    colorwheel[col:col+GC, 1] = 255
    colorwheel[col:col+GC, 2] = np.transpose(np.floor(255 * np.arange(0, GC) / GC))
    col += GC

    # CB
    colorwheel[col:col+CB, 1] = 255 - np.transpose(np.floor(255 * np.arange(0, CB) / CB))
    colorwheel[col:col+CB, 2] = 255
    col += CB

    # BM
    colorwheel[col:col+BM, 2] = 255
    colorwheel[col:col+BM, 0] = np.transpose(np.floor(255 * np.arange(0, BM) / BM))
    col += BM

    # MR
    colorwheel[col:col+MR, 2] = 255 - np.transpose(np.floor(255 * np.arange(0, MR) / MR))
    colorwheel[col:col+MR, 0] = 255

    return colorwheel
