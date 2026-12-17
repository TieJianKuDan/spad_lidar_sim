"""Load NYU Depth V2 frames in native metres."""

from pathlib import Path

import cv2
import numpy as np

N_FRAMES = 1449
BORDER = 10
DEPTH_RANGE = (0.0, 10.24)
DEFAULT_SOURCE = "dataset/nyu_depth_v2_labeled.mat"


def scene_first_indices(mat_path):
    """Return the first labeled frame index for each distinct NYU scene."""
    import h5py

    with h5py.File(mat_path, "r") as data:
        if "scenes" not in data:
            raise ValueError("NYU MAT file must contain the 'scenes' field")
        scenes = data["scenes"][()].reshape(-1)
        if len(scenes) != len(data["depths"]):
            raise ValueError("NYU scenes and depths have different frame counts")
        seen = set()
        indices = []
        for index, scene in enumerate(scenes):
            if isinstance(scene, h5py.Reference):
                if not scene:
                    raise ValueError(f"Empty scene reference at frame {index}")
                chars = np.asarray(data[scene][()], dtype="<u2")
                name = chars.tobytes().decode("utf-16-le").rstrip("\x00")
            elif isinstance(scene, bytes):
                name = scene.decode("utf-8")
            else:
                name = str(scene)
            if not name:
                raise ValueError(f"Empty scene name at frame {index}")
            if name not in seen:
                seen.add(name)
                indices.append(index)
    return np.asarray(indices, dtype=np.int64)


def strip_border(h, w, k, border=BORDER):
    if k < 1 or min(h, w) <= 2 * border:
        raise ValueError("Image is too small for the requested crop")
    h_inner, w_inner = h - 2 * border, w - 2 * border
    h_crop, w_crop = h_inner // k * k, w_inner // k * k
    if min(h_crop, w_crop) == 0:
        raise ValueError("Scale is too small for the cropped image")
    return (border + (h_inner - h_crop) // 2,
            border + (w_inner - w_crop) // 2, h_crop, w_crop)


def load_nyu_frame(mat_path, frame, scale=0.1):
    """Return depth in metres and grayscale reflectance proxy as float32 arrays."""
    import h5py

    if not 0 < scale <= 1:
        raise ValueError("scale must be in (0, 1]")
    with h5py.File(Path(mat_path), "r") as data:
        n_frames = len(data["depths"])
        if not 0 <= frame < n_frames:
            raise IndexError(f"Frame {frame} outside [0, {n_frames})")
        depth = data["depths"][frame].T.astype(np.float32)
        rgb = data["images"][frame].transpose(2, 1, 0).astype(np.float32)
    albedo = np.clip((0.299 * rgb[..., 0] + 0.587 * rgb[..., 1]
                      + 0.114 * rgb[..., 2]) / 255.0, 0, 1)
    if depth.shape != albedo.shape:
        raise ValueError("NYU depth and RGB shapes differ")
    k = max(1, int(round(1 / scale)))
    r, c, h, w = strip_border(*depth.shape, k)
    size = (w // k, h // k)
    depth = cv2.resize(depth[r:r+h, c:c+w], size, interpolation=cv2.INTER_AREA)
    albedo = cv2.resize(albedo[r:r+h, c:c+w], size, interpolation=cv2.INTER_AREA)
    return depth, np.clip(albedo, 0, 1)


def load_frame(source, frame, scale, options):
    """Dataset adapter interface. NYU currently has no extra options."""
    if options:
        raise ValueError("NYU does not accept dataset options")
    return load_nyu_frame(source, frame, scale)
