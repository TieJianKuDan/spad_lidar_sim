"""Configure and run a simulator without handling file output."""

from importlib import import_module

import numpy as np
from omegaconf import OmegaConf

MODELS = {
    "first": "simulator.spad_lidar",
    "fast": "simulator.spad_lidar_fast",
    "np": "simulator.spad_lidar_NP",
    "all": "simulator.spad_lidar_all",
}


def to_numpy(array):
    return array.get() if hasattr(array, "get") else np.asarray(array)


def resolve_config(path, shape, depth_range, bkg_lux=None):
    config = OmegaConf.load(path)
    if bkg_lux is not None:
        if not np.isfinite(bkg_lux) or bkg_lux < 0:
            raise ValueError("bkg-lux must be finite and non-negative")
        config.bkg_lux = bkg_lux
    config.RX.sensor.img_res = list(shape)
    config.RX.sensor.depth_range = list(depth_range)
    return config


def packed_histogram(clicks, n_bins):
    """Sum packed events over pulses, unpacking one pixel at a time."""
    clicks = np.asarray(clicks)
    if clicks.ndim != 4 or clicks.shape[-1] != (n_bins + 7) // 8:
        raise ValueError("Unexpected packed click shape")
    h, w = clicks.shape[:2]
    freq = np.empty((h, w, n_bins), dtype=np.float32)
    for i in range(h):
        for j in range(w):
            bits = np.unpackbits(clicks[i, j], axis=-1, bitorder="little")
            freq[i, j] = bits[:, :n_bins].sum(axis=0)
    return freq


def run_simulation(model, config, depth, albedo, output="histogram", seed=None):
    if model not in MODELS or output not in ("histogram", "clicks", "both"):
        raise ValueError("Unknown model or output mode")
    module = import_module(MODELS[model])
    xp = module.cp
    if model == "all":
        if int(config.RX.sensor.tdc_bins) != 1024:
            raise ValueError("The existing all simulator requires tdc_bins=1024")
        if xp is np:
            raise RuntimeError("The existing all simulator requires CuPy and a CUDA GPU")
    if seed is not None:
        np.random.seed(seed)
        if xp is not np:
            xp.random.seed(seed)
    lidar = module.SPAD_LiDAR(config.RX.sensor, config.RX.camera,
                              config.TX.laser, config.jitter, config.bkg_lux)
    result = lidar.record_a_frame_clicks(xp.asarray(albedo), xp.asarray(depth))
    if model == "all":
        clicks, sig, bkg = result, None, None
    else:
        clicks, sig, bkg = result

    data = {"signal": None if sig is None else to_numpy(sig),
            "background": None if bkg is None else to_numpy(bkg)}
    if output in ("histogram", "both"):
        if model in ("np", "all"):
            freq = packed_histogram(to_numpy(clicks), lidar.tdc_bins)
        else:
            freq = to_numpy(lidar.calc_freqency(clicks)).astype(np.float32, copy=False)
        data["histogram"] = freq
    if output in ("clicks", "both"):
        data["clicks"] = to_numpy(clicks)
    return data
