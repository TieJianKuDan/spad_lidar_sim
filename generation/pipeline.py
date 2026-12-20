"""Generate one frame using a dataset adapter."""

import hashlib
import json

from omegaconf import OmegaConf

from generation.datasets.registry import get_dataset, source_path
from generation.runner import resolve_config, run_simulation
from generation.writer import (is_complete, output_location,
                               output_names, restore_summary, save_result)


def generate_frame(*, frame, mat, config_path, out_root, scale=0.1, bkg_lux=None,
                   model="slow", output="histogram", seed=None,
                   resume=False, overwrite=False, dataset="nyu", dataset_options=None):
    adapter = get_dataset(dataset)
    source = source_path(adapter, mat)
    options = dataset_options or {}
    depth, albedo = adapter.load_frame(source, frame, scale, options)
    if depth.ndim != 2 or depth.shape != albedo.shape:
        raise ValueError("Dataset must return equally shaped 2D depth and albedo arrays")
    config = resolve_config(config_path, depth.shape, adapter.DEPTH_RANGE, bkg_lux)
    h, w = depth.shape
    suffix = f"{h}x{w}_{dataset}"
    pulse_model = str(getattr(config.TX.laser, "pulse_model", "emg")).lower()
    directory = output_location(out_root, model, float(config.bkg_lux), frame, scale,
                                dataset, pulse_model)
    stat = source.stat()
    extra_signature = getattr(adapter, "source_signature", lambda source, options: None)(source, options)
    settings = {"frame": frame, "dataset": dataset, "source": str(source), "options": options,
                "source_signature": extra_signature, "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns, "scale": scale, "model": model,
                "output": output, "seed": seed,
                "config": OmegaConf.to_container(config, resolve=True)}
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    names = output_names(suffix, output, model != "all")
    if resume and not overwrite:
        if (is_complete(directory, suffix, signature, names)
                or restore_summary(directory, suffix, signature, names)):
            return directory, False
    if not overwrite and any((directory / name).exists() for name in names):
        raise FileExistsError(f"Output exists or settings differ: {directory}. "
                              "Set output.resume=false and output.overwrite=true for single-frame replacement.")
    result = run_simulation(model, config, depth, albedo, output, seed)
    save_result(directory, suffix, config, depth, albedo, result, signature, output)
    return directory, True
