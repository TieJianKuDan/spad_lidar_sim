"""Generate independent frames with deterministic worker partitioning."""

import shutil
import time
import traceback

import numpy as np

from generation.pipeline import generate_frame


def run_batch(frames_path, frame_options, worker_id=0, num_workers=1, min_free_gb=1.0):
    if num_workers < 1 or not 0 <= worker_id < num_workers:
        raise ValueError("Require 0 <= worker_id < num_workers")
    if min_free_gb < 0:
        raise ValueError("min_free_gb must be non-negative")
    frames = np.load(frames_path, allow_pickle=False)
    if frames.ndim != 1 or not np.issubdtype(frames.dtype, np.integer):
        raise ValueError("frames.indices_file must contain a 1D integer array")
    if len(np.unique(frames)) != len(frames):
        raise ValueError("Frame indices must be unique")
    selected = frames[worker_id::num_workers]
    out_root = frame_options["out_root"]
    out_root.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    failures = 0
    for i, frame in enumerate(selected, 1):
        if shutil.disk_usage(out_root).free < min_free_gb * 1e9:
            print(f"Low disk space at frame {frame}; stopping.", flush=True)
            return 1
        options = frame_options.copy()
        if options["seed"] is not None:
            options["seed"] = (options["seed"] + int(frame)) % (2**32)
        try:
            directory, created = generate_frame(frame=int(frame), **options)
            print(f"{'Generated' if created else 'Skipped'} frame {frame}: {directory}", flush=True)
        except Exception:
            failures += 1
            print(f"Frame {frame} failed:", flush=True)
            traceback.print_exc()
        if i % 20 == 0 or i == len(selected):
            print(f"Worker {worker_id}: {i}/{len(selected)}, failures={failures}, "
                  f"elapsed={time.monotonic() - start:.1f}s", flush=True)
    return int(failures > 0)
