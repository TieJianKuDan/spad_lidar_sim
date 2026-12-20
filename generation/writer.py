"""Save generation results and completion records."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from omegaconf import OmegaConf


def output_location(root, model, lux, frame, scale, dataset="nyu", pulse_model="emg"):
    root = Path(root)
    return root / dataset / model / pulse_model / f"s{scale:g}" / f"lux{lux:g}" / f"f{frame:04d}"


def completion_path(directory, suffix):
    return Path(directory) / f".complete_{suffix}.json"


def output_names(suffix, output, has_stats):
    names = [f"depth_{suffix}.npy",
             f"albedo_{suffix}.npy", f"config_{suffix}.yaml"]
    if output in ("histogram", "both"):
        names.append(f"histogram_{suffix}.npz")
    if output in ("clicks", "both"):
        names.append(f"clicks_{suffix}.npy")
    if has_stats:
        names.append(f"photon_counts_{suffix}.npy")
        names.append(f"snr_summary_{suffix}.txt")
    return names


def compact_histogram(hist):
    """Choose the smallest lossless unsigned type for observed bin counts."""
    hist = np.asarray(hist)
    if not hist.size or not np.all(np.isfinite(hist)) or np.any(hist < 0):
        raise ValueError("Histogram counts must be finite and non-negative")
    maximum = hist.max()
    if maximum > 65535 or np.any(hist != np.floor(hist)):
        raise ValueError("Histogram counts must be integers in [0, 65535]")
    dtype = np.uint8 if maximum <= 255 else np.uint16
    return hist.astype(dtype, copy=False)


def snr_summary(counts):
    """Summarize per-pixel signal and background counts."""
    counts = np.asarray(counts, dtype=np.float64)
    if counts.ndim != 3 or counts.shape[-1] != 2:
        raise ValueError("Photon counts must have shape (H, W, 2)")
    signal, noise = counts[..., 0], counts[..., 1]
    total = signal + noise
    snr = np.divide(signal, np.sqrt(total), out=np.zeros_like(signal), where=total > 0)
    db = 20 * np.log10(np.maximum(snr, 1e-12))
    return ("SNR = signal / sqrt(signal + background + DCR); dB = 20 log10(SNR)\n"
            f"signal mean={signal.mean():.2f}, background mean={noise.mean():.2f}\n"
            f"linear min={snr.min():.4f}, max={snr.max():.4f}, mean={snr.mean():.4f}, median={np.median(snr):.4f}\n"
            f"dB min={db.min():.2f}, max={db.max():.2f}, mean={db.mean():.2f}, median={np.median(db):.2f}\n"
            "Zero SNR is displayed as -240 dB.\n")


def restore_summary(directory, suffix, signature, names):
    """Upgrade a completed counts-only output without rerunning simulation."""
    directory = Path(directory)
    marker = completion_path(directory, suffix)
    summary_name = f"snr_summary_{suffix}.txt"
    counts_name = f"photon_counts_{suffix}.npy"
    if summary_name not in names or not marker.is_file():
        return False
    try:
        record = json.loads(marker.read_text(encoding="utf-8"))
        previous = [name for name in names if name != summary_name]
        if (record["signature"] != signature or record["files"] != previous
                or not all((directory / name).is_file() for name in previous)):
            return False
        summary = snr_summary(np.load(directory / counts_name, allow_pickle=False))
    except (OSError, ValueError, KeyError):
        return False
    with TemporaryDirectory(dir=directory) as temp:
        stage = Path(temp)
        (stage / summary_name).write_text(summary, encoding="utf-8")
        (stage / marker.name).write_text(json.dumps({"signature": signature, "files": names},
                                                   ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(stage / summary_name, directory / summary_name)
        os.replace(stage / marker.name, marker)
    return True


def is_complete(directory, suffix, signature, names):
    marker = completion_path(directory, suffix)
    if not marker.is_file():
        return False
    try:
        record = json.loads(marker.read_text(encoding="utf-8"))
        return (record["signature"] == signature and record["files"] == names
                and all((Path(directory) / name).is_file() for name in names))
    except (OSError, ValueError, KeyError):
        return False


def save_result(directory, suffix, config, depth, albedo, result, signature,
                output):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    has_stats = result["signal"] is not None
    names = output_names(suffix, output, has_stats)
    marker = completion_path(directory, suffix)
    marker.unlink(missing_ok=True)
    # Stage files on the same filesystem. Publish the marker last.
    with TemporaryDirectory(dir=directory) as temp:
        stage = Path(temp)
        np.save(stage / f"depth_{suffix}.npy", depth)
        np.save(stage / f"albedo_{suffix}.npy", albedo)
        OmegaConf.save(config, stage / f"config_{suffix}.yaml")
        if "histogram" in result:
            hist = compact_histogram(result["histogram"])
            print(f"Histogram max={hist.max()}, dtype={hist.dtype}")
            np.savez_compressed(stage / f"histogram_{suffix}.npz", hist=hist)
        if "clicks" in result:
            np.save(stage / f"clicks_{suffix}.npy", result["clicks"])
        if has_stats:
            # Last axis contains signal and background counts (including DCR).
            counts = np.stack([result["signal"], result["background"]], axis=-1)
            np.save(stage / f"photon_counts_{suffix}.npy", counts.astype(np.float32))
            (stage / f"snr_summary_{suffix}.txt").write_text(snr_summary(counts), encoding="utf-8")
        (stage / marker.name).write_text(json.dumps({"signature": signature, "files": names},
                                                   ensure_ascii=False, indent=2), encoding="utf-8")
        for name in names:
            os.replace(stage / name, directory / name)
        os.replace(stage / marker.name, marker)
