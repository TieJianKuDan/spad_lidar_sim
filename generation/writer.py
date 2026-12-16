"""Save generation results and completion records."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from omegaconf import OmegaConf


def output_location(root, model, lux, frame, scale, dataset="nyu"):
    root = Path(root)
    return root / dataset / model / f"s{scale:g}" / f"lux{lux:g}" / f"f{frame:04d}"


def completion_path(directory, suffix):
    return Path(directory) / f".complete_{suffix}.json"


def output_names(suffix, output, has_stats):
    names = [f"depth_{suffix}.npy",
             f"albedo_{suffix}.npy", f"config_{suffix}.yaml"]
    if output in ("histogram", "both"):
        names.append(f"histogram_{suffix}.npy")
    if output in ("clicks", "both"):
        names.append(f"clicks_{suffix}.npy")
    if has_stats:
        names.extend([f"snr_stats_{suffix}.npy", f"snr_summary_{suffix}.txt"])
    return names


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
        for key in ("histogram", "clicks"):
            if key in result:
                np.save(stage / f"{key}_{suffix}.npy", result[key])
        if has_stats:
            sig = np.asarray(result["signal"], dtype=np.float64)
            bkg = np.asarray(result["background"], dtype=np.float64)
            total = sig + bkg
            snr = np.divide(sig, np.sqrt(total), out=np.zeros_like(sig), where=total > 0)
            db = 20 * np.log10(np.maximum(snr, 1e-12))
            np.save(stage / f"snr_stats_{suffix}.npy", np.stack([snr, db], axis=-1).astype(np.float32))
            summary = ("SNR = signal / sqrt(signal + background + DCR); dB = 20 log10(SNR)\n"
                       f"signal mean={sig.mean():.2f}, background mean={bkg.mean():.2f}\n"
                       f"linear min={snr.min():.4f}, max={snr.max():.4f}, mean={snr.mean():.4f}, median={np.median(snr):.4f}\n"
                       f"dB min={db.min():.2f}, max={db.max():.2f}, mean={db.mean():.2f}, median={np.median(db):.2f}\n")
            (stage / f"snr_summary_{suffix}.txt").write_text(summary, encoding="utf-8")
        (stage / marker.name).write_text(json.dumps({"signature": signature, "files": names},
                                                   ensure_ascii=False, indent=2), encoding="utf-8")
        for name in names:
            os.replace(stage / name, directory / name)
        os.replace(stage / marker.name, marker)
