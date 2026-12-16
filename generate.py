"""Generate SPAD LiDAR data using a YAML configuration."""

import argparse
from pathlib import Path

from omegaconf import OmegaConf

from generation.batch import run_batch
from generation.pipeline import generate_frame
from generation.runner import MODELS

ROOT = Path(__file__).resolve().parent


def project_path(value):
    return (ROOT / value).resolve() if value is not None else None


def main(config_path):
    config = OmegaConf.load(config_path)
    options = OmegaConf.to_container(config.dataset.options, resolve=True)
    if not isinstance(options, dict):
        raise ValueError("dataset.options must be a mapping")
    if config.simulation.model not in MODELS:
        raise ValueError(f"Unknown simulation.model: {config.simulation.model}")
    if config.output.type not in ("histogram", "clicks", "both"):
        raise ValueError(f"Unknown output.type: {config.output.type}")
    seed = config.simulation.seed
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
        raise ValueError("simulation.seed must be null or an integer in [0, 2**32)")
    if config.output.resume and config.output.overwrite:
        raise ValueError("output.resume and output.overwrite cannot both be true")

    frame_options = dict(mat=project_path(config.dataset.source),
                         config_path=project_path(config.simulator_config),
                         out_root=project_path(config.output.root),
                         dataset=config.dataset.name, dataset_options=options,
                         scale=config.dataset.scale, model=config.simulation.model,
                         bkg_lux=config.simulation.bkg_lux, seed=seed,
                         output=config.output.type, resume=config.output.resume,
                         overwrite=config.output.overwrite)
    if config.frames.mode == "batch":
        if config.output.overwrite:
            raise ValueError("Batch overwrite is disabled")
        return run_batch(project_path(config.frames.indices_file), frame_options,
                         config.batch.worker_id, config.batch.num_workers,
                         config.batch.min_free_gb)
    if config.frames.mode != "single":
        raise ValueError("frames.mode must be single or batch")
    directory, created = generate_frame(frame=config.frames.index, **frame_options)
    print(f"{'Generated' if created else 'Skipped'} frame {config.frames.index}: {directory}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate SPAD LiDAR data")
    parser.add_argument("--config", type=Path, required=True, help="Generation YAML path")
    raise SystemExit(main(parser.parse_args().config))
