"""Utilities shared by SPAD LiDAR simulators."""

import numpy as np


def encode_clicks(events):
    """Pack binary events along the last axis, 8 time bins per byte.

    Bits use little-endian order within each byte: bit ``k`` represents event
    ``8 * byte_index + k``. The final byte is zero-padded when needed.
    """
    events = np.asarray(events)
    if events.ndim == 0:
        raise ValueError("events must have at least one dimension")
    return np.packbits(events > 0, axis=-1, bitorder="little")


def decode_clicks(packed, n_bins=None):
    """Unpack event bytes along the last axis.

    If ``n_bins`` is supplied, discard padding bits after that bin. Otherwise,
    return all bits represented by the input bytes.
    """
    packed = np.asarray(packed, dtype=np.uint8)
    if packed.ndim == 0:
        raise ValueError("packed events must have at least one dimension")

    events = np.unpackbits(packed, axis=-1, bitorder="little")
    if n_bins is None:
        return events

    n_bins = int(n_bins)
    if n_bins < 0 or n_bins > events.shape[-1]:
        raise ValueError(
            f"n_bins must be between 0 and {events.shape[-1]}, got {n_bins}"
        )
    return events[..., :n_bins]
