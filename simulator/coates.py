
import numpy as np


def coates_first_photon(hist, n_pulses, strict=True):
    """Apply the first-photon Coates correction to a per-pulse histogram.

    Parameters
    ----------
    hist : ndarray, shape (H, W, T)
        Histogram of first detections, with at most one count per laser pulse.
    n_pulses : int
        Number of laser pulses accumulated in the histogram.
    strict : bool, default=True
        Raise ``ValueError`` if the histogram violates the first-photon
        constraints. Set to ``False`` to return NaN for invalid bins, which is
        useful for seeing where a multi-event histogram stops being compatible
        with the first-photon model.

    Returns
    -------
    lambda_hat : ndarray, shape (H, W, T)
        Estimated mean incident photon count per available pulse and bin.
    available : ndarray, shape (H, W, T)
        Number of pulses that had no earlier detection and were available in
        each bin.
    """
    H = np.asarray(hist, dtype=np.float64)

    if H.ndim != 3:
        raise ValueError("hist must have shape (H, W, T)")

    if n_pulses <= 0:
        raise ValueError("n_pulses must be positive")

    if not np.all(np.isfinite(H)) or np.any(H < 0):
        raise ValueError("hist must contain finite non-negative counts")

    # Every earlier first detection consumes one pulse's opportunity in all
    # subsequent bins.
    previous = np.cumsum(H, axis=-1) - H
    available = n_pulses - previous
    invalid = (available < -1e-9) | (H > available + 1e-9)

    if strict and np.any(invalid):
        row, col, bin_index = np.argwhere(invalid)[0]
        raise ValueError(
            "Histogram violates the first-photon assumption at "
            f"pixel ({row}, {col}), bin {bin_index}: "
            f"count={H[row, col, bin_index]:g}, "
            f"available={available[row, col, bin_index]:g}. "
            "Each pulse may contribute at most one event."
        )

    lambda_hat = np.full_like(H, np.nan)
    valid = (available > 0) & ~invalid
    p = H[valid] / available[valid]

    # p == 1 is a saturated bin; its maximum-likelihood flux is infinite.
    with np.errstate(divide="ignore", invalid="ignore"):
        lambda_hat[valid] = -np.log1p(-p)

    return lambda_hat, available


def coates_nonparalyzable(hist, n_pulses, dead_time_bins):
    """
    Non-paralyzable SPAD multi-event Coates correction.

    Parameters
    ----------
    hist : ndarray, shape (H, W, T)
        Histogram recording the total number of registered events.
    n_pulses : int
        Number of laser pulses accumulated in the histogram.
    dead_time_bins : int or float
        SPAD dead time measured in time bins.
        Rounded up to an integer number of blocked bins.

    Returns
    -------
    lambda_hat : ndarray, shape (H, W, T)
        Estimated mean photon arrivals per laser pulse per bin.
    available : ndarray, shape (H, W, T)
        Number of available detection opportunities.
    """

    H = np.asarray(hist, dtype=np.float64)

    if H.ndim != 3:
        raise ValueError("hist must have shape (H, W, T)")

    if n_pulses <= 0:
        raise ValueError("n_pulses must be positive")

    if dead_time_bins < 1:
        raise ValueError("dead_time_bins must be >= 1")

    if not np.all(np.isfinite(H)) or np.any(H < 0):
        raise ValueError("hist must contain finite non-negative counts")

    # Number of subsequent bins blocked by one registered event
    d = int(np.ceil(dead_time_bins))

    T = H.shape[-1]

    # Prefix sum along the time dimension
    prefix = np.concatenate(
        [
            np.zeros(H.shape[:-1] + (1,)),
            np.cumsum(H, axis=-1)
        ],
        axis=-1
    )

    # Number of unavailable laser pulses at each bin
    blocked = np.zeros_like(H)

    for i in range(T):
        start = max(0, i - d)

        # Events in the preceding d bins
        blocked[..., i] = prefix[..., i] - prefix[..., start]

    # Available detection opportunities
    available = n_pulses - blocked

    if np.any(available < -1e-9):
        raise ValueError(
            "Invalid histogram: registered events exceed "
            "the number of available detection opportunities."
        )

    if np.any(H > available + 1e-9):
        raise ValueError(
            "Invalid histogram: H_i exceeds available opportunities. "
            "Check dead time and histogram assumptions."
        )

    # Coates correction
    lambda_hat = np.full_like(H, np.nan)

    valid = available > 0

    p = H[valid] / available[valid]

    with np.errstate(divide="ignore"):
        lambda_hat[valid] = -np.log1p(-p)

    return lambda_hat, available
