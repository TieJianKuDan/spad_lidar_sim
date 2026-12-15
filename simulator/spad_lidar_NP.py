"""SPAD LiDAR simulator with non-paralyzable dead-time filtering.

The photon event in every TDC bin is sampled independently first.  The sampled
event stream is then filtered chronologically: an accepted event blocks the
detector for ``dead_time`` seconds, while events arriving during that interval
do not extend the block.  No afterpulsing model is included.

The click stream returned by :meth:`record_a_frame_clicks` is bit-packed with
shape ``(H, W, pulse_per_frame, ceil(bins / 8))``.  This preserves multiple
events per laser pulse and keeps the event stream manageable for 1024-bin
histograms.
"""

from __future__ import annotations

import numpy as np
from tqdm import tqdm

from simulator import spad_lidar_fast as _fast


cp = _fast.cp
scipy = _fast.scipy
_FastSPADLiDAR = _fast.SPAD_LiDAR


def encode_clicks(events):
    """Pack a 0/1 event stream along the last axis, using little-endian bits."""
    events = np.asarray(events, dtype=np.uint8)
    n_bins = events.shape[-1]
    n_bytes = (n_bins + 7) // 8
    padded = np.zeros((*events.shape[:-1], n_bytes * 8), dtype=np.uint8)
    padded[..., :n_bins] = events > 0
    return np.packbits(padded, axis=-1, bitorder="little")


def decode_clicks(packed, n_bins=1024):
    """Decode the output of :func:`encode_clicks`."""
    packed = np.asarray(packed, dtype=np.uint8)
    events = np.unpackbits(packed, axis=-1, bitorder="little")
    return events[..., :n_bins]


class SPAD_LiDAR(_FastSPADLiDAR):
    """Fast SPAD model with non-paralyzable dead-time filtering."""

    def __init__(self, sensor_cfg, camera_cfg, laser_cfg, jitter, bkg_lux):
        super().__init__(sensor_cfg, camera_cfg, laser_cfg, jitter, bkg_lux)
        self.dead_time = float(getattr(sensor_cfg, "dead_time", 50e-9))
        if self.dead_time < 0:
            raise ValueError("dead_time must be non-negative")

    @staticmethod
    def _to_numpy(array):
        return array.get() if hasattr(array, "get") else np.asarray(array)

    def _sample_independent_events(self, tof, Ppp, Cbkg):
        """Sample one independent Bernoulli trial per pulse and TDC bin."""
        bins_lb = cp.arange(self.bins, dtype=cp.float64) * self.t_res + self.bin1_t
        bins_ub = bins_lb + self.t_res
        bins_lb = cp.broadcast_to(bins_lb, (self.pulse_per_frame, self.bins))
        bins_ub = cp.broadcast_to(bins_ub, (self.pulse_per_frame, self.bins))

        jit = cp.random.rand(self.pulse_per_frame) * self.jitter
        jit = jit[:, None]

        noise_click = (Cbkg + self.dcr) * self.t_res
        if self.pulse_model == "emg":
            laser_click = Ppp * (
                self._pulse_cdf(bins_ub - tof - jit)
                - self._pulse_cdf(bins_lb - tof - jit)
            )
        else:
            laser_click = (Ppp / 2) * (
                scipy.special.erf((tof + jit - bins_lb) / (self.sigma * cp.sqrt(2)))
                - scipy.special.erf((tof + jit - bins_ub) / (self.sigma * cp.sqrt(2)))
            )

        mu = cp.maximum(laser_click + noise_click, 0.0)
        event_prob = cp.clip(1.0 - cp.exp(-mu), 0.0, 1.0)
        raw = cp.random.binomial(1, event_prob).astype(cp.uint8)
        signal_fraction = cp.where(mu > 0, laser_click / mu, 0.0)
        return raw, signal_fraction

    def _apply_dead_time(self, raw, signal_fraction):
        """Apply non-paralyzable dead time to one pixel's event stream."""
        raw_np = self._to_numpy(raw).astype(np.uint8, copy=False)
        sig_fraction_np = self._to_numpy(signal_fraction)
        flat = raw_np.reshape(-1)
        event_indices = np.flatnonzero(flat)

        if event_indices.size == 0 or self.dead_time == 0:
            accepted_flat = flat.copy()
            accepted_indices = event_indices
        else:
            pulse_indices, bin_indices = np.divmod(event_indices, self.bins)
            event_times = (
                pulse_indices.astype(np.float64) / self.rep_rate
                + self.bin1_t
                + (bin_indices.astype(np.float64) + 0.5) * self.t_res
            )
            # Pulse-major flattening is chronological for the usual case where
            # the TDC window is shorter than the laser period. Sorting also keeps
            # the filter correct for configurations where those intervals overlap.
            order = np.argsort(event_times, kind="stable")
            sorted_indices = event_indices[order]
            sorted_times = event_times[order]

            accepted = []
            last_accepted_time = -np.inf
            for index, event_time in zip(sorted_indices, sorted_times):
                if event_time - last_accepted_time >= self.dead_time:
                    accepted.append(index)
                    last_accepted_time = event_time

            accepted_indices = np.asarray(accepted, dtype=np.int64)
            accepted_flat = np.zeros_like(flat, dtype=np.uint8)
            accepted_flat[accepted_indices] = 1

        accepted_signal_fraction = sig_fraction_np.reshape(-1)[accepted_indices]
        signal_events = np.random.random(accepted_indices.size) < accepted_signal_fraction
        exp_sig = float(signal_events.sum())
        exp_bkg = float(accepted_indices.size - signal_events.sum())
        return accepted_flat.reshape(raw_np.shape), exp_sig, exp_bkg

    def calc_all_clicks(self, tof, Ppp, Cbkg):
        """Return NumPy filtered events for every pulse and TDC bin of one pixel."""
        if self.attenuation_factor is None:
            flux_attenuation = self.calc_optimal_flux_attenuation(Cbkg)
        else:
            flux_attenuation = self.attenuation_factor

        # Optical attenuation acts before detection, so it scales both the
        # returned laser signal and ambient light. Detector dark counts are
        # added later in _sample_independent_events and remain unaffected.
        Ppp = Ppp * flux_attenuation
        Cbkg = Cbkg * flux_attenuation

        raw, signal_fraction = self._sample_independent_events(tof, Ppp, Cbkg)
        filtered, sig_count, bkg_count = self._apply_dead_time(raw, signal_fraction)
        return filtered, sig_count, bkg_count

    def record_a_frame_clicks(self, ref, depth):
        """Simulate a frame and return bit-packed multi-event click streams."""
        depth = self.crop_from_center(cp.asarray(depth))
        h, w = depth.shape
        Ppp, Cbkg = self.calc_liklyhood(ref, depth)
        tof = self.calc_tof(depth)

        n_bytes = (self.bins + 7) // 8
        all_clicks = np.zeros(
            (h, w, self.pulse_per_frame, n_bytes), dtype=np.uint8
        )
        sig_map = np.zeros((h, w), dtype=np.float32)
        bkg_map = np.zeros((h, w), dtype=np.float32)

        for i in tqdm(range(h)):
            for j in tqdm(range(w), leave=False):
                clicks, sig_count, bkg_count = self.calc_all_clicks(
                    tof[i, j], Ppp[i, j], Cbkg[i, j]
                )
                all_clicks[i, j] = encode_clicks(clicks)
                sig_map[i, j] = sig_count
                bkg_map[i, j] = bkg_count

        return all_clicks, sig_map, bkg_map

    def calc_freqency(self, clicks):
        """Accumulate packed/raw multi-event clicks over the pulse dimension."""
        if clicks.ndim != 4:
            raise ValueError(
                "NP click stream must have shape (H, W, pulse_per_frame, bins/8) "
                "or (H, W, pulse_per_frame, bins)"
            )

        if clicks.shape[-1] == (self.bins + 7) // 8:
            events = decode_clicks(clicks, self.bins)
        else:
            events = np.asarray(clicks, dtype=np.uint8)
        freq = events.sum(axis=2, dtype=np.float32)
        return cp.asarray(freq)

    def calc_depth(self, freq, algo="argmax"):
        has_counts = cp.sum(freq, axis=-1) > 0
        if algo == "argmax":
            tof = (freq.argmax(axis=-1) + 0.5) * self.tdc_t_res + self.bin1_t
            return cp.where(has_counts, (tof / 2) * self.c_speed, cp.nan)
        if algo == "centroid":
            t_bin = (cp.arange(self.bins) + 0.5) * self.tdc_t_res + self.bin1_t
            total = cp.sum(freq, axis=-1)
            tof = cp.sum(t_bin[None, None, :] * freq, axis=-1) / cp.where(has_counts, total, 1)
            return cp.where(has_counts, (tof / 2) * self.c_speed, cp.nan)
        raise ValueError(f"Unsupported algorithm: {algo}")
