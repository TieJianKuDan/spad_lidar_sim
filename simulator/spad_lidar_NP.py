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
from simulator.utils import decode_clicks, encode_clicks


cp = _fast.cp
scipy = _fast.scipy
_FastSPADLiDAR = _fast.SPAD_LiDAR

# Each CUDA thread processes one pulse in chronological bin order. This
# path is used only when adjacent acquisition windows cannot block each other.
_PACK_NP = None
_PACK_NP_SOURCE = r"""
extern "C" __global__
void pack_np(const unsigned char* raw, const double* fraction,
             unsigned char* packed, int* counts, int bins, int pulses,
             int hold, unsigned int seed) {
    int pulse = blockDim.x * blockIdx.x + threadIdx.x;
    if (pulse >= pulses) return;
    int bytes = (bins + 7) / 8;
    int next = 0, signal = 0, total = 0;
    for (int b = 0; b < bytes; ++b) packed[pulse * bytes + b] = 0;
    for (int b = 0; b < bins; ++b) {
        long long idx = (long long)pulse * bins + b;
        if (b < next || !raw[idx]) continue;
        packed[pulse * bytes + b / 8] |= (unsigned char)(1u << (b % 8));
        next = b + hold;
        ++total;
        // Hash a unique counter for each candidate to draw its source label.
        unsigned int x = (unsigned int)idx ^ seed;
        x ^= x >> 16; x *= 0x7feb352du;
        x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        signal += ((double)x + 0.5) * 2.3283064365386963e-10 < fraction[idx];
    }
    counts[2 * pulse] = signal;
    counts[2 * pulse + 1] = total;
}
"""


class SPAD_LiDAR(_FastSPADLiDAR):
    """Fast SPAD model with non-paralyzable dead-time filtering."""

    TARGET_AMBIENT_PHOTONS_PER_WINDOW = 1.43 # Wu, Hao, et al. "Performance Bounds of Ranging Precision in SPAD-Based dToF LiDAR." Sensors 25.19 (2025): 6184.

    def __init__(self, sensor_cfg, camera_cfg, laser_cfg, jitter, bkg_lux):
        super().__init__(sensor_cfg, camera_cfg, laser_cfg, jitter, bkg_lux)
        self.dead_time = float(getattr(sensor_cfg, "dead_time", 50e-9))
        if self.dead_time < 0:
            raise ValueError("dead_time must be non-negative")

    def calc_optimal_flux_attenuation(self, Cbkg):
        """Use a target mean of 1.45 ambient photons per acquisition window.

        This is a flux target for the NP model. Dark counts are excluded from
        optical attenuation, and the target does not cap sampled events.
        """
        ambient = cp.maximum(Cbkg, 0.0) * (self.bins * self.t_res)
        safe_ambient = cp.maximum(ambient, cp.finfo(cp.float64).tiny)
        return cp.minimum(1.0, self.TARGET_AMBIENT_PHOTONS_PER_WINDOW / safe_ambient)

    @staticmethod
    def _to_numpy(array):
        return array.get() if hasattr(array, "get") else np.asarray(array)

    def _sample_independent_events(self, tof, Ppp, Cbkg):
        """Sample one independent Bernoulli trial per pulse and TDC bin."""
        laser_click, noise_click = self._calc_bin_photon_means(tof, Ppp, Cbkg)
        mu = cp.maximum(laser_click + noise_click, 0.0)
        event_prob = cp.clip(1.0 - cp.exp(-mu), 0.0, 1.0)
        raw = cp.random.binomial(1, event_prob).astype(cp.uint8)
        signal_fraction = cp.where(mu > 0, laser_click / mu, 0.0)
        return raw, signal_fraction

    def _can_pack_on_gpu(self):
        # The last bin centre of one pulse and first of the next must be
        # separated by at least the dead time. Otherwise use the reference
        # chronological filter across pulses.
        gap = 1.0 / self.rep_rate - (self.bins - 1) * self.t_res
        return cp is not np and self.dead_time <= gap

    def _calc_packed_gpu_batch(self, tof, Ppp, Cbkg):
        global _PACK_NP
        if _PACK_NP is None:
            _PACK_NP = cp.RawKernel(_PACK_NP_SOURCE, "pack_np")
        size = tof.size
        tof = tof.reshape(size, 1, 1)
        Ppp = Ppp.reshape(size, 1, 1)
        Cbkg = Cbkg.reshape(size, 1, 1)
        Ppp, Cbkg = self._apply_optical_attenuation(Ppp, Cbkg)
        laser, noise = self._calc_bin_photon_means(tof, Ppp, Cbkg, batch_size=size)
        mu = cp.maximum(laser + noise, 0.0)
        probability = -cp.expm1(-mu)
        raw = cp.random.random_sample(mu.shape) < probability
        fraction = cp.where(mu > 0, laser / cp.where(mu > 0, mu, 1.0), 0.0)
        raw = cp.ascontiguousarray(raw, dtype=cp.uint8)
        fraction = cp.ascontiguousarray(fraction, dtype=cp.float64)
        pulses = size * self.pulse_per_frame
        packed = cp.empty((pulses, (self.bins + 7) // 8), dtype=cp.uint8)
        counts = cp.empty((pulses, 2), dtype=cp.int32)
        hold = max(1, int(np.ceil(self.dead_time / self.t_res - 1e-10)))
        seed = np.uint32(np.random.randint(0, 2**32, dtype=np.uint32))
        _PACK_NP(((pulses + 127) // 128,), (128,),
                 (raw, fraction, packed, counts, np.int32(self.bins),
                  np.int32(pulses), np.int32(hold), seed))
        counts = counts.reshape(size, self.pulse_per_frame, 2).sum(axis=1).get()
        return (packed.reshape(size, self.pulse_per_frame, -1).get(),
                counts[:, 0], counts[:, 1] - counts[:, 0])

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
        Ppp, Cbkg = self._apply_optical_attenuation(Ppp, Cbkg)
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

        if self._can_pack_on_gpu():
            # Bound temporary pulse-by-bin arrays while amortizing launches
            # and host transfers across pixels.
            batch_size = 4
            tof_flat = cp.broadcast_to(tof, (h, w)).reshape(-1)
            ppp_flat = cp.broadcast_to(Ppp, (h, w)).reshape(-1)
            bkg_flat = cp.broadcast_to(Cbkg, (h, w)).reshape(-1)
            output = all_clicks.reshape(h * w, self.pulse_per_frame, n_bytes)
            for start in tqdm(range(0, h * w, batch_size)):
                end = min(start + batch_size, h * w)
                packed, signals, backgrounds = self._calc_packed_gpu_batch(
                    tof_flat[start:end], ppp_flat[start:end], bkg_flat[start:end]
                )
                output[start:end] = packed
                sig_map.flat[start:end] = signals
                bkg_map.flat[start:end] = backgrounds
            return all_clicks, sig_map, bkg_map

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
