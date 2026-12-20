from math import ceil
import math

from tqdm import tqdm

try:
    import cupy as cp
    import numpy as np
    from cupyx import scipy
    print(f"Find {cp.cuda.runtime.getDeviceCount()} GPUs")
except (RuntimeError, ModuleNotFoundError):
    import numpy as np
    import numpy as cp
    import scipy


class SPAD_LiDAR:
    """Shared optical/pulse physics and fine-bin first-photon reference model."""

    def __init__(
        self,
        sensor_cfg,
        camera_cfg,
        laser_cfg,
        jitter,
        bkg_lux,
        attenuation_factor=None,
    ):
        self.c_speed = 2.99e8
        self.plank = 6.626e-34
        self.C_atm = (10**(-1*(7e-4/10.0)))
        self.jitter = jitter
        self.bkg_lux = bkg_lux
        self.w_bkg = self.estimate_irradiance(bkg_lux, laser_cfg.wavelength)
        self.photos_bkg = (laser_cfg.wavelength * self.w_bkg) / (self.plank * self.c_speed)

        self.rep_rate = laser_cfg.rep_rate
        self.energy_p_pulse = laser_cfg.energy_p_pulse
        self.pulse_fwhm = laser_cfg.pulse_fwhm
        self.pulse_model = str(getattr(laser_cfg, "pulse_model", "emg")).lower()
        if self.pulse_model not in {"emg", "gaussian"}:
            raise ValueError("pulse_model must be 'emg' or 'gaussian'")
        self.emg_tau_sigma_ratio = float(getattr(laser_cfg, "emg_tau_sigma_ratio", 1.45))
        if self.emg_tau_sigma_ratio <= 0:
            raise ValueError("emg_tau_sigma_ratio must be positive")
        self.sigma, self.emg_tau, self.emg_peak_offset = self._configure_pulse_shape()
        self.fibre_core = laser_cfg.fibre_core
        self.illum_lens = laser_cfg.illum_lens
        self.wavelength = laser_cfg.wavelength
        self.photos_p_pulse = (self.wavelength * self.energy_p_pulse) / (self.plank * self.c_speed)

        self.f_num = camera_cfg.f_num
        self.depth_range = sensor_cfg.depth_range
        self.tdc_bins = sensor_cfg.tdc_bins
        self.tdc_t_res = ((self.depth_range[1] - self.depth_range[0]) * 2 / self.c_speed) / self.tdc_bins
        self.t_res = sensor_cfg.t_res
        self.bins = ceil(((self.depth_range[1] - self.depth_range[0]) * 2 / self.c_speed) / self.t_res)
        self.fps = sensor_cfg.fps
        self.q_efficiency = sensor_cfg.q_efficiency
        self.effictive_pix_size = sensor_cfg.effictive_pix_size
        self.dcr = sensor_cfg.dcr
        self.img_res = sensor_cfg.img_res
        self.bin1_t = self.depth_range[0] * 2 / self.c_speed
        self.pulse_per_frame = int((1 / self.fps) * self.rep_rate)

        if attenuation_factor is None:
            attenuation_factor = getattr(laser_cfg, "attenuation_factor", None)

        # None selects the paper's per-pixel optimal optical transmission.
        # A numeric value fixes the transmitted fraction; 1.0 disables it.
        if attenuation_factor is not None:
            attenuation_factor = float(attenuation_factor)
            if (
                not math.isfinite(attenuation_factor)
                or not 0.0 <= attenuation_factor <= 1.0
            ):
                raise ValueError("attenuation_factor must be in [0, 1]")
        self.attenuation_factor = attenuation_factor

    def _configure_pulse_shape(self):
        """Set pulse parameters so the selected pulse has the configured FWHM."""
        if self.pulse_model == "gaussian":
            sigma = self.pulse_fwhm / (2 * cp.sqrt(2 * cp.log(2)))
            return sigma, None, 0.0

        ratio = self.emg_tau_sigma_ratio

        def emg_pdf_unit_sigma(x):
            z = (1.0 + 1.0 / ratio - x) / math.sqrt(2.0)
            exponent = -x / ratio + 0.5 / (ratio * ratio)
            return 0.5 / ratio * math.exp(exponent) * math.erfc(z)

        # Find the unit-sigma EMG peak and its FWHM. Scaling then gives sigma
        # and tau for the requested physical pulse_fwhm.
        xs = np.linspace(-8.0, 12.0, 40001)
        ys = np.array([emg_pdf_unit_sigma(float(x)) for x in xs])
        peak_i = int(np.argmax(ys))
        half = ys[peak_i] / 2.0
        left_i = int(np.flatnonzero(ys[:peak_i] < half)[-1])
        right_i = peak_i + int(np.flatnonzero(ys[peak_i:] < half)[0])
        fwhm_unit = xs[right_i] - xs[left_i]
        sigma = self.pulse_fwhm / fwhm_unit
        tau = ratio * sigma
        peak_offset = xs[peak_i] * sigma
        return sigma, tau, peak_offset

    def _pulse_cdf(self, x):
        """CDF of the unit-area EMG pulse, with its peak at time zero."""
        sigma = self.sigma
        tau = self.emg_tau
        mu = -self.emg_peak_offset
        z = (x - mu) / sigma
        exponent = -(x - mu) / tau + 0.5 * (sigma / tau) ** 2
        exp_term = cp.exp(cp.clip(exponent, -80.0, 80.0))
        cdf = scipy.special.ndtr(z) - exp_term * scipy.special.ndtr(z - sigma / tau)
        return cp.clip(cdf, 0.0, 1.0)

    def estimate_irradiance(self, illuminance, wavelength, bandwidth=10):
        AM15G_REF_ILLUMINANCE = 120e3
        AM15G_SPECTRAL_IRRADIANCE = {
            671e-9: 1.409,
            870e-9: 0.9610,
            905e-9: 0.8131,   
            940e-9: 0.4486,
        }
        if wavelength not in AM15G_SPECTRAL_IRRADIANCE:
            raise ValueError(f"不支持的波长 {wavelength}nm")
        
        base_spec_irrad = AM15G_SPECTRAL_IRRADIANCE[wavelength]
        scaling_factor = illuminance / AM15G_REF_ILLUMINANCE
        estimated_spec_irrad = base_spec_irrad * scaling_factor
        total_irradiance = estimated_spec_irrad * bandwidth
        return total_irradiance

    def calc_attenuation(self, ref, depth):
        illum_radius = ((depth / self.illum_lens) * self.fibre_core) / 2.0
        illum_area = cp.pi*(illum_radius) ** 2
        attenuation1 = self.q_efficiency * ref / 8
        attenuation2 = (self.effictive_pix_size[0] * self.effictive_pix_size[1]) / (illum_area * (self.f_num ** 2))
        return attenuation1 * attenuation2, illum_area

    def calc_liklyhood(self, ref, depth):
        attenuation, illum_area = self.calc_attenuation(ref, depth)
        Ppp = self.photos_p_pulse * attenuation * (self.C_atm ** (2 * depth)) 
        Cbkg = self.photos_bkg * attenuation * illum_area * (self.C_atm ** (depth))
        return Ppp, Cbkg

    def calc_optimal_flux_attenuation(self, Cbkg):
        """Return the paper's optimal optical transmission fraction.

        This criterion is derived for the paper's ambient-dominated,
        first-photon model. ``Cbkg`` is the pre-attenuation ambient photon
        rate at the detector (photons/s). Dark counts are excluded because
        an optical attenuator cannot reduce them.
        """
        if self.bins <= 1:
            return cp.asarray(1.0)

        ambient_photons_per_bin = cp.maximum(Cbkg, 0.0) * self.t_res
        log_term = math.log(self.bins / (self.bins - 1.0))
        safe_ambient = cp.maximum(
            ambient_photons_per_bin, cp.finfo(cp.float64).tiny
        )
        factor = cp.minimum(1.0, log_term / safe_ambient)
        return cp.where(ambient_photons_per_bin > 0.0, factor, 1.0)

    def _apply_optical_attenuation(self, Ppp, Cbkg):
        """Apply receiver-path optical transmission to signal and ambient."""
        if self.attenuation_factor is None:
            factor = self.calc_optimal_flux_attenuation(Cbkg)
        else:
            factor = self.attenuation_factor
        # Dark counts are added after this step and are not attenuated.
        return Ppp * factor, Cbkg * factor

    def _calc_bin_photon_means(self, tof, Ppp, Cbkg, batch_size=None):
        """Calculate per-pulse, per-bin signal and noise photon means."""
        bins_lb = cp.arange(self.bins, dtype=cp.float64) * self.t_res + self.bin1_t
        bins_ub = bins_lb + self.t_res
        jitter_shape = (self.pulse_per_frame, 1)
        if batch_size is not None:
            jitter_shape = (batch_size,) + jitter_shape
        jitter = cp.random.rand(*jitter_shape) * self.jitter

        if self.pulse_model == "emg":
            laser_click = Ppp * (
                self._pulse_cdf(bins_ub[None, :] - tof - jitter)
                - self._pulse_cdf(bins_lb[None, :] - tof - jitter)
            )
        else:
            laser_click = (Ppp / 2) * (
                scipy.special.erf(
                    (tof + jitter - bins_lb[None, :]) / (self.sigma * cp.sqrt(2))
                )
                - scipy.special.erf(
                    (tof + jitter - bins_ub[None, :]) / (self.sigma * cp.sqrt(2))
                )
            )

        noise_click = (Cbkg + self.dcr) * self.t_res
        return laser_click, noise_click

    def first_nonzero(self, arr, axis, invalid_val=-1):
        mask = arr!=0
        return cp.where(mask.any(axis=axis), mask.argmax(axis=axis), invalid_val)

    def calc_all_clicks(self, tof, Ppp, Cbkg):
        Ppp, Cbkg = self._apply_optical_attenuation(Ppp, Cbkg)
        laser_click, noise_click = self._calc_bin_photon_means(tof, Ppp, Cbkg)
        bino_prob = cp.fmin((noise_click + laser_click), 1.0)

        trials = cp.ones((self.pulse_per_frame, self.bins), dtype=int)
        clicks = cp.random.binomial(trials, bino_prob)
        if cp != np:
            clicks = clicks.astype(cp.float32)
        clicks = self.first_nonzero(clicks, axis=1, invalid_val=-1)
        mask = clicks == -1
        clicks = ((clicks + 0.5) * self.t_res / self.tdc_t_res).astype(cp.int32)
        clicks[clicks >= self.tdc_bins] = self.tdc_bins - 1
        clicks[mask] = -1

        survive = cp.concatenate(
            [cp.ones((self.pulse_per_frame, 1), dtype=bino_prob.dtype),
             cp.cumprod(1.0 - bino_prob[:, :-1], axis=1)], axis=1)
        exp_sig = float(cp.sum(laser_click * survive))
        exp_bkg = float(cp.sum(noise_click * survive))
        return clicks, exp_sig, exp_bkg

    def crop_from_center(self, depth):
        if depth.ndim != 2:
            raise ValueError("输入一个二维矩阵")
    
        rows, cols = depth.shape
        start_row = (rows - self.img_res[0]) // 2
        start_col = (cols - self.img_res[1]) // 2
        cropped = depth[
            start_row:start_row + self.img_res[0], 
            start_col:start_col + self.img_res[1]
        ]
        return cropped

    def calc_tof(self, depth):
        return (depth.astype(cp.float64) * 2) / self.c_speed

    def record_a_frame_clicks(self, ref, depth):
        depth = self.crop_from_center(cp.asarray(depth))
        h, w = depth.shape
        Ppp, Cbkg = self.calc_liklyhood(ref, depth)
        tof = self.calc_tof(depth)
        all_clicks = cp.zeros((h, w, self.pulse_per_frame))
        sig_map = cp.zeros((h, w))
        bkg_map = cp.zeros((h, w))
        for i in tqdm(range(h)):
            for j in tqdm(range(w), leave=False):
                clicks_ij, exp_sig, exp_bkg = self.calc_all_clicks(tof[i, j], Ppp[i, j], Cbkg[i, j])
                all_clicks[i, j] = clicks_ij
                sig_map[i, j] = exp_sig
                bkg_map[i, j] = exp_bkg
        return all_clicks, sig_map, bkg_map
    
    def calc_freqency(self, clicks):
        h, w, _ = clicks.shape
        freq = cp.zeros((h, w, self.tdc_bins))
        for i in tqdm(range(h)):
            for j in tqdm(range(w), leave=False):
                freq[i, j] = cp.bincount(clicks[i, j].astype(cp.int32) + 1, minlength=self.tdc_bins + 1)[1:]
        return freq

    def calc_depth(self, freq, algo="argmax"):
        has_counts = cp.sum(freq, axis=-1) > 0
        if algo == "argmax":
            tof = (freq.argmax(axis=-1) + 0.5) * self.tdc_t_res + self.bin1_t
            depth = (tof / 2) * self.c_speed
            return cp.where(has_counts, depth, cp.nan)
        elif algo == "centroid":
            t_bin = (cp.linspace(0, self.tdc_bins - 1, self.tdc_bins) + 0.5) * self.tdc_t_res + self.bin1_t
            total = cp.sum(freq, axis=-1)
            tof = cp.sum((t_bin[None, None, :] * freq), axis=-1) / cp.where(has_counts, total, 1)
            depth = (tof / 2) * self.c_speed
            return cp.where(has_counts, depth, cp.nan)
        else:
            raise ValueError(f"Unsupported algorithm: {algo}")
