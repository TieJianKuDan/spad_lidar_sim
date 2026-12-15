"""Fast first-photon SPAD LiDAR model using the configured TDC grid."""

from simulator.spad_lidar import (
    SPAD_LiDAR as _BaseSPADLiDAR,
    cp,
    np,
    scipy,
    tqdm,
)


class SPAD_LiDAR(_BaseSPADLiDAR):
    """First-photon model with shared physics and direct TDC-bin sampling."""

    def __init__(
        self,
        sensor_cfg,
        camera_cfg,
        laser_cfg,
        jitter,
        bkg_lux,
        attenuation_factor=None,
    ):
        super().__init__(
            sensor_cfg,
            camera_cfg,
            laser_cfg,
            jitter,
            bkg_lux,
            attenuation_factor=attenuation_factor,
        )
        self.t_res = self.tdc_t_res
        self.bins = self.tdc_bins

    def calc_all_clicks(self, tof, Ppp, Cbkg):
        Ppp, Cbkg = self._apply_optical_attenuation(Ppp, Cbkg)
        laser_click, noise_click = self._calc_bin_photon_means(tof, Ppp, Cbkg)
        mu = laser_click + noise_click
        event_prob = cp.fmin(1.0 - cp.exp(-mu), 1.0)

        trials = cp.ones((self.pulse_per_frame, self.bins), dtype=int)
        clicks = cp.random.binomial(trials, event_prob)
        if cp is not np:
            clicks = clicks.astype(cp.float32)
        clicks = self.first_nonzero(clicks, axis=1, invalid_val=-1)

        survive = cp.concatenate(
            [
                cp.ones((self.pulse_per_frame, 1), dtype=event_prob.dtype),
                cp.cumprod(1.0 - event_prob[:, :-1], axis=1),
            ],
            axis=1,
        )
        signal_fraction = cp.where(mu > 0, laser_click / mu, 0.0)
        background_fraction = cp.where(mu > 0, noise_click / mu, 0.0)
        exp_sig = float(cp.sum(survive * event_prob * signal_fraction))
        exp_bkg = float(cp.sum(survive * event_prob * background_fraction))
        return clicks, exp_sig, exp_bkg
