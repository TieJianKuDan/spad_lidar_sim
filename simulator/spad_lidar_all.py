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


def merge_to_1024(x, out_bins=1024):
    """
    x: shape (h, w, N) 或 (..., N)
    返回: shape (..., out_bins)
    将最后一维 N 段按顺序分成 out_bins 组，每组求和。
    """
    T = x.shape[-1]
    if T < out_bins:
        raise ValueError(
            f"原始段数 T={T} 小于目标份数 {out_bins}，"
            "无法仅通过相加合并成更多份。可补零、插值或减少目标份数。"
        )

    # 按比例分组：组 g 的起点 = round(g * T / out_bins)，
    # 使细 bin x 落入粗 bin round(x * out_bins / T)（边界误差 < 0.5 细 bin）。
    # 旧实现"前 rem 组多 1 段"的前缀分组会产生随位置线性增长的最大 ~20 bin 偏移
    # （T=4014 时 0 -> -19.99 bin = -0.586 m，在组 941/942 交界处跳回）。
    starts = np.round(np.arange(out_bins) * (T / out_bins)).astype(np.int64)

    # 防止整数溢出
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.int64, copy=False)

    # 沿最后一维分组求和
    y = np.add.reduceat(x, starts, axis=-1)
    return y


def encode_clicks(events):
    """将 0/1 光子事件流按 8 bin/字节 位打包（压缩 8×）。

    events: (..., 1024)，每元素为 0/1（非 0 即视为有点击）
    返回:   (..., 128) uint8，字节 g 的第 k 位保存 bin (8*g + k) 的点击。

    例: encode_clicks(np.zeros((1, 1, 1125, 1024))) -> (1, 1, 1125, 128)
    """
    *lead, n = events.shape
    if n != 1024:
        raise ValueError(f"最后一维应为 1024，收到 {n}")
    ev = events > 0                                   # 非 0 即点击 -> bool
    packed = np.zeros((*lead, 128), dtype=np.uint8)
    for k in range(8):
        # bins k, k+8, ... = 8*g+k（g=0..127），共 128 个 -> reshape 成 (..., 128)
        sub = ev[..., k::8].reshape(*lead, 128).astype(np.uint8)
        packed |= (sub << k)                           # 写入第 k 位
    return packed


def decode_clicks(packed):
    """encode_clicks 的逆操作。

    packed: (..., 128) uint8
    返回:   (..., 1024) uint8，每元素 0/1。

    例: decode_clicks(encode_clicks(x)) == (x > 0)
    """
    *lead, m = packed.shape
    if m != 128:
        raise ValueError(f"最后一维应为 128，收到 {m}")
    events = np.zeros((*lead, 1024), dtype=np.uint8)
    for k in range(8):
        bits = ((packed >> k) & 1).astype(np.uint8)    # 字节 g 的第 k 位 = bin(8*g+k)
        events[..., k::8] = bits
    return events


class SPAD_LiDAR:

    def __init__(self, sensor_cfg, camera_cfg, laser_cfg, jitter, bkg_lux):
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

        xs = np.linspace(-8.0, 12.0, 40001)
        ys = np.array([emg_pdf_unit_sigma(float(x)) for x in xs])
        peak_i = int(np.argmax(ys))
        half = ys[peak_i] / 2.0
        left_i = int(np.flatnonzero(ys[:peak_i] < half)[-1])
        right_i = peak_i + int(np.flatnonzero(ys[peak_i:] < half)[0])
        sigma = self.pulse_fwhm / (xs[right_i] - xs[left_i])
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

    def first_nonzero(self, arr, axis, invalid_val=-1):
        mask = arr!=0
        return cp.where(mask.any(axis=axis), mask.argmax(axis=axis), invalid_val)

    def calc_all_clicks(self, tof, Ppp, Cbkg):
        bins_lb = cp.linspace(0, self.bins - 1, self.bins) * self.t_res + self.bin1_t
        bins_ub = cp.linspace(1, self.bins, self.bins) * self.t_res + self.bin1_t
        bins_lb = cp.tile(bins_lb, [self.pulse_per_frame, 1])
        bins_ub = cp.tile(bins_ub, [self.pulse_per_frame, 1])
        jit = (cp.random.rand(self.pulse_per_frame)) * self.jitter
        jit = cp.tile(jit.reshape((-1, 1)), [1, self.bins])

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
        bino_prob = cp.fmin((noise_click + laser_click), 1.0)

        trials = cp.ones((self.pulse_per_frame, self.bins), dtype=int)
        clicks = cp.random.binomial(trials, bino_prob)
        if cp != np:
            clicks = clicks.astype(cp.float32)
        # clicks = self.first_nonzero(clicks, axis=1, invalid_val=-1)
        # mask = clicks == -1
        # clicks = ((clicks + 0.5) * self.t_res / self.tdc_t_res).astype(cp.int32)
        # clicks[clicks >= self.tdc_bins] = self.tdc_bins - 1
        # clicks[mask] = -1
        return clicks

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
        # 位打包存储：每像素 (pulse_per_frame, 1024) 的 0/1 事件 -> (pulse_per_frame, 128) 字节
        # 230x310 下约 10.2 GB（82 GB 的 1/8），记录完整光子流用于后续门控/重窗仿真
        all_clicks = np.zeros((h, w, self.pulse_per_frame, 128), dtype=np.uint8)
        for i in tqdm(range(h)):
            for j in tqdm(range(w), leave=False):
                raw = merge_to_1024(self.calc_all_clicks(tof[i, j], Ppp[i, j], Cbkg[i, j]).get())
                all_clicks[i, j] = encode_clicks(raw)
        return all_clicks

    def calc_freqency(self, clicks):
        """从记录的点击流统计每 bin 直方图。clicks 可为位打包 (h,w,pf,128) 或原始 (h,w,pf,1024)。"""
        h, w = clicks.shape[:2]
        if clicks.shape[-1] == 128:
            # 位打包：逐像素解包后沿脉冲轴求和
            freq = np.zeros((h, w, self.tdc_bins), dtype=np.float32)
            for i in tqdm(range(h)):
                for j in tqdm(range(w), leave=False):
                    dec = decode_clicks(clicks[i, j])          # (pf, 1024) uint8
                    freq[i, j] = dec.sum(axis=0)              # 沿脉冲轴求和 -> 每 bin 光子数
            return cp.asarray(freq)
        else:
            # 原始 0/1 流：直接沿脉冲轴求和
            freq = np.zeros((h, w, self.tdc_bins), dtype=np.float32)
            for i in tqdm(range(h)):
                for j in tqdm(range(w), leave=False):
                    freq[i, j] = clicks[i, j].sum(axis=0)
            return cp.asarray(freq)

    def calc_depth(self, freq, algo="argmax"):
        if algo == "argmax":
            tof = (freq.argmax(axis=-1) + 0.5) * self.tdc_t_res + self.bin1_t
            return (tof / 2) * self.c_speed
        elif algo == "centroid":
            t_bin = (cp.linspace(0, self.bins - 1, self.bins) + 0.5) * self.tdc_t_res + self.bin1_t
            tof = cp.sum((t_bin[None, None, :] * freq), axis=-1) / cp.sum(freq, axis=-1)
            return (tof / 2) * self.c_speed
        else:
            raise ValueError(f"Unsupported algorithm: {algo}")
