import sys

sys.path.append(".")

import numpy as np
from matplotlib import pyplot as plt
from omegaconf import OmegaConf
from tqdm import tqdm

from simulator.spad_lidar import SPAD_LiDAR

try:
    import cupy as cp
except RuntimeError:
    import numpy as cp


class TwoStepHistogram:
    def __init__(
        self, 
        tdc_t_res,
        bin1_t,
        c_speed,
        total_bins=1024, 
        coarse_bins=32,
        fine_bins=32, 
        coarse_thresh=0.5,
    ):
        self.tdc_t_res = tdc_t_res
        self.bin1_t = bin1_t
        self.c_speed = c_speed
        self.total_bins = total_bins
        self.coarse_bins = coarse_bins
        self.fine_bins = fine_bins
        self.coarse_thresh = coarse_thresh
        assert total_bins == coarse_bins * fine_bins, \
            f"Total bins mismatch: {total_bins} != {coarse_bins} * {fine_bins}"

    def calc_freqency(self, clicks, bins=32):
        h, w, _ = clicks.shape
        freq = cp.zeros((h, w, bins))
        for i in tqdm(range(h)):
            for j in tqdm(range(w), leave=False):
                freq[i, j] = cp.bincount(clicks[i, j].astype(cp.int32) + 1, minlength=bins + 1)[1:]
        return freq

    def two_step_histogram(
        self,
        clicks: np.ndarray,
    ):
        _, _, num_pluses = clicks.shape

        coarse_clicks = clicks[:, :, 0:num_pluses*self.coarse_thresh]
        mask = coarse_clicks != -1
        coarse_clicks[mask] = coarse_clicks[mask] // self.coarse_bins
        coarse_freq = self.calc_freqency(coarse_clicks, self.coarse_bins)
        coarse_site = coarse_freq.argmax(axis=-1)

        fine_clicks = clicks[:, :, num_pluses * self.coarse_thresh:]
        mask = (fine_clicks >= (coarse_site * self.coarse_bins)[:, :, None]) \
            & (fine_clicks < (coarse_site * self.coarse_bins + self.coarse_bins)[:, :, None])
        fine_clicks = cp.where(mask, fine_clicks - (coarse_site * self.coarse_bins)[:, :, None], -1)
        fine_freq = self.calc_freqency(fine_clicks, self.fine_bins)
        fine_site = fine_freq.argmax(axis=-1)
        site = coarse_site * self.coarse_bins + fine_site
        tof = (site + 0.5) * self.tdc_t_res + self.bin1_t
        return (tof / 2) * self.c_speed
    

if __name__ == "__main__":
    
    # depth_img = load_depth("rgbd.png")
    depth_img = np.ones((8, 8))*9
    config = OmegaConf.load("simulator/configs/lidar.yaml")
    sensor_cfg = config.RX.sensor
    camera_cfg = config.RX.camera
    laser_cfg = config.TX.laser
    jitter = config.jitter
    bkg_lux = config.bkg_lux
    lidar = SPAD_LiDAR(
        sensor_cfg, camera_cfg, 
        laser_cfg, jitter, bkg_lux
    )
    clicks = lidar.record_a_frame_clicks(0.08956, depth_img)
    freq = lidar.calc_freqency(clicks)
    depth_1 =  lidar.calc_depth(freq, "argmax")
    depth = lidar.crop_from_center(depth_img)
    print(np.abs(depth_1.get() - depth).mean())
    plt.bar(np.arange(lidar.tdc_bins), freq[0, 0].get())
    plt.show()
    
    tsh = TwoStepHistogram(
        tdc_t_res=lidar.tdc_t_res,
        bin1_t=lidar.bin1_t,
        c_speed=lidar.c_speed,
        total_bins=lidar.tdc_bins,
        coarse_bins=32,
        fine_bins=32,
        coarse_thresh=0.5,
    )
    
    depth_2 = tsh.two_step_histogram(clicks)
    print(np.abs(depth_2.get() - depth).mean())
