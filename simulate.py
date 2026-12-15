import sys

import numpy as np
from matplotlib import pyplot as plt
from omegaconf import OmegaConf

sys.path.append(".")

from simulator.spad_lidar_NP import SPAD_LiDAR
from simulator.coates import coates_nonparalyzable, coates_first_photon

if __name__ == "__main__":
    
    # depth_img = load_depth("rgbd.png")
    depth_img = np.ones((8, 8))*9
    config = OmegaConf.load("configs/config.yaml")
    sensor_cfg = config.RX.sensor
    camera_cfg = config.RX.camera
    laser_cfg = config.TX.laser
    jitter = config.jitter
    bkg_lux = config.bkg_lux
    lidar = SPAD_LiDAR(
        sensor_cfg, camera_cfg, 
        laser_cfg, jitter, bkg_lux
    )
    clicks, sig_map, bkg_map = lidar.record_a_frame_clicks(1, depth_img)
    freq = lidar.calc_freqency(clicks)
    freq_, _ = coates_nonparalyzable(freq.get(), lidar.pulse_per_frame, sensor_cfg.dead_time / lidar.t_res)
    depth_ =  lidar.calc_depth(freq, "argmax")
    depth = lidar.crop_from_center(depth_img)
    # CuPy arrays expose .get(); in CPU fallback these are already NumPy arrays.
    depth_np = depth_.get() if hasattr(depth_, "get") else depth_
    freq_np = freq.get() if hasattr(freq, "get") else freq
    print(np.abs(depth_np - depth).mean())
    plt.bar(np.arange(lidar.tdc_bins), freq_np[0, 0])
    plt.show()
