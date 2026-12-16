import sys

sys.path.append(".")

import numpy as np
import torch
from dtof import PEDHBaseClass
from plot_utils import plot_transient, plot_edh, plot_edh_traj
from edh_postproc import PostProcEDH
from matplotlib import pyplot as plt
from omegaconf import OmegaConf

from simulator.spad_lidar import SPAD_LiDAR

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
    depth_ =  lidar.calc_depth(freq, "argmax")
    depth = lidar.crop_from_center(depth_img)
    print(np.abs(depth_.get() - depth).mean())
    plt.bar(np.arange(lidar.tdc_bins), freq[0, 0].get())
    plt.savefig("temp1.jpg")
    

    spc1 = PEDHBaseClass(
        8, 8,
        lidar.pulse_per_frame,
        "cuda",
        lidar.tdc_bins,
        8,
        pix_c=0, pix_r=0,
        save_traj=True,
        step_params={"k":1,}
    )

    captured_data = spc1.capture(torch.from_numpy(clicks.get()))

    edh_data = captured_data["edh"].cpu().numpy() 
    ewh_data = captured_data["ewh"].cpu().numpy()
    edh_list = captured_data["traj"]
    edh_list = np.array(edh_list)

    postproc = PostProcEDH(
        8, 8,
        lidar.tdc_bins,
        lidar.tdc_bins * lidar.tdc_t_res * 1e9,
        "cuda"
    )

    bin_w_inv_, bin_idx_, dist_idx_, dist_ = postproc.edh2depth_t(torch.tensor(edh_data[:,:,1:-1], device="cuda"), mode=1)
    print(np.abs(dist_.cpu() - depth).mean())

    fig, ax = plt.subplots(1,1, figsize=(10,4))
    ymax = ((np.sum(ewh_data[0, 0,:])/16)).item()
    plot_edh(edh_data[0, 0, :], ax, ymax = ymax)
    plot_transient(ax, ewh_data[0, 0,:], plt_type='-b',label="EWH")
    fig.savefig("temp2.jpg")
