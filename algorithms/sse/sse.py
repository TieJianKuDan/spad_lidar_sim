import heapq
import sys

import numpy as np
from matplotlib import pyplot as plt
from omegaconf import OmegaConf
from tqdm import tqdm

sys.path.append(".")

from simulator.spad_lidar import SPAD_LiDAR


class SpaceSaving:

    def __init__(self, capacity):
        self.capacity = capacity
        self.counters = {}
        self.min_heap = []

    def update(self, item):
        if item in self.counters:
            self.counters[item][0] += 1
            heapq.heappush(self.min_heap, (self.counters[item][0], item))
        elif len(self.counters) < self.capacity:
            self.counters[item] = [1, 0]
            heapq.heappush(self.min_heap, (self.counters[item][0], item))
        else:
            while self.min_heap:
                min_count, min_item = heapq.heappop(self.min_heap)
                if (min_item in self.counters and
                        self.counters[min_item][0] == min_count):
                    del self.counters[min_item]
                    self.counters[item] = [min_count + 1, min_count]
                    heapq.heappush(self.min_heap, (min_count + 1, item))
                    break

    def query(self, k=1):
        sorted_items = sorted(self.counters.items(),
                              key=lambda x: x[1][0],
                              reverse=True)
        return [(count_and_err[0], elem) for elem, count_and_err in sorted_items[:k]]

    def get_summary(self):
        print(f"当前容量: {self.capacity}, 已用: {len(self.counters)}")
        print("元素 -> [估计频数, 误差]")
        for elem, (cnt, err) in sorted(self.counters.items(),
                                        key=lambda x: x[1][0],
                                        reverse=True):
            print(f"  {elem:>10} -> [{cnt:>4}, {err:>4}]")
        print("-" * 30)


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
    plt.show()
    
    h, w, p = clicks.shape
    ss = SpaceSaving(10)
    freq_ = freq.argmax(axis=-1)
    for i in tqdm(range(h)):
        for j in tqdm(range(w), leave=False):
            for e in range(p):
                cur_click = int(clicks[i, j, e])
                if cur_click == -1:
                    continue
                ss.update(cur_click)
            freq_[i, j] = ss.query()[0][1]
            ss.counters = {}
            ss.min_heap = []
