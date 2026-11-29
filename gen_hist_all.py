#!/root/miniconda3/bin/python
"""
SPAD LiDAR Simulation Script (NYU native, full photon-click stream)

相对原 gen_hist_all.py 只改两处口径，与 gen_hist_nyu.py 对齐：
  1. 数据源：dataset/depth.npy + gray.npy（归一化 0-1、重映射 5~25 m）
     -> dataset/nyu_depth_v2_labeled.mat 的 native 米制深度（0.7~10 m，不重映射）
        边缘固定裁掉 10 px（NYU 边缘有错误值），再按 SCALE 降采样
  2. 测距窗：[0, 30] m（29.3 cm/bin）-> [0, 10.24] m（1024 bins，1.0 cm/bin）
其余保持原样：spad_lidar_all 模拟器、逐像素反射率、位打包 8 bin/byte 事件流、
输出到 output_/、文件名后缀 {H}x{W}_nyu。

唯一不产生的产物是直方图：只记录光子事件流
    clicks shape = (H, W, pulse_per_frame=1125, 128) uint8  (~10.2 GB @ 230x310)
    decode: simulator.spad_lidar_all.decode_clicks(clicks[i,j]) -> (1125, 1024) 0/1
输出：clicks_ / depth_ / albedo_ / config_（无 histogram_）

用法（与 gen_hist_nyu.py 参数一致）:
    python gen_hist_all.py --frame 100 --bkg-lux 300 --scale 0.5
    python gen_hist_all.py --frame 100 --bkg-lux 300 --scale 0.1
    python gen_hist_all.py --frame 100 --scale 0.5 --out-root /root/autodl-tmp/clicks
"""
import argparse
import os
import sys

import cv2
import numpy as np
from omegaconf import OmegaConf
from tqdm import tqdm

SPAD_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(SPAD_DIR)
from simulator.spad_lidar_all import SPAD_LiDAR

# ============================================================
# 配置（仅数据源与测距窗按 gen_hist_nyu 对齐，其余沿用原脚本）
# ============================================================
DATASET_DIR = os.path.join(SPAD_DIR, "dataset")
MAT_PATH    = os.path.join(DATASET_DIR, "nyu_depth_v2_labeled.mat")
CONFIG_PATH = os.path.join(SPAD_DIR, "configs", "config.yaml")
DEFAULT_OUT = os.path.join(SPAD_DIR, "clicks")   # 事件流默认落盘目录
N_FRAMES  = 1449
BORDER    = 10                     # NYU 边缘错误值，固定裁掉四边各 10 px
DEPTH_RANGE = [0.0, 10.24]         # 测距窗 10.24 m -> 1024 bins, bin 宽 1.0 cm


def parse_args():
    """命令行参数与 gen_hist_nyu.py 保持一致（--frame/--bkg-lux/--scale/--mat/--out-root）。"""
    ap = argparse.ArgumentParser(
        description="NYU native-scale SPAD simulation (photon events, no histogram)")
    ap.add_argument("--frame", type=int, required=True,
                    help="NYU 帧索引 0..%d" % (N_FRAMES - 1))
    ap.add_argument("--bkg-lux", type=float, default=None,
                    help="背景光照 lux（SNR 旋钮；缺省用 config.yaml 的值）")
    ap.add_argument("--scale", type=float, default=0.1,
                    help="降采样比例（0.1 -> 46x62，0.5 -> 230x310，1.0 -> 460x620）")
    ap.add_argument("--mat", default=MAT_PATH, help="nyu mat 路径")
    ap.add_argument("--out-root", default=DEFAULT_OUT,
                    help="输出根目录（230x310 约 10.3 GB，根分区不够时指到数据盘）")
    return ap.parse_args()


A = parse_args()
assert 0 <= A.frame < N_FRAMES, "frame 超出范围 0..%d" % (N_FRAMES - 1)
SCALE = A.scale
OUTPUT_DIR = A.out_root
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_nyu_frame(mat_path, idx):
    """第 idx 帧 -> (depth_m (480,640) float32, albedo (480,640) float32 0-1)。

    mat 内存储为转置布局 (640,480)，转回图像学 (480,640)；
    反照率取 RGB 亮度线性加权（BT.601），归一化到 0-1。
    """
    import h5py
    with h5py.File(mat_path, "r") as f:
        depth = f["depths"][idx].T.astype(np.float32)
        img = f["images"][idx].transpose(2, 1, 0).astype(np.float32)  # (480,640,3)
    gray = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2])
    return depth, np.clip(gray / 255.0, 0.0, 1.0)


def strip_border(h, w, k):
    """裁掉四边 BORDER 像素，再中心裁剪到 k 的整数倍（保证降采样后为整数）。"""
    h_b, w_b = h - 2 * BORDER, w - 2 * BORDER
    h_c, w_c = (h_b // k) * k, (w_b // k) * k
    r0 = BORDER + (h_b - h_c) // 2
    c0 = BORDER + (w_b - w_c) // 2
    return r0, c0, h_c, w_c


# ============================================================
# Step 1: 读取 NYU 帧（native 米制深度，无重映射）
# ============================================================
print("[1] Loading NYU frame %d (native metric depth)" % A.frame)
depth_raw, albedo_raw = load_nyu_frame(A.mat, A.frame)
print("    raw shape: %s, depth[%.3f, %.3f] m, albedo mean=%.4f"
      % (depth_raw.shape, depth_raw.min(), depth_raw.max(), albedo_raw.mean()))

# ============================================================
# Step 2: 裁掉边缘 10px + 降采样（深度保持米制，不做归一化重映射）
# ============================================================
k = max(1, int(round(1.0 / SCALE)))
r0, c0, h_crop, w_crop = strip_border(*depth_raw.shape, k)
depth_c = depth_raw[r0:r0 + h_crop, c0:c0 + w_crop]
albedo_c = albedo_raw[r0:r0 + h_crop, c0:c0 + w_crop]
h_tgt, w_tgt = h_crop // k, w_crop // k
depth_m = cv2.resize(depth_c, (w_tgt, h_tgt), interpolation=cv2.INTER_AREA)
albedo = cv2.resize(albedo_c, (w_tgt, h_tgt), interpolation=cv2.INTER_AREA)
albedo = np.clip(albedo, 0.0, 1.0)
IMG_RES = [h_tgt, w_tgt]
print("[2] Strip border %dpx: %s -> %s, downsample x1/%d -> %dx%d, "
      "depth[%.3f, %.3f] m, albedo mean=%.4f"
      % (BORDER, tuple(depth_raw.shape), (h_crop, w_crop), k, h_tgt, w_tgt,
         depth_m.min(), depth_m.max(), albedo.mean()))

# ============================================================
# Step 3: 初始化模拟器（native 测距窗）
# ============================================================
print("[3] Initializing SPAD LiDAR simulator...")
try:
    import cupy as cp
    GPU = True
except Exception:
    import numpy as cp
    GPU = False

config = OmegaConf.load(CONFIG_PATH)
if A.bkg_lux is not None:                    # 照度旋钮（缺省用 config.yaml 的值）
    config.bkg_lux = A.bkg_lux
config.RX.sensor.img_res = IMG_RES            # 以深度图分辨率为准，覆盖配置
config.RX.sensor.depth_range = DEPTH_RANGE    # 测距范围 0~10.24 m
lidar = SPAD_LiDAR(config.RX.sensor, config.RX.camera,
                   config.TX.laser, config.jitter, config.bkg_lux)
bin_cm = lidar.tdc_t_res * lidar.c_speed / 2 * 100
print("    depth_range=%s  tdc bins=%d  bin=%.2f cm  fine bins=%d  bkg_lux=%g  GPU=%s"
      % (DEPTH_RANGE, lidar.tdc_bins, bin_cm, lidar.bins, config.bkg_lux, GPU))

# ============================================================
# Step 4: 转数组（GPU 时上 cupy）
# ============================================================
print("[4] Preparing arrays...")
if GPU:
    ref_in = cp.asarray(albedo)
    dep_in = cp.asarray(depth_m)
    print("    GPU mode: cupy %s" % cp.__version__)
else:
    ref_in = albedo
    dep_in = depth_m
    print("    CPU mode: numpy")

# ============================================================
# Step 5: 模拟（逐像素反射率）— 记录完整点击流（位打包）
# ============================================================
print("\n[5] Running SPAD simulation (per-pixel albedo, mean=%.4f)..." % albedo.mean())
clicks = lidar.record_a_frame_clicks(ref_in, dep_in)
print("    Packed clicks shape: %s  (H, W, pulse_per_frame, 128), "
      "~%.1f GB" % (clicks.shape, clicks.nbytes / 1e9))

# ============================================================
# Step 6: 事件统计（不累加直方图）
# ============================================================
print("[6] Event statistics (no histogram)...")
h_ev, w_ev, n_pulse, n_byte = clicks.shape
BITCNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None],
                       axis=1).sum(axis=1).astype(np.int32)
n_ev = np.zeros((h_ev, w_ev), np.int32)
for i in tqdm(range(h_ev), desc="count"):
    n_ev[i] = BITCNT[clicks[i]].sum(axis=(1, 2))
print("    events/pixel: mean=%.2f  median=%.0f  max=%d"
      % (n_ev.mean(), np.median(n_ev), n_ev.max()))
print("    empty-pixel rate (0 event): %.3f%%" % (100.0 * (n_ev == 0).mean()))
print("    recorded events total: %.3e" % n_ev.sum())

albedo_cpu = cp.asnumpy(ref_in) if GPU else albedo
depth_cpu = cp.asnumpy(dep_in) if GPU else depth_m

# ============================================================
# Step 7: 保存结果（无 histogram）
# ============================================================
suffix = "%dx%d_nyu" % (h_tgt, w_tgt)
print("\n[7] Saving to %s/" % OUTPUT_DIR)
np.save(os.path.join(OUTPUT_DIR, "clicks_%s.npy" % suffix), clicks)
np.save(os.path.join(OUTPUT_DIR, "depth_input_%s.npy" % suffix), depth_cpu)
np.save(os.path.join(OUTPUT_DIR, "albedo_%s.npy" % suffix), albedo_cpu)
OmegaConf.save(config, os.path.join(OUTPUT_DIR, "config_%s.yaml" % suffix))
print("    Done: clicks_%s.npy, depth_input_%s.npy, albedo_%s.npy, "
      "config_%s.yaml" % (suffix, suffix, suffix, suffix))

# ============================================================
# Step 8: 验证（事件流可解码性 + 深度范围）
# ============================================================
print("\n[8] Validation (event stream only)...")
from simulator.spad_lidar_all import decode_clicks
ii, jj = h_ev // 2, w_ev // 2
dec = decode_clicks(clicks[ii, jj])              # (n_pulse, 1024) 0/1
print("    decode sample pixel (%d,%d): shape=%s  events=%d"
      % (ii, jj, dec.shape, int(dec.sum())))
print("    GT  depth: %.3f - %.3f m" % (depth_m.min(), depth_m.max()))
print("    ranging window: %.2f - %.2f m, bin=%.2f cm"
      % (DEPTH_RANGE[0], DEPTH_RANGE[1], bin_cm))
print("    Done.")
