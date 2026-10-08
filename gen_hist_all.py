#!/root/miniconda3/bin/python
"""
SPAD LiDAR Simulation Script (NYU dataset, per-pixel reflectivity, FULL resolution)
- Reads depth.npy (normalized 0-1) and gray.npy (albedo 0-1) from dataset/
- Maps normalized depth [0,1] -> scene depth [5, 25] m
- Simulator ranging window: 0-30 m (config.depth_range overridden)
- Downsamples depth & gray by 1/2 (460x620 -> 230x310) for full-resolution stream
- Runs SPAD simulation (cupy GPU if available)
- Records FULL photon-click stream, bit-packed 8 bin/byte:
  clicks shape = (H, W, pulse_per_frame=1125, 128) uint8  (~10.2 GB @ 230x310)
  decode via simulator.spad_lidar.decode_clicks(clicks[i,j]) -> (1125, 1024) 0/1
- Saves histogram / depth_input / packed clicks / albedo / config
"""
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
# 配置
# ============================================================
DATASET_DIR = os.path.join(SPAD_DIR, "dataset")
DEPTH_PATH  = os.path.join(DATASET_DIR, "depth.npy")
GRAY_PATH   = os.path.join(DATASET_DIR, "gray.npy")
CONFIG_PATH = os.path.join(SPAD_DIR, "configs", "config.yaml")
OUTPUT_DIR  = os.path.join(SPAD_DIR, "output_")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SCALE = 0.5                        # 缩小为原来的 1/10
DEPTH_RANGE = [0.0, 30.0]          # 模拟器测距范围 0~30 m
SCENE_MIN, SCENE_MAX = 5.0, 25.0   # 场景深度范围 5~25 m

# ============================================================
# Step 1: 读取 depth / gray
# ============================================================
print("[1] Loading depth.npy & gray.npy")
depth_norm = np.load(DEPTH_PATH).astype(np.float32)   # (460,620) 归一化 0-1
gray_raw   = np.load(GRAY_PATH).astype(np.float32)    # (460,620) albedo 0-1
assert depth_norm.ndim == 2 and gray_raw.ndim == 2
assert depth_norm.shape == gray_raw.shape, "depth/gray 分辨率不一致"
print(f"    raw shape: {depth_norm.shape}, "
      f"depth[{depth_norm.min():.3f},{depth_norm.max():.3f}] "
      f"gray[{gray_raw.min():.3f},{gray_raw.max():.3f}]")

# ============================================================
# Step 2: 缩小 1/10（INTER_AREA 适合降采样）
# ============================================================
h_raw, w_raw = depth_norm.shape
h_tgt, w_tgt = int(round(h_raw * SCALE)), int(round(w_raw * SCALE))
print(f"[2] Downsampling {h_raw}x{w_raw} -> {h_tgt}x{w_tgt}")
depth_small = cv2.resize(depth_norm, (w_tgt, h_tgt), interpolation=cv2.INTER_AREA)
gray_small  = cv2.resize(gray_raw,  (w_tgt, h_tgt), interpolation=cv2.INTER_AREA)
# 归一化深度 0-1 -> 场景深度 5-25 m
depth_m = SCENE_MIN + depth_small * (SCENE_MAX - SCENE_MIN)
albedo  = np.clip(gray_small, 0.0, 1.0)
IMG_RES = [h_tgt, w_tgt]   # [H, W]，以深度图分辨率覆盖 config.img_res
print(f"    depth_m range: {depth_m.min():.3f} - {depth_m.max():.3f} m, "
      f"albedo mean={albedo.mean():.4f}")

# ============================================================
# Step 3: 初始化模拟器
# ============================================================
print("[3] Initializing SPAD LiDAR simulator...")
try:
    import cupy as cp
    GPU = True
except Exception:
    import numpy as cp
    GPU = False

config = OmegaConf.load(CONFIG_PATH)
config.RX.sensor.img_res = IMG_RES           # 以深度图分辨率为准，覆盖配置
config.RX.sensor.depth_range = DEPTH_RANGE   # 测距范围 0~30 m
lidar = SPAD_LiDAR(config.RX.sensor, config.RX.camera,
                   config.TX.laser, config.jitter, config.bkg_lux)

# ============================================================
# Step 4: 转数组（GPU 时上 cupy）
# ============================================================
print("[4] Preparing arrays...")
if GPU:
    ref_in = cp.asarray(albedo)
    dep_in = cp.asarray(depth_m)
    print(f"    GPU mode: cupy {cp.__version__}")
else:
    ref_in = albedo
    dep_in = depth_m
    print("    CPU mode: numpy")

# ============================================================
# Step 5: 模拟（逐像素反射率）— 记录完整点击流（位打包）
# ============================================================
print(f"\n[5] Running SPAD simulation (per-pixel albedo, mean={albedo.mean():.4f})...")
clicks = lidar.record_a_frame_clicks(ref_in, dep_in)
print(f"    Packed clicks shape: {clicks.shape}  (H, W, pulse_per_frame, 128), "
      f"~{clicks.nbytes/1e9:.1f} GB")

# ============================================================
# Step 6: 统计直方图（从打包流解包求和）
# ============================================================
print("[6] Computing histogram...")
freq = lidar.calc_freqency(clicks)
print(f"    Histogram shape: {freq.shape}")

freq_cpu   = cp.asnumpy(freq).astype(np.float32)
clicks_cpu = cp.asnumpy(clicks)
albedo_cpu = cp.asnumpy(ref_in) if GPU else albedo
depth_cpu  = cp.asnumpy(dep_in) if GPU else depth_m

# ============================================================
# Step 7: 保存结果
# ============================================================
suffix = f"{h_tgt}x{w_tgt}_nyu"
print(f"\n[7] Saving to {OUTPUT_DIR}/")
np.save(os.path.join(OUTPUT_DIR, f"histogram_{suffix}.npy"), freq_cpu)
np.save(os.path.join(OUTPUT_DIR, f"depth_input_{suffix}.npy"), depth_cpu)
np.save(os.path.join(OUTPUT_DIR, f"clicks_{suffix}.npy"), clicks_cpu)
np.save(os.path.join(OUTPUT_DIR, f"albedo_{suffix}.npy"), albedo_cpu)
OmegaConf.save(config, os.path.join(OUTPUT_DIR, f"config_{suffix}.yaml"))
print(f"    Done: histogram_{suffix}.npy, depth_input_{suffix}.npy, "
      f"clicks_{suffix}.npy, albedo_{suffix}.npy, config_{suffix}.yaml")

# ============================================================
# Step 8: 验证
# ============================================================
print("\n[8] Validation...")
depth_est = cp.asnumpy(lidar.calc_depth(freq, algo="argmax"))
mae = np.abs(depth_est - depth_m).mean()
print(f"    Est depth: {depth_est.min():.3f} - {depth_est.max():.3f} m")
print(f"    GT  depth: {depth_m.min():.3f} - {depth_m.max():.3f} m")
print(f"    MAE: {mae:.4f} m")
print(f"    Mean photons/pixel: {freq_cpu.mean():.2f}")
print(f"    Max photons/pixel: {freq_cpu.max():.0f}")
