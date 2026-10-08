#!/root/miniconda3/bin/python
"""
SPAD LiDAR Simulation Script (RGB-based per-pixel reflectivity)
- Reads one frame from depth + RGB videos
- Computes per-pixel reflectivity from RGB (grayscale albedo)
- Runs SPAD simulation with GPU (cupy) acceleration
- Saves histogram data
"""
import os
import sys
import cv2
import numpy as np
from omegaconf import OmegaConf
from tqdm import tqdm

sys.path.append("./spad_lidar_sim")
from simulator.spad_lidar import SPAD_LiDAR

# ============================================================
# 配置
# ============================================================
DEPTH_VIDEO = "/root/autodl-tmp/I2-2000fps/depth/train/train_00003.mp4"
RGB_VIDEO   = "/root/autodl-tmp/I2-2000fps/i2-2kfps_v1/train/train_00003.mp4"
FRAME_IDX  = 0
IMG_RES    = [64, 64]
OUTPUT_DIR = "./spad_lidar_sim/output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# Step 1: 读取深度帧
# ============================================================
print(f"[1] Reading depth frame {FRAME_IDX}")
cap = cv2.VideoCapture(DEPTH_VIDEO)
cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_IDX)
ret, depth_frame = cap.read()
cap.release()
assert ret

# 解码深度图（归一化到 0-10m，原始 uint8: 0-255 → 0-10m）
depth_raw = depth_frame[:,:,0].astype(np.float32) * (50.0 / 255.0) + 50
print(f"    Depth range: {depth_raw.min():.3f} - {depth_raw.max():.3f} m")

# ============================================================
# Step 1b: 读取 RGB 帧
# ============================================================
print(f"[1b] Reading RGB frame {FRAME_IDX}")
cap = cv2.VideoCapture(RGB_VIDEO)
cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_IDX)
ret, rgb_frame = cap.read()
cap.release()
assert ret

# 灰度化 → 归一化为 albedo
gray = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
albedo_raw = gray / 255.0
print(f"    Albedo range: {albedo_raw.min():.4f} - {albedo_raw.max():.4f}")

# ============================================================
# Step 2: 中心裁剪到 SPAD 分辨率
# ============================================================
h_raw, w_raw = depth_raw.shape
h_tgt, w_tgt = IMG_RES
sr, sc = (h_raw - h_tgt) // 2, (w_raw - w_tgt) // 2
depth_crop = depth_raw[sr:sr+h_tgt, sc:sc+w_tgt]
albedo_crop = albedo_raw[sr:sr+h_tgt, sc:sc+w_tgt]
print(f"[2] Cropped to {h_tgt}x{w_tgt}: albedo mean={albedo_crop.mean():.4f}")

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

config = OmegaConf.load("/root/plan_0/spad_lidar_sim/configs/config.yaml")
config.RX.sensor.img_res = IMG_RES
lidar = SPAD_LiDAR(config.RX.sensor, config.RX.camera,
                   config.TX.laser, config.jitter, config.bkg_lux)

# ============================================================
# Step 4: 转 cupy 数组
# ============================================================
print("[4] Converting to GPU arrays...")
if GPU:
    depth_gpu = cp.asarray(depth_crop)
    albedo_gpu = cp.asarray(albedo_crop)
    print(f"    GPU mode: cupy {cp.__version__}")
else:
    depth_gpu = albedo_gpu = None  # 不会被用到
    print(f"    CPU mode: numpy")

# ============================================================
# Step 5: 模拟（逐像素反射率）
# ============================================================
print(f"\n[5] Running SPAD simulation (per-pixel albedo, mean={albedo_crop.mean():.4f})...")
clicks = lidar.record_a_frame_clicks(albedo_gpu, depth_gpu)
print(f"    Clicks shape: {clicks.shape}")

# ============================================================
# Step 6: 统计直方图
# ============================================================
print("[6] Computing histogram...")
freq = lidar.calc_freqency(clicks)
print(f"    Histogram shape: {freq.shape}")

# 转回 CPU
freq_cpu   = cp.asnumpy(freq).astype(np.float32)
clicks_cpu = cp.asnumpy(clicks)
albedo_cpu = cp.asnumpy(albedo_gpu) if GPU else albedo_crop

# ============================================================
# Step 7: 保存结果
# ============================================================
suffix = f"{h_tgt}x{w_tgt}_frame{FRAME_IDX}_rgb"
print(f"\n[7] Saving to {OUTPUT_DIR}/")
np.save(os.path.join(OUTPUT_DIR, f"histogram_{suffix}.npy"), freq_cpu)
np.save(os.path.join(OUTPUT_DIR, f"depth_input_{suffix}.npy"), depth_crop)
np.save(os.path.join(OUTPUT_DIR, f"clicks_{suffix}.npy"), clicks_cpu)
np.save(os.path.join(OUTPUT_DIR, f"albedo_{suffix}.npy"), albedo_cpu)
OmegaConf.save(config, os.path.join(OUTPUT_DIR, f"config_{suffix}.yaml"))
print(f"    ✅ Done: histogram_{suffix}.npy, albedo_{suffix}.npy, ...")

# ============================================================
# Step 8: 验证
# ============================================================
print("\n[8] Validation...")
depth_est = cp.asnumpy(lidar.calc_depth(freq, algo="argmax"))
mae = np.abs(depth_est - depth_crop).mean()
print(f"    Est depth: {depth_est.min():.3f} - {depth_est.max():.3f} m")
print(f"    GT  depth: {depth_crop.min():.3f} - {depth_crop.max():.3f} m")
print(f"    MAE: {mae:.4f} m")
print(f"    Mean photons/pixel: {freq_cpu.mean():.2f}")
print(f"    Max photons/pixel: {freq_cpu.max():.0f}")
