#!/root/miniconda3/bin/python
"""
SPAD LiDAR Simulation Script (NYU Depth V2 labeled, native metric scale)

轨道一（native 自洽基准）：
- 直接从 nyu_depth_v2_labeled.mat 读指定帧的填充深度（m，约 0.7~10）与
  RGB -> 灰度反照率，不做任何深度重映射（深度/透视/反照率口径自洽）
- 测距窗口 0~10.24 m：1024 bins -> bin 宽恰 1 cm（native 深度最大 9.995 m）
- bkg_lux 为 SNR 旋钮：Cbkg ∝ lux 严格线性，信号侧不受影响
- 死时间 / jitter / DCR / 大气衰减等物理模型与原版一致

用法:
    python gen_hist_nyu.py --frame 100 --bkg-lux 300
    python gen_hist_nyu.py --frame 100 --bkg-lux 300 --scale 0.5
    python gen_hist_nyu.py --frame 100 --bkg-lux 0 --save-clicks
输出: output/lux{L}/f{帧号}/  下含 depth_{H}x{W}_nyu.npy /
      histogram_ / albedo_ / snr_stats_ / snr_summary_ / config_
      （clicks_ 需 --save-clicks；文件名带分辨率后缀，帧号由目录区分）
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
from simulator.spad_lidar import SPAD_LiDAR

CONFIG_PATH = os.path.join(SPAD_DIR, "configs", "config.yaml")
MAT_PATH = os.path.join(SPAD_DIR, "dataset", "nyu_depth_v2_labeled.mat")
N_FRAMES = 1449
DEPTH_RANGE = [0.0, 10.24]     # 测距窗 10.24 m -> 1024 bins, bin 宽 1.0 cm
BORDER = 10                    # NYU 边缘像素有错误值，固定裁掉四边各 10 px
                               # （480x640 -> 460x620，与原 depth.npy 口径一致）


def load_nyu_frame(mat_path, idx):
    """第 idx 帧 -> (depth_m (480,640) float32, albedo (480,640) float32 0-1)。

    mat 内存储为转置布局 (640,480)，转回图像学 (480,640)；
    反照率取 RGB 亮度线性加权（BT.601），归一化到 0-1。
    边缘无效值统一由 strip_border 裁剪（固定 10 px），此处不裁。
    """
    import h5py
    with h5py.File(mat_path, "r") as f:
        depth = f["depths"][idx].T.astype(np.float32)
        img = f["images"][idx].transpose(2, 1, 0).astype(np.float32)  # (480,640,3)
    gray = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2])
    return depth, np.clip(gray / 255.0, 0.0, 1.0)


def strip_border(h, w, k):
    """固定裁掉四边 BORDER 像素后，再中心裁剪到 k 的整数倍（保证 scale 后为整数）。"""
    h_b, w_b = h - 2 * BORDER, w - 2 * BORDER
    h_c, w_c = (h_b // k) * k, (w_b // k) * k
    r0 = BORDER + (h_b - h_c) // 2
    c0 = BORDER + (w_b - w_c) // 2
    return r0, c0, h_c, w_c


def main():
    ap = argparse.ArgumentParser(description="NYU native-scale SPAD simulation")
    ap.add_argument("--frame", type=int, required=True,
                    help="NYU 帧索引 0..%d" % (N_FRAMES - 1))
    ap.add_argument("--bkg-lux", type=float, default=None,
                    help="背景光照 lux（SNR 旋钮；缺省用 config.yaml 的值）")
    ap.add_argument("--scale", type=float, default=0.1,
                    help="降采样比例（0.1 -> 46x62，1.0 -> 全分辨率 460x620）")
    ap.add_argument("--mat", default=MAT_PATH, help="nyu mat 路径")
    ap.add_argument("--save-clicks", action="store_true",
                    help="保存 clicks npy（体积大，默认不存）")
    ap.add_argument("--out-root", default=os.path.join(SPAD_DIR, "output"))
    a = ap.parse_args()
    assert 0 <= a.frame < N_FRAMES, "frame 超出范围"

    # ---- Step 1: 读取 NYU 帧（native 米制深度，无重映射）----
    print("[1] Loading NYU frame %d (native metric depth)" % a.frame)
    depth_raw, albedo_raw = load_nyu_frame(a.mat, a.frame)
    print("    raw shape: %s, depth[%.3f, %.3f] m, albedo mean=%.4f"
          % (depth_raw.shape, depth_raw.min(), depth_raw.max(),
             albedo_raw.mean()))

    # ---- Step 2: 裁掉边缘 10px + 降采样 ----
    k = max(1, int(round(1.0 / a.scale)))
    r0, c0, h_crop, w_crop = strip_border(*depth_raw.shape, k)
    depth_c = depth_raw[r0:r0 + h_crop, c0:c0 + w_crop]
    albedo_c = albedo_raw[r0:r0 + h_crop, c0:c0 + w_crop]
    h_tgt, w_tgt = h_crop // k, w_crop // k
    depth_m = cv2.resize(depth_c, (w_tgt, h_tgt), interpolation=cv2.INTER_AREA)
    albedo = cv2.resize(albedo_c, (w_tgt, h_tgt), interpolation=cv2.INTER_AREA)
    albedo = np.clip(albedo, 0.0, 1.0)
    print("[2] Strip border %dpx + center align: %s -> %s, downsample x1/%d "
          "-> %dx%d, depth[%.3f, %.3f] m, albedo mean=%.4f"
          % (BORDER, tuple(depth_raw.shape), (h_crop, w_crop), k, h_tgt,
             w_tgt, depth_m.min(), depth_m.max(), albedo.mean()))

    # ---- Step 3: 初始化模拟器（native 测距窗 + lux 覆盖）----
    print("[3] Initializing SPAD LiDAR simulator...")
    try:
        import cupy as cp
        GPU = True
    except Exception:
        import numpy as cp
        GPU = False

    config = OmegaConf.load(CONFIG_PATH)
    if a.bkg_lux is not None:
        config.bkg_lux = a.bkg_lux
    config.RX.sensor.img_res = [h_tgt, w_tgt]
    config.RX.sensor.depth_range = DEPTH_RANGE
    lidar = SPAD_LiDAR(config.RX.sensor, config.RX.camera,
                       config.TX.laser, config.jitter, config.bkg_lux)
    bin_cm = lidar.tdc_t_res * lidar.c_speed / 2 * 100
    print("    depth_range=%s  tdc bin=%.2f cm  bkg_lux=%g  GPU=%s"
          % (DEPTH_RANGE, bin_cm, config.bkg_lux, GPU))

    # ---- Step 4: 上 GPU ----
    print("[4] Preparing arrays...")
    if GPU:
        ref_in, dep_in = cp.asarray(albedo), cp.asarray(depth_m)
        print("    GPU mode: cupy %s" % cp.__version__)
    else:
        ref_in, dep_in = albedo, depth_m
        print("    CPU mode: numpy")

    # ---- Step 5: 模拟 ----
    print("[5] Running SPAD simulation (per-pixel albedo)...")
    clicks, sig_map, bkg_map = lidar.record_a_frame_clicks(ref_in, dep_in)
    print("    Recorded photons: signal mean=%.2f, bkg+dcr mean=%.2f "
          "(per pixel per frame)"
          % (float(cp.mean(sig_map)), float(cp.mean(bkg_map))))

    # ---- Step 6: 直方图 ----
    print("[6] Computing histogram...")
    freq = lidar.calc_freqency(clicks)
    freq_cpu = cp.asnumpy(freq).astype(np.float32)
    albedo_cpu = cp.asnumpy(ref_in) if GPU else albedo
    depth_cpu = cp.asnumpy(dep_in) if GPU else depth_m

    # ---- Step 7: 保存 ----
    lux_tag = "lux%g" % config.bkg_lux
    suffix = "%dx%d_nyu" % (h_tgt, w_tgt)
    out_dir = os.path.join(a.out_root, lux_tag, "f%04d" % a.frame)
    os.makedirs(out_dir, exist_ok=True)
    print("[7] Saving to %s/" % out_dir)
    np.save(os.path.join(out_dir, "histogram_%s.npy" % suffix), freq_cpu)
    np.save(os.path.join(out_dir, "depth_%s.npy" % suffix), depth_cpu)
    np.save(os.path.join(out_dir, "albedo_%s.npy" % suffix), albedo_cpu)
    if a.save_clicks:
        np.save(os.path.join(out_dir, "clicks_%s.npy" % suffix),
                cp.asnumpy(clicks))

    # ---- SNR 统计：mu_s / sigma_total（检测口径），dB=20log10 ----
    sig_cpu = cp.asnumpy(sig_map).astype(np.float64)
    bkg_cpu = cp.asnumpy(bkg_map).astype(np.float64)
    snr_lin = sig_cpu / np.sqrt(sig_cpu + bkg_cpu)
    snr_db = 20.0 * np.log10(np.maximum(snr_lin, 1e-12))
    np.save(os.path.join(out_dir, "snr_stats_%s.npy" % suffix),
            np.stack([snr_lin, snr_db], axis=-1).astype(np.float32))

    def _stat(v):
        return v.max(), v.min(), v.mean(), np.median(v)

    s_max, s_min, s_mean, s_med = _stat(snr_lin)
    d_max, d_min, d_mean, d_med = _stat(snr_db)
    summary = (
        "SNR statistics: signal / sqrt(signal+background+DCR) = mu_s/sigma"
        " (detection SNR, 20log10; recorded photons incl. dead-time)\n"
        "dataset: %dx%d  bkg_lux=%g  frame=%d\n"
        "signal photons: mean=%.2f  median=%.2f\n"
        "bkg+dcr photons: mean=%.2f  median=%.2f\n"
        "\n[linear]  max=%.4f  min=%.4f  mean=%.4f  median=%.4f\n"
        "[dB]      max=%.2f  min=%.2f  mean=%.2f  median=%.2f\n"
        % (h_tgt, w_tgt, config.bkg_lux, a.frame,
           sig_cpu.mean(), np.median(sig_cpu),
           bkg_cpu.mean(), np.median(bkg_cpu),
           s_max, s_min, s_mean, s_med, d_max, d_min, d_mean, d_med))
    with open(os.path.join(out_dir, "snr_summary_%s.txt" % suffix), "w") as f:
        f.write(summary)
    print("\n" + summary)
    OmegaConf.save(config, os.path.join(out_dir, "config_%s.yaml" % suffix))

    # ---- Step 8: 验证 ----
    print("[8] Validation (raw argmax)...")
    depth_est = cp.asnumpy(lidar.calc_depth(freq, algo="argmax"))
    mae = np.abs(depth_est - depth_m).mean()
    print("    Est depth: %.3f - %.3f m" % (depth_est.min(), depth_est.max()))
    print("    GT  depth: %.3f - %.3f m" % (depth_m.min(), depth_m.max()))
    print("    raw argmax MAE: %.4f m" % mae)
    print("    Done.")


if __name__ == "__main__":
    main()
