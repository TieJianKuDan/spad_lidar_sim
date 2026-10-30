# lux10000 全场景批量生成：2 workers, 每 worker 绑一张 GPU (CUDA_VISIBLE_DEVICES 由启动命令注入)
import subprocess, os, sys, time
import numpy as np

SPAD = '/root/lidar/spad_lidar_sim'
PY = '/root/miniconda3/bin/python'
wid = int(sys.argv[1]); nw = 2
frames = np.load(os.path.join(SPAD, 'scene_first_frames.npy')).tolist()
my = frames[wid::nw]
outdir = os.path.join(SPAD, 'output', 'lux10000')
os.makedirs(outdir, exist_ok=True)
t0 = time.time(); done = skip = fail = 0
for i, f in enumerate(my):
    out_dir = os.path.join(outdir, 'f%04d' % f)
    if os.path.exists(os.path.join(out_dir, 'histogram_46x62_nyu.npy')):
        skip += 1; continue
    st = os.statvfs(SPAD)
    if st.f_bavail * st.f_frsize < 1e9:
        print('LOW DISK, stop at frame %d' % f, flush=True); break
    r = subprocess.run([PY, os.path.join(SPAD, 'gen_hist_nyu.py'),
                        '--frame', str(f), '--bkg-lux', '10000'],
                       capture_output=True, text=True, cwd=SPAD)
    if r.returncode == 0 and os.path.exists(os.path.join(out_dir, 'histogram_46x62_nyu.npy')):
        done += 1
    else:
        fail += 1
        print('FAIL frame %d: %s' % (f, (r.stderr or '')[-300:]), flush=True)
    if (done + skip) % 20 == 0:
        print('w%d: %d/%d done=%d skip=%d fail=%d  %.1fs/frame' %
              (wid, i + 1, len(my), done, skip, fail, (time.time()-t0)/max(done,1)), flush=True)
print('w%d FINISHED: done=%d skip=%d fail=%d total %.1f min' %
      (wid, done, skip, fail, (time.time()-t0)/60), flush=True)
