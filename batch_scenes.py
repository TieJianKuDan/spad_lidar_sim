# 每场景一帧批量生成调度器：464 帧, lux50000, 2 workers 并发, 断点续跑
import subprocess, os, sys, time
import numpy as np

SPAD = '/root/lidar/spad_lidar_sim'
PY = '/root/miniconda3/bin/python'
frames = np.load(os.path.join(SPAD, 'scene_first_frames.npy')).tolist()
worker_id = int(sys.argv[1])
n_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
my_frames = frames[worker_id::n_workers]
os.makedirs(os.path.join(SPAD, 'output', 'lux50000'), exist_ok=True)

t0 = time.time()
done = skip = fail = 0
for i, f in enumerate(my_frames):
    out_dir = os.path.join(SPAD, 'output', 'lux50000', 'f%04d' % f)
    if os.path.exists(os.path.join(out_dir, 'histogram_46x62_nyu.npy')):
        skip += 1
        continue
    # 磁盘保护：少于 1GB 停
    st = os.statvfs(SPAD)
    if st.f_bavail * st.f_frsize < 1e9:
        print('LOW DISK, stop at frame %d' % f, flush=True)
        break
    r = subprocess.run([PY, os.path.join(SPAD, 'gen_hist_nyu.py'),
                        '--frame', str(f), '--bkg-lux', '50000'],
                       capture_output=True, text=True, cwd=SPAD)
    if r.returncode == 0 and os.path.exists(
            os.path.join(out_dir, 'histogram_46x62_nyu.npy')):
        done += 1
    else:
        fail += 1
        print('FAIL frame %d: %s' % (f, (r.stderr or '')[-300:]), flush=True)
    if (done + skip) % 20 == 0:
        el = time.time() - t0
        print('w%d progress: %d/%d done=%d skip=%d fail=%d  %.1fs/frame' %
              (worker_id, i + 1, len(my_frames), done, skip, fail,
               el / max(done, 1)), flush=True)
print('w%d FINISHED: done=%d skip=%d fail=%d total %.1f min' %
      (worker_id, done, skip, fail, (time.time() - t0) / 60), flush=True)
