# 数据生成

压缩直方图保存为 `histogram_<尺寸>_<数据集>.npz`，使用 `np.load(path)["hist"]` 读取。按实际最大 bin 计数选择 `uint8` 或 `uint16`。

生成的 `photon_counts_<尺寸>_<数据集>.npy` 形状为 `(H, W, 2)`，最后一维依次为信号光子数量和噪声光子数量（含暗计数）。`slow`、`fast` 保存期望数量，`np` 保存采样后归属的事件数量，均为每像素每帧的统计。`all` 模型目前不提供信号和噪声分项。

`snr_summary_<尺寸>_<数据集>.txt` 汇总光子数量和逐像素 SNR 的线性值、dB 值统计。逐像素 SNR 可由 `photon_counts` 重新计算。

编辑 `generation/configs/generate.yaml`，然后在项目根目录运行。当前支持 NYU Depth V2。

```powershell
python generate.py --config generation/configs/generate.yaml
```

默认输出到 `output/<dataset>/<model>/s<scale>/lux<lux>/f<frame>/`。`histogram` 保存直方图，`clicks` 保存模型原始点击表示，`both` 同时保存两者。`slow` 和 `fast` 的点击数组保存每个脉冲的首事件索引，`np` 和 `all` 保存按位打包的多事件流。现有 `all` 模型要求 CUDA 和 1024 个 TDC bin，且保留其原有物理实现。

## 新增数据集

在 `generation/datasets/` 下新增 `<名称>.py`，并将 `dataset.name` 设为该名称。适配器需提供以下接口。

```python
DEFAULT_SOURCE = "dataset/example"  # 相对项目根目录，或绝对路径
DEPTH_RANGE = (0.0, 30.0)          # 模拟测距范围，单位米

def load_frame(source, frame, scale, options):
    # source 为 pathlib.Path，options 来自 dataset.options
    # 返回同尺寸二维数组 depth_m、albedo，反照率范围为 0 到 1
    return depth_m, albedo
```

若数据来自多个文件，可额外实现 `source_signature(source, options)`，返回可 JSON 序列化的文件信息，用于检测输入变化。默认仅记录源路径及其文件状态。使用 `dataset.source` 覆盖默认路径，`dataset.options` 传入数据集专用参数。

接入 RGB 视频适配器后，将 `dataset.name` 设为 `rgb_video`。视频解码、同步、深度单位转换和缩放由适配器负责。

将 `frames.mode` 设为 `single` 或 `batch`。单帧使用 `frames.index`，批量使用 `frames.indices_file`。所有相对路径以项目根目录为基准。`output.resume` 控制续跑，单帧覆盖需设置 `output.resume: false` 和 `output.overwrite: true`。指定 `simulation.seed` 后，批量任务使用种子加帧号，按 2³² 取模。

多 GPU 可启动多个进程，各自设置 `CUDA_VISIBLE_DEVICES` 并使用各自的任务 YAML。将 `batch.num_workers` 设为进程数，`batch.worker_id` 分别设为 0、1 等。工作进程按帧列表交错分配任务。也可在 Python 中调用 `generate.main(配置文件路径)` 加载其他 YAML。

原 NYU 和批处理脚本已由 `generate.py` 替代。旧输出文件不会自动迁移或识别为已完成任务。

运行测试使用 `python -m unittest discover -s tests -v`。
