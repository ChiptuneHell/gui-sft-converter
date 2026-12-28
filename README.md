# GUI SFT Converter

将 AndroidControl 和新版 GUI-Odyssey 转换为 SolveBind 纯视觉 SFT JSONL。
仓库包含转换器及其依赖的 SolveBind Python 模块，避免导入时依赖另一份本地仓库。未包含任何数据集图片、分片或密钥。

## 数据集

- AndroidControl 官方说明：https://github.com/google-research/google-research/tree/master/android_control
- AndroidControl 下载：https://console.cloud.google.com/storage/browser/gresearch/android_control
- 新版 GUI-Odyssey：https://huggingface.co/datasets/hflqf88888/GUIOdyssey
- GUI-Odyssey 官方代码：https://github.com/OpenGVLab/GUI-Odyssey

数据集请按各自发布方的许可和官方划分使用。

## 安装

```bash
python -m pip install -e ".[androidcontrol]"
```

Python >=3.10。AndroidControl 使用轻量 TFRecord/Protobuf 和 CRC32C 读取，不需要 TensorFlow。

## GUI-Odyssey

下载 annotations、splits 和 screenshots 分卷，完整解压后将 PNG 放入 images 目录。建议先少量验证：

```bash
python -m solvebind.import_sft guiodyssey /data/GUIOdyssey/annotations -o outputs/odyssey_sample.jsonl --image-root /data/GUIOdyssey/images --split train --split-file /data/GUIOdyssey/splits/random_split.json --version hflqf88888-2025-07-31 --limit 20
```

默认只保留 COMPLETE 轨迹；TEXT 转 type，系统键转 key，SCROLL 转 drag 并保留最多20个路径中间点。空输入等非法动作拒绝整条轨迹。原路径和适配假设保存在 provenance。

## AndroidControl

从官方 GCS 下载原始分片及 splits.json，先用一个分片：

```bash
python -m solvebind.import_sft androidcontrol /data/AndroidControl/android_control-00000-of-00020 -o outputs/android_sample.jsonl --image-root /data/AndroidControl --split train --split-file /data/AndroidControl/splits.json --version google-original --limit 20
```

若官方划分文件结构与工具要求的 `{train: [episode_id, ...]}` 不同，请先提取对应 ID 列表，通过 `--episode-ids train_ids.json` 传入。仅指定 `--split` 不会执行筛选。

N个动作对应N+1张截图，使用动作前截图；不补造 finish、成功或奖励。图片提取到输出旁 assets/，JSONL使用绝对路径，迁移机器时需同步图片并重映射路径。

## 输出与限制

每行 messages、images、任务与来源元数据；共用 SolveBind train prompt，默认 norm1000、最近8个动作、1张历史截图。`--coordinate-space pixel` 可使用像素坐标。

输入默认 clear=false/enter=false。AndroidControl滚动距离0.4、等待1秒以及长按/拖动时长均有适配假设；通过格式校验不代表可无损执行。GUI-Odyssey人类完成标签不等于环境验证奖励。

输出禁止覆盖；全局错误保留 .partial，报告写入 .report.json。建议先检查报告和可视化坐标，不需要全量转换。

```bash
python -m solvebind.import_sft --help
python -m unittest discover -s tests -v
```

更多字段调查和用法见本仓库的 SFT数据统一使用说明.md、AndroidControl格式核查结果.md 和 GUIOdyssey格式核查结果.md。
