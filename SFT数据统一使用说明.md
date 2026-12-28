# AndroidControl + 新版 GUI-Odyssey 统一转换

入口：`python -m solvebind.import_sft --help`。

输出 JSONL 与 SolveBind `export sft --profile train` 使用相同的 system prompt、用户 prompt 渲染器和动作 JSON 协议。每行一个动作监督样本；默认 norm1000、最近 8 个动作、1 张历史截图，无 UI 树、Memory、State、前台 App 或伪造执行反馈。

这是一版转换工具，不代表已经完成全量数据准备或训练。转换过程中会读取实际图片验证文件与尺寸；未知/非法动作或缺图会拒绝整个 episode，避免悄悄删步拼接轨迹。输出同名 `.report.json` 记录数量及拒绝原因。有拒绝或没有输出样本时，退出码为 1；已输出的数据仍保留供检查，不应未经审查当作最终训练集。

## 1. GUI-Odyssey

使用官方推荐新版：https://huggingface.co/datasets/hflqf88888/GUIOdyssey

需要本地准备：

```text
GUIOdyssey/
  annotations/*.json
  screenshots/*.png
  splits/random_split.json
```

官方截图使用分卷 ZIP，需要先完整下载并按官方说明解压。不要指向 screenshots 压缩包或 all_annot.json 索引；输入指向 annotations 目录。

```powershell
python -m solvebind.import_sft guiodyssey D:/data/GUIOdyssey/annotations -o data/guiodyssey_train.jsonl --image-root D:/data/GUIOdyssey/screenshots --split train --split-file D:/data/GUIOdyssey/splits/random_split.json --version hflqf88888-2025-07-31 --limit 20
```

`--limit` 限制选中的 episode 数，不是样本行数；小样本检查后移除此参数。官方 split 文件中带 `.json` 的 episode ID 会去掉后缀匹配。`--split` 单独使用仅标注来源，不自动切分；正式训练请提供 `--split-file` 或 `--episode-ids`。

动作规则：CLICK/LONG_PRESS→click/long_press；TEXT/TYPE→type；KEY_HOME/BACK/APPSELECT→key；SCROLL→drag 起终点；COMPLETE→finish(complete)。默认过滤未以 COMPLETE 结束的轨迹。若显式 `--include-incomplete`，INCOMPLETE 映射到 finish(infeasible)，保留原标签与原因供审查。

SCROLL 从 ps 安全解析完整路径，核对端点后保留最多 20 个中间点；超长路径均匀采样，原始路径保留在 provenance.raw_action。手势时长与长按时长使用执行器默认值。不要把这版转换称为无损复现。输入默认 clear=false、enter=false，原始输入替换语义仍需结合数据执行过程核查；`--input-clear true` 可显式改为清空后输入，并在报告中记录。当前不把 intention/context/低层指令纳入输入或 thought，避免引入未经审查的额外信息。

## 2. AndroidControl

官方格式与下载：https://github.com/google-research/google-research/tree/master/android_control

原始 GZIP TFRecord 使用轻量 tfrecord + google-crc32c 依赖，不需要 TensorFlow：

```powershell
python -m pip install -e ".[androidcontrol]"
python -m solvebind.import_sft androidcontrol D:/data/android_control/android_control-00000-of-00020 -o data/androidcontrol_train.jsonl --image-root D:/data/android_control --split train --episode-ids D:/data/android_control/train_ids.json --version google-original --limit 20
```

上面的分片名仅为路径示例，请替换为实际文件名。AndroidControl 显式传入的非 JSON/JSONL 文件按 TFRecord 读取，支持无扩展名分片。目录模式搜索 `*.tfrecord*` 和 `android_control-*`。

`train_ids.json` 为官方训练划分的 episode ID 列表；若下载的官方划分是 `{train: [...], test: [...]}`，直接使用 `--split-file`。不要自行逐行随机划分。`--version` 建议使用实际下载版本或修订号，示例标签不构成版本校验。

读取时校验 TFRecord 长度和 payload 的 CRC32C，检查截断，并验证元数据宽高与 PNG 一致。TFRecord 读出 PNG 到输出旁的 assets/androidcontrol/<episode_id>/，输出图片路径为绝对路径。清理或移动图片会使 JSONL 引用失效；迁移训练机器时需要保留图片并重映射路径。

也支持已解码 episode JSON/JSONL，结构如下：

```json
{"episode_id":"123","goal":"Open settings","screenshots":["before.png","after.png"],"actions":[{"action_type":"click","x":100,"y":200}]}
```

要求 N 个动作配 N+1 张截图，动作 t 配截图 t。整体指令使用 goal，不使用 step_instructions。AndroidControl 官方未提供显式 finish 动作，因此不追加结束标签；episode_success、episode_reward 为 null，episode_status 为 unknown。

input_text→type(clear=false,enter=false)，不自动增加点击；open_app 改 app_name→name；navigate_home/back→key；scroll 暂保留源 direction，距离设为框架默认 0.4；缺少等待时间时设 1 秒。滚动方向和输入语义仍需在真实数据/执行器上验证，这些假设记录于 provenance。

## 3. 输出与验证

兼容字段：id、benchmark、task_type、task_id、step、messages、images、grounding、coordinate_space、episode_success、episode_reward、episode_status。额外 provenance 记录 source/version/split、原动作、终止标注和适配假设。

GUI-Odyssey 的 episode_success 表示人类 COMPLETE/INCOMPLETE 标签，episode_status 明确标为 human_complete/human_incomplete；reward 始终为 null，不等同于 SolveBind verifier 的评分。训练器应只取 messages/images，不把原动作等元数据拼入输入。

输出默认禁止覆盖。一个 episode 中的动作全部转换且通过 ActionSpace 校验后才写入。拆分、动作映射或图片验证失败写入报告；输入文件解析、TFRecord 依赖等全局错误会直接终止命令，此时输出保留为 .partial，未完成文件不会以最终 JSONL 名称出现。

验证命令：

```powershell
python -m unittest discover -s tests -v
```

已覆盖：坐标缩放、输入不清空/不提交、滑动起终点保留、历史不含当前动作、未知奖励、完成/未完成筛选、非法坐标与官方划分白名单。正式训练前还需要真实截图视觉叠加检查、全量动作统计、训练器载入测试和关键动作执行验证。
