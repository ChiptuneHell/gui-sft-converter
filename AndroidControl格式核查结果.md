# AndroidControl 原始格式核查

本地第 0 分片大小为 2,492,987,829 字节，与此前查询的官方大小一致。本次未扫描整份 gzip 到末尾，尚不能据文件大小宣称整包完整性全部通过。

已读取前 50 条真实 TFRecord：330 张截图、280 个动作。记录的长度/payload CRC32C、PNG 校验、宽高元数据和 N+1/N 对应关系均通过。截图中 325 张为 1080×2400，5 张为 1440×3120。

动作分布：click 167、scroll 32、input_text 25、open_app 23、wait 19、navigate_back 13、long_press 1。该范围未出现 navigate_home；不代表全数据集不存在。具体字段和例子见 androidcontrol_format_audit.json。

实际 episode_id 为 int64 列表，goal 为单项 bytes，actions 为 JSON bytes 列表，screenshots 为 PNG bytes 列表，宽高为 int64 列表；step_instructions 与 accessibility_trees 存在，但不用于纯视觉任务输入。

scroll 仅含 direction，没有起终点和距离；wait 只有 action_type，没有时长。转换使用距离 0.4 和等待 1 秒，必须作为适配假设，尚未验证在线回放效果。input_text 不增加聚焦或 Enter，clear=false 是显式策略，追加/替换语义仍需回放核查。原数据没有显式 finish，不补标签或 reward。

转换器现在使用轻量 protobuf/TFRecord 依赖，无需 TensorFlow，读取时验证 CRC，限制单条记录大小，避免覆盖内容不同的已提取图片，并校验解码图片与源宽高一致。

本地还没有官方 splits.json，因此小样本仅标记 audit，不作为正式训练集。只验证小批转换，不做全量导出。
