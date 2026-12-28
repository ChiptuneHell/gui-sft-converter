# GUI-Odyssey 与 SolveBind 格式核查

基于本地新版完整 annotations（8,334 episode、127,893 步）。本次只进行全量标注调查与动作校验，不生成全量 SFT。机器可读统计见 guiodyssey_format_audit.json。

## 真实字段与统计

| 原动作 | 步数 | SolveBind |
|---|---:|---|
| CLICK | 93,141 | click 或 key |
| TEXT | 13,236 | type |
| SCROLL | 12,690 | drag + path |
| LONG_PRESS | 492 | long_press |
| COMPLETE | 7,862 | finish complete |
| INCOMPLETE | 472 | 默认过滤；显式启用后映射 infeasible |

CLICK 的 info：82,700 条为坐标列表，9,725 条 KEY_HOME，432 条 KEY_BACK，284 条 KEY_APPSELECT。标注中的输入动作实际为 TEXT，没有发现 TYPE。episode 的 step_length 均与步骤数一致。全部轨迹以 COMPLETE/INCOMPLETE 结束。

7 种 device_info 宽高组合包括横屏平板与折叠屏：(1440,3120)、(2560,1600)、(2208,1840)、(1080,2400)、(1344,2992)、(720,1280)、(1840,2208)。不要假定统一手机长宽比；转换以真实 PNG 尺寸为准。

## 差异与实现决策

1. 原始 click/long_press 包含 touch/lift 两点，2,211 步两点不同。采用 touch 点监督点击，不把微小位移自动解释成滑动；原始点完整保存，样本 assumptions 标记这一损失。
2. SCROLL 的 ps 是 Python 字面量字符串路径，长度 2–775 点。全部路径均在 0–1000，且与 info 起终点一致。通过 ast.literal_eval 安全解析，保留最多 20 个中间点，超长路径均匀采样。框架 executor 将 path 解释为中间点，另加起终点，因此不能把两个端点重复当作 path 的必要部分。
3. 没有时间戳监督：drag/long_press 使用执行器默认 800 ms，明确记录假设。路径采样保留大致形状，不保证执行时序或速度一致。
4. 4 条 TEXT 的 info 为空，违反框架非空 type 约束：0037078441029088/11、3422037695396227/17、4845872883561817/20、5770868051007464/9。当前拒绝整个 episode，不凭空将其解释为 clear/no-op。可用性统计需在任务完成筛选后再计算。
5. INCOMPLETE 是人类终止判断，未必等于模型已经尝试足够方法后证明 infeasible，故默认排除。COMPLETE 也只作为 human_complete，不生成 verifier reward。
6. 完成步骤的 ps、intention 不自动变成 finish.answer。问答任务是否有可靠最终答案需单独调查；本版只保留可证实的结束标签。
7. thought 保持空；description、intention、context、low_level_instruction 仅保留在 provenance，不拼入模型输入，避免把未来信息或额外标注当成在线可见观察。
8. 历史截图按框架逻辑选择最近 8 步内的不同路径，排除当前图片；历史动作只取当前步之前，不填造执行成功或 Last result。
9. 复用 build_system_prompt、render_prompt、canonical_response、ActionSpace。外部样本使用 Android 通用动作列表，因此与禁用某些动作的具体 benchmark 提示可能不同；训练后评测必须匹配 coordinate_space、history_images、history_limit 及可用动作。

全量标注校验：127,893 步中，除上述 4 条空输入外，其余动作通过规范映射和 ActionSpace。该结论不覆盖全量 PNG 解码、语义正确性或真实执行成功。

## AndroidControl 的证据边界

当前仍在下载，不读取正在写入的分片。本地尚未完成原始 TFRecord 解码验证。官方说明支持 N+1 截图/N 动作、goal、截图宽高、step_instructions、accessibility_trees 与 JSON actions；当前转换器 TFRecord 路径仍属于待真实数据验证的实现。

与 SolveBind 的主要差异是：input_text 不提交/不自动聚焦，clear 语义尚需确认；scroll 只有方向，本版距离 0.4 是适配假设，源方向仍需核查；没有显式 finish，不补终止；不使用逐步指令替代整体 goal。两边共用样本结构不代表这些执行语义已经得到证明。

## 后续小样本验收

- GUI-Odyssey：对 7 种尺寸、long_press、复杂路径、输入、系统键及问答终止各挑样本，画出坐标/路径做视觉检查。
- AndroidControl：下载完成后先核实实际 feature 类型、action 参数、截图尺寸，再验证原始 TFRecord→JSONL；不要以合成 JSON 测试替代原始解析验收。
- 不需要全量导出才能完成上述工作；也不以 schema 校验通过宣称动作可无损回放。
