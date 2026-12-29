# DCP：检查点

每条检查点七段。事实编号指向 `01-facts.md`。

## G1 结果等价

**一句话**：同一模型、同一批 1/2/3/4/5/7/8/9/63/64/65/127/128/129/500/1000 token 请求下，DCP1/DCP2、DCP1 图对 DCP2 关图、DCP2 默认对关闭 Q 复制这三组对照的逐 token logprob 最大差小于 1e-3、文本相同；否则 DCP 改变了计算结果，回答错但不报错。

**测什么**

配置 A：`--tp-size 2 --dcp-size 1`；B：`--tp-size 2 --dcp-size 2`；C：B 加 `--disable-decode-cuda-graph`；D：B 加 `--no-dcp-replicate-q-proj`。

1. A-B：`dcp=1` 对 `dcp=2`，边界长度下的 logprob 和文本。
2. A-C：A 的 DCP1 图对 C 的 DCP2 关 decode 图。
3. B-D：B 的 DCP2 默认对 D 的 DCP2 关闭 Q 复制。
4. 两个模型结构：dense MLA 和 DSA。

**为什么观测**

DCP 的契约是输出不变（F5.1–F5.3）。logprob 是连续量，任何算错都会体现；文本是离散结果，只有差异大到翻转选择时才不同。容差 1e-3 取自现有 PD parity 用例（F9.11）。

**可观测指标**

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 每个生成 token 的 logprob | 三组对照的最大差小于 1e-3 | 响应里的 token logprobs（请求带 `logprobs`） |
| 生成文本 | 相同（附加断言） | 响应 |
| 启动日志 | 有 `DCP enabled, dcp_size=` | 服务端日志（F2.1） |
| `/server_info` 的 `max_total_num_tokens` | 等于每卡行数 × c | HTTP（F3.6, F9.2） |

**测试方法**：裁层模型。

**覆盖范围**：dense MLA 和 DSA；DCP2 对 DCP1；DCP2 关 decode 图；DCP2 关闭 Q 复制；边界长度。A-C 是跨配置对照，不单独隔离图与逐算子执行。

**无法覆盖**：无。

## G2 投机解码

**一句话**：DCP 与投机解码同开时，输出与关闭投机解码时一致（temperature=0 时文本相同，logprob 差小于 1e-3）；至少一个请求的 `spec_accept_length` 大于 1；否则验证步骤用错长度或掩码，会接受错误的候选，回答错但不报错。

**测什么**

1. 验证步骤每张卡只读自己那份 KV，按全局长度算因果（F7.1）。
2. 草稿 KV 不分片（F7.1）。
3. 选出的 token 与不开投机时相同。

**为什么观测**

验证步骤用错长度或掩码，会接受错误的候选。草稿 KV 被错误分片，草稿模型看到的历史就不完整。两种情况服务都不报错。

**可观测指标**

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 生成文本和 logprob | 与关闭投机解码时一致，logprob 差小于 1e-3 | 响应 |
| `spec_accept_length` | 至少一个请求大于 1 | 响应 `meta_info`（F7.2） |

**测试方法**：裁层模型（带草稿）。

**覆盖范围**：验证步骤的分片计算、MTP 掩码、草稿 KV 的布局。

**无法覆盖**：无。

## G3 DP attention

**一句话**：DCP 与 DP attention 同开、并发大于 1 时，logprob 与关闭 DP attention 时相差小于 1e-3；否则一个副本会读到另一个副本的 KV，回答错但不报错。

**测什么**

1. 每个 DCP 组完整落在单个 attention-TP 组内（F1.3）。
2. 多副本并发下，各副本的分片互不干扰。

**为什么观测**

跨副本的 DCP 组会把不同请求批次的 KV 混在一起。并发为 1 时只有一个副本在跑，这类错误不会暴露。

**可观测指标**

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| logprob | 与关闭 DP attention 时相差小于 1e-3 | 响应 |
| X 的 `/server_info` `attn_dp_size` | 等于 2 | HTTP |
| X、Y 的 `/server_info` `dcp_size` | 都等于 2 | HTTP |

**测试方法**：裁层模型。

**覆盖范围**：多副本并发下的分片和合并。

**无法覆盖**：无。多节点大规模拓扑需要多节点机器，写进前置条件。

## G4 KV CPU 拷贝

**一句话**：DCP KV 池中，本 rank 负责的行用 `get_cpu_copy` 读到 CPU 后与期望行逐元素相同；覆盖原位置后再次读回不再是原内容；用 `load_cpu_copy` 写回后再读回，与最初读出的内容逐元素相同；否则会读回或写回别的 rank 的行，池内容错但不报错。

**测什么**

1. 每个 rank 对同一批位置调用 `get_cpu_copy`，读回的是本 rank 负责的行。
2. 覆盖设备池里的原位置后再次读回，结果不再是第一次读出的内容。
3. 用 `load_cpu_copy` 写回后再读回，和第一次读出的内容逐元素相同。
4. 两层 MLA KV 池、BF16 随机 KV，rank 0 和 rank 1 各跑一次。

**为什么观测**

拷贝或写回时取到别的 rank 的行，会读到别人的 KV。逐元素比较没有算术，差异只能来自拷贝、写回或行号换算本身（F3.5）。

**可观测指标**

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 第一次读回的 CPU 内容 | 等于本 rank 负责位置的行 | 进程内 `get_cpu_copy`（F3.5） |
| 覆盖后再次读回 | 不再等于第一次读出的内容 | 进程内 `get_cpu_copy` |
| 写回后再读回 | 与第一次读出的内容逐元素相同 | 进程内 `load_cpu_copy` 后再 `get_cpu_copy` |

**测试方法**：NPU 串联。

**覆盖范围**：真实的 `MLATokenToKVPool`、`get_cpu_copy`、`load_cpu_copy`；DCP2、rank 0/1、两层 BF16 KV。

**无法覆盖**：无。

## G6 PD 分离

**一句话**：prefill 实例不开 DCP、decode 实例开 DCP，经 Mooncake 传输并由 sglang router 转发时，decode 侧 `dcp_size=2` 且 prefill/decode 角色分别为 prefill 和 decode；重复两次发送同一批请求的输出文本一致（temperature=0）；prefill 日志显示实际处理了全部请求的预填充；否则 PD 链路没有经过预期的 prefill、decode 或 DCP，结果不可重复。

**测什么**

1. 起 prefill（`--tp-size 2 --dcp-size 1`）和 decode（`--tp-size 2 --dcp-size 2`）实例，decode 的 DCP 激活。
2. prefill 与 decode 的 `/server_info` 角色分别为 `prefill` 和 `decode`。
3. 经 Mooncake 传输和 sglang router 连续两轮发送同一批 4 条 64 token 请求，逐条比较输出文本。
4. prefill 日志里 `#new-token: 64,` 至少出现 8 次，确认预填充实际经过 prefill。

**为什么观测**

PD 分离下只要任一环节没实际走到（router 绕过 prefill、decode 侧 DCP 没开、KV 传输走错），结果就不再可重复或不再经过预期路径；服务本身不会报错。

**可观测指标**

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| decode 的 `dcp_size` | 2 | `/server_info` |
| prefill/decode 的 `disaggregation_mode` | `prefill`、`decode` | `/server_info` |
| 两轮相同请求的输出文本 | 逐条相同 | 响应 |
| prefill 日志的 `#new-token: 64,` 次数 | 至少 8 | 服务端日志 |

**测试方法**：裁层模型。

**覆盖范围**：PD 分离、Mooncake 传输、sglang_router、decode DCP2、重复请求。

**无法覆盖**：无。跨节点传输需要多节点机器，写进前置条件。

## G7 Kimi-K3.1

**一句话**：Kimi-K3.1 开启 DCP（索引按位置分片）时，logprob 与 `dcp=1` 相差小于 1e-3；否则索引合并选错位置，会漏看或多看历史，回答错但不报错。

**测什么**

1. 小模型 config 的架构为 `KimiK31ForConditionalGeneration` 且含 `index_topk`，满足索引分片开启条件。
2. 各 rank 的本卡前 k 名只含自己负责的位置（F7.11）。
3. 合并后的全局前 k 名与单卡全量 top-k 一致。

**为什么观测**

分片索引的合并是先局部、再全局的两步选择。顺序或并列规则不一致，全局 top-k 就和单卡算出来的不一样。

**可观测指标**

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| Kimi-K3.1 的模型 config | 架构为 `KimiK31ForConditionalGeneration` 且含 `index_topk` | `config.json` |
| logprob | 与 `dcp=1` 相差小于 1e-3 | 响应 |

**测试方法**：裁层模型（Kimi-K3.1 结构）。

**覆盖范围**：Kimi-K3.1 索引分片的开启条件、dcp=1 对 dcp=2 的端到端输出。

**无法覆盖**：无。

## G8 extend 两条路径

**一句话**：单体服务加 DCP 时，同一请求分别走 KV 收集路径和 query 路径，两端的输出文本相同、logprob 相差小于 1e-3；路径选择由环境变量和模型字节规则确定；否则同一请求会因前缀长度不同得到不同回答。

**测什么**

1. E 设 `SGLANG_NPU_DCP_EXTEND_QUERY_GATHER_MAX_TOKENS=0`，按规则走 KV 收集路径。
2. F 设 `1073741824`，1000 token 前缀加 4 个新 token，按模型头数、KV 维度和字节规则走 query 路径。
3. 两条路径的输出文本和 logprob 对照。

**为什么观测**

路径选错不会报错，只会变慢或临时缓冲不够。两条路径的结果必须相同。

**可观测指标**

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| E、F 的路径选择条件 | E 的 `MAX_TOKENS=0`；F 的字节规则判定为 query | 环境变量、模型 config |
| 输出文本 | 两次相同 | 响应 |
| logprob | 两次相差小于 1e-3 | 响应 |

**测试方法**：裁层模型（DSA 结构，bf16 KV）。

**覆盖范围**：DSA 小模型、DCP2、KV 收集与 query 两条路径、前缀 1000 加 4 个新 token。

**无法覆盖**：无。

## G10 回收

**一句话**：请求被回收后重算时，输出文本与单独发送时相同（temperature=0）；至少一个请求的 `num_retractions` 大于 0；否则重算走错路径，回答错但不报错。

**测什么**

1. 用例设置 `SGLANG_TEST_RETRACT=1`、`SGLANG_TEST_RETRACT_INTERVAL=50`，使回收发生。
2. 重算后的输出与单独发送时一致。

**为什么观测**

被回收的请求重算时走 DCP 下的 extend 路径。没有回收发生的话，测试是空的。

**可观测指标**

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| `num_retractions` | 至少一个请求大于 0 | 响应（F8.3） |
| 输出文本 | 与单独发送时相同 | 响应 |

**测试方法**：裁层模型。

**覆盖范围**：回收后的 extend 重算和后续 decode。

**无法覆盖**：无。

## 定位工具

守门失败时再跑，不作为用例。

- L1 归属：读 KV 池，位置 p 的 KV 在 rank `p % c` 的第 `p // c` 行，内容与 `dcp=1` 时相同（F3.1–F3.5）。
- L2 页表：读后端的 `dcp_block_tables` 和 `dcp_seq_lens`，只含本卡负责的位置，顺序与位置序号一致（F4.2, F4.3）。
- L3 参数链路：`dcp_size`、页大小从 ServerArgs 传到规划器和元数据（F1.1, F3.6, F4.1）。
