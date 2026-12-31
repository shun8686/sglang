# PCP：检查点

> 范围：NPU（Ascend）上的 prefill context parallelism（`--enable-prefill-cp`）；单体服务和 PD 分离的 prefill 实例；四类模型路径（DSA 类、DeepSeek V4 系列、CP-TP 组共享模型、GQA 类）。
> 代码版本：提交 `9a3e407e21`。
> 每条检查点七段：一句话、测什么、为什么观测、可观测指标、测试方法、覆盖范围、无法覆盖。汇总表和前置条件见 `summary.md`。

## 术语

| 词 | 含义 |
|---|---|
| PCP | prefill context parallelism，prefill 阶段的上下文并行；命令行开关是 `--enable-prefill-cp` |
| 策略 | `ContextParallelStrategy` 的实例，按 `--cp-strategy` 选 `zigzag` 或 `interleave` |
| C | CP 的卡数，即 `attn_cp_size` |
| rank r | CP 组内的序号，从 0 开始 |
| `zigzag` | 一种分配方式：把新增 token 切成 2C 个连续块，rank r 拿第 r 块和第 2C-1-r 块 |
| `interleave` | 一种分配方式：按扁平 token 序号对 C 取模，rank r 拿序号为 r、r+C、r+2C… 的 token |
| 新增 token | 一次 prefill 里要计算的 token（extend），不含已缓存的前缀 |
| 前缀 | 之前已经算过、KV 还在缓存里的 token |
| 行 | KV 池里的物理行，一行存一个 token 的 KV |
| 填充 | 把各 rank 的行数补到相同，补出来的行不存真实 token |
| 收集 | all-gather：把各 rank 的张量拼成完整顺序 |
| DSA | DeepSeek Sparse Attention，带 indexer 的稀疏注意力；DeepSeek V3.2、GLM DSA 属于这一类 |
| indexer | DSA 类模型里给每个 query 选 top-k 位置的模块 |
| MLA | Multi-head Latent Attention，DeepSeek 系列用的压缩 KV 注意力 |
| GQA | Grouped-Query Attention，普通的多头注意力，KV 头数少于 query 头数 |
| FIA | Ascend 上的融合注意力算子；NPU 的 GQA 类 PCP 注意力走这条路径 |
| CP-TP 组共享 | CP 组就是 TP 组的部署方式，隐状态按 CP 切分，MoE 和线性注意力保持 TP |
| LayerSplit | DSA cache layer split，把 KV 和 indexer 缓存按层分给各 CP rank |
| KPool | indexer 缓存按 `dsa_index_kpool` 个 token 合成一行的配置 |
| HiCache | 分层缓存：设备池、主机池、外部存储三级 |
| PD 分离 | prefill 实例和 decode 实例分开部署 |

## 1 DSA 类 interleave 结果等价

**一句话**：在 NPU 2 卡、裁层的 DSA 类模型、`--tp-size 2 --attn-cp-size 2 --enable-prefill-cp --cp-strategy interleave` 下，对同一批请求（新增 token 数覆盖 1、C-1、C、C+1、2C、跨页），prefill 的逐 token logprob 与 `--attn-cp-size 1` 的基线最大差小于 1e-3；否则 PCP 改了计算结果，回答错但不报错。

**测什么**：interleave 的取模切分、indexer、稀疏注意力、KV 和 index-K 收集、层边界的收集与取回，合起来是否等于不分片的计算。

**为什么观测**：这条路径每个 rank 只算一部分 query，KV 收集成全序列，填充行也进注意力；行序、长度、页表任一处错位，结果会静默偏离。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| 收集调用次数 | 每层每次 prefill 不少于 1 次 | `python/sglang/srt/layers/cp/interleave.py:312` |
| `/server_info` 的 `attn_cp_size`、`cp_strategy` | 2、`interleave` | `python/sglang/srt/entrypoints/server_utils.py:216` |
| 全部请求完成、服务未退出 | 是 | `服务进程返回码` |

**测试方法**：裁层模型

**覆盖范围**：DSA 基类路径（非 KPool、非量化 indexer、bf16 KV）；单请求和多请求批；有无前缀。

**无法覆盖**：整网精度（兜底）

## 2 GQA 类 zigzag 结果等价

**一句话**：在 NPU 2 卡、裁层的 GQA 类模型、`ASCEND_USE_FIA=1`、`--tp-size 2 --attn-cp-size 2 --enable-prefill-cp --cp-strategy zigzag` 下，对新增 token 数不少于 2C 的请求，prefill 的逐 token logprob 与 `--attn-cp-size 1` 的基线最大差小于 1e-3；否则 zigzag 的两块切分或 FIA 的两段调用算错，回答错但不报错。

**测什么**：`zigzag` 的 2C 块切分、KV 收集后写池、FIA 的前段和后段两次调用。

**为什么观测**：每个 rank 拿靠前一块和靠后一块，两段的 query 长度和 KV 长度不同；块大小、累计长度或页表错一处，注意力就看不到该看的前文。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| FIA 调用次数 | 每次 prefill 2 次（前段、后段各一次） | `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py:3130` |
| KV 写池次数 | 每层 1 次，行数是全序列 | `python/sglang/srt/layers/cp/zigzag.py:503` |
| 不带 `ASCEND_USE_FIA=1` 时启动 | 抛 `NotImplementedError`，文本 `CP attention for non-FIA path on Ascend is not yet implemented.` | `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py:3137` |

**测试方法**：裁层模型

**覆盖范围**：GQA 类（非 MLA）模型；单请求和多请求批；有无前缀。

**无法覆盖**：整网精度（兜底）

## 3 DeepSeek V4 interleave 结果等价

**一句话**：在 NPU 2 卡、裁层的 DeepSeek V4 模型、`--tp-size 2 --attn-cp-size 2 --enable-prefill-cp --cp-strategy interleave` 下，prefill 的逐 token logprob 与 `--attn-cp-size 1` 的基线最大差小于 1e-3；否则 V4 的本地元数据或 KV 收集算错，回答错但不报错。

**测什么**：`prepare_dsv4_cp_metadata` 的本地行元数据、SWA KV 收集后写缓存、compressor 在全量元数据下跑、indexer 用本地元数据跑。

**为什么观测**：V4 的 compressor 要看全序列，indexer 和注意力只看本 rank 的 query；两套元数据混用会让压缩块或 top-k 错位。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| `forward_metadata.dsv4_cp_full_fields` | CP prefill 走过 `prepare_dsv4_cp_metadata` 后非 None | `python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:3852` |
| KV 收集调用 | 每层 1 次 | `python/sglang/srt/models/deepseek_v4.py:2633` |
| 全部请求完成、服务未退出 | 是 | `服务进程返回码` |

**测试方法**：裁层模型

**覆盖范围**：DeepSeek V4 的 interleave 路径；有无前缀。

**无法覆盖**：整网精度（兜底）

## 4 DeepSeek V4 zigzag 结果等价

**一句话**：在 NPU 2 卡、裁层的 DeepSeek V4 模型、`--cp-strategy zigzag` 下，prefill 的逐 token logprob 与 `--attn-cp-size 1` 的基线最大差小于 1e-3；否则 NPU 独有的 V4 zigzag 路径算错，回答错但不报错。

**测什么**：V4 在 `zigzag` 下本地行的取法、KV 收集的还原顺序、compressor 和 indexer 的元数据切换。

**为什么观测**：`zigzag` 的行序和 `interleave` 不同，V4 的元数据按策略取本地行；取错会让每个 query 看到错的历史。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| 本地行号 | 等于 `zigzag` 的 `local_q_indices` | `python/sglang/srt/layers/cp/zigzag.py:417` |
| `zigzag` 的平台门控 | 只在 NPU 放行 | `python/sglang/srt/arg_groups/deepseek_v4_hook.py:262` |

**测试方法**：裁层模型

**覆盖范围**：DeepSeek V4 的 zigzag 路径。

**无法覆盖**：无

## 5 CP-TP 组共享入口

**一句话**：在 NPU 2 卡、裁层的 GLM-5.3-Flash 模型、`--tp-size 2 --attn-cp-size 2 --enable-prefill-cp --cp-strategy interleave` 下，prefill 走 `_execute_extend_cp` 和模型自己的 `prepare_cp_inputs`，逐 token logprob 与 `--attn-cp-size 1` 的基线最大差小于 1e-3；否则组共享的切分或线性注意力的顺序还原算错，回答错但不报错。

**测什么**：组共享下 CP 组等于 TP 组时的入口、线性注意力前后的顺序还原、层边界的收集与取回。

**为什么观测**：组共享模型不走通用的层边界收集，KDA 层由线性注意力自己收集；顺序还原错了，线性注意力的递推状态会串行。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| `_execute_extend_cp` 调用次数 | 每次 CP prefill 1 次 | `python/sglang/srt/model_executor/runner/eager_runner.py:350` |
| `prepare_cp_inputs` 调用次数 | 每次 CP prefill 1 次 | `python/sglang/srt/models/glm5_next.py:2217` |
| `attn_cp_size` 不等于 `tp_size` 时启动 | 报错 `CP-TP group sharing requires --attn-cp-size == --tp-size` | `python/sglang/srt/arg_groups/cp_tp_group_sharing_hook.py:55` |

**测试方法**：裁层模型

**覆盖范围**：GLM-5.3-Flash；Kimi K3.1 的组共享入口用同一套方法，模型不同。

**无法覆盖**：Qwen4Exp 的组共享路径没有 NPU 实现证据

## 6 回退路径：短请求和 MIXED 批

**一句话**：在 NPU 2 卡、裁层模型下，`zigzag` 批里有一条请求的新增 token 少于 2C、或 `--enable-mixed-chunk` 产生 MIXED 批时，整批不用 CP，输出与 `--attn-cp-size 1` 的基线一致且收集调用次数为 0；`interleave` 在 MIXED 批里仍走 CP，输出与基线的 logprob 最大差小于 1e-3；否则回退判断或 MIXED 批的切分算错，回答错但不报错。

**测什么**：`can_apply` 的三个门槛（token 总数、最短请求、MIXED）和 MIXED 批里 decode 行的处理。

**为什么观测**：回退是整批切换，一条短请求会让同批其它请求也不走 CP；MIXED 批里 decode 行的新增长度是 1，`interleave` 会把它一起切分。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| `zigzag` 短请求批的收集调用次数 | 0 | `python/sglang/srt/layers/cp/zigzag.py:541` |
| `interleave` MIXED 批的收集调用次数 | 不少于 1 | `python/sglang/srt/layers/cp/interleave.py:312` |
| 两种情况的输出 | 与基线一致（logprob 最大差小于 1e-3） | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| MIXED 批里 decode 行的新增长度 | 1 | `python/sglang/srt/managers/schedule_batch.py:1221` |

**测试方法**：裁层模型

**覆盖范围**：`zigzag` 和 `interleave`；`--enable-mixed-chunk` 开关。

**无法覆盖**：无

## 7 填充行、空 rank、长度不整除

**一句话**：在 NPU 2 卡、真实 attention-CP 组、不跑模型下，新增 token 数为 2C+1（`zigzag`）或 C+1（`interleave`）时，各 rank 的逻辑行数与公式一致、填充后的物理行数是 2C 或 C 的倍数、收集后回到原 token 顺序、填充行的注意力输出为 0；否则填充行会把 NaN 或错位行带进后面的投影，回答错但不报错。

**测什么**：`build_metadata`、`pad_logical_token_to_physical`、`pad_local_rows`、收集后的重排，以及 KPool 版对填充行的清零。

**为什么观测**：长度不整除时各 rank 行数不同，收集前要补齐；补出来的行进了注意力，输出可能是 NaN。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| `per_rank_logical_token` | `zigzag` 是各请求块大小之和；`interleave` 是前 `extra` 个 rank 多 1 | `python/sglang/srt/layers/cp/padding.py:34` |
| 填充后行数 | `zigzag` 是 2C 的倍数，`interleave` 是 C 的倍数 | `python/sglang/srt/layers/cp/padding.py:24` |
| 收集后的行序 | 与输入 token 顺序逐行相同 | `python/sglang/srt/layers/cp/interleave.py:312` `python/sglang/srt/layers/cp/zigzag.py:541` |
| 填充行的注意力输出 | 全 0 | `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py:2710` |

**测试方法**：NPU 串联

**覆盖范围**：`zigzag` 和 `interleave`；单请求和多请求；某 rank 逻辑行数为 0。

**无法覆盖**：非 KPool 的 DSA 路径没有填充行清零，输出是否为 NaN 由 1 的等价性兜住

## 8 前缀缓存与分块 prefill

**一句话**：在 NPU 2 卡、裁层模型、开启 radix cache 和分块 prefill 下，同一长请求第二次发送（命中前缀）和分块 prefill 的每一块，logprob 与 `--attn-cp-size 1` 的基线最大差小于 1e-3，且前缀对应的 KV 行在两次之间不变；否则带前缀时的 KV 长度或写池范围算错，回答错但不报错。

**测什么**：有前缀时 `zigzag` 的 KV 长度、`interleave` 的 `total_seq_lens` 裁剪、写池只写新增 token。

**为什么观测**：前缀的 KV 已经在池里，CP 收集后写池的范围必须是新增 token；范围错了会覆盖前缀或漏写。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| `out_cache_loc` 行数 | 等于新增 token 数 | `python/sglang/srt/layers/cp/utils.py:301` |
| 第二次请求的缓存命中 | `cached_tokens_details` 的 `device` 大于 0 | `python/sglang/srt/entrypoints/openai/protocol.py:457` |

**测试方法**：裁层模型

**覆盖范围**：`zigzag` 和 `interleave`；前缀长度 0、1、整页、非整页。

**无法覆盖**：无

## 9 KV 池与 index-K 写全量

**一句话**：在 NPU 2 卡、真实 attention-CP 组和真实 KV 池、不跑模型下，随机 KV 经收集写池后，每个 rank 的池里 `out_cache_loc` 指向的行与全序列输入逐元素相同，index-K 同理；否则某个 rank 会读到别的 rank 的 KV，回答错但不报错。

**测什么**：`zigzag` 的 `materialize_full_kv`、DSA 的 `rebuild_cp_kv_cache`、indexer 的 index-K 写入。

**为什么观测**：CP 下每个 rank 都写全序列；写错行号或漏写一段，decode 和后续分块会读到旧值。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 池里新增 token 的 KV | 与输入逐元素相同 | `python/sglang/srt/hardware_backend/npu/memory_pool_npu.py:1493` |
| 写入的行数 | 等于 `total_seq_lens` | `python/sglang/srt/layers/cp/utils.py:402` |
| index-K 的写入位置 | `forward_batch.out_cache_loc` | `python/sglang/srt/layers/attention/dsa/dsa_npu_indexer.py:1067` |

**测试方法**：NPU 串联

**覆盖范围**：GQA（K/V）和 DSA（latent KV、index-K）；有无前缀。

**无法覆盖**：无

## 10 切分与收集的行序

**一句话**：在 CPU 2 进程、真实 gloo 组下，输入张量经 `prepare_cp_forward`、`cp_shard_model_inputs`、`cp_gather_after_forward` 往返后与原张量逐元素相同，层边界的收集和取回行数与公式一致；否则切分或重排的索引算错，服务里会静默错位。

**测什么**：两种策略的切分、填充、收集、重排，以及层边界在 CP 下的收集和取回。

**为什么观测**：这一段是纯张量操作，不需要 NPU 算子；用真实进程组能覆盖集合通信和重排，又比起動服务快。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 往返后的张量 | 与输入逐元素相同 | `python/sglang/srt/layers/cp/utils.py:467` `python/sglang/srt/layers/cp/utils.py:433` |
| 收集后的行数 | `zigzag` 收集 `max_len * C` 行后截回 `total_seq_lens`；`interleave` 收集 `C * physical_rank_len` 行后重排回 `total_seq_lens` | `python/sglang/srt/layers/cp/zigzag.py:569` `python/sglang/srt/layers/cp/interleave.py:353` |
| 层边界的传输策略 | DSA/MLA 是 `ATTN_CP_EQUAL`，GQA 是 `MOE_CP_PADDED` | `python/sglang/srt/layers/layer_boundary/layout.py:98` |
| 真实组 | 用 `init_model_parallel_group` 加 `backend="gloo"` 建 | `test/registered/unit/distributed/test_parallel_state.py:519` |

**测试方法**：CPU 串联

**覆盖范围**：两种策略；单请求和多请求；长度整除和不整除。

**无法覆盖**：KV 池写入和 NPU 算子（见 9、7）

## 11 单体服务的 decode 与 decode 图

**一句话**：在 NPU 2 卡、裁层模型、单体服务下，CP 只作用于 prefill，decode 批的输出与 `--attn-cp-size 1` 的基线一致，开关 decode 图两种配置的结果一致；否则 decode 误用了 CP 的行布局或图重放读到错的计数，回答错但不报错。

**测什么**：decode 批不建 CP 元数据、decode 图在 PCP 下不做 attention-TP 的计数分片。

**为什么观测**：单体服务里 prefill 和 decode 共用一个池；decode 图捕获时若按 CP 的行数分片，重放会读到错的 token 计数。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| decode 输出的文本（temperature=0） | 与基线逐 token 相同 | `响应的` ``choices[].text`` |
| `is_cp_active(forward_batch)` | decode 批为假，不建 CP 元数据 | `python/sglang/srt/model_executor/runner/eager_runner.py:271` |
| decode 图的 `enable_prefill_cp` | DSA/MLA 下为真，GQA 下为假 | `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:360` |

**测试方法**：裁层模型

**覆盖范围**：单体服务；decode 图开和关。

**无法覆盖**：无

## 12 PD 分离：只 rank 0 传输与全员传输

**一句话**：在 NPU 4 卡（prefill 实例 `--tp-size 2 --attn-cp-size 2`，decode 实例 `--tp-size 2`）、裁层模型下，`SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER` 为 0 和 1 两种配置，decode 的输出都与单体 `--attn-cp-size 1` 的基线一致；否则传输漏了 rank 或页区间算错，decode 读到缺行或错行的 KV，回答错但不报错。

**测什么**：prefill 侧不参与传输的 rank、全员传输时每个 rank 的页区间、decode 侧对 prefill CP 的断言。

**为什么观测**：默认只有 CP rank 0 发 KV；全员传输时每个 rank 只发自己那几页，页区间算错会漏发或重发。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| decode 输出 | 与基线逐 token 相同（temperature=0） | `响应的` ``choices[].text`` |
| 不参与传输的 rank 数 | 默认 1（rank 1），全员传输时 0 | `python/sglang/srt/disaggregation/common/conn.py:581` |
| decode 侧的断言 | `attn_cp_size` 等于 1 | `python/sglang/srt/disaggregation/common/conn.py:2423` |
| 全员传输时每个 rank 发的页 | `_get_cp_rank_page_bounds` 给出的区间 | `python/sglang/srt/disaggregation/utils.py:1332` |

**测试方法**：裁层模型

**覆盖范围**：mooncake 和 ascend 传输后端；有无前缀。

**无法覆盖**：跨节点传输（兜底）

## 13 LayerSplit

**一句话**：在 NPU 4 卡（prefill 实例 `--tp-size 2 --attn-cp-size 2 --enable-dsa-cache-layer-split --cp-strategy interleave`，decode 实例 `--tp-size 2`）、裁层的 DSA 类模型下，每个 rank 的池只存自己那几层，读别的层走 owner 广播，输出与不开 LayerSplit 的基线一致；否则读层时广播不配对会死锁，或读到脏的远端缓冲，回答错但不报错。

**测什么**：层归属、每 rank 的容量、owner 广播、读接口的配对。

**为什么观测**：LayerSplit 把层分给各 rank，读别的层要靠广播；各 rank 对同一层是否广播的判断必须一致。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| decode 输出 | 与基线逐 token 相同（temperature=0） | `响应的` ``choices[].text`` |
| 每 rank 自有的层区间 | 连续区间；前 `层数 % C` 个 rank 各多 1 层 | `python/sglang/srt/layers/cp/utils.py:247` |
| 每 rank 的 KV cell 层数 | `max(1, ceil(层数 / C) + 1)`，多出的 1 层是读别的 rank 的层时的远端缓冲 | `python/sglang/srt/layers/cp/utils.py:243` |
| owner 广播 | 读别的层时由拥有该层的 rank 发出 | `python/sglang/srt/hardware_backend/npu/layer_split_mixin.py:120` |
| 非 PD prefill 角色启动 | 报错，文本含 `--enable-dsa-cache-layer-split is only supported on PD prefill workers.` | `python/sglang/srt/arg_groups/model_hook.py:474` |

**测试方法**：裁层模型

**覆盖范围**：DSA 类；prefill 侧；有无前缀。

**无法覆盖**：无

## 14 HiCache

**一句话**：在 NPU 2 卡、裁层模型、开启 HiCache 主机池下，KV 换出到主机再换回后，prefill 的 logprob 与 `--attn-cp-size 1` 的基线最大差小于 1e-3，每个 CP rank 用独立的存储 key，外部 L3 布局被禁用；否则换回的 KV 来自别的 rank 或别的请求，回答错但不报错。

**测什么**：CP 下每 rank 的存储 key、写者选举、外部 L3 的禁用。

**为什么观测**：每个 rank 存的是全序列，key 相同会互相覆盖；外部 L3 的键带 CP rank，代码直接禁用了这条路径。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| 存储 key 后缀 | 带 `_cp` 前缀的 rank 和 size | `python/sglang/srt/mem_cache/hicache_storage.py:1018` |
| 外部 L3 | 布局被禁用 | `python/sglang/srt/managers/scheduler.py:8138` |
| unified 键方案加 DSA/V4 池 | 抛 `NotImplementedError` | `python/sglang/srt/managers/cache_controller.py:1032` |

**测试方法**：裁层模型

**覆盖范围**：主机池；file 和 mooncake 存储后端。

**无法覆盖**：外部 L3（代码禁用）

## 15 投机解码

**一句话**：在 NPU 2 卡、裁层的 DSA 类模型、`--speculative-algorithm NEXTN --speculative-eagle-topk 1` 加 PCP 下，草稿阶段关掉 CP，输出与不开投机解码时逐 token 相同（temperature=0），至少一个请求的 `spec_accept_length` 大于 1；否则验证步骤用错长度或草稿读到 CP 的行布局，回答错但不报错。

**测什么**：草稿阶段的 CP 关闭、目标模型 prefill 的 CP、验证步骤的长度。

**为什么观测**：草稿模型按 TP 跑，目标模型按 CP 跑；两者的行布局混用会让草稿读到错位的 KV。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 输出文本（temperature=0） | 与不开投机解码时逐 token 相同 | `响应的` ``choices[].text`` |
| `spec_accept_length` | 至少一个请求大于 1 | `python/sglang/srt/entrypoints/openai/protocol.py:439` |
| 草稿阶段 | `enable_prefill_cp` 为假 | `python/sglang/srt/speculative/spec_utils.py:896` |

**测试方法**：裁层模型

**覆盖范围**：NEXTN / EAGLE top-k 1；DFLASH 和 DSPARK 的草稿路径用同一套方法。

**无法覆盖**：无

## 16 attention DP、MoE DP、PP

**一句话**：在 NPU 4 卡、裁层模型下，DeepSeek V4 用 `--tp-size 4 --attn-dp-size 2`（`attn_cp_size` 被覆盖成 2）、GLM DSA 用 `--pp-size 2 --attn-cp-size 2`，logprob 与各自不开 CP 的基线最大差小于 1e-3；否则 DP 副本之间或 PP 段之间的行数换算算错，回答错但不报错。

**测什么**：`attn_cp_size = tp_size / attn_dp_size` 的覆盖、attention-CP 组与 TP 组的关系、MoE DP 组复用 CP 组、PP 非末段不收集。

**为什么观测**：这三种并行都改进程组和行数；CP 组建错会让收集跨到别的副本或别的段。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| `/server_info` 的 `attn_cp_size` | 等于 `tp_size / attn_dp_size` | `python/sglang/srt/arg_groups/deepseek_v4_hook.py:300` |
| attention-CP 组 | `attn_cp_size` 等于 `tp_size` 时复用 TP 组 | `python/sglang/srt/distributed/parallel_state.py:3126` |
| MoE DP 组 | `attn_cp_size` 大于 `moe_dp_size` 时复用 CP 组 | `python/sglang/srt/distributed/parallel_state.py:3286` |

**测试方法**：裁层模型

**覆盖范围**：attention DP、MoE DP（`moe_dp_size` 等于 1 或等于 `attn_cp_size`）、PP。

**无法覆盖**：跨节点 PP（兜底）

## 17 图

**一句话**：在 NPU 2 卡、裁层模型、PCP 下，prefill 图默认被关掉并打出告警，decode 图正常重放；DeepSeek V4 显式加 `--cuda-graph-backend-prefill breakable` 时启动报错 `requires a model without CP/DCP`；否则图里会捕获带 CP 行布局的 prefill，重放时静默算错。

**测什么**：prefill 图的默认规则、decode 图在 PCP 下的计数、V4 对 breakable prefill 图的拒绝。

**为什么观测**：NPU 的 prefill 图后端不在 CP 图捕获的白名单里；显式打开会在捕获时失败。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 启动日志 | `Breakable prefill CUDA graph is not enabled for this prefill CP configuration.` | `python/sglang/srt/arg_groups/cuda_graph_hook.py:133` |
| prefill 图 | 关闭（`supports_prefill_cp_bcg` 为假时置 `DISABLED`，不打日志） | `python/sglang/srt/arg_groups/cuda_graph_hook.py:209` |
| V4 加 breakable prefill 图 | 启动报错，文本含 `requires a model without CP/DCP` | `python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:3467` |
| decode 图重放 | `num_token_non_padded` 不按 CP 分片 | `python/sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py:271` |

**测试方法**：裁层模型

**覆盖范围**：prefill 图默认关；decode 图开和关；V4 的显式 breakable。

**无法覆盖**：NPU 上没有可用的 CP prefill 图（代码不支持）

## 18 算子分支：量化 indexer、FP8 KV、KPool

**一句话**：在 NPU 2 卡、裁层的 DSA 类模型下，量化 indexer 缓存、FP8 KV、KPool（`dsa_index_kpool` 大于 1）三种配置各跑一次，logprob 与 `--attn-cp-size 1` 的基线最大差小于 1e-3（FP8 KV 放宽到 5e-3），KPool 配置下 prefill 图必须关；否则这些分支的本地元数据或长度没跟上 CP，回答错但不报错。

**测什么**：量化 indexer 走 else 分支、FP8 KV 的稀疏注意力、KPool 版的单 query 读元数据和填充行清零。

**为什么观测**：三条分支各有自己的长度和页表构造；CP 下每行一个 query 的长度最容易和算子的预期错位。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | bf16 小于 1e-3；FP8 KV 小于 5e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| 量化 indexer | 不进 `do_npu_cp_balance_indexer` | `python/sglang/srt/layers/attention/dsa/dsa_npu_indexer.py:1252` |
| KPool 加 prefill 图 | 抛 `NotImplementedError`，文本 `Ascend KPool prefill CP currently requires eager prefill;` | `python/sglang/srt/hardware_backend/npu/attention/ascend_dsa_backend.py:399` |
| 填充行输出 | 全 0 | `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py:2710` |

**测试方法**：裁层模型

**覆盖范围**：DSA 类的三条算子分支。

**无法覆盖**：无

## 定位工具

- 服务退出或请求没全部完成：先看启动日志里的报错文本，对照本文件各条的启动报错行。
- logprob 差超阈值：加 `--disable-decode-cuda-graph` 重跑，区分图重放和算子；再按模型类换算子分支（18）。
- 收集调用次数为 0：`can_apply` 没过，看 `python/sglang/srt/layers/cp/zigzag.py:154` 和 `python/sglang/srt/layers/cp/interleave.py:199` 的门槛。
- 填充行相关：看 `python/sglang/srt/layers/cp/padding.py:34` 的行数换算和 `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py:2710` 的清零。
