# DP：检查点

> 范围：NPU（Ascend）上的数据并行 DP：原生 DP（`--dp-size`，多个完整模型副本）、attention DP（`--attn-dp-size`，TP 组内按 attention 切副本）、MoE DP（`--moe-dp-size`）；单体服务与 PD 分离实例内部；四类模型路径（GQA 类、MLA 类、DSA 类、DeepSeek V4 系列），MoE 层单独算一条路径。不含多模态编码器 DP（`--mm-enable-dp-encoder`）与 DWDP（`--dwdp-size`）。
> 代码版本：提交 `9a3e407e21`。
> 每条检查点七段：一句话、测什么、为什么观测、可观测指标、测试方法、覆盖范围、无法覆盖。汇总表和前置条件见 `summary.md`。

## 术语

| 词 | 含义 |
|---|---|
| 原生 DP | `--dp-size`（别名 `--data-parallel-size`）；每个副本是完整的一份模型（含它自己的 TP/PP），副本之间不共享 KV 与调度状态 |
| attention DP | `--attn-dp-size`（别名 `--attention-data-parallel-size`）；把 TP 组内的 attention 切成多个数据并行副本，每个副本一个调度器，FFN 仍按 TP 切分 |
| MoE DP | `--moe-dp-size`（别名 `--moe-data-parallel-size`）；MoE 层的另一维数据并行，`moe_tp_size = tp_size // moe_ep_size // moe_dp_size` |
| DP 组 | 一个 attention-DP 副本或一个原生 DP 副本 |
| DP 组数 | `num_dp_ranks = dp_size * attn_dp_size`；原生 DP 与 attention DP 二者只能开一个 |
| 调度器 | scheduler 进程，负责一个 DP 组的请求调度与前向 |
| tokenizer | 接收 HTTP 请求、分词、把请求送进调度器，并把各调度器的输出整理成响应的进程 |
| 数据并行控制器 | `DataParallelController`；DP 组数大于 1 时启动的独立进程，负责把请求分到某个 DP 组 |
| 负载均衡策略 | `--load-balance-method`：`round_robin`、`total_requests`、`total_tokens`、`follow_bootstrap_room`；`auto` 在非 PD 下解析为 `round_robin`，PD prefill 下解析为 `follow_bootstrap_room` |
| 负载快照 | 每个调度器发布的负载（运行请求数、等待请求数、总 token 数），数据并行控制器用它选组 |
| 负载预算 | `DPBudget`：`total_requests`、`total_tokens` 两种策略下控制器维护的每组计数 |
| 路由 | 请求带 `routed_dp_rank` 时绕过负载均衡直接送到该 DP 组 |
| TP 宽度 | `tp_size`，参与 TP 的卡数 |
| attention-TP 宽度 | `attn_tp_size = tp_size // attn_dp_size // attn_cp_size`；没有 attention DP 和 CP 时等于 `tp_size` |
| DP 收集 | 把各 DP 组的 token 行收进一个全局 buffer（`dp_gather_replicate`、`dp_gather_partial`） |
| DP 回传 | 把全局 buffer 里本 DP 组的那一段拷回本地（`dp_scatter`），或顺带做归约（`dp_reduce_scatter_tensor`） |
| 全局 token 数 | `global_num_tokens`，每个 DP 组一项，长度等于 DP 组数 |
| 填充模式 | `MAX_LEN`（每组补到最大行数，用 all-gather）与 `SUM_LEN`（每组补到总行数，用 all-reduce） |
| 空批 | `forward_mode = IDLE` 的 `ScheduleBatch`；本步没有 token 的 DP 组也要参与集合通信时用它 |
| 专家 | MoE 里的一个前馈子网络 |
| EP | expert parallelism，专家并行；开关是 `--ep-size` |
| MLA / DSA / GQA | 三种注意力结构；MLA 是压缩 KV 注意力，DSA 带 indexer 稀疏注意力，GQA 是普通分组注意力 |
| logits | LM head 输出、采样前的打分向量 |
| HiCache | 分层缓存：设备池、主机池、外部存储三级 |
| PD 分离 | prefill 实例与 decode 实例分开部署 |
| HCCL | Ascend 上的集合通信库，`torch.distributed` 的 NPU 后端 |
| PCP | prefill context parallelism，prefill 阶段的上下文并行；命令行开关是 `--enable-prefill-cp`，配合 `--attn-cp-size` 与 `--cp-strategy` |
| DCP | decode context parallelism，decode 阶段的上下文并行；命令行开关是 `--dcp-size` |
| Q 投影复制 | `--dcp-replicate-q-proj` 打开时把 Q 投影和 `w_kc` 权重一次收集，由每个 DCP rank 本地计算完整 query；`--no-dcp-replicate-q-proj` 强制关闭；默认由模型和通信后端决定 |

## 1 attention DP 结果等价（MLA 类）

**一句话**：在 NPU 2 卡、裁层的 MLA 类模型、`--tp-size 2 --attn-dp-size 2`（`attn_tp_size = 1`）下，同一批请求的 prefill 与 decode 逐 token logprob 与 `--tp-size 2` 不开 attention DP 的基线最大差小于 1e-3；否则请求分错 DP 组或跨组的 token 收集、回传算错，回答错但不报错。

**测什么**：每个 attention-DP 组只算自己批次的注意力（`attn_tp_size = tp_size // attn_dp_size // attn_cp_size = 1`）；FFN 仍按 TP，专家前 `dp_gather` 把各 DP 组的 token 收进全局 buffer、专家后经 `dp_scatter` 或 `dp_reduce_scatter_tensor` 回到本地行；LM head 走 `dp_gather_replicate`、全 TP 的 logits 收集与 `dp_scatter`。

**为什么观测**：attention DP 下每个 DP 组只算自己的批次与 KV；跨组的收集、归并、回传任一处行序或行数错，结果静默偏离。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| 输出文本（temperature=0） | 与基线逐 token 相同 | 响应的 `choices[].text` |
| `/server_info` 的 `attn_dp_size`、`enable_dp_attention` | 2、真 | `python/sglang/srt/server_args.py:377` |
| 每 rank 的 `attn_dp_rank`、`attn_tp_rank` | `tp_rank % attn_tp_size`、`tp_rank // (attn_tp_size * attn_cp_size)` | `python/sglang/srt/runtime_context.py:95` |
| 全部请求完成、服务未退出 | 是 | 服务进程返回码 |

**测试方法**：裁层模型

**覆盖范围**：MLA 类；`--tp-size 2 --attn-dp-size 2`（纯 attention DP，`attn_tp_size = 1`）；prefill 与 decode；有无前缀。

**无法覆盖**：整网精度（兜底）

## 2 attention DP 结果等价（GQA 类）

**一句话**：在 NPU 4 卡、裁层 GQA 类模型、`--tp-size 4 --attn-dp-size 2`（`attn_tp_size = 2`）下，同一批请求的逐 token logprob 与 `--tp-size 4` 不开 attention DP 的基线最大差小于 1e-3；否则 attention-TP 组内的归约或跨组的收集错位，回答错但不报错。

**测什么**：attention-DP 组内仍用 `attn_tp_size = 2` 做 attention-TP（`_ATTN_TP` 新建组）；`require_attn_tp_gather()` 在 `num_dp_ranks < tp_size` 时为真；MAX_LEN 收集在 `attn_tp_size > 1` 时先填零、`attn_tp_reduce_scatter_tensor` 再 TP all-gather；`dp_reduce_scatter_tensor` 先 TP reduce-scatter 再 `attn_tp_all_gather` 还原完整本地行。

**为什么观测**：部分 attention DP 下，每组内部还有 attention-TP；组边界与 TP 归约叠在一起，组选错或归约顺序错都会让行布局静默错位。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| attention-TP 组 | `attn_tp_size != tp_size` 时新建 `attention_tp` 组，按 `attn_tp_size` 连续切块 | `python/sglang/srt/distributed/parallel_state.py:3159` |
| `require_attn_tp_gather` | attention DP 开启时返回 `num_dp_ranks < tp_size` | `python/sglang/srt/layers/dp_attention.py:1693` |
| MAX_LEN 收集分支 | `attn_tp_size > 1` 时先 `attn_tp_reduce_scatter_tensor` 再 TP all-gather | `python/sglang/srt/layers/dp_attention.py:843` |
| `dp_reduce_scatter_tensor` | `tp_size != attn_dp_size` 时先 TP reduce-scatter，再 `attn_tp_all_gather_into_tensor` | `python/sglang/srt/layers/dp_attention.py:1370` |

**测试方法**：裁层模型

**覆盖范围**：GQA 类；`--tp-size 4 --attn-dp-size 2`（`attn_tp_size = 2`）；prefill 与 decode。

**无法覆盖**：整网精度（兜底）

## 3 attention DP 结果等价（DSA 类与 DeepSeek V4）

**一句话**：在 NPU 2 卡、裁层的 DeepSeek V4 或 DSA 类模型、`--tp-size 2 --attn-dp-size 2 --enable-dp-lm-head` 下，逐 token logprob 与 `--tp-size 2` 不开 attention DP 的基线最大差小于 1e-3；否则 indexer 或 V4 的注意力路径与 DP 组不匹配，回答错但不报错。

**测什么**：DSA 与 V4 的注意力后端在 attention DP 下按 `(dp, cp, tp)` 的 rank 布局取本组；`attn_tp_size == 1` 时 `use_decode_indexer_request_shard` 为假（`attn_tp_size > 1` 才开）；NPU 上 DeepSeek V4.1 的 prefill CP 与 attention DP 互斥。

**为什么观测**：DSA 的 indexer 按 attention-TP 做 token 行或请求切分；attention DP 把 attention-TP 组缩小后，切分开关或组宽没跟着变就会静默算错。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| `attn_tp_size` | 等于 `tp_size // attn_dp_size // attn_cp_size` | `python/sglang/srt/runtime_context.py:79` |
| DSA indexer 的 decode 按请求切分开关 | `use_decode_indexer_request_shard = attn_tp_size > 1` | `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py:458` |
| NPU DeepSeek V4.1 的 prefill CP 与 attention DP | 报错含 `DeepSeek-V4.1 prefill CP on NPU requires --attn-dp-size 1` | `python/sglang/srt/arg_groups/deepseek_v4_hook.py:356` |

**测试方法**：裁层模型

**覆盖范围**：DeepSeek V4 / DSA 类；`--tp-size 2 --attn-dp-size 2 --enable-dp-lm-head`；prefill 与 decode。

**无法覆盖**：整网精度（兜底）

## 4 attention DP 的请求分发与负载均衡

**一句话**：在 NPU 2 卡、裁层 MLA 类模型、`--tp-size 2 --attn-dp-size 2` 下，`--load-balance-method` 取 `round_robin`、`total_requests`、`total_tokens`、`follow_bootstrap_room` 时一批请求全部完成、每个请求只进一个 DP 组（`meta_info` 的 `dp_rank` 覆盖 0 和 1 两个值）、输出文本与 `round_robin` 基线逐 token 相同；否则请求被复制、丢失或选错组，结果错或挂起。

**测什么**：`num_dp_ranks = dp_size * attn_dp_size`；数据并行控制器用负载均衡策略给每个请求选一个 DP 组：`round_robin` 轮转、`follow_bootstrap_room` 取 `bootstrap_room % len(workers)`（`None` 时退回轮转）、`total_requests` 与 `total_tokens` 按负载预算选最小者（`total_tokens` 同 token 时用请求数做次序，预算最多每 20ms 从负载快照刷新一次）；`routed_dp_rank` 指定组时绕过策略。

**为什么观测**：请求选错组会改变批的组成与命中，结果可能仍“看起来对”；每组是否都被走到、每个请求是否只返回一次，要看响应的 `dp_rank` 与负载接口。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| `meta_info["dp_rank"]` | 同一批请求覆盖 0 和 1 | `python/sglang/srt/managers/tokenizer_manager.py:4934` |
| 响应条数 | 等于请求数（不重复、不丢失） | 客户端 |
| 输出文本（temperature=0） | 与 `round_robin` 基线逐 token 相同 | 响应的 `choices[].text` |
| `/v1/loads` 的 `dp_rank` | 含 0 和 1 | `python/sglang/srt/entrypoints/v1_loads.py:111` |
| `auto` 的解析 | 非 PD 为 `round_robin`，PD prefill 为 `follow_bootstrap_room` | `python/sglang/srt/arg_groups/serving_hook.py:314` |
| load-aware 的刷新节流 | 距上次刷新不足 20ms 时不刷新 | `python/sglang/srt/managers/data_parallel_controller.py:404` |

**测试方法**：裁层模型

**覆盖范围**：attention DP × 四种负载均衡策略；`routed_dp_rank` 指定组；健康检查走独立计数。

**无法覆盖**：无

## 5 attention DP 的 token 收集与全局计数

**一句话**：在 NPU 2 卡、裁层 MLA 类模型、`--tp-size 2 --attn-dp-size 2` 下，两个 DP 组的 token 数取相等、不等、有一组为 0 三种情况时，`global_num_tokens` 等于各组 token 数列表，收集后的全局 buffer 按 DP 组顺序拼接（组内行数等于该组对齐后的 token 数），回传后的本地行等于本地输入，逐 token logprob 与基线最大差小于 1e-3；否则组间行序或填充错位，回答错但不报错。

**测什么**：调度器侧 `MLPSyncBatchInfo.all_gather` 汇总每 DP 组的 token 数与模式；`DpPaddingMode` 的选择（extend 且多组默认 `SUM_LEN`；decode 按通信成本比较；pplx 与强制开关时 `MAX_LEN`）；`prepare_mlp_sync_batch` 的 `buffer_len`；`get_dp_local_info` 的组内起始偏移与行数；`dp_gather_replicate` 的分支（MAX_LEN 走 all-gather、SUM_LEN 走 all-reduce）；`dp_scatter` 只拷本组行、`dp_reduce_scatter_tensor` 归约后取本组行。

**为什么观测**：每组行数不同时，全局 buffer 的偏移由 `global_num_tokens` 的前缀和决定；计数或填充错一处，后面的组会读到前一组的行。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 每 rank 的 `global_num_tokens_cpu` | 等于 `[组0 token 数, 组1 token 数]` | `python/sglang/srt/managers/scheduler_components/dp_attn.py:350` |
| `dp_padding_mode` | extend 且 gather width > 1 时为 `SUM_LEN`（hybrid 且有空组时转 `MAX_LEN`） | `python/sglang/srt/layers/dp_attention.py:212` |
| `global_dp_buffer_len` | MAX_LEN 是 `max_num_tokens * sync_group_size`；SUM_LEN 是 `sum(global_num_tokens)` | `python/sglang/srt/model_executor/forward_batch_info.py:2106` |
| `dp_local_start_pos`、`dp_local_num_tokens` | 组内槽位的累计偏移与该组行数 | `python/sglang/srt/layers/dp_attention.py:670` |
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |

**测试方法**：裁层模型

**覆盖范围**：attention DP × `MAX_LEN` / `SUM_LEN`；组 token 数相等、不等、为 0；prefill 与 decode。

**无法覆盖**：无

## 6 attention DP 的空批

**一句话**：在 NPU 2 卡、裁层 MLA 类模型、`--tp-size 2 --attn-dp-size 2` 下，只有部分 DP 组有请求、另一组连续若干步为空时，有请求组的输出与只发一组时逐 token 相同（temperature=0），空组以 `forward_mode = IDLE` 的批参与本步的集合通信、服务不挂起，全部组都为空时后续请求仍能完成；否则空组不参与集合通信会死锁，或空组行未被屏蔽会混入结果。

**测什么**：`prepare_mlp_sync_batch_raw` 在 `max(global_num_tokens) > 0` 时为本地为空的组造 idle 批；MAX_LEN 下空组被补到最大行数、空 `seq_lens` 时伪造一个 dummy request；SUM_LEN 下空组 0 行仍进入 `_execute_idle` 并调用 `model.forward`；全部组为空时正常收集路径不造 idle 批、调度器返回 `None`。

**为什么观测**：DP attention 下各组的批不共享，空组如果不进集合通信，其它组会卡在通信上；空组如果进了但行没清零，会污染下一层。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 有请求组的输出文本（temperature=0） | 与只发一组时逐 token 相同 | 响应的 `choices[].text` |
| 空组的 `forward_mode` | `IDLE` | `python/sglang/srt/managers/schedule_batch.py:1320` |
| 空 `seq_lens` 被补时的 dummy request | `extend_num_tokens` 等于最大行数 | `python/sglang/srt/model_executor/forward_batch_info.py:2162` |
| 全部组为空时的 `need_idle_batch` | 为假（`max(global_num_tokens) == 0`） | `python/sglang/srt/managers/scheduler_components/dp_attn.py:934` |
| 空组仍执行前向 | `_execute_idle` 调 `model.forward` | `python/sglang/srt/model_executor/runner/eager_runner.py:476` |

**测试方法**：裁层模型

**覆盖范围**：attention DP × 部分组空闲 / 全部组空闲；prefill 与 decode 混合。

**无法覆盖**：无

## 7 attention DP 的 LM head 路径

**一句话**：在 NPU 2 卡、裁层 MLA 类模型、`--tp-size 2 --attn-dp-size 2`（`attn_tp_size = 1`）下，默认全 TP LM head、`--enable-dp-lm-head`、`--enable-tp-lm-head-all-to-all` 三种配置的输出逐 token logprob 最大差小于 1e-3；`--enable-tp-lm-head-all-to-all` 在 decode-only 实例上默认解析为真，未开 attention DP 或与 `--enable-dp-lm-head` 同开时启动断言失败，运行时条件不满足时回退 all-gather 且结果不变；否则词表分片或 logits 收集错位，回答错但不报错。

**测什么**：`LogitsProcessor.use_attn_tp_group = enable_dp_lm_head`；为真时 LM head 按 attention-TP 组切词表、`do_tensor_parallel_all_gather = attn_tp_size > 1`、`do_tensor_parallel_all_gather_dp_attn = False`；为假时先 `_gather_dp_attn_hidden_states` 把隐状态收到全局、全 TP gather logits 再 `dp_scatter`；`--enable-tp-lm-head-all-to-all` 默认仅在 decode-only、`tp_size == attn_dp_size`、`attn_cp_size == 1`、未开 `--enable-dp-lm-head` 时为真，显式开启还要求 attention DP 且不与 `--enable-dp-lm-head` 同开、`tp_size == attn_dp_size`、`attn_cp_size == 1`；`_can_use_tp_lm_head_all_to_all` 只在所有 DP 组 logprob 行数相等且 LM head 的 TP 分片与全局 TP 对齐时走 all-to-all，否则回退 all-gather。

**为什么观测**：DP attention 下 logits 的收集有两条路：全 TP 收集后回传本组行，或只在 attention-TP 组内收集；选错路或切分宽度错，logits 的列或行静默错位。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差（三种配置两两比较） | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| `use_attn_tp_group` | 等于 `enable_dp_lm_head` | `python/sglang/srt/layers/logits_processor.py:691` |
| `do_tensor_parallel_all_gather_dp_attn` | 开 `--enable-dp-lm-head` 为假，否则 `attn_dp_size != 1` 时为真 | `python/sglang/srt/layers/logits_processor.py:709` |
| `--enable-tp-lm-head-all-to-all` 的默认值 | 仅 decode-only + `tp_size == attn_dp_size` + `attn_cp_size == 1` + 非 `--enable-dp-lm-head` 为真 | `python/sglang/srt/arg_groups/overrides.py:2193` |
| `--enable-dp-lm-head` 与 all-to-all 互斥 | assert `--enable-tp-lm-head-all-to-all uses a TP-sharded LM head and is incompatible with --enable-dp-lm-head.` | `python/sglang/srt/arg_groups/overrides.py:2214` |
| all-to-all 的启动校验 | 需要 attention DP、不能与 `--enable-dp-lm-head` 同开，并要求 `tp_size == attn_dp_size`、`attn_cp_size == 1` | `python/sglang/srt/arg_groups/overrides.py:2210` `python/sglang/srt/arg_groups/overrides.py:2218` `python/sglang/srt/arg_groups/overrides.py:2223` |
| all-to-all 的运行时条件 | LM head 的 TP 分片与全局 `tp_size` 对齐、所有 DP 组 logprob 行数相等且本地行非空；否则返回假并回退 all-gather | `python/sglang/srt/layers/logits_processor.py:2070` |

**测试方法**：裁层模型

**覆盖范围**：默认全 TP LM head + `dp_scatter`；`--enable-dp-lm-head`；非 PD 下显式 `--enable-tp-lm-head-all-to-all`（token 行数相等走 all-to-all、不等时回退）；decode-only 实例默认开启只读 `/server_info` 验证默认值，不比较输出；未开 attention DP、与 `--enable-dp-lm-head` 互斥的启动断言。

**无法覆盖**：无

## 8 原生 DP：请求分发、负载均衡与响应聚合

**一句话**：在 NPU 2 卡、裁层 GQA 类模型、`--dp-size 2 --tp-size 1` 下，每个请求只由一个副本处理并只返回一次结果，`--load-balance-method` 取 `round_robin`、`total_requests`、`total_tokens` 时输出与 `--dp-size 1` 的基线逐 token 相同（temperature=0），`routed_dp_rank` 指定副本时请求落到指定副本；否则请求被重复处理、丢失或响应聚合错，结果错或挂起。

**测什么**：原生 DP 的 `num_dp_ranks = dp_size`；每个副本有自己的调度器与 KV 池；请求经 tokenizer 发给数据并行控制器，控制器按策略选一个副本的 leader；响应按请求 id 回到 tokenizer 的 `rid_to_state`，不跨副本合并；带 `routed_dp_rank` 时直送该副本；`total_tokens` 的入站估算只取输入 token 数（`input_ids` 或 `input_embeds` 的长度）。

**为什么观测**：原生 DP 下每个请求只应被一个副本处理一次；重复处理会重复扣预算、重复返回，丢失则请求永远不结束。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 响应条数 | 等于请求数（不重复、不丢失） | 客户端 |
| 输出文本（temperature=0） | 与 `--dp-size 1` 的基线逐 token 相同 | 响应的 `choices[].text` |
| `/server_info` 的 `dp_size`、`enable_dp_attention` | 2、假 | `python/sglang/srt/server_args.py:377` |
| `meta_info["dp_rank"]` | 不同请求覆盖 0 和 1；`routed_dp_rank=1` 时全为 1 | `python/sglang/srt/managers/tokenizer_manager.py:4934` |

**测试方法**：裁层模型

**覆盖范围**：原生 DP × `round_robin` / `total_requests` / `total_tokens`；`routed_dp_rank`；请求正常结束与 abort。

**无法覆盖**：无

## 9 MoE DP 结果等价

**一句话**：在 NPU 4 卡、裁层的 DSA 类 MoE 模型、`--tp-size 4 --moe-dp-size 2 --attn-cp-size 2 --enable-prefill-cp --cp-strategy interleave --moe-a2a-backend none --ep-size 1` 下，逐 token logprob 与不开 MoE DP 的基线最大差小于 1e-3；在 `attn_dp_size=1` 的 CP-TP 组共享模型上开 `--moe-dp-size 4`、`--attn-cp-size 4` 时启动报错 `--moe-dp-size > 1 is not supported with CP-TP group sharing.`；否则 MoE 的 DP 副本间 token 切分或 MoE-TP 归并算错，回答错但不报错。

**测什么**：`moe_dp_size > 1` 要求 `attn_cp_size == moe_dp_size`、`tp_size % moe_dp_size == 0`、`ep_size * moe_dp_size <= tp_size`、`pp_size == 1`，且 `ep_size > 1` 时 `ep_size * moe_dp_size == tp_size`；`moe_tp_size = tp_size // moe_ep_size // moe_dp_size`；`moe_dp_rank = tp_rank // (tp_size // moe_dp_size)`；`_MOE_DP` 在 `attn_cp_size > moe_dp_size` 时别名 `_ATTN_CP`、`moe_dp_size == tp_size` 时别名 `_TP`、否则另建组；NPU 上 `--moe-a2a-backend none` 加 `ep_size > 1` 被拒，`ascend_ops` 等强制 `ep = tp`，与 `moe_dp_size > 1` 不共存；`--enable-prefill-cp` 要求显式 `--cp-strategy`；CP-TP 组共享的 unsupported 列表含 `moe-dp-size > 1`，且该模式要求 `attn_cp_size == tp_size`，所以拒绝分支在 `attn_dp_size=1` 的配置下单独验证。

**为什么观测**：MoE DP 只在 attention CP 宽度与之相等时可用（NPU 上），每个 CP shard 各自跑一遍 MoE、只在自己那组里按 MoE-TP 切中间维；CP shard 或归并组选错，专家输出静默偏离。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| `moe_tp_size` | `tp_size // moe_ep_size // moe_dp_size` | `python/sglang/srt/runtime_context.py:157` |
| `moe_dp_rank` | `tp_rank // (tp_size // moe_dp_size)` | `python/sglang/srt/runtime_context.py:130` |
| NPU `a2a none` 加 EP>1 的报错 | 文本含 `Expert parallelism (ep_size > 1) is not supported on Ascend NPU with` | `python/sglang/srt/layers/moe/fused_moe_triton/layer.py:254` |
| `attn_cp_size != moe_dp_size` 且 `moe_dp_size > 1` | assert `attn_cp_size != moe_dp_size is only supported when moe_dp_size == 1` | `python/sglang/srt/arg_groups/parallel_hook.py:207` |
| 开启 prefill CP 但未给策略 | 报错 `--cp-strategy must be set when --enable-prefill-cp is enabled.` | `python/sglang/srt/arg_groups/parallel_hook.py:144` |
| CP-TP 组共享拒绝 `moe_dp_size > 1` | 报错 `--moe-dp-size > 1 is not supported with CP-TP group sharing.` | `python/sglang/srt/arg_groups/cp_tp_group_sharing_hook.py:95` `python/sglang/srt/arg_groups/cp_tp_group_sharing_hook.py:134` |

**测试方法**：裁层模型

**覆盖范围**：MoE DP × attention CP（`moe_dp_size == attn_cp_size`）；`a2a none`、`ep=1`；专家中间维按 `moe_tp_size` 切分；`attn_dp_size=1` 时 CP-TP 组共享拒绝 `moe_dp_size > 1` 的启动门控。

**无法覆盖**：无

## 10 DP 启动门控与互斥

**一句话**：在 NPU 上分别用 `--dp-size 2 --attn-dp-size 2`、`--dp-size 2 --nnodes 2`、`--attn-dp-size 3 --tp-size 2`、`--enable-dp-lm-head`（不开 attention DP）、`--enable-dp-attention`、`--moe-dp-size 2 --tp-size 2`（不配 attn CP）启动时，每种都按指标里的文本报错或被改回默认值；否则错误配置被接受，跑起来结果错。

**测什么**：`--attn-dp-size` 小于 1；`--dp-size > 1` 与 `--attn-dp-size > 1` 互斥；原生 DP 与多节点互斥；`tp_size % attn_dp_size == 0`（无报错文本的 assert）；`tp_size % (attn_dp_size * attn_cp_size) == 0`；`moe_dp_size > 1` 的约束；`--enable-dp-lm-head` 需要 attention DP、`num_dp_ranks == 1` 时被改回 False；`--enable-dp-attention` 已移除；`--moe-dense-tp-size` 只接受 `None`、`1`、`tp_size`。

**为什么观测**：这些门控是 DP 各种宽度组合的唯一防线；漏检时服务能启动，但并行组宽度对不上，结果错或挂起。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| `--dp-size 2 --attn-dp-size 2` | 报错 `--dp-size 2 with --attn-dp-size 2: data-parallel replicas combined with attention data parallelism are not supported.` | `python/sglang/srt/arg_groups/parallel_hook.py:473` |
| `--dp-size 2 --nnodes 2` | assert `multi-node data-parallel replicas are not supported; use attention DP` | `python/sglang/srt/arg_groups/validation_hook.py:487` |
| `--attn-dp-size 3 --tp-size 2` | assert 失败（无报错文本） | `python/sglang/srt/arg_groups/parallel_hook.py:512` |
| `--enable-dp-lm-head` 无 attention DP | assert `--enable-dp-lm-head requires attention DP (--attn-dp-size).` | `python/sglang/srt/arg_groups/overrides.py:2207` |
| `--enable-dp-attention` | 报错含 `--enable-dp-attention was removed in SGLang 1.0; use --attn-dp-size <N> instead of --dp-size <N> --enable-dp-attention.` | `python/sglang/srt/server_args.py:231` |
| `--moe-dp-size 2 --tp-size 2`（`attn_cp_size = 1`） | assert `attn_cp_size != moe_dp_size is only supported when moe_dp_size == 1` | `python/sglang/srt/arg_groups/parallel_hook.py:207` |

**测试方法**：裁层模型

**覆盖范围**：启动校验的互斥、整除、移除、改回默认各分支。

**无法覆盖**：无

## 11 CPU 串联：DP 收集、回传、token 计数与 MLP 同步

**一句话**：在 CPU 2 进程、真实 gloo 组下，用生产接口依次调用 `MLPSyncBatchInfo.all_gather`、`dp_gather_replicate`、`dp_scatter`、`dp_reduce_scatter_tensor` 与 `compute_local_num_token_non_padded`，各 DP 组的 token 数取相等、不等、有一组为 0 三种情况时，收集后的全局 buffer 与按 DP 组顺序拼接的参考逐元素相同、回传的本地行等于本地输入、每 rank 的局部 token 计数等于 `clamp(global - rank_offset, 0, tokens_per_rank)`；否则行序、偏移或计数算错，服务里静默错位。

**测什么**：`MLPSyncBatchInfo.all_gather` 的张量形状 `[num_dp_ranks, tp_size * cp_size, width]` 与取每组第 0 列；`prepare_mlp_sync_batch` 的 `global_num_tokens_cpu` 对齐与 `dp_padding_mode`；`dp_gather_replicate` 在 MAX_LEN（all-gather 分支）与 SUM_LEN（all-reduce 分支）下的行布局；`get_dp_local_info` 的偏移；`dp_scatter` 只拷本组行并先把本地清零；`dp_reduce_scatter_tensor` 在 `tp_size == attn_dp_size` 与否则的分支；`compute_local_num_token_non_padded` 的拆行规则（前 `global % attn_tp_size` 个 rank 多 1 行）。

**为什么观测**：这一段是行号换算与集合通信，不需要 NPU 算子；用真实 gloo 组能覆盖分组拼接与偏移，又比起服务快。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 全局 buffer 与参考 | 逐元素相同 | `python/sglang/srt/layers/dp_attention.py:834` |
| 回传的本地行 | 等于本地输入（其余行清零） | `python/sglang/srt/layers/dp_attention.py:1322` |
| 每 rank 的 `num_token_non_padded` | `clamp(global - rank_offset, 0, tokens_per_rank)` | `python/sglang/srt/model_executor/forward_batch_info.py:381` |
| 元数据张量形状 | `[num_dp_ranks, tp_size * cp_size, width]` | `python/sglang/srt/managers/scheduler_components/dp_attn.py:298` |
| `dp_reduce_scatter_tensor` 的分支 | `tp_size == attn_dp_size` 时整组 reduce-scatter，否则先按 TP 切分再归约、再 all-gather 还原 | `python/sglang/srt/layers/dp_attention.py:1367` |

**测试方法**：CPU 串联

**覆盖范围**：DP 收集 `MAX_LEN` / `SUM_LEN`；`dp_scatter`；`dp_reduce_scatter_tensor`；MLP 同步元数据；局部 token 计数。

**无法覆盖**：NPU 算子与真实 HCCL（见 12）

## 12 NPU 串联：真实 HCCL 组上的 DP 集合通信

**一句话**：在 NPU 2 卡、真实 HCCL 组、不跑模型下，2 个 attention-DP 组（`attn_dp_size=2`）的 `dp_gather_replicate`、`dp_scatter`、`dp_reduce_scatter_tensor` 与 `attn_tp_all_gather_into_tensor` 的结果与 CPU 参考逐元素相同（最大差小于 1e-5），arch35 上 reduce-scatter 打出 `Arch35 ReduceScatter uses AllReduce + slice`；否则通信组或归约算子错，服务输出错但不报错。

**测什么**：`init_distributed_environment(backend="hccl")` → `publish_build_topology(tp_size=2, attn_dp_size=2)` → `initialize_model_parallel()` → `initialize_dp_attention()`；`dp_gather_replicate` 的 all-gather / all-reduce 路径；NPU 的 `attn_tp_all_gather` 的缓冲校验与按 256 MiB 分块；`GroupCoordinator._reduce_scatter_tensor` 在 arch35 上改走 all-reduce 后切片。

**为什么观测**：NPU 上 attention DP 的组是真实 HCCL 组的一部分；gather / scatter 的行号在 CPU 上对了，还要确认真实通信下的 dtype、缓冲形状与分块结果一致。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 通信结果与 CPU 参考最大差 | 小于 1e-5 | `python/sglang/srt/layers/dp_attention.py:843` |
| arch35 reduce-scatter 日志 | `Arch35 ReduceScatter uses AllReduce + slice` | `python/sglang/srt/hardware_backend/npu/collectives.py:52` |
| 缓冲不符的报错 | 文本含 `Invalid Attention-TP AllGather buffers:` | `python/sglang/srt/hardware_backend/npu/collectives.py:99` |
| 初始化顺序 | `initialize_model_parallel` 之后调 `initialize_dp_attention` | `python/sglang/srt/distributed/bootstrap.py:392` |
| NPU 的 attn-TP all-gather 入口 | `_is_npu` 时走 `attn_tp_all_gather` | `python/sglang/srt/layers/dp_attention.py:1569` |

**测试方法**：NPU 串联

**覆盖范围**：attention DP 的 gather / scatter / reduce-scatter；NPU arch35 分支；空组（0 行）与分块。

**无法覆盖**：无

## 13 attention DP 的控制面与权重更新

**一句话**：在 NPU 2 卡、裁层 MLA 类模型、`--tp-size 2 --attn-dp-size 2` 下，abort、pause/continue 与权重更新请求都到达每个 DP 组且各 rank 都执行，`--enable-dp-attention-local-control-broadcast` 开和关两种配置结果一致，`update_weights_from_*` 在 attention DP 下被接受、在 `--dp-size 2` 的副本下被拒；否则某 DP 组漏收控制请求或多执行一次，状态错但不报错。

**测什么**：`AbortReq` 走 work 通道并在每个 DP 组内保持顺序；其它控制请求走 `send_control_message`（attention DP 默认 `control_message_step = tp_size` 只发第一个 leader，本地广播时 step = 1 发每个 leader，原生 DP 为 1）；`is_control_broadcast_local()` 决定控制广播组（`[attn_tp_group, attn_cp_group]` 或 `[tp_group]`）与 `control_request_barrier()` 的组；`--enable-dp-attention-local-control-broadcast` 默认 False、Rust server 下自动为真；`update_weights_from_tensor` 的 payload 数等于 `tp_size * pp_size`（不乘 DP 组数）；`update_weights_from_tensor/distributed/ipc/plugin` 的 `dp_size == 1` 断言。

**为什么观测**：控制请求扇出到多个 DP 组时，默认只发第一个 leader 再在全 TP 上广播；本地广播模式改为每个 leader 各收一份；模式或组选错，某个 DP 组会漏收或多收一次。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| abort 后所有 DP 组的请求都结束 | 无残留请求 | 客户端 |
| `control_message_step` | attention DP 默认 `tp_size`，local broadcast 时 1，原生 DP 为 1 | `python/sglang/srt/managers/data_parallel_controller.py:259` |
| 控制广播组 | 本地广播时 `[attn_tp_group, attn_cp_group]`，否则 `[tp_group]` | `python/sglang/srt/distributed/communication_op.py:124` |
| `--enable-dp-attention-local-control-broadcast` 的默认 | False；Rust server 且 attention DP 时为 True | `python/sglang/srt/arg_groups/parallel_hook.py:506` |
| 权重更新 payload 数 | 等于 `tp_size * pp_size`（不乘 DP 组数） | `python/sglang/srt/managers/tokenizer_control_mixin.py:214` |
| 原生 DP 下 `update_weights_from_distributed` | 报 `data-parallel replicas are not supported for update weights from distributed` | `python/sglang/srt/managers/tokenizer_control_mixin.py:679` |

**测试方法**：裁层模型

**覆盖范围**：abort、pause/continue、权重更新（attention DP 接受、原生 DP 拒绝）、local-control-broadcast 开与关。

**无法覆盖**：无

## 14 原生 DP 控制器

**一句话**：在 NPU 2 卡、裁层 GQA 类模型、`--dp-size 2 --tp-size 1` 下，`DataParallelController` 起 2 个调度器进程（每副本 1 个），每个副本按 `tp_size * pp_size` 递增设备号、绑定自己的调度器端口，`/v1/loads` 返回 2 个 `dp_rank`，控制请求发给每个副本；否则控制器起错进程数或端口冲突，服务起不来或请求落空。

**测什么**：`num_dp_ranks > 1` 时由 engine 以独立进程启动 `DataParallelController`；原生 DP 分支调 `launch_dp_schedulers`，为每个 `dp_rank` 建临时 `PortArgs`（共享 tokenizer 与 detokenizer 的 IPC 名，各自的调度器端口与 `nccl_port`），`base_gpu_id` 按 `tp_size * pp_size * gpu_id_step` 递增；`launch_tensor_parallel_group` 对每个 `(pp_rank, tp_rank)` 起一个调度器进程，`dp_rank` 传给调度器；`max_dp_size >= launch_dp_size` 的断言；每个副独立建 WORLD（`world_size = tp_size * pp_size`）。

**为什么观测**：原生 DP 的每个副本是独立的进程组与端口；副本数、设备号或端口分配错，服务起不来或请求发到错副本。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 调度器进程数 | `num_dp_ranks * tp_size * pp_size`（2 卡、tp=1 时为 2） | `python/sglang/srt/managers/data_parallel_controller.py:480` |
| 每副本的设备号 | 逐个加 `tp_size * pp_size * gpu_id_step` | `python/sglang/srt/managers/data_parallel_controller.py:499` |
| 数据并行控制器的启动 | `run_data_parallel_controller_process` 独立进程 | `python/sglang/srt/entrypoints/engine.py:1015` |
| `/v1/loads` 的 `dp_rank` 列表 | 2 个 rank | `python/sglang/srt/entrypoints/v1_loads.py:111` |
| `/server_info` 的 `dp_size` | 2 | `python/sglang/srt/server_args.py:377` |

**测试方法**：裁层模型

**覆盖范围**：原生 DP 的控制器启动、端口与设备分配、控制请求扇出、负载快照读取。

**无法覆盖**：无

## 15 DP 与 PD 分离

**一句话**：在 NPU 4 卡（prefill 实例与 decode 实例各 2 卡）、裁层 MLA 类模型、两个实例都 `--tp-size 2 --attn-dp-size 2`、prefill 实例 `--load-balance-method` 为 `auto` 或 `follow_bootstrap_room` 下，请求完成且输出与单体 `--tp-size 2 --attn-dp-size 2` 的基线逐 token 相同（temperature=0），decode 侧按 `bootstrap_room % dp_size` 选 prefill 的 DP 组；否则 KV 从错的 prefill DP 组取或路由冲突，回答错但不报错。

**测什么**：PD prefill 侧的 `auto` 解析为 `follow_bootstrap_room`；decode 侧 `_resolve_prefill_dp_rank`：显式 `disagg_prefill_dp_rank` 优先、`prefill_info.dp_size == 1` 取 0、`follow_bootstrap_room` 取 `bootstrap_room % dp_size`，否则走查询慢路径；prefill sender 核对实际 `dp_rank` 与 `bootstrap_room % num_dp_ranks`，不一致时记录冲突并置失败；PD decode 的 radix cache 与 attention DP 同开只打 EXPERIMENTAL 警告。

**为什么观测**：PD 分离下 decode 要从某个 prefill 的 DP 组取 KV；DP 组选错会拿到别的批次的 KV，结果错但不报错。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 输出文本（temperature=0） | 与单体基线逐 token 相同 | 响应的 `choices[].text` |
| prefill 实例的 `load_balance_method`（`auto`） | `follow_bootstrap_room` | `python/sglang/srt/arg_groups/serving_hook.py:322` |
| decode 侧选 prefill DP rank | `bootstrap_room % prefill_info.dp_size` | `python/sglang/srt/disaggregation/decode.py:1152` |
| 路由冲突的报错 | 文本含 `follow_bootstrap_room conflict: dispatched to dp_rank` | `python/sglang/srt/disaggregation/common/conn.py:3222` |
| decode radix cache 加 attention DP 的警告 | `EXPERIMENTAL: Decode radix cache with DP attention.` | `python/sglang/srt/arg_groups/pd_disaggregation_hook.py:139` |

**测试方法**：裁层模型

**覆盖范围**：PD 分离 × attention DP；prefill 与 decode 实例都开 attention DP；`follow_bootstrap_room` 与 `auto`。

**无法覆盖**：无

## 16 DP 与投机解码

**一句话**：在 NPU 2 卡、裁层 MLA 类模型、`--tp-size 2 --attn-dp-size 2 --enable-dp-lm-head --speculative-algorithm NEXTN --speculative-eagle-topk 1` 下，输出与不开投机解码时逐 token 相同（temperature=0），至少一个请求的 `spec_accept_length` 大于 1；`--speculative-algorithm` 为 `STANDALONE`、`DFLY`、`NGRAM`、`UNO` 时与 attention DP 同开启动报错；否则草稿模型的 TP 组或宽度选错，回答错但不报错。

**测什么**：`resolve_draft_parallel_layout`：EAGLE3、DFLASH 与非 MoE 的 DSpark 为 `SINGLE_GROUP`，attention DP 开启时草稿用独立的 draft attention 组（`attn_tp_group`，CP 且无 attention DP 时用 `tp`）；STANDALONE、DFLY、NGRAM、UNO 拒绝 attention DP；DSpark 在 attention DP 下要求 `--enable-dp-lm-head`（无 NPU 例外）；DFLASH 的 attention DP 检查在 NPU 上被外层条件跳过（`cfg.device != "npu"`）；草稿带量化 lm_head 时要求 `draft_tp_size == 1`。

**为什么观测**：attention DP 下每个 DP 组只跑自己的批，草稿模型也按组独立跑；草稿组或宽度选错，验证步骤会接受错的候选。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 输出文本（temperature=0） | 与不开投机解码时逐 token 相同 | 响应的 `choices[].text` |
| `spec_accept_length` | 至少一个请求大于 1 | `python/sglang/srt/entrypoints/openai/protocol.py:439` |
| 草稿布局 | attention DP 下草稿用独立组、`attn_tp_size` 为该组宽度 | `python/sglang/srt/speculative/draft_parallel.py:58` |
| 拒绝文本 | `Currently standalone speculative decoding does not support dp attention.`；`DFLY does not support DP attention, PP or CP.`；`Currently ngram speculative decoding does not support dp attention.`；`UNO does not support DP attention or context parallelism.` | `python/sglang/srt/arg_groups/speculative_hook.py:1701` `python/sglang/srt/arg_groups/speculative_hook.py:564` `python/sglang/srt/arg_groups/speculative_hook.py:2037` `python/sglang/srt/arg_groups/speculative_hook.py:744` |
| DSpark 的 attention DP 要求 | `DSpark with dp attention requires --enable-dp-lm-head.` | `python/sglang/srt/arg_groups/speculative_hook.py:914` |

**测试方法**：裁层模型

**覆盖范围**：attention DP × NEXTN/EAGLE；拒绝的算法（STANDALONE、DFLY、NGRAM、UNO）；DSpark 的 `--enable-dp-lm-head` 要求；草稿独立组。

**无法覆盖**：无

## 17 DP 与 LoRA

**一句话**：在 NPU 2 卡、裁层 GQA 类模型、`--tp-size 2 --attn-dp-size 2` 加 pinned LoRA adapter 下，带 adapter 的输出与 `--tp-size 2` 不开 attention DP、加载同一 adapter 的基线逐 token logprob 最大差小于 1e-3；`--tp-size 4 --attn-dp-size 2`（`attn_tp_size = 2`）加 adapter、`--lora-backend triton_v2` 加 attention DP、非 pinned adapter 三种配置启动报错；否则 LoRA 权重分片错位，回答错但不报错。

**测什么**：`LoRAManager` 在 attention DP 下要求 `attn_tp_size == 1` 且 `attn_cp_size == 1`（即 `--attn-dp-size == --tp-size`）；adapter 必须 pinned；`triton_v2` 后端不支持 attention DP；不支持的 LoRA 后端拒绝 DP attention；LoRA 缓冲按有效 TP 宽度取（attention 投影用 `attn_tp_size`、路由 MoE 专家用 `moe_tp_size`、其它用 `tp_size`）。

**为什么观测**：LoRA 的 A/B 矩阵按模块所在层的宽度切；attention DP 改变 attention 的宽度，缓冲宽度取错或 adapter 跨组不一致，输出静默偏离。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 与不开 attention DP 的同 adapter 基线小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| attention DP 下 `attn_tp_size != 1` 或 `attn_cp_size != 1` | 报错含 `LoRA with DP attention requires --attn-dp-size equal to --tp-size` | `python/sglang/srt/lora/lora_manager.py:117` |
| 非 pinned adapter | assert `DP-attention LoRA requires pinned adapters` | `python/sglang/srt/lora/lora_manager.py:383` |
| `--lora-backend triton_v2` 加 attention DP | 报错 `--lora-backend triton_v2 does not yet support DP-attention with --attn-dp-size > 1` | `python/sglang/srt/arg_groups/lora_hook.py:29` |
| 不支持 DP attention 的后端 | 报错含 `does not support DP attention` | `python/sglang/srt/lora/lora_manager.py:145` |

**测试方法**：裁层模型

**覆盖范围**：LoRA × attention DP（`attn_dp_size == tp_size`、pinned adapter）；拒绝分支（`attn_tp_size > 1`、`triton_v2`、非 pinned）。

**无法覆盖**：无

## 18 DP 与 HiCache

**一句话**：在 NPU 2 卡、裁层 MLA 类模型、`--tp-size 2 --attn-dp-size 2`（不启用 DCP）、开启 HiCache 主机池下，KV 换出到主机再换回后 prefill 的逐 token logprob 与不开 attention DP 的基线最大差小于 1e-3，存储配置按 `attn_tp_rank`/`attn_tp_size` 生成并带 `dp_rank = attn_dp_rank`、每个 DP 组有自己的前缀树；否则换回的 KV 来自别的 DP 组或别的 rank，回答错但不报错。

**测什么**：`HiCacheController._generate_storage_config`：attention DP 时用 `attn_tp_rank`/`attn_tp_size` 并设 `dp_rank = attn_dp_rank`，否则用 `tp_rank`/`tp_size`、`dp_rank = 0`；`HiCacheStorageConfig.dp_rank` 字段；通用 key 后缀只拼模型名、TP、PP、CP、DCP，不带 `dp_rank`；每个调度器各自建 `tree_cache` 与其 HiCache controller，前缀树同步用 `get_dp_tp_group()`（attention DP 下是本 attention-TP 组）。

**为什么观测**：attention DP 下每个 DP 组只存自己批次的 KV 与前缀；存储配置或前缀树分组错，换回时会混入别的组的 KV。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| 存储配置的 `dp_rank` | attention DP 时等于 `attn_dp_rank`，否则 0 | `python/sglang/srt/managers/cache_controller.py:965` |
| 存储配置的 `tp_rank`、`tp_size` | attention DP 时为 `attn_tp_rank`、`attn_tp_size` | `python/sglang/srt/managers/cache_controller.py:963` |
| `HiCacheStorageConfig.dp_rank` 字段 | 存在，注释说明 attention DP 下 `tp_rank` 是组内 rank、由 `dp_rank` 区分 | `python/sglang/srt/mem_cache/hicache_storage.py:42` |
| 每调度器自己的前缀树 | 各自建 `tree_cache` 与 HiCache controller | `python/sglang/srt/managers/scheduler.py:1388` |

**测试方法**：裁层模型

**覆盖范围**：HiCache 主机池 × attention DP（MLA 类）；只开 attention DP，不同时启用 DCP。NPU 不支持 DCP 与 HiCache 组合，不在本用例范围。

**无法覆盖**：无

## 19 DP 与 PCP

**一句话**：在 NPU 4 卡、裁层 DSA 类模型（走普通 PCP 布局，不使用 CP-TP 组共享模型，也不是 DeepSeek V4.1）、`--tp-size 4 --attn-dp-size 2 --attn-cp-size 2 --enable-prefill-cp --cp-strategy interleave` 下，逐 token logprob 与 `--tp-size 4 --attn-cp-size 2 --enable-prefill-cp --cp-strategy interleave`（`attn_dp_size=1`）的基线最大差小于 1e-3；`tp_size` 不被 `attn_dp_size * attn_cp_size` 整除时启动 assert 失败，`--dcp-size > 1` 与 `--enable-prefill-cp` 同开启动报错，NPU 上 DeepSeek V4.1 的 prefill CP 与 attention DP 互斥；否则 rank 布局或组划分错，回答错但不报错。

**测什么**：`tp_size % attn_cp_size == 0` 与 `tp_size % (attn_dp_size * attn_cp_size) == 0` 的断言；rank 布局 `(dp, cp, tp)` 与 `attn_dp_rank` 的派生；`_ATTN_CP` 与 `_ATTN_TP` 组的建法；`--enable-prefill-cp` 要求显式 `--cp-strategy`；`--dcp-size > 1` 与 `--enable-prefill-cp` 互斥；NPU 上 DeepSeek V4.1 的 prefill CP 与 attention DP 互斥。CP-TP 组共享要求 `attn_cp_size == tp_size`，与 attention DP 不能同时成立，其 `moe_dp_size > 1` 门控在 9 覆盖。

**为什么观测**：attention DP 与 attention CP 都切分 attention 组，二者与 TP 的整除关系以及 `_ATTN_CP`/`_ATTN_TP` 组的建法决定每个 rank 的组归属；组切错，KV 收集与 attention 的行布局就错位。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| attention-CP 的整除 | `tp_size % attn_cp_size == 0` | `python/sglang/srt/arg_groups/parallel_hook.py:152` |
| 整除断言 | `tp_size must be divisible by attn_dp_size * attn_cp_size` | `python/sglang/srt/arg_groups/parallel_hook.py:155` |
| DCP 与 prefill CP 互斥 | `--dcp-size > 1 does not support --enable-prefill-cp.` | `python/sglang/srt/arg_groups/parallel_hook.py:435` |
| prefill CP 缺少策略 | 报错 `--cp-strategy must be set when --enable-prefill-cp is enabled.` | `python/sglang/srt/arg_groups/parallel_hook.py:144` |
| NPU DeepSeek V4.1 的 prefill CP 与 attention DP | 报错含 `DeepSeek-V4.1 prefill CP on NPU requires --attn-dp-size 1` | `python/sglang/srt/arg_groups/deepseek_v4_hook.py:356` |

**测试方法**：裁层模型

**覆盖范围**：普通 PCP 布局的 DSA 类模型 × attention DP（`attn_dp_size=2` 对 `attn_dp_size=1` 基线）；`cp_strategy=interleave`；整除失败、DCP+PCP 互斥、DeepSeek V4.1 NPU 门控。CP-TP 组共享要求 `attn_cp_size == tp_size`，与 attention DP 不能同开，不在本用例；其拒绝 `moe_dp_size > 1` 的启动门控在 9 覆盖。

**无法覆盖**：无

## 20 DP 与 EP

**一句话**：在 NPU 2 卡、裁层 MLA 类 MoE 模型、`--tp-size 2 --attn-dp-size 2 --ep-size 2 --moe-a2a-backend ascend_ops` 下，逐 token logprob 与 `--tp-size 2 --ep-size 2 --moe-a2a-backend ascend_ops`（`attn_dp_size=1`）的基线最大差小于 1e-3；否则 attention DP 与 EP 之间的 token 分发或归并算错，回答错但不报错。

**测什么**：`is_moe_input_scattered_across_dp_ranks()` 在 a2a backend 非 none 时为真；`MoeRowTransport` 的 `_use_tp_moe_gather` 在 a2a 非 none 时为假（专家输入留在 DP 本地行）；`_use_tp_attn_a2a_scatter` 在 `attn_tp_size > 1` 且 a2a 非 none 时为真；`ascend_ops` 把 `ep_size` 调成 `tp_size`；`require_mlp_tp_gather()` 在 attention DP 下默认返回 True（`moe_dense_tp_size` 为 None、未开 `--enable-dp-lm-head` 或 a2a 为 none）；`moe_dp_size` 与 `ep_size` 的约束。

**为什么观测**：attention DP 与 EP 同时存在时，attention 按 DP 组切、MoE 按 EP 组切专家；token 在两组之间是否收集/分发由后端决定，选错路径结果静默偏离。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| 专家输入是否按 DP 本地行 | `is_moe_input_scattered_across_dp_ranks()` 为真 | `python/sglang/srt/layers/moe/utils.py:1104` |
| `ascend_ops` 的 EP 宽度 | 被调成 `tp_size` | `python/sglang/srt/arg_groups/overrides.py:2412` |
| `require_mlp_tp_gather` | attention DP 下默认 True | `python/sglang/srt/layers/dp_attention.py:1644` |
| attention DP 下 MoE 的 token 切片 | a2a 非 none 且 `attn_tp_size > 1` 时按 attention-TP 切片 | `python/sglang/srt/models/deepseek_common/moe_transport.py:173` |

**测试方法**：裁层模型

**覆盖范围**：attention DP × EP（`ascend_ops`）；a2a 非 none 的 MoE 路径。

**无法覆盖**：无

## 21 多节点 attention DP

**一句话**：在 NPU 2 节点 × 8 卡、裁层 MLA 类模型、`--tp-size 16 --attn-dp-size 2 --nnodes 2` 下，服务能启动（多节点原生 DP 被拒、attention DP 允许），每个节点持有连续的 TP rank 区间，逐 token logprob 与单节点 `--tp-size 8 --attn-dp-size 2` 的基线最大差小于 1e-3；否则节点间 rank 映射或组划分错，回答错但不报错。

**测什么**：`--dp-size > 1` 与多节点互斥、attention DP 允许跨节点；`tp_size_per_node = tp_size // nnodes_per_tp_group`，节点按 `node_rank % nnodes_per_tp_group` 拿连续的 TP rank 区间；rank 布局 `(dp, cp, tp)` 与 `attn_dp_rank` 的派生；`(tp_size * pp_size) % nnodes == 0` 的启动校验。

**为什么观测**：attention DP 跨节点时，节点内的 TP rank 区间决定哪些 rank 组成一个 DP 组；区间算错，DP 组会跨到别的 rank 上。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 与单节点 `--tp-size 8 --attn-dp-size 2` 的基线小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| 每节点的 TP rank 区间 | 从 `tp_size_per_node * (node_rank % nnodes_per_tp_group)` 起连续 `tp_size_per_node` 个 | `python/sglang/srt/managers/data_parallel_controller.py:756` |
| 启动校验 | `tp_size must be divisible by number of nodes`（`(tp_size * pp_size) % nnodes != 0`） | `python/sglang/srt/arg_groups/validation_hook.py:424` |
| 原生 DP 多节点拒绝 | `multi-node data-parallel replicas are not supported; use attention DP` | `python/sglang/srt/arg_groups/validation_hook.py:487` |

**测试方法**：裁层模型

**覆盖范围**：多节点 attention DP（2 节点 × 8 卡、TP=16、attention DP=2）。

**无法覆盖**：无

## 22 DP 与 DCP 结果等价（Q 投影复制开/关）

**一句话**：在 NPU 4 卡、裁层 DSA 类 MLA 模型（`q_b_proj`/`q_proj` 与 `w_kc` 为 BF16/FP16、不量化）、`--tp-size 4 --attn-dp-size 2 --dcp-size 2 --dcp-comm-backend a2a` 下，开 DCP 的逐 token logprob 与 `--tp-size 4 --attn-dp-size 2`（`dcp_size=1`）的基线最大差小于 1e-3，`--dcp-replicate-q-proj` 与 `--no-dcp-replicate-q-proj` 两条路径的输出也一致；`attn_tp_size % dcp_size != 0` 时启动报错；否则 DCP 组越出 attention-TP 或 Q 投影复制路径算错，回答错但不报错。

**测什么**：`dcp_enabled` 由 `dcp_size > 1` 解析；DCP 组是 TP 组内连续 `dcp_size` 个 rank 的切片，attention DP 下必须完整落在每个 attention-TP 组内（`attn_tp_size % dcp_size == 0`）；`--dcp-comm-backend a2a` 下比对开/关 DCP；`--dcp-replicate-q-proj` 启动时把 `q_b_proj`/`w_kc` 的 attention-TP 分片收成完整权重，decode 时由各 DCP rank 本地计算完整 query，`--no-dcp-replicate-q-proj` 走每层 query all-gather；Q 投影复制的默认值由模型和通信后端决定（DeepSeek 3.2/GLM 5 这类 DSA 模型在 a2a/fi_a2a 下默认开），显式开关覆盖默认；Q 投影复制只允许 `a2a`/`fi_a2a` 且要求 `dcp_size > 1`；NPU 上非 DSA 模型若开启 `SGLANG_NPU_USE_MLAPO` 会跳过 replicated Q 准备，用例保持该环境变量默认关闭。

**为什么观测**：attention DP 先把 TP 组切成多个独立的 attention 组，DCP 只能在这些组内继续切 decode 维度；Q 投影复制是按通信后端和模型默认开启的分支，组边界或权重收集范围错，输出会静默偏离。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| `/server_info` 的 `dcp_size`、`attn_dp_size` | 2、2 | `python/sglang/srt/server_args.py:377` |
| Q 投影复制准备日志（开 DCP 且开 Q 复制时） | `dcp_replicate_q_proj: prepared full-head Q weights for N MLA layers`，且 N 大于 0 | `python/sglang/srt/model_executor/model_runner.py:1511` |
| Q 投影复制的默认值 | DeepSeek 3.2/GLM 5 这类 DSA 模型在 a2a/fi_a2a 下默认开 | `python/sglang/srt/arg_groups/model_overrides/deepseek_v2.py:153` |
| `--no-dcp-replicate-q-proj` 分支 | `is_dcp_q_replicate_phase` 为假，走逐层 query all-gather | `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py:294` |
| DCP 组越出 attention-TP | 报错含 `Decode context parallelism must nest inside one attention-TP group` | `python/sglang/srt/arg_groups/parallel_hook.py:174` |
| Q 投影复制的启动校验 | `--dcp-replicate-q-proj` 要求 `dcp_size > 1`，且通信后端为 `a2a` 或 `fi_a2a` | `python/sglang/srt/arg_groups/parallel_hook.py:451` `python/sglang/srt/arg_groups/parallel_hook.py:454` |

**测试方法**：裁层模型

**覆盖范围**：attention DP（`--tp-size 4 --attn-dp-size 2`）× DCP（`--dcp-size 2`，`attn_tp_size=2`）；默认 Q 投影复制、显式开、显式关；prefill 与 decode；DCP 嵌套整除失败门控。Q 投影复制的受益路径在 decode 阶段生效，因此额外对比 decode 逐 token logprob。

**无法覆盖**：整网精度（兜底）

## 定位工具

- 服务退出或请求没全部完成：先看启动日志里的报错文本，对照本文件各条的启动报错行。
- 不确定请求落到哪个 DP 组：看响应的 `meta_info["dp_rank"]`（`python/sglang/srt/managers/tokenizer_manager.py:4934`）；看 `/v1/loads` 的各 rank 负载（`python/sglang/srt/entrypoints/v1_loads.py:111`）；看 `/server_info` 的 `dp_size`、`attn_dp_size`、`enable_dp_attention`（`python/sglang/srt/server_args.py:377`）。
- logprob 差超阈值：先确认 `/server_info` 的 DP 字段与启动值一致；再对比开和关 DP 的逐 token logprob，找第一个分歧 token；attention DP 下先看 `attn_tp_size`（`python/sglang/srt/runtime_context.py:79`）与 `global_num_tokens_cpu`（`python/sglang/srt/managers/scheduler_components/dp_attn.py:350`）。
- 行序或计数排查：看 `get_dp_local_info` 的 `dp_local_start_pos` / `dp_local_num_tokens`（`python/sglang/srt/layers/dp_attention.py:670`）、`DpPaddingMode.get_dp_padding_mode`（`python/sglang/srt/layers/dp_attention.py:190`）与 `global_dp_buffer_len`（`python/sglang/srt/model_executor/forward_batch_info.py:2106`）。
- 空组或死锁排查：看空的 DP 组是否被造了 idle 批（`python/sglang/srt/managers/scheduler_components/dp_attn.py:934`）与 `forward_mode`（`python/sglang/srt/managers/schedule_batch.py:1321`）。
- DCP 排查：看启动日志 `dcp_replicate_q_proj: prepared full-head Q weights for %d MLA layers`（`python/sglang/srt/model_executor/model_runner.py:1511`）；对比 `--dcp-replicate-q-proj` 与 `--no-dcp-replicate-q-proj` 两条路径，并核对 DCP 组必须位于 attention-TP 组内（`python/sglang/srt/arg_groups/parallel_hook.py:173`）。
