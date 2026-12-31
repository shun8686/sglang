# TP：检查点

> 范围：NPU（Ascend）上的 tensor parallelism（`--tp-size`）；单体服务，以及 PD 分离的 prefill 实例和 decode 实例内部（两个实例跨实例的 KV 传输不在本报告内）；四类模型路径（GQA 类、MLA 类、DSA 类、DeepSeek V4 系列），MoE 层单独算一条路径。
> 代码版本：提交 `9a3e407e21`。
> 每条检查点七段：一句话、测什么、为什么观测、可观测指标、测试方法、覆盖范围、无法覆盖。汇总表和前置条件见 `summary.md`。

## 术语

| 词 | 含义 |
|---|---|
| TP | tensor parallelism，张量并行；把权重和注意力头分到多个 rank 上，每个 rank 算一部分再合并；命令行开关是 `--tp-size`（别名 `--tensor-parallel-size`） |
| TP 宽度 | `tp_size`，参与 TP 的卡数 |
| rank r | TP 组内的序号，从 0 开始 |
| attention-TP 宽度 | `attn_tp_size = tp_size // attn_dp_size // attn_cp_size`；没有 attention DP 和 CP 时等于 `tp_size` |
| 按输出维切分的线性层 | `ColumnParallelLinear`：权重按输出维切成 TP 份，每 rank 算一个输出分片 |
| 按输入维切分的线性层 | `RowParallelLinear`：权重按输入维切成 TP 份，每 rank 算局部和，再 all-reduce 求和 |
| all-reduce | 各 rank 的张量按元素求和，结果每个 rank 都有完整一份 |
| all-gather | 把各 rank 的张量按 rank 顺序拼成完整一份 |
| reduce-scatter | 各 rank 先按元素求和，再各取 1/TP 份的结果 |
| query 头 / KV 头 | 注意力里 Q 和 K/V 的头数 |
| GQA | Grouped-Query Attention，KV 头数少于 query 头数 |
| MLA | Multi-head Latent Attention，DeepSeek 系列的压缩 KV 注意力 |
| DSA | DeepSeek Sparse Attention，带 indexer 的稀疏注意力；DeepSeek V3.2、GLM DSA 属于这一类 |
| indexer | DSA 类模型里给每个 query 选 top-k 位置的模块 |
| MoE | Mixture of Experts，混合专家 |
| 专家 | MoE 里的一个前馈子网络 |
| EP | expert parallelism，专家并行；把专家分到多个 rank 上，开关是 `--ep-size` |
| MoE-TP 宽度 | `moe_tp_size = tp_size // moe_ep_size // moe_dp_size`，每个专家内部中间维切分的份数 |
| shared expert | MoE 里每个 token 都会走的专家 |
| 词表切分 | embedding 和 LM head 把词表按区间分给各 rank |
| logits | LM head 输出、采样前的打分向量 |
| 行 | KV 池里的物理行，一行存一个 token 的 KV |
| HiCache | 分层缓存：设备池、主机池、外部存储三级 |
| HCCL | Ascend 上的集合通信库，`torch.distributed` 的 NPU 后端 |

## 1 GQA 类结果等价

**一句话**：在 NPU 2 卡、裁层的 GQA 类模型、`--tp-size 2` 下，同一批请求的 prefill 与 decode 逐 token logprob 与 `--tp-size 1` 的基线最大差小于 1e-3（temperature=0 时文本逐 token 相同）；否则 query 头切分、按输入维切分的线性层 all-reduce、词表收集任一处算错，回答错但不报错。

**测什么**：GQA 类的 query 头按 TP 切分、KV 头切分或复制、按输入维切分的线性层 all-reduce、embedding 与 LM head 的词表收集，合起来等于不分片的计算。

**为什么观测**：TP 下每个 rank 只算一部分头或词表，结果要经 all-reduce 与 all-gather 合回完整一份；索引或归约错一处，结果静默偏离，服务不报错。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| 生成文本（temperature=0） | 与基线逐 token 相同 | 响应的 `choices[].text` |
| `/server_info` 的 `tp_size` | 2 | `python/sglang/srt/entrypoints/server_utils.py:216` |
| 全部请求完成、服务未退出 | 是 | 服务进程返回码 |

**测试方法**：裁层模型

**覆盖范围**：GQA 类 dense 模型；单请求和多请求批；prefill 与 decode；有无前缀。

**无法覆盖**：整网精度（兜底）

## 2 MLA 类结果等价

**一句话**：在 NPU 2 卡、裁层的 MLA 类模型、`--tp-size 2` 下，prefill 与 decode 的逐 token logprob 与 `--tp-size 1` 的基线最大差小于 1e-3；否则 query 头按 attention-TP 切分、latent KV 复制或输出投影归并算错，回答错但不报错。

**测什么**：query 头按 `attn_tp_size` 切分；`kv_a_proj_with_mqa` 等用 `ReplicatedLinear`、latent KV 每个 rank 一份；MLA 的 query 头补齐到 2 的幂；按输入维切分的 `o_proj` 归并。

**为什么观测**：MLA 的 latent KV 在 rank 间复制、query 头才切分；复制错了或补齐的头数不对，注意力看到的头数或结果就与单卡不同。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| 每 rank 的 query 头数 `num_local_heads` | `num_heads // attn_tp_size` | `python/sglang/srt/models/deepseek_v2.py:2498` |
| KV 池的 latent 头数 | 1（`k_buffer` 的倒数第二维是 1） | `python/sglang/srt/hardware_backend/npu/memory_pool_npu.py:1177` |
| MLA 的 query 头补齐 | `q_head_num_padding` 是 `[1, 2, 4, 8, 16, 32, 64, 128]` 中第一个不小于 `tp_q_head_num` 的数 | `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py:675` |

**测试方法**：裁层模型

**覆盖范围**：MLA 类（DeepSeek V2/V3 系列）；prefill 与 decode；有无前缀。

**无法覆盖**：整网精度（兜底）

## 3 DSA 类结果等价

**一句话**：在 NPU 2 卡、裁层的 DSA 类模型、`--tp-size 2` 下，prefill 与 decode 的逐 token logprob 与 `--tp-size 1` 的基线最大差小于 1e-3；否则 NPU 上 indexer 的 query 按 token 行切分、按请求切分或 top-k 收集算错，回答错但不报错。

**测什么**：DSA 的 indexer 头不按 TP 切（`ReplicatedLinear`）；NPU 上 prefill 的 indexer query 按 token 行切分（`plan_indexer_query_shard`），decode 的 indexer 按请求切分（`requests_per_rank = (batch_size + tp_size - 1) // tp_size`），切出的 top-k 经 `attn_tp_all_gather_into_tensor` 拼回。

**为什么观测**：DSA 在 NPU 上不切 indexer 头而切 query 行或请求，top-k 的行序或行数差一处就错位；指数打分本身对全量 KV，切错了不会报错。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| 启动日志 | `DSA indexer query sharding is active: prefill indexer queries split across attn_tp_size=2` | `python/sglang/srt/layers/attention/dsa/dsa_npu_indexer.py:302` |
| decode 的 indexer 按请求切分 | `use_decode_indexer_request_shard` 为真 | `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py:458` |
| top-k 收集后的行数 | `rows * tp_size` | `python/sglang/srt/layers/attention/dsa/dsa_npu_indexer.py:242` |

**测试方法**：裁层模型

**覆盖范围**：DSA 类（DeepSeek V3.2、GLM DSA）；prefill 与 decode；有无前缀。

**无法覆盖**：整网精度（兜底）

## 4 DeepSeek V4 系列结果等价

**一句话**：在 NPU 2 卡、裁层的 DeepSeek V4 模型、`--tp-size 2` 下，prefill 与 decode 的逐 token logprob 与 `--tp-size 1` 的基线最大差小于 1e-3；否则 query 头切分、kernel 头数补齐或 indexer 复制算错，回答错但不报错。

**测什么**：`_dsv4_q_head_num = num_attention_heads // attn_tp_size`、KV 恒为 1 个 latent 头；`MQALayer._kernel_num_heads` 的 64 头补齐与输出切片；V4.1 在 arch35 上要求每个 rank 64 个 query 头；indexer 投影在 rank 间复制。

**为什么观测**：V4 的 query 头按 attention-TP 切、KV 在 rank 间复制；kernel 头数要求 2 的幂与 64 的约束，补错了结果静默偏离。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| `_dsv4_q_head_num` | `num_attention_heads // attn_tp_size` | `python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:3275` |
| 每 rank 的 KV 头数 | 1（V4 MQA / latent） | `python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:3276` |
| V4.1 加 arch35 的 query 头数 | 每个 rank 64，否则启动报错含 `DeepSeek-V4.1 on NPU needs all 64 query heads on every rank` | `python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:3338` |

**测试方法**：裁层模型

**覆盖范围**：DeepSeek V4 与 V4.1；prefill 与 decode；有无前缀。

**无法覆盖**：整网精度（兜底）

## 5 MoE 类在 TP 下的结果等价

**一句话**：在 NPU 2 卡、裁层的 MoE 类模型、`--tp-size 2 --moe-a2a-backend none` 下，prefill 与 decode 的逐 token logprob 与 `--tp-size 1` 的基线最大差小于 1e-3；否则专家中间维的 TP 切分或专家输出的归并算错，回答错但不报错。

**测什么**：`FusedMoE` 按 `moe_tp_size` 切 `intermediate_size`（w13 沿中间维行切、w2 沿中间维列切）；gate 权重完整复制、每个 rank 各算一遍；NPU 的 no-A2A 路径每个 rank 按全专家范围路由，末尾做专家输出归并；shared expert 的加法和归并顺序。

**为什么观测**：TP 下每个 rank 只算每个专家的一部分中间维，结果要 all-reduce 求和；中间维整除、路由或归并错一处，MoE 输出静默偏离。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| `intermediate_size_per_partition` | `intermediate_size // moe_tp_size` | `python/sglang/srt/layers/moe/fused_moe_triton/layer.py:558` |
| 中间维不被 `moe_tp_size` 整除 | 启动时 assert 失败（无报错文本） | `python/sglang/srt/layers/moe/fused_moe_triton/layer.py:557` |
| 专家输出归并 | EP 与 MoE-TP 都大于 1 且 `moe_dp_size == 1` 时合并成一次 TP all-reduce | `python/sglang/srt/layers/moe/utils.py:1232` |

**测试方法**：裁层模型

**覆盖范围**：MoE 类（Qwen3-MoE、DeepSeek MoE）；TP 加 `--moe-a2a-backend none`；shared expert 开和关。

**无法覆盖**：整网精度（兜底）

## 6 词表不整除时的补齐与 logits 收集

**一句话**：在 NPU 2 卡、裁层的 GQA 类模型、`--tp-size 2` 且 `vocab_size` 不能被 TP 整除（例如 100）时，服务能启动，逐 token logprob 与 `--tp-size 1` 的基线最大差小于 1e-3；否则词表补齐或 logits 收集错位，回答错但不报错。

**测什么**：`padding_size` 的补齐（`pad_vocab_size(org_vocab_size, padding_size) % tp_size != 0` 时 `padding_size *= tp_size`）；每 rank 的词表行数 `num_embeddings_padded // tp_size`；embedding 对越界 id 先映射到 0 再清零；LM head 的 logits 经 all-gather 后截回 `vocab_size`。

**为什么观测**：词表被切成连续区间，越界 id 只能靠 mask 清零；补齐长度或收集顺序错一处，logits 的列就对不上词表。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| `num_embeddings_padded % tp_size` | 等于 0 | `python/sglang/srt/layers/vocab_parallel_embedding.py:292` |
| 每 rank 的词表行数 | `num_embeddings_padded // tp_size` | `python/sglang/srt/layers/vocab_parallel_embedding.py:346` |
| 收集后的 logits 宽度 | 截到 `vocab_size` | `python/sglang/srt/layers/logits_processor.py:2158` |

**测试方法**：裁层模型

**覆盖范围**：词表不能被 `tp_size` 整除；`tp_size` 不整除 64 时的 `padding_size *= tp_size` 分支（如 TP=3，可选，需 3 卡）；embedding 与 LM head。

**无法覆盖**：无

## 7 头数边界：KV 头复制、Q 头不整除

**一句话**：在 NPU 2 卡、裁层 GQA 类模型下，KV 头数小于 TP 宽度（如 1 头、TP=2）时每 rank 保留 1 个 KV 头、`num_kv_head_replicas = tp_size // total_num_kv_heads`，输出与 `--tp-size 1` 的基线一致；query 头数或 KV 头数不被 TP 整除时启动失败，报错文本为 `{} is not divisible by {}`；否则复制偏移或断言漏检，回答错但不报错。

**测什么**：`init_tp_attention_heads` 的 query 头整除断言、KV 头两条分支（`>= tp_size` 时整除、`< tp_size` 时复制）；`QKVParallelLinear` 的 `num_kv_head_replicas` 与权重加载分片号 `kv_tp_rank // num_kv_head_replicas`；各 rank 的 KV 池取 `max(1, total // tp)` 个头。

**为什么观测**：KV 头少于 TP 时多个 rank 共用同一组 KV 头，权重加载偏移错了就会读到别的头；不整除的模型只在构造时报错。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| query 头或 KV 头不整除 | 启动 assert 失败，文本 `{} is not divisible by {}` | `python/sglang/srt/distributed/utils.py:71` |
| `num_kv_head_replicas` | `divide(kv_tp_size, self.total_num_kv_heads)` | `python/sglang/srt/layers/linear.py:1152` |
| 每 rank 的 KV 头数 | `max(1, total_num_kv_heads // tp_size)` | `python/sglang/srt/layers/radix_attention.py:74` |
| KV 头复制的权重分片号 | `kv_tp_rank // num_kv_head_replicas` | `python/sglang/srt/layers/linear.py:1510` |

**测试方法**：裁层模型

**覆盖范围**：KV 头小于 TP 的复制路径；KV 头不小于 TP 的整除路径；query 头不整除的报错路径；TP=1。

**无法覆盖**：无

## 8 线性层与 embedding 的权重分片与前向（CPU 串联）

**一句话**：在 CPU 2 进程、真实 gloo 组下，用生产接口构造 `ColumnParallelLinear`、`RowParallelLinear`、`QKVParallelLinear`、`VocabParallelEmbedding`，加载同一份全量权重后每 rank 的权重等于全量权重对应切片，前向输出与单进程全量计算的最大差小于 1e-5；否则切分维度、复制偏移或 all-reduce 条件算错，服务里静默错位。

**测什么**：按输出维和按输入维切分的权重与 bias 形状；`QKVParallelLinear` 的 q 用 `tp_rank`、k/v 用 `kv_tp_rank // num_kv_head_replicas`；embedding 的连续区间与越界 id 清零；按输入维切分的线性层只在 rank 0 加 bias、只在 `reduce_results and tp_size > 1` 时 all-reduce；embedding 的 all-reduce 条件。

**为什么观测**：这一段是张量切分与集合通信，不需要 NPU 算子；用真实进程组能覆盖 all-reduce，又比起服务快。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 每 rank 权重与全量切片最大差 | 0 | `python/sglang/srt/layers/linear.py:489` |
| 前向输出与单卡参考最大差 | 小于 1e-5 | `python/sglang/srt/layers/linear.py:1817` |
| QKV 的 k/v 分片号 | `kv_tp_rank // num_kv_head_replicas` | `python/sglang/srt/layers/linear.py:1510` |
| embedding 的区间 | rank r 拥有 `[r*per, (r+1)*per)` | `python/sglang/srt/layers/vocab_parallel_embedding.py:67` |
| bias 只在 rank 0 加 | `bias_ = None if (tp_rank > 0 or self.skip_bias_add) else self.bias` | `python/sglang/srt/layers/linear.py:1766` |

**测试方法**：CPU 串联

**覆盖范围**：Column、Row、Merged、QKV、Vocab 四类层；bias；空输入；TP=1 不做 all-reduce。

**无法覆盖**：NPU 算子与通信（见 9）

## 9 NPU 串联：真实 HCCL 组上的集合通信

**一句话**：在 NPU 2 卡、真实 HCCL 组、不跑模型下，`GroupCoordinator` 的 `all_reduce`、`all_gather_into_tensor`、`reduce_scatter_tensor` 与 `attn_tp_all_gather` 的结果与 CPU 参考逐元素相同（最大差小于 1e-5），arch35 上 reduce-scatter 打出 `Arch35 ReduceScatter uses AllReduce + slice`；否则通信组或归约算子错，服务输出错但不报错。

**测什么**：`init_distributed_environment(backend="hccl")` → `publish_build_topology(tp_size=2)` → `initialize_model_parallel()` → `get_parallel().tp_group`；NPU 上 all-reduce 最终落到 `torch.distributed.all_reduce(input_, group=self.device_group)`；`attn_tp_all_gather` 的缓冲校验与按 256 MiB 分块；空 rank（0 行）。

**为什么观测**：NPU 上 custom all-reduce 默认关闭、pynccl 不创建，集合通信走 `torch.distributed` 的 HCCL 设备组；这条路径在服务里出错时不报错，只出错误结果。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 集合通信结果与 CPU 参考最大差 | 小于 1e-5 | `python/sglang/srt/distributed/parallel_state.py:1266` |
| arch35 的 reduce-scatter 日志 | `Arch35 ReduceScatter uses AllReduce + slice` | `python/sglang/srt/hardware_backend/npu/collectives.py:52` |
| 缓冲不符的报错 | 文本含 `Invalid Attention-TP AllGather buffers:` | `python/sglang/srt/hardware_backend/npu/collectives.py:99` |
| attn-TP all-gather 的 NPU 入口 | `_is_npu` 时走 `attn_tp_all_gather` | `python/sglang/srt/layers/dp_attention.py:1569` |

**测试方法**：NPU 串联

**覆盖范围**：all-reduce、all-gather、reduce-scatter；TP=2；空 rank；attn-TP gather 分块。

**无法覆盖**：无

## 10 NPU 图：decode 图与 prefill 可断图

**一句话**：在 NPU 2 卡、裁层 GQA 类模型、`--tp-size 2` 下，decode 图捕获前每个形状做两次 warmup、每次先 `synchronize` 再 `tp_group.barrier`，捕获后的图重放逐 token logprob 与 eager 最大差小于 1e-3；prefill 图只支持 `breakable`，传别的后端启动报错 `NPU prefill graph only supports 'breakable', got '{backend_name}'`；否则图里捕获了不一致的通信状态或引用旧计数，回答错但不报错。

**测什么**：NPU 的 decode 图后端固定是 `NPUCudaGraphBackend`（不看 `backend_name`）；prefill 图只接受 `BreakableNPUGraphBackend`；捕获前两次 warmup 的同步与 TP barrier；捕获上下文 `torch.npu.graph(...)`；图重放与 eager 的等价。

**为什么观测**：图里录的是通信和算子序列；各 rank 的捕获时刻不一致或计数写成固定值，重放时结果偏离但不报错。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 两次 warmup 每次都 `synchronize(); tp_group.barrier(); forward_fn()` | 是 | `python/sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py:437` |
| prefill 图后端报错 | `NPU prefill graph only supports 'breakable', got '{backend_name}'` | `python/sglang/srt/model_executor/runner_backend/utils.py:180` |
| 图重放与 eager 的 logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| 捕获上下文 | `torch.npu.graph(...)` 里跑完整 `forward_fn()` | `python/sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py:458` |

**测试方法**：裁层模型

**覆盖范围**：decode 图开和关；prefill 图禁用与 breakable；捕获与重放。

**无法覆盖**：无

## 11 attention DP 与 DP LM head 下的 TP

**一句话**：在 NPU 4 卡、裁层 GQA 类模型、`--tp-size 4 --attn-dp-size 2`（`attn_tp_size = tp_size // attn_dp_size // attn_cp_size = 2`）下，逐 token logprob 与 `--tp-size 4` 不开 attention DP 的基线最大差小于 1e-3，每 rank 的 `num_token_non_padded` 等于 `clamp(global - rank_offset, 0, tokens_per_rank)`；加 `--enable-dp-lm-head` 时 logits 只在 attention-TP 组内收集，结果同样一致；否则 attention-TP 组切错、DP all-gather 错位或计数不对，回答错但不报错。

**测什么**：`attn_tp_size` 的派生与 `(dp, cp, tp)` 的 rank 布局；attention-TP 组在 `attn_tp_size == tp_size` 时复用 TP 组、否则新建；DP all-gather（`attn_tp_size > 1` 时先填零、`attn_tp_reduce_scatter_tensor` 再 TP all-gather）；MoE 回程 reduce-scatter；每 rank 的 token 计数（eager 与图捕获、重放）；`--enable-dp-lm-head` 的词表切分与 `_gather_attn_tp_logits`（`vocab_size % attn_tp_size == 0` 与 `tensor_split` 两条分支）。

**为什么观测**：attention DP 把 TP 组再切成多个 attention-TP 副本，行号和 token 计数按副本切；副本边界或计数错一处，MoE 或注意力会读错有效行。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| `attn_tp_size` | 等于 `tp_size // attn_dp_size // attn_cp_size` | `python/sglang/srt/runtime_context.py:79` |
| attention-TP 组 | `attn_tp_size == tp_size` 时复用 `_TP`，否则每个 TP 组内按 `attn_tp_size` 连续切块 | `python/sglang/srt/distributed/parallel_state.py:3159` |
| DP all-gather 的分支 | `attn_tp_size > 1` 时先填零、`attn_tp_reduce_scatter_tensor` 再 TP all-gather | `python/sglang/srt/layers/dp_attention.py:843` |
| 每 rank 的 `num_token_non_padded` | `clamp(global - rank_offset, 0, tokens_per_rank)` | `python/sglang/srt/model_executor/forward_batch_info.py:381` |
| `--enable-dp-lm-head` 的 logits 收集 | `vocab_size % attn_tp_size == 0` 走 `all_gather_into_tensor`，否则走 `tensor_split` | `python/sglang/srt/layers/logits_processor.py:2032` |

**测试方法**：裁层模型

**覆盖范围**：attention DP 与 TP 同开；DP all-gather 的 MAX_LEN 路径；DP LM head；token 计数的 eager 与图两条路径。

**无法覆盖**：无

## 12 量化权重在 TP 下的切分

**一句话**：在 NPU 2 卡、裁层的量化模型（W8A8 int8、FP8 块量化、ModelSlim MXFP8 各一次）、`--tp-size 2` 下，逐 token logprob 与 `--tp-size 1` 的基线最大差小于 5e-3；FP8 块量化在 TP 分片后 `input_size_per_partition` 不被 `block_k` 整除或 `output_partition_size` 不被 `block_n` 整除时启动报错；否则权重或 scale 的 TP 分片错位，回答错但不报错。

**测什么**：FP8 块量化的 `block_k`、`block_n` 整除校验；ModelSlim W8A8 int8 的 `weight_scale`、`weight_offset` 随输出分片；ModelSlim MXFP8 未从 32 块边界开始时补齐、相邻 rank 共享 scale；NPU W8A8 的按输入维切分的线性层 bias 只在 rank 0 加；NPU MXFP8 的 K 维整除要求。

**为什么观测**：量化 scale 必须和权重分片对齐；块大小不整除或 scale 切错，量化值会静默偏移。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 5e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| FP8 按输入维切分的报错 | `Weight input_size_per_partition = ... is not divisible by weight quantization block_k = ...` | `python/sglang/srt/layers/quantization/fp8_utils.py:3984` |
| FP8 按输出维切分的报错 | `Weight output_partition_size = ... is not divisible by weight quantization block_n = ...` | `python/sglang/srt/layers/quantization/fp8_utils.py:4000` |
| NPU MXFP8 的 K 维报错 | 文本含 `NPU Ascend 950 MXFP8 linear requires K to be divisible by` | `python/sglang/srt/hardware_backend/npu/quantization/linear_utils.py:125` |

**测试方法**：裁层模型

**覆盖范围**：W8A8 int8、FP8 块量化、MXFP8。

**无法覆盖**：无

## 13 TP 与 EP 同开

**一句话**：在 NPU 2 卡、裁层的 MoE 类模型、`--tp-size 2 --ep-size 2 --moe-a2a-backend ascend_ops`（`moe_tp_size = 1`）下，逐 token logprob 与 `--tp-size 2 --ep-size 1` 的基线最大差小于 1e-3；NPU 上 `_MOE_EP` 是独立组、不与 `_TP` 共用；`--moe-a2a-backend none` 且 `--ep-size > 1` 时启动报错；否则专家放置或归并错，回答错但不报错。

**测什么**：`moe_tp_size = tp_size // moe_ep_size // moe_dp_size`；NPU 上 `_MOE_EP` 不复用 `_TP`；专家局部映射是连续块；EP 与 MoE-TP 的归并在满足条件时合并成一次 TP all-reduce；`ascend_ops` 的 alltoallv 要求专家数整除 EP，allgather 要求 TP=EP 且专家连续放置。

**为什么观测**：EP 切专家、TP 切专家内部，两种归约叠在一起；组选错或合并条件错，专家输出会重复加或漏加。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| `--moe-a2a-backend none` 加 EP>1 的报错 | 文本含 `Expert parallelism (ep_size > 1) is not supported on Ascend NPU with` | `python/sglang/srt/layers/moe/fused_moe_triton/layer.py:254` |
| `_MOE_EP = _TP` 的条件 | 只在非 NPU 上复用 | `python/sglang/srt/distributed/parallel_state.py:3312` |
| EP 与 MoE-TP 的归并 | `can_merge_post_experts_all_reduce()` 为真（EP>1、MoE-TP>1、`moe_dp_size == 1`） | `python/sglang/srt/layers/moe/utils.py:1232` |

**测试方法**：裁层模型

**覆盖范围**：TP 与 EP 同开（`ascend_ops`；`none` 的报错分支）；专家数整除；shared expert。

**无法覆盖**：无

## 14 TP 与 PP 同开

**一句话**：在 NPU 4 卡、裁层 GQA 类模型、`--tp-size 2 --pp-size 2` 下，逐 token logprob 与 `--tp-size 2 --pp-size 1` 的基线最大差小于 1e-3；每个 PP 段一个 TP 组（连续 rank 块），PP 组按 `world_size // pp_size` 跨步取 rank；否则段内 TP 组建错或段间传错，回答错但不报错。

**测什么**：`world_size == tp_size * pp_size`；TP 组是连续 rank 块（每段一个）；PP 组跨步取 rank；段间用 `pp_group.send_tensor_dict(..., async_send=True)` 传张量；PP 与 overlap schedule 互斥、PP 上的投机解码只允许非多层 EAGLE。

**为什么观测**：PP 段间按 rank 的跨步配对传张量；TP 组和 PP 组配错，段间会收到别的 rank 的中间结果。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| TP 组的 rank 列表 | 连续块（tp=2、pp=2 时是 `[0, 1]` 和 `[2, 3]`） | `python/sglang/srt/distributed/parallel_state.py:3042` |
| PP 组的 rank 列表 | 跨步（tp=2、pp=2 时是 `[0, 2]` 和 `[1, 3]`） | `python/sglang/srt/distributed/parallel_state.py:3376` |
| `world_size` 校验 | 不等于 `tp_size * pp_size` 时抛错，文本含 `world_size (`、`is not equal to`、`pipeline_model_parallel_size (` | `python/sglang/srt/distributed/parallel_state.py:3014` |
| PP 与调度、投机的互斥 | `Pipeline parallelism is not compatible with overlap schedule`；`Pipeline parallelism currently only supports EAGLE` | `python/sglang/srt/arg_groups/validation_hook.py:335` `python/sglang/srt/arg_groups/validation_hook.py:351` |

**测试方法**：裁层模型

**覆盖范围**：TP 与 PP 同开（pp=2、tp=2）；启动校验。

**无法覆盖**：无

## 15 TP 与投机解码同开

**一句话**：在 NPU 2 卡、裁层的 MLA 或 DSA 类模型、`--tp-size 2 --speculative-algorithm NEXTN --speculative-eagle-topk 1` 下，输出与不开投机解码时逐 token 相同（temperature=0），至少一个请求的 `spec_accept_length` 大于 1；否则草稿模型的 TP 组或宽度选错，回答错但不报错。

**测什么**：`resolve_draft_parallel_layout`（attention DP 开启或 CP 折叠时草稿用独立组、宽度为该组 `world_size`，否则沿用目标的 `attn_tp_size`）；`draft_attn_parallel_group`（CP>1 且 attention DP==1 时用 `tp`，否则用 `attn_tp`）；DFLASH 带量化草稿 lm_head 时只支持 `draft_tp_size == 1`；草稿 KV 池宽度取 `draft_parallel_layout.attn_tp_size`。

**为什么观测**：草稿模型可能比目标模型用更窄或更宽的 TP；两者行布局或宽度不一致时，验证步骤会接受错的候选，内容错但不报错。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 生成文本（temperature=0） | 与不开投机解码时逐 token 相同 | 响应的 `choices[].text` |
| `spec_accept_length` | 至少一个请求大于 1 | `python/sglang/srt/entrypoints/openai/protocol.py:439` |
| 草稿布局 | 不用独立组时 `tp_group` 为 None、`attn_tp_size` 等于目标的 `attn_tp_size` | `python/sglang/srt/speculative/draft_parallel.py:62` |
| DFLASH 量化草稿的报错 | `DFLASH with a quantized draft lm_head is only supported at draft_tp_size=1, got draft_tp_size=...` | `python/sglang/srt/speculative/dflash_worker_v2.py:384` |

**测试方法**：裁层模型

**覆盖范围**：NEXTN / EAGLE top-k 1；DFLASH；attention DP 下草稿用独立组。

**无法覆盖**：无

## 16 TP 与 LoRA 同开

**一句话**：在 NPU 2 卡、裁层 GQA 类模型、`--tp-size 2` 加 LoRA adapter 下，带 adapter 的输出与 `--tp-size 1` 加载同一 adapter 的基线逐 token logprob 最大差小于 1e-3；LoRA 缓冲按模块取有效 TP 宽度（attention 投影用 `attn_tp_size`、路由 MoE 专家用 `moe_tp_size`、其它用 `tp_size`）；attention DP 下 `attn_tp_size != 1` 或 `attn_cp_size != 1` 时启动报错；否则 LoRA 权重分片错位，回答错但不报错。

**测什么**：LoRA 缓冲的有效 TP 宽度；qkv 投影在 `effective_tp_size > num_key_value_heads` 时 K/V 按头复制；lm_head LoRA 的 A 不切、B 按词表切；attention DP 下要求 `attn_tp_size == 1` 且 `attn_cp_size == 1`。

**为什么观测**：LoRA 的 A/B 矩阵按模块所在层（attention-TP、MoE-TP、TP）的宽度切；宽度取错，adapter 只作用在部分 rank 上，输出静默偏离。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| 有效 TP 宽度 | 路由 MoE 专家用 `moe_tp_size`、attention 投影用 `attn_tp_size`、其它用 `tp_size` | `python/sglang/srt/lora/mem_pool.py:291` |
| qkv 的 K/V 复制 | `effective_tp_size > num_key_value_heads` 时每 rank 拿 `q_per_rank + 2 * head_dim` | `python/sglang/srt/lora/mem_pool.py:539` |
| attention DP 下的报错 | 文本含 `LoRA with DP attention requires --attn-dp-size equal to --tp-size` | `python/sglang/srt/lora/lora_manager.py:121` |

**测试方法**：裁层模型

**覆盖范围**：LoRA 与 TP 同开；lm_head LoRA；attention 投影；attention DP 的约束。

**无法覆盖**：无

## 17 TP 与 HiCache 同开

**一句话**：在 NPU 2 卡、裁层 MLA 类模型、开启 HiCache 主机池、`--tp-size 2` 下，KV 换出到主机再换回后，prefill 的逐 token logprob 与 `--tp-size 1` 的基线最大差小于 1e-3；MLA 的 KV 在 TP rank 间复制、存储 key 共享（只有 `tp_rank == dcp_rank` 的 rank 写），TP 切分 KV 时存储 key 带 `_{tp_rank}_{tp_size}` 后缀；否则换回的 KV 来自别的 rank，回答错但不报错。

**测什么**：MLA 的 KV 在 TP 间复制、每页共享一个文件，只有写者 rank 写；非复制（TP 切分）KV 的存储 key 带 TP 后缀，再拼 PP 后缀 `_{pp_size}_{pp_rank}` 与 CP 后缀；每 rank 的 KV 池头数用 `model_config.get_num_kv_heads` 算（参数传 `attn_tp_size` 与 `attn_dcp_size`）。

**为什么观测**：TP 下各 rank 存的是 KV 的不同分片或同一份副本；存储 key 不带 rank 后缀或写者选错，换回时就会混入别的 rank 的数据。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| 存储 key 后缀 | 复制 KV 时共享；TP 切分时带 `_{model_name}_{tp_rank}_{tp_size}`，再拼 PP、CP 后缀 | `python/sglang/srt/mem_cache/hicache_storage.py:1024` |
| 写者 | 复制 KV 时只有 `tp_rank == dcp_rank` 的 rank 写 | `python/sglang/srt/mem_cache/hicache_storage.py:107` |
| 每 rank KV 池的头数 | `get_num_kv_heads`（参数为 `attn_tp_size` 与 `attn_dcp_size`） | `python/sglang/srt/mem_cache/kv_cache_configurator/configurator.py:2823` |

**测试方法**：裁层模型

**覆盖范围**：HiCache 主机池与 TP 同开（MLA 的复制 KV 与 TP 切分的 KV）。

**无法覆盖**：无

## 18 TP 与权重更新

**一句话**：在 NPU 2 卡、裁层 GQA 类模型、`--tp-size 2` 下，经 `update_weights_from_tensor` 给每个 rank 灌入与启动权重不同的一份权重（每 rank 一份序列化 payload，按 `_engine_rank() = tp_size * pp_rank + tp_rank` 取本 rank 那份）后，再发请求的 logprob 与用新权重启动的服务最大差小于 1e-3；否则某个 rank 拿到别的 rank 的切片，回答错但不报错。

**测什么**：`LocalSerializedTensor` 的份数等于 `tp_size * pp_size`，每 rank 按 `_engine_rank()` 取自己那份；更新在 `begin_weight_update()` 与 `end_weight_update()` 之间；更新后做 `control_request_barrier()` 同步 TP 组；distributed 更新走独立的更新组（NPU 上用 hccl）。

**为什么观测**：权重更新按 rank 分发，索引或份数错时某 rank 会装上别的 rank 的分片，后续请求静默算错。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 更新后 logprob 与用新权重启动的服务最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| payload 份数 | 等于 `tp_size * pp_size`，否则返回 False 并报错 | `python/sglang/srt/model_executor/model_runner_components/weight_updater.py:509` |
| rank 索引 | `tp_size * pp_rank + tp_rank` | `python/sglang/srt/model_executor/model_runner_components/weight_updater.py:770` |
| 更新后的 barrier | `control_request_barrier()` 对 TP 组做 barrier | `python/sglang/srt/distributed/communication_op.py:131` |

**测试方法**：裁层模型

**覆盖范围**：tensor 更新；distributed 更新（独立更新组，NPU 上用 hccl）。

**无法覆盖**：无

## 19 多节点 TP

**一句话**：在 NPU 2 节点 × 8 卡、裁层 GQA 类模型、`--tp-size 16 --nnodes 2` 下，服务能启动，每个节点持有连续的 TP rank 区间（节点 0 拿 rank 0–7，节点 1 拿 rank 8–15），逐 token logprob 与单节点 `--tp-size 8` 的基线最大差小于 1e-3；否则节点间的 TP 组或 rank 映射错，回答错但不报错。

**测什么**：每节点按 `tp_size_per_node = tp_size // nnodes_per_tp_group` 拿连续 TP rank 区间；`(tp_size * pp_size) % nnodes == 0` 的启动校验；跨节点的 WORLD 与 TP 组用 `tcp://` 初始化。

**为什么观测**：TP 跨节点时 rank 到节点的映射决定谁和谁通信；映射错了组内 rank 数或对端不对，输出静默偏离。

**可观测指标**：

| 指标 | 期望 | 在哪里读 |
|---|---|---|
| 逐 token logprob 最大差 | 小于 1e-3 | `python/sglang/srt/entrypoints/openai/protocol.py:195` |
| 每节点的 TP rank 区间 | 从 `tp_size_per_node * (node_rank % nnodes_per_tp_group)` 起连续 `tp_size_per_node` 个 | `python/sglang/srt/utils/device.py:952` |
| `(tp_size * pp_size) % nnodes` | 等于 0，否则 assert 失败 `tp_size must be divisible by number of nodes` | `python/sglang/srt/arg_groups/validation_hook.py:424` |
| WORLD 的 rank 数 | 等于 `tp_size * pp_size` | `python/sglang/srt/distributed/parallel_state.py:3013` |

**测试方法**：裁层模型

**覆盖范围**：多节点 TP=16 跨 2 节点；PP=1。

**无法覆盖**：无

## 定位工具

- 服务退出或请求没全部完成：先看启动日志里的报错文本，对照本文件各条的启动报错行。
- logprob 差超阈值：先确认 `/server_info` 的 `tp_size` 等于启动值；再对比 `--tp-size 1` 与 `--tp-size 2` 的逐 token logprob，找第一个分歧 token；组合用例先关掉组合只留 TP 重跑。
- 归约排查：NPU 上 TP 的 all-reduce 最终落到 `torch.distributed.all_reduce(input_, group=self.device_group)`（`python/sglang/srt/distributed/parallel_state.py:1266`）；检查 `attn_tp_size` 与组复用（`python/sglang/srt/distributed/parallel_state.py:3159`）、`moe_tp_size`（`python/sglang/srt/runtime_context.py:157`）。
- 头数与词表：query 头与 KV 头的切分看 `python/sglang/srt/layers/radix_attention.py:67` 与 `python/sglang/srt/layers/linear.py:1150`；词表补齐看 `python/sglang/srt/layers/vocab_parallel_embedding.py:292`。
