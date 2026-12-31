# TP：汇总

> 范围：NPU（Ascend）上的 tensor parallelism（`--tp-size`）；单体服务，以及 PD 分离的 prefill 实例和 decode 实例内部（两个实例跨实例的 KV 传输不在本报告内）；四类模型路径（GQA 类、MLA 类、DSA 类、DeepSeek V4 系列），MoE 层单独算一条路径。
> 代码版本：提交 `9a3e407e21`。
> 每条检查点的七段说明、术语和代码锚点见 `checkpoints.md`。

## 公共部分

- 模型：裁层小模型。裁层用 `--json-model-override-args` 改 `num_hidden_layers`（现有 NPU 写法还改 `n_routed_experts`、`moe_intermediate_size` 并把 `quantization_config` 置 None，见 `test/registered/npu/basic_function/HiCache/mooncake/test_npu_glm_5_3_1p1d_16p_dcp_mooncake_dummy.py:288`）；权重用 `--load-format dummy` 生成，对照的两个服务读同一份。不修改头数与 hidden 时，整除关系沿用原配置。
- 硬件：NPU。1–10、12、13、15–18 用 2 卡；11、14 用 4 卡；6 的 TP=3 分支可选、需 3 卡；19 用 2 节点 × 8 卡。
- 公共断言（每条用例都带）：全部请求完成，服务没有退出；`/server_info` 的 `tp_size` 等于启动值。
- 裁层模型用例的公共参数：`--attention-backend ascend`，固定 `--mem-fraction-static`，temperature=0。
- 本报告的用例都不用 Mock model：NPU 上 kv-canary 的 torch 参考实现与 decode 图冲突（`python/sglang/srt/kv_canary/api.py:70`），关掉图后 NPU 的 KV 池类又不在 attacher 表里（`python/sglang/srt/kv_canary/pool_patcher/api.py:50`）。

## 汇总表

| # | 用例 | 检查点（一句话） | 测试方法 | 硬件和关键配置 | 级别 | 无法覆盖 | 测试用例路径 | 差异/缺口 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | GQA 类结果等价 | 在 NPU 2 卡、裁层的 GQA 类模型、`--tp-size 2` 下，同一批请求的 prefill 与 decode 逐 token logprob 与 `--tp-size 1` 的基线最大差小于 1e-3（temperature=0 时文本逐 token 相同）；否则 query 头切分、按输入维切分的线性层 all-reduce、词表收集任一处算错，回答错但不报错。 | 裁层模型 | NPU，2 卡。起 A（`--tp-size 1`）、B（`--tp-size 2`） | L1 | 整网精度（兜底） | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 2 | MLA 类结果等价 | 在 NPU 2 卡、裁层的 MLA 类模型、`--tp-size 2` 下，prefill 与 decode 的逐 token logprob 与 `--tp-size 1` 的基线最大差小于 1e-3；否则 query 头按 attention-TP 切分、latent KV 复制或输出投影归并算错，回答错但不报错。 | 裁层模型 | NPU，2 卡。起 A（`--tp-size 1`）、B（`--tp-size 2`） | L1 | 整网精度（兜底） | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 3 | DSA 类结果等价 | 在 NPU 2 卡、裁层的 DSA 类模型、`--tp-size 2` 下，prefill 与 decode 的逐 token logprob 与 `--tp-size 1` 的基线最大差小于 1e-3；否则 NPU 上 indexer 的 query 按 token 行切分、按请求切分或 top-k 收集算错，回答错但不报错。 | 裁层模型 | NPU，2 卡。起 A（`--tp-size 1`）、B（`--tp-size 2`） | L1 | 整网精度（兜底） | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 4 | DeepSeek V4 系列结果等价 | 在 NPU 2 卡、裁层的 DeepSeek V4 模型、`--tp-size 2` 下，prefill 与 decode 的逐 token logprob 与 `--tp-size 1` 的基线最大差小于 1e-3；否则 query 头切分、kernel 头数补齐或 indexer 复制算错，回答错但不报错。 | 裁层模型 | NPU，2 卡。起 A（`--tp-size 1`）、B（`--tp-size 2`） | L1 | 整网精度（兜底） | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 5 | MoE 类在 TP 下的结果等价 | 在 NPU 2 卡、裁层的 MoE 类模型、`--tp-size 2 --moe-a2a-backend none` 下，prefill 与 decode 的逐 token logprob 与 `--tp-size 1` 的基线最大差小于 1e-3；否则专家中间维的 TP 切分或专家输出的归并算错，回答错但不报错。 | 裁层模型 | NPU，2 卡。起 A（`--tp-size 1`）、B（`--tp-size 2 --moe-a2a-backend none`） | L1 | 整网精度（兜底） | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 6 | 词表不整除时的补齐与 logits 收集 | 在 NPU 2 卡、裁层的 GQA 类模型、`--tp-size 2` 且 `vocab_size` 不能被 TP 整除（例如 100）时，服务能启动，逐 token logprob 与 `--tp-size 1` 的基线最大差小于 1e-3；否则词表补齐或 logits 收集错位，回答错但不报错。 | 裁层模型 | NPU，2 卡。裁层 config 的 `vocab_size` 改成 100；起 A（`--tp-size 1`）、B（`--tp-size 2`）；可选再起 C（`--tp-size 3`，需 3 卡）覆盖 `padding_size *= tp_size` 分支 | L1 | 无 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 7 | 头数边界：KV 头复制、Q 头不整除 | 在 NPU 2 卡、裁层 GQA 类模型下，KV 头数小于 TP 宽度（如 1 头、TP=2）时每 rank 保留 1 个 KV 头、`num_kv_head_replicas = tp_size // total_num_kv_heads`，输出与 `--tp-size 1` 的基线一致；query 头数或 KV 头数不被 TP 整除时启动失败，报错文本为 `{} is not divisible by {}`；否则复制偏移或断言漏检，回答错但不报错。 | 裁层模型 | NPU，2 卡。裁层 config 两次：`num_key_value_heads=1`（复制路径）与 `num_attention_heads=3`（报错路径）；各配 `--tp-size 1` 基线 | L1 | 无 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 8 | 线性层与 embedding 的权重分片与前向（CPU 串联） | 在 CPU 2 进程、真实 gloo 组下，用生产接口构造 `ColumnParallelLinear`、`RowParallelLinear`、`QKVParallelLinear`、`VocabParallelEmbedding`，加载同一份全量权重后每 rank 的权重等于全量权重对应切片，前向输出与单进程全量计算的最大差小于 1e-5；否则切分维度、复制偏移或 all-reduce 条件算错，服务里静默错位。 | CPU 串联 | CPU，2 进程，真实 gloo 组（`fork_ranks` 或 `mp.spawn` + `init_distributed_environment(backend="gloo")`）。不跑模型 | L1 | NPU 算子与通信（见 9） | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 9 | NPU 串联：真实 HCCL 组上的集合通信 | 在 NPU 2 卡、真实 HCCL 组、不跑模型下，`GroupCoordinator` 的 `all_reduce`、`all_gather_into_tensor`、`reduce_scatter_tensor` 与 `attn_tp_all_gather` 的结果与 CPU 参考逐元素相同（最大差小于 1e-5），arch35 上 reduce-scatter 打出 `Arch35 ReduceScatter uses AllReduce + slice`；否则通信组或归约算子错，服务输出错但不报错。 | NPU 串联 | NPU，2 卡，真实 HCCL 组：`init_distributed_environment(backend="hccl")` → `publish_build_topology(tp_size=2)` → `initialize_model_parallel()`。不跑模型 | L1 | 无 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 10 | NPU 图：decode 图与 prefill 可断图 | 在 NPU 2 卡、裁层 GQA 类模型、`--tp-size 2` 下，decode 图捕获前每个形状做两次 warmup、每次先 `synchronize` 再 `tp_group.barrier`，捕获后的图重放逐 token logprob 与 eager 最大差小于 1e-3；prefill 图只支持 `breakable`，传别的后端启动报错 `NPU prefill graph only supports 'breakable', got '{backend_name}'`；否则图里捕获了不一致的通信状态或引用旧计数，回答错但不报错。 | 裁层模型 | NPU，2 卡。起 A（`--tp-size 2`，decode 图开）、B（A 加 `--disable-decode-cuda-graph`）、C（A 加 `--cuda-graph-backend-prefill full`，期望启动报错） | L1 | 无 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 11 | attention DP 与 DP LM head 下的 TP | 在 NPU 4 卡、裁层 GQA 类模型、`--tp-size 4 --attn-dp-size 2`（`attn_tp_size = tp_size // attn_dp_size // attn_cp_size = 2`）下，逐 token logprob 与 `--tp-size 4` 不开 attention DP 的基线最大差小于 1e-3，每 rank 的 `num_token_non_padded` 等于 `clamp(global - rank_offset, 0, tokens_per_rank)`；加 `--enable-dp-lm-head` 时 logits 只在 attention-TP 组内收集，结果同样一致；否则 attention-TP 组切错、DP all-gather 错位或计数不对，回答错但不报错。 | 裁层模型 | NPU，4 卡。起 A（`--tp-size 4`）、B（`--tp-size 4 --attn-dp-size 2`）、C（B 加 `--enable-dp-lm-head`） | L1 | 无 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 12 | 量化权重在 TP 下的切分 | 在 NPU 2 卡、裁层的量化模型（W8A8 int8、FP8 块量化、ModelSlim MXFP8 各一次）、`--tp-size 2` 下，逐 token logprob 与 `--tp-size 1` 的基线最大差小于 5e-3；FP8 块量化在 TP 分片后 `input_size_per_partition` 不被 `block_k` 整除或 `output_partition_size` 不被 `block_n` 整除时启动报错；否则权重或 scale 的 TP 分片错位，回答错但不报错。 | 裁层模型 | NPU，2 卡。三种量化配置各起一次 `--tp-size 2`，各配一个 `--tp-size 1` 的基线 | L1 | 无 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 13 | TP 与 EP 同开 | 在 NPU 2 卡、裁层的 MoE 类模型、`--tp-size 2 --ep-size 2 --moe-a2a-backend ascend_ops`（`moe_tp_size = 1`）下，逐 token logprob 与 `--tp-size 2 --ep-size 1` 的基线最大差小于 1e-3；NPU 上 `_MOE_EP` 是独立组、不与 `_TP` 共用；`--moe-a2a-backend none` 且 `--ep-size > 1` 时启动报错；否则专家放置或归并错，回答错但不报错。 | 裁层模型 | NPU，2 卡。起 A（`--tp-size 2 --moe-a2a-backend none`）、B（A 加 `--ep-size 2 --moe-a2a-backend ascend_ops`）、C（A 加 `--ep-size 2`，期望启动报错） | L2 | 无 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 14 | TP 与 PP 同开 | 在 NPU 4 卡、裁层 GQA 类模型、`--tp-size 2 --pp-size 2` 下，逐 token logprob 与 `--tp-size 2 --pp-size 1` 的基线最大差小于 1e-3；每个 PP 段一个 TP 组（连续 rank 块），PP 组按 `world_size // pp_size` 跨步取 rank；否则段内 TP 组建错或段间传错，回答错但不报错。 | 裁层模型 | NPU，4 卡。起 A（`--tp-size 2`）、B（`--tp-size 2 --pp-size 2`） | L2 | 无 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 15 | TP 与投机解码同开 | 在 NPU 2 卡、裁层的 MLA 或 DSA 类模型、`--tp-size 2 --speculative-algorithm NEXTN --speculative-eagle-topk 1` 下，输出与不开投机解码时逐 token 相同（temperature=0），至少一个请求的 `spec_accept_length` 大于 1；否则草稿模型的 TP 组或宽度选错，回答错但不报错。 | 裁层模型 | NPU，2 卡。起 X（`--tp-size 2 --speculative-algorithm NEXTN --speculative-eagle-topk 1`）、Y（X 不开投机解码） | L2 | 无 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 16 | TP 与 LoRA 同开 | 在 NPU 2 卡、裁层 GQA 类模型、`--tp-size 2` 加 LoRA adapter 下，带 adapter 的输出与 `--tp-size 1` 加载同一 adapter 的基线逐 token logprob 最大差小于 1e-3；LoRA 缓冲按模块取有效 TP 宽度（attention 投影用 `attn_tp_size`、路由 MoE 专家用 `moe_tp_size`、其它用 `tp_size`）；attention DP 下 `attn_tp_size != 1` 或 `attn_cp_size != 1` 时启动报错；否则 LoRA 权重分片错位，回答错但不报错。 | 裁层模型 | NPU，2 卡。起 A（`--tp-size 1` 加 adapter）、B（`--tp-size 2` 不加 adapter）、C（B 加同一 adapter）；另起 D（`--tp-size 2 --attn-dp-size 2` 加 adapter，期望启动报错） | L2 | 无 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 17 | TP 与 HiCache 同开 | 在 NPU 2 卡、裁层 MLA 类模型、开启 HiCache 主机池、`--tp-size 2` 下，KV 换出到主机再换回后，prefill 的逐 token logprob 与 `--tp-size 1` 的基线最大差小于 1e-3；MLA 的 KV 在 TP rank 间复制、存储 key 共享（只有 `tp_rank == dcp_rank` 的 rank 写），TP 切分 KV 时存储 key 带 `_{tp_rank}_{tp_size}` 后缀；否则换回的 KV 来自别的 rank，回答错但不报错。 | 裁层模型 | NPU，2 卡。起 A（`--tp-size 1 --enable-hierarchical-cache`）、B（`--tp-size 2 --enable-hierarchical-cache`），小池 | L2 | 无 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 18 | TP 与权重更新 | 在 NPU 2 卡、裁层 GQA 类模型、`--tp-size 2` 下，经 `update_weights_from_tensor` 给每个 rank 灌入与启动权重不同的一份权重（每 rank 一份序列化 payload，按 `_engine_rank() = tp_size * pp_rank + tp_rank` 取本 rank 那份）后，再发请求的 logprob 与用新权重启动的服务最大差小于 1e-3；否则某个 rank 拿到别的 rank 的切片，回答错但不报错。 | 裁层模型 | NPU，2 卡。起 A（`--tp-size 2`，启动权重）、B（同配置，经 `update_weights_from_tensor` 灌入新权重后）；对照服务（同配置，直接用新权重启动） | L2 | 无 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 19 | 多节点 TP | 在 NPU 2 节点 × 8 卡、裁层 GQA 类模型、`--tp-size 16 --nnodes 2` 下，服务能启动，每个节点持有连续的 TP rank 区间（节点 0 拿 rank 0–7，节点 1 拿 rank 8–15），逐 token logprob 与单节点 `--tp-size 8` 的基线最大差小于 1e-3；否则节点间的 TP 组或 rank 映射错，回答错但不报错。 | 裁层模型 | NPU，2 节点 × 8 卡。起 A（单节点 `--tp-size 8 --nnodes 1`）、B（`--tp-size 16 --nnodes 2`） | L2 | 无 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |

频率：1–5 放每次提交或 extra；6–12、15、16 放 extra；13、14、17、18 放 nightly；19 放 nightly（需 2 节点）。

## 前置条件

- 裁层模型需要各结构的真实 config.json 来生成裁层配置。
- 7 需要改头数的裁层 config；6 需要改 `vocab_size` 的裁层 config。
- 11 需要 4 卡；14 需要 4 卡；19 需要 2 节点 × 8 卡。
- 12 需要对应的量化 checkpoint 或裁层配置加量化参数（W8A8 int8、FP8 块量化、ModelSlim MXFP8）。
- 13 需要 `--moe-a2a-backend ascend_ops` 在 NPU 上可用。
- 15 需要一个带 MTP 头的小模型。
- 16 需要一个 LoRA adapter。
- 17 需要 HiCache 主机池（小池）。
- 18 需要能发送 `update_weights_from_tensor` 的控制请求。

## 定位工具

守门失败时再跑，不作为用例。

- 服务退出或请求没全部完成：先看启动日志里的报错文本，对照 `checkpoints.md` 各条的启动报错行。
- logprob 差超阈值：先确认 `/server_info` 的 `tp_size` 等于启动值；再对比 `--tp-size 1` 与 `--tp-size 2` 的逐 token logprob，找第一个分歧 token；组合用例先关掉组合只留 TP 重跑。
- 归约排查：NPU 上 TP 的 all-reduce 最终落到 `torch.distributed.all_reduce(input_, group=self.device_group)`（`python/sglang/srt/distributed/parallel_state.py:1266`）；检查 `attn_tp_size` 与组复用（`python/sglang/srt/distributed/parallel_state.py:3159`）、`moe_tp_size`（`python/sglang/srt/runtime_context.py:157`）。
- 头数与词表：query 头与 KV 头的切分看 `python/sglang/srt/layers/radix_attention.py:67` 与 `python/sglang/srt/layers/linear.py:1150`；词表补齐看 `python/sglang/srt/layers/vocab_parallel_embedding.py:292`。

## 资料问题

无。后续分析发现资料与代码不一致时补在这里。
