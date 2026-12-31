# DCP：事实包

只记代码里读到的事实，每条带锚点。结论在 `02-dimensions.md`，这里不写结论。

锚点校验：75 个 `文件:行` 都在文件范围内，138 个引用字符串都能在代码里搜到（脚本核对）。脚本不核对那一行写的是不是这件事，语义靠读。

## 参数与门控

| 编号 | 事实 | 锚点 |
|---|---|---|
| F1.1 | `dcp_size` 字段，默认 1，别名 `--decode-context-parallel-size` | `python/sglang/srt/arg_groups/fields/parallel.py:57` |
| F1.2 | 建组时校验三项：`dcp_size` 小于 1 报错；平台不是 HIP / CUDA / NPU / XPU 报错；`tp_size % dcp_size` 不为 0 报错 | `python/sglang/srt/distributed/parallel_state.py:3013` |
| F1.3 | 启动校验 `attn_tp_size % dcp_size`，不为 0 报错 `Decode context parallelism must nest inside one attention-TP` | `python/sglang/srt/arg_groups/parallel_hook.py:163` |
| F1.4 | `dcp_size > 1` 与 `--enable-prefill-cp` 互斥，报错 `does not support --enable-prefill-cp` | `python/sglang/srt/arg_groups/parallel_hook.py:428` |
| F1.5 | `a2a` / `fi_a2a` 要求 `dcp_size > 1`；`fi_a2a` 要求 CUDA；Q 复制要求 `dcp_size > 1` 且后端是 a2a / fi_a2a | `python/sglang/srt/arg_groups/parallel_hook.py:430` |
| F1.6 | NPU 上 `dcp_size > 1` 只接受 DSA 类模型和 Kimi-K3，报错 `NPU decode context parallelism is currently implemented only for` | `python/sglang/srt/arg_groups/model_hook.py:181` |
| F1.7 | `is_deepseek_dsa`：配置有 `index_topk` 且架构在 `_DSA_ARCHITECTURES` 里，或属于 Kimi-K3.1 系列 | `python/sglang/srt/configs/model_config.py:270` |
| F1.8 | `is_kimi_k3`：架构是 `KimiK3ForConditionalGeneration`、`KimiK31ForConditionalGeneration`、`KimiK3LinearForCausalLM` 之一 | `python/sglang/srt/configs/model_config.py:354` |
| F1.9 | 通信后端默认解析：CUDA / HIP / XPU / NPU 为 `a2a`，其它为 `ag_rs`；日志 `selects communication backend` | `python/sglang/srt/arg_groups/overrides.py:2130` |
| F1.10 | DCP 开启时 breakable prefill 图被禁用，日志 `Breakable CUDA graph is incompatible with` | `python/sglang/srt/arg_groups/cuda_graph_hook.py:213` |

## 进程组

| 编号 | 事实 | 锚点 |
|---|---|---|
| F2.1 | DCP 组是 TP 组内连续的 c 个 rank；日志 `DCP enabled, dcp_size=` | `python/sglang/srt/distributed/parallel_state.py:3058` |
| F2.2 | `dcp_rank` 等于 `tp_rank` 对 `dcp_size` 取余 | `python/sglang/srt/runtime_context.py:1713` |

## 内存池与布局

| 编号 | 事实 | 锚点 |
|---|---|---|
| F3.1 | `get_dcp_lens`：每 rank 的本地 KV 长度 | `python/sglang/srt/layers/dcp/layout.py:65` |
| F3.2 | `localize_dcp_indices`：本地位置返回 `v // c`，非本地位置返回 -1 | `python/sglang/srt/layers/dcp/layout.py:100` |
| F3.3 | `maybe_dcp_kernel_indices`：返回 `indices[dcp_rank::dcp_size] // dcp_size` | `python/sglang/srt/layers/dcp/layout.py:127` |
| F3.4 | 写入过滤 `owned_write_rows`：属于本卡的位置返回 `loc // span`，其余返回 -1 | `python/sglang/srt/mem_cache/memory_pool.py:5897` |
| F3.5 | 读回接口 `get_cpu_copy` 用 `maybe_dcp_kernel_indices` 换算行号 | `python/sglang/srt/mem_cache/memory_pool.py:6246` |
| F3.6 | 分配器容量是 `sizes.max_total_num_tokens * get_parallel().attn_dcp_size`，页大小是 `page_size` 乘 `attn_dcp_size` | `python/sglang/srt/mem_cache/kv_cache_configurator/configurator.py:3686` |
| F3.7 | `logical_token_capacity`：目标池乘 c；注释 `SWA allocators never widen under DCP`；草稿池按 `loc_space_scale` | `python/sglang/srt/mem_cache/kv_cache_configurator/configurator.py:398` |
| F3.8 | 主机池 `logical_size` 是 `self.size * self.dcp_size`，`logical_page_size` 是 `self.page_size * self.dcp_size` | `python/sglang/srt/mem_cache/pool_host/base.py:908` |
| F3.9 | `_storage_page_index`：起始位置必须在逻辑页边界上，返回 `index // self.dcp_size` | `python/sglang/srt/mem_cache/pool_host/base.py:918` |
| F3.10 | L3 存储键后缀 `_tp{storage_config.tp_size}_dcp{storage_config.dcp_rank}_{storage_config.dcp_size}` 加逻辑页大小 | `python/sglang/srt/mem_cache/hicache_storage.py:1035` |

## 元数据与后端（NPU）

| 编号 | 事实 | 锚点 |
|---|---|---|
| F4.1 | `DecodeContextParallelMetadata` 的字段：`dcp_kv_indptr`、`dcp_kv_buffer`、`dcp_kv_indices`、`dcp_local_prefix_kv_indices` | `python/sglang/srt/layers/dcp/metadata.py:30` |
| F4.2 | NPU 后端的 DCP 元数据：`dcp_seq_lens`、`dcp_block_tables`、`dcp_mtp_attn_mask`、`dcp_spec_seq_lens`、`dcp_spec_block_tables` | `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py:193` |
| F4.3 | `_get_kv_lens_and_block_tables`：本地长度用 `get_dcp_lens`；页表取自 `self.req_to_token[req_pool_indices, :max_len:page_stride] // page_stride` | `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py:756` |
| F4.4 | `dense_mla_dcp_partial` 只在 decode 和 target verify 时为真 | `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py:981` |
| F4.5 | `uses_dcp_partial_attention`：DSA 有收集计划时返回 False，否则 True；dense MLA 只在 decode / target verify 返回 True | `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py:740` |

## 合并

| 编号 | 事实 | 锚点 |
|---|---|---|
| F5.1 | `dcp_a2a_lse_reduce`：发送缓冲形状是 N × B × (H/N) × (D + lpd)，按字节 all-to-all，再本地合并 | `python/sglang/srt/layers/dcp/comm.py:627` |
| F5.2 | `lpd = _lse_pack_dim(out_dtype)`，bf16 / fp16 时是 2 | `python/sglang/srt/layers/dcp/comm.py:653` |
| F5.3 | LSE 基数由后端决定：`is_mla_dcp_lse_base_on_e` | `python/sglang/srt/layers/dcp/layout.py:39` |

## 图重放

| 编号 | 事实 | 锚点 |
|---|---|---|
| F6.1 | 图里的 DCP 固定缓冲：`dcp_block_tables`、`dcp_seq_lens`、`dcp_spec_block_tables`、`dcp_spec_seq_lens`、`dcp_mtp_attn_mask`、`dcp_origin_out_cache_loc` | `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py:1400` |
| F6.2 | 重放前把元数据指向这些缓冲的切片 | `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py:1518` |
| F6.3 | NPU 图后端重放时用 `NPUGraph.update` 重新绑定 seq_lens | `python/sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py:1` |
| F6.4 | 关闭 decode 图的字段 `disable_decode_cuda_graph` | `python/sglang/srt/arg_groups/fields/exec_.py:809` |

## 组合

| 编号 | 事实 | 锚点 |
|---|---|---|
| F7.1 | 草稿 KV 每张卡都存完整的一份；DCP 只切目标模型的 MLA KV | `docs/docs/advanced_features/dcp.mdx:149` |
| F7.2 | 响应的 `meta_info` 带 `spec_accept_rate` 和 `spec_accept_length` | `python/sglang/srt/speculative/spec_decoding_metrics.py:47` |
| F7.3 | HiCache + DCP 只支持 MLA；L3 配 buffer_only 报错 `HiCache L3 with DCP does not support buffer_only host memory` | `python/sglang/srt/arg_groups/hicache_hook.py:229` |
| F7.4 | HiCache + DCP 启动日志 `HiCache + DCP enabled` | `python/sglang/srt/arg_groups/hicache_hook.py:264` |
| F7.5 | unified 键方案拒绝 DCP | `python/sglang/srt/arg_groups/hicache_hook.py:339` |
| F7.6 | mooncake 存储后端配 DCP 放行 | `python/sglang/srt/arg_groups/hicache_hook.py:406` |
| F7.7 | `build_dcp_token_transfer_plan`；前缀长度必须对齐逻辑页，报错 `PD DCP transfer requires decode_prefix_len to align to the virtual` | `python/sglang/srt/disaggregation/common/dcp/plan.py:24` |
| F7.8 | NPU 上 PD 打包走 `init_npu_dcp_pack_buffers` | `python/sglang/srt/disaggregation/common/dcp/pack.py:141` |
| F7.9 | DSA 元数据的 DCP 字段：`dcp_local_kv_rows`、`dcp_topk_length`、`dcp_gathered_prefill` | `python/sglang/srt/layers/attention/dsa_backend.py:495` |
| F7.10 | Kimi-K3.1 在 DCP 下调用 `set_dsa_shards_index_k` | `python/sglang/srt/models/kimi_k3.py:2982` |
| F7.11 | 索引分片：每张卡选本卡前 k 名，all-gather 候选，再选全局前 k 名 | `python/sglang/srt/layers/attention/dsa/dsa_dcp_sharded.py:15` |
| F7.12 | NPU 的索引分片实现：`plan_index_k_prefill_gather`、`score_sharded_index_k` | `python/sglang/srt/hardware_backend/npu/attention/dsa_index_k.py:7` |
| F7.13 | `dcp_extend_gathers_kv`：新 token 超过 `SGLANG_NPU_DCP_EXTEND_QUERY_GATHER_MAX_TOKENS` 走 KV 收集；否则按字节数比较，平局归 KV 收集 | `python/sglang/srt/hardware_backend/npu/dcp_extend_gather.py:122` |
| F7.14 | 两个环境变量的默认值：`SGLANG_NPU_DCP_EXTEND_GATHER_PIECE_ROWS` 为 262144，`SGLANG_NPU_DCP_EXTEND_QUERY_GATHER_MAX_TOKENS` 为 4096 | `python/sglang/srt/environ.py:1576` |
| F7.15 | `prepare_dcp_extend_metadata_npu`：非 DSA、KV dtype 不是 bf16 / fp16、草稿模型时返回 None | `python/sglang/srt/hardware_backend/npu/modules/deepseek_v2_attention_mla_npu.py:608` |
| F7.16 | dense MLA DCP 的 extend 不建收集计划，注释 `DCP (main) takes no gather` | `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py:1244` |
| F7.17 | KV 收集路径只支持 `bf16/fp16 only` | `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py:1899` |
| F7.18 | 索引缓存每张卡复制，占用是原来的 c 倍；文档给的数字是 GLM-5.3 上 DCP2 约 6%、DCP4 约 17% | `docs/docs/advanced_features/dcp.mdx:183` |

## 日志与指标

| 编号 | 事实 | 锚点 |
|---|---|---|
| F8.1 | NPU 收集预留日志 `NPU DCP runtime gather reserve` | `python/sglang/srt/mem_cache/kv_cache_configurator/configurator.py:3885` |
| F8.2 | 响应 `meta_info` 的 `cached_tokens_details` 有 `device`、`host`、`storage` 三个字段 | `python/sglang/srt/entrypoints/openai/protocol.py:218` |
| F8.3 | 响应的统计里带 `num_retractions` | `python/sglang/srt/managers/scheduler_components/output_streamer.py:220` |
| F8.4 | 指标 `sglang:num_running_reqs`、`sglang:num_queue_reqs`、`sglang:token_usage` | `python/sglang/srt/observability/metrics_collector.py:401` |
| F8.5 | 指标 `sglang:max_total_num_tokens`、`sglang:page_size`、`sglang:num_pages`、`sglang:kv_cache_memory_usage_gb` | `python/sglang/srt/observability/metrics_collector.py:1248` |
| F8.6 | 指标 `sglang:spec_accept_length`、`sglang:spec_accept_rate` | `python/sglang/srt/observability/metrics_collector.py:525` |
| F8.7 | 指标 `sglang:hicache_backup_tokens_total`（设备到主机）、`sglang:load_back_bytes_total`（主机到设备） | `python/sglang/srt/observability/metrics_collector.py:2724` |
| F8.8 | 指标 `sglang:prefetched_tokens_total`（L3 到主机）、`sglang:backuped_tokens_total`（主机到 L3） | `python/sglang/srt/observability/metrics_collector.py:2276` |
| F8.9 | 调度器不变量检查：可用 + 可驱逐 + 保护 + 会话持有 + 未缓存 等于总量；DCP 把页大小放大 c 倍时允许 `dcp_physical_page_slack_allowed=True` | `python/sglang/srt/managers/scheduler_components/invariant_checker.py:177` |
| F8.10 | 不变量检查由 `SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY` 和 `SGLANG_CHECK_KV_PAGE_INVARIANTS` 开关控制 | `python/sglang/srt/managers/scheduler_components/invariant_checker.py:105` |

## 现有测试与工具

| 编号 | 事实 | 锚点 |
|---|---|---|
| F9.1 | 本地生成 2 层 MLA 小模型的写法 `write_tiny_mla_model` | `test/registered/e2e/hicache/test_hicache_xpu_mla_kernels.py:43` |
| F9.2 | 读 `/server_info` 的 `max_total_num_tokens` | `test/registered/dcp/test_dsv31_dcp8_gsm8k.py:110` |
| F9.3 | 现有的 DCP 激活检查只断言 `max_total_num_tokens should be positive` | `test/registered/dcp/test_dsv31_dcp8_gsm8k.py:170` |
| F9.4 | DSV3.1 的 parity 用例在 CI 中 skip，理由 `Requires two server launches` | `test/registered/dcp/test_dsv31_dcp8_gsm8k.py:190` |
| F9.5 | HiCache 驱逐用例读 `cached_tokens_details` 的 `host` | `test/registered/dcp/test_glm52_dcp4_hicache_amd.py:105` |
| F9.6 | NPU 索引分片单元测试，注册在 `extra-a-test-npu` | `test/registered/unit/npu/attention/test_npu_dcp_index_k.py:15` |
| F9.7 | NPU 多节点 DCP 用例是 disabled，理由 `mooncake testcase` | `test/registered/npu/basic_function/HiCache/mooncake/test_npu_glm_5_3_1p1d_16p_dcp_mooncake_dummy.py:47` |
| F9.8 | 后端默认解析的现有用例把 `is_fi_a2a_supported` 直接 patch 掉 | `test/registered/unit/server_args/test_server_args.py:6527` |
| F9.9 | dummy 权重的取值只取决于参数形状和 dtype | `python/sglang/srt/model_loader/weight_utils.py:2102` |
| F9.10 | Mock model 的启动参数含 `token_oracle`；违规日志 `kv_canary violation:` | `python/sglang/test/mock_model/utils.py:19` |
| F9.11 | 现有 PD parity 用例的 logprob 容差是 `parity_logprob_delta = 1e-3`；注释说实测差为 0，破坏 DCP 重排后差至少 0.05 | `test/registered/disaggregation/test_disaggregation_kimi_linear.py:92` |
| F9.12 | canary 的写入、校验、规划 kernel 只在 CUDA / HIP 上用，其它设备退回 torch 参考实现 | `python/sglang/kernels/ops/kv_canary/_dispatch.py:6` |

## 文档偏差

| 编号 | 事实 | 锚点 |
|---|---|---|
| F10.1 | 文档说启动只校验 `tp_size % dcp_size`；代码已校验更强的 `attn_tp_size % dcp_size`（F1.3） | `docs/docs/advanced_features/dcp.mdx:31` |
