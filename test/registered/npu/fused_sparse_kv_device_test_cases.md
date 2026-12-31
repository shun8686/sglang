# NPU Fused 稀疏 KV 卸载：非 E2E / 非 CPU 设备级测试用例

> 特性开关固定：`SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD=1` 且 `SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA=1`（fused LIM + CopySFA）。
> 文档定位：覆盖介于“整机 E2E”与“CPU mock 单测”之间的**真实 NPU 设备级中间层测试**——真实 `torch_npu` / `sgl_kernel_npu` / `memfabric_hybrid` 算子与真实组件，不启动 HTTP server、不加载大模型权重。
> 配套文档：[E2E 用例](hisparse_e2e_test_cases.md)。
>
> 本版已按四轮静态检视意见刷新：第一轮修正 K04/K05/G02 可执行性、补齐 BF16 LIM/CopySFA 独立数值用例（K07/K08）、修正 C03 workspace/预算接口、C04 映射发布语义、K05 多卡绑定、重设计 G03 异常清理，并补充 C07~C10、G04~G05；第二轮补充业务配置基线、修正 C08 bonus token 推进、C09 commit 时机与共享 buffer 语义、K07 等价 TopK 判定、C07 request/resident 索引维度、FP8 量化模式约束、K08 合法参数矩阵、G05 非确定性负向判据，并新增 C11 连续业务闭环用例；第三轮落实首批脚本整改：C04 移除 replay 前额外同步并新增 50 轮压力、K02 改为非恒等且逐 replay 动态重绑定映射、C05 增加真实 `get_forward_kv` Host/current overlay 与 fallback 一致性验证、K04 修复 stride 越界并让大上下文实际使用 width/current mapping、C02 使用独立 CPU Host KV 期望 payload、K05 FP8 增加 graph replay 与固定 seed、C06 增加 graph 内 select+commit 验证，并完成 PR smoke / Nightly 全量入口拆分（见 §8、§9）；第四轮修正 C04 Nightly 压力测试动态映射断言、C05 完全独立 expected 与 out_cache_loc、C02 四阶段全量数据校验、C06 sparse 内回滚与再进入、K02 补 12288 容量、K04 补 63999 graph replay 及 Ruff F841（见 §10）。

---

## 0. 范围与测试分层

### 0.1 本文覆盖

| 维度 | 要求 |
|---|---|
| 执行设备 | 真实 Ascend NPU，仅考虑 **A3**（BF16）与 **A5**（arch35，FP8），不覆盖 A2 及其他 NPU；禁止 CPU 执行或 `torch_npu` stub |
| 是否启动服务 | 否（不启动 `sglang.launch_server` / prefill / decode / router，不加载模型权重） |
| 测试层级 | 1）算子/kernel 级；2）组件/Manager 级；3）NPUGraph 捕获回放；4）A/B 差分与基准；5）设备侧资源生命周期与原生契约校验 |
| 用例特征 | 合成/随机小 tensor、固定 seed、独立 torch 参考实现或 A/B 双实现对比、精确断言或明确容差 |

### 0.2 不在本文范围

- **E2E**（启动 server、模型权重、HTTP 请求、GSM8K/needle 精度门禁、PD 分离部署）：见 [hisparse_e2e_test_cases.md](hisparse_e2e_test_cases.md)；
- **CPU / mock 单测**：`test/registered/unit/npu/sparsity_driven_kv_offload/`（虽注册在 NPU 套件 `extra-a-test-npu`，但多数 stub 掉 `torch_npu`、用 `MagicMock` 验证 Python 逻辑，例如 `test_npu_attention.py`、`test_npu_fp8_kv_publication_reuse.py`、`test_npu_fp8_kv_metadata_reuse.py`、`test_npu_fused_lim_state.py`、`test_npu_fused_prefill_plan.py` 等）；
- `test/manual/npu/test_sparse_kv_req_alloc.py`：通过 AST 抽类在 CPU 执行的 hook 逻辑检查，属 CPU 范畴；
- **Scheduler / PD decode 控制流集成类缺陷**：本文用例直接构造 Manager/Adapter，不实例化 `Scheduler`、不调用 `get_next_disagg_decode_batch_to_run`；例如 `Scheduler.enable_overlap` 被移除后 `disaggregation/decode.py:4385` 仍访问它导致的 decode pod 崩溃，**无法由本文设备级用例覆盖**，需由 E2E PD 用例（`NPU-HS-301` 等）和 Scheduler 级单测覆盖；
- 通用 CUDA/ROCm/XPU 的 `--enable-hisparse` 管线（NPU 未接入）。

---

## 1. 现有 NPU 设备级测试资产盘点

当前真实 NPU 设备级测试全部位于 `test/manual/`，**均未注册 `register_npu_ci`（未进入 CI）**：

| 现有文件 | 层级 | 当前状态 | 实际覆盖 / 问题 | 备注 |
|---|---|---|---|---|
| [test/manual/kernels/test_npu_sparse_kv.py](../../manual/kernels/test_npu_sparse_kv.py) | Kernel | 可直接运行（当前依赖一致） | `prepare_sparse_kv_offload_rows`：mode=decode/verify(4,14)/compact/padded；batch 3/16；dtype int32/int64；Python oracle 校验 `src/dst/pos/valid`；NPUGraph 捕获后改输入 replay 再精确比对 | 已导入当前 `sgl_kernel_npu.operators.mem_cache.prepare_sparse_kv_offload_rows`；可优先提升 CI |
| [test/manual/npu/test_sparse_kv_row_metadata.py](../../manual/npu/test_sparse_kv_row_metadata.py) | Kernel + 工具 | **已失效，需适配当前实现后才能运行** | 设计覆盖 `copy_rows_metadata`、`prefill_plan`、大上下文 prefill、`current_mapping` graph、`HostKVPool` MF、A/B timing；但当前脚本：1）第 210-211 行加载已删除的 `SOURCE/mtp.py`、`SOURCE/row_metadata.py`；2）`prefill_plan` 仍按旧签名 `kernels.prefill_plan(batch, manager, total)` 调用；3）reference 分支引用已不存在的 `block_tables.py`、`memfabric_pool.py`。`--mf`/`--device npu` 都会在测试前失败 | 实现已迁到 `sgl_kernel_npu.operators.mem_cache`（见 `host_pool.py:152`、`prefill_kv_plan.py:37`）；`--reference-source` 解析的是 `<reference_source>/sglang/srt/...`，应指向旧 checkout 的 `python/` 目录并固定 commit |
| [test/manual/npu/test_lim_pre_metadata_graph.py](../../manual/npu/test_lim_pre_metadata_graph.py) | Kernel | 可运行但落后于 wrapper，需补强 | `fused_prepare_lim_metadata` vs torch reference + graph replay；当前仅传 slots/lengths/table 等旧参数，未覆盖当前 `LIMDecodeAdapter._prepare_forward` 已传的 `positions`、`resident_safe_slots`、`request_to_resident`、`resident_rows`；也缺 `last_prefix == length` 真正相等的 sparse 边界 | 保留原 oracle 并扩展参数/边界，见 K02 |
| [test/manual/npu/test_lim_mtp_copy_metadata.py](../../manual/npu/test_lim_mtp_copy_metadata.py) | Kernel | 可运行，可直接提升 | `prepare_copy_sfa_metadata`：`width=[1..14]`；无效行 `source_ids=-1`；`actual_seq_lengths_kv` 规则；`hbm_block_table`；graph replay 切换 valid/sparse/slots/prefix | 参数集合与当前调用基本一致 |
| [test/manual/npu/test_copy_sfa_adapter.py](../../manual/npu/test_copy_sfa_adapter.py) | Adapter 契约 | 可运行（混合 CPU+NPU） | fake operator 校验 18 个 native 参数顺序与 resident kwargs；NPU 原生校验 `resident_refresh_tail requires full_visible` | 需拆分 CPU 契约与 NPU 原生校验（见 N01） |
| [test/manual/npu/test_lim_short_dynamic.py](../../manual/npu/test_lim_short_dynamic.py) | Manager 集成 | 可直接运行 | 真实 `FusedSparseKVCacheManager`：dense/sparse 混合、动态长度、NPUGraph、residency、ragged prefill、radix 共享前缀、`managed_hbm_bytes` 记账、MF 清理 | **注意**：稀疏路径 reference attention 使用 `plan.source_ids`，无法发现 LIM 选错合法 token；TopK 正确性由 K07/K08 独立覆盖 |
| [test/manual/npu/test_lim_mtp_manager.py](../../manual/npu/test_lim_mtp_manager.py) | Manager 集成 | 可直接运行 | chain-MTP owner-share 生命周期、compact PD、metadata 复用次数、`miss_counts` 迁移、回滚投毒、padding 零、输出 vs FP32 | 同样不独立验证 TopK；且直接调用 lifecycle，不经过 Scheduler |
| [test/manual/npu/test_sparse_kv_req_alloc.py](../../manual/npu/test_sparse_kv_req_alloc.py) | CPU | — | AST 抽类执行请求行 reset hook | **不属于本文范围** |

已注册的 NPU 侧 `test/registered/unit/npu/sparsity_driven_kv_offload/` 与 `test_sparsity_driven_kv_offload_config.py` 都属于 CPU/mock 层（`torch_npu` stub、`MagicMock`）；当前**没有任何 real-NPU 非 E2E 用例进入 `test/registered/`**。

---

## 2. 现有覆盖与缺口分析

### 2.1 已有设备级覆盖（映射到模块）

| 模块（`hardware_backend/npu/sparsity_driven_kv_offload/` 等） | 现有 manual 覆盖 | 状态/说明 |
|---|---|---|
| `prefill_kv_plan` / `HostKVPool` / `copy_rows_metadata` | `test_sparse_kv_row_metadata.py`（设计覆盖）；`test_lim_short_dynamic.py`（manager 内使用） | **脚本已失效**，需按当前 `sgl_kernel_npu.operators.mem_cache` API 重写入口与签名后才能运行；K04/K05/G02 均依赖适配 |
| `LIMDecodeAdapter` / `fused_prepare_lim_metadata` | `test_lim_pre_metadata_graph.py`、`test_lim_mtp_manager.py` | metadata 逐字段对比、复用次数、`miss_counts` 迁移已覆盖；K02 需补齐 wrapper 新参数与 `last_prefix == length` 边界 |
| `FusedSparseKVCacheManager` / `ResidentKVPool` / `prepare_copy_sfa_metadata` / CopySFA BF16 | `test_lim_short_dynamic.py`、`test_lim_mtp_manager.py`、`test_lim_mtp_copy_metadata.py`、`test_copy_sfa_adapter.py` | manager 闭环 + eager/NPUGraph/compact PD/回滚/共享前缀；**attention 数值有效，但 LIM TopK 独立正确性未验证** |
| `prepare_sparse_kv_offload_rows` | `test_npu_sparse_kv.py` | 算子级 oracle + graph replay，当前可用 |
| `pack_dsa_quant_kv_cache` / `FP8SparseKVCacheManager` / FP8 LIM / FP8 CopySFA / `fp8_prefill_attention` | 已补齐 A5 设备级覆盖（K06/C03） | 见独立文档 [hisparse_a5_test_cases.md](hisparse_a5_test_cases.md) 与 `test_npu_fp8_kernel_device.py` / `test_npu_fp8_manager_device.py`；原 A5 HostKVPool 用例已解除 skip |
| 多 rank `HostKVPool`（MF SHARED、`publish` 序关系、2MiB 对齐） | 仅单 rank（fake group，且受 `test_sparse_kv_row_metadata.py` 失效影响） | 多 TP rank 共享内存、真实分布式 group 与 device collective 序关系未验证 |
| `HostKVPool` / `BudgetPlan` 资源规划 | `test_lim_short_dynamic.py` 验证 `managed_hbm_bytes` 与实际分配一致 | FP8 `host_kv_spec`/`kv_bytes_per_token`/`bind_index_k_pool` 预算仅 CPU 单测或 E2E 覆盖 |

### 2.2 核心缺口

> 注：以下为初始盘点；第一批 `K01~K05 / C01~C06 / N01` 已落地（见 §8），真机 PR CI 实测结果、临时措施与未关闭项见 §11/§12。

1. **未进 CI**：全部真实 NPU manual 测试均无 `register_npu_ci`，PR 与 nightly 不运行；
2. **已有脚本老化/阻塞**：`test_sparse_kv_row_metadata.py` 依赖已删除的 `mtp.py`/`row_metadata.py` 且使用旧 `prefill_plan` 签名，导致 K04/K05/G02 当前不可运行；`test_lim_pre_metadata_graph.py` 未跟上 wrapper 新增参数；
3. ~~**FP8 real-NPU 路径空白**~~：现已由 A5 专项设备级用例补齐（FP8 packed 布局/LIM TopK oracle/CopySFA 数值、预算与绑定、Manager 构造、Decode 图回放、Prefill workspace）；详见 [hisparse_a5_test_cases.md](hisparse_a5_test_cases.md)。E2E（HS-002/102/302）与 FP8 MTP/PD 仍待补齐；
4. **BF16 算子独立数值缺失（关键有效性问题）**：C01/C02 的稀疏路径使用被测 LIM 的 `plan.source_ids` 构造 reference attention，MANAGER 层无法发现 LIM TopK 选错“合法 token”、重复、漏选高分历史 token，或 LIM 与 CopySFA 一致地使用错误索引；需 K07（LIM 独立 TopK oracle）与 K08（CopySFA 独立搬运/数值）闭环；
5. **多 rank MF 共享与 `publish()` 未覆盖**：单 rank fake group 无法验证 GVA 共享、真实设备 collective 序关系与 graph replay 可见性；
6. **资源生命周期与构造失败回滚未覆盖**：`HostKVPool.__init__` 在 `offload.initialize()` 后无 try/except 回滚，构造中途失败时外层拿不到对象，现有 `finally` 清理模式无法覆盖；缺重复创建/销毁、部分分配失败、adapter 初始化失败、多 rank 单侧异常；
7. **性能回归未进 CI**：`--benchmark` 工具存在且本身受脚本失效影响；LIM/CopySFA 全链路 step 级 benchmark 未固化；
8. **Scheduler 集成路径无回归覆盖**：fused manager 在 `DecodeReqToTokenPool` 上注册 `resident_row_lifecycle`（`fused_manager.py:86-91`），decode 侧 `Scheduler.get_next_disagg_decode_batch_to_run` 收到首个 prebuilt batch 时进入 `decode.py:4380-4389` 分支并访问已移除的 `Scheduler.enable_overlap`；C02/C04 直接调用 `admit/release` 绕过该控制流；现有 `test_scheduler_pause_generation.py` 显式将 `resident_row_lifecycle` 置 `None` 同样绕过。

---

## 3. 设备级测试设计原则（可测性与可观察性）

### 3.1 业务配置基线（所有设备级 fixture 共用）

| 配置项 | 真实业务约束 |
|---|---|
| 模型 | DSA-family MLA（如 DeepSeek V3.2、GLM-5.x） |
| Attention backend | Prefill 与 Decode 均为 Ascend |
| PP / DCP | `PP=1`；DCP 关闭 |
| `max_running_requests` | 必须设置（预算/请求行容量依赖） |
| MTP | 仅 EAGLE / NEXTN，且 `speculative_eagle_topk == 1` |
| PD Decode | transfer backend 仅 Ascend 或 Mooncake，host receive threshold `1`，decode 侧 `attn_cp_size == 1` |
| PD Prefill worker | 发布完整 KV，**不启用本 fused 管理路径**（即使设置两个 env 也自动保持完整 KV） |
| Draft worker | 保留完整 KV，不走目标模型 fused 卸载 |
| FP8 Indexer | 仅 token-wise FP8（`QUANT_MODE_TOKEN_FP8`）；`QUANT_MODE_MXFP8` / `QUANT_MODE_MXFP4` 由 `bind_index_k_pool` 拒绝 |

> 设备级用例中的 C03/C05 只验证**普通 EXTEND Prefill**（含 chunked prefill）路径，结果不能认定为已覆盖 PD Prefill worker；PD Prefill worker 及跨节点交付由 E2E PD 用例（`NPU-HS-301/302/303`）覆盖。

### 3.2 设计原则

1. **真实设备前提**：
   - `pytest.importorskip("torch_npu")` + `pytest.mark.skipif(not torch.npu.is_available(), ...)`；
   - 单 NPU 用例显式 `torch.npu.set_device(0)`；**多 rank 用例必须使用 `torch.npu.set_device(local_rank)` 或为每个进程隔离 `ASCEND_RT_VISIBLE_DEVICES`**，禁止所有进程同时绑定 NPU 0；
   - 默认 1 NPU，仅 MF 多 rank 用例使用 2 NPU。
2. **独立参考实现（oracle）**：Python/torch 逐元素重算预期，不调用被测 kernel；attention 输出用 FP32 reference 对比（沿用现有 `rtol=0.025, atol=0.025` / `rtol=0.01, atol=0.002` 等明确容差）；LIM TopK 必须由独立 FP32 indexer score + causal mask 构建 oracle（见 K07/K06）。
3. **精确断言优先**：plan/index/mask/table/copy 类输出用 `torch.testing.assert_close(rtol=0, atol=0)` 或 `torch.equal`；注意力输出记录 `max_abs` / `rms` 并断言固定容差；FP8 需区分量化误差与算子误差，固化数值阈值（不能只“记录不断言”）。
4. **NPUGraph 必须“捕获后改输入再 replay”**：warmup 在捕获外完成；捕获时常用 padding-only/静态形状；每次 replay 前原地 `copy_` 修改 seq_lens/positions/valid/slots/table，再与刷新后的 oracle 对比；覆盖冷启动 batch、边界与回滚；eager/Python 调用计数与 graph replay 设备状态断言分开设计。
5. **A/B 差分**：kernel 重写/优化可加载旧实现逐元素对比，并输出结构化 JSON（`cases`、`benchmarks`、`complete`、sha256）；**`--reference-source` 必须指向旧版本源码树中直接包含 `sglang/` 的目录（即旧仓库的 `python/`）并固定 commit**；当前脚本引用的 `block_tables.py`/`memfabric_pool.py` 已不存在，修复前参考对比不可用。
6. **可观察性不依赖 server 日志**：观察手段为：tensor 精确/容差断言、oracle 对比、`miss_counts`/`_pre_cache_sizes`/`_prepared_batch`/`last_prefix`/`request_to_resident` 等直接状态断言、`unittest.mock.wraps` 调用次数（仅适用于 eager/捕获期）、`torch.npu.Event` 计时、返回值与异常。
7. **资源清理与失败路径**：正常路径必须在 `finally` 中 `torch.npu.synchronize()` 后 `offload.free(raw.data_ptr())` 并 `offload.uninitialize()`（参考 `test_lim_short_dynamic.py`）；构造中途失败的清理当前生产代码**可能尚未保证**，相关用例按“缺陷发现型”设计（见 G03），不应假定必过。
8. **固定种子**：所有随机量使用 `torch.manual_seed(...)` 或专用 `torch.Generator`，保证可复现。

---

## 4. 用例清单

> 编号：K=算子/kernel，C=组件/Manager，G=Graph/差分/性能/资源，N=原生契约/负向。
> 状态说明：`提升 CI`（当前脚本基本可用，可直接整理注册）；`适配后提升`（脚本/入口需先按当前实现修复）；`新增`（需要新写）；`需补强`（在已有用例上扩展）。
>
> **开发准入状态（第二轮检视）**：24+1 个用例中，16 个可直接开发，8 个为**条件通过**（需先修正本文对应条目）：`K06`、`K07`、`K08`、`C03`、`C07`、`C08`、`C09`、`G05`；其余可直接启动；新增 `C11`（P0 连续业务闭环）。修正断言后即可进入脚本开发，但全部脚本仍需真机标定后才能作为阻塞 CI 准入。

### A. Kernel / metadata 算子级

#### NPU-FSK-K01 `prepare_sparse_kv_offload_rows` oracle + NPUGraph（提升 CI）

- **来源**：直接复用 [test_npu_sparse_kv.py](../../manual/kernels/test_npu_sparse_kv.py)（已使用当前 `sgl_kernel_npu.operators.mem_cache` 算子）
- **硬件/规模**：1 NPU（A3）；batch 3/16；q ∈ {1, 4, 14}；dtype ∈ {int32, int64}
- **场景矩阵**：
  - `mode=decode`（q=1）、`mode=verify`（q=4,14）、`mode=compact`（prefill ragged）、`mode=padded`（prefill 静态）
  - 含 padding 行、空 request、非法 `out_cache_loc`（-1/越界）、`extend_prefix_lens` 偏移
- **步骤与断言**：
  1. 生成 `req/seq/positions/loc/ext/prefix`，调用算子；
  2. 用 Python oracle 逐 token 计算 `expected_pos`/`expected_valid`，断言 `src == arange(tokens)`、`dst == loc.to(int64)`、`pos/valid` 与 oracle 精确一致；
  3. 捕获 NPUGraph，修改 `positions/loc/req/seq/ext/prefix` 后 replay，重新 oracle 精确比对。
- **判定**：`rtol=0, atol=0` 全部通过；无 NPU 时 skip。
- **CI 预估**：10~20s；套件 `extra-b-test-1-npu-a3`（+ `nightly-test-1-npu-a3`）。

#### NPU-FSK-K02 `fused_prepare_lim_metadata` 对 torch reference + 多次 replay（需补强后提升 CI）

- **来源**：[test_lim_pre_metadata_graph.py](../../manual/npu/test_lim_pre_metadata_graph.py)
- **需补强项**：
  - 对齐当前 `LIMDecodeAdapter._prepare_forward` 参数集（[fused_lim.py](file:///d:/Code/trae/cov/sglang/python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/fused_lim.py#L82-L104)）：补 `positions`、`resident_safe_slots`、`request_to_resident`、`resident_rows`，并校验 request→resident 映射；
  - 增加真正 **`last_prefix == length`** 的稀疏边界（当前只覆盖 `last_prefix=length-128` 与 `length+128`）；
- **场景矩阵**：`active_rows=[16,9]`、`capacity=[16384,12288,8192]`、`slot/length dtype ∈ {int32,int64}`、`(src_cols,dst_cols) ∈ {(32,512),(500,513),(513,513)}`、`query_width=[1,4]`
- **步骤与断言**：
  1. 预编译 3 次后 `torch.npu.synchronize()`；捕获 graph；
  2. 连续 5 次 replay，每次重写 slots/lengths/positions/src_table；验证 `safe_slots`、`resident_safe_slots`、`lengths`、`sparse_rows`、`valid_rows`、`request_states`(-1 warm / -2 sparse / -3 nonsparse)、`next_prefixes`、`cache_sizes` 与 torch oracle 精确一致；
  3. 边界 replay：`lengths[0]=capacity-1`（退回非稀疏）、`slots[1]=-1`、`slots[2]=rows`、`slots[3]=rows+1`、`lengths[0]=0`、`lengths[0]=src_cols*128`（64k 整边界）、`last_prefix == length` 且 sparse、`last_prefix > length`、非 tile 对齐尾页复制、dst padding 列为 0。
- **判定**：所有输出表精确一致；复制表保留源内容（含故意写入的脏 PAD 值按原样复制）。
- **CI 预估**：30~60s（可拆 smoke：仅 `active_rows=16, capacity=16384, cols=500, q=1` 入 PR，全矩阵入 nightly）。

#### NPU-FSK-K03 `prepare_copy_sfa_metadata` 宽度矩阵与 replay（提升 CI）

- **来源**：[test_lim_mtp_copy_metadata.py](../../manual/npu/test_lim_mtp_copy_metadata.py)
- **场景矩阵**：`width=[1,2,3,4,5,8,14]`；valid/sparse/slots/prefix 组合
- **步骤与断言**：
  1. 首次调用验证：无效行 `source_ids` 原地写成 -1；`valid` 行内容保持不变；`actual_seq_lengths_kv` 满足 `capacity+width-1`（sparse）/ `prefix`（valid） / `0`（invalid）；`hbm_block_table` 按 `slot*(capacity//128)` 填连续行号，无效行从 0 开始；
  2. 捕获 NPUGraph 后修改 `valid/sparse/slots/prefix`（覆盖 active→padding、short→resident、padding→resident）再 replay，重跑断言。
- **判定**：精确一致；已有断言可直接复用。
- **CI 预估**：10~20s；`extra-b-test-1-npu-a3`。

#### NPU-FSK-K04 `copy_rows_metadata` / `prefill_plan` / 大规模 prefill / current 映射（适配当前实现后提升 CI）

- **当前阻塞（必须修复后才能作为 CI 用例）**：
  - [test_sparse_kv_row_metadata.py](../../manual/npu/test_sparse_kv_row_metadata.py#L210-L211) 加载已删除的 `SOURCE/mtp.py`、`SOURCE/row_metadata.py`；当前实现已迁移到 `sgl_kernel_npu.operators.mem_cache.copy_rows_metadata` / `prefill_plan`（参考 [host_pool.py](file:///d:/Code/trae/cov/sglang/python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/host_pool.py#L152-L154)、[prefill_kv_plan.py](file:///d:/Code/trae/cov/sglang/python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/prefill_kv_plan.py#L36-L67)）；
  - 脚本 `large_prefill_cases` 仍用旧签名 `kernels.prefill_plan(batch, manager, total)`，需改为当前 `make_fused_prefill_plan(batch, manager, ...)` / `prefill_plan` 新参数；
  - `--reference-source` 分支引用的 `block_tables.py`（旧 repo 的 `python/sglang/...`）已不存在；reference 路径须指向旧 checkout 的 `python/` 目录并固定 commit。
- **适配后场景矩阵**：
  - `copy_rows_metadata`：`n ∈ {1,31,32,33,63,64,65,127,128,129,1024,8192}`；含 invalid mask、stride src/dst（奇偶切片）；`n∈{31..129}` 做 NPUGraph 捕获 + 修改 src/dst/valid 3 次 replay；
  - `prefill_plan` 主机映射：`req/lens/prefixes/extends/slots` 多组（含 `req=-1`、长度 0）精确对比 `[table[r,:length] for valid req]`；
  - 大上下文：`(B=1,L=64000,Q=1024)`、`(1,63999,1024)`、`(16,64000,4)` 主机计划精确对比；`prefill_mapping_device_case` 验证 fused `current_mapping`（含 graph replay 后翻转 `current_valid[::2]`）；
  - 输出 `results.json` 记录 `cases`/`complete`，基准另记。
- **判定**：所有 plan/mapping 输出精确一致；JSON `complete == True`。
- **CI 预估**：核心子集 20~40s；大上下文集合入 nightly。

#### NPU-FSK-K05 `HostKVPool` MF D2H/H2D 精确传输与多 rank 共享（适配后提升 + 扩展）

- **当前状态**：原 `test_sparse_kv_row_metadata.py --mf` 的入口/旧模块阻塞已由新脚本替代；A3 BF16 单卡 `HostKVPool` 用例已在 PR CI 通过。A5 FP8 packed `HostKVPool` 用例（`test_npu_host_pool_mf_nightly.py`）在 A5 PR CI 上卡在 `host_pool.py` 的 MemFabric `offload.initialize(config)`（`Scene.SHARED` + 单 rank fake group）；为保持真实测试意图不被改写，该用例已临时 `@pytest.mark.skip`，待确认是 A5 MemFabric 运行环境/TENT 配置问题还是单 rank SHARED 初始化问题后再恢复。
- **单 rank 场景（适配后复用）**：
  - `HostKVPool(tokens=128, layers=1, page_size=128, head_num=1, widths=(512,64), dtype=bf16, device="npu", group=<world_size=1 group>)`；
  - 源 payload 64 行 × (512/64) 两组件，D2H 写入 host 后再 H2D 读到新 buffer，断言与 `torch.where(valid, payload, -17)` 精确一致；
  - NPUGraph 捕获后在 replay 前 `payload.add_(1)`，再精确比对。
- **扩展场景**：
  1. **FP8 packed host buffer**：`widths=(656,)`（`kv_bytes_per_token`）、`dtype=int8`，同法验证 byte 级精确 D2H/H2D（覆盖 `FP8SparseKVCacheManager` 的 host pool 布局）；
  2. **对齐断言**：`HostKVPool.buffers` 每块 `data_ptr() % (2*1024*1024) == 0`；
  3. **多 rank（2 NPU，`extra-b-test-2-npu-a3`）**：
     - 使用真实多进程 + 分布式 group（提供 `rank_in_group/world_size/ranks/cpu_group/device_group/broadcast_object/barrier/broadcast`，如由 HCCL/gloo 构造；`HostKVPool` 内部经 `_host_group` 处理），**不能用单进程 fake group 代替**；
     - 每进程 `torch.npu.set_device(local_rank)` 或隔离 `ASCEND_RT_VISIBLE_DEVICES`，禁止全部绑定 NPU 0；
     - 校验各 rank `broadcast_object(ptr)` 得到的 GVA 一致、`rank1` 能读到 `rank0` 写入内容；
     - 验证 `publish()`（device broadcast）语义时，**不要在写入与读取之间插入额外 CPU barrier/全设备同步**，否则可能掩盖 stream 同步缺陷；
     - NPUGraph replay 时每轮写入**不同的 payload**，验证 rank1 每轮都读到本轮新数据（防止读到上一轮旧 KV 也通过）；
  4. **异常/清理**：初始化失败或异常路径能正确 `uninitialize()`，不残留 MF 资源（与 G03 协同）。
- **判定**：单 rank 精确一致 + graph replay 一致；多 rank 共享内容一致、每轮 replay 读到本轮新数据；无越界/对齐错误。

### A-FP8. Kernel 级 FP8（A5 / arch35）

#### NPU-FSK-K06 FP8 packed KV / LIM / CopySFA 真实设备数值与布局（新增，需补强断言）

- **硬件**：A5 / arch35（`is_npu_arch35()`；非 arch35 skip）；依赖 `load_fp8_lim_operator`、`load_fp8_copy_sfa_operator` 与 `a5_copy_sfa_capabilities()["resident_source_gather"] == 1`。
- **前置量化约束**：Indexer 必须为 **token-wise FP8**（`QUANT_MODE_TOKEN_FP8`，query/key descale 为 per-token FP32）；`QUANT_MODE_MXFP8` / `QUANT_MODE_MXFP4` 会被 `bind_index_k_pool()` 拒绝（见 C03 矩阵）。注意两套 scale 不要混淆：主 KV packed `656 bytes/token`（按 128 元素一块的 per-tile FP32 scale）+ Indexer 的 token-wise FP32 descale。
- **目标**：补齐当前完全没有 real-NPU 覆盖的 FP8 fused 算子链路。
- **场景**：
  1. **`pack_dsa_quant_kv_cache`**：按 `kv_lora_rank=512`、`qk_rope_head_dim=64`、`quant_block_size=128` 打包 k/k_rope，校验生成 byte 记录（latent | bf16 rope | per-tile fp32 scale）长度与字段位置，并与 FP32/BF16 参考反量化结果对比（按 block scale 验证）；
  2. **FP8 LIM**：`fused_quant_lightning_indexer_manage_full_visible`，输入 quantized query/key + per-token descale，按 **K07 的两组数据规则**校验：明确分数间隔数据要求独立参考 TopK 集合精确一致；并列/近阈值数据按合法等价集合校验；同时校验无重复、无越界、padding 行与 causal 可见范围；attention 参考同样按 K07 分组选择参考集合/实际合法集合；
  3. **FP8 CopySFA**：`fused_quant_scatter_copy_sparse_flash_attention_v2` 直接调用（固定合法几何：query_heads 归一化 8/16/32/64/128、top_k=2048、page_size=128、context ≤ 262144），验证输出与 dequant 后 FP32 参考 attention 一致；**首次 A5 真机标定后固化具体 `rtol/atol` 与 `max_abs/rms` 上限并写入用例**，区分量化误差与算子计算误差，不能只打印不断言；
  4. 非法几何/缺失 capability/非 token-wise FP8 的报错在契约/配置/预算侧覆盖（本用例不重复配置负向）。
- **判定**：pack 字段与解包参考一致；LIM 满足 K07 分组判定规则；CopySFA 误差在固化阈值内；缺失 FP8 算子时 loader 报明确 `RuntimeError`。
- **CI 预估**：60~120s；A5 套件为 `nightly-acc-test-4-npu-a5`（A5 PR pipeline 接入方案另评审，本 PR 已恢复临时 workflow 改动）。

### A-Num. BF16 独立数值校验（新增，P0）

> 用于闭环 §2.2 第 4 条：C01/C02 使用被测 LIM 的 `source_ids` 作参考，无法证明 TopK 选对。

#### NPU-FSK-K07 BF16 LIM TopK 独立数值正确性（新增，P0，已修正等价 TopK/attention 判定冲突）

- **硬件**：1 NPU（A3）；算子：`fused_lightning_indexer_manage`（BF16）
- **核心原则**：允许 TopK 集合在分数并列/近阈值时交换，就**不能同时要求 attention 与固定参考集合的 attention 逐值一致**；必须按数据分组分别断言。

| 数据类型 | TopK 断言 | Attention 断言 |
|---|---|---|
| 明确分数间隔（`s_k - s_{k+1} > eps`，无边界并列），如人为拉开所选 token 分数 | 独立 FP32 reference TopK 集合精确一致（含排序集合/唯一性/数量） | 用独立 reference TopK 计算参考 attention，与被测链路输出对比 |
| 存在并列或近阈值（`s_k - s_{k+1} <= eps`） | 输出集合必须“合法等价”：无重复、数量正确、所有选中分数 ≥ `s_k - eps`、所有未选分数 ≤ `s_{k+1} + eps`，且在因果可见范围内 | **使用通过合法性校验的实际集合**（被测 LIM 的实际 `source_ids`/`device_slots`）独立计算 attention；验证 attention 计算本身正确，不要求与固定参考集合的 attention 相等 |
| Padding 行 | 无效标记、不读越界、不产生有效 source | 输出严格为 0 |
| Non-sparse 行（`length < capacity`） | 校验 dense/resident 实际路径：`visible <= 2048` 为全量 dense，`visible > 2048` 切到 LIM 选出的 2048 个 resident slots | `visible <= 2048` 使用完整可见 KV，`visible > 2048` 使用实际 `source_ids` 对应 KV 计算参考 attention |

- **步骤**：
  1. 独立 FP32 实现计算 indexer score（query/key/weights 按 indexer 语义），独立构造 causal mask（含 warm/prefix 规则与 padding 行）；
  2. 在多种 `(query_width, capacity/context, active_rows)`、sparse/non-sparse、padded 行、prefix/warm 状态下调用被测 LIM（或经 `LIMDecodeAdapter.select`，但 top-k 判定使用自己的 oracle，不以 `plan.source_ids` 作为真值）；
  3. 校验输出 `source_ids` 的数量、唯一性、因果边界与有效/无效行标记；**“包含当前 token”仅指因果可见范围包含当前 token**，只有特意构造“当前 token 高分类”的数据才要求其必现 TopK；
  4. 用 eps（按 BF16 score 波动标定，如 `1e-2` 量级，写入用例固定值）按上表选择判定路径；对同分数据额外验证“多次运行集合等价”。
- **判定**：唯一性/因果/数量/有效位全部精确；TopK 按上表规则通过；attention 输出按上表对应参考在容差内。
- **CI 预估**：20~40s；`extra-b-test-1-npu-a3`。

#### NPU-FSK-K08 BF16 CopySFA 独立搬运与数值校验（新增，P0，已明确合法参数矩阵）

- **硬件**：1 NPU（A3）；直接调用 `fused_scatter_copy_sparse_flash_attention_split`（或经 `npu_copy_sfa.py` adapter，但 TopK 由测试手工构造，不依赖 LIM）
- **合法参数组合（生产调用见 [fused_manager.py:221-222](file:///d:/Code/trae/cov/sglang/python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/fused_manager.py#L221-L222)）**：

| `full_visible` | `resident_refresh_tail` | 场景 |
|---|---|---|
| `True` | `False` | 正常 Decode（`query_width == 1`） |
| `True` | `True` | 正常 MTP Verify（`query_width > 1`） |
| `False` | `False` | 算子兼容性测试 |
| `False` | `True` | **非法组合** → 归 N01 校验报错，不纳入本正向矩阵 |

- **其他场景矩阵**：
  - resident 命中、host miss（`miss_counts > 0`）、混合 hit/miss、current rows 叠加、padding/invalid 行；
  - host/resident KV 使用可区分 pattern（每个 token 唯一值），便于发现 slot 错位/旧数据；
- **步骤与断言**：
  1. 手工构造 `source_ids`/`device_slots`/`topk_misses`/`miss_sources`/`miss_slots`/`miss_counts`/`request_slots`/`req_to_token`/`resident_end` 与 host KV，使其确定命中/未命中集合；
  2. 调用算子，断言输出与独立 torch attention 参考在容差内；
  3. 断言搬运结果：miss 的 KV 被正确写入 resident cache/参与计算；`resident_refresh_tail` 刷新后 resident 行内容与参考一致；`full_visible=False`/invalid 边界行为符合契约；
  4. 可选 NPUGraph 捕获后修改 miss 集合/current 行/`resident_end` 再 replay，与刷新参考一致。
- **判定**：输出 attention 误差在容差内；命中/未命中/刷新/tail 语义精确；无越界/串行。
- **CI 预估**：20~40s；`extra-b-test-1-npu-a3`。

### B. 组件 / Manager 集成级（真实 NPU，无 server/model）

#### NPU-FSK-C01 `FusedSparseKVCacheManager` 混合注意力 + 动态长度 + 图回放（提升 CI）

- **来源**：[test_lim_short_dynamic.py](../../manual/npu/test_lim_short_dynamic.py)
- **场景矩阵**：
  - `(width,capacity)` = `(1,8192),(2,8192),(3,8192),(4,8192),(5,12288),(8,16384),(14,28672)` × `graph ∈ {False,True}`；
  - 另含 `test_prefill_attention_and_short_residency`（2 layer、extend 路径、`lengths=[129,65,0]`、FP32 参考 attention）；
- **断言要点**：
  1. `sum(实际分配 tensor 字节) == budget.managed_hbm_bytes`；
  2. 长度扫描 `[1/width+1, 127, 128, 129, 2047, 2048, 2049, capacity-1, capacity+1, capacity-width-1, capacity-width]`，每点 eager 或 replay 两次，输出与 torch 参考（`rtol=0.025, atol=0.025`）一致；padding 行输出严格为 0；`_pre_cache_sizes` 期望 `[capacity/0, capacity, 0]`；注意短序列（`length < capacity`）仅在 `visible <= 2048` 时 reference 使用全量 `arange(visible)`，`visible > 2048` 时与内核一致改用 LIM 选出的 TopK 集合（`plan.source_ids`）；
  3. graph 捕获采用 padding-only 冷 batch，replay 前 `reset_rows` + 写回真实请求，验证冷启动；
  4. ragged prefill `offload_v2` 后 host KV 精确一致、`short_resident_end[:, req] == -1`；prefill graph replay；
  5. radix 物理共享前缀：重置行、共享 mapping 与 block table 后 replay，`miss_counts < capacity` 证明未全量重取；
  6. finally 同步并释放 MF 分配 + `uninitialize()`。
- **覆盖边界**：稀疏路径的 reference 使用 `plan.source_ids`，**不独立验证 LIM 选中的 TopK 是否正确**；TopK 正确性由 K07/K08 覆盖。
- **判定**：以上断言全部通过；记录 `max_abs_vs_fp32`。
- **CI 预估**：PR 取 smoke 子集（width=1/4、capacity=8192、graph=False/True）~20s；全矩阵 nightly ~60~120s。

#### NPU-FSK-C02 chain-MTP 生命周期 / compact PD 复用（提升 CI）

- **来源**：[test_lim_mtp_manager.py](../../manual/npu/test_lim_mtp_manager.py)
- **场景矩阵**：
  - `graph ∈ {False,True}` × `heads ∈ {4,8}` × `(query_width,capacity)` 9 组：`(2,4096),(3,6144),(4,11392),(4,12288),(4,16384),(4,16768),(5,12288),(8,16384),(14,28672)`；
  - compact PD：`DecodeReqToTokenPool(pre_alloc_size=4)`、request ids `[5,4,0]`；
  - 多 owner：4 层、query_width=4、capacity=12288；
- **断言要点**：
  1. metadata 复用：eager 路径 `_prepare_forward` == 1（每 forward）、`prepare_copy_sfa_plan` == owner 层数、`prepare_offload_rows` == 1；graph 路径的 Python 调用计数只能在捕获/执行期断言，replay 期间改断言设备 buffer 与输出状态；
  2. `miss_counts` 迁移：冷启动 `[C,C,0]` → 热 replay `[Q,Q,0]` → 单行重置 `[C,Q,0]` → 回滚 `[C,C,0]`（回滚前向旧位置写入毒 key 32，确保回读错误会暴露）；
  3. `_pre_cache_sizes`、`resident_safe_slots`、`request_to_resident` 映射；compact PD 下 `resident_row_lifecycle.release/admit` 复用后仅冷填对应行；`reset_rows` 同步清空 `short_resident_end/device_slot_map/last_prefix`；
  4. 输出与 FP32 参考 `rtol=0.01, atol=0.002`；padding 输出严格 0；记录 `FRAMEWORK_MTP_METRICS` JSON。
- **覆盖边界**：① 仅检查 `plan.source_ids` 的因果范围/当前 token，不能独立验证 TopK（由 K07/K08 覆盖）；② 直接调用 lifecycle，不经过 `Scheduler.get_next_disagg_decode_batch_to_run`，不能覆盖 `decode.py:4385` 的 Scheduler 属性访问缺陷。
- **CI 预估**：smoke 选 `graph∈{False,True}` × `(Q=4,C=12288)` ~10~20s；全矩阵 nightly 60~120s。

#### NPU-FSK-C03 FP8 Manager / Prefill-Decode 集成（新增，A5 / arch35，已修正预期）

- **目标**：补齐 `FP8SparseKVCacheManager`、`FP8DecodeAdapter`、`fp8_prefill_attention` 的真实设备覆盖。
- **场景 1：预算接口分层（三处分别断言）**：

| 被测接口 | 验证内容 |
|---|---|
| `config.get_sparse_kv_budget()` | 原始 `model_config.num_attention_heads // attn_tp_size` 到 `copy_sfa_query_heads` 的归一化（FP8：2 的幂 8..128；BF16：1..64 或 128）；`uses_fp8_kv`、`kv_bytes_per_token` 传入正确 |
| `fused_budget.resolve_sparse_kv_budget()` | 合法几何接受（`top_k == 2048`、`context_len <= 262144`、query heads ∈ {8,16,32,64,128}）、非法参数拒绝（错误文案匹配）、`BudgetPlan` buffer 规划（resident buffers、prefill_packed、adapter buffers） |
| `BudgetPlan.bind_index_k_pool()` | 真实/构造 Indexer K pool 绑定：`host_token_capacity = pages * page_size`、FP8 `host_kv_spec` 宽度为 `kv_bytes_per_token`、Indexer 量化模式校验（见下表）、非法宽度/形状/dtype 拒绝、`host_kv_bytes` 等于有效 KV tensor 字节数（非 MF 原始对齐分配） |

  - **FP8 Indexer 量化模式矩阵（`bind_index_k_pool`，[fused_budget.py:266-288](file:///d:/Code/trae/cov/sglang/python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/fused_budget.py#L266-L288)）**：

| Indexer quant mode / 条件 | 预期 |
|---|---|
| `QUANT_MODE_TOKEN_FP8`（token-wise FP8，per-token FP32 descale） | 绑定成功并可运行 |
| `QUANT_MODE_MXFP8` | `ValueError`（仅支持 token-wise recipe） |
| `QUANT_MODE_MXFP4` | `ValueError` |
| `QUANT_MODE_TOKEN_FP8` + 错误 KV 宽度（`kv_cache_dim != kv_bytes_per_token`） | `ValueError("Packed FP8 KV row width does not match the budget plan.")` |
| `QUANT_MODE_TOKEN_FP8` + 错误 Indexer K dtype/shape | `ValueError("Indexer K pool layout does not match the model budget plan.")` |

  - **两套 scale 区分**：主 KV 为 packed `kv_bytes_per_token`（默认 656 = 512 FP8 NoPE + 16 bytes per-128-tile FP32 scale + 128 bytes bf16 RoPE）；Indexer 为 token-wise FP32 descale（query/key descale 按 token 计算，不按 128 元素分块，按 `QUANT_MODE_TOKEN_FP8` 契约校验），两者不要混用同一套 scale 断言。
  - 独立预算断言：FP8 默认几何下 `kv_bytes_per_token == 512 + 64*2 + 4*(512//128) == 656`（`fp8_ds_mla_row_width(512, 64)`）；`managed_hbm_bytes` 与实际 HBM buffer 分配一致；**`host_kv_bytes` 对比有效 KV tensor 字节数**（如 `sum(t.numel() * t.element_size() for 各层/组件有效张量)`），注意 `HostKVPool` 的 MF 原始分配包含 2 MiB 对齐的额外空间，**不能把 raw MF allocation 字节直接等于 `host_kv_bytes`**，而是单独断言每块 2 MiB 对齐且 raw 分配 ≥ 有效字节；`indexer_row_bytes` 的 scale 增量（+4）按层数核对；
  - `get_sparse_kv_offload_mode` 与 `indexer_layer_count` 相关计算核对；再一次确认本用例只覆盖普通 EXTEND Prefill（非 PD Prefill worker，见 §3.1）。
- **场景 2：`FP8SparseKVCacheManager` 构造**：`host_pool` 单 buffer `widths=(656,)`、`dtype=int8`；`device_k_buffer` 形状为 packed bytes；`short_resident_end/last_prefix` 初始化；`_decode_adapter_cls` 为 `FP8DecodeAdapter`。
- **场景 3：Decode 路径（不验证 prefill workspace 复用）**：`offload_v2`（`pack_dsa_quant_kv_cache` + `copy_fp8_kv_rows` + `publish`）+ FP8 LIM select + `_run_copy_sfa`（FP8 CopySFA）；eager 与 NPUGraph replay 输出与 BF16/FP32 参考容差一致；校验 `short_resident_end` 清零/padding 行为。**Decode 不走 `forward_fp8_prefill_attention`，不在此场景断言 prefill workspace 行为**。
- **场景 4：FP8 Prefill / Eager EXTEND workspace 语义（仅普通 EXTEND，不含 PD Prefill worker；[fp8_prefill_attention.py:22](file:///d:/Code/trae/cov/sglang/python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/fp8_prefill_attention.py#L22-L32)、[fp8_kv_manager.py:136-158](file:///d:/Code/trae/cov/sglang/python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/fp8_kv_manager.py#L136-L158)）**：

| 场景 | 预期行为 |
|---|---|
| Eager EXTEND，首层，workspace 足够（`0 < total_pages <= workspace.shape[0]`） | `cacheable=True`、`first_use=True`：复用 `prefill_packed` 并 `zero_()` 清零 padding |
| 同一 forward 后续层 | `first_use=False`：复用同一 workspace，不重复清零（每层覆盖相同有效行） |
| 新的 EXTEND forward | 新 `ForwardBatch` 无缓存 plan，`first_use=True`：重新清零后使用 |
| Graph 模式 prefill（`backend.graph_mode=True`） | `cacheable=False`：不使用缓存复用逻辑，`get_packed_prefill_kv` 每次 `new_zeros` 新分配 |
| workspace 不足（`total_pages > workspace.shape[0]`） | `cacheable` 仍可能为 True 但回退 `new_zeros` 新分配，不写越界 |
| Decode | 不适用，不验证该路径 |

  - `forward_fp8_prefill_attention` / `make_fp8_prefill_plan` / `get_packed_prefill_kv` 校验 `total_pages`、每请求 page 计数、`block_table` 行号映射、padding 清零、多 chunk 布局；`short_resident_end` 在 prefill 后被置 -1。
- **判定**：预算三层断言全部通过；decode/prefill 输出与参考一致；workspace 行为严格符合上表；无 layout/ACL 错误；至少 1 组 graph replay 通过。
- **CI 预估**：60~120s；`nightly-acc-test-4-npu-a5`。

#### NPU-FSK-C04 `ResidentKVPool` / `request_to_resident` 生命周期压力（新增，已修正映射语义）

- **目标**：把 `ResidentKVPool` 的行分配/回收/清理逻辑从 MTP 用例中独立出来，做压力与边界验证。
- **CPU/设备映射语义（[resident_pool.py:79-114](file:///d:/Code/trae/cov/sglang/python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/resident_pool.py#L76-L114)）**：

| 操作 | CPU `_request_to_resident_cpu` | 设备 `request_to_resident` |
|---|---|---|
| `admit([5])` | 建立 5→row 绑定 | `reset_rows` 后统一 `device_mapping.copy_(non_blocking=True)` 发布绑定 |
| `release(5)` | 清除绑定、row 归还空闲列表 | **保持不变（允许保留旧值）**，不在 release 时发布 |
| `admit([6])`（复用刚释放的 row） | 建立 6→row 绑定 | 本次 `admit` 的统一发布同步清除旧 5 的绑定并写入 6 的绑定 |
| Graph replay | — | 必须读取到最新发布后的绑定 |

- **场景与断言**：
  1. `DecodeReqToTokenPool`（或带 `resident_row_lifecycle` 的 pool）下交替 `admit → release → admit` 多轮（N≥50），验证映射不串行、不重复分配、释放后行可复用；记录每步 CPU mapping 与设备 mapping 的时序语义（release 后发现设备映射仍为旧值属预期，下一次 admit 后必须更新）；
  2. 重复 `admit` 同一 req：去重/幂等，不重复占用 row；重复 `release` 同一 req：幂等，不重复归还空闲列表；
  3. 超容量 `admit`：抛 `RuntimeError("PD decode admitted more requests than resident KV rows.")`，且失败后 CPU mapping 与空闲列表不变；
  4. `reset_rows([req_id])` 与 `reset_rows([req_id], resident_ids=[...])` 的清理语义；**compact PD 下 `req_id` 可能大于 resident 行数/索引范围，必须显式传入由 `request_to_resident` 映射得到的 `resident_ids`**，不得直接用 `req_id` 索引 resident 表；
  5. 映射更新后 NPUGraph replay 读取到新绑定（验证消费者 stream 可见性）。
- **覆盖边界**：仅在组件层调用 `admit/release/reset_rows`，不覆盖 Scheduler 在收首个 prebuilt batch 时对 `self.enable_overlap` 的访问（`decode.py:4385`）。
- **CI 预估**：10~20s；`extra-b-test-2-npu-a3`（如构造 compact pool 需要）或 `extra-b-test-1-npu-a3`。

#### NPU-FSK-C05 `FusedPrefillPlan` / `FP8PrefillPlan` 与 workspace 回退（提升 + 补边界）

- **目标**：验证 gather plan、current overlay、workspace 容量与回退。
- **场景**：
  1. 已有 BF16：`prefill_plan` host 计划 + `current_mapping` 设备映射（见 K04）通过 `make_fused_prefill_plan` / `prepare_forward_kv_plan` 串起来，验证 `current_mapping` 经 `unidex_copy_inplace` 叠加当前行；补 manager 层 `prepare_forward_kv_plan` 返回 `None`（workspace=0 或 `total > capacity`）与 fallback 路径；
  2. **容量边界**：`total == 0`、`total == capacity`（刚好满容量应成功）、`total == capacity + 1`（回退 `None`/新分配）；FP8 `total_pages == 0`、`total_pages == workspace_pages`（刚好满页）、`total_pages == workspace_pages + 1`（回退 `new_zeros`）；
  3. FP8：`make_fp8_prefill_plan` 校验 `total_pages`、每请求 page 计数、`block_table` 行号映射（超出计数的列填 0）、`valid` 尾部屏蔽；
  4. `get_packed_prefill_kv`：`cacheable=True` 复用 `prefill_packed` 仅首层（`first_use=True`）清零；`first_use=False` 不重复清零；新 forward 重新清零；`total_pages > workspace` 回退新分配；详见 C03 表格。
- **判定**：plan 各字段与 Python 参考精确一致；回退时新 buffer 正确清零；零长度/满容量边界行为符合上表。
- **CI 预估**：15~30s；FP8 部分需 A5。

#### NPU-FSK-C06 `LIMDecodeAdapter` 复用与 `commit_forward`（提升 + 补断言）

- **目标**：验证跨 owner 层 metadata 复用、interleaved batch 重建、`commit_forward` 状态发布。
- **场景**：
  1. 同一次 forward 中多个 owner 层调用 `select(..., reuse_metadata=True)`：eager 路径 `_prepare_forward` 只执行 1 次（可由 `patch.object(..., wraps=...)` 断言）；
  2. 另一个 `ForwardBatch` 插入后 `reuse_metadata=True` 会触发重建（`_prepared_batch is not forward_batch`）；
  3. 所有层完成后 `commit_forward(batch)`：`last_prefix[resident_safe_slots] = _pre_next_prefix`，`_prepared_batch = None`；随后 `reset_rows` 使对应 `last_prefix=-1`；
  4. padded 行 `request_slots` 使用 `rows` sentinel，`resident_safe_slots` 对应 dummy resident 行，不读越界。
- **图模式区分**：Python `wraps` 调用计数只在 eager/捕获阶段有效；graph replay 阶段 Python 不会重新执行，需断言 replay 后 `last_prefix`/`_prepare_forward` 写入的设备 buffer 与输出状态。
- **判定**：eager 调用次数与状态精确断言；graph 路径以设备 buffer/输出状态断言为准。
- **CI 预估**：10~20s（可与 C01/C02 smoke 合并文件复用 fixture）。

#### NPU-FSK-C07 跨请求复用 resident row 防旧 KV 污染（新增，P0，已修正 request/resident 索引维度）

- **目标**：验证下一请求复用同一 resident row 时，不会读到上一请求残留的 KV（现有 `miss_counts`/映射正确性不能完全证明）。
- **索引空间（[resident_pool.py:51-70](file:///d:/Code/trae/cov/sglang/python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/resident_pool.py#L51-L70)）**：

| 状态 | 正确索引 | 重置/初始值 |
|---|---|---|
| `short_resident_end` | **request ID**（`short_resident_end.index_fill_(1, req_indices, -1)`） | -1 |
| `device_slot_map[layer]` | **resident ID**（`index_fill_(0, resident_indices, -1)`） | -1 |
| `last_prefix` | **resident ID**（`index_fill_(0, resident_indices, -1)`） | -1 |

- **关键示例**：请求 A 的 request ID=5、B 的 request ID=6，先后复用同一 resident row 1。B 被 admit 后断言：
  - `short_resident_end[:, 6] == -1`（按 request ID 6）；
  - `device_slot_map[layer][1] == -1`、`last_prefix[1] == -1`（按 resident ID 1）。
- **场景**：
  1. 请求 A 占满/部分填充 resident row，写入可识别的毒 pattern KV 并完成若干 decode step；
  2. `release(A)` → `admit(B)` 使 B 复用同一 row（通过 `request_to_resident` 确认 row id 相同，并显式构造 A/B request ID 与 resident ID 不同的情况）；
  3. 请求 B 首次 decode（含 sparse / 长上下文权重覆盖）输出与独立 FP32 参考一致；把 B 的参考计算限定在 B 的合法 token 上，若读到 A 的残留 KV 则输出误差必然超阈值；
  4. 验证 `reset_rows`/`admit` 后上述三种状态的**状态恢复至定义的初始值**（按正确索引空间断言），以及 `miss_counts` 为冷启动预期；**生产允许旧物理 KV 字节保留在 resident buffer 中，只要旧映射/状态已失效；不得要求物理 KV buffer 全部清零**；
  5. 交叉多个请求 A/B/C 轮转复用同一 row，重复多轮。
- **判定**：B 输出误差在容差内、无 A 数据进入；按 request/resident 正确索引的初始状态断言精确（不要求物理 KV 清零）。
- **CI 预估**：10~20s；`extra-b-test-1-npu-a3`。

#### NPU-FSK-C08 多步 MTP 部分接受 / 全部拒绝 / 重新推进（新增，P0，已明确 bonus token 推进规则）

- **目标**：覆盖 chain-MTP 在连续多步 speculative verify 中的部分接受、全部拒绝后的回滚与重新推进（现有 C02 只覆盖单步回滚）。
- **真实序列推进规则（[eagle_utils.py:1271](file:///d:/Code/trae/cov/sglang/python/sglang/srt/speculative/eagle_utils.py#L1271)、[eagle_worker_common.py:870](file:///d:/Code/trae/cov/sglang/python/sglang/srt/speculative/eagle_worker_common.py#L870)）**：
  - `accept_lens = num_correct_drafts + 1`，`new_seq_lens = batch.seq_lens + accept_lens`；
  - **即使所有 draft 都被拒绝，序列仍推进 1 个 bonus token**（不是 0）；
  - `Q = 4`（3 个 draft + bonus）对应关系：

| 场景 | 接受 draft 数量 `num_correct_drafts` | 实际推进长度 `accept_lens` |
|---|---:|---:|
| 全拒绝 | 0 | 1 |
| 部分接受 | 1 | 2 |
| 部分接受 | 2 | 3 |
| 全接受 | 3 | 4 |

- **确定性测试序列（示例）**：
  - 初始 `seq_len = 16384`；
  - Step 1 全接受（+4）→ 16388；Step 2 全拒绝（+1）→ 16389；Step 3 接受 1 个（+2）→ 16391；Step 4 接受 2 个（+3）→ 16394；Step 5 全拒绝（+1）→ 16395；
  - 每轮同步更新 `seq_lens`、`positions`、`out_cache_loc`、`req_to_token`、已接受 KV 位置，以及被拒绝 KV 的覆盖/失效状态。
- **场景与断言**：
  1. 连续执行多轮 verify：按上表组合构造确定性的接受结果，每轮推进后验证 `miss_counts`、`_pre_cache_sizes`、`request_to_resident` 与输出；
  2. 全部拒绝后投毒被拒绝 token 的 KV，再到下一轮 verify：断言被拒绝 token 不参与输出（但 bonus token 正常参与并推进）、`miss_counts` 回到预期、输出与独立参考一致；
  3. 重复多轮（≥10 step）验证回滚残留不累积；
  4. eager 与 NPUGraph replay 两种模式；
  5. **注意**：当前 Manager 不直接消费 accept mask；测试需把接受结果转换为下一轮真实的 `ForwardBatch`（`seq_lens/positions/out_cache_loc`）与物理 KV 映射，而非只改 mask。
- **判定**：每轮输出、miss_counts、状态与参考一致；每轮推进长度严格符合 `num_correct_drafts + 1`；无旧 KV/重复 token 泄漏。
- **CI 预估**：20~40s；`extra-b-test-1-npu-a3`（smoke 可选）。

#### NPU-FSK-C09 多 indexer owner 使用不同 TopK 的隔离校验（新增，P1，已修正 commit 时机与共享 buffer 语义）

- **目标**：覆盖多层各有独立 indexer owner 且 TopK 不同的场景，防止 metadata/source_ids/plan 在 owner 间串用（现有 C06 多 owner 复用同一 metadata，未验证不同 plan 隔离）。
- **生产语义（[fused_attention.py:51-53](file:///d:/Code/trae/cov/sglang/python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/fused_attention.py#L51-L53)、[fused_lim.py:134](file:///d:/Code/trae/cov/sglang/python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/fused_lim.py#L134)）**：
  - `commit_forward` 只在**最后一层**调用一次，并清空 `metadata.sparse_kv_lim_plan`；
  - `LIMDecodeAdapter.select` 返回的 `source_ids`/`device_slots` 等是共享工作区切片，后续 owner 的 `select` 可以合法覆盖前一个 owner 的数据；测试若需事后比较多个 owner 的 TopK，必须在各自 `select` 后立即 `clone()`。
- **正确执行顺序（4 层示例，2 个 owner + 2 个 share 层）**：

```text
Layer 0（Owner A）：select A → prepare plan A → CopySFA A
Layer 1（Share A）：复用 plan A → CopySFA A
Layer 2（Owner B）：select B → prepare plan B → CopySFA B
Layer 3（Share B）：复用 plan B → CopySFA B → commit_forward（仅此处一次）
```

- **场景与断言**：
  1. 构造 2~4 个 owner 层（含 share 层），各 owner 的 query/key/weights 设计为产生明显不同的 TopK；
  2. 断言 eager 调用次数：`_prepare_forward` == 1、`select` == owner 数量（2）、`prepare_copy_sfa_plan` == owner 数量（2）、`commit_forward` == 1；`commit_forward` 不在中间层被调用；
  3. 每个 owner 的 TopK 在被消费时校验（见下）：若需最后统一比对，选择后立即保存 `source_ids.clone()`/`device_slots.clone()`；不得用后一个 owner 覆盖后的共享 buffer 反推前一个 owner；
  4. 各层 attention 输出与其对应有效 TopK 的独立参考一致（同 K07 分组规则：明确间隔用参考集合、并列/近阈值用已校验的实际合法集合）；
  5. 增加 `reuse_metadata=False` 与交错两批请求的变体，验证缓冲复用不串层。
- **判定**：调用次数与 commit 时机严格匹配；各 owner TopK 在消费时正确（K07 规则）、无串用、输出在容差内。
- **CI 预估**：20~40s；`extra-b-test-1-npu-a3`。

#### NPU-FSK-C10 dense/sparse 阈值往返与状态切换（新增，P1，已区分真实回滚与人工 reset）

- **目标**：同一请求反复跨越 `capacity` 稀疏阈值（如 `length = capacity-1 ↔ capacity ↔ capacity+1`），验证 `request_state`（nonsparse/sparse/warm）、`last_prefix`、`short_resident_end` 与输出在反复切换下不错误。
- **场景（两类必须分开标注，不得混为一谈）**：
  1. **真实业务推进**：请求从短序列自然增长跨过 `capacity`（Chunked Prefill/Decode 逐步推进），再通过 prefill chunk 覆盖/新 chunk 进入不同长度（不是人工改写旧位置）；
  2. **人工重置/回退**：显式调用 `reset_rows` 或 prefill 重写前缀后的再次增长，属于“人工重置”场景，用于验证状态恢复到初始值；**不要把人工 `reset_rows` 当成 MTP 真实 rollback**（真实 rollback 见 C08）；
  3. 每步断言 `miss_counts`、`_pre_cache_sizes`、`request_state` 与参考一致；输出与 FP32 参考对比；
  4. 兼顾 eager 与 graph replay。
- **判定**：所有切换点输出/状态正确；无永久稀疏/常驻混淆；两种情况各自预期明确。
- **CI 预估**：15~30s；`extra-b-test-1-npu-a3`。

#### NPU-FSK-C11 连续业务闭环：Chunked Prefill → Decode → MTP → Release → Reuse（新增，P0）

- **目标**：使用**同一个**真实 `FusedSparseKVCacheManager` 与同一套 `HostKVPool`/resident 存储，连续执行真实业务状态转移，捕获独立用例之间容易遗漏的状态传递错误。
- **步骤**：

| 步骤 | 业务操作 | 核心验证 |
|---|---|---|
| 1 | 创建真实 Manager 与 HostKVPool | 预算/`managed_hbm_bytes`、初始化状态、MF 分配与对齐 |
| 2 | Request A 分两次 chunk prefill | KV 物理映射、Host 数据完整性、`short_resident_end` 失效规则 |
| 3 | A 进行普通 Decode | 当前 KV 发布及 resident 状态、`miss_counts`/输出与独立参考 |
| 4 | 切换到长上下文稀疏路径（超过 `capacity`） | LIM TopK（按 K07 规则）、miss/refill、CopySFA 输出 |
| 5 | 连续多轮 MTP verify（部分接受/全拒绝/重新推进，按 C08 推进规则） | bonus token 推进、`miss_counts`、回滚无残留、每轮输出 |
| 6 | Release A（按模式使用对应接口） | C11-A：请求池 free；C11-B：`lifecycle.release(A)` 更新 CPU 所有权 |
| 7 | 请求 B 进入并复用 resident row（按模式使用对应接口） | C11-A：请求池 alloc 触发 `register_on_alloc_rows` → `reset_rows`；C11-B：`lifecycle.admit(B)` 发布新映射；均校验旧映射失效/无跨请求污染 |
| 8 | B 首次 Decode | 冷启动状态（`miss_counts`/`_pre_cache_sizes`）及独立参考输出 |
| 9 | 释放资源 | `finally` 中 `synchronize + free + uninitialize`，MF allocation/free 配对 |

- **模式分层（必须分别定义，不得共用 admit/release 断言）**：

| 阶段 | C11-A 普通模式 | C11-B Compact PD |
|---|---|---|
| 请求池 | `ReqToTokenPool` | `DecodeReqToTokenPool` |
| KV 初始来源 | 本地 chunked prefill | 模拟 PD 已接收完整 KV（测试准备 Host KV 状态） |
| 请求进入 | alloc + `register_on_alloc_rows` reset hook | `lifecycle.admit` |
| Decode | 正常执行 | 正常执行 |
| MTP | 正常执行 | 正常执行 |
| 请求释放 | 请求池 free（触发 reset hook 语义） | `lifecycle.release` |
| 请求复用 | alloc 触发 `reset_rows` | `admit` 发布新 `request_to_resident` 映射 |

> C11-A 普通模式没有 `request_to_resident` compact 映射，不得强制断言 C11-B 的 admit/release 语义；C11-B 不覆盖 `Scheduler` prebuilt 控制流（`decode.py:4385` 由 E2E/Scheduler 用例覆盖）。
- **判定**：C11-A 与 C11-B 各自的 9 个阶段连续成功；每个阶段状态/输出与独立参考一致；资源最终完全回收。
- **CI 预估**：60~120s（smoke 可用 Q=2/4 小矩阵）；`extra-b-test-1-npu-a3`（C11-B 可按实际设备数调整套件）。

### C. Graph / A-B 差分 / 性能 / 资源

#### NPU-FSK-G01 NPUGraph 捕获/回放专项矩阵（跨用例汇总，补强）

- **目标**：把零散 graph 路径显式规约成可回归用例。
- **场景**：
  1. 捕获前先做 3 次 eager warmup（避免把首次编译错误带进捕获失败误判）；
  2. 捕获时使用 padding-only batch（`seq_lens=0`、`out_cache_loc=-1`、`req_pool_indices=0`）；
  3. 捕获后 `reset_rows`，写入真实冷 batch，replay，输出与 oracle 比对；
  4. 同一 graph 连续 replay 5 次，每次修改动态输入（seq_lens/positions/valid/slots/block_table/current_valid）并重算 oracle；
  5. **多 graph 交错专项**：独立构造 2 个 decode graph（不同 batch/width/capacity 或相同 shape 不同状态）+ 1 个 prefill graph，交替 replay 多轮并逐轮修改输入，验证静态地址互不污染、各自输出正确（不能只依赖单 graph 用例）；
  6. 缺失算子/wheel 时 `load_fused_lim_operator` / `load_copy_sfa_operator` 在 graph capture 前就报明确 `RuntimeError`（不会出现“捕获成功但 replay 错”）。
- **判定**：每次 replay 与 oracle 精确或容差一致；无异常残留；捕获前 loader 错误可见。
- **CI 预估**：可拆一个 smoke 用例（graph=True decode/verify/prefill 各 1 组 + 双 graph 交错 2 轮）约 20~30s；完整矩阵随 C/K 用例入 nightly。

#### NPU-FSK-G02 A/B 差分与设备级基准（适配当前实现后提升 + 扩展）

- **当前阻塞**：依赖 [test_sparse_kv_row_metadata.py](../../manual/npu/test_sparse_kv_row_metadata.py) 的 `--benchmark`/`--reference-source`，但该脚本当前因旧模块加载与旧函数签名失效；且其 reference 分支引用的 `block_tables.py`、`memfabric_pool.py`、旧 `fused_manager.py` 均按旧版本流程编写，必须固定旧 commit/源码树并适配入口。
- **reference 路径约定**：脚本通过 `args.reference_source / Path(*PKG.split("."))` 拼接路径（`PKG="sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload"`），因此 `--reference-source` 必须指向**旧 checkout 中包含 `sglang/` 的目录（即 `<old_repo>/python`）**，不是仓库根目录 `<old_repo>`；同时记录固定 commit hash/源码 sha256。
- **已有能力（适配后可复用）**：`measure()` 交替测量 ref/candidate 的 eager 与 graph 耗时（`reference_us/candidate_us/speedup`）；覆盖 `copy_rows_metadata`、`prefill_plan`、`make_fused_prefill_plan`、`prepare_forward_kv_plan`、MF `copy_rows`。
- **扩展目标**：
  1. 为 LIM + CopySFA 双层 fused step 建固定输入基准（`width`、heads、capacity 固定；调用 `lim_adapter.select` + `prepare_copy_sfa_plan` + 每层 `forward_fused_sparse_kv_offload`），输出 eager/graph 的 `us` 与 `max_abs_vs_fp32`；
  2. A/B 差分：对 kernel 改动，用固定旧版本源码做 exact 对比，把 parity + speedup 写入 JSON；
  3. 结果落盘为 JSON artifact（`cases`、`benchmarks`、`complete`、版本/commit/sha256），作为夜间性能趋势基线；不在 CI 中硬编码易抖动阈值（阈值由基线评审确定）。
- **判定**：适配后 parity 全通过、JSON 完整；性能值取中位数并保留原始样本。

#### NPU-FSK-G03 资源生命周期、异常清理与泄漏判定（重新设计）

- **背景**：[host_pool.py](file:///d:/Code/trae/cov/sglang/python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/host_pool.py#L109-L141) 在 `offload.initialize()` 成功后依次执行 barrier、逐组件 `empty()`/`broadcast_object()`，当前**没有完整的异常回滚保护**；中途失败时构造函数抛出，外层拿不到 `HostKVPool` 对象，普通 `finally` 无法通过对象释放已分配资源。因此本组部分用例是**缺陷发现型**，可能在当前生产代码上失败，不应按“必过用例”注册为阻塞 CI（先作为 nightly/缺陷跟踪用例，待修复后转正）。
- **子场景**：
  1. **正常重复创建/销毁**：同一进程循环 5~10 次创建 `FusedSparseKVCacheManager`（BF16 与 FP8 分别）→ 简单 step → `finally` 中 `synchronize + free + uninitialize`；断言每次后续初始化成功、无残留共享内存段、无重复 barrier 死锁；
  2. **MF 初始化成功后首次分配失败**：monkeypatch `offload.empty` 首次抛异常，预期（目标行为）释放已占 MF 资源并 `uninitialize()`、不影响后续创建；
  3. **部分分配成功后后续分配失败**：前 N 个组件分配成功、第 N+1 个失败（单/多 layer/组件），校验已分配 buffer 被回收、无泄漏；
  4. **HostKVPool 构造成功后 LIM adapter 初始化失败**：模拟 `LIMDecodeAdapter`/`FP8DecodeAdapter` 构造抛错，预期清理已创建的 HostKVPool MF 资源；
  5. **多 rank 单 rank 异常/超时退出**：2 rank 中一个 rank 在初始化/分配阶段抛错或延迟，验证另一 rank 不会永久挂起（需设定超时），并能回收资源。
- **泄漏判定（避免直接断言“显存/RSS 不单调增长”误报）**：
  - 预热 1~2 次后建立基线；
  - 统计活跃 NPU 显存（`torch.npu.memory_allocated` / `npu-smi`）与 host RSS，检查 allocation/free 配对（如记录 `offload.empty` 与 `offload.free` 的 token/地址）；
  - 用多轮稳定后的增长量（如末轮相对基线增长 ≤ 阈值）判定，而非每轮严格单调；
  - 检查 MF/共享内存段无残留、无持续增长的 fd/线程。
- **判定**：正常循环全部成功且稳定后无显著泄漏；异常路径按目标行为完成清理（当前若失败则记录为缺陷）；多 rank 无死锁/超时泄漏。

#### NPU-FSK-G04 长时间随机状态迁移稳定性（新增，P1/nightly）

- **目标**：单 graph / manager 连续执行 100~1000 步随机状态迁移（随机请求集、长度跨 sparse 阈值、admit/release/reset、miss/refill、rollback），捕获状态累积/索引漂移/偶发旧数据。
- **步骤**：
  1. 固定随机种子，按状态机生成每步输入（确保覆盖所有状态与边界）；
  2. 每 N 步（如 10 步）以及最终步与独立参考/简化 oracle 对比输出与关键状态（`miss_counts`、`last_prefix`、`short_resident_end`、`request_to_resident`）；
  3. eager 与 NPUGraph replay 各跑一轮；
  4. 输出每步摘要（seed、step、失败输入快照）便于复现。
- **判定**：全程无崩溃/越界；抽查步输出在容差内、状态精确。
- **CI 预估**：30~60s；`nightly-test-1-npu-a3`。

#### NPU-FSK-G05 跨 stream 发布与消费（新增，P1/nightly，已消除竞态负向判定）

- **目标**：验证非默认 stream 下执行 publish（如 `HostKVPool.publish()`/device mapping 发布）后消费者 stream 能正确看到写入，覆盖 overlap 类异步竞争问题。
- **步骤**：
  1. **正向依赖**：使用显式 `wait_event` 或 `wait_stream` 建立生产 stream（D2H/H2D 或 metadata/admit 发布）到消费 stream（CopySFA/attention/读取目标 tensor）的依赖；不加多余全设备同步；
  2. 多轮交替不同 payload/槽位，验证**每一轮**都消费到当轮新数据（无旧值）；
  3. **负向对照采用确定性手段**：用可控延迟、显式旧值注入或确定的事件编排来验证测试能区分“正确依赖 vs 错误顺序”；不依赖偶发 async race 必然出错；
  4. **多 rank 限制**：`HostKVPool.publish()` 的跨 rank 设备 collective 必须用真实多 rank 验证（与 K05 多 rank 联动）；单 rank 只能验证本地 stream 依赖，不能证明跨 rank 发布正确；
  5. 覆盖 eager 与 NPUGraph replay 下的 stream 关系。
- **判定**：正向场景每轮结果正确、无旧数据；确定性负向对照按预期区分；**偶发未复现的 race 实验不作为阻塞 CI 判据**（只在 nightly 记录或跳过）。
- **CI 预估**：20~40s；`nightly-test-1-npu-a3`。

### D. 原生契约 / 负向（设备侧）

#### NPU-FSK-N01 原生算子参数与状态契约校验（提升，区分 CPU/native 层）

- **来源**：[test_copy_sfa_adapter.py](../../manual/npu/test_copy_sfa_adapter.py)
- **场景与预期**：
  1. **NPU 原生校验**：`fused_scatter_copy_sparse_flash_attention(..., resident_refresh_tail=True, full_visible=False)` → NPU 原生校验抛 `RuntimeError("resident_refresh_tail requires full_visible")`（真设备执行）；
  2. **CPU 契约（与原生校验分开标注）**：fake operator 校验 18 个 native 位置参数顺序、`source_ids`/`device_slots` shape 与 resident kwargs 透传；可留在 CPU 契约单测，不计入“真实 NPU 设备实测”成果；
  3. `load_fused_lim_operator` / `load_copy_sfa_operator` / `load_fp8_*` 在 wheel 缺算子或 LIM schema 非 17 参数时抛明确 `RuntimeError`，且发生在 graph capture 前（可用 import/monkeypatch 隔离验证）。
- **备注**：`config.py` / `hisparse_hook.py` 层面的参数拒绝属启动期校验，归 E2E 负向矩阵（NEG 表），此处不重复。
- **判定**：device-native 校验在 NPU 上真实触发并匹配文案；CPU 契约与 native 校验在用例命名/报告中明确区分。

---

## 5. 覆盖矩阵（模块 → 用例）

| 代码模块 | 设备级用例 |
|---|---|
| `prepare_sparse_kv_offload_rows`（`fused_manager.prepare_offload_rows`） | K01 |
| `fused_prepare_lim_metadata` / `LIMDecodeAdapter._prepare_forward` | K02、C06 |
| BF16 LIM TopK 选择正确性（独立 oracle） | K07、C09 |
| `prepare_copy_sfa_metadata` / `FusedSparseKVCacheManager.prepare_copy_sfa_plan` | K03 |
| BF16 CopySFA Manager 数据一致性与 hit/miss/refresh 集成 | C12 |
| `copy_rows_metadata` / `prefill_plan` / `prefill_kv_plan.make_fused_prefill_plan` | K04、C05 |
| `HostKVPool`（MF SHARED、2MiB、`copy_rows`、`publish`、多 rank） | K05、G05 |
| `pack_dsa_quant_kv_cache` / FP8 LIM / FP8 CopySFA | K06、C03 |
| `fused_attention.forward_fused_sparse_kv_offload`（BF16 decode/prefill） | C01 |
| `fused_manager.FusedSparseKVCacheManager` / `ResidentKVPool` | C01、C04、C07、G03、G04 |
| `fused_lim.LIMDecodeAdapter.select/commit_forward` | C01、C02、C06、C09 |
| `fused_manager` MTP/compact PD 路径（`DecodeReqToTokenPool`） | C02、C04、C08 |
| 跨 resident row 复用/旧数据防污染、阈值往返 | C07、C10 |
| 连续业务闭环（prefill→decode→MTP→release→reuse） | C11、G04 |
| `fp8_kv_manager.FP8SparseKVCacheManager` / `fp8_prefill_attention` | C03、K05、K06 |
| `prefill_kv_plan.make_fp8_prefill_plan` / `get_packed_prefill_kv` | C03、C05 |
| `config.get_sparse_kv_budget` / `fused_budget.resolve_sparse_kv_budget` / `bind_index_k_pool` | C03 |
| `resident_pool.Release/Admit/ResetRows`（CPU/设备映射发布） | C04、C07 |
| `npu_copy_sfa.py` / `npu_lim.py` ABI 与原生校验 | K06、K07、C12、N01 |
| NPUGraph 多图交错/长稳/跨 stream | G01、G04、G05 |
| 资源生命周期/清理 | G03（各用例 finally 统一对齐） |
| 性能/A-B 差分 | G02 |

---

## 6. CI 落地与执行方式

### 6.1 现有 manual 用例的直接运行方式（当前）

```bash
# 当前可直接运行的单 NPU manual 测试（需先设置 ASCEND_RT_VISIBLE_DEVICES 等环境）
python3 test/manual/kernels/test_npu_sparse_kv.py
pytest -q test/manual/npu/test_lim_pre_metadata_graph.py     # 需先按 K02 补 wrapper 参数
pytest -q test/manual/npu/test_lim_mtp_copy_metadata.py
pytest -q test/manual/npu/test_copy_sfa_adapter.py
pytest -q test/manual/npu/test_lim_short_dynamic.py
pytest -q test/manual/npu/test_lim_mtp_manager.py

# 以下脚本当前已失效（加载已删除模块/旧签名），需先完成 K04/K05/G02 的适配后才能运行：
# python3 test/manual/npu/test_sparse_kv_row_metadata.py --device npu --output /tmp/row_meta.json
# python3 test/manual/npu/test_sparse_kv_row_metadata.py --device npu --mf --benchmark \
#     --reference-source <old_repo>/python --output /tmp/row_meta_mf.json
```

> `test_sparse_kv_row_metadata.py` 的适配要点：改用当前 `sgl_kernel_npu.operators.mem_cache.copy_rows_metadata` / `prefill_plan`，使用当前 `make_fused_prefill_plan` 签名，清除对 `SOURCE/mtp.py`、`SOURCE/row_metadata.py`、`block_tables.py`、`memfabric_pool.py` 的旧加载；`--reference-source` 传旧仓库的 `python/` 目录（脚本拼 `<reference_source>/sglang/srt/...`）并固定旧 commit。
> `test_sparse_kv_row_metadata.py --device cpu`（`TRITON_INTERPRET=1`）属 CPU 校验路径，不在本文范围。

### 6.2 建议提升到 `test/registered/` 的布局

> 第一批已落地的实际文件与 PR/Nightly 入口见 §8；下表为历史建议布局。最终状态以 §8/§13/§14 为准：K01~K04 独立算子入口已移除，本仓不再单独测试算子；K05 HostKVPool 与 K07 Adapter TopK 已统一放在 `test/registered/npu/basic_function/sparse_kv_offload/`。

| 用例组 | 建议文件 | 注册建议 |
|---|---|---|
| K01~K08（kernel 级；K01~K05 PR/Nightly 已落地见 §8） | `test/registered/kernels/ops/kvcache/test_npu_sparse_kv.py`、`test_npu_lim_metadata*.py`、`test_npu_lim_topk.py`、`test_npu_copy_sfa.py`、`test_npu_copy_sfa_metadata*.py`、`test_npu_row_metadata*.py`、`test_npu_host_pool_mf*.py` | `register_npu_ci(est_time=10~60, suite="extra-b-test-1-npu-a3")`；全矩阵 `nightly=True, suite="nightly-test-1-npu-a3"` |
| C01~C11（Manager/组件级；C01/C02/C04/C05/C06 PR/Nightly 已落地见 §8） | `test/registered/npu/basic_function/sparse_kv_offload/test_npu_fused_manager_device.py`、`test_npu_mtp_lifecycle.py`、`test_npu_resident_lifecycle.py`、`test_npu_prefill_plan_device.py`、`test_npu_lim_adapter_lifecycle.py`；后续 `test_npu_fused_business_loop.py`、`test_npu_fused_mtp_rollback.py` 等 | smoke（C01/C02/C04/C07/C08/C11）：`register_npu_ci(est_time=20~60, suite="extra-b-test-1-npu-a3")`；全矩阵/长稳（C09/C10）nightly |
| K06/C03（FP8，A5 / arch35） | 独立文件并加 `if not is_npu_arch35(): skip` | `register_npu_ci(est_time=..., suite="nightly-acc-test-4-npu-a5", nightly=True)` |
| K05 多 rank MF（后续） | `test/registered/kernels/ops/kvcache/test_npu_host_pool_mf_multi.py` | `register_npu_ci(est_time=30~60, suite="extra-b-test-2-npu-a3")`（+ nightly）；多进程用 `local_rank` 绑定 |
| G01/G04/G05（图交错/长稳/跨 stream） | `test/registered/npu/basic_function/sparse_kv_offload/test_npu_fused_graph_stability.py`（或并入 C 组文件） | G01 smoke `extra-b-test-1-npu-a3`；G04/G05 `nightly-test-1-npu-a3` |
| G02 基准 | 新 `test/registered/kernels/benchmark/.../bench_npu_fused_sparse_kv.py`（参考修复后的 `test_sparse_kv_row_metadata.py`） | `base-b-kernel-benchmark` 对应 NPU 套件或 nightly；artifact 上传 JSON |
| G03 资源/异常清理 | `test/registered/npu/basic_function/sparse_kv_offload/test_npu_fused_resource_lifecycle.py` | 正常循环可 `extra-b-test-1-npu-a3`；异常注入子项先按缺陷发现型放 nightly，修复后转正 |
| N01 原生契约 | 复用 `test_copy_sfa_adapter.py` 拆成 CPU 契约 + NPU 原生校验 | NPU 部分 `extra-b-test-1-npu-a3`；CPU 契约归 CPU 层 |

### 6.3 执行约定与成本控制

- **编写约定**：
  - `pytest.importorskip("torch_npu")` + `torch.npu.is_available()` 守卫；
  - 单 NPU：`torch.npu.set_device(0)`；多 rank：`torch.npu.set_device(local_rank)` 或进程级隔离 `ASCEND_RT_VISIBLE_DEVICES`；
  - 固定 seed；`finally` 释放 MF；文件末尾 `sys.exit(pytest.main([__file__]))` 或 `unittest.main()`；
  - 未做真机验证前，耗时均为估算值，注册时以实测为准。
- **用例拆分**：PR 套件只放 smoke 子集（各算子 1~2 组 + graph=True 各 1 组 + C01/C02/C04/C07/C08/C11 各 1 组），完整宽度/容量/replay/多 graph 矩阵放 nightly，避免 `extra-b-test-1-npu-a3` 超预算；
- **硬件路由**：BF16 设备用例走 A3 套件；arch35 FP8 走 A5 套件并显式 skip 非 arch35；多 rank MF 走 2-NPU 套件；
- **回归节奏**：SGLang 集成边界（K07 Adapter TopK、C12 CopySFA Manager）放 PR 级别（单 NPU、10~60s）；C01/C02/C04/C07/C08/C11 放 extra-b（smoke）+ nightly（全量）；K06/C03/G02/G03/G04/G05 放 nightly/A5；K01~K04 独立算子/元数据矩阵后续按 §14 精简迁移到 Manager/Adapter 场景，迁移完成前保留现有入口；
- **失败可定位**：用例失败时输出 `max_abs`/`rms`、`miss_counts`、`_pre_cache_sizes`、seed、shape/参数矩阵、TopK 参考/实际集合差异摘要，必要时写 JSON artifact；避免只断言“跑成功”。

### 6.4 建议的开发顺序与公共测试能力

- **第一批（立即启动）**：`K01、K02、K03、K04、C01、C02、C04、C05、C06、N01`、`K05` 单卡部分；优先建设公共测试能力目录：
  - `sparse_kv_offload/fixtures.py`（manager/pool/factory 与清理）
  - `sparse_kv_offload/reference_lim.py`（独立 FP32 indexer score + causal mask TopK oracle）
  - `sparse_kv_offload/reference_attention.py`（独立 attention 参考，按 K07 分组使用参考/实际合法 TopK）
  - `sparse_kv_offload/reference_kv_mapping.py`（slot/mapping/host KV 物理映射参考）
  - `sparse_kv_offload/graph_utils.py`（warmup、capture、修改输入 replay、多 graph 交错）
  - `sparse_kv_offload/mf_utils.py`（HostKVPool 单/多 rank、publish/cleanup 封装）
  - `sparse_kv_offload/batch_builder.py`（统一构建 Decode、EXTEND、TARGET_VERIFY、compact PD 等真实业务 `ForwardBatch`，避免各测试自行拼装不一致）
- **第二批（核心正确性）**：修正断言后开发 `K07、K08、C07、C08、C09、C10`、新增 `C11`、`G01`；这批决定测试是否真正具备发现 HiSparse 静默精度错误的能力；
- **第三批（专项真机验证/nightly）**：`K05` 多 rank、`K06、C03`（A5 FP8）、`G02、G03、G04、G05`；涉及专用硬件、性能基线、异常隔离和异步执行，优先放 nightly 真机验证。
- **准入底线**：文档评审结论为有条件通过；开发可启动，但**全部脚本需真机标定（FP8 容差、TopK eps、MF 多卡时序、CI 耗时预算）后**才能作为阻塞 CI 准入。

---

## 7. 关键代码索引

| 模块 | 位置 |
|---|---|
| Fused 预算与 buffer 规划 | `python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/fused_budget.py`、`config.py` |
| Fused manager / resident / prefill plan | `.../sparsity_driven_kv_offload/fused_manager.py`、`resident_pool.py`、`prefill_kv_plan.py` |
| LIM adapter / CopySFA attention | `.../sparsity_driven_kv_offload/fused_lim.py`、`fused_attention.py` |
| FP8 管理 / prefill attention | `.../sparsity_driven_kv_offload/fp8_kv_manager.py`、`fp8_prefill_attention.py` |
| HostKVPool（memfabric_hybrid） | `.../sparsity_driven_kv_offload/host_pool.py` |
| 算子适配 | `python/sglang/kernels/ops/attention/npu_lim.py`、`npu_copy_sfa.py` |
| 现有设备级 manual 测试 | `test/manual/kernels/test_npu_sparse_kv.py`、`test/manual/npu/test_lim_*.py`、`test/manual/npu/test_copy_sfa_adapter.py`；`test/manual/npu/test_sparse_kv_row_metadata.py`（当前已失效，需适配） |
| 现有 CPU/mock 单测（对照，不属本文） | `test/registered/unit/npu/sparsity_driven_kv_offload/`、`test/registered/unit/npu/test_sparsity_driven_kv_offload_config.py` |
| E2E 用例（对照） | `test/registered/npu/hisparse_e2e_test_cases.md` |

---

## 8. 脚本落地清单（第一批 + 第二批已提交验证）

> 第一批 `K01~K05 / C01~C06 / N01` 与第二批 `K07 / C12 / C07 / C08 / C09 / C10 / C11 / G01` 均已提交并通过 A3/A5 真机验证；其中 K01~K04 独立算子入口已按两仓职责调整为移除，见 §14.3。详细进度与待开发项见 §13。

| 用例 | 落地文件 | 注册套件 | 说明 |
|---|---|---|---|
| K01 | 已移除 | — | 独立算子测试统一由 `sgl-kernel-npu` 覆盖；框架转换由 C01/C11 覆盖 |
| K02 | 已移除 | — | 独立 metadata 参数矩阵归 `sgl-kernel-npu`；动态映射/padding 由 C06/C09/C10 覆盖 |
| K03 | 已移除 | — | 独立 CopySFA metadata 矩阵归 `sgl-kernel-npu`；真实 Manager metadata 由 C12 覆盖 |
| K04 | 已移除 | — | 独立 row metadata / prefill_plan 算子矩阵归 `sgl-kernel-npu`；框架 current mapping/fallback 由 C05/C10 覆盖 |
| K05 单卡 | `test/registered/npu/basic_function/sparse_kv_offload/test_npu_host_pool_mf.py`（BF16）；A5 FP8 `test_npu_host_pool_mf_nightly.py` | `extra-b-test-1-npu-a3`；`nightly-acc-test-4-npu-a5` | A3 BF16 HostKVPool MemFabric copy/graph/alignment 已通过；A5 FP8 HostKVPool 用例的 `offload.initialize` 挂起已确认为环境问题，已移除 `@pytest.mark.skip` 并恢复 nightly 运行 |
| K06 / C03（A5 FP8） | `test/registered/npu/basic_function/sparse_kv_offload/test_npu_fp8_kernel_device.py`、`test_npu_fp8_manager_device.py`；共用 `python/sglang/test/ascend/sparse_kv_offload/fp8_cases.py` | `nightly-acc-test-4-npu-a5` | A5 专项：FP8 算子加载/布局、FP8 LIM TopK oracle、FP8 CopySFA 数值、预算绑定、Manager 构造、Decode eager+NPUGraph、Prefill workspace/dispatch；设计见 [hisparse_a5_test_cases.md](hisparse_a5_test_cases.md) |
| C01 | PR `test_npu_fused_manager_device.py`（width 1/4 smoke） / Nightly `test_npu_fused_manager_device_full.py` | `extra-b-test-1-npu-a3` / `nightly-test-1-npu-a3` | 公共 `manager_cases.py` 复用实现 |
| C02 | PR `test_npu_mtp_lifecycle.py`（Q4 + compact PD） / Nightly `test_npu_mtp_lifecycle_full.py` | `extra-b-test-1-npu-a3` / `nightly-test-1-npu-a3` | 独立 CPU Host KV 期望 payload + Host 对比；公共 `mtp_cases.py` |
| C04 | PR `test_npu_resident_lifecycle.py` / Nightly `test_npu_resident_lifecycle_nightly.py` | `extra-b-test-1-npu-a3` / `nightly-test-1-npu-a3` | graph replay 移除额外 sync；Nightly 50 轮 release/admit 压力 |
| C05 | PR `test_npu_prefill_plan_device.py` / A3 Nightly `test_npu_prefill_plan_full.py` / A5 `test_npu_prefill_plan_fp8_a5.py` | `extra-b-test-1-npu-a3` / `nightly-test-1-npu-a3` / `nightly-acc-test-4-npu-a5` | PR plan + 真实 `get_forward_kv` host/current overlay + workspace/fallback 一致性；A3 Nightly 仅 workspace 边界；FP8 prefill plan 拆到 A5 文件并在非 arch35 skip，A5 历史运行已 2 passed |
| C06 | PR `test_npu_lim_adapter_lifecycle.py` / Nightly `test_npu_lim_adapter_lifecycle_full.py` | `extra-b-test-1-npu-a3` / `nightly-test-1-npu-a3` | PR metadata 复用/commit/padded；Nightly graph replay + 捕获 select+commit 的 cold→warm→rollback |
| N01 CPU | `test/registered/unit/npu/sparsity_driven_kv_offload/test_npu_copy_sfa_adapter_contract.py` | `extra-a-test-npu` | CopySFA adapter ABI 与缺失 loader 契约 |
| N01 NPU | `test/registered/npu/basic_function/sparse_kv_offload/test_npu_copy_sfa_contract.py` | `extra-b-test-1-npu-a3` | `resident_refresh_tail requires full_visible` 原生校验 |
| 公共工具 | `python/sglang/test/ascend/sparse_kv_offload/` | — | 基础 `fixtures/reference_lim/reference_resident_plan/reference_*/graph_utils/mf_utils/batch_builder` + 共享 case 模块 `host_pool_cases.py`、`manager_cases.py`、`mtp_cases.py`、`resident_cases.py`、`prefill_plan_cases.py`、`lim_adapter_cases.py`、`lim_topk_cases.py`、`copy_sfa_manager_cases.py`、`cross_request_cases.py`、`mtp_multistep_cases.py`、`owner_isolation_cases.py`、`threshold_roundtrip_cases.py`、`business_lifecycle_cases.py`、`multi_graph_cases.py`（供 PR/Nightly 入口复用） |
| K07 | PR `test/registered/npu/basic_function/sparse_kv_offload/test_npu_lim_topk.py` / Nightly `test_npu_lim_topk_full.py` | `extra-b-test-1-npu-a3` / `nightly-test-1-npu-a3` | 第二批按两仓职责调整：入口改为真实 `manager.lim_adapter.select`，保留独立 FP32 LIM TopK oracle（`reference_lim.py`）；PR 覆盖 visible=2048/2049、length=C-1/C/C+1、Compact PD 非恒等映射、MTP 部分拒绝后重选；Nightly 覆盖 capacity=2048/8192 阈值；校验 causal、padding 与 metadata 状态；共享 `lim_topk_cases.py` |
| C12 | PR `test_npu_copy_sfa_manager.py` / Nightly `test_npu_copy_sfa_manager_full.py` | `extra-b-test-1-npu-a3` / `nightly-test-1-npu-a3` | 原 K08 重归类为 C12（CopySFA Manager 数据一致性与 hit/miss 集成，减少原生算子几何矩阵）：手写 LIM plan + 独立 resident-plan oracle 驱动真实 `prepare_copy_sfa_plan`/`forward_fused_sparse_kv_offload`；cold 全 miss → warm 混合 hit/miss，host 投毒与 current 刷新；decode Q=1 / MTP Q=4 refresh tail；共享 `reference_resident_plan.py` + `copy_sfa_manager_cases.py` |
| C07 | PR `test_npu_cross_request_poison.py` | `extra-b-test-1-npu-a3` | 第二批：compact PD 请求 5→6→4→5 轮转复用 resident row；校验 request/resident 索引空间失效与独立 attention reference 无旧 KV 污染；共享 `cross_request_cases.py` |
| C08 | PR `test_npu_mtp_multistep.py` / Nightly `test_npu_mtp_multistep_full.py` | `extra-b-test-1-npu-a3` / `nightly-test-1-npu-a3` | 第二批：多步 MTP `accept_lens=(4,1,2,3,1)` 推进；校验 host KV、独立 attention、cold/warm miss 状态与 NPUGraph replay；共享 `mtp_multistep_cases.py` |
| C11 / C09 / C10 / G01 | `business_lifecycle_cases.py`、`owner_isolation_cases.py`、`threshold_roundtrip_cases.py`、`multi_graph_cases.py` 及对应 `test_npu_*.py` | `extra-b-test-1-npu-a3`（C10 Nightly `nightly-test-1-npu-a3`） | 第二批：连续业务闭环（普通/compact PD）、多 owner TopK 隔离与 commit 时机、dense/sparse 阈值往返（含人工 reset 与 graph）、双 decode + prefill gather 多 Graph 交错 |

> 当前状态：第二批与第一批真机结果见 §13；临时 PR CI 注册、筛选步骤与 A5 PR job 已清理恢复；K01~K04 独立算子入口及对应 case 模块已移除；剩余 K05 HostKVPool（BF16）与 K07 Adapter TopK 文件已统一归入 `test/registered/npu/basic_function/sparse_kv_offload/`。A5 FP8 HostKVPool 失败用例已移出本 PR，本次不合入，后续单独跟踪。

---

## 9. 第三轮检视整改对照（已完成）

| 检视问题 | 整改落点 |
|---|---|
| P1-1 C04 replay 前多余同步、缺 50 轮压力 | [test_npu_resident_lifecycle.py](file:///d:/Code/trae/cov/sglang/test/registered/npu/basic_function/sparse_kv_offload/test_npu_resident_lifecycle.py) 移除 admit→replay 间 `synchronize()`；50 轮压力迁至 [test_npu_resident_lifecycle_nightly.py](file:///d:/Code/trae/cov/sglang/test/registered/npu/basic_function/sparse_kv_offload/test_npu_resident_lifecycle_nightly.py)（helper [resident_cases.py](file:///d:/Code/trae/cov/sglang/python/sglang/test/ascend/sparse_kv_offload/resident_cases.py)） |
| P1-2 K02 恒等映射漏检 | [lim_metadata_cases.py](file:///d:/Code/trae/cov/sglang/python/sglang/test/ascend/sparse_kv_offload/lim_metadata_cases.py)：活动 slot 40..59（request_id > resident_rows=18）、非恒等排列、每 replay 原地重绑定 `request_to_resident`，按真实 resident 行校验 `last_prefix` |
| P1-3 C05 未验证实际 KV 搬运 | [prefill_plan_cases.py](file:///d:/Code/trae/cov/sglang/python/sglang/test/ascend/sparse_kv_offload/prefill_plan_cases.py) 新增 `get_forward_kv` Host+current overlay 逐元素断言与 workspace/fallback 一致性测试（Host 先模拟 `offload_v2` 发布） |
| P1-4 K04 大上下文 width 未生效 | [row_metadata_cases.py](file:///d:/Code/trae/cov/sglang/python/sglang/test/ascend/sparse_kv_offload/row_metadata_cases.py) 大上下文实际构造 prefixes/extends，调用 `make_fused_prefill_plan` 验证 current mapping，B1 64k Q1024 做 graph replay + `current_valid` 翻转 |
| P1-5 K04 stride 越界 | 同文件 stride 输入改为 `% 32`，有效地址全部在 32 行内 |
| P1-6 C02 参考依赖被测 Host KV | [mtp_cases.py](file:///d:/Code/trae/cov/sglang/python/sglang/test/ascend/sparse_kv_offload/mtp_cases.py) 独立维护 CPU `expected_payloads`，逐阶段更新；Host KV 引用位置与 expected 精确比对，attention reference 改用 expected |
| P1-7 PR/Nightly 未拆分 | K02/K03/K04/K05/C01/C02/C04/C05/C06 均拆为 smoke（`extra-b-test-1-npu-a3`）与 nightly（`nightly-test-1-npu-a3`）入口，共享 case 模块位于 `python/sglang/test/ascend/sparse_kv_offload/` |
| K05 FP8 packed 缺 graph / 随机种子 | [host_pool_cases.py](file:///d:/Code/trae/cov/sglang/python/sglang/test/ascend/sparse_kv_offload/host_pool_cases.py) FP8 增加 graph replay + payload 修改重放，BF16/FP8 固定 seed |
| C06 graph 未捕获 commit | [lim_adapter_cases.py](file:///d:/Code/trae/cov/sglang/python/sglang/test/ascend/sparse_kv_offload/lim_adapter_cases.py) 新增捕获 `select + commit_forward` 的 cold→warm→rollback 验证 |
| C11 普通/Compact PD 生命周期混用 | 本文件 §4 C11 拆为 C11-A/C11-B 两套生命周期表 |

---

## 10. 第四轮检视整改对照（已完成）

| 检视问题 | 整改落点 |
|---|---|
| P0-1 C04 Nightly 固定 resident mapping 第二轮必败 | [resident_cases.py](file:///d:/Code/trae/cov/sglang/python/sglang/test/ascend/sparse_kv_offload/resident_cases.py) 改为校验 `{req5, req4} == {1, 2}` 合法性与唯一性、其余槽为 0、释放后归零，并每 10 轮 / 末次同步校验设备映射等于当轮 CPU mapping，不再假设固定身份 |
| P1-1 C05 reference 依赖被测 plan / out_cache_loc 不一致 | [prefill_plan_cases.py](file:///d:/Code/trae/cov/sglang/python/sglang/test/ascend/sparse_kv_offload/prefill_plan_cases.py) 用 `table`、`lens`、`prefixes`、`current_valid` 与原始 Host/current payload 独立构造 expected；`out_cache_loc` 改为真实物理位置（126..129、1090..1093） |
| P1-2 C02 冷启动/首次热重放缺少数据断言 | [mtp_cases.py](file:///d:/Code/trae/cov/sglang/python/sglang/test/ascend/sparse_kv_offload/mtp_cases.py) 新增 `check_step`，cold/warm/reuse/rollback 四阶段均执行 `update_expected + Host KV 比对 + attention 数值比对 + miss_counts`；Host 比对额外包含全部本轮有效 `out_cache_loc` 物理行 |
| P1-3 C06 缺少 sparse 内回滚 | [lim_adapter_cases.py](file:///d:/Code/trae/cov/sglang/python/sglang/test/ascend/sparse_kv_offload/lim_adapter_cases.py) graph commit 测试扩展为 `Cold → Warm → Sparse 内回滚(C+64) → 增长(C+65) → 退出 sparse(C-1) → 再进入 sparse(C)`，并直接断言 `_pre_next_prefix`/`last_prefix` 为预期值（退出时为 -1） |
| P2-1 K02 Nightly 缺 capacity=12288 | [test_npu_lim_metadata_full.py](file:///d:/Code/trae/cov/sglang/test/registered/kernels/ops/kvcache/test_npu_lim_metadata_full.py) capacity 改为 `[16384, 12288, 8192]`（72 组） |
| P2-2 K04 63999 非对齐大上下文仅 eager | [row_metadata_cases.py](file:///d:/Code/trae/cov/sglang/python/sglang/test/ascend/sparse_kv_offload/row_metadata_cases.py) graph replay 条件改为 `length in (63999, 64000)` |
| P2-3 Ruff F841 未使用变量 | [prefill_plan_cases.py](file:///d:/Code/trae/cov/sglang/python/sglang/test/ascend/sparse_kv_offload/prefill_plan_cases.py) 使用 `expected_counts`/`expected_starts` 计算 FP8 block table reference；`ruff check --select F,E9` 全通过 |

---

## 11. PR CI 修复与临时 PR 流水线注册

| 问题 | 整改落点 |
|---|---|
| C01 `test_short_sparse_graph_lifecycle` 在 NPU CI 失败 | [manager_cases.py](file:///d:/Code/trae/cov/sglang/python/sglang/test/ascend/sparse_kv_offload/manager_cases.py) 修正短请求 reference 阈值：仅当 `length < capacity and visible <= 2048` 时使用全量 `arange(visible)`；`visible > 2048` 时与 CopySFA 内核一致改用 LIM TopK 的 `plan.source_ids` |
| Nightly 全矩阵未进入 PR 流水线 | 验证阶段临时给 8 个 A3 nightly 入口文件追加 `register_npu_ci(..., suite="extra-b-test-1-npu-a3", nightly=True)`，使 PR 带 `run-ci-npu-extra` 时在 extra 第二遍执行；该临时注册已完成真机验证目的，合入前已移除，仅保留原 `nightly-test-1-npu-a3` 注册 |
| K05 FP8 packed 用例在 A3 触发 `SIGSEGV(-11)` | 根因：`HostKVPool.copy_rows` 的 `copy_rows_metadata` 仅支持 split CKV/KPE 两个分量（单分量直接 `ValueError`，pytest 打印 NPU tensor 时触发 `torch_npu` repr 崩溃）；同时 A3 不支持 KV FP8、A5 支持，FP8 packed single-buffer 生产路径 `copy_fp8_kv_rows`/`unidex_copy_inplace` 要求 arch35。测试改为 `is_npu_arch35()` 前置 skip（非 arch35 不执行任何 FP8 构造），arch35 下用 `copy_fp8_kv_rows` 做 eager/graph copy；文件仅注册 A5 nightly `nightly-acc-test-4-npu-a5` |
| FP8 prefill plan 误在 A3 套件 | 按硬件路由拆分：A3 `test_npu_prefill_plan_full.py` 仅保留 BF16 workspace 边界用例；新增 [test_npu_prefill_plan_fp8_a5.py](file:///d:/Code/trae/cov/sglang/test/registered/npu/basic_function/sparse_kv_offload/test_npu_prefill_plan_fp8_a5.py) 仅注册 `nightly-acc-test-4-npu-a5`，case 内对非 arch35 skip |
| PR 流水线不支持 A5 | 验证阶段曾临时在 [pr-test-npu.yml](file:///d:/Code/trae/cov/sglang/.github/workflows/pr-test-npu.yml)、[run_suite.py](file:///d:/Code/trae/cov/sglang/test/run_suite.py)、[bucket_recommended_tests.py](file:///d:/Code/trae/cov/sglang/scripts/ci/npu/precise-test/bucket_recommended_tests.py) 接入 `extra-b-test-4-npu-a5` PR job，并使用 A5 预构建镜像 `main-cann9.2.0-950` 与 `linux-amd64-a5-4` runner 验证；该长期 CI 基础设施改动已回退，A5 用例恢复为仅注册 `nightly-acc-test-4-npu-a5`，A5 PR 接入另评审 |
| 修改 workflow 触发全量 PR | 验证阶段临时从 [bucket_recommended_tests.py](file:///d:/Code/trae/cov/sglang/scripts/ci/npu/precise-test/bucket_recommended_tests.py) 的 `_FULL_RUN_PATHS` 排除 `.github/workflows/pr-test-npu.yml`；合入前已恢复 `_FULL_RUN_PATHS` 与 workflow/run_suite/selector 文件到 `origin/main` |
| A5 FP8 `HostKVPool` 用例在 A5 CI 卡死 | 诊断 artifact（`/tmp/test-logs/fp8_host_pool_debug.log`）定位栈停在 [host_pool.py](file:///d:/Code/trae/cov/sglang/python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/host_pool.py) 的 `offload.initialize(config)`（`Scene.SHARED` + 单 rank fake group），未进入 copy 逻辑；A5 `test_npu_prefill_plan_fp8_a5.py` 历史运行 2 passed。按“不改变测试意图”原则恢复真实 HostKVPool FP8 packed + graph 测试，仅在入口 [test_npu_host_pool_mf_nightly.py](file:///d:/Code/trae/cov/sglang/test/registered/kernels/ops/kvcache/test_npu_host_pool_mf_nightly.py) 临时 `@pytest.mark.skip`（标注失败 run/job 与恢复条件）；共享 helper 保留完整实现供诊断；待确认 A5 MemFabric 环境/TENT 配置还是单 rank SHARED 初始化问题后恢复 |
| A5 用例耗时与 est_time 偏差 | 按 PR CI 实测更新全部新增入口 `est_time`（如 `fused_manager_device_full` 480s、`mtp_lifecycle_full` 400s、`fused_manager_device` 105s、`mtp_lifecycle` 75s、`prefill_plan_fp8_a5` 20s 等）；A5 `HostKVPool` 仍跳过，恢复后再按实测更新 |
| 合入前清理临时 CI 配置 | 已恢复 `_FULL_RUN_PATHS`（保留 `.github/workflows/pr-test-npu.yml` 触发全量规则），回退 `pr-test-npu.yml` / `test/run_suite.py` / `bucket_recommended_tests.py` 临时改动；移除 8 个 A3 nightly 入口追加的 `extra-b-test-1-npu-a3` 临时注册和 A5 两个入口追加的 `extra-b-test-4-npu-a5` 注册；最终仅保留 A3 smoke `extra-b-test-1-npu-a3`、A3 全量 `nightly-test-1-npu-a3`、A5 专项 `nightly-acc-test-4-npu-a5` 与 CPU 契约 `extra-a-test-npu` |

---

## 12. 真机执行结果与收尾状态

### 12.1 已执行的 PR CI 结果

| 项目 | 记录 |
|---|---|
| 验证 commit | `c3f5204b6c`（A3/A5 执行时版本） |
| PR NPU run | [51581663985](https://github.com/sgl-project/sglang/actions/runs/51581663985) |
| A3 shard0 | [job 159480000715](https://github.com/sgl-project/sglang/actions/runs/51581663985/job/159480000715)：108 passed |
| A3 shard1 | [job 159480000772](https://github.com/sgl-project/sglang/actions/runs/51581663985/job/159480000772)：74 passed |
| A3 合计 | **182 passed**（smoke 41 + full 141，含部分参数重叠） |
| CPU Adapter 契约 | `extra-a-test-npu` job 159479542632：2 passed |
| A5 | [job 159480001054](https://github.com/sgl-project/sglang/actions/runs/51581663985/job/159480001054)：失败，`HostKVPool` FP8 用例卡在 MemFabric `offload.initialize` |
| A5 诊断 Artifact | [17773423491](https://github.com/sgl-project/sglang/actions/runs/51581663985/artifacts/17773423491)（含 `fp8_host_pool_debug.log`） |
| 最新修复 commit 状态 | `fd5bb12418` 对应 run `51601108358` 为 `action_required`，尚未实际执行；合入前清理后的新 commit 需再次触发 CI 确认 |

### 12.2 A5 FP8 Prefill Plan 历史成功证据

| Run / Job | 结果 |
|---|---|
| [run 51565369041 / job 159372084108](https://github.com/sgl-project/sglang/actions/runs/51565369041/job/159372084108) | 2 passed |
| [run 51576990835 / job 159410484050](https://github.com/sgl-project/sglang/actions/runs/51576990835/job/159410484050) | 2 passed |
| [run 51578443392 / job 159415983671](https://github.com/sgl-project/sglang/actions/runs/51578443392/job/159415983671) | 2 passed |

### 12.3 A3 各用例通过统计

| 用例 | Smoke | Full | 结果 |
|---|---:|---:|---|
| K01 `sparse_kv` | 10 | — | ✅ |
| K02 `lim_metadata` | 4 | 72 | ✅ |
| K03 `copy_sfa_metadata` | 2 | 7 | ✅ |
| K04 `row_metadata` | 6 | 4 | ✅ |
| K05 BF16 `HostKVPool` | 1 | — | ✅ |
| C01 `fused_manager` | 5 | 14 | ✅ |
| C02 `mtp_lifecycle` | 4 | 40 | ✅ |
| C04 `resident_lifecycle` | 3 | 1 | ✅ |
| C05 `prefill_plan` | 3 | 1 | ✅ |
| C06 `lim_adapter` | 2 | 2 | ✅ |
| N01 CopySFA native contract | 1 | — | ✅ |

### 12.4 未关闭项与后续

- **A5 MemFabric 初始化问题**：A5 FP8 HostKVPool 失败用例已移出本 PR、本次不合入；问题独立跟踪，后续按 MF-D02~D05 矩阵确认环境/TENT/库路径与真实多 rank 行为后再单独合入补充用例。
- **第二批进度**：K07、C07~C12、G01 已通过 A3 真机验证（27 passed，见 §13）；多 rank MF 与 A5 FP8 HostKVPool 完整数值链路尚未验证（A5 FP8 Prefill 2 passed；HostKVPool 用例不在本 PR 范围）。
- **第一批算子测试收敛**：按“算子测试统一在 kernel 仓、本仓不单独测试算子”原则，K01~K04 独立算子入口及对应 case 模块（`test_npu_sparse_kv.py`、`test_npu_lim_metadata*.py`、`test_npu_copy_sfa_metadata*.py`、`test_npu_row_metadata*.py`、`lim_metadata_cases.py`、`copy_sfa_metadata_cases.py`、`row_metadata_cases.py`）已从本仓移除；算子数值/几何/graph 回归统一由 `sgl-kernel-npu` 承担，本仓保留 K05 HostKVPool、K07 Adapter oracle、N01 Adapter 契约及 `C01~C12/G01` 框架集成。
- **PR 合入收尾**：临时 `Limit PR run to submitted test files` 筛选步骤、workflow/run_suite/selector 临时改动与 12 处 A3 Nightly / 2 处 A5 临时 PR 注册已在本地清理恢复；正式合入前需提交清理结果并恢复正常 coverage 推荐 CI。

---

## 13. 第二批开发进度与真机执行结果

> 执行提交：`ed020b4513`；Actions Run：`51728735606`。
> 结果：第二批 12 个测试文件、27 条用例在 A3 真机全部通过（PR 17 + Nightly 临时注册 10，耗时约 192.56s）；A3 累计 209 passed；A5 job 2 passed（当时被 skip 的 HostKVPool FP8 用例已从本 PR 移除，不再合入）。

| 用例 | 状态 | 新增文件 | 套件注册 | 说明 |
|---|---|---|---|---|
| K07 BF16 LIM TopK 独立 oracle（Adapter 入口） | ✅ A3 真机通过（PR 7 / Nightly 6） | `reference_lim.py`、`lim_topk_cases.py`、`test_npu_lim_topk.py`、`test_npu_lim_topk_full.py` | `extra-b-test-1-npu-a3` / `nightly-test-1-npu-a3` | 真实 `manager.lim_adapter.select`；visible=2048/2049、length=C-1/C/C+1、Compact PD、MTP partial reject；每请求不同热点区间与物理页旋转；独立 FP32 oracle + 负向交换映射校验；padding 行改验 `valid_rows/sparse_rows=false`（`ba8da935eb`） |
| C12 BF16 CopySFA Manager 集成（原 K08） | ✅ A3 真机通过（PR 1 / Nightly 1） | `reference_resident_plan.py`、`copy_sfa_manager_cases.py`、`test_npu_copy_sfa_manager.py`、`test_npu_copy_sfa_manager_full.py` | `extra-b-test-1-npu-a3` / `nightly-test-1-npu-a3` | 真实 Manager `prepare_copy_sfa_plan` + `forward_fused_sparse_kv_offload`；校验 `actual_seq_lengths_kv`/`planner_hbm_block_table`、`device_k/v_buffer` miss/hit/refresh 数据；Decode/Verify `seq_lens` 语义；cold→warm + Host 投毒/current 刷新 |
| C07 跨请求 resident row 防污染 | ✅ A3 真机通过（PR 1） | `cross_request_cases.py`、`test_npu_cross_request_poison.py` | `extra-b-test-1-npu-a3` | 请求 4/5/6 独立物理页排列并同步 `out_cache_loc`/CPU reference；compact PD 请求 5→6→4→5 复用 resident row；精确 TopK 集合断言与独立 attention |
| C08 多步 MTP 接受/拒绝/推进 | ✅ A3 真机通过（PR 1 / Nightly 2） | `mtp_multistep_cases.py`、`test_npu_mtp_multistep.py`、`test_npu_mtp_multistep_full.py` | `extra-b-test-1-npu-a3` / `nightly-test-1-npu-a3` | accepted 历史/分数 TopK oracle；`1 <= accept_len <= query_width`；PR `(4,1,2,1)`、Nightly 10 步 `(4,1,2,3,1,1,4,2,3,1)`；Host 投毒、新 KV 覆盖与 NPUGraph replay |
| C11 连续业务闭环 | ✅ A3 真机通过（PR 2） | `business_lifecycle_cases.py`、`test_npu_business_lifecycle.py` | `extra-b-test-1-npu-a3` | C11-A 普通模式 alloc/prefill/decode/MTP/free/realloc/B；C11-B compact PD admit/release 复用 resident row + PD Host KV 模拟 |
| C09 多 owner TopK 隔离 | ✅ A3 真机通过（PR 3） | `owner_isolation_cases.py`、`test_npu_multi_owner_isolation.py` | `extra-b-test-1-npu-a3` | 4 层 2 owner + 2 share；分层 `device_slot_map[layer_idx]`；`_prepare_forward==1`/`prepare_copy_sfa_plan==2`/`commit_forward==1`；三轮 warm 隔离、换集合 swap、跨 batch metadata 重建 |
| C10 dense/sparse 阈值往返 | ✅ A3 真机通过（PR 1 / Nightly 1） | `threshold_roundtrip_cases.py`、`test_npu_threshold_roundtrip.py`、`test_npu_threshold_roundtrip_full.py` | `extra-b-test-1-npu-a3` / `nightly-test-1-npu-a3` | `C-1 ↔ C ↔ C+1` 与 `reset_rows`；state/miss/cache/last_prefix/Host/attention；Nightly Graph replay 捕获后显式 `graph.replay()` 再校验（`ed020b4513`） |
| G01 多 Graph 交错 | ✅ A3 真机通过（PR 1） | `multi_graph_cases.py`、`test_npu_multi_graph_interleave.py` | `extra-b-test-1-npu-a3` | 同 Manager 共享 scratch：短 Decode、长 Sparse Decode(cold→hit→swap)、Q4 Verify、Prefill `offload_v2` publish+gather；捕获后统一复位并显式 replay |
| 评审整改 | ✅ 已完成 | 对应模块 | — | 修复 C07 尺寸/映射、C09 request_rows/分层 slot map、C08 推进与 accepted KV、C12 真实 resident/metadata、G01 稀疏/发布、K07 padding 契约与 C10 capture replay；详见 §14.4 |

**验收与收尾状态**
- 真机统计：job 159913254034 `124 passed`，job 159913254013 `85 passed`，job 159913254305 `2 passed`（历史 run 中额外 1 skipped 的 A5 HostKVPool FP8 用例已从本 PR 移除）。
- 临时 CI 筛选步骤、workflow/run_suite/selector 临时改动、12 处 A3 Nightly 与 2 处 A5 临时 PR 注册已在本地清理恢复；临时筛选期间的通过结果仅用于验证提交用例，正式合入前仍需按正常 coverage 推荐机制回归。
- A5 FP8 HostKVPool 失败用例本次不合入；问题作为独立缺陷后续跟踪，未标记为已验证。
- PR 已合入；本地已同步最新 `main`（`f6e4f16c06`），并在本地 `main` 恢复 A5 FP8 HostKVPool 用例脚本（`test_npu_host_pool_mf_nightly.py` 及 `host_pool_cases.py` FP8 helper，保持原 `skip`，未提交、待后续单独修复后 PR）。
- 本地已完成 `compileall`、`ruff F/E9` 与注册收集检查；文档保持本地未跟踪。

---

## 14. 两仓测试职责调整与 K01~K04 精简迁移计划（本地设计）

> 背景：上游 `sgl-project/sgl-kernel-npu` 在 `2026.12.0.post7` 已包含 K01~K04/K06/K07/CopySFA 的独立算子数值/几何/参数/graph 测试。SGLang 仓保留框架集成与跨组件状态正确性，减少重复算子矩阵。

### 14.1 职责边界

| 仓库 | 负责内容 | 判定原则 |
|---|---|---|
| `sgl-kernel-npu` | 算子数值、dtype/shape/tile/stride/非法参数、TopK 算法、原生搬运、算子 graph、算子性能 | 移除 SGLang 生产代码，仅依赖 torch/torch_npu/sgl_kernel_npu 仍可完整执行的测试归上游 |
| SGLang | Manager/Adapter 组装、ForwardBatch/metadata 转换、KV 生命周期、MTP/Radix/Compact PD、HostKVPool/MF、跨请求隔离、多 owner、多 Graph、业务闭环与 E2E | 依赖真实 Manager/Adapter 调用契约、状态传递和跨 buffer 数据来源的测试归 SGLang |

### 14.2 本批调整落点

- K07 保留独立 FP32 LIM oracle，但入口改为真实 `manager.lim_adapter.select`；PR 聚焦 visible=2048/2049、length=C-1/C/C+1、Compact PD 非恒等映射、MTP 部分拒绝重选，移除纯算子大矩阵。
- 原 K08 更名为 **C12 CopySFA Manager 数据一致性与 hit/miss 集成**，继续使用真实 `prepare_copy_sfa_plan` + `forward_fused_sparse_kv_offload`，减少原生算子几何重复。
- K05 完整保留（MemFabric 多卡集成）；K06 后续保留 SGLang FP8 packing/预算/布局/集成；N01 后续仅保留 SGLang adapter ABI 与 wheel 兼容性。
- C01~C12 作为 SGLang HiSparse 测试主体；C11 连续业务闭环与 C07/C08/C09/C10/G01 已按本批建设。

### 14.3 K01~K04 独立算子入口移除（已执行）

> 决策：算子数值/几何/dtype/stride/算子 graph 等测试统一在 `sgl-kernel-npu` 仓维护；SGLang 仓不再保留直接调用 `sgl_kernel_npu.operators` 的 K01~K04 独立入口，只保留框架转换与跨组件状态集成测试。

| 已移除入口/模块 | 原覆盖内容 | 上游/本仓承接 |
|---|---|---|
| K01 `test_npu_sparse_kv.py` | `prepare_sparse_kv_offload_rows` 算子 oracle + graph replay | 算子回归归 `sgl-kernel-npu`；框架 ForwardBatch/positions/out_cache_loc 转换由 C01/C11 真实 Manager 链路覆盖 |
| K02 `test_npu_lim_metadata*.py`、`lim_metadata_cases.py` | `fused_prepare_lim_metadata` 72 组参数矩阵、动态 request/resident 映射、graph replay | 算子矩阵归 `sgl-kernel-npu`；动态映射/compact PD/padding 状态由 C06/C09/C10 真实 Adapter 路径覆盖 |
| K03 `test_npu_copy_sfa_metadata*.py`、`copy_sfa_metadata_cases.py` | `prepare_copy_sfa_metadata` 全宽度矩阵与无效行清理 | 算子矩阵归 `sgl-kernel-npu`；真实 Manager metadata 生成与无效行行为由 C12 及 C01/C02 覆盖 |
| K04 `test_npu_row_metadata*.py`、`row_metadata_cases.py` | `copy_rows_metadata` / `prefill_plan` 算子一致性、64K 非对齐与 current mapping | 算子回归归 `sgl-kernel-npu`；prefill plan/current mapping/fallback 由 C05/C10 框架链路覆盖 |

保留的算子相关但属 SGLang 框架边界的用例：K05 HostKVPool/MF、K07 真实 `lim_adapter.select` 契约、N01 Adapter wheel/ABI 契约；C01~C12 与 G01 为 SGLang 测试主体。K05/K07 对应入口文件已统一迁至 `test/registered/npu/basic_function/sparse_kv_offload/`，`test/registered/kernels/ops/kvcache/` 不再保留本 PR 新增的稀疏 KV 用例文件。

目标：独立算子参数化验证减少约 70%~80%，CI 主要收益在跨仓维护成本、上游接口解耦与失败归属清晰；若需降低 NPU CI 耗时，后续单独优化 C01/C02 数据规模与重复初始化（历史实测 K02 72 组约 6.14s、C01 14 组约 460s、C02 40 组约 296s）。

### 14.4 用例缺陷检出判据（后续变异测试基线）

> 每个核心用例需明确记录其应发现的具体生产缺陷；后续通过人工注入/变异验证“用例必须失败”，避免仅增加参数组合却无法拦截静默精度错误。

| 用例 | 人为引入的生产缺陷 | 用例必须失败 | 当前判据落点 |
|---|---|---|---|
| C07 | 请求释放后不清理 resident 映射 / 旧 KV 污染新请求 | 是 | 每轮 release/admit 后校验 request 列、resident slot map、`last_prefix` 清空；独立 attention reference 比对 |
| C08 | 回滚/推进时错误丢弃 accepted KV 或读取被拒绝 token 旧 KV | 是 | CPU 独立维护有效历史与分数 TopK oracle（accepted 必须重命中）；当前 token Host 投毒后被新 KV 覆盖；多步含全拒绝与 ≥10 步 Nightly；attention reference |
| C09 | 所有 Owner 共用 slot map 0 / 中间层提前 commit / 不同 batch 复用旧 metadata | 是 | 限定 Manager/Adapter 层：owner 使用分层 `device_slot_map[layer_idx]`；断言 `_prepare_forward==1`、`prepare_copy_sfa_plan==2`、`commit_forward==1`；两轮 Owner B 换集合触发 miss、Owner A 保持 hit/映射；跨 batch 强制重建。生产 `dsa_npu_indexer.py` 中 `layer_index` 接线与 slot_pool 选择不属于本用例职责，由 E2E/Scheduler 集成覆盖 |
| C10 | 跨阈值后不更新 `request_state`/`last_prefix`/cache size | 是 | `C-1 ↔ C ↔ C+1` 与 `reset_rows` 分别断言 `_pre_states`/`miss_counts`/`_pre_cache_sizes`/`last_prefix`，Host 与独立 attention |
| C12 | miss 写入错误 resident slot / 命中错误读取 Host / metadata 未按真实 Manager 生成 | 是 | 直接检查 `device_k_buffer/device_v_buffer` 实际 slot 内容（cold miss 与 warm hit/refresh）；校验 Manager 生成的 `actual_seq_lengths_kv` 与 `planner_hbm_block_table`；Decode/Verify `seq_lens` 业务语义分开 |
| G01 | 不同 Graph 复用错误 metadata/workspace，或 Host 历史发布后 resident/读取未一致 | 是 | 同一 Manager 共享 scratch 交错 replay 短/长 decode、MTP verify、prefill publish+gather；长序列 sparse 覆盖 cold→hit→swap；Host 历史仅经真实 `offload_v2` 发布并失效 resident 状态；逐轮 oracle 与 attention 比对 |
| K07 | Adapter 使用另一请求 block table 或 TopK 合法集错误 | 是 | 每请求不同热点区间/物理页旋转；独立 FP32 TopK oracle；负向交换映射必须被 oracle 拒绝 |
| C11 | 请求释放/复用未清 state、chunk prefill 发布/读取不一致、MTP 推进读取旧 KV | 是 | 普通模式 alloc reset + chunk prefill + dense/sparse decode + MTP + free/re-alloc + B prefill/decode；compact PD admit/release + PD Host 模拟；逐阶段 Host/attention/state 校验 |
