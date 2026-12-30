# NPU A5（arch35）HiSparse FP8 测试用例设计

> 适用代码：`python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/`（FP8 路径）
> 适用硬件：**仅 Ascend A5（arch35）**，不覆盖 A3/A2 及其他 NPU
> 文档定位：与 [hisparse_e2e_test_cases.md](hisparse_e2e_test_cases.md)（E2E 验收清单）、[fused_sparse_kv_device_test_cases.md](fused_sparse_kv_device_test_cases.md)（A3/A5 设备级总览）并列的 **A5 独立测试设计与落地清单**。本文覆盖 A5 专项 FP8 设备级用例、现有 A5 资产、参考实现与容差约定、CI 注册方式以及仍未闭环的 E2E/多节点缺口。

---

## 0. 背景与范围

### 0.1 为什么 A5 需要独立文档

NPU 上 HiSparse 对应 **Sparsity-driven KV Offload**（`SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD=1` + `SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA=1`，非通用 `--enable-hisparse`）。A3 与 A5 在生产链路上是两套实现：

| 平台 | KV 布局 | 算子链 | 设备级覆盖归属 |
|---|---|---|---|
| A3 | BF16 split K/RoPE（`kv_bytes_per_token=1152`） | `fused_lightning_indexer_manage` + `fused_scatter_copy_sparse_flash_attention_split` | `fused_sparse_kv_device_test_cases.md`（C01~C12/K07 等） |
| **A5（arch35）** | **packed FP8 DSA KV record（`kv_bytes_per_token=656`）** | `fused_quant_lightning_indexer_manage_full_visible`（FP8 LIM） + `fused_quant_scatter_copy_sparse_flash_attention_v2`（FP8 CopySFA，需 `a5_copy_sfa_capabilities()["resident_source_gather"] == 1`） | **本文** |

因此 A3 的 BF16 用例通过不能代表 A5；A5 的 FP8 packed 布局、token-wise FP32 descale、`pack_dsa_quant_kv_cache`、`FP8SparseKVCacheManager`、`FP8DecodeAdapter`、`forward_fp8_prefill_attention`、`prefill_packed` 工作区必须由 A5 真机用例单独覆盖。

### 0.2 本文覆盖

- 真实 A5 设备级用例：kernel/算子级、Manager/Adapter 组件级、Prefill/Decode 集成、NPUGraph 捕获回放；
- A5 专项 CI 注册（`nightly-acc-test-4-npu-a5`）；
- 与现有 A5 资产（FP8 prefill plan、FP8 HostKVPool）的衔接；
- 仍未自动化的 A5 E2E 与多节点缺口清单。

### 0.3 不在本文范围

- A3 BF16 设备级细节（见 [fused_sparse_kv_device_test_cases.md](fused_sparse_kv_device_test_cases.md)）；
- 启动 server、加载完整模型权重的 E2E 验收用例（见 [hisparse_e2e_test_cases.md](hisparse_e2e_test_cases.md) 的 `HS-002/102/302/303/401/402/403`，当前仍需后续补齐）；
- CPU/mock 单测（`test/registered/unit/npu/sparsity_driven_kv_offload/`、`test/registered/unit/npu/test_sparsity_driven_kv_offload_config.py`），仅作为纯 Python 逻辑的补充证据；
- 上游 `sgl-kernel-npu` 仓自身的算子几何/stride/dtype 大矩阵（按两仓职责归上游，本仓聚焦 SGLang 组装与跨组件数据来源）。

---

## 1. A5 FP8 约束与前置条件

### 1.1 几何与布局约束

| 约束 | 取值 |
|---|---|
| KV dtype | `torch.float8_e4m3fn`（CLI：`--kv-cache-dtype fp8_e4m3`） |
| packed record 宽度 | `656 = 512 (FP8 latent) + 64*2 (BF16 rope) + 4*4 (per-128-tile FP32 scale)` |
| `top_k` | 必须 `== 2048` |
| `context_len` | `<= 262144`（且受通用 `<= 2**21` 限制） |
| `copy_sfa_query_heads` | 必须落在 `{8, 16, 32, 64, 128}` |
| `max_query_width` | `1..14`（decode 用 1，MTP verify 用 2..14） |
| Indexer 量化模式 | 仅 `QUANT_MODE_TOKEN_FP8`；`QUANT_MODE_MXFP8` / `QUANT_MODE_MXFP4` 在 `BudgetPlan.bind_index_k_pool()` 被拒绝 |
| 两套 scale | 主 KV：packed record 内 per-128-tile FP32 scale；Indexer：token-wise FP32 descale（`query_scale` 形状 `(rows, heads)`，`key_scale` 形状 `(pages, 128, 1)`）；两者不可混用断言 |
| 模型/后端 | DSA 家族 MLA + `--attention-backend ascend` + MLA backend |
| 并行/PD | `PP=1`、DCP 关闭；PD decode 需 `attn_cp_size==1`、transfer backend 仅 `ascend`/`mooncake`、host receive threshold `1` |
| 投机解码 | 仅 `EAGLE`/`NEXTN` 且 `--speculative-eagle-topk 1` |

### 1.2 软件/环境依赖

- `torch_npu` 可用且 `is_npu_arch35()` 为 True（用例内统一 `pytest.skip` 门禁）；
- `sgl-kernel-npu` wheel 必须包含：
  - `npu::fused_quant_lightning_indexer_manage_full_visible`；
  - `npu::fused_quant_scatter_copy_sparse_flash_attention_v2` 且 `torch.ops.npu.a5_copy_sfa_capabilities()["resident_source_gather"] == 1`；
  - `pack_dsa_quant_kv_cache` 依赖的 `sgl_kernel_npu.operators.quant.dynamic_quant`；
  - `unidex_copy_inplace`（`copy_fp8_kv_rows`）、`prepare_sparse_kv_offload_rows`、`prepare_copy_sfa_metadata`、`fused_prepare_lim_metadata`、`validate_fused_fp8_kv_layout`；
- `memfabric_hybrid`（`HostKVPool` 的 SHARED host 池）；A5 单 rank `Scene.SHARED` `offload.initialize` 曾因环境问题挂起，已确认为环境问题并放开，运行前需保证 A5 MemFabric/TENT 运行环境正常；
- 单测试使用 1 个 NPU，`torch.npu.set_device(0)`；固定随机种子。

### 1.3 A5 套件与运行方式

| 项 | 说明 |
|---|---|
| 套件 | `nightly-acc-test-4-npu-a5`（4 NPU A5，nightly，`nightly-test-npu.yml` 中 `linux-amd64-a5-4`） |
| PR 门禁 | 当前 PR 流水线无 A5 job；A5 用例仅在 nightly 运行（PR 接入方案另行评审） |
| 直接运行 | `pytest test/registered/npu/basic_function/sparse_kv_offload/test_npu_fp8_kernel_device.py` / `test_npu_fp8_manager_device.py` / `test_npu_host_pool_mf_nightly.py` / `test_npu_prefill_plan_fp8_a5.py` |
| 套件运行 | `python3 test/run_suite.py --hw npu --suite nightly-acc-test-4-npu-a5 --nightly`（`nightly=True` 注册的用例必须带 `--nightly` 才能被选中） |

---

## 2. A5 测试资产总览（落地后）

### 2.1 新增/放开的设备级入口

| 文件 | 注册 | est_time | 覆盖 |
|---|---|---|---|
| `test/registered/npu/basic_function/sparse_kv_offload/test_npu_fp8_kernel_device.py` | `nightly-acc-test-4-npu-a5`, `nightly=True` | 80s | A5-K01 ~ A5-K04 + A5-K08 + A5-C04c（FP8 算子/布局/非均匀 Scale/LIM/CopySFA/TopK 边界/Attention 错误注入门禁） |
| `test/registered/npu/basic_function/sparse_kv_offload/test_npu_fp8_manager_device.py` | `nightly-acc-test-4-npu-a5`, `nightly=True` | 180s | A5-C01 ~ A5-C04 + A5-C04b/C06/C06b（FP8 预算/Manager/Decode 动态图/Prefill/真实 Prefill 数值/阈值多步/capacity=4096 阈值） |
| `test/registered/npu/basic_function/sparse_kv_offload/test_npu_host_pool_mf_nightly.py` | `nightly-acc-test-4-npu-a5`, `nightly=True` | 20s | A5-K05（FP8 packed `HostKVPool`，已移除 `@pytest.mark.skip`） |
| `test/registered/npu/basic_function/sparse_kv_offload/test_npu_prefill_plan_fp8_a5.py` | `nightly-acc-test-4-npu-a5`, `nightly=True` | 20s | A5-C05（已有 FP8 prefill plan 元数据用例） |
| `test/registered/npu/basic_function/sparse_kv_offload/test_npu_fp8_flow_device.py` | `nightly-acc-test-4-npu-a5`, `nightly=True` | 300s | **A5-B01 ~ A5-B08 业务全流程**（真实 Prefill→Host→LIM→Resident→CopySFA→Decode→Release/复用，见 §7.5；共用 `fp8_flow_cases.py::FlowHarness`） |

共享实现位于 `python/sglang/test/ascend/sparse_kv_offload/fp8_cases.py`；公共夹具 `fixtures.py::IndexPool` 增加可选 `store_dtype` / `kv_cache_dim` / `indexer_quant_mode` 参数以支持 FP8（默认值保持 BF16 行为不变）。

### 2.2 仍为 CPU/mock 的补充覆盖（不作为 A5 真机证据）

| 文件 | 说明 |
|---|---|
| `test/registered/unit/npu/test_sparsity_driven_kv_offload_config.py` | `resolve_sparse_kv_budget` / `bind_index_k_pool` / MX 模式拒绝等 mock 断言 |
| `test/registered/unit/npu/sparsity_driven_kv_offload/test_npu_fp8_kv_metadata_reuse.py` | FP8 LIM 元数据复用、per-layer scale 传递（`MagicMock`） |
| `test/registered/unit/npu/sparsity_driven_kv_offload/test_npu_fp8_kv_publication_reuse.py` | FP8 EXTEND plan 生命周期、workspace 复用逻辑（CPU stub） |
| `test/registered/unit/npu/sparsity_driven_kv_offload/test_npu_pool_configurator.py`、`test_npu_fused_lim_state.py` 等 | 其余 FP8 配置/状态契约 |

---

## 3. 用例清单

> 编号沿用设备级文档的 K（kernel/算子）/ C（组件/Manager）分组，但均为 A5 专项；每个用例内部以 `is_npu_arch35()` 守门，非 arch35 直接 skip。

### 3.1 Kernel / 算子级（A5-K）

#### A5-K01 FP8 算子加载与 arch35 capability

- **入口**：`test_npu_fp8_kernel_device.py::test_fp8_operator_loaders_and_capability`
- **目标**：确认 A5 wheel 的 FP8 LIM / FP8 CopySFA 算子可在真实设备解析，且 `a5_copy_sfa_capabilities()` 返回 `resident_source_gather == 1`。
- **场景/步骤**：
  1. `is_npu_arch35()` 通过并 `torch.npu.set_device(0)`；
  2. 调用 `load_fp8_lim_operator()`、`load_fp8_copy_sfa_operator()`；
  3. 校验返回对象可调用、`torch.ops.npu.a5_copy_sfa_capabilities()` 的 `resident_source_gather == 1`。
- **断言**：无 `RuntimeError`；capability 字段精确等于 1。缺失能力时由加载器抛出明确错误（NEG-17 正向路径）。
- **覆盖代码**：`python/sglang/kernels/ops/attention/npu_lim.py`（`load_fp8_lim_operator`）、`npu_copy_sfa.py`（`load_fp8_copy_sfa_operator`）。

#### A5-K02 `pack_dsa_quant_kv_cache` 布局与反量化参考

- **入口**：`test_npu_fp8_kernel_device.py::test_pack_dsa_quant_kv_cache_layout_and_dequant`
- **目标**：验证 FP8 packed KV record 的字节布局、BF16 rope 原样搬运、scale 合法性，以及用独立解析代码还原出的 FP32 数值与原始 latent 一致。
- **场景**：`tokens=128`、`kv_lora_rank=512`、`qk_rope_head_dim=64`、`quant_block_size=128`、随机 BF16 latent/rope（seed=5100）。
- **断言**：
  - 输出 shape `(128, 656)`、dtype `float8_e4m3fn`、`656 == 512 + 64*2 + 4*(512//128)`；
  - 字节区间 `[512:640]` 经 `uint8` 视图后与 `rope` 的 BF16 字节逐字节相等（`rtol=0, atol=0`）；
  - 字节区间 `[640:656]` 按 FP32 解析得 `(128, 4)` per-tile scale，全部有限且 `> 0`；
  - 独立反量化：`latent_deq = fp8_latent * scale.repeat_interleave(128)`，`||latent_deq - latent|| / ||latent|| < 0.1`；rope 反量化最大误差 `== 0`；
  - **分块独立性（A5-K09）**：4 个 128 维 tile 分别使用 `1 / 64 / 0.01 / 8` 量级的数据；校验 per-tile scale 严格满足 `tile1 > tile3 > tile0 > tile2`，且逐 tile 反量化最大误差 `< 0.15 × tile_max`，可发现 scale 错位/串块；
  - **极值/零值/微小值（A5-K07）**：全零、常量 1、大幅值 1000/60000、微小值 1e-4、混合分块与负值输入；FP8 有限值仅检查前 512 字节 latent（避免把 BF16 RoPE / FP32 Scale 字节误解释为 FP8 NaN），校验 scale/dequant 全有限，零行反量化严格为 0，非零行 scale `> 0`，rope 字节仍逐字节精确。
- **参考实现**：`fp8_cases._dequantize_packed_rows`（纯 CPU torch，不调用被测 kernel）。
- **覆盖代码**：`python/sglang/srt/hardware_backend/npu/memory_pool_npu.py::pack_dsa_quant_kv_cache`、`fp8_kv_manager.py::FP8SparseKVCacheManager.offload_v2` 的打包步骤。

#### A5-K03 FP8 LIM TopK 独立 oracle

- **入口**：`test_npu_fp8_kernel_device.py::test_fp8_lim_adapter_topk_matches_oracle`
- **目标**：通过真实 `FP8DecodeAdapter.select` 驱动 `fused_quant_lightning_indexer_manage_full_visible`，用独立 FP32 score + causal mask 校验 FP8 TopK 正确性，并校验 sparse/dense 状态与 padding 行。
- **场景**：
  - `batch=3`（2 个有效请求 + 1 padding）、`capacity=4096`、`length=capacity+129=4225`、`context=4352`、`top_k=2048`、index heads=32、`max_query_width=1`；
  - 每个请求使用不同的 page 置换表（`_paged_table`，行间 shift 不同），防止跨请求映射串扰；key_scale 按逻辑 token/物理页变化，同时覆盖跨页 scale；
  - **非均匀 scale（A5-K06）**：query 前 16 个 head 走 dim0（`query_scale=2`）、后 16 个 head 走 dim1（`query_scale=4`），`weights=1/16`；高分集合 B 使用 `(k0=0,k1=3,key_scale=4)`（score 48 且包含当前 token），对照集合 A 使用 `(k0=16,k1=0,key_scale=1)`（score 32）；未来位置 `(0,16,4)` 投毒必须被 causal mask 排除；
  - 两个请求的高分集合不同（请求 0：`range(length-2048, length)`；请求 1：`range(1, 2048)+[length-1]`），对照集合分别为 `range(0,2048)` 与 `range(2048,4096)`；
  - 翻转 scale 后（B 的 `key_scale=0.25`、A 的 `key_scale=4`）再次调用同一 adapter，期望 TopK 翻转为集合 A，验证 scale 不被缓存/复用；
  - 随后用相同 adapter 执行 `length=100`（`< capacity`）的 dense 状态选择。
- **断言**：
  - 独立 FP8 oracle：`q_deq = q_fp8 * query_scale`，`k_deq = k_fp8 * key_scale`，`score = sum_h(relu(q_deq·k_deq) * w)`，causal mask；调用 `assert_lim_topk_matches_scores`（`eps=1e-2`）；
  - **检错性验证**：分别用“忽略 query_scale”“忽略 key_scale”“两者都忽略”的错误 oracle 校验同一组 `source_ids`，均必须断言失败（证明非均匀 scale 真正参与判定）；负向交叉验证请求 1 score 校验请求 0 也失败；
  - 翻转 scale 后 oracle 通过且 `set(source_ids) == set(alt_set)`，与原 `source_ids` 不相等；
  - sparse 状态：`_pre_states[:2] == [-2, -2]`、`miss_counts[:2] == [capacity, capacity]`、`_pre_cache_sizes[:2] == [capacity, capacity]`；padding 行 `valid_rows[2]` / `sparse_rows[2]` 为 False；
  - dense 状态（`length=100`）：`_pre_states[:2] == [-3, -3]`、`miss_counts[:2] == [0, 0]`、`_pre_cache_sizes[:2] == [0, 0]`、有效行 `valid_rows` 为 True、padding 行 False。
- **覆盖代码**：`fp8_kv_manager.py::FP8DecodeAdapter`、`fused_lim.py::LIMDecodeAdapter.select/_prepare_forward`、`npu_lim.py::load_fp8_lim_operator`。

#### A5-K04 FP8 CopySFA Manager 数值/命中-未命中/刷新

- **入口**：`test_npu_fp8_kernel_device.py::test_fp8_copy_sfa_manager_numeric`
- **目标**：以真实 `FP8SparseKVCacheManager` + 手写 `LIMSelection` plan 驱动 FP8 CopySFA，覆盖 cold→warm→refresh 三轮：resident 全量填充、部分命中 + host miss 重取、current token 每次刷新、host 投毒隔离；输出与独立反量化 FP32 attention 参考对比。
- **场景**：
  - `batch=2`、`capacity=4096`、`query_width=1`、`length=capacity+129`、`context=4352`、`heads=8`、单层；
  - 用手写 plan（`ResidentPlanOracle` + `_selected_sets_fp8`）构造：cold 全量 miss（`miss_counts=capacity`）；warm 为 2045 hits + 2 host misses + current 刷新（`miss_counts=3`）；refresh 为仅 current 刷新（`miss_counts=1`）；
  - host KV 初始化为随机 BF16 latent/rope 经真实 `pack_dsa_quant_kv_cache` 打包后的 int8 record，同时保存其独立反量化 payload；
  - warm/refresh 轮都将整块 host buffer 填充 `-5`，仅重写 miss 行；**每一轮都重新生成不同的 fresh current KV**，并断言新 packed 与上一轮不同；
  - 显式定位 current token 的 resident slot，校验其字节等于本轮 fresh packed 且不等于上一轮 packed。
- **断言**：
  - `adapter.actual_seq_lengths_kv[:batch] == [capacity + query_width - 1] * batch`；
  - `planner_hbm_block_table[:batch]` 等于 `slot * (capacity//128) + arange(capacity//128)`；
  - resident packed buffer 的指定 slot 字节与期望 packed 行**逐字节精确一致**（cold：全部 miss 行；warm/refresh：miss/refresh 行 + topk 采样 hit 行）；
  - current token 刷新：`resident[current_slot] == fresh_packed` 且 `!= previous_fresh_packed`；
  - attention 输出与“反量化 payload + FP32 reference attention”一致：初值 `rtol=0.05, atol=0.05`，断言消息附带 `max_abs/rms/rel_l2` 统计；
  - **错误注入**：将期望输出人为偏移 `4*atol` 后断言辅助函数必须失败；
  - `plan.miss_counts` 等于 oracle（cold `capacity` / warm `3 * query_width` / refresh `1 * query_width`）。
- **参考实现**：`_dequantize_packed_rows` + `reference_attention`（`reference_attention.py`）+ `ResidentPlanOracle`（`reference_resident_plan.py`）。
- **覆盖代码**：`fp8_kv_manager.py::FP8SparseKVCacheManager.offload_v2/_run_copy_sfa`、`copy_fp8_kv_rows`、`fused_manager.py::prepare_copy_sfa_plan`、`npu_copy_sfa.py::load_fp8_copy_sfa_operator`。

#### A5-K05 FP8 packed `HostKVPool` MemFabric 传输（原用例放开）

- **入口**：`test_npu_host_pool_mf_nightly.py::test_host_kv_pool_fp8_packed_copy_and_alignment`
- **目标**：验证 A5 上 `HostKVPool(widths=(656,), dtype=int8)` 的 MemFabric SHARED 分配、2 MiB 对齐、`copy_fp8_kv_rows` D2H/H2D 精确搬运、`publish()` 与 NPUGraph replay。
- **状态**：A5 `Scene.SHARED` 单 rank `offload.initialize` 挂起已确认为环境问题；本次移除 `@pytest.mark.skip`，恢复 nightly 运行。
- **断言**：每个 component `data_ptr() % (2*1024*1024) == 0`；eager 与 graph replay 输出与 `torch.where(valid, payload, -17)` 逐字节一致；replay 前 `payload.add_(1)` 后仍精确一致。
- **CI**：`nightly-acc-test-4-npu-a5`，`est_time=20`。

#### A5-K08 FP8 LIM TopK 边界与并列分数（新增）

- **入口**：`test_npu_fp8_kernel_device.py::test_fp8_lim_topk_boundary_and_ties`
- **目标**：校验 rank 2048/2049 截断边界与全相同分数的合法等价判定。
- **场景/断言**：
  - `batch=2`、`capacity=2048`、`length=2049`、`context=2176`；
  - 截断边界：行 0 高分集合 `1..2048`、对照 token `0`；行 1 高分集合 `0..2047`、对照 token `2048`；预期精确选择高分集合（丢弃对照 token），独立 oracle 校验通过且 `_pre_states == [-2,-2]`；
  - 全并列：所有 2049 个可见 token 同分（同为 48），`assert_lim_topk_matches_scores` 必须走合法等价分支，且选出 2048 个唯一、在可见范围内的 id。

### 3.2 组件 / Manager 级（A5-C）

#### A5-C01 FP8 预算、几何校验与 Indexer K 池绑定

- **入口**：`test_npu_fp8_manager_device.py::test_fp8_budget_and_bind_index_k_pool`
- **目标**：在 A5 真机环境（真实 `validate_fused_fp8_kv_layout`）验证 `resolve_sparse_kv_budget` 与 `BudgetPlan.bind_index_k_pool` 的 FP8 契约与负向拒绝。
- **场景/断言**：
  - 合法预算：`uses_fp8_kv=True`；仅 `device_k_buffer`（无 `device_v_buffer`）；shape `(4, 4096, 1, 656)`、dtype int8、count=2；`prefill_packed` shape `(4, 128, 1, 656)`；
  - 绑定后：`host_token_capacity == pages*128`、`host_kv_spec.nbytes == pages*128*656*2`、`host_kv_bytes == host_kv_spec.nbytes`；
  - 非法几何（`top_k=1024`、`copy_sfa_query_heads=4`、`context_len=262272`）均抛 `ValueError("Invalid FP8 KV geometry on arch35.")`；
  - 非法绑定：KV 宽度不匹配 → `Packed FP8 KV row width does not match the budget plan.`；`QUANT_MODE_MXFP8` / `QUANT_MODE_MXFP4` → token-wise recipe 拒绝文案；Indexer K dtype（BF16）或 shape（页内 slot 64）不匹配 → `Indexer K pool layout does not match the model budget plan.`；空 `indexer_layer_ids` → `Native LIM requires at least one indexer K layer.`；
  - `BudgetPlan` 其余接口：`full_context_bytes_per_request`、`without_prefill_workspace`（`prefill_packed` 移除且 HBM 差值等于其字节数）、`validate_batch_size`（合法通过 / 超 `resident_rows` 拒绝）；
  - `get_sparse_kv_cache_tokens` 默认容量（`cache_tokens=0` → `max_query_width * top_k`，width=1/2）与非法宽度 `0/15` 拒绝；
  - compact 预算：`resident_rows(2) < request_rows(4)` 时生成 `request_to_resident`，`device_slot_map` 行数为 `resident_rows+1`；
  - `fit_sparse_running_requests`：正常容量计算、`max_total_tokens` 上限裁剪、可用内存不足抛 `RuntimeError("Cannot fit one sparse KV resident row")`。
- **覆盖代码**：`fused_budget.py::resolve_sparse_kv_budget`、`BudgetPlan.bind_index_k_pool`、`npu kvcache` 真实布局校验。

#### A5-C02 `FP8SparseKVCacheManager` 构造与内存记账

- **入口**：`test_npu_fp8_manager_device.py::test_fp8_manager_construction_layout`
- **目标**：验证 FP8 Manager 真实构造、单 packed buffer HostKVPool、缓冲形状/dtype/对齐、预填充工作区与 HBM 记账。
- **场景**：2 层、`heads=8`、`context=4352`、`capacity=4096`、`prefill_workspace_tokens=512`、`request_rows=3`。
- **断言**：
  - `lim_adapter` 为 `FP8DecodeAdapter`、`uses_fp8_kv is True`；Manager/Resident 无 `device_v_buffer`；
  - `device_k_buffer` 每层 shape `(3, 4096, 1, 656)` int8；`host_kv_buffer` 每层 int8 且 2 MiB 对齐；
  - `planner_hbm_block_table` shape `(3, 32)`；`prefill_packed` shape `(4, 128, 1, 656)`；
  - 实际分配张量总字节数（resident `device_k_buffer/device_slot_map/last_prefix` + `prefill_packed` + `budget.adapter_buffers`）等于 `budget.managed_hbm_bytes`。
- **清理**：`finally: cleanup_manager(manager)`（释放 MF 分配并 `uninitialize()`）。

#### A5-C03 FP8 Decode 全链路与 NPUGraph 回放

- **入口**：`test_npu_fp8_manager_device.py::test_fp8_manager_decode_eager`、`test_fp8_manager_decode_graph_replay`
- **目标**：在真实 A5 上跑通 `FP8SparseKVCacheManager` 的 decode 完整链路：`offload_v2`（`pack_dsa_quant_kv_cache` + `copy_fp8_kv_rows` + `publish`）→ FP8 LIM `select` → `prepare_copy_sfa_plan` → FP8 CopySFA → `commit_forward`，并验证图捕获后 **多轮动态输入** replay 的一致性。
- **场景**：
  - `batch=2`、`heads=8`、`capacity=4096`、`length=4225`、`context=4352`、2 层、`max_query_width=1`；
  - index key / query / key_scale 使用 `_make_scaled_lim_inputs` 的非均匀 query_scale/key_scale 构造（见 K03），含未来投毒与不同行 page 置换；check 时对 r1 额外校验“忽略 scale 的 oracle 必须失败”；
  - host KV 两层分别预置随机 packed record，并维护每层全局 `expected_packed / expected_payload`（随每次 current 写入更新），保证跨 replay 的 host 状态一致；
  - graph 用例：先 eager 冷启动预热并更新期望状态；以 padding 输入捕获 `NPUGraph`；`reset_rows([1,2])` 后按以下序列原地改输入并 `replay()`，每次使用新的 fresh KV：
    1. `r1_cold`：2 请求，`seq_lens=[4225,4225]`，冷启动；
    2. `r2_warm_decode`：2 请求，`seq_lens=[4226,4226]`，温态增量；
    3. `r3_padding`：请求 `[1,0]`，`seq_lens=[4227,0]`，padding 行输出必须全 0；
    4. `r4_join_request`：请求 `[1,2]`，`seq_lens=[4228,4300]`，新请求/长度跳变；
    5. `r5_mixed_dense_sparse`：`seq_lens=[100,4301]`，行 0 dense / 行 1 sparse 混合；
    6. `r6_swap_after_reset`：`reset_rows([1,2])` 后交换请求槽顺序 `[2,1]` 并交换 page table，校验槽位复用无污染。
- **断言**：
  - 每次 replay：active 行 `valid_rows=True`、padding 行 `valid_rows/sparse_rows=False` 且输出全 0；sparse 行 LIM TopK 通过独立 FP8 oracle，dense 行按全可见 token 参考；
  - **缓存状态与 miss 断言（P1-03）**：R1 cold `state=-2, miss=capacity, cache=capacity`；R2 warm `state=-1, miss=1, cache=capacity`；R3 行 0 `state=-1, miss=1`；R4 行 0 `miss=1`，行 1 长度跳变 `miss∈{74,75}`（74 个新毒 token，并列 B 淘汰最多多 1 个）；R5 dense 行 `state=-3, miss=0, cache=0`、sparse 行 `miss=1`；R6 reset 后两行均回到 cold `state=-2, miss=capacity, cache=capacity`；
  - **每层**（`layer_id=0..1`）resident packed buffer 中被选 slot 字节均精确等于该层对应物理 token 的 packed 行（当前 token 为本次 fresh packed）；
  - 每层、每行 attention 输出与“该层当前反量化 payload + FP32 reference attention”一致（初值 `rtol=0.05, atol=0.05`，带 `max_abs/rms/rel_l2` 统计）；
  - 每次 replay 后上述断言均通过，无挂死/ACL 报错。
- **边界说明**：本用例覆盖 decode（`max_query_width=1`）、多步动态图、padding、dense/sparse 混合、请求槽位复用与跨层 resident 数据；MTP verify（width 2..14）、compact PD `request_to_resident` 映射、多 rank HostKVPool 与多 Graph 交错仍见 §7 缺口。

#### A5-C04 FP8 Prefill（普通 EXTEND）发布、plan、workspace 与分派

- **入口**：`test_npu_fp8_manager_device.py::test_fp8_prefill_workspace_and_attention_dispatch`
- **目标**：验证 A5 FP8 的 EXTEND 路径：`offload_v2` 将 packed current KV 写入 host、每层 `short_resident_end` 清零、`make_fp8_prefill_plan` 生成页表、`get_packed_prefill_kv` 的 workspace 复用/首层清零/回退，以及 `forward_fp8_prefill_attention` 的分派参数与 `_forward_fp8_sparse` 入参。
- **场景**：
  - 2 层、`heads=8`、`context=1024`、`capacity=2048`、`prefill_workspace_tokens=512`（4 页）、`batch=2`、长度 `[130, 70]`、`prefix=0`、总 token 200；
  - host block table：请求 0 页 `[0..7]`，请求 1 页 `[8..15]`；随机 fresh KV（seed=5500）；
  - 预先将 `short_resident_end.fill_(7)`、`last_prefix.fill_(9)` 以观察按层隔离清理；`_forward_fp8_sparse` 用记录器替代，仅校验派发参数与 packed 数据（算子数值由 K04/C03 覆盖）。
- **断言**：
  - 每层 host packed buffer 在 `out_cache_loc` 物理行与 `pack_dsa_quant_kv_cache(fresh)` 逐字节相等；
  - 层 0 后 `short_resident_end[0, 1:3] == [-1,-1]` 且层 1 仍为 `[7,7]`；两层后均为 `-1`；`last_prefix` 保持 9；
  - `metadata.sparse_kv_fused_prefill_plan` 被缓存，`total_pages == 3`，`source/destination/valid/block_table` 与**独立 CPU 逻辑** `_expected_fp8_prefill_plan` 精确一致（不再用生产 `make_fp8_prefill_plan` 生成 expected）；
  - 两次 `_forward_fp8_sparse` 调用：`ends==[130,200]`、`kv_lens==[130,70]`、`block_table==[[0,1],[2,0]]`、`tile_size==128`；`packed` dtype `float8_e4m3fn`、shape `(3,128,1,656)`、与 workspace `data_ptr` 相同（workspace 复用），且 packed 有效行来自各自层 host 对应页、padding 行清零；
  - workspace 边界：测试前向 host 页 0..4 写入互异非零标记（11/22/33/44/55），防止“未搬运但比较全零”假通过；验证 0 页（新 buffer 全零）、1 页（复用 workspace 且页 3 标记 44 精确搬到 offset 0）、3 页主流程、4 页满容量复用 workspace、5 页回退新分配（有效行与 host 标记逐字节一致、尾部 padding 清零）；`cacheable=False` 同样返回非 workspace 新 buffer；
  - `metadata.block_tables` 原 host 页表未被覆盖。
- **覆盖代码**：`fp8_kv_manager.py::offload_v2/get_packed_prefill_kv`、`fp8_prefill_attention.py::forward_fp8_prefill_attention`、`prefill_kv_plan.py::make_fp8_prefill_plan`、`fused_attention.py` FP8 EXTEND 分支。

#### A5-C04b FP8 Prefill Attention 真实数值（新增）

- **入口**：`test_npu_fp8_manager_device.py::test_fp8_prefill_attention_numeric`
- **目标**：用真实 `AscendAttnBackend._forward_fp8_sparse`（绑定到测试 backend）执行 FP8 prefill attention，补齐原 C04 mock 未覆盖的算子数值路径。
- **场景**：
  - 普通 Prefill：`batch=2`、`heads=8`、长度 `[130,70]`（非整页）、`context=1024`、`capacity=2048`；
  - Chunked Prefill + Prefix：chunk1 前缀 `[0,0]` 扩展 `[64,128]`；chunk2 前缀 `[64,128]` 扩展 `[50,70]`（分别覆盖非零 prefix、两次 EXTEND、共享 host 发布）；
  - `topk_indices` 对每个 query 构造 `arange(pos+1)` 有效、其余 `-1` 的 2048 宽索引，验证因果可见范围；`_forward_fp8_sparse` 由真实 `AscendAttnBackend` 方法驱动 `kv_quant_sparse_flash_attention_torch_npu`。
- **断言**：
  - 对每个 query token，用该请求的独立反量化 payload 与 `reference_attention`（FP32）对比，`rtol/atol=0.05` 且带 `max_abs/rms/rel_l2` 统计；
  - 输出 shape 与 token 数一致；chunk2 复用 chunk1 写入 host 的 prefix 数据；`short_resident_end[0,1:3] == [-1,-1]`。
- **覆盖代码**：`fused_attention.py` FP8 EXTEND 分支 → `fp8_prefill_attention.py::forward_fp8_prefill_attention` → `AscendAttnBackend._forward_fp8_sparse`。

#### A5-C04c Attention 门禁与错误注入（新增）

- **入口**：`test_npu_fp8_kernel_device.py::test_fp8_attention_error_injection_guards`
- **目标**：验证 `_assert_fp8_attention_close` 的相对误差门禁确实能识别典型回归。
- **场景/断言**：正常含 0.005 噪声的输出通过；对以下错误注入均必须抛 `AssertionError`：输出全零、输出整体乘 0.8、交换两个请求行、交换两个 head、使用上一轮旧输出（偏移 0.5）。门禁同时检查 `torch.testing.assert_close(rtol/atol=0.05)` 以及 `max_abs <= 0.1`、`rms <= 0.1`、`rel_l2 <= 0.1`（初值，待真机标定）。

#### A5-C06 Prefill→Decode 连续、多步 Decode 与 Dense/Sparse 阈值（新增）

- **入口**：`test_npu_fp8_manager_device.py::test_fp8_prefill_then_multistep_decode_thresholds`
- **目标**：覆盖 A5 FP8 的业务闭环：分块 Prefill 发布 → 连续 Decode 跨 `2047/2048/2049` 阈值 → 请求释放后新请求槽位复用；同时使用非连续物理页/Indexer 页映射与非均匀 scale。
- **场景**：
  - `batch=1`、`heads=8`、`capacity=2048`、`context=2176`、`pages=17`；
  - `req_to_token` 对请求 1/2 分别使用不同的随机物理页排列；Indexer `block_table` 也使用随机页排列（覆盖 A5-C11 非连续地址映射）；
  - 索引 key 使用非均匀 `key_scale` 与 head-wise `query_scale`（高位集合 `1..2048`、对照 token `0`、未来投毒 `2049..2175`）；
  - **物理映射（P2-02）**：请求 1 使用页级随机映射（页间离散、页内连续），槽位复用的新请求使用 token 级随机映射；两种场景均覆盖；
  - 先通过真实 `FP8SparseKVCacheManager.offload_v2` 分两块发布 2046 token 到 host（前缀 0/1024，扩展 1024/1022），逐字节校验 host 行；
  - 依次 Decode：`seq_len=2047`（dense，状态 `-3`，miss 0，cache 0）、`2048`（cold sparse，状态 `-2`，miss `capacity`，cache `capacity`）、`2049`（warm sparse，状态 `-1`，miss 1，cache `capacity`），每步使用不同 fresh KV；
  - **真实同槽位复用（P1-02）**：`reset_rows([1])` 并断言 `last_prefix[1] == -1`；重新绑定**同一个请求槽 1** 的 `req_to_token` 为新 token 级映射，并用明显不同分布（latent 均值 +5、rope 缩放/偏移）重写整块 host KV；随后 `seq_len=2050` 再次使用槽 1（断言 `resident_safe_slots == 1` 与之前一致、状态 `-2`、miss `capacity`、cache `capacity`），输出必须匹配新 KV 参考且与旧 KV 显著不同。
- **断言**：
  - 每步 `_pre_states == [-3] / [-2] / [-1] / [-2]`，`_pre_cache_sizes == [0] / [capacity] / [capacity] / [capacity]`，`miss_counts == [0] / [capacity] / [1] / [capacity]`；
  - sparse 步 LIM TopK 通过独立 FP8 oracle；dense 步按全可见 token 参考；
  - sparse 步 resident packed buffer 被选 slot 字节与全局期望 packed 逐字节一致；
  - 每步 attention 与独立反量化 FP32 参考一致（带 `max_abs/rms/rel_l2` 统计）；每步 fresh packed 与上一步不同；
  - 复用槽位前后 `resident_safe_slots` 均为 1，复用后首次进入 sparse 必为 cold 状态且输出匹配新请求独立参考。
- **补充用例 A5-C06b**：`test_fp8_decode_threshold_capacity_4096` 单独覆盖 `capacity=4096, top_k=2048` 的 `4095 → 4096 → 4097` 阈值（避免 `capacity==top_k` 时无法区分误用 top_k 判阈值）：期望 `(-3, miss 0, cache 0) → (-2, miss 4096, cache 4096) → (-1, miss 1, cache 4096)`，4095 dense 步仍用 LIM TopK 参考、4096/4097 校验 resident 字节与 attention 数值。
- **覆盖代码**：`FP8SparseKVCacheManager.offload_v2`（EXTEND）、`FP8DecodeAdapter.select`、`_run_copy_sfa`、`commit_forward`、`ResidentKVPool.reset_rows`、非连续页映射与阈值切换路径。

#### A5-C05 FP8 Prefill Plan 元数据（已有）

- **入口**：`test_npu_prefill_plan_fp8_a5.py::test_fp8_prefill_plan_page_table_and_valid_mask`、`test_fp8_prefill_plan_empty_batch`
- **目标**：校验 `make_fp8_prefill_plan` 的 `total_pages`、`source`/`destination`/`valid`、`block_table` 行映射（超出计数填 0）以及空 batch。
- **状态**：已存在并通过历史 A5 run；保持 `nightly-acc-test-4-npu-a5` 注册。

---

## 4. 覆盖矩阵（A5 FP8 代码路径 → 用例）

| 代码模块/路径 | 覆盖用例 |
|---|---|
| `npu_lim.py::load_fp8_lim_operator`、`npu_copy_sfa.py::load_fp8_copy_sfa_operator`、`a5_copy_sfa_capabilities` | A5-K01 |
| `memory_pool_npu.py::pack_dsa_quant_kv_cache`、`FP8SparseKVCacheManager.offload_v2` 打包 | A5-K02、A5-C03、A5-C04 |
| `fp8_kv_manager.py::FP8DecodeAdapter`、`fused_lim.py::LIMDecodeAdapter.select/_prepare_forward`（FP8 非均匀 scale 路径） | A5-K03、A5-K08、A5-C03、A5-C06 |
| `fp8_kv_manager.py::FP8SparseKVCacheManager._run_copy_sfa`、`copy_fp8_kv_rows`、`prepare_copy_sfa_plan` | A5-K04、A5-C03、A5-C06 |
| `AscendAttnBackend._forward_fp8_sparse`（真实 FP8 Prefill Attention） | A5-C04b |
| `ResidentKVPool.reset_rows` / 请求槽位复用 / 非连续页映射 / 阈值切换 | A5-C03（R6）、A5-C06 |
| `fused_budget.py::resolve_sparse_kv_budget`（FP8 几何）、`BudgetPlan.bind_index_k_pool`（token-wise / MX 拒绝 / 布局） | A5-C01 |
| `fp8_kv_manager.py::FP8SparseKVCacheManager.__init__/_init_host_pool`、`fused_manager.py::__init__`（FP8 分支） | A5-C02 |
| `fp8_kv_manager.py::get_packed_prefill_kv`、`fp8_prefill_attention.py::forward_fp8_prefill_attention`、`fused_attention.py` EXTEND FP8 分支、`prefill_kv_plan.py::make_fp8_prefill_plan` | A5-C04、A5-C05 |
| `host_pool.py`（FP8 packed 单 buffer、MF SHARED、2 MiB 对齐、publish）、`copy_fp8_kv_rows` | A5-K05、A5-C02、A5-C03、A5-C04 |
| NPUGraph：FP8 decode 图捕获+replay | A5-C03、A5-K05 |
| 反向/配置约束（FP8 几何、MX 量化模式、Indexer 布局） | A5-C01、A5-K01 |

---

## 5. 参考实现与容差约定

### 5.1 独立参考

- **packed record 反量化**（`fp8_cases._dequantize_packed_rows`）：
  - `latent = fp8(bytes[0:512]) * scale(bytes[640:656] as fp32).repeat_interleave(128)`
  - `rope = bf16(bytes[512:640] as raw)`
  - 返回 `[rows, 576]` FP32；
- **FP8 LIM TopK oracle**（`fp8_cases._fp8_paged_scores`）：
  - 按 page table 取出每个请求的因果可见 key 行及其 per-token scale；
  - `q_deq = q_fp8.float() * query_scale`、`k_deq = k_fp8.float() * key_scale`；
  - `score = sum_h(relu(q_deq · k_deq) * weights)`，非因果位置置 `-inf`；
  - 用 `assert_lim_topk_matches_scores(..., eps=1e-2)` 执行“明确间隔精确集合 / 近似并列合法等价”分组判定；
- **Attention 参考**：`reference_attention.py`（FP32 计算，输入为反量化 payload 与显式选中的 source/physical ids）；
- **Resident 命中/未命中规划**：`reference_resident_plan.py::ResidentPlanOracle`（与 BF16 C12 共用）；
- 所有确定性/布局类断言（packed bytes、plan 字段、resident slot 内容、host 搬运结果）均使用 `rtol=0, atol=0` 精确比较。

### 5.2 容差

| 断言类型 | 当前取值 | 说明 |
|---|---|---|
| packed byte 布局 / host-resident 搬运 / plan 字段 | `rtol=0, atol=0` | 精确一致 |
| LIM TopK | `eps=1e-2`（沿用 BF16 K07） | 测试数据人为构造大间隔（16 vs 0），同时保留并列/近阈值合法等价分支 |
| FP8 attention 输出 vs 反量化 FP32 参考 | **初值 `rtol=0.05, atol=0.05` + 门禁 `max_abs<=0.1, rms<=0.1, rel_l2<=0.1`**（`FP8_ATTN_*`） | 统一经 `_assert_fp8_attention_close` 计算并随断言输出 `max_abs / rms / rel_l2`；A5-C04c 覆盖全零、乘 0.8、跨请求交换、head 交换、旧输出五类错误注入；首次 A5 真机运行后按实测收紧；参考使用被测 packed 字节反量化结果，不含 KV 量化误差；K04 另保留 `4*atol` 偏移注入 |
| pack 反量化 latent 相对 L2 误差 | `< 0.1` | E4M3（3 位尾数）相对误差量级的安全上界；分块场景按 `tile_max` 归一化阈值 `< 0.15` |

---

## 6. CI 注册与执行约定

- 新入口统一注册 `register_npu_ci(est_time=..., suite="nightly-acc-test-4-npu-a5", nightly=True)`，不放入 PR 套件（当前 NPU PR 流水线无 A5 job）；
- 文件级 `pytest.importorskip("torch_npu")` + `pytest.mark.skipif(not torch.npu.is_available(), ...)`；每个 case 内 `is_npu_arch35()` 守门；
- 单 NPU 用例显式 `torch.npu.set_device(0)`；固定 `torch.manual_seed` / `torch.Generator`；
- Manager 级用例在 `finally` 中调用 `cleanup_manager(manager)`（同步后释放 MF allocation 并 `uninitialize()`）；
- 失败信息需保留 seed、参数矩阵与参考差异摘要；attention 断言可直接看到 `max_abs`/`rms` 上下文。

---

## 7.5 A5 业务全流程用例（B01-B08，主链路）

模块级用例（K01-K08 / C01-C06b）继续作为检查点与负向契约；主链路由 `fp8_flow_cases.py::FlowHarness` 串联真实模块：

```
请求创建/ Slot 分配 → 真实 Chunked Prefill（FP8 pack → HostKVPool publish → workspace gather → 真实 FP8 Prefill Attention）
→ 每步 Decode（每层真实 LIM select → resident hit/miss/evict → 真实 FP8 CopySFA → commit）
→ 连续 Decode → Release → 新请求同槽位复用 → 再 Prefill
```

`FlowHarness` 在每个环节保留独立检查点：CP1 pack 反量化/RoPE 字节（仅前 512 字节按 FP8 检查有限值）、CP2 Host 逐字节发布、CP3 采样 Prefill Attention 独立参考、CP4 独立 FP32 LIM TopK oracle、CP5 miss/命中 slot 字节及状态、CP6 CopySFA 独立 Attention 参考、CP7 Graph 与 Eager 逐步差分（source IDs / miss / state / host / resident / attention）、CP8 真实 `alloc_rows/free_rows` 回调清理与 written 掩码隔离；参考数据均由原始请求输入独立生成。请求生命周期不再直接调用 `resident_pool.reset_rows`，而是依赖 `ReqToTokenPool.register_on_alloc_rows` 生产回调。

| 用例 | 入口 | 场景 | 核心断言 |
|---|---|---|---|
| A5-B01 | `test_a5_b01_short_request_threshold_and_continuous_decode` | 两组参数：`capacity=2048` Prefill 2046 → Decode 2047/2048/2049 + 连续 16 步；`capacity=4096` Prefill 4094 → 4095/4096/4097 + 连续 16 步 → Release | Dense `-3/miss0/cache0` → Cold `-2/miss=capacity` → Warm `-1/miss1/cache=capacity` 持续 16 步；每步 Prefill/Decode 独立参考一致；Release 后 slot map 清空 |
| A5-B02 | `test_a5_b02_chunked_prefill_then_sparse_decode` | 长请求 Chunked Prefill `2048+2048+129=4225` → Sparse Decode 32 步 → Release；chunk2/3 使用非连续稀疏 indices（历史 head + 近期 tail 混合），并对 sliding-window 会误选的 KV 投毒 | 历史 chunk KV 正确保留；跨页非连续映射；真实稀疏 Prefill Attention + workspace 复用；Cold 后 31 步 Warm 均 `miss1`；Resident 字节/Attention 独立校验 |
| A5-B03 | `test_a5_b03_multi_request_dynamic_lifecycle` | 请求 A(128)/B(4225) 混合 Dense+Sparse 批 → `free_rows(A)` → C 经真实 `alloc_rows` 回调复用槽位并 Prefill 2047 → 批重排 `[B,C]` → 释放 B/C 并再次 alloc 验证回调清理 | 混合批逐行状态/参考；单请求释放不影响存活请求；真实 alloc/free 回调清理 resident/slot map/last_prefix；槽位复用不串 KV |
| A5-B04 | `test_a5_b04_multilayer_independent_lim` | Prefill 4224 → 4 步 Decode；Layer 0 选历史前半段（0..2047）+ poison（miss `[2048,1,1,1]`）；Layer 1 使用固定多 band Key（A=2177..4223、B=2049..2175、C=2179..2304），Query 依次 A/AB/AC/A，miss `[2048,128,127,1]`；第二层 `reuse_metadata=True` | 分层 `layer_expect` 断言不同 miss 轨迹；两层 TopK 重合率 `< topk/4`（实际 1..4）；逐层 resident/KV 隔离；Layer1 历史 Key/Scale 全程不变 |
| A5-B05 | `test_a5_b05_prefill_then_dynamic_graph_replay` | Prefill 2048 → Eager 与 Graph 两条相同业务轨迹：R1 Cold / R2 Warm / R3 **仅改 Index Query** / R4 **仅改 Query Scale** / R5 **仅改 Key Scale** / R6 **仅改 Attention Query** / R7 Padding+行重排 / R8 真实释放→同槽位 alloc→新请求 Prefill→同图 Replay | 历史 Index Key 保持不变；每次 TopK 集合与 oracle 一致且发生预期变化；旧 Attention Query 参考必须失败；Eager/Graph 逐步比对 source IDs、miss、state/cache、written/host 字节、resident 字节/slot map、Attention 输出 |
| A5-B06 | `test_a5_b06_cache_pressure_eviction` | `capacity=4096, top_k=2048`，Prefill 8192（4×2048 Chunk）；**固定历史 Index Key（三组特征维度 A/B/C）**，仅切换 Query A→B→C→A 驱动选择集合与淘汰，最后 A 触发已淘汰 token 重载 → Release | Key/Key Scale 全程不变；逐 step 与独立期望集合 A/B/C 精确一致；miss 数由实际 resident 差集计算并断言；第 4 步断言命中曾驻留但已淘汰的集合 A token（重载）；slot map/字节/Attention 校验 |
| A5-B07 | `test_a5_b07_repeated_slot_release_reuse` | 同一槽位 10 轮：`alloc_rows` → Prefill(1024+1024) → Decode(Cold+Warm) → `free_rows` → 下一轮 `alloc_rows`（真实回调清理），每轮变换映射（连续/跨页离散）与 KV 分布 | 不再直接调用 `reset_rows`；每轮分配后校验生产回调已清空 resident/slot map/last_prefix；旧数据零残留、`written` 掩码清空、Cold/Warm 状态正确 |
| A5-B08 | `test_a5_b08_special_layouts_and_head_padding` | Head padding 组合 `(4→8, 8→8, 12→16, 24→32)`；KV 使用 4 tile 混合量级 `1/64/0.01/8`；**固定 Key/Query/Weights，仅修改 token 0 的 Key Scale** 触发 TopK 变化 | 使用**符合输出 dtype（BF16）的参考值** `expected.to(bf16)` 做逐元素 `assert_close`，并叠加整体 `rel_l2 <= 0.1`、512 维按 4×128 tile 的逐 tile 相对误差门禁（不修改公共严格门限）；Head padding 输出仅保留真实 query heads；仅 1 个 scale 元素变化，忽略该 Scale 的旧 oracle 必须被拒绝 |

> 说明：B01-B08 为主链路全流程；K/C 模块级用例保留用于定位与负向边界。A5-B05 覆盖单 Graph 动态回放，多 Graph 交错（G02）仍见 §7。

## 7. 仍未闭环的 A5 缺口（后续增量）

以下内容目前**没有** A5 自动化覆盖，需后续按优先级补齐或在 E2E 文档中落地：

| 缺口 | 对应用例/文档 | 说明 |
|---|---|---|
| E2E 单实例 FP8 冒烟 | `HS-002`（E2E 文档） | 启动 `sglang.launch_server` + `--kv-cache-dtype fp8_e4m3` + 两个 fused env，校验启动日志、短/中/长请求与无 offload FP8 基线对比 |
| E2E 长上下文/并发 | `HS-102` | 需要更大模型/集群资源与耗时，放 nightly/专项 |
| PD 分离 FP8（A5） | `HS-302` | 单机/多机 1P1D + Ascend/Mooncake、`FP8PrefillPlan` 跨侧交付；当前仅设备级 prefill workspace 覆盖（普通 EXTEND，不含 PD prefill worker） |
| FP8 MTP / verify 宽度 2..14 | A5-C03 扩展 | 当前 decode 用例 `max_query_width=1`；需补 `TARGET_VERIFY`、`resident_refresh_tail`、多步接受/拒绝 |
| compact PD `request_to_resident` | A5-C03 扩展 | 当前 `resident_rows == request_rows`，映射为恒等；需补 `DecodeReqToTokenPool` admit/release 复用路径 |
| 多 rank `HostKVPool`（TP>1） | A5-K05/K03 扩展 | 当前单 rank fake group；需真实多进程 group 验证 SHARED GVA、`broadcast_object`、device collective `publish()` 序关系 |
| 多 Graph 交错执行（A5-G02） | A3 G01 的 FP8 对应 | 当前仅验证单图捕获后多轮动态 replay（A5-C03/A5-G01），尚未覆盖两张 Graph 交替 replay 的 scratch/状态隔离 |
| FP8 多 owner / 生命周期长稳 | A3 C09/C04 的 FP8 对应 | 多 owner TopK 隔离与 50 轮级 admit/release 压力尚未在 A5 重复 |
| FP8 性能/容量/长稳 | `HS-401/402/403` | 需基线数据与长跑资源 |
| 负向启动矩阵（E2E 层） | `NEG-03/11/17` | 设备级已覆盖 FP8 几何/绑定拒绝；启动参数解析与缺 wheel 报错仍可在 E2E/CPU 契约层补充 |

> 说明：独立算子数值/几何/参数大矩阵按两仓职责归 `sgl-kernel-npu`；本仓 A5 用例聚焦 SGLang 的 packed 布局适配、预算绑定、Manager/Adapter 组装、workspace 生命周期与跨 buffer 数据一致性。
