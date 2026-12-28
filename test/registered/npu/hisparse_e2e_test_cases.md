# NPU HiSparse（Fused LIM + CopySFA）E2E 测试用例（文字版）

> 适用代码：当前仓库 `python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/`
> 文档定位：仅覆盖 `SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD=1` 且 `SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA=1`（即 fused LIM + CopySFA 模式）的端到端（E2E）验收用例清单，供编写 `test/registered/npu/**` 自动化用例及人工验收使用。

## 0. 范围与前提

### 0.1 覆盖范围（固定组合）

本文所有正向用例均固定开启：

```bash
export SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD=1
export SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA=1
```

只覆盖 **fused 模式**（native LIM + CopySFA），不覆盖 `SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA=0` 的 legacy 模式（legacy 仅作负向/边界说明或不在本文范围内）。

### 0.2 NPU 上“HiSparse”的对应关系

通用 CUDA/HIP/XPU 的 `--enable-hisparse` / `--hisparse-config` 管线**未接入 NPU**（`hisparse_hook.py` 的 backend allow-list 仅覆盖 CUDA/ROCm/XPU；Ascend PD 传输拒绝 HiSparse device KV indices；NPU DSV4 KV pool assert 拒绝 `enable_hisparse`；NPU 没有移植 CUDA 的 JIT swap-in / LRU kernel）。NPU 上对应能力为 **Sparsity-driven KV Offload**，通过上述环境变量开启（不是 `--enable-hisparse` / `--hisparse-config`）。

可选控制项：

| 环境变量 | 说明 |
|---|---|
| `SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD=1` | 总开关（必须） |
| `SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA=1` | 打开 fused LIM + CopySFA 模式（必须） |
| `SGLANG_NPU_SPARSE_KV_CACHE_SIZE` | 每请求 resident KV token 数，默认 `max_query_width * top_k` |

### 0.3 模式角色行为（fused）

- **目标/单实例/PD decode**：启用 fused 卸载（index-only HBM 池 + 小规模 resident KV + host KV 池）。
- **draft worker**：自动回退完整 KV 池（`is_draft_worker=True` 时 `is_fused_sparse_kv_offload_enabled()` 返回 False），不启用 fused 卸载。
- **PD prefill 角色**：`disaggregation_mode == "prefill"` 时自动返回 False，保持完整 KV（用于向 decode 发布完整 KV 页），不出现 fused 分配日志。

---

## 1. 测试环境与前置条件

### 1.1 硬件与软件要求

| 模式 | 适用硬件 | KV 布局 | 关键算子依赖 |
|---|---|---|---|
| Fused BF16 | **A3**（需对应 `sgl-kernel-npu` wheel） | `--kv-cache-dtype bfloat16` | `npu::fused_lightning_indexer_manage`（17 tensor schema）、`npu::fused_scatter_copy_sparse_flash_attention_split`、`memfabric_hybrid` |
| Fused FP8 | **A5**（arch35） | `--kv-cache-dtype fp8_e4m3`（packed DSA KV record） | FP8 LIM (`fused_quant_lightning_indexer_manage_full_visible`)、`npu::fused_quant_scatter_copy_sparse_flash_attention_v2` 且 `a5_copy_sfa_capabilities()["resident_source_gather"] == 1`、`memfabric_hybrid` |

> 用例平台仅考虑 **A3（BF16）** 与 **A5（arch35，FP8）**，不覆盖 A2 及其他 NPU。

> 注意：CLI 参数 `--kv-cache-dtype` 的合法取值是 **`fp8_e4m3`**（对应 PyTorch dtype `torch.float8_e4m3fn`）；`fp8_e4m3fn` 不是 CLI 选项，传入会触发 `Unsupported kv_cache_dtype`。

公共限制（`config.py` / `fused_budget.py`）：

- 模型必须是 DSA 家族 MLA 模型（`is_deepseek_dsa`，例如 DeepSeek-V3.2、GLM-5.x），`--attention-backend ascend`，且 use MLA backend；
- **必须设置 `--max-running-requests`**；
- `PP=1`、DCP 关闭；PD decode 时 `attn_cp_size == 1`、`--disaggregation-transfer-backend` 仅支持 `ascend` / `mooncake`、`--disaggregation-decode-host-receive-threshold` 须为 `1`（<1 被拒绝）；
- 不支持 `index_init_tokens` / `index_local_tokens`、PD role switch；
- 投机解码仅支持 `EAGLE` / `NEXTN` 且 `--speculative-eagle-topk 1`；
- `context_len <= 2^21`；`MAX_QUERY_WIDTH = 14`；`MISS_CAPACITY = 32768`；
- FP8 额外约束：`top_k == 2048`、`context_len <= 262144`、`copy_sfa_query_heads` 归一化为 8/16/32/64/128（按 2 的幂）；
- BF16 额外约束：`copy_sfa_query_heads` 在 1..64 或等于 128；
- 非 packed KV 布局（packed int8 等）在开启 offload 时会被 `kv_cache_configurator.py` 拒绝（见 NEG 矩阵）。

### 1.2 建议测试模型

| 用途 | 模型路径常量 | 说明 |
|---|---|---|
| Fused BF16 单实例/PD | `DEEPSEEK_V3_2_EXP_W8A8_WEIGHTS_PATH`（`vllm-ascend/DeepSeek-V3.2-Exp-W8A8`） | DSA + MLA，`index_topk=2048`；现有 NPU CI 以 TP16 配置运行，可按实际机器调整 |
| Fused FP8（arch35） | 同上，或 `GLM_5_3_FLASH_W8A8_MODEL_PATH` | 需 `--kv-cache-dtype fp8_e4m3`；GLM-5.3-Flash 同属 DSA 家族 |
| 多节点 1P1D + Mooncake | `GLM_5_3_FLASH_W8A8_MODEL_PATH` | 参考 `test/registered/npu/basic_function/HiCache/mooncake/test_npu_glm_5_3_flash_w8a8_1p1d_16p_mooncake.py` |

### 1.3 启动前自检（手工/脚本）

```python
import torch, torch_npu

print("SoC:", torch.npu.get_device_name())

from sglang.kernels.ops.attention.npu_lim import (
    load_fused_lim_operator,
    load_fp8_lim_operator,
)
from sglang.kernels.ops.attention.npu_copy_sfa import (
    load_copy_sfa_operator,
    load_fp8_copy_sfa_operator,
)

# A3 BF16 fused 路径
load_fused_lim_operator()
load_copy_sfa_operator()

# A5 / arch35 FP8 fused 路径（A3 不可用属正常）
try:
    load_fp8_lim_operator()
    load_fp8_copy_sfa_operator()
except RuntimeError as e:
    print("FP8 LIM/CopySFA unavailable:", e)
```

检查项：

- `torch.ops.npu.fused_lightning_indexer_manage.default._schema` 有 17 个参数；
- `torch.ops.npu.fused_scatter_copy_sparse_flash_attention_split.default` 可解析；
- arch35 FP8 时 `a5_copy_sfa_capabilities()` 返回 `resident_source_gather=1`；
- `memfabric_hybrid` 可导入且 host 内存充足（fused `HostKVPool` 预留大规模 TP 共享 host 内存，按模型/上下文调整，建议预留 ≥100 GiB）。

### 1.4 公共启动参数模板

**Fused BF16（单实例）**

```bash
export SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD=1
export SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA=1
# 可选：export SGLANG_NPU_SPARSE_KV_CACHE_SIZE=8192

python3 -m sglang.launch_server \
  --model-path "$DEEPSEEK_V3_2_EXP_W8A8" \
  --trust-remote-code --attention-backend ascend \
  --quantization modelslim --kv-cache-dtype bfloat16 \
  --disable-radix-cache --disable-decode-cuda-graph --disable-prefill-cuda-graph \
  --tp-size 16 --pp-size 1 --page-size 128 \
  --max-running-requests 32 --mem-fraction-static 0.90 \
  --context-length 32768
```

**Fused FP8（A5 / arch35）**

```bash
export SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD=1
export SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA=1

# 其余启动参数同上，但：
#   --kv-cache-dtype fp8_e4m3
#   要求 top_k == 2048、context_len <= 262144、copy_sfa_query_heads 落在 8/16/32/64/128
#   （copy_sfa_query_heads = num_attention_heads // attn_tp_size 归一化到 2 的幂）
```

**PD 分离（仅 fused，decode 侧卸载）**

- prefill 与 decode 的 `--tp-size` 相同、`--pp-size 1`，两端均 `--attention-backend ascend`；
- prefill 端：`--disaggregation-mode prefill --disaggregation-transfer-backend ascend|mooncake`（不设置 fused 环境变量；即使设置，prefill 角色也自动保持完整 KV，不启用 fused）；
- decode 端：`--disaggregation-mode decode --disaggregation-transfer-backend ascend|mooncake`，设置两个 fused 环境变量，`--max-running-requests`，保持 `--disaggregation-decode-host-receive-threshold 1`，不设置 `--dcp-size` / `--attn-cp-size`；
- decode 侧默认关闭 radix cache。

---

## 2. 用例总览

| 用例编号 | 名称 | 平台 | 优先级 |
|---|---|---|---|
| NPU-HS-001 | Fused BF16 单实例冒烟 | A3 | P0 |
| NPU-HS-002 | Fused FP8 单实例冒烟 | A5 / arch35 | P0 |
| NPU-HS-003 | Fused 角色行为矩阵（单实例/decode/prefill/draft） | A3 | P1 |
| NPU-HS-101 | 序列长度 / top_k 边界与命中-未命中 | A3 BF16 | P0 |
| NPU-HS-102 | 长上下文与并发正确性 | A3 BF16 + A5 FP8 | P0 |
| NPU-HS-103 | 多请求并发与请求槽位复用 | A3 BF16 | P0 |
| NPU-HS-104 | 请求取消/断开后的恢复 | A3 BF16 | P1 |
| NPU-HS-105 | Chunked Prefill 正确性 | Fused BF16 & FP8 | P1 |
| NPU-HS-106 | Prefix / Radix Cache 交互 | A3 BF16 | P1 |
| NPU-HS-107 | 多 TP HostKVPool 共享与一致性 | A3 BF16，TP 4/8/16 | P1 |
| NPU-HS-201 | Graph 模式 replay 一致性 | Fused BF16（可选 FP8） | P0 |
| NPU-HS-202 | Fused + MTP（NEXTN/EAGLE） | A3 BF16 | P1 |
| NPU-HS-301 | 单机 1P1D PD 分离（BF16） | Fused BF16 / Ascend transfer | P0 |
| NPU-HS-302 | 单机/多机 1P1D PD 分离（FP8） | Fused FP8 / A5（arch35） | P0 |
| NPU-HS-303 | 多节点 1P1D + Mooncake（GLM-5.3-Flash） | Fused / 多节点 | P1 |
| NPU-HS-401 | HBM 容量/并发收益对比 | Fused vs 基线 | P1 |
| NPU-HS-402 | 性能基线（fused vs 基线） | Fused vs 基线 | P1 |
| NPU-HS-403 | 长稳 / 压测 | Fused BF16/FP8 | P2 |
| NPU-HS-NEG | 负向约束矩阵（含 `--enable-hisparse` 边界） | Fused | P1 |

---

## 3. 详细用例

### 3.1 冒烟与角色行为

#### NPU-HS-001 Fused BF16 单实例冒烟（P0）

- **目标**：确认两个环境变量同时开启时，fused LIM + CopySFA 在 A3 BF16 路径可正常启动并服务。
- **配置**：按 1.4“Fused BF16”；`--disable-decode-cuda-graph --disable-prefill-cuda-graph`；`--max-running-requests 8`。
- **步骤**：
  1. 启动服务并等待 `/health` 返回 200；
  2. 检查启动日志包含：
     - `Fused sparse KV pool allocated (per attention DP rank):`（日志含 `bs=`、`resident_bs=`、`C=`、`context_len=`、`resident_kv_bytes=`、`index_k_hbm=` 等字段）；
     - `Sparsity-driven KV offload is enabled with manager`；
  3. 发送 3 条请求：短 prompt（约 128 token）、中等 prompt（约 4k token，跨越 `top_k=2048` 边界）、长 prompt（约 16k token），输出 `max_new_tokens=64`，贪婪解码 `temperature=0`；
  4. 与关闭 offload 的基线服务（同模型、同并行、同 KV dtype）对比输出。
- **判定标准**：启动无异常；日志中出现 fused 分配与 offload 启用日志；请求均 HTTP 200 且输出合理；最优判据为贪婪输出与基线一致；若因调度/数值差异无法完全一致，则固定 batch/请求顺序后逐 token 对齐，或使用准确率筛选集校验（不低于基线）。
- **覆盖路径**：LIM 选择、CopySFA decode、fused prefill gather、HostKVPool 分配与 publish。

#### NPU-HS-002 Fused FP8 单实例冒烟（A5 / arch35，P0）

- **目标**：验证 arch35 packed FP8 KV 记录 + FP8 LIM / CopySFA 完整链路。
- **配置**：按 1.4“Fused FP8”；`--kv-cache-dtype fp8_e4m3`；`top_k=2048`；`context_len <= 262144`；query heads 经 TP 切分并归一化到 8/16/32/64/128（如 128 heads / TP16 = 8）。
- **步骤**：
  1. 自检确认 `load_fp8_lim_operator` 与 `load_fp8_copy_sfa_operator` 成功；
  2. 启动服务，检查 `Fused sparse KV pool allocated` 与 offload 启用日志；
  3. 发送短/中/长（≥16k）请求，贪婪输出与“关闭 offload 的 FP8 基线”或 BF16 参考输出对比；
  4. 连续多轮请求，覆盖 `pack_dsa_quant_kv_cache`、`get_packed_prefill_kv`、FP8 CopySFA 与 resident 刷新。
- **判定标准**：服务启动成功、无 FP8 layout 校验错误；请求成功；输出质量与基线一致（或准确率筛选集差异在约定容差内）；启动日志中 `resident_kv_bytes` / `C` / `indexer_k_physical_tokens` 符合预期。
- **覆盖路径**：`FP8SparseKVCacheManager`、`FP8DecodeAdapter`、`forward_fp8_prefill_attention`、`fused_quant_scatter_copy_sparse_flash_attention_v2`。

#### NPU-HS-003 Fused 角色行为矩阵（P1）

- **目标**：验证在两个环境变量同时开启时，不同角色是否正确启用/豁免 fused 卸载。
- **矩阵与预期（所有列均使用 `SPARSE_KV_OFFLOAD=1` + `FUSED_LIM_COPYSFA=1`）**：

| 角色/模式 | 预期行为 | 观测点 |
|---|---|---|
| 单实例 / decode（非 prefill） | 启用 fused | 日志出现 `Fused sparse KV pool allocated` 与 offload 启用日志 |
| PD prefill | 保持完整 KV，不启用 fused | 不出现 `Fused sparse KV pool allocated`，prefill 可正常发布 KV 给 decode |
| draft worker（如 NEXTN/EAGLE draft） | 保持完整 KV，不启用 fused | draft 进程不出现 `Fused sparse KV pool allocated`；仅 target 启用 |

- **判定标准**：各角色日志与行为符合上表；目标/单实例/decode 正常服务，prefill 与 draft 不误启用 fused。
- **备注**：不覆盖 `FUSED_LIM_COPYSFA=0`（legacy）配置，legacy 不在本文范围。

### 3.2 正确性与生命周期

#### NPU-HS-101 序列长度 / top_k 边界与命中-未命中（P0）

- **目标**：覆盖 fused LIM + CopySFA 在短序列快速路径与超 top_k/resident 容量的 miss/refill 路径。
- **配置**：Fused BF16；`SGLANG_NPU_SPARSE_KV_CACHE_SIZE=2048` 或 `4096` 强制小 resident 容量；FP8 arch35 可复跑一组。
- **步骤**：
  1. 构造 prompt+输出总长度分别落在：`< top_k`、`= top_k`、`top_k + 1`、`2*top_k`、`4*top_k`（top_k=2048 → 约 1k / 2048 / 2049 / 4096 / 8192 token）；
  2. 贪婪生成 `max_new_tokens=64~256`，逐条记录输出；
  3. 与关闭 offload 的基线对比；确认短序列命中快速路径、长序列触发 host→device miss 路径（结合 `C`、`short_resident_end` 语义与日志/调试断言）；
  4. BF16 与 FP8（同硬件平台）在可行时互相校验一致性趋势。
- **判定标准**：全部请求 HTTP 200；输出与基线一致或容差内；边界长度无越界、崩溃、超时；resident 容量不足时 miss/refill 后输出仍正确。

#### NPU-HS-102 长上下文与并发正确性（P0）

- **目标**：验证长序列下 host 全量 KV 与 resident cache 的 miss/refill 正确性，以及 prefill gather（BF16 `FusedPrefillPlan` / FP8 `FP8PrefillPlan`）路径。
- **配置**：Fused BF16 与 Fused FP8 各一组；`--context-length 32768` 或 65536；`--chunked-prefill-size 8192`；并发 8/16，输入 16k~32k、输出 512~1024。
- **步骤**：
  1. 启动服务，记录 `Fused sparse KV pool allocated` 的 `C`、`context_len`、`bs`、`resident_bs`、`full_context_bytes_per_request`；
  2. 并发发送长请求，部分使用“大海捞针/固定知识问答”模板；
  3. 与关闭 offload 的基线（同硬件可容纳时）对比输出或关键信息召回；
  4. 检查请求期间 NPU HBM 峰值不超限、无 OOM/ACL 错误日志。
- **判定标准**：请求全部成功；长文关键信息召回或输出与基线一致；无 OOM、无挂死；`resident_kv_bytes`/`index_k_hbm` 与预算日志合理。

#### NPU-HS-103 多请求并发与请求槽位复用（P0）

- **目标**：验证 `ResidentKVPool` 的请求→resident 行映射、`reset_rows`、`request_to_resident` 分配/回收，防止跨请求 KV 污染。
- **配置**：Fused BF16；`--max-running-requests 8/16`，并发达到上限；可配 `--disable-radix-cache` 避免前缀复用干扰。
- **步骤**：
  1. 连续 5 波请求（wave 之间等待全部完成并释放），每波并发=input 上限，混合短/长 prompt；
  2. 每条 prompt 携带唯一编号/独有事实，校验回答只包含本请求信息（防串扰）；
  3. 期间穿插一个失败/取消请求，随后立即发新请求复用其槽位；
  4. 记录每波结束后的进程存活、NPU 显存与 host RSS。
- **判定标准**：所有请求成功且无跨请求信息污染；新请求可复用槽位；无 `PD decode admitted more requests than resident KV rows` 或 slot 泄漏报错；进程稳定。

#### NPU-HS-104 请求取消/断开后的恢复（P1）

- **目标**：验证请求中途 cancel/断连、以及 prefill 阶段 abort 后，服务健康、residency/slot 状态可被下一个请求安全复用。
- **配置**：Fused BF16；`--max-running-requests 8`；开启请求日志便于对账。
- **步骤**：
  1. 发起 2~4 个长输出请求，在 prefill 完成后或 decode 若干 token 后调用 abort/关闭 HTTP 连接；
  2. 立即发起新的正常请求（不同 prompt）；
  3. 重复 10 轮；
  4. 检查 `/health`、日志异常堆栈与 unreleased slot 报错。
- **判定标准**：被取消请求不导致 decode 进程崩溃/挂死；后续请求输出正确；无内存持续增长或 slot 永久占用。

#### NPU-HS-105 Chunked Prefill 正确性（P1）

- **目标**：验证 chunked prefill 下 fused 的 prefill 计划与 gather 路径：
  - BF16：`prepare_prefill_gather_rows` + `prefill_plan` + `FusedPrefillPlan` + `current_mapping`；
  - FP8：`make_fp8_prefill_plan` + `get_packed_prefill_kv` + `prefill_packed` 工作区。
- **配置**：Fused BF16 与 Fused FP8 各一组；`--chunked-prefill-size 4096`（或更小以触发多 chunk），输入 12k~16k；对比 `--chunked-prefill-size -1`（关闭 chunk）的基线。
- **步骤**：
  1. 启动两套服务（chunked vs 非 chunked，其余一致）；
  2. 发送相同长 prompt 的贪婪生成；
  3. 检查输出一致、日志无 `prefill gather`/`prefill_plan`/`FP8` 布局错误或断言失败；
  4. 同一 batch 混合短/长 prompt 再跑一轮。
- **判定标准**：输出与非 chunked 基线一致；无布局错误或断言失败；chunked 下每层 KV 均正确写入 host / packed workspace。

#### NPU-HS-106 Prefix / Radix Cache 交互（P1）

- **目标**：验证非 PD 单实例开启 radix cache 时，前缀复用与 `last_prefix` / `short_resident_end` 逻辑的正确性；若产品要求必须关闭，则改为启动期负向校验。
- **配置**：Fused BF16，单实例，默认 radix cache（不传 `--disable-radix-cache`）；`--max-running-requests 8`。
- **步骤**：
  1. 发送长 prompt（≥8k）并记录输出；
  2. 紧接着发送同前缀 + 不同后缀的请求，触发前缀匹配；
  3. 再发送完全不同的 prompt 并确认槽位复用；
  4. 与关闭 radix 的基线输出对比。
- **判定标准**：前缀命中时输出正确、无陈旧 KV 污染；缓存统计中命中数增加；进程稳定。

#### NPU-HS-107 多 TP HostKVPool 共享与一致性（P1）

- **目标**：验证 TP > 1 时 `HostKVPool` 通过 `memfabric_hybrid` SHARED 场景跨 rank 共享 host 内存、`publish()` 序关系正确。
- **配置**：Fused BF16，TP=4 / 8 / 16 各一组（至少覆盖 TP=4 与 TP=8）；非 DP 配置；显存与 `--max-running-requests` 匹配。
- **步骤**：
  1. 各组 TP 下启动服务，检查 `Fused sparse KV pool allocated` 日志（`indexer_k_physical_tokens`、`resident_kv_bytes` 等）；
  2. 发送多 prompt/多轮 decode 请求，对比不同 TP 下输出（应等价或容差内）与基线；
  3. 检查多 rank 日志无 `Sparse KV MF initialization failed`、broadcast/barrier 超时、host pool 地址不一致。
- **判定标准**：TP=4/8/16 均可启动并正确输出；各 rank host pool 共享无异常；无跨 rank 竞争导致的输出差异。

### 3.3 Graph 与投机解码

#### NPU-HS-201 Graph 模式 replay 一致性（P0）

- **目标**：验证 decode/prefill graph（NPU Graph）捕获与 replay 下的正确性，覆盖 LIM 选择、CopySFA、resident 更新、HostKVPool `publish()` 的设备 collective 序关系。
- **配置**：Fused BF16（可选 Fused FP8）；**不传** `--disable-decode-cuda-graph --disable-prefill-cuda-graph`；`max_running_requests` 设为 8/16 覆盖常见 graph batch bucket（如 1、2、4、8）。
- **步骤**：
  1. 启动服务确认 graph capture 成功（无 capture 报错）；
  2. 以并发达 1、2、4、8 各发送多轮请求，使不同 graph 桶被 replay；
  3. 对比 eager 模式（`--disable-decode-cuda-graph`）同请求输出；
  4. 观察日志无 graph replay 死锁/超时、ACL 错误。
- **判定标准**：所有并发 bucket 输出与 eager 基线一致；无 hang/超时；多次 replay 后 resident/slot 状态仍正确（与 HS-101/103 交叉验证）。

#### NPU-HS-202 Fused + MTP（NEXTN/EAGLE，P1）

- **目标**：验证允许的 EAGLE/NEXTN（`--speculative-eagle-topk 1`）在 fused 模式下的链式 verify 与 draft worker 豁免。
- **配置**：
  - 目标模型 DSA，两个 fused 环境变量开启；
  - `--speculative-algorithm NEXTN`（或 `EAGLE`），`--speculative-eagle-topk 1`，`--speculative-num-steps 4 --speculative-num-draft-tokens 5`；
  - draft 进程保持完整 KV（不出现 `Fused sparse KV pool allocated`）。
- **步骤**：
  1. 启动服务，确认 draft 进程正常初始化；
  2. 发送短/中/长 prompt（含输出 ≥256 token），对比非投机基线输出与接受率合理性；
  3. 检查无 `sparse_kv_lim_plan` 相关异常，理想情况下 verify 宽度（`query_width`）在 2~5 内正常；
  4. 用负向配置验证 `--speculative-eagle-topk 2` 被拒绝（见 NEG-10）。
- **判定标准**：MTP 服务可启动、请求成功；输出与基线一致或准确率满足阈值；draft 保持完整 KV、target 使用 fused；无 resident 行越界。

### 3.4 PD 分离

#### NPU-HS-301 单机 1P1D PD 分离（Fused BF16，ascend transfer，P0）

- **目标**：验证 fused decode 的 PD 路径：prefill 完整 KV → Ascend/Mooncake transfer → decode host pool（`pd_host_pool`）→ decode fused LIM/CopySFA。
- **拓扑**：4 NPU / 8 NPU 单机；prefill 与 decode 各占一半 NPU（例如 4 卡：P=TP2，D=TP2，用 `--base-gpu-id` 区分），相同 `--tp-size`、`--pp-size 1`。
- **配置**：
  - prefill：`--disaggregation-mode prefill --disaggregation-transfer-backend ascend --attention-backend ascend --quantization modelslim --kv-cache-dtype bfloat16 --max-running-requests ...`（不启用 fused；即使设置两个 env，prefill 角色也自动保持完整 KV）；
  - decode：`--disaggregation-mode decode --disaggregation-transfer-backend ascend --base-gpu-id 2 ...`；导出两个 fused 环境变量；设置 `--max-running-requests`；保持 `--disaggregation-decode-host-receive-threshold 1`；不设置 `--dcp-size`，`attn_cp_size` 默认 1；
  - 可参考 `test/registered/npu/basic_function/pd_disaggregation/test_npu_pd_disaggregation.py`（`PDDisaggregationServerBase` + `popen_launch_pd_server`/`popen_launch_server`）。
- **步骤**：
  1. 启动 prefill/decode 与 router；
  2. 等待两侧 `/health` 200；
  3. **首个 prebuilt batch 回归**：先发送 1 条最小短请求，等待 prefill KV 交付并进入 decode 的 prebuilt batch，确认 decode 进程存活、请求成功返回（覆盖 `Scheduler` 属性重构导致的 `decode.py:4385` 崩溃：`AttributeError: 'Scheduler' object has no attribute 'enable_overlap'`）；
  4. 发送多条不同长度 prompt（含 16k~32k 长 prompt），校验输出内容；
  5. 检查日志：decode 出现 `Fused sparse KV pool allocated` 与 offload 启用；prefill 不出现 fused 分配；
  6. 与单实例基线输出对比。
- **判定标准**：PD 请求成功返回且输出正确；decode 进程在首轮 prebuilt batch 后不崩溃，decode 日志不出现 `AttributeError: 'Scheduler' object has no attribute 'enable_overlap'`；decode host pool 收到 prefill KV 并正确参与 attention；无超时/重连失败；不出现 `Ascend PD transfer does not support HiSparse destination device KV indices`（本特性走 NPU host pool 而非 `--enable-hisparse`）。

#### NPU-HS-302 1P1D PD 分离（Fused FP8 / A5，P0）

- **目标**：验证 arch35 FP8 packed KV 在 PD 下的拆包/重打包与 `FP8SparseKVCacheManager` 路径。
- **拓扑**：A5（arch35）机器，4/8/16 NPU 单机或 1P1D 多机；prefill/decode 同 TP、PP=1。
- **配置**：同 301，但 `--kv-cache-dtype fp8_e4m3`；传输后端 `ascend` 或 `mooncake`（按集群能力）；decode 启用两个 fused env；确认 `validate_fused_fp8_kv_layout` 通过。
- **步骤**：
  1. 按 301 启动并发送短/长请求；
  2. 验证 `FP8PrefillPlan` / `prefill_packed` 工作区无布局错误；
  3. 与 FP8 基线（无 offload）输出或 BF16 参考的精度筛选集对比。
- **判定标准**：FP8 PD 请求成功、输出质量符合阈值；首个 prebuilt batch 交付后 decode 进程存活，日志不出现 `AttributeError: 'Scheduler' object has no attribute 'enable_overlap'`；启动日志 `resident_kv_bytes` / `C` 等一致；无 ACL/TBE 算子报错或 layout 校验失败。

#### NPU-HS-303 多节点 1P1D + Mooncake（GLM-5.3-Flash，P1/nightly）

- **目标**：验证大模型多节点 PD + Mooncake/MF 与 fused sparse KV offload 的联动。
- **拓扑**：参考 `test/registered/npu/basic_function/HiCache/mooncake/test_npu_glm_5_3_flash_w8a8_1p1d_16p_mooncake.py`：
  `NPU_TEST_RESOURCE_INFO = {"prefill_decode_deployment": "separation", "prefill_size": 1, "decode_size": 1, "router_size": 1}`，16 NPU/侧 + router 节点，由 `run_npu_e2e_test.py` 调度。
- **关键 env**：`MC_USE_TENT=1`、`MF_PROTOCOL=device_sdma`、`MF_TRANSFER_TIMEOUT=10000`、`ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true`，以及该用例现有 HCCL/common env（`HCCL_IF_BASE_PORT` 等）。
- **配置**：模型 `GLM_5_3_FLASH_W8A8_MODEL_PATH`；prefill/decode 设置 `--disaggregation-transfer-backend mooncake`、decode 启用两个 fused env、prefill 自动保持完整 KV；`--kv-cache-dtype` 按模型/平台支持（arch35 FP8 或 BF16，与基线 PD 部署保持一致）；TP=16、PP=1、attn_cp=1、DCP 关闭。
- **步骤**：
  1. 发起 128k 输入、1k 输出长请求（可配合 `benchmark.server_traffic` / `run_bench_server_traffic`），并发 8~16；
  2. 检查请求成功、无超时/重连失败；记录 TTFT/TPOT/吞吐与基线 PD（无 offload）对比；
  3. 检查 decode 日志出现 fused 分配、prefill 无 fused 分配；确认 MF/Mooncake 初始化无错误。
- **判定标准**：请求全部成功、输出质量达标（长上下文关键信息/精度筛选）；首个 prebuilt batch 交付后 decode 进程存活且日志不出现 `AttributeError: 'Scheduler' object has no attribute 'enable_overlap'`；性能不低于基线约定阈值（见 402）；无 MF/Mooncake 传输错误与 OOM。
- **备注**：同目录现有 Mooncake 用例标注 `disabled="mooncake testcase"`，落地时按集群与 CI 状态决定启用级别；该用例成本高，仅放 nightly。

### 3.5 容量、性能与稳定性

#### NPU-HS-401 HBM 容量 / 并发收益对比（P1）

- **目标**：验证 fused 卸载确实把主 KV 从 HBM 挪到 host（HBM 只保留 indexer K + resident KV），使同 HBM 预算下可支持更高并发/更长上下文。
- **配置**：固定模型、TP、`--mem-fraction-static`、`--context-length 32768`；两组：baseline（不设 offload env）与 fused（两个 env=1）；arch35 额外加 FP8 组。
- **步骤**：
  1. 记录启动日志：fused 的 `Fused sparse KV pool allocated`（`available_hbm_bytes`、`planned_hbm_bytes`、`resident_kv_bytes`、`index_k_hbm`、`bs`、`resident_bs`、`C`、`full_context_bytes_per_request`）；baseline 记录 KV pool 规模与 `max_total_num_tokens`；
  2. 固定 `--max-running-requests`，逐步提高并发（1→8→16→32→64）发送长请求，直到接近容量上限；
  3. 对比两组可稳定服务的最大并发/支持上下文与 HBM 峰值。
- **判定标准**：fused 可稳定达到的并发或上下文容量 ≥ baseline；无 OOM；`resident_kv_bytes`、`index_k_hbm` 与预算公式一致（index K 在 HBM、主 KV 在 host）。记录实测数据作为回归基线。

#### NPU-HS-402 性能基线（P1）

- **目标**：量化 fused 的代价并建立性能回归基线。
- **配置**：同 401 两组配置（baseline vs fused；arch35 增加 FP8 组）；请求分布建议 input 4k/output 1k 与 input 32k/output 1k（可复用 `benchmark.server_traffic` 或 `python -m sglang.benchmark.serving`）；并发 1/8/32；固定 seed/greedy。
- **步骤**：
  1. 每组跑 3 次取中位数，记录 TTFT、TPOT、decode throughput、request throughput、NPU HBM 峰值；
  2. 计算 fused 相对 baseline 的比值；
  3. 检查结果中错误请求数为 0。
- **判定标准**：错误率 0；性能数据完整记录；相对 baseline 的容忍阈值由评审按平台设定并写入 CI 断言（先以记录值建基线，再固定阈值）。

#### NPU-HS-403 长稳 / 压测（P2）

- **目标**：发现 resident/slot 泄漏、event 死锁、host 内存增长、MF 共享内存失效等问题。
- **配置**：Fused BF16（或 FP8）单实例；`--max-running-requests 16/32`；并发 8~16；持续 30~60 分钟；混合输入/输出长度，周期性 abort。
- **步骤**：
  1. 后台循环发请求，每 N 秒采样 `/health`、NPU 显存（`npu-smi`）、进程 RSS、错误日志；
  2. 周期性注入取消请求和突发并发；
  3. 结束后发送一组标准请求校验输出仍正确。
- **判定标准**：全程无进程退出、无 ACL/HCCL 超时或 hang；HBM/RSS 无持续单向增长；标准请求输出与初始一致。
- **备注**：作为 nightly/专项稳定性用例，不进入 PR 额外集。

---

## 4. 负向与边界用例矩阵（NPU-HS-NEG）

> 以下校验服务均在 **两个 fused 环境变量=1** 的条件下执行（除特意构造的边界项）。

| 编号 | 触发配置 | 预期结果/错误信息 |
|---|---|---|
| NEG-01 | 开启 `SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD=1` 但未设置 `--max-running-requests` | 启动失败：`SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD requires max_running_requests to be set ...` |
| NEG-02 | 非 DSA 模型 / 非 ascend attention backend / 非 MLA | 启动失败：`SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD requires an NPU DSA-family MLA model ... using the Ascend MLA attention backend.` |
| NEG-03 | fused + packed KV 使用非 `fp8_e4m3`（如 A3 的 int8 packed KV），或 arch35 使用不支持的 dtype | 启动失败：packed quantized record 仅支持 `arch35 fp8_e4m3 KV record with fused LIM/Copy-SFA`；或 `resolve_npu_kv_capability` 报该 SoC 不支持该 dtype |
| NEG-04 | fused + `PP>1` 或启用 DCP | `Native LIM integration currently requires PP=1 and DCP disabled.` |
| NEG-05 | fused + 模型配置含 `index_init_tokens` / `index_local_tokens` | `Fused sparse KV offload does not support index_init_tokens or index_local_tokens.` |
| NEG-06 | fused + `--enable-pd-role-switch` | `Fused sparse KV offload does not support PD role switching.` |
| NEG-07 | fused decode PD + `--attn-cp-size > 1` | `PD split KV requires context parallelism disabled.` |
| NEG-08 | fused decode PD + 非法 transfer backend（如 `fake`、`nixl` 在 NPU 场景） | `PD split KV requires the Ascend or Mooncake transfer backend.` |
| NEG-09 | fused decode PD + `--disaggregation-decode-host-receive-threshold < 1` | `PD split KV requires host receive threshold 1.` |
| NEG-10 | fused + `--speculative-algorithm` 非 EAGLE/NEXTN，或 `--speculative-eagle-topk != 1` | `Sparse KV MTP requires EAGLE/NEXTN with --speculative-eagle-topk 1.` |
| NEG-11 | arch35 FP8 非法几何：`top_k != 2048` / `context_len > 262144` / `copy_sfa_query_heads` 不在 8/16/32/64/128 | `Invalid FP8 KV geometry on arch35.` 或 `Invalid native LIM query geometry.` |
| NEG-12 | BF16 非法 query 几何：`copy_sfa_query_heads` 不在 1..64 且不等于 128（如 129） | `Invalid native LIM query geometry.` |
| NEG-13 | `--enable-hisparse` 用于 NPU DSA 模型（现状确认） | 当前 `validate_hisparse` 未对 NPU 做显式拒绝，NPU MLA pool 也不构建 HiSparse 池；验收标准：**不允许静默成功并产生错误结果**。若出现静默忽略或非预期崩溃，记录缺陷并建议在参数校验增加 NPU 拒绝提示；NPU 应改用本文的 fused 稀疏 KV 卸载开关 |
| NEG-14 | Ascend PD 传输收到 HiSparse destination device KV indices | `NotImplementedError: Ascend PD transfer does not support HiSparse destination device KV indices`（`disaggregation/ascend/conn.py`） |
| NEG-15 | NPU DSV4 启用 `--enable-hisparse` | 启动/构建池阶段触发 `AssertionError: enable_hisparse is not supported on the NPU DSV4 KV pool ...` |
| NEG-16 | `sgl-kernel-npu` wheel 缺少 LIM 算子或参数不是 17-tensor schema | 启动阶段 `RuntimeError: LIM requires an sgl-kernel-npu A2/A3 build containing npu::fused_lightning_indexer_manage ...` / `LIM requires the 17-tensor causal TopK schema ...`（引号内为 wheel loader 原始报错文案，实际测试硬件仍仅覆盖 A3/A5） |
| NEG-17 | `sgl-kernel-npu` wheel 缺少 CopySFA 或 arch35 FP8 capability 不满足 | `RuntimeError: Copy-SFA requires an sgl-kernel-npu A3 wheel containing npu::fused_scatter_copy_sparse_flash_attention_split` / `FP8 KV offload on arch35 requires the paired native-LIM source-gather CopySFA wheel.` |

> NEG-01~12 均发生在服务启动/池构建阶段，可直接用 `popen_launch_server` 异常输出断言；NEG-13 为跨平台边界确认，不要求把“成功启动”当作通过，但应保证不出现错误结果。

---

## 5. 覆盖矩阵（Fused 代码路径 → 用例）

| 代码路径/模块 | 覆盖用例 |
|---|---|
| `config.py` fused 模式判定与参数校验 | HS-001~003、NEG-01~12 |
| `memory_pool_npu.py` index-only HBM 池、`k_buffer/v_buffer=None`、indexer K 分配 | HS-001/002、HS-401 |
| `pool_configurator.py` / `fused_budget.py` 预算、HBM 扣减与 sizing 日志 | HS-001/002、HS-401 |
| `fused_lim.py` + `dsa_npu_indexer.py`：LIM 选择与 `sparse_kv_lim_plan` | HS-001/002、HS-101、HS-107、HS-201、HS-202 |
| `fused_manager.py`：CopySFA、resident pool、`prepare_offload_rows` | HS-001/002、HS-101/103/107、HS-201 |
| `fused_attention.py` / `prefill_kv_plan.py`：decode/prefill 分支 | HS-001/002、HS-105、HS-201 |
| `host_pool.py`：MF SHARED、2MiB 对齐、`publish`、`copy_rows` | HS-001/002、HS-107、HS-301/303 |
| `resident_pool.py`：行复用、`request_to_resident`、`reset_rows` | HS-103、HS-104、HS-107 |
| `fp8_kv_manager.py`、`fp8_prefill_attention.py`、`pack_dsa_quant_kv_cache` | HS-002、HS-105、HS-302、HS-303 |
| PD 集成：`pd_host_pool`、decode host receive、Ascend/Mooncake transfer | HS-301~303、NEG-08/09/14/15 |
| MTP / 投机及 draft 豁免 | HS-003、HS-202 |
| 容量/性能/长稳 | HS-401~403 |

---

## 6. 现有自动化覆盖与缺口

### 已有测试（可复用/回归）

- CPU 契约/单测：`test/registered/unit/npu/sparsity_driven_kv_offload/`（config、budget/pool_configurator、LIM state、FP8 publication reuse、fused prefill plan、attention/manager/host callback mock 等）及 `test/registered/unit/npu/test_sparsity_driven_kv_offload_config.py`；
- NPU 设备级自动化（已进 CI）：A3 BF16 见 [fused_sparse_kv_device_test_cases.md](fused_sparse_kv_device_test_cases.md)；**A5 FP8 专项见 [hisparse_a5_test_cases.md](hisparse_a5_test_cases.md)**（`test_npu_fp8_kernel_device.py`、`test_npu_fp8_manager_device.py`、`test_npu_prefill_plan_fp8_a5.py`、`test_npu_host_pool_mf_nightly.py`，注册于 `nightly-acc-test-4-npu-a5`）；
- NPU 手工集成测试：`test/manual/npu/test_lim_short_dynamic.py`、`test_lim_mtp_manager.py`、`test_sparse_kv_req_alloc.py`、`test_sparse_kv_row_metadata.py`、`test/manual/kernels/test_npu_sparse_kv.py`。

### 缺口

- 当前 `test/registered/npu/` 下**没有**任何 E2E 用例设置 `SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD=1` 且 `SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA=1`（A5 设备级用例已补齐，但仍需 E2E）；
- 缺少 fused 单实例冒烟、正确性边界、PD 分离、graph replay、MTP、长稳与性能对比的自动化 E2E 用例；A5 专项 E2E（HS-002/102/302/303/401/402/403）缺口与优先级见 [hisparse_a5_test_cases.md](hisparse_a5_test_cases.md)。

---

## 7. 落地与 CI 注册建议

1. **新增目录与文件**（建议）：
   - `test/registered/npu/basic_function/sparse_kv_offload/test_npu_fused_sparse_kv_offload_e2e.py`（HS-001~003、101/103/107/201 等轻量单实例）；
   - `test/registered/npu/basic_function/sparse_kv_offload/test_npu_fused_sparse_kv_offload_pd.py`（HS-301/302，单机 PD）；
   - 多节点 Mooncake：参考 `test/registered/npu/basic_function/HiCache/mooncake/` 或单独放同目录多节点用例，使用 `NPU_TEST_RESOURCE_INFO` + `run_npu_e2e_test.py`。
2. **测试骨架**：继承 `CustomTestCase`，服务启动用 `popen_launch_server` / `popen_launch_pd_server`；`tearDownClass` 使用 `terminate_and_kill_process_tree(cls.process)`（不要裸 `kill_process_tree`）；`setUpClass` 失败时清理已分配资源。
3. **CI 注册建议**：
   - 单机轻量 smoke（4 卡 1P1D/单实例）可注册 `register_npu_ci(est_time=..., suite="extra-b-test-4-npu-a3")`，并视成本加 `nightly-test-4-npu-a3`；
   - 大模型 16 卡/多节点用例注册 nightly（如 `"nightly-test-16-npu-a3"`，arch35 可用现有 A5 nightly 套件，如 `"nightly-acc-test-4-npu-a5"`）；
   - 每个文件只注册需要的套件，不要把重型 16P 用例放入 per-commit。
4. **稳定性判定**：断言失败输出需附带服务 stdout/stderr 日志片段和启动预算日志（`Fused sparse KV pool allocated`），便于区分是配置拒绝、算子缺失还是运行期计算错误。
5. **验收优先级**：先落地 HS-001/002（BF16 与 FP8 冒烟）+ HS-101/103（正确性/复用）+ NEG-01~12（启动校验），再扩展 PD、graph、FP8 与性能/长稳。

---

## 8. 关键代码索引

| 模块 | 位置 |
|---|---|
| NPU offload 配置与校验 | `python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/config.py` |
| 预算/持久化 buffer | `python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/fused_budget.py` |
| Fused LIM / CopySFA / manager | `python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/fused_lim.py`、`fused_manager.py`、`fused_attention.py` |
| Fused FP8 | `python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/fp8_kv_manager.py`、`fp8_prefill_attention.py` |
| Host/Resident 池 | `host_pool.py`、`resident_pool.py` |
| Prefill 计划 | `prefill_kv_plan.py` |
| Ascend 后端接入 | `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py` |
| 算子适配 | `python/sglang/kernels/ops/attention/npu_lim.py`、`npu_copy_sfa.py` |
| 池构建与预算扣减 | `python/sglang/srt/mem_cache/kv_cache_configurator.py`、`python/sglang/srt/model_executor/pool_configurator.py`、`python/sglang/srt/hardware_backend/npu/memory_pool_npu.py` |
| PD 集成 | `python/sglang/srt/model_executor/model_runner.py`（`get_or_create_fused_sparse_kv_manager`）、`python/sglang/srt/hardware_backend/npu/memory_pool_npu.py`（`pd_host_pool`） |
| 不支持的通用 HiSparse 边界 | `python/sglang/srt/arg_groups/hisparse_hook.py`、`python/sglang/srt/disaggregation/ascend/conn.py`、`python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py` |
