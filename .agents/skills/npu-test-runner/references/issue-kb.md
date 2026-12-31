# NPU 测试问题沉淀库

执行中确认过的问题与解决办法。执行新用例前先查索引，命中已知问题直接引用，不重复排查。

每条记录四段：现象 / 根因 / 解决办法 / 涉及代码位置。分区四类：产品问题、测试代码问题、环境问题、资料问题；已修复的另打"已修复"标签。

## 分类索引

| 问题 | 类型 | 一句话现象 | 关联用例 |
|---|---|---|---|
| Ascend decode 输出随并发批处理状态变化 | 产品问题 | 同一服务、同一请求，并发与单独发送输出不同；DCP 对比 logprob 超容差 | 结果等价、DP attention、Kimi-K3.1 |
| 单进程 DCP 与 HiCache 外部存储同开被拒绝 | 产品问题 | 服务启动抛 NotImplementedError 或 ValueError | HiCache（Mooncake） |
| Triton row_logsumexp 在 Ascend 编译失败 | 产品问题 | 带 logprob 的请求使服务崩溃 | 回收后重算 |
| MLA KV 池槽位 0 是保留槽位 | 测试代码问题（已修复） | 写 loc=0 后读回不是写入的值 | KV CPU 拷贝 |
| 投机解码配置缺 --speculative-eagle-topk 1 | 测试代码问题（已修复） | 服务启动抛 TypeError | 投机解码 |
| HCCL socket 端口 16666 冲突 | 环境问题 | 服务启动报 EI0020 | 所有多进程服务用例 |
| 镜像缺主仓 PR 修复导致模型无法启动 | 环境问题 | 特定模型在镜像里启动失败 | Kimi-K3.1 等 |

## 产品问题（产品代码 bug 或平台限制，需开发修复）

### Ascend decode 输出随并发批处理状态变化

- **现象**：同一服务、同一请求，并发发送与逐个单独发送的输出不同；logprob 差最大 1.75，文本可不同。结果等价用例（`dcp_size=1` 对 `dcp_size=2`）、DP attention 用例、Kimi-K3.1 用例均表现为 DCP 对比 logprob 超容差（0.001）失败。
- **根因**：Ascend 后端 decode 注意力路径输出随批内请求组合变化（非确定性）。已用 `dcp_size=1`（完全关闭 DCP）验证：8 条请求并发对单独发送即 5/8 条文本不同，证明与 DCP 无关，DCP 只是改变批内组合从而暴露差异。
- **解决办法**：产品需在 NPU 上实现批处理无关（batch-invariant）的 decode 计算。`--enable-deterministic-inference` 在镜像中因缺 batch_invariant_ops 算子注册无法启用；上游 PR #59563（dsa deterministic）只覆盖 CUDA/ROCm。测试侧无解。
- **涉及代码位置**：decode 注意力路径（Ascend backend）；上游参考 #59563。

### 单进程同时开启 dcp_size>1 与 HiCache 外部存储被产品拒绝

- **现象**：DCP 与 HiCache（Mooncake 外部存储）同开时启动被拒绝。
- **根因**：Kimi-K3 结构在 `cache_controller.py` L752 抛 NotImplementedError（attach_storage_backend）；GLM-5.3（dsa）结构在 `deepseek_v2.py` L135-136 报 "DSA DCP supports HiCache only on ROCm"。单进程 DCP 与 HiCache 同开在 Ascend 上不支持。
- **解决办法**：无测试侧解法，属平台不支持场景；用例记为"平台不支持"，不重试。
- **涉及代码位置**：`python/sglang/srt/mem_cache/radix_cache_controller.py` L752；`python/sglang/srt/models/deepseek_v2.py` L135-136。

### Triton row_logsumexp 在 Ascend 编译失败

- **现象**：服务端请求时崩溃，日志报 `triton.compiler.errors.MLIRCompilationError: 'hivm.hir.vcast' op currently don't support cast uint32_t_to_uint64_t_rintmode`；`libbisheng-llc.so not found ... falling back to external bisheng process`。
- **根因**：Ascend 的 Triton bisheng 编译器不支持该 cast（row_logsumexp 内核里 program_id 转 int64 等路径触发）。
- **解决办法**：临时可在 `python/sglang/srt/layers/logsumexp.py` 对 NPU 加非 Triton 回退（torch.logsumexp）验证用例；正式修复需 NPU Triton 后端支持该 cast 或改用 NPU 原生 kernel。
- **涉及代码位置**：`python/sglang/srt/layers/logsumexp.py` L119（row_logsumexp 调 Triton 内核）。

## 测试代码问题（用例脚本、配置或断言错误）

### MLA KV 池槽位 0 是保留槽位，写入被跳过（已修复）

- **现象**：向 MLA KV 池写 loc=0 到 loc=7，按 rank 读回时槽位 0 不是写入的值。
- **根因**：槽位 0 留给填充 token：分配器空闲页从 1 开始分配，`set_mla_kv_buffer` 显式排除 loc==0（`reserved_skip_index=0`），产品单测也验证保留槽位 0 不被写入。
- **解决办法**：测试期望值中槽位 0 对应全零行；且注意 MLA 池每行形状是 `(n, 1, kv_cache_dim)`（含 head 维度 1），比较前 squeeze。
- **涉及代码位置**：`python/sglang/srt/mem_cache/memory_pool.py` L5923（set_mla_kv_buffer）、`python/sglang/kernels/ops/kvcache/mla_buffer.py`（is_valid = loc != reserved_skip_index）。

### 投机解码配置缺参数导致服务启动 TypeError（已修复）

- **现象**：投机解码用例首次运行服务启动失败，日志 `TypeError: '>' not supported between instances of 'NoneType' and 'int'`。
- **根因**：配置里投机解码参数缺 `--speculative-eagle-topk 1`，sglang 检查 DCP 投机参数时把空值与整数比较。
- **解决办法**：补上 `--speculative-eagle-topk 1` 重跑通过。
- **涉及代码位置**：配置文件 spec_args。

## 环境问题（机器、镜像、端口等运行环境因素）

### HCCL socket 端口冲突（EI0020）

- **现象**：服务启动报 `hcclCommInitRootInfoConfig error code is 7 (resource unavailable)`、`Communication_Error_Bind_IP_Port(EI0020): The IP address <ip> and port 16666 have already been bound`。
- **根因**：共用机器上其他进程已占用 HCCL socket 默认端口 16666。
- **解决办法**：给服务进程设置 `HCCL_NPU_SOCKET_PORT_RANGE=51000,52000`（在 config.json 的 server_env 中加，或启动 env 传入）。单卡多进程用 root info 初始化时该变量生效。
- **涉及代码位置**：服务启动环境变量；`server_runner.py` 的 SERVER_ENV 机制。

### 镜像缺少主仓 PR 内容导致用例无法启动

- **现象**：特定模型（如 Kimi-K3.1 96 头补齐前）在镜像中启动失败。
- **根因**：镜像代码快照早于主仓修复。示例：PR #51689（Kimi-K3.1 96 头补齐）。
- **解决办法**：确认主仓是否已含修复（git log 查提交），换新镜像或提示开发；报告写明"镜像不含 PR xxxx"。
- **涉及代码位置**：无（镜像版本问题）。

## 资料问题（代码与资料不一致，以代码为准，提单让开发改资料）

暂无。每条写：资料位置、资料的说法、代码的实际行为（带 `文件:行`）、提单状态。
