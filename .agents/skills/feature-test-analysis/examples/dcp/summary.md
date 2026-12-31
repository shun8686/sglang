# DCP：汇总

> 范围：NPU（Ascend）上的 decode context parallelism（`--dcp-size`）；单体服务，以及 PD 分离的 decode 实例；dense MLA（Kimi-K3 结构）和 DSA（GLM-5.3 结构）两类模型路径。
> 代码版本：提交 `9ccd48e82c`。

## 公共部分

- 模型：本地生成的 2 层小模型（真实结构、随机权重、存成文件）。第 1 行覆盖 dense MLA（Kimi-K3）和 DSA（GLM-5.3）；第 2、3、7、8 行用 DSA；第 6 行用 Kimi-K3.1；第 4 行不跑模型。
- 硬件：NPU。
- 服务类用例（第 1、2、3、5、6、7、8 行）的公共断言：
  1. 启动日志里有 `DCP enabled, dcp_size=`。
  2. `/server_info` 的 `dcp_size`、`dcp_comm_backend` 等于启动时指定或解析后的值；`max_total_num_tokens` 等于每卡行数 × c。
  3. 全部请求完成，服务没有退出。
- 服务类用例的公共参数：`--page-size 1`，固定 `--max-total-tokens`，temperature=0。

## 汇总表

| # | 用例 | 检查点（一句话） | 测试方法 | 硬件和关键配置 | 级别 | 无法覆盖 | 测试用例路径 | 差异/缺口 |
|---|---|---|---|---|---|---|---|---|
| 1 | 结果等价 | 同一模型、同一批 1/2/3/4/5/7/8/9/63/64/65/127/128/129/500/1000 token 请求下，`dcp_size=1` 对 `dcp_size=2`、`dcp_size=1` 开 decode 图对 `dcp_size=2` 关 decode 图、`dcp_size=2` 默认对关闭 Q 投影复制这三组对照的逐 token logprob 最大差小于 1e-3、文本相同；否则 DCP 改变了计算结果，回答错但不报错。 | 裁层模型 | NPU，2 卡；dense MLA（Kimi-K3）和 DSA（GLM-5.3）小模型；基线 `--tp-size 2 --dcp-size 1`，开 DCP `--tp-size 2 --dcp-size 2`，开 DCP 且关 decode 图再加 `--disable-decode-cuda-graph`，开 DCP 且关闭 Q 投影复制再加 `--no-dcp-replicate-q-proj`；比较基线对开 DCP、基线对开 DCP 且关 decode 图、开 DCP 对开 DCP 且关闭 Q 投影复制。 | L1 | 无 | `test/registered/npu/basic_function/parallel_strategy/context_parallelism/test_npu_dcp_equivalence.py` | 一致；基线对开 DCP 且关 decode 图是跨配置对照，不是同在 `dcp_size=2` 下的图与逐算子隔离对照。 |
| 2 | 投机解码 | DCP 与投机解码同开时，输出与关闭投机解码时一致（temperature=0 时文本相同，logprob 差小于 1e-3）；至少一个请求的 `spec_accept_length` 大于 1；否则验证步骤用错长度或掩码，会接受错误的候选，回答错但不报错。 | 裁层模型 | NPU，2 卡；带草稿的 DSA 小模型；开 DCP 加投机解码（`--tp-size 2 --dcp-size 2` 加 `spec_args`）对同配置不开投机解码；同批 5/64/500/1000 token 请求。 | L2 | 无 | `test/registered/npu/basic_function/parallel_strategy/context_parallelism/test_npu_dcp_speculative.py` | 一致。 |
| 3 | DP attention | DCP 与 DP attention 同开、并发大于 1 时，logprob 与关闭 DP attention 时相差小于 1e-3；否则一个副本会读到另一个副本的 KV，回答错但不报错。 | 裁层模型 | NPU，4 卡；DSA 小模型；开 DP attention `--tp-size 4 --attn-dp-size 2 --dcp-size 2`，不开 DP attention `--tp-size 4 --dcp-size 2`；并发 8。 | L2 | 无 | `test/registered/npu/basic_function/parallel_strategy/context_parallelism/test_npu_dcp_dp_attention.py` | 一致；只检查开 DP attention 的 `attn_dp_size` 为 2 与 logprob 等价，未读取 DCP rank 列表。 |
| 4 | KV CPU 拷贝 | DCP KV 池中，本 rank 负责的行用 `get_cpu_copy` 读到 CPU 后与期望行逐元素相同；覆盖原位置后再次读回不再是原内容；用 `load_cpu_copy` 写回后再读回，与最初读出的内容逐元素相同；否则会读回或写回别的 rank 的行，池内容错但不报错。 | NPU 串联 | NPU，2 卡，`--tp-size 2 --dcp-size 2`；rank 0 和 rank 1 各跑一次；2 层 MLA KV 池，随机 BF16 KV；不启动服务。 | L2 | 无 | `test/registered/npu/basic_function/parallel_strategy/context_parallelism/test_npu_dcp_kv_cpu_copy.py` | 一致；原 HiCache 主机内存层检查点已按当前灰盒用例改为 KV CPU 拷贝与写回。 |
| 5 | PD 分离 | prefill 实例不开 DCP、decode 实例开 DCP，经 Mooncake 传输并由 sglang router 转发时，decode 侧 `dcp_size=2` 且 prefill/decode 角色分别为 prefill 和 decode；重复两次发送同一批请求的输出文本一致（temperature=0）；prefill 日志显示实际处理了全部请求的预填充；否则 PD 链路没有经过预期的 prefill、decode 或 DCP，结果不可重复。 | 裁层模型 | NPU，4 卡；裁层 Kimi-K3 小模型；prefill `--tp-size 2 --dcp-size 1`，decode `--tp-size 2 --dcp-size 2`；Mooncake 传输加 sglang_router；4 条 64 token 请求共两轮。 | L2 | 无 | `test/registered/npu/basic_function/parallel_strategy/context_parallelism/test_npu_dcp_pd_separation.py` | 一致；以服务级角色、输出一致和 prefill 日志判定，不检查随机 KV 的传输计划或 rank 池逐行内容。 |
| 6 | Kimi-K3.1 | Kimi-K3.1 开启 DCP（索引按位置分片）时，logprob 与 `dcp_size=1` 相差小于 1e-3；否则索引合并选错位置，会漏看或多看历史，回答错但不报错。 | 裁层模型 | NPU，2 卡；Kimi-K3.1 小模型（架构为 `KimiK31ForConditionalGeneration`，含 `index_topk`）；`--tp-size 2 --dcp-size 1` 对 `--tp-size 2 --dcp-size 2`；5/64/500/1000 token 请求。 | L1 | 无 | `test/registered/npu/basic_function/parallel_strategy/context_parallelism/test_npu_dcp_kimi_k31.py` | 一致；只通过模型 config 判断 Kimi-K3.1 和索引分片开启条件，未检查运行时 `shard_index_k`。 |
| 7 | extend 两条路径 | 单体服务加 DCP 时，同一请求分别走 KV 收集路径和 query 路径，两端的输出文本相同、logprob 相差小于 1e-3；路径选择由环境变量和模型字节规则确定；否则同一请求会因前缀长度不同得到不同回答。 | 裁层模型 | NPU，2 卡；DSA 小模型；`--tp-size 2 --dcp-size 2`；强制走 KV 收集路径设 `SGLANG_NPU_DCP_EXTEND_QUERY_GATHER_MAX_TOKENS=0`，走 query 路径设 `1073741824`；1000 token 前缀加 4 个新 token。 | L1 | 无 | `test/registered/npu/basic_function/parallel_strategy/context_parallelism/test_npu_dcp_extend_paths.py` | 一致；路径由环境变量和模型字节规则判定，不直接读取运行时 `uses_dcp_partial_attention`。 |
| 8 | 回收 | 请求被回收后重算时，输出文本与单独发送时相同（temperature=0）；至少一个请求的 `num_retractions` 大于 0；否则重算走错路径，回答错但不报错。 | 裁层模型 | NPU，2 卡；DSA 小模型；`--tp-size 2 --dcp-size 2`；8 路并发，256 token 输入、512 新 token；`SGLANG_TEST_RETRACT=1`、`SGLANG_TEST_RETRACT_INTERVAL=50`。 | L1 | 无 | `test/registered/npu/basic_function/parallel_strategy/context_parallelism/test_npu_dcp_retraction.py` | 一致；用例通过 `SGLANG_TEST_RETRACT` 强制触发回收。 |

> 原先的"外部存储"和"驱逐"两个检查点已删除：NPU 不支持 DCP 与 HiCache 组合，灰盒用例中已移除外部存储和驱逐场景；`test_npu_dcp_kv_cpu_copy.py` 验证的是 KV 池 CPU 拷贝，不是 HiCache。

L1 用例（第 1、6、7、8 行）注册 PR 的 `extra-b` suite；L2 用例（第 2、3、4、5 行）注册 `nightly` suite。第 1、2、4、6、7、8 行用 2 卡，第 3、5 行用 4 卡。

## 前置条件

- 第 1 行：需要 dense MLA（`tiny_kimi_dir`）和 DSA（`tiny_glm_dir`）两份 2 层小模型。
- 第 2 行：需要 DSA 小模型和 `spec_args` 草稿配置。
- 第 3、5 行：需要 4 张 NPU；第 5 行还需要 `sglang_router`、Mooncake master 和 memfabric 库。
- 第 4 行：需要 2 张 NPU，不需要模型。
- 第 6 行：需要架构为 `KimiK31ForConditionalGeneration` 且含 `index_topk` 的 Kimi-K3.1 小模型。
- 第 7 行：需要 DSA 小模型，且长前缀加少量新 token 满足 query 路径的字节条件。
- 第 8 行：需要 DSA 小模型，并设置 `SGLANG_TEST_RETRACT=1` 触发回收。

## 定位工具

守门失败时再跑，不作为用例。

- 归属检查：读 KV 池，位置 p 的 KV 在 rank `p % c` 的第 `p // c` 行，内容与 `dcp_size=1` 时相同。
- 页表检查：读后端的 `dcp_block_tables` 和 `dcp_seq_lens`，只含本卡负责的位置，顺序与位置序号一致。
- 参数链路检查：`dcp_size`、页大小从 ServerArgs 传到规划器和元数据。

## 资料问题

无。
