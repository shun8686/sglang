# DCP：汇总

## 公共部分

- 模型：本地生成的 2 层小模型（真实结构、随机权重、存成文件）。按用例选结构：dense MLA（Kimi-K3）、DSA（GLM-5.3）、Kimi-K3.1、带草稿的 DSA。
- 硬件：NPU。
- 公共断言（每条用例都带）：
  1. 启动日志里有 `DCP enabled, dcp_size=`。
  2. `/server_info` 的 `dcp_size`、`dcp_comm_backend` 等于启动时指定或解析后的值；`max_total_num_tokens` 等于每卡行数 × c。
  3. 全部请求完成，服务没有退出。
- 裁层模型用例的公共参数：`--page-size 1`，固定 `--max-total-tokens`，temperature=0。

## 汇总表

| # | 用例 | 检查点（一句话） | 测试方法 | 硬件和关键配置 | 级别 | 无法覆盖 |
|---|---|---|---|---|---|---|
| G1 | 结果等价 | 同一模型、同一批请求（长度覆盖 0、1、小于 c、c±1、整除、跨页），`dcp=c` 与 `dcp=1` 的逐 token logprob 最大差小于 1e-3；图重放与逐算子执行的差小于 1e-3；开/关 Q 复制的差小于 1e-3；否则 DCP 改变了计算结果，回答错但不报错。 | 裁层模型 | NPU，2 卡。起 A（`--tp-size 2 --dcp-size 1`）、B（`--tp-size 2 --dcp-size 2`）、C（B 加 `--disable-decode-cuda-graph`）、D（B 加 `--no-dcp-replicate-q-proj`） | L1 | 无 |
| G2 | 投机解码 | DCP 与投机解码同开时，输出与关闭投机解码时一致（temperature=0 时文本相同，logprob 差小于 1e-3）；至少一个请求的 `spec_accept_length` 大于 1；否则验证步骤用错长度或掩码，会接受错误的候选，回答错但不报错。 | 裁层模型（带草稿） | NPU，2 卡。起 X（`--tp-size 2 --dcp-size 2` 加投机解码）、Y（`--tp-size 2 --dcp-size 2`） | L2 | 无 |
| G3 | DP attention | DCP 与 DP attention 同开、并发大于 1 时，logprob 与关闭 DP attention 时相差小于 1e-3；否则一个副本会读到另一个副本的 KV，回答错但不报错。 | 裁层模型 | NPU，4 卡。起 X（`--tp-size 4 --attn-dp-size 2 --dcp-size 2`）、Y（`--tp-size 4 --dcp-size 2`），并发 8 | L2 | 无 |
| G4 | HiCache L2 | DCP 与 HiCache 同开时，随机 KV 写入池后换出到主机内存再换回，池里的内容与换出前逐元素相同；每张卡只换回自己负责的行；否则会换回别的请求的 KV，回答错但不报错。 | NPU 串联 | NPU，2 卡，`--tp-size 2 --dcp-size 2`。真实的设备池、主机池和拷贝算子，随机 KV | L2 | 无 |
| G5 | 外部存储 L3 | DCP 与外部存储同开时，随机 KV 写到 L3 再取回，池里的内容与写出前逐元素相同；不同卡的存储键不相同；否则一张卡会取回另一张卡的分片，回答错但不报错。 | NPU 串联 | NPU，2 卡，`--tp-size 2 --dcp-size 2`。真实的 mooncake 存储后端，随机 KV | L2 | 无 |
| G6 | PD 分离 | prefill 实例不开 DCP、decode 实例开 DCP 时，随机 KV 按传输计划传输后，每个 decode rank 收到的行恰是它负责的位置，顺序与位置序号一致，行数等于本 rank 应收到的 token 数；否则 decode 端会读到错位的 KV，回答错但不报错。 | NPU 串联 | NPU。prefill 实例（`--tp-size 2`）加 decode 实例（`--tp-size 2 --dcp-size 2`），mooncake 传输；对照单体服务（`--tp-size 2 --dcp-size 2`），随机 KV | L2 | 无 |
| G7 | Kimi-K3.1 | Kimi-K3.1 开启 DCP（索引按位置分片）时，logprob 与 `dcp=1` 相差小于 1e-3；否则索引合并选错位置，会漏看或多看历史，回答错但不报错。 | 裁层模型（Kimi-K3.1 结构） | NPU，2 卡。起 `--tp-size 2 --dcp-size 1` 和 `--tp-size 2 --dcp-size 2` | L1 | 无 |
| G8 | extend 两条路径 | 单体服务加 DCP 时，同一请求分别走 query 路径和 KV 收集路径，logprob 相差小于 1e-3；两次确实走了不同的路；否则同一请求会因前缀长度不同得到不同回答。 | 裁层模型（DSA 结构，bf16 KV） | NPU，2 卡，`--tp-size 2 --dcp-size 2`。起 E（`SGLANG_NPU_DCP_EXTEND_QUERY_GATHER_MAX_TOKENS=0`）和 F（设成 `1073741824`，请求用长前缀加少量新 token） | L1 | 无 |
| G9 | 驱逐 | 请求的 KV 被驱逐出设备池后再次请求时，logprob 与没被驱逐时相差小于 1e-3；`cached_tokens_details` 的 `host` 大于 0；否则换回的 KV 不对，回答错但不报错。 | 裁层模型 | NPU，2 卡，`--tp-size 2 --dcp-size 2`，小池加 HiCache write_through | L1 | 无 |
| G10 | 回收 | 请求被回收后重算时，输出文本与单独发送时相同（temperature=0）；至少一个请求的 `num_retractions` 大于 0；否则重算走错路径，回答错但不报错。 | 裁层模型 | NPU，2 卡，`--tp-size 2 --dcp-size 2`，小池，`max_new_tokens` 512，并发 8 | L1 | 无 |

频率：G1 放每次提交或 extra；G2–G8 放 extra；G9、G10 放 nightly。

## 前置条件

- G1、G7 覆盖量化路径：需要量化的小模型或裁层的量化 checkpoint。
- G2：需要一个带草稿的小模型（MTP 头或独立草稿模型）。
- G3、G5、G6 覆盖跨节点：需要多节点机器。
- G8 逼近显存压力：把池调大、前缀调长。

## 定位工具

见 `03-checkpoints.md` 的最后一节。守门失败时再跑，不作为用例。