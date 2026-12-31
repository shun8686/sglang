# PCP：汇总

> 范围：NPU（Ascend）上的 prefill context parallelism（`--enable-prefill-cp`）；单体服务和 PD 分离的 prefill 实例；四类模型路径（DSA 类、DeepSeek V4 系列、CP-TP 组共享模型、GQA 类）。
> 代码版本：提交 `9a3e407e21`。
> 每条检查点的七段说明、术语和代码锚点见 `checkpoints.md`。

## 公共部分

- 模型：本地生成的裁层小模型（真实结构、随机权重、存成文件），按用例选结构：DSA（DeepSeek V3.2 或 GLM DSA）、DeepSeek V4、GLM-5.3-Flash、GQA（Qwen3 类）。裁层用 `--json-model-override-args` 改 `num_hidden_layers`；权重用 `--load-format dummy` 生成一次后存盘，对照的两台服务读同一份。
- 硬件：NPU。1–11、14、15、17、18 用 2 卡；12、13、16 用 4 卡。
- 公共断言（每条用例都带）：全部请求完成，服务没有退出；`/server_info` 的 `attn_cp_size`、`cp_strategy` 等于启动值。
- 裁层模型用例的公共参数：`--page-size 1`，固定 `--max-total-tokens`，temperature=0。

## 汇总表

| # | 用例 | 检查点（一句话） | 测试方法 | 硬件和关键配置 | 级别 | 无法覆盖 | 测试用例路径 | 差异/缺口 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | DSA 类 interleave 结果等价 | 在 NPU 2 卡、裁层的 DSA 类模型、`--tp-size 2 --attn-cp-size 2 --enable-prefill-cp --cp-strategy interleave` 下，对同一批请求（新增 token 数覆盖 1、C-1、C、C+1、2C、跨页），prefill 的逐 token logprob 与 `--attn-cp-size 1` 的基线最大差小于 1e-3；否则 PCP 改了计算结果，回答错但不报错。 | 裁层模型 | NPU，2 卡。起 A（`--tp-size 2 --attn-cp-size 1`）、B（`--tp-size 2 --attn-cp-size 2 --enable-prefill-cp --cp-strategy interleave`） | L1 | 整网精度（兜底） | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 2 | GQA 类 zigzag 结果等价 | 在 NPU 2 卡、裁层的 GQA 类模型、`ASCEND_USE_FIA=1`、`--tp-size 2 --attn-cp-size 2 --enable-prefill-cp --cp-strategy zigzag` 下，对新增 token 数不少于 2C 的请求，prefill 的逐 token logprob 与 `--attn-cp-size 1` 的基线最大差小于 1e-3；否则 zigzag 的两块切分或 FIA 的两段调用算错，回答错但不报错。 | 裁层模型 | NPU，2 卡，`ASCEND_USE_FIA=1`。起 A（`--tp-size 2 --attn-cp-size 1`）、B（`--tp-size 2 --attn-cp-size 2 --enable-prefill-cp --cp-strategy zigzag`） | L1 | 整网精度（兜底） | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 3 | DeepSeek V4 interleave 结果等价 | 在 NPU 2 卡、裁层的 DeepSeek V4 模型、`--tp-size 2 --attn-cp-size 2 --enable-prefill-cp --cp-strategy interleave` 下，prefill 的逐 token logprob 与 `--attn-cp-size 1` 的基线最大差小于 1e-3；否则 V4 的本地元数据或 KV 收集算错，回答错但不报错。 | 裁层模型 | NPU，2 卡。起 A（`--tp-size 2 --attn-cp-size 1`）、B（`--tp-size 2 --attn-cp-size 2 --enable-prefill-cp --cp-strategy interleave`） | L1 | 整网精度（兜底） | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 4 | DeepSeek V4 zigzag 结果等价 | 在 NPU 2 卡、裁层的 DeepSeek V4 模型、`--cp-strategy zigzag` 下，prefill 的逐 token logprob 与 `--attn-cp-size 1` 的基线最大差小于 1e-3；否则 NPU 独有的 V4 zigzag 路径算错，回答错但不报错。 | 裁层模型 | NPU，2 卡。起 A（`--tp-size 2 --attn-cp-size 1`）、B（`--tp-size 2 --attn-cp-size 2 --enable-prefill-cp --cp-strategy zigzag`） | L1 | 无 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 5 | CP-TP 组共享入口 | 在 NPU 2 卡、裁层的 GLM-5.3-Flash 模型、`--tp-size 2 --attn-cp-size 2 --enable-prefill-cp --cp-strategy interleave` 下，prefill 走 `_execute_extend_cp` 和模型自己的 `prepare_cp_inputs`，逐 token logprob 与 `--attn-cp-size 1` 的基线最大差小于 1e-3；否则组共享的切分或线性注意力的顺序还原算错，回答错但不报错。 | 裁层模型 | NPU，2 卡。起 A（`--tp-size 2 --attn-cp-size 1`）、B（`--tp-size 2 --attn-cp-size 2 --enable-prefill-cp --cp-strategy interleave`） | L1 | Qwen4Exp 的组共享路径没有 NPU 实现证据 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 6 | 回退路径：短请求和 MIXED 批 | 在 NPU 2 卡、裁层模型下，`zigzag` 批里有一条请求的新增 token 少于 2C、或 `--enable-mixed-chunk` 产生 MIXED 批时，整批不用 CP，输出与 `--attn-cp-size 1` 的基线一致且收集调用次数为 0；`interleave` 在 MIXED 批里仍走 CP，输出与基线的 logprob 最大差小于 1e-3；否则回退判断或 MIXED 批的切分算错，回答错但不报错。 | 裁层模型 | NPU，2 卡。起 A（`--tp-size 2 --attn-cp-size 1`）、B（`--tp-size 2 --attn-cp-size 2 --enable-prefill-cp`），B 分别用 `zigzag` 和 `interleave`，各加一次 `--enable-mixed-chunk` | L1 | 无 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 7 | 填充行、空 rank、长度不整除 | 在 NPU 2 卡、真实 attention-CP 组、不跑模型下，新增 token 数为 2C+1（`zigzag`）或 C+1（`interleave`）时，各 rank 的逻辑行数与公式一致、填充后的物理行数是 2C 或 C 的倍数、收集后回到原 token 顺序、填充行的注意力输出为 0；否则填充行会把 NaN 或错位行带进后面的投影，回答错但不报错。 | NPU 串联 | NPU，2 卡，`--tp-size 2 --attn-cp-size 2`。不跑模型，真实 attention-CP 组 | L1 | 非 KPool 的 DSA 路径没有填充行清零，输出是否为 NaN 由 1 的等价性兜住 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 8 | 前缀缓存与分块 prefill | 在 NPU 2 卡、裁层模型、开启 radix cache 和分块 prefill 下，同一长请求第二次发送（命中前缀）和分块 prefill 的每一块，logprob 与 `--attn-cp-size 1` 的基线最大差小于 1e-3，且前缀对应的 KV 行在两次之间不变；否则带前缀时的 KV 长度或写池范围算错，回答错但不报错。 | 裁层模型 | NPU，2 卡。起 A（`--tp-size 2 --attn-cp-size 1`）、B（`--tp-size 2 --attn-cp-size 2 --enable-prefill-cp`），B 分别用 `zigzag` 和 `interleave`，都开 radix cache 和分块 prefill | L1 | 无 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 9 | KV 池与 index-K 写全量 | 在 NPU 2 卡、真实 attention-CP 组和真实 KV 池、不跑模型下，随机 KV 经收集写池后，每个 rank 的池里 `out_cache_loc` 指向的行与全序列输入逐元素相同，index-K 同理；否则某个 rank 会读到别的 rank 的 KV，回答错但不报错。 | NPU 串联 | NPU，2 卡，`--tp-size 2 --attn-cp-size 2`。不跑模型，真实 attention-CP 组和真实 KV 池，随机 KV | L1 | 无 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 10 | 切分与收集的行序 | 在 CPU 2 进程、真实 gloo 组下，输入张量经 `prepare_cp_forward`、`cp_shard_model_inputs`、`cp_gather_after_forward` 往返后与原张量逐元素相同，层边界的收集和取回行数与公式一致；否则切分或重排的索引算错，服务里会静默错位。 | CPU 串联 | CPU，2 进程，真实 gloo 组。不跑模型 | L1 | KV 池写入和 NPU 算子（见 9、7） | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 11 | 单体服务的 decode 与 decode 图 | 在 NPU 2 卡、裁层模型、单体服务下，CP 只作用于 prefill，decode 批的输出与 `--attn-cp-size 1` 的基线一致，开关 decode 图两种配置的结果一致；否则 decode 误用了 CP 的行布局或图重放读到错的计数，回答错但不报错。 | 裁层模型 | NPU，2 卡。起 A（`--tp-size 2 --attn-cp-size 1`）、B（`--tp-size 2 --attn-cp-size 2 --enable-prefill-cp`）、C（B 加 `--disable-decode-cuda-graph`） | L1 | 无 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 12 | PD 分离：只 rank 0 传输与全员传输 | 在 NPU 4 卡（prefill 实例 `--tp-size 2 --attn-cp-size 2`，decode 实例 `--tp-size 2`）、裁层模型下，`SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER` 为 0 和 1 两种配置，decode 的输出都与单体 `--attn-cp-size 1` 的基线一致；否则传输漏了 rank 或页区间算错，decode 读到缺行或错行的 KV，回答错但不报错。 | 裁层模型 | NPU，4 卡。prefill 实例（`--tp-size 2 --attn-cp-size 2 --enable-prefill-cp`）加 decode 实例（`--tp-size 2`）；`SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER` 分别取 0 和 1；对照单体（`--tp-size 2 --attn-cp-size 1`） | L2 | 跨节点传输（兜底） | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 13 | LayerSplit | 在 NPU 4 卡（prefill 实例 `--tp-size 2 --attn-cp-size 2 --enable-dsa-cache-layer-split --cp-strategy interleave`，decode 实例 `--tp-size 2`）、裁层的 DSA 类模型下，每个 rank 的池只存自己那几层，读别的层走 owner 广播，输出与不开 LayerSplit 的基线一致；否则读层时广播不配对会死锁，或读到脏的远端缓冲，回答错但不报错。 | 裁层模型 | NPU，4 卡。prefill 实例（`--tp-size 2 --attn-cp-size 2 --enable-prefill-cp --cp-strategy interleave --enable-dsa-cache-layer-split`）加 decode 实例（`--tp-size 2`）；对照不开 LayerSplit | L2 | 无 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 14 | HiCache | 在 NPU 2 卡、裁层模型、开启 HiCache 主机池下，KV 换出到主机再换回后，prefill 的 logprob 与 `--attn-cp-size 1` 的基线最大差小于 1e-3，每个 CP rank 用独立的存储 key，外部 L3 布局被禁用；否则换回的 KV 来自别的 rank 或别的请求，回答错但不报错。 | 裁层模型 | NPU，2 卡。起 A（`--tp-size 2 --attn-cp-size 1`）、B（`--tp-size 2 --attn-cp-size 2 --enable-prefill-cp --enable-hierarchical-cache`），小池 | L2 | 外部 L3（代码禁用） | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 15 | 投机解码 | 在 NPU 2 卡、裁层的 DSA 类模型、`--speculative-algorithm NEXTN --speculative-eagle-topk 1` 加 PCP 下，草稿阶段关掉 CP，输出与不开投机解码时逐 token 相同（temperature=0），至少一个请求的 `spec_accept_length` 大于 1；否则验证步骤用错长度或草稿读到 CP 的行布局，回答错但不报错。 | 裁层模型 | NPU，2 卡。起 X（`--tp-size 2 --attn-cp-size 2 --enable-prefill-cp --speculative-algorithm NEXTN --speculative-eagle-topk 1`）、Y（X 不开投机解码）、Z（`--tp-size 2 --attn-cp-size 1` 不开投机解码） | L2 | 无 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 16 | attention DP、MoE DP、PP | 在 NPU 4 卡、裁层模型下，DeepSeek V4 用 `--tp-size 4 --attn-dp-size 2`（`attn_cp_size` 被覆盖成 2）、GLM DSA 用 `--pp-size 2 --attn-cp-size 2`，logprob 与各自不开 CP 的基线最大差小于 1e-3；否则 DP 副本之间或 PP 段之间的行数换算算错，回答错但不报错。 | 裁层模型 | NPU，4 卡。DeepSeek V4：`--tp-size 4 --attn-dp-size 2 --enable-prefill-cp`（`attn_cp_size` 被覆盖成 2）；GLM DSA：`--tp-size 4 --pp-size 2 --attn-cp-size 2 --enable-prefill-cp`；各配一个不开 CP 的基线 | L2 | 跨节点 PP（兜底） | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 17 | 图 | 在 NPU 2 卡、裁层模型、PCP 下，prefill 图默认被关掉并打出告警，decode 图正常重放；DeepSeek V4 显式加 `--cuda-graph-backend-prefill breakable` 时启动报错 `requires a model without CP/DCP`；否则图里会捕获带 CP 行布局的 prefill，重放时静默算错。 | 裁层模型 | NPU，2 卡。起 B（`--tp-size 2 --attn-cp-size 2 --enable-prefill-cp`）、C（B 加 `--disable-decode-cuda-graph`）、D（DeepSeek V4，B 加 `--cuda-graph-backend-prefill breakable`） | L2 | NPU 上没有可用的 CP prefill 图（代码不支持） | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |
| 18 | 算子分支：量化 indexer、FP8 KV、KPool | 在 NPU 2 卡、裁层的 DSA 类模型下，量化 indexer 缓存、FP8 KV、KPool（`dsa_index_kpool` 大于 1）三种配置各跑一次，logprob 与 `--attn-cp-size 1` 的基线最大差小于 1e-3（FP8 KV 放宽到 5e-3），KPool 配置下 prefill 图必须关；否则这些分支的本地元数据或长度没跟上 CP，回答错但不报错。 | 裁层模型 | NPU，2 卡。裁层的 DSA 类模型三种配置各起一次：量化 indexer 缓存、FP8 KV、`dsa_index_kpool` 大于 1；各配一个 `--attn-cp-size 1` 的基线 | L2 | 无 | 未登记 | 阶段 2 待核对现有 NPU 用例并补齐 |

频率：1–4 放每次提交或 extra；5–11、14、15、17、18 放 extra；12、13、16 放 nightly。

## 前置条件

- 裁层模型需要各结构的真实 config.json 来生成裁层配置。
- 15 需要一个带 MTP 头的小模型。
- 12、13 需要 PD 分离的两套实例和 mooncake 或 ascend 传输后端。
- 16 需要 4 卡。
- 18 的 FP8 KV 和量化 indexer 需要对应的 KV dtype 配置；KPool 需要 `index_kpool` 大于 1 的配置。
- 5 的 Kimi K3.1 需要 Kimi K3.1 的裁层模型。

## 定位工具

守门失败时再跑，不作为用例。

- 服务退出或请求没全部完成：先看启动日志里的报错文本，对照 `checkpoints.md` 各条的启动报错行。
- logprob 差超阈值：加 `--disable-decode-cuda-graph` 重跑，区分图重放和算子；再按模型类换算子分支（18）。
- 收集调用次数为 0：`can_apply` 没过，看 `python/sglang/srt/layers/cp/zigzag.py:154` 和 `python/sglang/srt/layers/cp/interleave.py:199` 的门槛。
- 填充行相关：看 `python/sglang/srt/layers/cp/padding.py:34` 的行数换算和 `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py:2710` 的清零。

## 资料问题

无。后续分析发现资料与代码不一致时补在这里。
