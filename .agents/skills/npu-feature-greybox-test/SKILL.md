---
name: npu-feature-greybox-test
description: NPU 特性灰盒测试的设计与执行总入口：检查点设计、用例脚本、本地执行三个阶段，公共约束、阶段间回写和产物约定。Use when 用户要做某个 NPU 特性的灰盒测试、分析测试点、按检查点写用例、在 NPU 机器上跑用例、出测试报告，或需要判断该走哪个阶段。
---

# NPU 特性灰盒测试：总入口

三个阶段各有一个 skill。本文件只写流程、公共约束和产物约定；阶段细节在各自的 skill 里，不在这里重复。

## 阶段

| 阶段 | 做什么 | skill | 产物 |
|---|---|---|---|
| 1 检查点设计 | 读代码，产出特性的灰盒测试点汇总 | `feature-test-analysis` | `feature-analysis/<特性>/summary.md` |
| 2 用例脚本 | 按汇总表逐行写注册用例，回填汇总表，做一一对应检查 | `npu-testcase-standards` | `test/registered/npu/basic_function/<模块>/test_npu_<特性>_<行为>.py`、`python/sglang/test/ascend/<特性>/` |
| 3 本地执行 | 在 NPU 机器上跑用例、出报告、沉淀问题 | `npu-test-runner` | `/home/dzc/<用例名>-test-report.html`、`.agents/skills/npu-test-runner/references/issue-kb.md` |

## 怎么开始

- "分析某特性的测试点""设计灰盒测试" → 阶段 1。
- "按 summary.md 写用例""检查用例和检查点是否对应" → 阶段 2。
- "在 NPU 上跑用例""出测试报告""记录测试问题" → 阶段 3。
- "从头到尾做" → 1 → 2 → 3；每个阶段做完让用户确认再进下一个。

## 阶段之间的回写

| 触发 | 必须做的回写 |
|---|---|
| 用例有改动：新增、删除、改配置、改断言、改级别、改路径 | 同步修改 `feature-analysis/<特性>/summary.md` 对应行的检查点、硬件和关键配置、级别、测试用例路径、差异/缺口，再跑阶段 2 的检查脚本 |
| 执行后有测试用例问题 | 定位 → 修改用例 → 重跑该用例；通过后按上一行同步 summary.md，并把问题记进问题库 |
| 执行中发现环境问题 | 修环境后重跑该用例；记进问题库和报告 |
| 执行中发现产品问题 | 记进问题库和报告，写清现象、根因、涉及代码位置；不改产品代码 |
| 执行中发现资料与代码不一致 | 以代码为准；记进 summary.md 的"资料问题"一节、问题库的"资料问题"分区和报告；提单让开发改资料 |
| 执行中发现检查点缺失或判据不可用 | 回到阶段 1 改 summary.md，再回到阶段 2 |

## 公共约束（三个阶段都适用）

1. **用词**：禁止自创词和代号。用例、检查点、配置变体、脚本、结果名、报错信息一律用语义名称，例如"结果等价""投机解码""预填充与解码分离"；配置写全含义，例如 `dcp_size=2`、`--disable-decode-cuda-graph`。汇总表里的行号只是序号，用纯数字。术语第一次出现时在句内解释。对象写具体部件名。
2. **对象是 NPU（Ascend）**：只分析、只写、只跑 NPU 上的路径。GPU、ROCm、XPU、MLU、MUSA 等平台的后端和合并路径不写进检查点、不写进用例、不在报告里下结论。
3. **代码优先**：分析代码和资料时发现两者不一致，以代码为准，把资料的问题暴露出来：写进 summary.md 的"资料问题"一节、问题库的"资料问题"分区和测试报告，并提单让开发修改资料。提单之前不按资料改代码，也不按资料写判据。
4. **判据可断言**：不写"正确""没问题""符合预期"，写成等式、数值范围、计数或报错文本。写不出断言说明还没懂。
5. **不推测**：没有代码或运行证据的结论写"待确认"，不补全。

## 产物约定

| 产物 | 位置 | 是否合入仓库 |
|---|---|---|
| 特性测试点汇总 | `feature-analysis/<特性>/summary.md` | 是 |
| 注册用例 | `test/registered/npu/basic_function/<模块>/test_npu_<特性>_<行为>.py` | 是 |
| 公共方法、构造器、小模型生成 | `python/sglang/test/ascend/<特性>/` | 是 |
| 分析脚本、图表 | `feature-analysis/<特性>/`、`feature-analysis/tools/` | 是 |
| 历史材料 | `feature-analysis/archive/` | 否，本地保留 |
| 测试报告 | NPU 机器 `/home/dzc/<用例名>-test-report.html` | 否 |
| 问题库 | `.agents/skills/npu-test-runner/references/issue-kb.md` | 是 |

## 经验回写

每做完一个特性，把新发现按下面归位，用户确认后再改：

| 发现 | 改哪里 |
|---|---|
| 新的自造词 | 本文件公共约束第 1 条；多个特性都有的，加进检查脚本的词表 |
| 新的坑 | 对应阶段 skill 的自查清单 |
| 新的通用维度或追问 | 阶段 1 的维度表 |
| 新的环境事实 | 阶段 3 的固定环境事实 |

## 相关 skill

- 写 CI 用例的通用规范：`write-sglang-test`。
- NPU 上的开发与定位：`ascend-develop-guides`（路由）、`ascend-feature-development`、`ascend-kernel-develop`、`ascend-model-develop`。
