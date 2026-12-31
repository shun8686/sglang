---
name: npu-testcase-standards
description: 按特性测试点汇总（summary.md）编写 NPU 灰盒注册用例的规范：文件放置、命名、L1 单特性用例注册 PR suite、L2 多特性用例注册 nightly suite、检查点与用例一一对应校验。Use when 根据 summary.md 写 NPU 灰盒用例、检查用例实现和检查点是否一一对应、核对用例脚本路径或 suite 注册，或评审 NPU 灰盒用例脚本。
---

# NPU 灰盒用例脚本规范

把 `feature-analysis/<特性>/summary.md` 的每一行落成注册用例，并回填汇总表。

先读 `../npu-feature-greybox-test/SKILL.md`：公共约束和阶段间回写在那里。

## 流程

| 步骤 | 做什么 | 完成判据 |
|---|---|---|
| 1 读汇总表 | 逐行读检查点、测试方法、硬件和关键配置、级别 | 清楚每行要断言什么 |
| 2 核对已有用例 | 在 `test/registered/npu/` 里找是否已有覆盖该行的用例；有则记路径和差异，不重写 | 每行都有"已有"或"要新写"的结论 |
| 3 写用例 | 按下面第 1 到 5 节写 | 每行的判据在用例里能找到对应断言 |
| 4 回填汇总表 | 填"测试用例路径"和"差异/缺口"；用例和检查点不一致时改汇总表，不改判据迁就用例 | 汇总表和用例一致 |
| 5 检查 | 跑 `scripts/check_case_mapping.py`，再跑第 8 节的提交前校验 | 脚本通过；提交前校验通过 |

用例有改动（新增、删除、改配置、改断言、改级别、改路径）时，同步修改 summary.md 对应行，再回到步骤 5。

## 1. 文件放置

- **注册测试用例**：`test/registered/npu/basic_function/<模块>/test_npu_<特性>_<行为>.py`。模块用仓库里已有的目录名，例如 `parallel_strategy/context_parallelism`。
- **公共方法、fixtures、构造器、实现代码**：`python/sglang/test/ascend/<特性>/`，必须包含 `__init__.py`。
- 测试目录下只放注册测试文件和必要的非测试配置文件。
- 分析脚本、报告和临时验证脚本放 `feature-analysis/`，不作为注册测试。

## 2. 级别与 suite 注册（硬规则）

模块顶层调用 `register_npu_ci(...)`，参数为字面量。按汇总表的级别选 suite，两者不混用：

| 级别 | 含义 | suite | `nightly` | 卡数 |
|---|---|---|---|---|
| L1 | 单特性用例 | `extra-b-test-<卡数>-npu-a3` | 不设 | 1、2、4、8、16 |
| L2 | 多特性叠加用例 | `nightly-test-<卡数>-npu-a3` | `nightly=True` | 1、2、4、8、16 |

- 卡数取用例实际占用的 NPU 卡数，必须和汇总表"硬件和关键配置"里的卡数一致。
- suite 名必须在 `test/run_suite.py` 的 NPU suite 列表里。
- `est_time` 按实际运行校准。

```python
# L1，2 卡
register_npu_ci(est_time=600, suite="extra-b-test-2-npu-a3")

# L2，4 卡
register_npu_ci(est_time=900, suite="nightly-test-4-npu-a3", nightly=True)
```

CPU 串联用例不占 NPU 卡，注册位置由用户确认后写进汇总表的"差异/缺口"。

## 3. 测试文件规范

每个注册测试文件：

- 文件名以 `test_npu_` 开头，描述具体行为，例如 `test_npu_dcp_equivalence.py`、`test_npu_dcp_speculative.py`、`test_npu_dcp_kv_cpu_copy.py`。
- 使用 `unittest`、`Test*` 类、`CustomTestCase`。
- 测试方法以 `test_` 开头，一个用例内可有多个独立 `test_*` 方法或 `subTest`。
- 文件末尾必须保留主入口：

  ```python
  if __name__ == "__main__":
      unittest.main(verbosity=3)
  ```

- 测试结束必须优雅关闭服务或进程；服务相关用例使用 `terminate_and_kill_process_tree`，异常路径放 `finally`。
- 不 mock SGLang 行为，只在真实 NPU 环境上验证；不把 CPU-only 或 accelerator-specific 用例放进 CPU suite。

## 4. 公共代码规范

- 公共方法从 `sglang.test.ascend.<特性>...` 导入，例如：

  ```python
  from sglang.test.ascend.context_parallelism.runner import DcpGreyboxMixin
  ```

- 公共模块使用描述性名称，不用测试脚本名，例如：
  - `runner.py`：注册测试公共入口、配置加载、运行器
  - `server_runner.py`：服务启动和停止、请求、结果比较
  - `tiny_model.py`：小模型 checkpoint 生成
  - `equivalence.py` 等：具体机制实现
- 不在公共模块中放 `register_npu_ci`、`Test*` 类或测试入口。
- 测试文件不保存大段实现逻辑，只保留用例类、注册和断言入口。

## 5. 命名规范

- 测试文件名统一 `test_npu_<特性>_<行为>.py`。
- 测试类名统一 `TestNPU<Feature><Behavior>`。
- 测试方法名直接说明验证行为，不使用内部编号或代号。
- 用例实现脚本、公共方法、结果名和错误信息不要使用 `g1`、`g2` 这类只有内部人员理解的代号；使用"等价性""投机解码""注意力数据并行""预填充与解码分离"等语义名称。
- 配置项尽量使用语义化 key；兼容旧配置的别名可以保留，但新配置使用新 key。

## 6. 配置与模型

- 模型来源优先使用 `sglang.test.ascend` 中已有的模型常量或实际 NPU CI 缓存。
- 需要固定随机权重小模型时：
  - 生成脚本放公共包中（`tiny_model.py`）；
  - 配置示例放公共包中（`config.example.json`）；
  - 本地配置文件不提交，运行时通过环境变量指定；
  - 比较同一特性的不同配置时不要使用会随参数形状变化的 dummy 权重，除非能保证权重完全一致。
- 灰盒缺失本地配置时使用 `skipTest` 并说明缺少的环境变量或模型，不在 CI 中伪造路径。
- 灰盒覆盖机制，不要求强行复刻 32 卡或多节点的真实拓扑；真实拓扑、量化、精度和性能仍由整机验收覆盖。

## 7. 检查点与用例一一对应

| 规则 | 怎么查 |
|---|---|
| 汇总表每一行都有用例，或在"差异/缺口"里写明未实现的原因 | 脚本 |
| 每个用例文件至少被一行引用，没有孤儿文件 | 脚本 |
| 用例路径在仓库里存在，位于 `test/registered/npu/` 下，文件名以 `test_npu_` 开头 | 脚本 |
| suite 和级别一致：L1 用 `extra-b-test-*`，L2 用 `nightly-test-*` 且 `nightly=True` | 脚本 |
| suite 的卡数和汇总表的卡数一致 | 脚本 |
| 脚本、结果名、报错信息里没有编号或代号 | 脚本 |
| 每行的判据在用例里能找到对应断言：阈值、比较对象、报错文本 | 人工逐行核对 |
| 用例里多做的检查（汇总表没写）在"差异/缺口"里写明 | 人工逐行核对 |

```
python .agents/skills/npu-testcase-standards/scripts/check_case_mapping.py feature-analysis/<特性>/summary.md
```

加 `--strict` 时，"未登记"的行也算不通过，用于阶段 2 收尾。

## 8. 提交前校验

- 对修改的测试文件运行 `py_compile`。
- 对测试文件运行 `scripts/lint/check_test_anti_patterns.py`。
- 用 `ci_register.collect_tests(...)` 确认 NPU suite 注册项。
- 校验测试文件都以 `test_npu_` 开头，且测试目录没有多余子目录或脚本。
- 在 NPU 或对应 NPU CI 上实际运行并校准 `est_time`。
- 除非明确要求，不修改已有 E2E 用例和工作流；新能力优先以独立注册测试落地。

## 参考

- DCP 的目录和专项约束：`references/dcp.md`。
- 检查点设计：`../feature-test-analysis/SKILL.md`。
- 执行和报告：`../npu-test-runner/SKILL.md`。
