# feature-analysis

NPU 特性灰盒测试的分析产物。每个特性一个目录，目录名用特性名。

| 路径 | 内容 |
|---|---|
| `<特性>/summary.md` | 测试点汇总表。阶段 1 的产物，格式见 `.agents/skills/feature-test-analysis/examples/dcp/summary.md` |
| `<特性>/checkpoints.md` | 每条检查点的七段说明、术语和定位工具。此前完整分析的产物 |
| `<特性>/*.png` | 原理图和交互图。仓库的 `.gitignore` 忽略 `*.png`，只在本地 |
| `tools/` | 画图脚本，只在本地 |
| `archive/` | 历史材料，只作留档，见 `archive/README.md` |

流程和规范见 `.agents/skills/npu-feature-greybox-test/SKILL.md`。
