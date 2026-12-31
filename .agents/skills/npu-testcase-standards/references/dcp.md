# DCP 专项

DCP 灰盒用例的目录和约束。通用规范见 `../SKILL.md`。

## 目录

- 注册用例：`test/registered/npu/basic_function/parallel_strategy/context_parallelism/test_npu_dcp_*.py`
- 公共代码：`python/sglang/test/ascend/context_parallelism/`，含 `__init__.py`、`runner.py`、`server_runner.py`、`model_config.py`、`tiny_model.py`、`config.example.json`
- 本地配置：环境变量 `DCP_GREYBOX_CONFIG` 指向 `config.json`；未设置时注册入口跳过该灰盒 suite

## 约束

- `--dcp-size 4` 需要至少 4 个 NPU rank；2 卡用例只能覆盖 `--dcp-size 2`。
- NPU 不支持 DCP 与 HiCache 同开，不新增 DCP + HiCache 组合用例；DCP 灰盒里的 KV CPU 拷贝用例不代表 HiCache。
- 比较 DCP 的不同配置时，两台服务读同一份固定权重的小模型；dummy 权重的取值随参数形状变化，不能用于对照。
