# NPU DCP 灰盒用例

本目录保存低成本 DCP 机制回归实现、公共方法和 tiny checkpoint 生成工具；
注册用例位于 `test/registered/npu/basic_function/parallel_strategy/context_parallelism/test_npu_dcp_*.py`。

## 前置条件

1. NPU 机器可运行 `python -m sglang.launch_server`。
2. 已按 `tiny_model.py` 生成固定权重的小模型。
3. 准备配置文件：

```bash
cp config.example.json config.json
# 填写 cards、cards_4、work_dir 和 tiny_*_dir
```

运行 NPU 测试时通过环境变量指定配置：

```bash
export DCP_GREYBOX_CONFIG=/path/to/config.json
python -m pytest \
  test/registered/npu/basic_function/parallel_strategy/context_parallelism/test_npu_dcp_equivalence.py \
  -v
```

未设置 `DCP_GREYBOX_CONFIG` 时，注册入口会跳过该灰盒 suite，避免在 CI 中
使用不存在的模型目录或伪造权重。

每个注册用例的启动、请求、比较和断言直接写在各自的
`test/registered/npu/basic_function/parallel_strategy/context_parallelism/test_npu_dcp_*.py` 中，
可复用的方法、fixture 和构造器放在本目录的公共文件中。
每个用例的检查结果仍写入 `work_dir/results/*.json`。

## 文件

- `runner.py`：`DcpGreyboxMixin`，读取 `DCP_GREYBOX_CONFIG`、跳过未满足的前置条件，
  并把检查结果转成 unittest 的通过/失败。
- `server_runner.py`：公共的配置读取、设备映射、服务/router/mooncake 启停、请求、结果比较方法。
- `model_config.py`：公共的小模型配置结构检查（Kimi-K3.1 索引分片、extend query 路径）。
- `tiny_model.py`：从真实模型 config 生成缩小后的随机权重 checkpoint。
