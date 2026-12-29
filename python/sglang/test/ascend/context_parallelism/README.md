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

## 文件

- `server_runner.py`：公共的配置读取、启动/停止服务、请求、结果比较方法。
- `tiny_model.py`：从真实模型 config 生成缩小后的随机权重 checkpoint。
- `equivalence.py`：DCP 大小 1 与 2 的输出等价、图重放/逐算子、查询投影复制。
- `speculative.py`：投机解码开/关一致性。
- `dp_attention.py`：DCP 与注意力数据并行开关对比。
- `kv_cpu_copy.py`：DCP KV 池 CPU 拷贝/写回往返（非 HiCache 组合）。
- `pd_separation.py`：预填充/解码分离。
- `kimi_k31.py`：Kimi-K3.1 索引分片。
- `extend_paths.py`：扩展阶段查询路径与键值收集路径。
- `retraction.py`：回收后重算。
