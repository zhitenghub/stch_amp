# 整理验证记录

日期：2026-09-12。

- `run_generation.sh` 通过 Bash 语法检查；`--check` 校验通过。
- 历史生成配置一致；4 个历史源码指纹、6 个主模型指纹以及性质元数据和支持集匹配。详情见 `verification.json`。
- 在本目录下使用现有 `iter` 环境，禁用 GPU、字节码及 pytest 缓存，对快照运行 `test_config_io.py`、`test_candidate_selection.py`、`test_generation_pipeline.py`、`test_gen_iter.py`、`test_train.py`：**72 passed in 4.43s**。
- 核实 `amp_iterative_gen` 导入来自本目录内的快照；初始 VAE 输入指向原权重，输出解析至本目录新的 `runs/` 子目录。
- 没有执行全量生成、重新训练或 GPU 端到端复现。测试通过不代表已逐条复现历史候选。
