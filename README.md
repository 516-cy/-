# 工业产品多模态智能质检系统 · GYZZ

**03.2 源码预览** ｜ [37 项整改与验收清单](docs/roadmap.md) ｜ [问题讨论](https://github.com/516-cy/-/issues)

把 PCB 表面缺陷、铸件外观、圆件直径和水泵声音纳入同一工作台。联合检测使用铸件图像、圆件尺寸和泵声，在证据不足时转人工复核。当前配对为模拟数据，禁止用于生产放行。

## 先运行一个无需权重的例子

在项目根目录使用 Python 3.13。Windows PowerShell 下运行以下命令。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy opencv-python-headless Pillow
.\.venv\Scripts\python.exe demo.py
```

演示用合成圆周点拟合直径，图像和声音使用预设分类结果。名义直径 20 mm，公差 ±0.1 mm。

| 输入 | 输出 | 判定依据 |
| --- | --- | --- |
| 20 mm，外观和声音正常 | OK | 三项证据一致 |
| 20.2 mm，外观和声音正常 | NG | 直径超差 |
| 20 mm，外观正常、声音异常 | REVIEW | 两个模态冲突 |
| 20 mm，缺少声音 | REVIEW | 证据不足 |

## 本地工作台

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-station.txt
.\.venv\Scripts\python.exe -m src.api.launch --port 8876
```

访问 [联合检测](http://127.0.0.1:8876/station/) 或 [服务状态](http://127.0.0.1:8876/api/health)。按 Ctrl+C 停止。没有样本时列表为空，依赖模型和历史实验的操作不可用。

| 位置 | 内容 |
| --- | --- |
| src/vision、src/audio | 视觉特征、检测后处理、音频预处理 |
| station/measure.py、station/fusion.py | 标定、尺寸拟合、融合与复核规则 |
| station/agent.py、station/knowledge.py | 诊断流程、CLIP 二选一、知识检索及报告 |
| src/api、web | 本机 API 和工作台 |
| scripts、tests | 数据准备、实验和测试。部分脚本需要完整的内部交付目录 |

### 完整实验需要的本地资源

- 参考 [数据来源](configs/sources.json) 按各数据集使用条件取得数据，QC_DATA 指向含 D01 至 D05 子目录的根目录。
- QC_HOME 默认为项目根目录。完整环境应包含 models/ 下的任务模型和元数据、golden_test_set/manifest.jsonl 及对应样本、validation/synthetic_pairs.jsonl 和融合权重 models/pair.npz。
- 知识检索依赖 models/bge 与 models/clip 中的兼容 ONNX 权重、分词器和预处理配置。准备好资源后运行 `python -m station.knowledge` 生成本地索引。
- 真实相机测量仍需标定和量具核验。公开包不含训练数据、模型权重、原始工单、实测记录或本机运行环境。历史评测无法仅靠该源码包复现。

## 使用与反馈

本项目自有源码暂未授予开源许可。web/vendor 保留 Vue 和 ECharts 的原始许可及声明。第三方模型、数据和依赖适用各自条款。

反馈时请写明系统、Python 版本、运行命令、预期与实际输出。请勿提交密钥、个人信息或未获授权的生产资料。
