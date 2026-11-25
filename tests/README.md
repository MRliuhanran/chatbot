# 端到端测试矩阵（正交 · 最少 · 快）

一次只测一个风险轴；每个轴只留"能独立失败"的那几条用例（重复覆盖一律不加）。

| 轴 | 风险 | 用例 |
|---|---|---|
| A 事件合同 | 事件乱序/错类/重复 done 被静默吞掉 | `test_core.py::test_event_*` |
| B 台账口径 | 首字/正文首字/换页税混算 → 归因错 | `test_core.py::test_ttft_*`、`test_ledger_error_status` |
| C token 预算 | 越窗自崩、历史留半轮、提问被整条删 | `test_core.py::test_cut_*`、`test_history_*`、`test_prompt_*` |
| D 入史判据 | 失败/空答被写进历史、重复提问 | `test_core.py::test_answer_is_good`、`test_stream_reply_stop` |
| E UI 全链路 | 页面空白/错误不可见/状态条不收尾 | `test_ui_e2e.py`（真 AppTest + 桩模型服务） |
| F 检索契约 | 重排少给分数、嵌入换模型还继续检索 | `test_retrieval.py` |
| G 图谱通道 | global 死循环（已修回归钉）、缺图静默 | `test_graph.py` |
| H 配置/编排 | 死键、帮助截断、编排调用已删子命令 | `test_config_cli.py` |
| I 真实全链路 | 四组件串起来才暴露的错 | `test_live_e2e.py`（`-m slow`） |

## 跑法

```bash
python3 -m pytest tests/ -q                 # 全套（含 1 条真实全链路，约 60~90s）
python3 -m pytest tests/ -q -m "not slow"   # 只跑快集（无真实模型，约 20s）
python3 -m pytest tests/test_ui_e2e.py -q   # 只跑 UI 端到端
```

依赖：桩服务用 `tests/conftest.py` 里的进程内 HTTP server 顶替 infinity + Ollama；
Qdrant 与 Kùzu 图库用**真的**（本机 `./start.sh start` 后即可跑 UI/真实链路用例）。
