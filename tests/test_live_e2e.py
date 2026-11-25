"""真实全链路（真 Qdrant + 真 infinity + 真 Ollama + 真图库）——唯一的慢测试。

它存在的意义：桩服务证明了"编排/契约/UI"，但只有这条测试能证明
**四个真实组件串起来还能出字**（模型名、维度、prompt 装配、NDJSON 流、
台账落盘全是真路径）。默认跑一次；CI 无服务时用 -m "not slow" 跳过。
"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.slow


def test_live_turn_streams_and_records_ledger(chatbot_mod, monkeypatch):
    rows = []
    monkeypatch.setattr(chatbot_mod, "record_turn_stats", rows.append)
    monkeypatch.setattr(chatbot_mod, "otel_emit_turn", lambda *_a, **_k: None)
    monkeypatch.setattr(chatbot_mod, "_prewarm_generation", lambda *_a, **_k: None)
    # 关掉内存熔断：它测的是"机器还有没有余量"（8G 机器跑完前面用例后必然贴线），
    # 不是本用例要验的流契约。熔断本身用 test_core 的确定性用例单测（不打真实模型）。
    monkeypatch.setattr(chatbot_mod, "MEM_GUARD", False, raising=False)

    engine = chatbot_mod.get_engine()
    events = chatbot_mod.run_turn(engine, "毛泽东", [], num_ctx=chatbot_mod.model_context_window())
    first = chatbot_mod.first_retrieval(events)
    assert first["results"], "真实检索零命中（Qdrant/infinity 是否在线？）"
    kinds, chars = [], 0
    # 必须**耗尽**事件流：台账是在生成器收尾时写的（真实消费方 for 到流尽，
    # 不会在 done 处提前 break —— 提前 break 等于把台账吞掉）。
    for kind, payload in events:
        kinds.append(kind)
        if kind == "delta":
            chars += len(payload)
    assert "error" not in kinds, f"真实生成报错: {kinds}"
    assert "done" in kinds and chars > 0
    assert rows and rows[-1]["status"] == "done"
    assert rows[-1]["ttft_s"] is not None and rows[-1]["paged_in_ms"] is not None
