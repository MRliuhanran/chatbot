"""并发轴：多个会话线程同时检索 —— 进程级查询缓存 + 线程本地 HTTP 客户端的竞态面。

为什么必须是端到端而不是单测：竞态只在**同一个进程里两个 Streamlit 会话线程**同时走
hypothesis 时才出现（缓存锁、线程本地 ollama/httpx 客户端、sparse 租借池）。这里用真
RAGEngine + 真 Qdrant + 桩 embeddings/rerank，4 线程 × 2 轮打同一查询。
"""
from __future__ import annotations

import threading


def test_parallel_hybrid_search_same_query(stub, stub_chatbot):
    """4 个线程同时检索同一查询：结果逐条一致、无异常（缓存锁/租借池不串味）。"""
    engine = stub_chatbot.get_engine()
    query = "并发检索一致性探针-毛泽东"
    results: list[list] = []
    errors: list[BaseException] = []
    barrier = threading.Barrier(4)

    def _worker():
        try:
            barrier.wait(timeout=30)
            out = engine.hybrid_search(query, top_k=5)
            results.append([r["id"] for r in out])
        except BaseException as exc:   # 线程里必须把异常带回主线程（否则只打印在 stderr）
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)

    assert not errors, [f"{type(e).__name__}: {e}" for e in errors]
    assert len(results) == 4, "有线程没跑完（死锁？）"
    first = results[0]
    for row in results[1:]:
        assert row == first, f"并发结果不一致: {results}"
    assert first, "并发检索零命中"


def test_parallel_turns_do_not_break_ledger(chatbot_mod, monkeypatch):
    """两个线程各跑一轮 run_turn（纯编排）：台账各写各的、不抛异常。"""
    rows: list[dict] = []
    lock = threading.Lock()

    def _record(fields):
        with lock:
            rows.append(fields)

    monkeypatch.setattr(chatbot_mod, "_prewarm_generation", lambda *_a, **_k: None)
    monkeypatch.setattr(chatbot_mod, "record_turn_stats", _record)
    monkeypatch.setattr(chatbot_mod, "otel_emit_turn", lambda *_a, **_k: None)

    class _E:
        def hybrid_search(self, query, top_k=None, source=None, timing=None):
            return [{"id": "c1", "point_id": 1, "child_text": query, "parent_text": query,
                     "source": "书一", "contextual_text": query, "rerank_score": 0.5,
                     "parent_id": "p1", "chunk_index": 1, "total_chunks": 1}]

    def _chat(_msgs, **_k):
        yield "delta", "答"
        yield "done", {"done_reason": "stop", "eval_count": 1, "prompt_eval_count": 1,
                       "eval_duration": 1_000_000, "prompt_eval_duration": 1_000_000}

    errors: list[BaseException] = []

    def _turn(i):
        try:
            list(chatbot_mod.run_turn(_E(), f"问题{i}", [], num_ctx=8192, chat=_chat))
        except BaseException as exc:   # 同上：跨线程收集
            errors.append(exc)

    threads = [threading.Thread(target=_turn, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)

    assert not errors, [f"{type(e).__name__}: {e}" for e in errors]
    assert len(rows) == 2 and all(r["status"] == "done" for r in rows)
