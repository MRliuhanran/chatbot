"""轴 G：图谱第三路（真实 Kùzu 只读；global 终止是 2026-11-22 死循环的回归钉）。"""
from __future__ import annotations

import time

import pytest


def test_global_mode_terminates(chatbot_mod):
    """无实体命中的通用提问走 global 轮转取点，必须有限时间返回（旧实现死循环）。"""
    backend = chatbot_mod._graph_backend()
    plan = chatbot_mod._GraphPlan("global", "这个知识库讲的是什么？", (), None)
    t0 = time.perf_counter()
    ranking = backend.rank(plan)
    assert time.perf_counter() - t0 < 5.0
    assert ranking.error is None
    assert len(ranking.hits) <= chatbot_mod.GRAPH_TOP_K


def test_global_small_pool_returns_partial(chatbot_mod):
    """社区点位不足 GRAPH_TOP_K 时返回已有条数，而不是补空/死转。"""
    backend = chatbot_mod._graph_backend()
    plan = chatbot_mod._GraphPlan("global", "整体脉络如何", (), None)
    ranking = backend.rank(plan)
    assert ranking.error is None
    assert 0 <= len(ranking.hits) <= chatbot_mod.GRAPH_TOP_K


def test_local_mode_hits_capped(chatbot_mod):
    backend = chatbot_mod._graph_backend()
    plan = backend.plan("毛泽东")
    assert plan is not None and plan.mode in ("local", "hybrid")
    ranking = backend.rank(plan)
    assert ranking.error is None and len(ranking.hits) <= chatbot_mod.GRAPH_TOP_K


def test_missing_graph_raises(chatbot_mod, monkeypatch, tmp_path):
    """Graph 必选：库缺失必须抛 GraphUnavailableError（不是返回 None）。"""
    monkeypatch.setattr(chatbot_mod, "GRAPH_DB", str(tmp_path / "nope.kuzu"))
    chatbot_mod._graph_reset()
    try:
        with pytest.raises(chatbot_mod.GraphUnavailableError):
            chatbot_mod._graph_backend()
    finally:
        chatbot_mod._graph_reset()


def test_chunks_meta_falls_back_to_json_without_db(chatbot_mod, monkeypatch, tmp_path):
    """容器不带 chunks.db：meta 必须能从同代 chunks.meta.json 读回（2026-11-27 远程实证）。"""
    meta_json = tmp_path / "chunks.meta.json"
    meta_json.write_text('{"fingerprint": "deadbeefdeadbeef"}', encoding="utf-8")
    monkeypatch.setattr(chatbot_mod, "CHUNKS_DB", str(tmp_path / "missing.db"))
    monkeypatch.setattr(chatbot_mod, "CHUNKS_META_JSON", str(meta_json))
    assert chatbot_mod.chunks_meta_read()["fingerprint"] == "deadbeefdeadbeef"


def test_chunks_meta_none_when_db_and_json_missing(chatbot_mod, monkeypatch, tmp_path):
    """库与 JSON 都没有 → None（Graph 打开继续 fail-closed，不静默放行）。"""
    monkeypatch.setattr(chatbot_mod, "CHUNKS_DB", str(tmp_path / "missing.db"))
    monkeypatch.setattr(chatbot_mod, "CHUNKS_META_JSON", str(tmp_path / "missing.json"))
    assert chatbot_mod.chunks_meta_read() is None


def test_graph_opens_without_chunks_db(chatbot_mod, monkeypatch, tmp_path):
    """镜像按设计不带 chunks.db；Graph 打开必须回退 chunks.meta.json 而不是拒绝加载。"""
    monkeypatch.setattr(chatbot_mod, "CHUNKS_DB", str(tmp_path / "missing.db"))
    chatbot_mod._graph_reset()
    try:
        backend = chatbot_mod._graph_backend()
        assert backend is not None
        assert backend.epoch
    finally:
        chatbot_mod._graph_reset()


def test_breaker_trips_and_recovers(chatbot_mod, monkeypatch):
    """连续失败到阈值 → 打开；冷却到期自动半开；ok() 清零失败计数（不提前关闸）。"""
    monkeypatch.setattr(chatbot_mod, "GRAPH_BREAKER_COOLDOWN_S", 0.2)
    breaker = chatbot_mod._GraphBreaker()
    tripped = False
    for _ in range(chatbot_mod.GRAPH_BREAKER_FAILS):
        tripped = breaker.fail()
    assert tripped is True and breaker.allow() is False
    time.sleep(0.25)
    assert breaker.allow() is True          # 冷却到期→半开
    breaker.ok()
    assert breaker.fail() is False          # 计数已清零：单次失败不再立刻熔断
