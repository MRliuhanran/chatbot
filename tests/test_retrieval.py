"""轴 F：RRF / 父块去重 / 重排与嵌入契约 / 查询缓存（桩服务，无真实模型）。"""
from __future__ import annotations

import asyncio

import httpx
import pytest


def test_rrf_weights_and_tiebreak(chatbot_mod):
    """两通道加权求和；同分按**首次出现序**稳定（不是字典序）。"""
    rankings = [
        ("dense", [1, 2], 1.0),
        ("sparse", [2, 1], 1.0),
    ]
    out = chatbot_mod.weighted_rrf(rankings, k=60)
    assert [doc for doc, _s, _r in out] == [1, 2]      # 两者同分，首次出现序 1 在前
    out2 = chatbot_mod.weighted_rrf([("dense", [1, 2], 1.0), ("sparse", [2, 1], 0.0)], k=60)
    assert [doc for doc, _s, _r in out2] == [1, 2]     # 零权通道不改变序


def test_rrf_limit(chatbot_mod):
    out = chatbot_mod.weighted_rrf([("dense", [5, 4, 3, 2, 1], 1.0)], k=60, limit=3)
    assert [d for d, _s, _r in out] == [5, 4, 3]


def test_dedup_by_parent_keeps_first(chatbot_mod):
    cands = [
        {"id": "a1", "parent_id": "p1"},
        {"id": "a2", "parent_id": "p1"},
        {"id": "b1", "parent_id": "p2"},
        {"id": "c1"},                       # 无 parent_id → 回退 parent_text/ id
    ]
    kept, folded = chatbot_mod.dedup_candidates_by_parent(cands)
    assert [c["id"] for c in kept] == ["a1", "b1", "c1"]
    assert [c["id"] for c in folded] == ["a2"]


def _async(fn):
    return asyncio.run(fn())


def test_rerank_returns_all_scores_topk(stub_chatbot):
    """契约：服务端给回**全部**候选分数，客户端排序截 top_k。"""
    async def _go():
        async with httpx.AsyncClient() as http:
            return await stub_chatbot._async_rerank(http, "问题", ["a", "b", "c"], 2)

    ranked, tok = _async(_go)
    assert [i for i, _s in ranked] == [0, 1]
    assert tok is None


def test_rerank_contract_violation_raises(stub, stub_chatbot):
    """少给一条分数 = 静默改序，必须抛错而不是按子集排序。"""
    stub.handler.rerank_drop = 1

    async def _go():
        async with httpx.AsyncClient() as http:
            return await stub_chatbot._async_rerank(http, "问题", ["a", "b"], 2)

    with pytest.raises(RuntimeError):
        _async(_go)


def test_embed_model_mismatch_raises(stub, stub_chatbot):
    """服务端自报 model 名与配置不一致 → 静默换空间，必须抛错。"""
    stub.handler.embed_model_override = "some-other-model"

    async def _go():
        async with httpx.AsyncClient() as http:
            return await stub_chatbot._async_embed_query(http, "问题")

    with pytest.raises(RuntimeError):
        _async(_go)


def test_http_embeddings_count_mismatch_raises(stub, stub_chatbot):
    stub.handler.embed_drop = 1
    with pytest.raises(RuntimeError):
        stub_chatbot.http_embeddings(["a", "b"])


def test_query_cache_is_process_singleton(chatbot_mod):
    """缓存本体必须是进程级单例（模块变量在 Streamlit 下每轮归零）。"""
    c1 = chatbot_mod._query_cache()
    c2 = chatbot_mod._query_cache()
    assert c1 is c2
    assert chatbot_mod._query_cache_lock() is chatbot_mod._query_cache_lock()
