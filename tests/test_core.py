"""轴 A/B/C/D：事件合同、台账口径、token 预算、入史判据（无网络）。"""
from __future__ import annotations

import time

import pytest

EV = {"retrieval": "retrieval", "thinking": "thinking", "delta": "delta", "error": "error", "done": "done"}


# ── 轴 A：事件合同 ─────────────────────────────────────────────────────────────
def test_event_chunk_contract(chatbot_mod):
    """thinking/delta 顺序流出、done 只记一次、error 不流出正文。"""
    ledger = {"thinking": [], "answer": [], "error": [], "done": {}}
    events = [("thinking", "想"), ("delta", "答"), ("error", "炸"), ("done", {"done_reason": "stop"})]
    out = list(chatbot_mod._stream_chunks(iter(events), ledger))
    assert out == ["想", "答"]            # error 不当正文
    assert ledger["thinking"] == ["想"] and ledger["answer"] == ["答"]
    assert ledger["error"] == ["炸"] and ledger["done"] == {"done_reason": "stop"}


def test_event_unknown_kind_raises(chatbot_mod):
    """词表外事件必须当场抛错（兜底会把"分叉"伪装成正常结尾）。"""
    ledger = {"thinking": [], "answer": [], "error": [], "done": {}}
    with pytest.raises(RuntimeError):
        list(chatbot_mod._stream_chunks(iter([("bogus", "x")]), ledger))


def test_event_second_retrieval_raises(chatbot_mod):
    """RETRIEVAL 只能由消费方先取走；流里再来一次 = 契约被绕过。"""
    ledger = {"thinking": [], "answer": [], "error": [], "done": {}}
    with pytest.raises(RuntimeError):
        list(chatbot_mod._stream_chunks(iter([("retrieval", {})]), ledger))


def test_event_duplicate_done_last_wins(chatbot_mod, capsys):
    """重复 done 只告警、不崩；台账取最后一份（生产方违约形态）。"""
    ledger = {"thinking": [], "answer": [], "error": [], "done": {}}
    list(chatbot_mod._stream_chunks(iter([("done", {"a": 1}), ("done", {"a": 2})]), ledger))
    assert ledger["done"] == {"a": 2}


# ── 轴 B：台账口径 ───────────────────────────────────────────────────────────
def _fake_engine(results):
    class _E:
        def hybrid_search(self, query, top_k=None, source=None, timing=None):
            if timing is not None:
                timing["total"] = (0.0, 0.001)
            return list(results)
    return _E()


def _result(i=1, text="资料正文"):
    return {
        "id": f"c{i}", "point_id": i, "child_text": text, "parent_text": text,
        "source": "书一", "contextual_text": text, "rerank_score": 0.9 - i * 0.01,
        "parent_id": f"p{i}", "chunk_index": 1, "total_chunks": 2,
    }


def test_ttft_counts_first_chunk_including_thinking(chatbot_mod, monkeypatch):
    """ttft = 首个**任何类型**块（思维链也算）；content_first 只算正文。"""
    rows = []
    monkeypatch.setattr(chatbot_mod, "_prewarm_generation", lambda *_a, **_k: None)
    monkeypatch.setattr(chatbot_mod, "record_turn_stats", rows.append)
    monkeypatch.setattr(chatbot_mod, "otel_emit_turn", lambda *_a, **_k: None)

    def chat(_msgs, *, num_ctx=None, num_predict=None):
        yield "thinking", "想"
        time.sleep(0.03)
        yield "delta", "答"
        yield "done", {"done_reason": "stop", "eval_count": 2, "prompt_eval_count": 5,
                       "eval_duration": 1_000_000_000, "prompt_eval_duration": 10_000_000}

    got = list(chatbot_mod.run_turn(_fake_engine([_result()]), "问题", [], num_ctx=8192, chat=chat))
    assert got[0][0] == "retrieval"
    f = rows[-1]
    assert f["ttft_s"] is not None and f["content_first_s"] is not None
    assert f["content_first_s"] >= f["ttft_s"] + 0.02     # 中间那 30ms 属于思维链
    assert f["paged_in_ms"] >= 0                          # 换页税不为负
    assert f["status"] == "done" and f["answer_chars"] == 1


def test_ledger_error_status_on_error_event(chatbot_mod, monkeypatch):
    """error 事件：status=error、无 done、answer 不入史判据。"""
    rows = []
    monkeypatch.setattr(chatbot_mod, "_prewarm_generation", lambda *_a, **_k: None)
    monkeypatch.setattr(chatbot_mod, "record_turn_stats", rows.append)
    monkeypatch.setattr(chatbot_mod, "otel_emit_turn", lambda *_a, **_k: None)

    def chat(_msgs, **_k):
        yield "delta", "半"
        yield "error", "炸了"

    list(chatbot_mod.run_turn(_fake_engine([_result()]), "问题", [], num_ctx=8192, chat=chat))
    assert rows[-1]["status"] == "error" and rows[-1]["error"] == "炸了"
    assert chatbot_mod.answer_is_good("炸了", {}, "半") is False


# ── 轴 C：token 预算 ─────────────────────────────────────────────────────────
def test_cut_to_tokens_edges(chatbot_mod):
    assert chatbot_mod._cut_to_tokens("abc", 0) == ""
    assert chatbot_mod._cut_to_tokens("abc", -5) == ""
    assert chatbot_mod._cut_to_tokens("abc", 100) == "abc"
    cut = chatbot_mod._cut_to_tokens("一二三四五六七八九十" * 20, 20)
    assert chatbot_mod.estimate_tokens(cut) <= 20 + 2


def test_history_truncation_drops_whole_turns(chatbot_mod):
    """超预算按整轮淘汰：不会留下"半个提问+半个回答"。"""
    msgs = [
        {"role": "user", "content": "问一" * 50}, {"role": "assistant", "content": "答一" * 50},
        {"role": "user", "content": "问二" * 50}, {"role": "assistant", "content": "答二" * 50},
    ]
    budget = chatbot_mod.estimate_tokens(msgs[-2]["content"]) + chatbot_mod.estimate_tokens(msgs[-1]["content"]) + 5
    dropped, _trunc, _user = chatbot_mod._truncate_history_to_budget(msgs, budget)
    assert dropped >= 2 and msgs and msgs[0]["role"] == "user"


def test_history_orphan_assistant_removed(chatbot_mod):
    msgs = [{"role": "assistant", "content": "孤儿"}, {"role": "user", "content": "问"}]
    chatbot_mod._truncate_history_to_budget(msgs, 10**6)
    assert [m["role"] for m in msgs] == ["user"]


def test_prompt_hard_cap_never_exceeded(chatbot_mod):
    """整条 prompt 估算 token 恒 ≤ input_cap（含超长资料 + 超长提问）。"""
    ctx_blocks = [f"资料{i}" * 200 for i in range(5)]
    gen = chatbot_mod.build_generation_messages(
        "", [], "提问" * 300, context="\n\n".join(ctx_blocks),
        context_blocks=ctx_blocks, max_history_tokens=10**6, input_cap=600,
    )
    assert chatbot_mod.message_tokens(gen["messages"]) <= 600
    assert gen["messages"][-1]["role"] == "user" and gen["messages"][-1]["content"]


def test_prompt_strips_duplicate_current_query(chatbot_mod):
    """调用方把本轮提问塞进 history（甚至多份）时必须剥干净。"""
    hist = [{"role": "user", "content": "老问题"}, {"role": "assistant", "content": "老答案"},
            {"role": "user", "content": "新问题"}, {"role": "user", "content": "新问题"}]
    gen = chatbot_mod.build_generation_messages("", hist, "新问题", max_history_tokens=10**6, input_cap=8192)
    contents = [m["content"] for m in gen["messages"]]
    assert contents.count("新问题") == 1


# ── 轴 D：入史判据 ──────────────────────────────────────────────────────────
def test_answer_is_good_truth_table(chatbot_mod):
    assert chatbot_mod.answer_is_good("", {"done_reason": "stop"}, "答案") is True
    assert chatbot_mod.answer_is_good("报错", {"done_reason": "stop"}, "答案") is False
    assert chatbot_mod.answer_is_good("", {}, "答案") is False
    assert chatbot_mod.answer_is_good("", {"done_reason": "stop"}, "   ") is False


def test_stream_reply_stop_reraises_and_marks_status(chatbot_mod, monkeypatch):
    """用户点 Stop：控制异常必须原样上抛（否则"停"会变成"继续跑完"），状态条尽力收尾。"""
    import streamlit as st

    class _Status:
        def __init__(self):
            self.updates = []

        def update(self, **kw):
            self.updates.append(kw)

    class _Stop(BaseException):
        pass

    def _boom(_stream):
        raise _Stop()

    monkeypatch.setattr(st, "write_stream", _boom)
    status = _Status()
    events = iter([("delta", "半句话")])
    with pytest.raises(_Stop):
        chatbot_mod._stream_reply(events, status=status)
    assert any("已停止" in str(u.get("label", "")) for u in status.updates)



def test_memory_guard_emits_error_without_generation(chatbot_mod, monkeypatch):
    """内存触线：本轮直接产 EVENT_ERROR、不发请求（与「停止生成」同效）。"""
    monkeypatch.setattr(chatbot_mod, "_mem_over_line", lambda: "水位 99.0%")
    events = list(chatbot_mod.stream_chat([{"role": "user", "content": "问题"}], num_ctx=8192))
    assert len(events) == 1
    kind, payload = events[0]
    assert kind == chatbot_mod.EVENT_ERROR and "内存水位过高" in payload



def test_stream_reply_sets_phase_labels(chatbot_mod, monkeypatch):
    """状态条文案/终态：检索完→预填充→首字→完成，且输出字数按正文计。"""
    import streamlit as st

    class _Status:
        def __init__(self):
            self.updates = []

        def update(self, **kw):
            self.updates.append(kw)

    captured = {}

    def _write_stream(stream):
        captured["text"] = "".join(stream)

    monkeypatch.setattr(st, "write_stream", _write_stream)
    status = _Status()
    events = iter([("delta", "答"), ("done", {"done_reason": "stop"})])
    thinking, answer, err, done = chatbot_mod._stream_reply(events, status=status)
    labels = [str(u.get("label", "")) for u in status.updates]
    assert any("预填充" in x for x in labels)
    assert any("首字" in x and "完成" in x and "输出 1 字" in x for x in labels)
    assert (thinking, answer, err) == ("", "答", "") and done == {"done_reason": "stop"}



def test_postwarm_fires_after_turn(chatbot_mod, monkeypatch):
    """回答结束会排一次空闲预热（延迟可调到 0 做确定性验证）。"""
    called = []
    monkeypatch.setattr(chatbot_mod, "POSTWARM", True)
    monkeypatch.setattr(chatbot_mod, "POSTWARM_DELAY_S", 0.0)
    monkeypatch.setattr(chatbot_mod, "_warm_infinity_once", lambda: called.append(1))
    chatbot_mod._schedule_postwarm()
    for _ in range(100):
        if called:
            break
        time.sleep(0.02)
    assert called == [1]


def test_postwarm_cancelled_by_new_turn(chatbot_mod, monkeypatch):
    """新一轮开始后，尚未开跑的预热必须作废（不与新检索抢内存）。"""
    called = []
    monkeypatch.setattr(chatbot_mod, "POSTWARM", True)
    monkeypatch.setattr(chatbot_mod, "POSTWARM_DELAY_S", 0.15)
    monkeypatch.setattr(chatbot_mod, "_warm_infinity_once", lambda: called.append(1))
    chatbot_mod._schedule_postwarm()
    chatbot_mod._cancel_postwarm()      # 模拟"用户在预热开跑前又提问"
    time.sleep(0.4)
    assert called == []

