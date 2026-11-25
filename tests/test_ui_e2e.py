"""轴 E：真 AppTest 跑整脚本（真 Qdrant/图库 + 桩 infinity/Ollama），覆盖 UI 全链路。"""
from __future__ import annotations

import pytest

APP = "/Users/liuhranran/Documents/pycode/chatbot/chatbot.py"


@pytest.fixture()
def ui_env(stub, monkeypatch):
    """把环境指向桩服务；chatbot.py 的 load_dotenv(override=False) 不会覆盖已有 env。"""
    stub.reset_chat()
    monkeypatch.setenv("RAG_EMBED_BACKEND", "http")
    monkeypatch.setenv("RAG_RERANK_BACKEND", "http")
    monkeypatch.setenv("RAG_EMBED_URL", f"{stub.base}/v1")
    monkeypatch.setenv("RAG_RERANK_URL", f"{stub.base}/v1")
    monkeypatch.setenv("OLLAMA_BASE_URL", stub.base)
    monkeypatch.setenv("RAG_PREWARM_ON_TURN", "0")
    monkeypatch.setenv("RAG_QUERY_CACHE_TTL", "0")
    monkeypatch.setenv("RAG_LOGIN_ENABLED", "0")
    return stub


def _app_test():
    from streamlit.testing.v1 import AppTest  # 只在 UI 测试需要
    return AppTest.from_file(APP, default_timeout=180)


def test_ui_turn_end_to_end(ui_env):
    """一次完整问答：状态条走完、答案流进页面、无异常、入会话历史。"""
    at = _app_test()
    at.run()
    assert [str(e.value) for e in at.exception] == []
    at.chat_input[0].set_value("这个知识库讲的是什么？").run()

    assert [str(e.value) for e in at.exception] == []
    # 状态条是**瞬时元素**：完成后折叠、下一次 rerun 后按历史重绘就消失（设计如此），
    # 因此不在这里断言它必须存在（否则测试结果取决于 AppTest 有没有多跑一轮 rerun）。
    # 它的文案/终态语义由 test_core 的 _stream_reply 假 status 用例确定性覆盖。
    text = "\n".join(m.value for m in at.markdown if m.value)
    assert "你好" in text
    msgs = at.session_state["messages"]
    assert len(msgs) == 2 and msgs[1]["role"] == "assistant" and "你好" in msgs[1]["content"]


def test_ui_generation_error_is_visible_and_not_stored(ui_env):
    """生成失败：错误可见、答案不入历史、user 提问回滚（不留下孤儿轮）。"""
    ui_env.reset_chat([{"error": "boom"}])
    at = _app_test()
    at.run()
    at.chat_input[0].set_value("会失败的问题").run()

    assert [str(e.value) for e in at.exception] == []
    errors = [e.value for e in at.error]
    assert any("boom" in str(e) for e in errors), errors
    assert at.session_state["messages"] == []


def test_ui_window_truncation_path_does_not_crash(ui_env):
    """窗口被压到 1024 token：资料必须整条让位/前缀截断，而不是撞硬上界自崩。"""
    ui_env.handler.ctx_length = 1024
    at = _app_test()
    at.run()
    at.chat_input[0].set_value("这个知识库讲的是什么？").run()
    assert [str(e.value) for e in at.exception] == []
    text = "\n".join(m.value for m in at.markdown if m.value)
    assert "你好" in text


def test_ui_length_truncation_warns_and_keeps_history(ui_env):
    """done_reason=length：必须弹"被 num_predict 截断"，且这轮仍算成功并入历史。"""
    ui_env.reset_chat([
        {"model": "stub", "created_at": "2026-01-01T00:00:00Z",
         "message": {"role": "assistant", "content": "半句"}, "done": False},
        {"model": "stub", "created_at": "2026-01-01T00:00:00Z",
         "message": {"role": "assistant", "content": ""},
         "done": True, "done_reason": "length", "eval_count": 2,
         "eval_duration": 1_000_000, "prompt_eval_duration": 1_000_000},
    ])
    at = _app_test()
    at.run()
    at.chat_input[0].set_value("会被截断的问题").run()
    assert [str(e.value) for e in at.exception] == []
    assert any("截断" in str(w.value) for w in at.warning), [w.value for w in at.warning]
    assert len(at.session_state["messages"]) == 2


def test_ui_empty_answer_is_visible_and_not_stored(ui_env):
    """done 但零正文（思维链吃光预算的典型收场）：必须显眼告警且不入历史。"""
    ui_env.reset_chat([
        {"model": "stub", "created_at": "2026-01-01T00:00:00Z",
         "message": {"role": "assistant", "content": ""},
         "done": True, "done_reason": "stop", "eval_count": 0,
         "eval_duration": 1_000_000, "prompt_eval_duration": 1_000_000},
    ])
    at = _app_test()
    at.run()
    at.chat_input[0].set_value("空答案问题").run()
    assert [str(e.value) for e in at.exception] == []
    assert any("没有产出任何正文" in str(w.value) for w in at.warning), [w.value for w in at.warning]
    assert at.session_state["messages"] == []


def test_ui_embed_contract_mismatch_fails_closed(ui_env):
    """嵌入服务自报模型名不符：检索必须 fail-closed，页面报错且回滚提问。"""
    ui_env.handler.embed_model_override = "some-other-model"
    at = _app_test()
    at.run()
    at.chat_input[0].set_value("契约不匹配的问题").run()
    assert [str(e.value) for e in at.exception] == []
    assert [e.value for e in at.error], "契约不匹配却没有页面错误"
    assert at.session_state["messages"] == []



def test_ui_think_gate_drops_thinking_when_disabled(ui_env, monkeypatch):
    """RAG_THINK=0：模型仍吐思维链时必须**丢弃**（生产端唯一闸门），页面只见正文。"""
    monkeypatch.setenv("RAG_THINK", "0")
    ui_env.reset_chat([
        {"model": "stub", "created_at": "2026-01-01T00:00:00Z",
         "message": {"role": "assistant", "thinking": "这是思维链"}, "done": False},
        {"model": "stub", "created_at": "2026-01-01T00:00:00Z",
         "message": {"role": "assistant", "content": "正文答案"}, "done": False},
        {"model": "stub", "created_at": "2026-01-01T00:00:00Z",
         "message": {"role": "assistant", "content": ""},
         "done": True, "done_reason": "stop", "eval_count": 2,
         "eval_duration": 1_000_000, "prompt_eval_duration": 1_000_000},
    ])
    at = _app_test()
    at.run()
    at.chat_input[0].set_value("思维链闸门问题").run()
    assert [str(e.value) for e in at.exception] == []
    text = "\n".join(m.value for m in at.markdown if m.value)
    assert "正文答案" in text
    assert "这是思维链" not in text

