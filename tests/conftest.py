"""端到端测试夹具：一个进程内桩服务顶替 infinity + Ollama（真 Qdrant/图库不动）。

正交矩阵（一个测试只测一个风险轴，不重复）：
  轴 A 事件流：thinking→delta→done / error / 重复 done / 词表外事件
  轴 B 台账  ：ttft(首块含思维) / content_first / paged_in / tps
  轴 C 预算  ：历史整轮淘汰 / 资料整条让位 / 提问前缀截断 / 硬上界
  轴 D 会话  ：成功入史 / 失败回滚 / answer_is_good 真值表
  轴 E UI    ：首问端到端 / 生成失败可见 / 状态条阶段
  轴 F 检索  ：RRF 权重与 tie-break / 父块去重 / 重排契约 / 查询缓存键与 deepcopy
  轴 G 图谱  ：global 必终止（回归） / local 上限 / 缺图抛错 / 熔断
  轴 H 配置  ：config-audit / lint / usage / 探针 / 模型目录 fail-fast

慢测试（真实 infinity/ollama/qdrant 全链路）用 -m slow 单独跑。
"""
from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

# ── 测试与生产副作用隔离（2026-11-22 事故）─────────────────────────────────────
# 之前 UI 用例会把轮次台账写进 artifacts/turns.jsonl、日志写进 rag.log：实测一次全套
# 跑完多出 18 条 retrieval≈0.02s / prompt_eval=10 的**假轮次**，污染生产诊断数据。
# 这三个键在 import chatbot 之前设成环境变量（load_dotenv 不覆盖已有 env），
# 让测试进程与 AppTest 子脚本都落到 /tmp 且关掉台账。
os.environ["RAG_TURN_STATS"] = "0"
os.environ["RAG_TURN_STATS_FILE"] = "/tmp/rag-test-turns.jsonl"
os.environ["RAG_LOG_FILE"] = "/tmp/rag-test.log"
# 测试里不排"回答后空闲预热"：它会起后台线程打真 HTTP，干扰用例计数与隔离。
os.environ["RAG_POSTWARM"] = "0"


def _stub_dim():
    """嵌入维度必须与项目声明一致（服务端契约校验会比对）。"""
    try:
        import chatbot
        return int(chatbot._expected_embed_dim() or 1024)
    except Exception:
        return 1024


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    dim = 1024
    model_name = "bge-m3"
    rerank_name = "bge-reranker-v2-m3"
    chat_chunks: list = []
    calls = {"embed": 0, "rerank": 0, "chat": 0, "show": 0}
    # 契约破坏开关（默认不破坏）：让"服务端少给一条/回错模型名"可被复现
    rerank_drop = 0
    embed_drop = 0
    embed_model_override = None
    ctx_length = 8192

    def log_message(self, *_args):  # 静音
        return

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/health", "/v1/health"):
            return self._json({"status": "ok"})
        if self.path == "/api/version":
            return self._json({"version": "0.0.0-stub"})
        if self.path == "/api/tags":
            return self._json({"models": [{"name": f"{self.model_name}:latest"}]})
        if self.path == "/api/ps":
            return self._json({"models": []})
        return self._json({"error": "not found"}, 404)

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(size) if size else b"{}"
        body = json.loads(raw or b"{}")
        if self.path == "/v1/embeddings":
            self.calls["embed"] += 1
            inputs = body.get("input") or []
            vec = [0.01] * self.dim
            rows = [{"embedding": vec} for _ in inputs]
            if self.embed_drop:
                rows = rows[: max(0, len(rows) - self.embed_drop)]
            return self._json({"model": self.embed_model_override or body.get("model"), "data": rows})
        if self.path == "/v1/rerank":
            self.calls["rerank"] += 1
            docs = body.get("documents") or []
            rows = [{"index": i, "relevance_score": round(1.0 - i * 0.01, 4)} for i in range(len(docs))]
            if self.rerank_drop:
                rows = rows[: max(0, len(rows) - self.rerank_drop)]
            return self._json({"model": body.get("model"), "results": rows})
        if self.path == "/api/generate":
            # 预热：空 prompt 只装载；返回单个 JSON（stream=false 语义）
            return self._json({"model": body.get("model") or "stub", "done": True, "done_reason": "stop"})
        if self.path == "/api/show":
            self.calls["show"] += 1
            return self._json({"model_info": {"llama.context_length": self.ctx_length}})
        if self.path == "/api/chat":
            self.calls["chat"] += 1
            # 预热探针用 stream=false：必须回**单个** JSON（真 Ollama 的契约），
            # 不能一律 NDJSON——否则探针侧 r.json() 会撞 "Extra data"。
            if body.get("stream") is False:
                return self._json({
                    "model": body.get("model") or "stub",
                    "created_at": "2026-01-01T00:00:00Z",
                    "message": {"role": "assistant", "content": "就绪"},
                    "done": True, "done_reason": "stop",
                    "eval_count": 1, "prompt_eval_count": 1,
                    "eval_duration": 1_000_000, "prompt_eval_duration": 1_000_000,
                    "load_duration": 1_000_000,
                })
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Connection", "close")
            self.end_headers()
            for chunk in self.chat_chunks:
                self.wfile.write((json.dumps(chunk, ensure_ascii=False) + "\n").encode("utf-8"))
                self.wfile.flush()
            return
        return self._json({"error": "not found"}, 404)


class StubServices:
    def __init__(self):
        self.dim = _stub_dim()
        handler = type("Handler", (_Handler,), {"dim": self.dim})
        self.handler = handler
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def reset_chat(self, chunks=None):
        self.handler.chat_chunks = list(chunks or DEFAULT_CHAT_CHUNKS)
        self.handler.calls = {"embed": 0, "rerank": 0, "chat": 0, "show": 0}
        self.handler.rerank_drop = 0
        self.handler.embed_drop = 0
        self.handler.embed_model_override = None
        self.handler.ctx_length = 8192

    def close(self):
        self.server.shutdown()
        self.server.server_close()


DEFAULT_CHAT_CHUNKS = [
    {"model": "stub", "created_at": "2026-01-01T00:00:00Z",
     "message": {"role": "assistant", "content": "你好"}, "done": False},
    {"model": "stub", "created_at": "2026-01-01T00:00:00Z",
     "message": {"role": "assistant", "content": "，世界"}, "done": False},
    {"model": "stub", "created_at": "2026-01-01T00:00:00Z",
     "message": {"role": "assistant", "content": ""},
     "done": True, "done_reason": "stop", "eval_count": 4, "prompt_eval_count": 10,
     "eval_duration": 1_000_000_000, "prompt_eval_duration": 500_000_000,
     "load_duration": 1_000_000},
]


@pytest.fixture(scope="session")
def stub():
    svc = StubServices()
    svc.reset_chat()
    yield svc
    svc.close()


@pytest.fixture()
def chatbot_mod():
    """项目模块（导入一次，测试内按需 monkeypatch 模块级常量）。"""
    import chatbot  # 测试夹具按需导入（导入即读 .env，故放在夹具里）
    return chatbot


@pytest.fixture()
def stub_chatbot(chatbot_mod, stub, monkeypatch):
    """把模块级 HTTP 端点常量指向桩服务（进程内测试用；AppTest 用环境变量）。"""
    stub.reset_chat()
    monkeypatch.setattr(chatbot_mod, "EMBED_URL", f"{stub.base}/v1", raising=False)
    monkeypatch.setattr(chatbot_mod, "RERANK_URL", f"{stub.base}/v1", raising=False)
    monkeypatch.setattr(chatbot_mod, "OLLAMA_BASE_URL", stub.base, raising=False)
    monkeypatch.setattr(chatbot_mod, "API_URL", f"{stub.base}/api/chat", raising=False)
    monkeypatch.setattr(chatbot_mod, "RAG_PREWARM_ON_TURN", False, raising=False)
    return chatbot_mod
