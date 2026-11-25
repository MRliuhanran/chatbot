"""轴 H：配置/CLI/探针——把"编排断裂""死键""帮助截断"这类静默故障钉住。"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = "/Users/liuhranran/Documents/pycode/chatbot"


def test_config_audit_green(chatbot_mod):
    """三向对账：.env 死键 / 退役残留 / README 幻影键 全部为零。"""
    assert chatbot_mod.cmd_config_audit(None) == 0


def test_lint_gate_green():
    out = subprocess.run([sys.executable, f"{ROOT}/tools/lint_gate.py"], cwd=ROOT,
                         capture_output=True, text=True, timeout=180, check=False)
    assert out.returncode == 0, out.stdout[-800:]


def test_cli_has_no_self_written_orchestrators(chatbot_mod):
    """服务代码归零后不得再暴露 all/run-infinity/run-app（编排改由 conf/shell 直接写命令）。"""
    for gone in ("all", "run-infinity", "run-app"):
        assert gone not in chatbot_mod.COMMANDS
    for live in ("serve", "probe", "process", "index"):
        assert live in chatbot_mod.COMMANDS


def test_start_sh_usage_not_truncated():
    out = subprocess.run(["bash", f"{ROOT}/start.sh", "help"], cwd=ROOT,
                         capture_output=True, text=True, timeout=60, check=False)
    text = out.stdout
    assert "help               本帮助" in text  # 用法块末尾条目
    assert "前置:" in text                       # 曾被截断掉的前置条件段


def test_start_sh_has_no_dangling_command_calls():
    """编排里不得再出现对已删子命令的**可执行**调用（注释不算）。"""
    text = Path(f"{ROOT}/start.sh").read_text(encoding="utf-8")
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#") or not s:
            continue
        assert "chatbot.py run-infinity" not in s
        assert "chatbot.py run-app" not in s
        assert "chatbot.py all" not in s


def test_require_model_dir_fails_fast(chatbot_mod, tmp_path):
    """权重目录缺失必须立即报错（旧实现会 sleep 轮询 900s）。"""
    with pytest.raises(RuntimeError):
        chatbot_mod._require_model_dir(str(tmp_path / "missing"), "嵌入", "跑 tools/fetch_models.sh 或构建期供给")


def test_probe_http_ready_true(stub, chatbot_mod):
    assert chatbot_mod._probe_http_ready("stub", f"{stub.base}/health", 10) is True


def test_probe_http_ready_false_on_dead_port(chatbot_mod):
    t0 = time.perf_counter()
    ok = chatbot_mod._probe_http_ready("dead", "http://127.0.0.1:1/health", 6)
    assert ok is False
    assert time.perf_counter() - t0 < 30


def test_probe_infinity_true(stub, chatbot_mod):
    """一次性探测（两发请求）在桩服务上通过，且不再自带 sleep 循环。"""
    ok, elapsed, detail = chatbot_mod._probe_infinity(
        str(stub.server.server_address[1]), "bge-m3", "bge-reranker-v2-m3", 30)
    assert ok is True, detail
    assert elapsed < 30


def test_supervisord_programs_use_real_commands():
    """编排必须调用**真实存在**的入口：infinity 直写 argv、app 走 serve。"""
    import configparser

    conf = configparser.ConfigParser(interpolation=None)
    conf.read(f"{ROOT}/supervisord.conf", encoding="utf-8")
    programs = {s for s in conf.sections() if s.startswith("program:")}
    assert programs == {"program:qdrant", "program:ollama", "program:probe",
                        "program:infinity", "program:app"}
    for name in ("probe", "infinity", "app"):
        cmd = conf[f"program:{name}"]["command"]
        assert "chatbot.py run-" not in cmd
        assert "chatbot.py all" not in cmd
    assert "chatbot.py probe" in conf["program:probe"]["command"]
    assert "chatbot.py serve" in conf["program:app"]["command"]
    assert "infinity_emb" in conf["program:infinity"]["command"]


def test_dockerfile_entrypoint_not_dangling():
    """容器入口不得再调用已删除的 all（服务代码归零）。"""
    text = Path(f"{ROOT}/Dockerfile").read_text(encoding="utf-8")
    assert "chatbot.py\",\"all" not in text and '"all"' not in text
    assert "supervisord" in text



def test_cli_offline_commands_return_zero():
    """离线 CLI 全绿：verify-build（同源闸门）与 lexicon（词表自检）必须 exit 0。"""
    for cmd in (["verify-build"], ["lexicon", "-q"]):
        out = subprocess.run([sys.executable, "chatbot.py", *cmd], cwd=ROOT,
                             capture_output=True, text=True, timeout=240, check=False)
        assert out.returncode == 0, f"{cmd} 失败: {(out.stdout or out.stderr)[-800:]}"

