#!/usr/bin/env bash
# ── 薄启动器：supervisord 单编排入口（2026-11-22 服务消亡计划 S5）──
# 本脚本只做四件事：导出 .env、supervisord 起停（含退出等待）、转发 supervisorctl、透传 chatbot.py 子命令。
# 进程编排（Qdrant/Ollama/probe/app/infinity）全部在 supervisord.conf —— 这里不再有
# 健康检查 / pid 所有权 / 模型下载 / 参数拼装（旧 629 行自写起停已删）。
#
# 用法:
#   ./start.sh start              后台起 supervisord（全部进程按 priority 拉起）
#   ./start.sh stop               supervisorctl shutdown（停编排及全部子进程）
#   ./start.sh restart            先停后起（等旧 supervisord 真正退出）
#   ./start.sh status             supervisorctl status
#   ./start.sh logs               tail -F 程序输出（artifacts/logs/supervisord.log）
#   ./start.sh serve              只前台起 Streamlit（调试用，不经过 supervisord）
#   ./start.sh lint [--regen]     lint 基线闸门（tools/lint_gate.py）
#   ./start.sh check [--offline]  发布前统一闸门（config-audit/deps-check/lint/stages/canary）
#   ./start.sh <chatbot 子命令>    process/index/... 透传（exec python chatbot.py ...）
#   ./start.sh help               本帮助
#
# 前置: Python 3.10 + pip install -r requirements.txt（含 supervisor）；
#       Qdrant 可执行文件 .bin/qdrant/qdrant（或 QDRANT_BIN）；Ollama 在 PATH；
#       .env 的 MODEL 已 ollama pull（或构建期 bash tools/fetch_models.sh 供给）。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

CONF="${ROOT}/supervisord.conf"
PY="${PYTHON:-python}"
LOG_DIR="${ROOT}/artifacts/logs"
MAIN_LOG="${LOG_DIR}/supervisord.log"
PIDFILE="${ROOT}/artifacts/supervisor.pid"
SOCK="${ROOT}/artifacts/supervisor.sock"

_log() { printf '[start] %s\n' "${*}"; }
_die() { printf '[start] ❌ %s\n' "${*}" >&2; exit 1; }
_ctl() { supervisorctl -c "${CONF}" "$@"; }
_running() { _ctl pid >/dev/null 2>&1; }
_supervisord_alive() {
    # shutdown 期间 RPC 会先返回 SHUTDOWN_STATE（_running 失败），但进程/socket
    # 可能还在；必须按 pidfile + kill -0 等它真正退出，否则新实例撞旧 socket。
    [ -s "${PIDFILE}" ] || return 1
    _pid="$(cat "${PIDFILE}" 2>/dev/null)" || return 1
    [ -n "${_pid}" ] && kill -0 "${_pid}" 2>/dev/null
}
_wait_stopped() {
    # stopwaitsecs 最大 30s；留一倍余量。
    for _i in $(seq 1 300); do
        _supervisord_alive || return 0
        sleep 0.2
    done
    return 1
}

# .env = 唯一配置事实源：导出给 supervisord 继承（program 载荷内还有一层 source 兜底）。
if [ -f .env ]; then set -a; . ./.env; set +a; fi

_usage() { sed -n '2,21p' "${ROOT}/start.sh"; }

case "${1:-start}" in
    start)
        command -v supervisord >/dev/null 2>&1 || _die "缺少 supervisord：pip install -r requirements.txt"
        mkdir -p "${LOG_DIR}"
        if _running; then
            _log "supervisord 已在运行（pid $(_ctl pid 2>/dev/null)）；状态见 ./start.sh status"
            exit 0
        fi
        if _supervisord_alive; then
            _log "旧 supervisord 仍在退出（pid $(cat "${PIDFILE}" 2>/dev/null)），等待其退净"
            _wait_stopped || _die "旧 supervisord 未在 60s 内退出：看 ${MAIN_LOG}"
        fi
        # 进程已退但 socket 文件可能残留；supervisord 会把它当“已在监听”拒启。
        [ -S "${SOCK}" ] && rm -f "${SOCK}"
        rm -f /tmp/probe_ready   # 本地 /tmp 跨 restart 存活；清掉旧标记，app 只认本轮 probe
        _log "后台启动 supervisord（配置 ${CONF}；程序日志 ${MAIN_LOG}）"
        # setsid：脱离调用方进程组/会话 —— nohup 只挡 SIGHUP，挡不住"按进程组清理"
        # （IDE/CI/agent 终端在命令收尾时常见）；setsid 后 supervisord 自成会话，
        # start 命令返回不影响编排存活。python -c 是 macOS 无 setsid(1) 的便携写法。
        "${PY}" -c 'import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' \
            supervisord -n -c "${CONF}" >"${MAIN_LOG}" 2>&1 &
        for _i in $(seq 1 50); do _running && break; sleep 0.2; done
        _running || _die "supervisord 未起来：看 ${MAIN_LOG}"
        _log "supervisord 已起；probe 走完前各进程状态见 ./start.sh status"
        ;;
    stop)
        if ! _running; then _log "supervisord 未在运行"; exit 0; fi
        _log "停止 supervisord 及全部子进程（等待退出，最多 60s）"
        _ctl shutdown || true
        _wait_stopped || _die "supervisord 未在 60s 内退出：看 ${MAIN_LOG}"
        ;;
    restart)
        "${ROOT}/start.sh" stop
        "${ROOT}/start.sh" start
        ;;
    status) exec supervisorctl -c "${CONF}" status ;;
    logs)   exec tail -F "${MAIN_LOG}" ;;
    serve)  exec "${PY}" chatbot.py serve ;;
    lint)   shift; exec "${PY}" tools/lint_gate.py "$@" ;;
    check)
        shift
        _offline=0
        if [ "${1:-}" = "--offline" ]; then _offline=1; shift; fi
        [ "${1:-}" = "" ] || { _usage; exit 2; }
        _log "check[1/5] config-audit"; "${PY}" chatbot.py config-audit
        _log "check[2/5] deps-check";   "${PY}" chatbot.py deps-check
        _log "check[3/5] lint";         "${PY}" tools/lint_gate.py
        if [ "${_offline}" = "1" ]; then _log "✅ check（离线三闸）全绿"; exit 0; fi
        if ! curl -fsS --max-time 2 "http://127.0.0.1:6333/healthz" >/dev/null 2>&1; then
            _die "check[4/5]: Qdrant 未运行 —— stages/canary 需要服务在线；先 ./start.sh start，或只跑离线三闸用 ./start.sh check --offline"
        fi
        _log "check[4/5] stages"; "${PY}" chatbot.py stages
        _log "check[5/5] canary"; "${PY}" tools/canary_check.py
        _log "✅ check 全绿：config-audit / deps-check / lint / stages / canary"
        ;;
    process|index|probe|verify-build|sparse|stages|lexicon|embedpairs|compare-chunks|evaluate|config-audit|deps-check|graph-build|graph-stats|graph-query)
        _cmd="${1}"; shift
        exec "${PY}" chatbot.py "${_cmd}" "$@"
        ;;
    help|-h|--help) _usage ;;
    *) _usage; exit 2 ;;
esac
