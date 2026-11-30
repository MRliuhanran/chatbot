#!/usr/bin/env bash
# ── 一键发布：preflight → push（魔搭必需 + GitHub 尽力）→ 触发构建 → 轮询状态 → 运行日志验收 ──
# 用法:
#   bash tools/ms_release.sh                  # 完整发布（preflight+push+deploy+轮询+日志验收）
#   bash tools/ms_release.sh --verify-only    # 不 push 不 deploy，仅验收当前运行日志
#   bash tools/ms_release.sh --no-deploy      # preflight + 只 push，不触发构建
#   bash tools/ms_release.sh --allow-dirty    # 允许带未提交改动发布（默认拒绝）
#   bash tools/ms_release.sh --strict-github  # GitHub 推送失败也视为失败（默认警告放行）
#   bash tools/ms_release.sh --skip-preflight # 应急：跳过 preflight 全部闸门（verify-build /
#                                             # Qdrant 未停 / git 追踪）；EXPECTED_FP 仍尽量从清单取
#
# 发布前置闸门（preflight，默认开；每条对应一次实证事故）:
#   ①）本机 Qdrant 仍在跑 → 拒绝发布。运行中的 Qdrant 持续写 storage（WAL/segment churn），
#      而 .dockerignore 排除 wal/open-*，打出来的是半写快照——与 10-31 事故同类：数据不可信。
#      ./start.sh stop 只停本脚本记录的实例；外部实例（无 pidfile）对 stop 是 no-op，需人工
#      kill -TERM（preflight① 失败文案按 pidfile 所有权分流提示；2026-11-14 发布实证）。
#   ②）python chatbot.py verify-build：manifest 的 chunk_fingerprint 必须等于本地现算指纹。
#      —— 2026-10-31 远程事故：索引=923236fe7e4acc7c / 当前=3502968fe6f7039e，数据落后于
#         应用 → 检索闸门 fail-closed。本地先拦，比上线后被拒服务便宜得多。
#   ③）从 artifacts/index_manifest.json 取 chunk_fingerprint 作 EXPECTED_FP；取不到=拒绝：
#      没有清单就无法证明镜像里的索引与语料同源，验收也没有比对基准。
#   ④）git 追踪完整性：chunk 清单必须已跟踪；storage/ 在 .gitignore 里，**新索引文件不在
#      git 索引里就不会随 push 进构建上下文**（镜像仍是旧 storage = 923/350 事故重演）。
#      2026-11-14 起另含分片闸：魔搭收紧「非 LFS 单文件 >10MiB 拒收」（pre-receive
#      tree_limits_v1 实证）→ storage 大文件出树、由 storage_pack/ 9MiB 分片携带
#      （Dockerfile 重组+sha256 校验）；preflight 校验 pack 与磁盘大文件同代，过期即拦。
#   ⑤）离线三闸 config-audit / deps-check / lint（2026-11-14 接线）：代码/配置面兜底——
#      开发者漏跑 ./start.sh check 时，配置死键/依赖漂移/lint 新发现仍会在发布前拦下。
#      全离线不依赖服务状态；stages/canary 要连 Qdrant，归 check（服务在线态）管。
#   ⑥）推送面 10MiB 体检（2026-11-15 接线）：对「魔搭基线..HEAD」增量 blob 复算 tree_limits_v1
#      口径（>10MiB 拒收；增量扫描不拦历史已入仓大文件）。11-14 的 REJECTED 炸在 40min 构建
#      排队之后——本地同口径把拦截提前到 push 前；首推/离线取不到基线则明示跳过（远端兜底）。
#
# 竞态闸（2026-11-15，主流程、非 preflight）：preflight 锚定 VALIDATED_SHA，push 前比对——
#   preflight→push 窗口内被并行会话推进的提交未经过本次 preflight，fail-closed 拒发、
#   不自动重跑（2026-11-14 复盘实证：并行会话 docs 提交落在 push 后 6 分钟，窗口没踩中是运气）。
#
# 验收判据（新契约，2026-10-31 起；与部署事故复盘同源）:
#   1) 启动期必须有 🔧 分块指纹: 索引=… / 当前=…（probe 启动即打）。**到点未见 = FAIL**，
#      不再按「未见=ABSENT 放行」——旧契约要等用户先发一次检索才打指纹行，10-31 事故正是
#      这样漏过了 923/350。且两侧必须相等、索引侧必须等于 EXPECTED_FP。
#   2) 模型装载/落位行（📦 [模型装载] 全部就绪（零下载命中） 或 [模型落位] ×≥2）。
#   3) probe 完成行 `[probe] 启动探针通过`（指纹行早于 infinity 冷加载，不能单独放行）+
#      Streamlit /_stcore/health 返回 200；运行日志无 RuntimeError、无 ❌ [probe]。
#   4) 🧮 词表指纹 启动行只记录不阻断（稀疏侧仍由检索期词表闸门兜底）。
set -euo pipefail

OWNER="${MS_OWNER:-liuhanran}"
STUDIO="${MS_STUDIO:-chatbot}"
BRANCH="${MS_BRANCH:-master}"
API="https://modelscope.cn/openapi/v1/studios/${OWNER}/${STUDIO}"
TARGET_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="${TARGET_DIR}/artifacts/index_manifest.json"

NO_DEPLOY=0; VERIFY_ONLY=0; ALLOW_DIRTY=0; STRICT_GITHUB=0; SKIP_PREFLIGHT=0
BUILD_TIMEOUT="${BUILD_TIMEOUT:-1500}"     # 首窗口上限（秒）：须覆盖真构建最坏情形（调度6min+构建16min）；
                                           # 2026-10-27 23:37 实证：卡在 runner 排队的第 30 分钟由超时重触发解围
POLL_INTERVAL="${POLL_INTERVAL:-20}"
VERIFY_TIMEOUT="${VERIFY_TIMEOUT:-300}"   # 等「启动期分块指纹行」的上限（秒）；数据层变大后启动变慢可调高
PROBE_TIMEOUT="${PROBE_TIMEOUT:-1500}"    # 等 `[probe] 启动探针通过` 的上限（秒）；须覆盖 .env 的 RAG_INFINITY_WAIT=1200
DEPLOY_GRACE="${DEPLOY_GRACE:-300}"       # 触发部署后等状态离开 Running 的上限（秒）；防在旧部署上验收
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-180}"   # HTTP 健康检查重试上限（秒）
HEALTH_URL="${HEALTH_URL:-https://studio-${OWNER}-${STUDIO}.api-inference.modelscope.net/_stcore/health}"
VERIFY_INTERVAL="${VERIFY_INTERVAL:-10}"  # 轮询运行日志的间隔（秒）
EXPECTED_FP=""                             # 来自 artifacts/index_manifest.json 的 chunk_fingerprint

for arg in "$@"; do
  case "${arg}" in
    --no-deploy) NO_DEPLOY=1 ;;
    --verify-only) VERIFY_ONLY=1 ;;
    --allow-dirty) ALLOW_DIRTY=1 ;;
    --strict-github) STRICT_GITHUB=1 ;;
    --skip-preflight) SKIP_PREFLIGHT=1 ;;
    *) echo "未知参数: ${arg}"; exit 2 ;;
  esac
done

cd "${TARGET_DIR}"

_pick_python() {  # 优先显式 PYTHON，其次仓库 .venv（本地依赖最全），最后系统 python3
  if [ -n "${PYTHON:-}" ]; then printf '%s' "${PYTHON}"; return 0; fi
  if [ -x "${TARGET_DIR}/.venv/bin/python" ]; then printf '%s' "${TARGET_DIR}/.venv/bin/python"; return 0; fi
  printf '%s' python3
}
PY_BIN="$(_pick_python)"

_ms_token() {
  ( security find-internet-password -s www.modelscope.cn -w 2>/dev/null \
      || echo "${MODELSCOPE_API_TOKEN:-}" ) | head -1
}
TOKEN="$(_ms_token)"
[ -n "${TOKEN}" ] || { echo "❌ 拿不到魔搭 token（keychain www.modelscope.cn 或环境变量 MODELSCOPE_API_TOKEN）"; exit 1; }

_api() { curl -sS -H "Authorization: Bearer ${TOKEN}" "$@"; }

_buildlog_lastts() {  # 构建日志最后一行的时间戳（yyyy-mm-dd hh:mm:ss，runner 本地 CST≈本机时间）；空=无 executionStep/无日志
  _api "${API}/logs/build?page=1&page_size=20" | python3 -c '
import json,sys,re
try: d=json.load(sys.stdin)
except Exception: sys.exit(0)
rows=(d.get("data") or {}).get("logs") or (d.get("Data") or [])
txt="".join(str(r) for r in rows)
lines=[l for l in txt.split("\n") if l.strip()]
for l in reversed(lines):
    m=re.match(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", l)
    if m: print(m.group(1)); break' 2>/dev/null
}
_tsparse() { date -d "$1" +%s 2>/dev/null || date -j -f "%Y-%m-%d %H:%M:%S" "$1" +%s 2>/dev/null || echo 0; }

_studio_state() { _api "${API}" | python3 -c '
import json,sys
d=json.load(sys.stdin).get("data") or {}
print(d.get("status") or "?")' 2>/dev/null || echo "?"; }

_run_logs() {  # 运行日志按行摊平输出（接口把超长行压成一条需 split；data/Data 双形状兜底同 _buildlog_lastts）
  # page_size=100 而非 800：平台对每条日志行做 ~2KB 截断，page_size 越大每行被切得越碎、
  # 甚至丢行（2026-10-31 实证：同一时刻 800 只还原 161 行文本、100 还原 210 行，且
  # "🧮 词表指纹"行在 800 下消失 —— 启动期自检明明已打）。验收只关心最近窗口，用小页。
  _api "${API}/logs/run?page=1&page_size=100" | python3 -c '
import json,sys
d=json.load(sys.stdin); rows=((d.get("data") or {}).get("logs")) or (d.get("Data") or [])
for r in rows:
    for line in str(r).splitlines(): print(line)' 2>/dev/null
}

_manifest_fp() {  # 读 artifacts/index_manifest.json 的 chunk_fingerprint；文件缺失=空串，JSON 坏了=非 0
  local f="${MANIFEST}"
  [ -f "${f}" ] || return 0
  "${PY_BIN}" -c '
import json,sys
try:
    with open(sys.argv[1],encoding="utf-8") as fh:
        d=json.load(fh)
except Exception:
    sys.exit(3)
if not isinstance(d,dict):
    sys.exit(4)
fp=d.get("chunk_fingerprint") or d.get("chunkFingerprint") or ""
print(str(fp).strip())' "${f}"
}

_load_expected_fp() {  # 硬闸门：发布/验收都要求 EXPECTED_FP 可取
  if ! EXPECTED_FP="$(_manifest_fp)"; then
    echo "❌ 解析 ${MANIFEST} 失败（JSON 损坏或形状不对）；修复或重跑 index 后重试"
    exit 1
  fi
  if [ -z "${EXPECTED_FP}" ]; then
    echo "❌ 读不到 ${MANIFEST} 的 chunk_fingerprint（文件缺失或键为空）"
    echo "   → 先 ./start.sh index（index 成功收尾会写该清单）；没有清单无法证明镜像数据来源，"
    echo "     验收也没有 EXPECTED_FP 可比，按 fail-closed 拒绝发布/验收。"
    exit 1
  fi
  echo "   ✅ EXPECTED_FP=${EXPECTED_FP}（来自 artifacts/index_manifest.json）"
}

_try_expected_fp() {  # --skip-preflight 时仍尽量取基准；取不到只警告，验收环节会 FAIL
  if ! EXPECTED_FP="$(_manifest_fp)"; then
    echo "⚠️ 解析 ${MANIFEST} 失败；EXPECTED_FP 置空（验收将因无法比对而 FAIL）"
    EXPECTED_FP=""
  elif [ -z "${EXPECTED_FP}" ]; then
    echo "⚠️ ${MANIFEST} 缺失或 chunk_fingerprint 为空；EXPECTED_FP 置空（验收将因无法比对而 FAIL）"
  else
    echo "   ✅ EXPECTED_FP=${EXPECTED_FP}（来自 artifacts/index_manifest.json）"
  fi
}

_preflight() {
  echo "── preflight：发布前防呆（① Qdrant 已停 ② verify-build ③ EXPECTED_FP ④ git 追踪完整性 ⑤ 离线三闸 ⑥ 推送面 10MiB 体检）──"

  # ① Qdrant 必须已停：先查再跑 verify-build——别一边被写一边被读。
  local pids
  pids="$({ pgrep -x qdrant 2>/dev/null || true; pgrep -f '[/]qdrant' 2>/dev/null || true; } | sort -u | tr '\n' ' ')"
  if [ -n "${pids// /}" ]; then
    # 所有权分流（2026-11-15）：pidfile 里的 pid 确在运行名单 = 本脚本记录的实例，stop 有效；
    # 否则是外部实例——stop 对它是 no-op（2026-11-14 发布实证：stop 假装成功、preflight 反复
    # 拦截、靠人工 kill 过闸），必须给出 kill -TERM 的明确指引，别让用户在死循环里打转。
    local qdrant_pid owned=0
    qdrant_pid="$(cat "${TARGET_DIR}/.qdrant.pid" 2>/dev/null || true)"
    if [ -n "${qdrant_pid}" ]; then
      case " ${pids}" in *" ${qdrant_pid} "*) owned=1 ;; esac
    fi
    echo "❌ preflight①: 本机 qdrant 仍在运行（pid: ${pids% }）"
    echo "   运行中的 Qdrant 会持续写 storage；.dockerignore 又排除 wal/open-*，镜像会拿到半写快照。"
    if [ "${owned}" = "1" ]; then
      echo "   处置：./start.sh stop（停本脚本记录的实例 pid=${qdrant_pid}，等它刷盘）"
      echo "         → ./start.sh status 确认 Qdrant 已停 → 重跑本脚本。"
    else
      echo "   处置：外部实例（本脚本 pidfile 缺失/失效）——./start.sh stop 对它是 no-op，需人工 kill："
      echo "         kill -TERM ${pids% } ；确认 pgrep -x qdrant 为空后重跑本脚本。"
      echo "         （2026-11-14 发布实证：外部实例在跑时 ./start.sh stop 假装成功，preflight 反复拦截。）"
    fi
    echo "   （2026-10-31 事故启示：不可信的数据不会自己变正确，只会在上线后被闸门惩罚。）"
    exit 1
  fi
  echo "   ✅ preflight①: 本机 Qdrant 未在运行（storage 是静置快照）"

  # ② verify-build：本地数据/清单的指纹一致性；与 Dockerfile 构建期同一命令。
  echo "── preflight②: ${PY_BIN} chatbot.py verify-build ──"
  local vb_rc=0 vb_out=""
  set +e
  vb_out="$("${PY_BIN}" chatbot.py verify-build 2>&1)"
  vb_rc=$?
  set -e
  printf '%s\n' "${vb_out}" | tail -n 20
  if [ "${vb_rc}" -ne 0 ]; then
    echo "❌ preflight②: verify-build 失败（rc=${vb_rc}）——本地数据与清单指纹不一致，禁止发布。"
    echo "   按 verify-build 提示重跑 ./start.sh process / ./start.sh index（index 成功收尾会重写清单），"
    echo "   再 ./start.sh verify-build 直到通过。"
    echo "   （若上面输出是命令不存在/依赖缺失而非指纹不一致：先同步代码与依赖；应急可 --skip-preflight，后果自担。）"
    exit 1
  fi
  echo "   ✅ preflight②: verify-build 通过（清单指纹 == 本地现算指纹）"

  # ③ EXPECTED_FP
  _load_expected_fp

  # ④ git 追踪完整性（git push 只送已跟踪文件）：
  #    a) 发布清单/同代 meta 必须已跟踪 —— 否则远端 Dockerfile COPY 直接缺文件；
  #    b) storage/、corpus/ 被 .gitignore 忽略 → **新增文件**普通 git add 收集不到，漏了
  #       镜像拿到的仍是旧数据（检索期闸门以指纹不一致拒服务，但那是构建之后了）；
  #    c) 已跟踪的数据文件被**就地改写**（commit 后又跑 sparse/index upsert）→ 磁盘状态与
  #       push 出去的内容不一致，本地 verify-build 仍绿，远端才炸。git status 抓这一类。
  local f
  for f in artifacts/index_manifest.json artifacts/chunks.meta.json artifacts/graph_manifest.json; do
    if ! git ls-files --error-unmatch "${f}" >/dev/null 2>&1; then
      echo "❌ preflight④: ${f} 未入 git（push 不会带上它，Dockerfile COPY 会失败）"
      echo "   先 git add ${f} 并提交。"
      exit 1
    fi
  done
  local tracked_dirty
  tracked_dirty="$(git status --porcelain -- storage corpus lexicon qdrant_config 2>/dev/null | head -n 5 || true)"
  if [ -n "${tracked_dirty}" ]; then
    echo "❌ preflight④: 已跟踪的数据文件有未提交改动（磁盘 ≠ push 内容）"
    printf '%s\n' "${tracked_dirty}" | sed 's/^/   /'
    echo "   典型原因：commit 之后又跑了 sparse/index（原地 upsert）或 qdrant 还在写。"
    echo "   发布前：./start.sh stop → 重新 process/index（或 sparse）→ 提交数据改动再发。"
    echo "   （外部 Qdrant 实例对 stop 是 no-op，需人工 kill -TERM——按所有权分流见 preflight① 文案。）"
    exit 1
  fi
  # ④-d 大文件分片一致性（2026-11-14 实证事故：魔搭收紧「非 LFS 单文件 >10MiB 拒收」，
  #    pre-receive tree_limits_v1 REJECTED——两天前的 18400f9 还能带 39MiB matrix.dat 过闸，
  #    且 hook 的 offending 名单只列前 4 个，本代 >10MiB 入仓文件实为 10 个）。大文件出树、
  #    由 storage_pack/ 9MiB 分片携带（tools/pack_big_storage.sh 生成，Dockerfile 重组+
  #    sha256 校验），因此 pack 必须与磁盘大文件同代：路径集合与 sha256 任一不符 = pack
  #    过期 → 镜像重组出旧/错数据。find 收集口径与 pack_big_storage.sh 逐字节一致（comm 依赖）。
  local pack_manifest="storage_pack/manifest.txt"
  local big_on_disk
  # 收集口径必须与 tools/pack_big_storage.sh 逐字节一致（comm 比对依赖）：
  # storage 下 >10MiB 大文件（排除 wal/.deleted/.removed/.tmp）+ Graph 必选资产 graph.kuzu。
  big_on_disk="$({
    find storage -type f -size +10485760c ! -path '*/wal/*' ! -path 'storage/.deleted*' ! -name '*.removed*' ! -name '*.tmp*'
    if [ -f artifacts/graph.kuzu ]; then printf '%s\n' artifacts/graph.kuzu; fi
  } | LC_ALL=C sort)"
  if [ -n "${big_on_disk}" ]; then
    if [ ! -f "${pack_manifest}" ]; then
      echo "❌ preflight④: 有 >10MiB 发布资产（storage 大文件 / graph.kuzu），但 storage_pack/manifest.txt 不存在"
      echo "   魔搭已收紧：非 LFS 单文件 >10MiB 拒收（2026-11-14 pre-receive 实证）。"
      echo "   修复：bash tools/pack_big_storage.sh → git rm -r --cached <大文件> → git add -A storage_pack → 提交"
      exit 1
    fi
    local pack_setdiff
    pack_setdiff="$(comm -3 <(printf '%s\n' "${big_on_disk}") <(sed 's/^[0-9a-f]\{64\}  //' "${pack_manifest}"))"
    if [ -n "${pack_setdiff}" ]; then
      echo "❌ preflight④: 磁盘大文件集合 ≠ storage_pack/manifest.txt（pack 过期）"
      printf '%s\n' "${pack_setdiff}" | sed 's/^/   /'
      echo "   修复：bash tools/pack_big_storage.sh（重新生成分片）→ git add -A storage_pack → 提交"
      exit 1
    fi
    if ! shasum -a 256 -c "${pack_manifest}" >/dev/null 2>&1; then
      echo "❌ preflight④: 大文件 sha256 与 storage_pack/manifest.txt 不符（磁盘已更新，pack 旧）"
      echo "   修复：bash tools/pack_big_storage.sh → git add -A storage_pack → 提交"
      exit 1
    fi
  elif [ -f "${pack_manifest}" ] && [ -s "${pack_manifest}" ]; then
    echo "❌ preflight④: 磁盘已无 >10MiB 发布资产，但 storage_pack/manifest.txt 仍非空（pack 过期）"
    echo "   修复：bash tools/pack_big_storage.sh（重新生成为空 pack）→ git add -A storage_pack → 提交"
    exit 1
  fi
  local untracked_data
  untracked_data="$(git ls-files --others --ignored --exclude-standard -- storage corpus lexicon qdrant_config models/bge-m3/1_Pooling 2>/dev/null | grep -vE '^storage/[.]deleted/|/wal/' || true)"
  if [ -s "${pack_manifest}" ]; then
    # pack 已覆盖的大文件是"设计性不入仓"（出树由分片携带，Dockerfile 重组），从名单豁免
    untracked_data="$(printf '%s\n' "${untracked_data}" | grep -vxF -f <(sed 's/^[0-9a-f]\{64\}  //' "${pack_manifest}") || true)"
  fi
  untracked_data="$(printf '%s\n' "${untracked_data}" | head -n 5)"
  if [ -n "${untracked_data}" ]; then
    echo "❌ preflight④: 可变数据里有未入 git 的新文件（被 .gitignore 忽略，普通 git add 收集不到）"
    printf '%s\n' "${untracked_data}" | sed 's/^/   /'
    echo "   这些文件不会随 git push 进构建上下文 → 镜像里的数据仍是旧快照（923/350 事故重演）。"
    echo "   发布前：git add -f storage corpus（先 ./start.sh stop，别把运行中 churn 一起提交）。"
    echo "   （外部 Qdrant 实例对 stop 是 no-op，需人工 kill -TERM——按所有权分流见 preflight① 文案。）"
    echo "   （>10MiB 大文件属设计性不入仓：走 storage_pack 分片，bash tools/pack_big_storage.sh）"
    exit 1
  fi
  echo "   ✅ preflight④: 清单/同代 meta 已跟踪、数据无未提交改动、无遗漏新文件、大文件 pack 同代"

  # ⑤ 离线三闸（2026-11-14 接线，见文件头）：代码/配置面兜底，防漏跑 ./start.sh check。
  #    全离线、不依赖服务状态；stages/canary 要连 Qdrant（preflight 处于 Qdrant 已停态），
  #    只能由服务在线态的 ./start.sh check 覆盖。set -euo pipefail 下任一失败即中止。
  echo "── preflight⑤: 离线三闸 config-audit / deps-check / lint ──"
  "${PY_BIN}" chatbot.py config-audit
  "${PY_BIN}" chatbot.py deps-check
  "${PY_BIN}" tools/lint_gate.py
  echo "   ✅ preflight⑤: 三闸全绿"

  # ⑥ 推送面 >10MiB 体检（2026-11-15 接线）：魔搭 pre-receive（tree_limits_v1）对「远端基线
  #    ..HEAD 的 A/M blob」做 >10MiB 拒收（增量扫描，历史已入仓大文件不拦——两天前的 18400f9
  #    还能带 39MiB 过闸）。11-14 的 REJECTED 炸在 40min 构建排队之后；本地用同口径把拦截提前
  #    到 push 前，顺带覆盖 ④ porcelain 闸盯不到的任意路径（④ 只看四个数据目录的工作区状态）。
  echo "── preflight⑥: 推送面 >10MiB 体检（魔搭基线..HEAD 增量，tree_limits_v1 同口径）──"
  local ms_base push_bigs
  ms_base="$(git ls-remote modelscope "refs/heads/${BRANCH}" 2>/dev/null | awk 'NR==1{print $1}' || true)"
  if [ -z "${ms_base}" ]; then
    echo "   ℹ️ 拿不到魔搭 ${BRANCH} 基线（首次推送/离线）——跳过增量体检，push 面仍由远端 hook 兜底"
  elif ! git cat-file -e "${ms_base}^{commit}" 2>/dev/null; then
    echo "   ℹ️ 魔搭基线 ${ms_base:0:12} 本地无此对象（历史分叉/浅克隆）——跳过增量体检，push 面仍由远端 hook 兜底"
  else
    # 基线..HEAD 的新增对象 ≈ push 实际送出的 blob 集（与 hook 增量口径一致）；管道下游统一
    # 用 awk 读尽输入——pipefail 下 head 提前关读端会 SIGPIPE(141) 误杀整闸。循环体里只用
    # if 包裹（不用 [ ]&& 短路），cat-file 挂 </dev/null 防止它吃掉循环的 stdin 漏检。
    push_bigs="$(git rev-list --objects "${ms_base}..HEAD" \
      | awk 'NF>=2' \
      | while IFS=' ' read -r sha path; do
          if [ "$(git cat-file -t "${sha}" 2>/dev/null < /dev/null || true)" = "blob" ]; then
            sz="$(git cat-file -s "${sha}" 2>/dev/null < /dev/null || echo 0)"
            if [ "${sz}" -gt 10485760 ]; then printf '%s %s\n' "${sz}" "${path}"; fi
          fi
        done \
      | awk '$1+0 > 10485760')"
    if [ -n "${push_bigs}" ]; then
      echo "❌ preflight⑥: 本次推送增量含 >10MiB blob（魔搭 tree_limits_v1 将拒收，2026-11-14 实证）"
      printf '%s\n' "${push_bigs}" | awk 'NR<=5{printf "   %s  %d bytes\n", $2, $1} END{if(NR>5) print "   （仅列前 5，其余 " NR-5 " 个同理）"}'
      echo "   处置：storage/ 下的大文件走 storage_pack 分片携带（bash tools/pack_big_storage.sh，README §7.2）；"
      echo "         其它路径不该入仓的大文件请移出仓库或另行携带——魔搭 hook 会拒收整场 push。"
      exit 1
    fi
    echo "   ✅ preflight⑥: 增量推送面无 >10MiB blob"
  fi
}

if [ "${VERIFY_ONLY}" != "1" ]; then
  BR="$(git branch --show-current)"
  [ "${BR}" = "main" ] || { echo "❌ 当前分支 ${BR} ≠ main —— 发布只从 main 发起"; exit 1; }

  if ! git diff --quiet --ignore-submodules -- ':(exclude)storage' || ! git diff --cached --quiet -- ':(exclude)storage'; then
    if [ "${ALLOW_DIRTY}" = "1" ]; then
      echo "⚠️ 工作区有未提交改动（--allow-dirty 放行）："; git status --short | head -12
    else
      echo "❌ 工作区有未提交改动（storage 运行时 churn 除外）。先提交，或 --allow-dirty 强发："
      git status --short -- ':(exclude)storage' | head -12; exit 1
    fi
  fi

  # 竞态闸·锚定（2026-11-15）：preflight 跑分钟级，窗口内并行会话可能推进 HEAD——推上构建
  # 源的内容就未经过本次 preflight（11-14 复盘实证：并行会话 docs 提交落在 push 后 6 分钟，
  # 窗口没踩中是运气）。此处记下「preflight 前的 HEAD」，push 前比对。
  VALIDATED_SHA="$(git rev-parse HEAD)"

  if [ "${SKIP_PREFLIGHT}" = "1" ]; then
    echo "⚠️ --skip-preflight：跳过 verify-build 与「Qdrant 已停」闸门（应急路径，后果自担）"
    _try_expected_fp
  else
    _preflight
  fi

  # 竞态闸·比对（fail-closed，不自动重跑——自动重跑只是把同一个窗口往后再赌一次）：
  if [ "$(git rev-parse HEAD)" != "${VALIDATED_SHA}" ]; then
    echo "❌ preflight→push 窗口内 HEAD 已移动：preflight 校验于 ${VALIDATED_SHA:0:12}，现为 $(git rev-parse --short HEAD)"
    git log -1 --format='   窗口内新提交：%h %s（%an）'
    echo "   这些提交没经过本次 preflight；人工确认内容（至少 ./start.sh check --offline）后重跑本脚本。"
    exit 1
  fi

  HEAD_SHA="$(git rev-parse --short HEAD)"
  MS_HEAD="$(git ls-remote modelscope "refs/heads/${BRANCH}" 2>/dev/null | awk '{print $1}')"
  if [ -n "${MS_HEAD}" ] && [ "${MS_HEAD}" = "$(git rev-parse HEAD)" ]; then
    echo "ℹ️ 魔搭 ${BRANCH} 已在 ${HEAD_SHA}，跳过 push"
  else
    echo "── push 魔搭 ${HEAD_SHA} → ${BRANCH} ──"
    git push modelscope HEAD:"refs/heads/${BRANCH}"
  fi

  echo "── push GitHub main（尽力，失败仅警告）──"
  if ! git push origin main; then
    echo "⚠️ GitHub 推送失败（部署不受影响——魔搭才是构建源）"
    [ "${STRICT_GITHUB}" = "1" ] && { echo "（--strict-github 视为失败）"; exit 1; }
  fi

  if [ "${NO_DEPLOY}" = "1" ]; then
    echo "✅ push 完成，--no-deploy 不触发构建"
    exit 0
  fi

  STATE="$(_studio_state)"
  if [ "${STATE}" = "Building" ]; then
    echo "⚠️ 上一场构建仍在 Building —— 新部署请求将排队/覆写，等待其翻车再发是更稳的选择（10-27 22:04 场已 40min+）"
  fi

  echo "── 触发构建（pipeline_type=build_image, branch=${BRANCH}）──"
  RESP="$(_api -X POST "${API}/deploy" -H 'Content-Type: application/json' -d "{\"branch\":\"${BRANCH}\",\"pipeline_type\":\"build_image\"}")"
  echo "${RESP}" | head -c 400; echo

  echo "── 轮询构建状态（每 ${POLL_INTERVAL}s，上限 ${BUILD_TIMEOUT}s）──"
  # ── 轮询（活量感知）：死线到点不盲目重触发——先看构建日志最后行年龄：还在推进就续期
  #    （2026-10-28 01:11→01:27 实证：烤镜像 4.9G 推仓库要 16min+，fixed 死线会误杀真进度），
  #    日志停滞（>阈值）才重触发；两次停滞直接退出归因。
  _deadline=$(( $(date +%s) + BUILD_TIMEOUT ))
  _deploy_grace=$(( $(date +%s) + DEPLOY_GRACE ))
  _saw_building=0
  _retrigged=0; _live_extend=0
  while : ; do
    sleep "${POLL_INTERVAL}"
    STATE="$(_studio_state)"
    _t=$(( $(date +%s) ))
    echo "  [$(date +%H:%M:%S)] state=${STATE}"
    case "${STATE}" in
      Building) _saw_building=1 ;;
      *Fail*|*fail*|*Stop*|*Error*) echo "❌ 构建失败（state=${STATE}）"; exit 1 ;;
      Running)
        if [ "${_saw_building}" = "1" ]; then
          echo "✅ 构建+调度完成 → 进入运行日志验收"; break
        fi
        if [ "$(date +%s)" -ge "${_deploy_grace}" ]; then
          echo "❌ 触发部署后 ${DEPLOY_GRACE}s 内状态一直 Running，未见本次构建进入 Building"
          echo "   拒绝在旧部署上验收（日志会看起来干净）；确认部署请求成功或调大 DEPLOY_GRACE 后重试"
          exit 1
        fi
        echo "  （状态仍 Running：等本次部署进入 Building 再验收）" ;;
      *)
        echo "  （未知状态，继续观察）" ;;
    esac
    if [ "${STATE}" != "Building" ] || [ "${_t}" -le "${_deadline}" ]; then continue; fi
    _lastts="$(_buildlog_lastts)"
    if [ -n "${_lastts}" ]; then
      _age=$(( _t - $(_tsparse "${_lastts}") ))
    else
      _age=99999   # 无 executionStep/无日志 = runner 排队卡死（23:07/00:44 两场实证）
    fi
    if [ "${_age}" -le "${BUILD_LIVE_THRESHOLD:-420}" ] && [ "${_live_extend}" -lt "${BUILD_MAX_LIVE_EXTEND:-6}" ]; then
      _live_extend=$((_live_extend+1))
      echo "  🔎 构建日志仍在推进（最后行 ${_age}s 前，续期 ${_live_extend}/${BUILD_MAX_LIVE_EXTEND:-6}）——不重触发，宽限 10min"
      _deadline=$(( _t + 600 ))
    elif [ "${_retrigged}" = "0" ]; then
      _retrigged=1
      echo "⚠️ 构建停滞（最后行 ${_age}s 前）——自动重触发一次（runner 排队/卡死的最常见解法）"
      _api -X POST "${API}/deploy" -H 'Content-Type: application/json' \
        -d "{\"branch\":\"${BRANCH}\",\"pipeline_type\":\"build_image\"}" | head -c 200; echo
      _deadline=$(( _t + 1800 ))
    else
      echo "❌ 重触发后仍停滞（最后行 ${_age}s 前）—— 稍后 --verify-only 复核（不排除仍在收尾）；"
      echo "   或查魔搭控制台 /logs/build 人工归因"
      exit 1
    fi
  done
else
  # --verify-only：不 push；但仍需要 EXPECTED_FP 才能判定「索引是否就是仓库那次 index」
  STATE="$(_studio_state)"
  if [ "${STATE}" = "Building" ]; then
    echo "❌ 当前状态 Building：新部署尚未完成，--verify-only 会读到旧日志；等 Running 后再跑"
    exit 1
  fi
  _load_expected_fp
fi

# ─── 运行日志验收 ───────────────────────────────────────────────
echo "── 运行日志验收 ──"
FAIL=0
say() { echo "$*"; }
STARTUP_LOGS=""   # 首次见到指纹行时的日志快照：probe 完成前启动行可能已滚出当前窗口

_wait_startup_fp() {  # 轮询运行日志直到出现启动期分块指纹行（或超时）
  local deadline=$(( $(date +%s) + VERIFY_TIMEOUT ))
  while : ; do
    LOGS="$(_run_logs)"
    if [ -n "${LOGS}" ] && printf '%s\n' "${LOGS}" | grep -q '🔧 分块指纹'; then STARTUP_LOGS="${LOGS}"; return 0; fi
    if [ "$(date +%s)" -ge "${deadline}" ]; then return 1; fi
    echo "  [$(date +%H:%M:%S)] 未见启动期分块指纹行，${VERIFY_INTERVAL}s 后再取（上限 ${VERIFY_TIMEOUT}s）"
    sleep "${VERIFY_INTERVAL}"
  done
}

_wait_probe_done() {  # 轮询运行日志直到 probe 打完成行（含 infinity 冷加载）；刷新 LOGS
  local deadline=$(( $(date +%s) + PROBE_TIMEOUT ))
  while : ; do
    LOGS="$(_run_logs)"
    if [ -n "${LOGS}" ] && printf '%s\n' "${LOGS}" | grep -q '\[probe\] 启动探针通过'; then return 0; fi
    if [ "$(date +%s)" -ge "${deadline}" ]; then return 1; fi
    echo "  [$(date +%H:%M:%S)] 未见 probe 完成行，${VERIFY_INTERVAL}s 后再取（上限 ${PROBE_TIMEOUT}s）"
    sleep "${VERIFY_INTERVAL}"
  done
}

_wait_health() {  # HTTP 健康：probe 完成 ≠ Streamlit 已监听；给 app 一点启动时间
  local deadline=$(( $(date +%s) + HEALTH_TIMEOUT )) code
  while : ; do
    code="$(curl -sS -o /dev/null -w '%{http_code}' -m 5 \
      -H "Authorization: Bearer ${TOKEN}" "${HEALTH_URL}" 2>/dev/null || true)"
    [ "${code}" = "200" ] && return 0
    if [ "$(date +%s)" -ge "${deadline}" ]; then return 1; fi
    sleep 5
  done
}

if [ "${VERIFY_ONLY}" = "1" ]; then
  echo "  （--verify-only：直接读当前运行日志，不等待启动；无法证明这是本次新部署）"
  LOGS="$(_run_logs)"; STARTUP_LOGS="${LOGS}"
elif _wait_startup_fp; then
  echo "  ✅ 已见启动期分块指纹行：$(printf '%s\n' "${STARTUP_LOGS}" | grep -m1 '🔧 分块指纹' | sed 's/^ *//')"
else
  echo "  ❌ 启动后 ${VERIFY_TIMEOUT}s 内未见 '🔧 分块指纹: 索引=… / 当前=…' 行"
  echo "     新版本 probe 启动期必打这一行；未见 = 应用没走完启动（或日志接口没拉到）。"
  echo "     不再按旧契约「未见=ABSENT 放行」——那正是 2026-10-31 923/350 事故漏检的缺口。"
  FAIL=1
fi

# probe 完成行才是启动闸门真正放行的信号（指纹行早于 infinity 冷加载约 3 分钟）。
if [ "${VERIFY_ONLY}" != "1" ]; then
  if _wait_probe_done; then
    say "  ✅ 已见 probe 完成行：$(printf '%s\n' "${LOGS}" | grep -m1 '\[probe\] 启动探针通过' | sed 's/^ *//')"
  else
    say "  ❌ ${PROBE_TIMEOUT}s 内未见 '[probe] 启动探针通过'（probe 未完成/失败）"
    FAIL=1
  fi
fi

# probe 通过 ≠ Streamlit 已监听：再打一次真实 HTTP，避免 7860 未起也判 PASS。
if _wait_health; then
  say "  ✅ HTTP 健康: ${HEALTH_URL} → 200"
else
  say "  ❌ HTTP 健康检查未通过（${HEALTH_URL} 在 ${HEALTH_TIMEOUT}s 内未返回 200）"
  FAIL=1
fi

if [ -z "${LOGS}" ]; then echo "❌ 运行日志为空（状态未翻 Running 或日志接口延迟）；稍后可用 --verify-only 复跑"; exit 1; fi

# 分块指纹判定：两侧相等 + 索引侧 == EXPECTED_FP。到点未见/不等都是 FAIL（无 ABSENT 放行）。
_fp_verdict="$(printf '%s\n%s\n' "${STARTUP_LOGS}" "${LOGS}" | "${PY_BIN}" -c '
import re,sys
expected=(sys.argv[1] if len(sys.argv) > 1 else "").strip().lower()
pat=re.compile(r"分块指纹: *索引=([0-9a-fA-F]+) */ *当前=([0-9a-fA-F]+)")
pairs=[]
for line in sys.stdin.read().splitlines():
    m=pat.search(line)
    if m: pairs.append((m.group(1).lower(), m.group(2).lower()))
if not pairs:
    print("ABSENT|"); raise SystemExit(0)
bad=[p for p in pairs if p[0] != p[1]]
idx=sorted({p[0] for p in pairs})
if bad:
    print("MISMATCH|"+" ".join(i+"/"+c for i,c in pairs)); raise SystemExit(0)
if not expected:
    print("NO_EXPECTED|"+" ".join(idx)); raise SystemExit(0)
if expected not in idx:
    print("EXPECTED_MISMATCH|"+" ".join(idx)); raise SystemExit(0)
print("PASS|"+" ".join(idx))' "${EXPECTED_FP}")"
case "${_fp_verdict}" in
  PASS*)
    say "  ✅ 分块指纹两侧一致且 == EXPECTED_FP（索引=${_fp_verdict#*|}）" ;;
  ABSENT*)
    say "  ❌ 运行日志里没有 '🔧 分块指纹: 索引=… / 当前=…' 行（启动行缺失或已被日志窗口滚掉）"; FAIL=1 ;;
  MISMATCH*)
    say "  ❌ 分块指纹不一致（索引/当前）：${_fp_verdict#*|}"
    say "     垃圾桶在吃过期分块——镜像里的 storage 与应用层数据不同源"; FAIL=1 ;;
  EXPECTED_MISMATCH*)
    say "  ❌ 索引侧指纹 ${_fp_verdict#*|} ≠ EXPECTED_FP=${EXPECTED_FP}"
    say "     镜像里的索引不是仓库清单那一次 index 的产物（storage 与 manifest 不同源）"; FAIL=1 ;;
  NO_EXPECTED*)
    say "  ❌ EXPECTED_FP 为空（--skip-preflight 且清单不可读）→ 无法证明索引与仓库数据同源"; FAIL=1 ;;
  *)
    say "  ❌ 分块指纹判定异常：${_fp_verdict}"; FAIL=1 ;;
esac

# 词表指纹启动行：两边相等 → PASS；不等 → FAIL（稀疏通道已错配，召回会静默下降）。
# 未见行不阻断：平台日志行会被 ~2KB 截断/丢行（page_size=100 已尽量补全），且稀疏侧
# 一致性仍由检索期词表闸门长期兜底；「分块指纹行」才是必见判据。
_lex_verdict="$(printf '%s\n%s\n' "${STARTUP_LOGS}" "${LOGS}" | "${PY_BIN}" -c '
import re,sys
pat=re.compile(r"词表指纹: *索引=([0-9a-fA-F]+) */ *当前=([0-9a-fA-F]+)")
pairs=[]
for line in sys.stdin.read().splitlines():
    m=pat.search(line)
    if m: pairs.append((m.group(1).lower(), m.group(2).lower()))
if not pairs:
    print("ABSENT|"); raise SystemExit(0)
bad=[p for p in pairs if p[0] != p[1]]
print(("FAIL|" if bad else "PASS|") + " ".join(i+"/"+c for i,c in pairs))')"
case "${_lex_verdict}" in
  PASS*)
    say "  ✅ 词表指纹两侧一致（${_lex_verdict#*|}）" ;;
  FAIL*)
    say "  ❌ 词表指纹不一致（索引/当前）：${_lex_verdict#*|}"
    say "     稀疏通道词空间已错配，检索会静默下降——应在同一份词表/Qdrant 版本下重跑 sparse 后重新发布" ; FAIL=1 ;;
  *)
    say "  ℹ️ 未见启动期 🧮 词表指纹行（平台日志截断/尚未滚动完，不阻断；稀疏侧仍由检索期闸门兜底）" ;;
esac

printf '%s\n' "${LOGS}" | grep -q "📦 \[模型装载\]" \
  && say "  ✅ 模型装载行: $(printf '%s\n' "${LOGS}" | grep -m1 '📦 \[模型装载\]' | sed 's/^ *//')" \
  || say "  ⚠️ 未见到模型装载行"
printf '%s\n' "${LOGS}" | grep -cE '\[模型落位\]|检索模型落位' >/dev/null \
  && say "  ✅ 有模型落位行 ×$(printf '%s\n' "${LOGS}" | grep -cE '\[模型落位\]|检索模型落位')" \
  || say " （无模型落位行）"

if printf '%s\n' "${LOGS}" | grep -q "RuntimeError"; then
  say "  ❌ 运行日志出现 RuntimeError:"; printf '%s\n' "${LOGS}" | grep -n "RuntimeError" | head -3; FAIL=1
else say "  ✅ 无 RuntimeError"; fi
# 启动编排失败（❌ [probe] 是 probe 退出非 0 触发 SIGTERM 退役容器的那类行）必须算失败——不然 app
# 没起来、日志干净没错误的"空跑"会被误判成验收 PASS。
if printf '%s\n' "${LOGS}" | grep -q '❌ \[probe\]'; then
  say "  ❌ 运行日志出现 ❌ [probe]（启动探针失败）:"; printf '%s\n' "${LOGS}" | grep '❌ \[probe\]' | head -3; FAIL=1
else say "  ✅ 无 ❌ [probe]"; fi
printf '%s\n' "${LOGS}" | grep -q '\[probe\] infinity 就绪' \
  && say "  ✅ infinity: $(printf '%s\n' "${LOGS}" | grep -m1 '\[probe\] infinity 就绪' | sed 's/^ *//')" \
  || say "  ⚠️ 未见到 infinity 就绪行（torch/http 后端不编排或尚未就绪）"
if printf '%s\n' "${LOGS}" | grep -q "❌"; then
  say "  ⚠️ 有 ❌ 行（人工过目是否有致命项）:"; printf '%s\n' "${LOGS}" | grep "❌" | tail -5
fi

if [ "${FAIL}" = "0" ]; then echo "🎯 验收 PASS"; else echo "🛑 验收 FAIL"; exit 1; fi
