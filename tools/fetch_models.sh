#!/usr/bin/env bash
# ── 构建期模型下载（自包含；2026-11-22 从 start.sh 迁出，运行时不再使用）──
# 唯一用途：给 Docker base 镜像/外部构建补齐 bge-m3、bge-reranker-v2-m3 与 GGUF 权重。
# 运行时（probe/app/infinity）只做文件存在检查，绝不下载（服务消亡计划 S8/S12）。
#
# 用法: bash tools/fetch_models.sh [dest] [group...]
#   dest   目标目录（缺省 /models；本地调试常用 ./models）
#   group  ∈ {gguf|bge-m3|bge-reranker-v2-m3|all}，缺省 all
#
# 策略（与旧 start.sh _fetch_models 逐字一致）：按组幂等补齐；aria2 多连接 +
# curl -C - 续传补齐 + 3 轮重试 + 终局字节校验（缺一个字节都不放行）。
set -euo pipefail

_log() { printf '[fetch-models] %s\n' "${*}"; }
_die() { printf '[fetch-models] ❌ %s\n' "${*}" >&2; exit 1; }

# curl 单文件下载/补齐：aria2 残留补齐、无 aria2 时的降级下载共用。
_fetch_curl_one() {
    local _url="${1}" _file="${2}" _max_time="${3:-1800}"
    _log "curl 下载: ${_file}"
    # -C - 先续传 aria2/上一轮 curl 留下的前缀字节（aria2 --file-allocation=none，落盘即真实
    # 已下载量，可直接作 Range 起点）；续传被拒（服务端不支持 Range / 前缀异常）再整文件重下。
    # 返回值交给调用方处置：补齐循环里单文件失败**不再 _die 杀死整次构建**——build 2026-10-27
    # 21:34 正是这样死于"一个文件补齐失败=全部报废"；外层重试轮 + 终局校验兜底。
    if curl -fL --http1.1 -C - --connect-timeout 20 --max-time "${_max_time}" \
        --retry 5 --retry-delay 3 --retry-all-errors -o "${_file}" "${_url}"; then
        return 0
    fi
    _log "curl 续传未成功，整文件重下: ${_file}"
    rm -f "${_file}"
    curl -fL --http1.1 --connect-timeout 20 --max-time "${_max_time}" \
        --retry 5 --retry-delay 3 --retry-all-errors -o "${_file}" "${_url}"
}

_fetch_models() {
    local _dest="${1:-/models}"; shift
    local _groups="${*:-all}"
    # 组名 = 模型目录名（gguf 是唯一的例外，目录 "_gguf" 以外的特判）。
    case " ${_groups} " in *" all "*) _groups="gguf bge-m3 bge-reranker-v2-m3" ;; esac
    local _bge="https://modelscope.cn/models/BAAI/bge-m3/resolve/master"
    local _rr="https://modelscope.cn/models/BAAI/bge-reranker-v2-m3/resolve/master"
    local _gguf_rel="_gguf/MiniCPM5-2B-Q4_K_M.gguf"
    local _gguf_url="https://modelscope.cn/models/OpenBMB/MiniCPM5-2B-gguf/resolve/master/MiniCPM5-2B-Q4_K_M.gguf"
    # rel|url|size（size 必须与源站一字节不差；GGUF 无稳定清单大小，单独按 >100MB 校验）
    local _entries=(
        "bge-m3/colbert_linear.pt|${_bge}/colbert_linear.pt|2100674"
        "bge-m3/config.json|${_bge}/config.json|687"
        "bge-m3/config_sentence_transformers.json|${_bge}/config_sentence_transformers.json|123"
        "bge-m3/modules.json|${_bge}/modules.json|349"
        # ST 池化元文件：modules.json 的 "1_Pooling" 路径指向它。缺了 infinity 的
        # ST 引擎会把模型路径当 HF repo id 去 snapshot_download → HFValidationError
        # rc=3（2026-10-31 本地实证；镜像 base 层也曾缺此文件）。
        "bge-m3/1_Pooling/config.json|${_bge}/1_Pooling/config.json|191"
        "bge-m3/pytorch_model.bin|${_bge}/pytorch_model.bin|2271145830"
        "bge-m3/sentence_bert_config.json|${_bge}/sentence_bert_config.json|54"
        "bge-m3/sentencepiece.bpe.model|${_bge}/sentencepiece.bpe.model|5069051"
        "bge-m3/sparse_linear.pt|${_bge}/sparse_linear.pt|3516"
        "bge-m3/special_tokens_map.json|${_bge}/special_tokens_map.json|964"
        "bge-m3/tokenizer.json|${_bge}/tokenizer.json|17098108"
        "bge-m3/tokenizer_config.json|${_bge}/tokenizer_config.json|444"
        "bge-reranker-v2-m3/config.json|${_rr}/config.json|795"
        "bge-reranker-v2-m3/model.safetensors|${_rr}/model.safetensors|2271071852"
        "bge-reranker-v2-m3/sentencepiece.bpe.model|${_rr}/sentencepiece.bpe.model|5069051"
        "bge-reranker-v2-m3/special_tokens_map.json|${_rr}/special_tokens_map.json|964"
        "bge-reranker-v2-m3/tokenizer.json|${_rr}/tokenizer.json|17098273"
        "bge-reranker-v2-m3/tokenizer_config.json|${_rr}/tokenizer_config.json|1173"
    )
    # 组过滤：按 rel 的一级目录名匹配（gguf 不在 _entries 里，单独开关）
    local _sel=() _item _rel _url _size
    for _item in "${_entries[@]}"; do
        _rel="${_item%%|*}"
        case " ${_groups} " in *" ${_rel%%/*} "*) _sel+=("${_item}") ;; esac
    done
    local _want_gguf=0
    case " ${_groups} " in *" gguf "*) _want_gguf=1 ;; esac

    local _attempt _input _file _dir _got _need _ok
    for _attempt in 1 2 3; do
        # —— 收集本组缺失文件（幂等：完整即跳过；不完整的把 .aria2 控制文件与数据文件
        #    一起重置 —— 只删数据会留下孤儿控制文件，反而让 aria2 续传错乱）——
        _input="$(mktemp "${TMPDIR:-/tmp}/rag-models.XXXXXX")"
        _need=0
        for _item in ${_sel[@]+"${_sel[@]}"}; do
            IFS='|' read -r _rel _url _size <<< "${_item}"
            _file="${_dest}/${_rel}"
            if [ -f "${_file}" ]; then
                _got="$(wc -c < "${_file}" | tr -d '[:space:]')"
                [ "${_got}" = "${_size}" ] && { _log "跳过已就绪: ${_rel}"; continue; }
            fi
            rm -f "${_file}" "${_file}.aria2"
            _dir="${_dest}/$(dirname "${_rel}")"
            mkdir -p "${_dir}"
            printf '%s\n  dir=%s\n  out=%s\n' "${_url}" "${_dir}" "$(basename "${_rel}")" >> "${_input}"
            _need=1
        done
        if [ "${_want_gguf}" = 1 ]; then
            _file="${_dest}/${_gguf_rel}"
            mkdir -p "$(dirname "${_file}")"
            _got="$(wc -c < "${_file}" 2>/dev/null | tr -d '[:space:]' || true)"
            if [ -z "${_got}" ] || [ "${_got}" -le 100000000 ]; then
                rm -f "${_file}" "${_file}.aria2"
                printf '%s\n  dir=%s\n  out=%s\n' "${_gguf_url}" "$(dirname "${_file}")" "$(basename "${_file}")" >> "${_input}"
                _need=1
            fi
        fi
        if [ "${_need}" = 0 ]; then
            rm -f "${_input}"
            _log "第 ${_attempt} 轮：本组文件全部就绪，无需下载"
            break
        fi
        # —— aria2 多连接（max-tries=10 抗 CDN 抖动；summary-interval=30 止住进度刷屏）。
        #    失败不致命：交给 curl 续传补齐，再不行还有外层重试轮 —— 此前的组合拳是
        #    "aria2 一次定生死 + 补齐分支调用未定义函数"，任何抖动都直接 BuildFailed。
        if command -v aria2c >/dev/null 2>&1; then
            _log "aria2 多连接下载模型（第 ${_attempt}/3 轮）"
            aria2c -i "${_input}" \
                --max-concurrent-downloads=8 --split=16 --max-connection-per-server=16 \
                --min-split-size=1M --file-allocation=none --continue=true \
                --allow-overwrite=true --auto-file-renaming=false \
                --connect-timeout=20 --timeout=120 \
                --retry-wait=3 --max-tries=10 --summary-interval=30 \
                --console-log-level=warn \
                || _log "⚠️ aria2 返回非零（第 ${_attempt} 轮），尝试 curl 续传补齐"
        else
            _log "未找到 aria2c，使用 curl 顺序下载（第 ${_attempt}/3 轮）"
            for _item in ${_sel[@]+"${_sel[@]}"}; do
                IFS='|' read -r _rel _url _size <<< "${_item}"
                _file="${_dest}/${_rel}"
                _got="$(wc -c < "${_file}" 2>/dev/null | tr -d '[:space:]' || true)"
                [ "${_got}" = "${_size}" ] && continue
                _fetch_curl_one "${_url}" "${_file}" 1200 || true
            done
            if [ "${_want_gguf}" = 1 ]; then
                _file="${_dest}/${_gguf_rel}"
                _got="$(wc -c < "${_file}" 2>/dev/null | tr -d '[:space:]' || true)"
                if [ -z "${_got}" ] || [ "${_got}" -le 100000000 ]; then
                    _fetch_curl_one "${_gguf_url}" "${_file}" || true
                fi
            fi
        fi
        # —— aria2 部分失败/断连时，curl -C - 从已落盘前缀续传补齐；失败只记日志，
        #    由本轮校验 + 外层重试接手（绝不在这里 _die）——
        for _item in ${_sel[@]+"${_sel[@]}"}; do
            IFS='|' read -r _rel _url _size <<< "${_item}"
            _file="${_dest}/${_rel}"
            _got="$(wc -c < "${_file}" 2>/dev/null | tr -d '[:space:]' || true)"
            if [ "${_got}" != "${_size}" ]; then
                _log "curl 补齐: ${_rel}"
                _fetch_curl_one "${_url}" "${_file}" || true
            fi
        done
        if [ "${_want_gguf}" = 1 ]; then
            _file="${_dest}/${_gguf_rel}"
            _got="$(wc -c < "${_file}" 2>/dev/null | tr -d '[:space:]' || true)"
            if [ -z "${_got}" ] || [ "${_got}" -le 100000000 ]; then
                _log "curl 补齐: ${_gguf_rel}"
                _fetch_curl_one "${_gguf_url}" "${_file}" || true
            fi
        fi
        rm -f "${_input}"
        # —— 本轮校验：全过提前收工；否则带着缺口进下一轮 ——
        _ok=1
        for _item in ${_sel[@]+"${_sel[@]}"}; do
            IFS='|' read -r _rel _url _size <<< "${_item}"
            _got="$(wc -c < "${_dest}/${_rel}" 2>/dev/null | tr -d '[:space:]' || true)"
            [ "${_got}" = "${_size}" ] || { _ok=0; _log "⚠️ 第 ${_attempt} 轮未完成: ${_rel}（期望 ${_size}，实际 ${_got:-缺失}）"; }
        done
        if [ "${_want_gguf}" = 1 ]; then
            _got="$(wc -c < "${_dest}/${_gguf_rel}" 2>/dev/null | tr -d '[:space:]' || true)"
            { [ -n "${_got}" ] && [ "${_got}" -gt 100000000 ]; } || { _ok=0; _log "⚠️ 第 ${_attempt} 轮未完成: ${_gguf_rel}"; }
        fi
        [ "${_ok}" = 1 ] && break
        [ "${_attempt}" = 3 ] || sleep 5
    done
    # —— 终局校验（fail-closed：缺一个字节都不放行，宁可使构建失败也不入库残缺产物）——
    for _item in ${_sel[@]+"${_sel[@]}"}; do
        IFS='|' read -r _rel _url _size <<< "${_item}"
        _got="$(wc -c < "${_dest}/${_rel}" 2>/dev/null | tr -d '[:space:]' || true)"
        [ "${_got}" = "${_size}" ] || _die "模型文件大小不符: ${_rel}（期望 ${_size}，实际 ${_got:-缺失}）"
    done
    if [ "${_want_gguf}" = 1 ]; then
        _got="$(wc -c < "${_dest}/${_gguf_rel}" 2>/dev/null | tr -d '[:space:]' || true)"
        { [ -n "${_got}" ] && [ "${_got}" -gt 100000000 ]; } || _die "GGUF 文件缺失或过小: ${_gguf_rel}"
    fi
    # 成功下载时 aria2 会自删控制文件；这里兜底清残留，绝不混进最终镜像
    find "${_dest}" -name "*.aria2" -delete 2>/dev/null || true
    _log "模型下载完成: ${_dest}（组: ${_groups}）"
}

_fetch_models "$@"
