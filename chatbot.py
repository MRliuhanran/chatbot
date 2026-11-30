# ── 单文件分层架构：依赖方向（只允许向下）──
# L1 配置/日志/硬件/运行态  →  L2 纯函数（domain）  →  L3 适配器（I/O/资源）
#   →  L4 检索引擎（只依赖协议）  →  L5 编排（run_turn/CLI）  →  L6 Streamlit UI
# 约定：
#   · L2 纯函数不读全局配置、不碰 st/网络/磁盘；需要配置时显式传参。
#   · L3 适配器独占 requests/qdrant_client/torch 的 IO 与生命周期。
#   · L4 只依赖 L3 的 Protocol；L6 是唯一允许 import streamlit 的层。
#   · 指纹单元（_CHUNKING_CODE_UNITS / _embed_http_code_key / lexicon_fingerprint
#     列出的函数）源码禁改：改名/加装饰器/改空白都会让 inspect.getsource 变化 → 全量重建。
#     （_embed_code_fingerprint 已删：npz 缓存时代指纹机，2026-11-17 死码复审退役。）
#     嵌入侧同理有第二套身份键 _embed_http_code_key（http_embeddings/_model_http_json/
#     HttpEmbeddingBackend 源码哈希）：改这几处函数 = 服务"嵌入代码"换代，收藏集收编
#     闸门与 embed_parity.json 凭证全部失效，index 会全量重算 —— 属预期，不做外科手术。
# ── 基础设施：环境配置与日志 ──
from __future__ import annotations

import argparse
import ast
import asyncio
import atexit
import contextlib
import copy
import datetime
import glob
import hashlib
import json
import logging
import math
import os
import queue
import re
import sqlite3
import sys
import threading
import time
import traceback
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import wraps
from logging.handlers import RotatingFileHandler
from typing import Any, Callable, Protocol, Sequence

try:
    from dotenv import load_dotenv
except ImportError as exc:
    raise ImportError("缺少依赖 python-dotenv（配置会静默退到代码默认值），安装: pip install python-dotenv") from exc
# pydantic：D5 组件解耦把 env_int/env_float 的解析内核换成 TypeAdapter（见下方常量区）。
# 与 dotenv 同款 try/except —— 缺包时具名报错而不是裸 ImportError 堆栈；必须在
# load_dotenv() 这条模块级语句之前 import，否则 ruff E402（模块级代码后的 import）。
try:
    from pydantic import TypeAdapter, ValidationError
except ImportError as exc:
    raise ImportError("缺少依赖 pydantic（env_* 配置解析用，pydantic-settings 同族），安装: pip install pydantic") from exc
# index/sparse 单例锁内核（2026-11-18）：FileLock = fcntl.flock，进程消亡由内核释放，
# 不存在陈旧锁/PID 复用（详见 INDEX_LOCK_FILE 段注释）。纯 py 小依赖，直接 import。
from filelock import FileLock, Timeout
load_dotenv()

# ── 启动副作用 ──
# 本地 Ollama/Qdrant 不走系统代理（否则 requests 可能被劫持而超时）。
# 幂等：重复 import（reload/测试）时把历史已写入的 NO_PROXY 一并拼进来去重，
# 不会因为再跑一次就把旧值再包一层。
# 两个变量都读：旧写法只读大写 NO_PROXY —— 用户只导出小写 no_proxy（urllib 同样尊重）
# 时，旧值随后被双向覆盖 -> 对内网主机的绕过规则被静默清空、请求改走系统代理。
_proxy_src = f"{os.environ.get('NO_PROXY', '')} {os.environ.get('no_proxy', '')}".replace(",", " ")
_proxy_parts = [p.strip() for p in _proxy_src.split()]
_loopback = ",".join(dict.fromkeys(p for p in _proxy_parts + ["127.0.0.1", "localhost", "::1"] if p))
os.environ["NO_PROXY"] = os.environ["no_proxy"] = _loopback
del _proxy_src, _proxy_parts, _loopback
warnings.filterwarnings("ignore", message="Token indices sequence length is longer than the specified maximum")


# ── env_* 配置解析内核：pydantic TypeAdapter（2026-11-10 组件解耦 D5）──
# "字符串→int/float" 的解析交给 pydantic 的 Rust 核心（pydantic-core），替换裸 int()/float()。
# 语义实测（本机 pydantic 2.11.7 × 内建，行为矩阵 69 case 新旧对拍零漂移）：
#   与内建全同：下划线千分位 12_3=123、首尾空白容忍 " 42 "、"12\n"、+5/-5、'.5'=0.5、
#     '5.'=5.0、'1e3'=1000.0、nan/inf、'1e400'=inf（上溢到 inf）、'1_0.5'=10.5；
#     一致拒绝：int 侧 12.5/0x10/'1e3'/全角+号'＋５'，float 侧 12,5/0x1p3/'＋１.５'。
#   唯一分叉：pydantic **拒绝非 ASCII 的 Unicode 十进制数字**（全角 '１２３'、
#     阿拉伯-印度 '٣٤٥'），而内建 int()/float() 解析它们（int('１２３')=123、
#     float('١.٥')=1.5）—— .env 手改时全角数字是输入法事故的常见产物，旧代码静默吃下。
#     为零漂移在 except 里垫一层内建兜底（下）；兜底也失败才抛原文案。
# 报错类型分叉：pydantic 抛 ValidationError（是 ValueError 子类），except 捕它后翻译回
#   原来的 ValueError 具名文案 —— 函数签名与报错文案逐字节保持（启动报错可读性契约不换）。
_ENV_INT = TypeAdapter(int)
_ENV_FLOAT = TypeAdapter(float)


def env_int(name, default):
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return _ENV_INT.validate_python(raw.strip())
    except ValidationError:
        try:  # Unicode 数字兜底：内建 int() 比 pydantic 多吃全角/阿拉伯-印度数字（分叉见上），垫回同语义
            return int(raw.strip())
        except ValueError:
            raise ValueError(f"环境变量 {name}={raw!r} 不是合法整数") from None


def env_float(name, default):
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return _ENV_FLOAT.validate_python(raw.strip())
    except ValidationError:
        try:  # 同 env_int：float() 的 Unicode 数字超集语义垫回（'١.٥'=1.5、'１２３'=123.0）
            return float(raw.strip())
        except ValueError:
            raise ValueError(f"环境变量 {name}={raw!r} 不是合法浮点数") from None


def env_int_min(name, default, minimum):
    val = env_int(name, default)
    if val < minimum:
        raise ValueError(f"环境变量 {name}={val!r} 小于允许的最小值 {minimum}")
    return val


def env_float_min(name, default, minimum):
    val = env_float(name, default)
    if val < minimum:
        raise ValueError(f"环境变量 {name}={val!r} 小于允许的最小值 {minimum}")
    return val


_ENV_TRUE = ("1", "true", "yes", "on")
_ENV_FALSE = ("0", "false", "no", "off")


def env_bool(name, default):
    """布尔配置：只认显式真/假集合，其余取值**报错**。

    旧写法把 0/false/no/off 之外的一切都当真：RAG_EMBED_CACHE=flase（拼错）、
    =2、=禁用 都会静默取真，缓存、别名这些开关于是"配了等于没配"，
    且日志里看不出任何异常（失效原型：静默）。与 env_int/env_choice 一样具名报错。
    """
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in _ENV_TRUE:
        return True
    if val in _ENV_FALSE:
        return False
    raise ValueError(
        f"环境变量 {name}={raw!r} 不是合法布尔值（真: {'/'.join(_ENV_TRUE)}，假: {'/'.join(_ENV_FALSE)}）"
    )


def env_choice(name, default, allowed):
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val not in allowed:
        raise ValueError(f"环境变量 {name}={raw!r} 不在允许取值 {sorted(allowed)} 内")
    return val


def env_int_any(default, *names):
    """按顺序取第一个已设置且非空的名字（等价旧代码的 os.getenv(a) or os.getenv(b) 链），
    但解析失败时报出**具体那个**名字 —— 裸 int() 只抛 "invalid literal"，指不到变量。"""
    for name in names:
        raw = os.getenv(name)
        if raw is not None and raw.strip():
            return env_int(name, default)
    return default


# ── 机器规格探测：离线负载能用的核数与内存 ──
# tools/hw_profile.sh 是 shell 侧的**唯一实现**，但它派生的是线程族（OMP/MKL/Ollama/torch）并把
# THREADS 封顶 8 —— 那是在线推理的合理策略（再多线程只是互相争抢）；离线批处理（process 的
# 分块池、index 的写批、sparse 的页更新）要的是**真实核数**：16 核机器上只开 8 路就是白丢
# 一半算力。另外 chatbot.py 也可能被直接调用（不经 run_local.sh / entrypoint.sh），那时 shell
# 侧的派生根本没跑过。故 Python 侧再探一次，规则与 hw_profile.sh 同源：
#   CORES ：HW_CORES（契约值，不封顶）→ cgroup v2 cpu.max → cgroup v1 cpu.cfs_quota_us → nproc/sysctl
#   MEM_MB：HW_MEM_MB → cgroup v2 memory.max → cgroup v1 memory.limit_in_bytes → sysconf/meminfo
# 显式覆盖优先的语义一致：环境里写了就用，探测只当默认值。探测失败 → 安全回退（核数 4、内存未知）。
_HW_PROBE: dict = {}


def _probe_positive_int(name):
    """环境变量的正整数读法；未设/空/非法都返回 None（探测失败不抛，由调用方回退）。"""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    try:
        val = int(raw.strip())
    except ValueError:
        return None
    return val if val > 0 else None


def _cgroup_facts():
    """从 cgroup v2/v1 读取 CPU 配额与内存上限（容器内机器事实）。

    tools/hw_profile.py 已删除；这里保留最小实现，避免 Docker 容器把 2vCPU/8G
    误判成 4 核/内存未知。探测失败返回 (None, None)，由 _hw_facts 走安全回退。
    """
    cores = None
    mem_mb = None
    try:
        with open("/sys/fs/cgroup/cpu.max", encoding="utf-8") as f:
            quota, period = f.read().split()[:2]
        if quota != "max" and int(period) > 0:
            cores = max(1, (int(quota) + int(period) - 1) // int(period))
    except Exception:
        try:
            with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", encoding="utf-8") as f:
                quota = int(f.read().strip())
            with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", encoding="utf-8") as f:
                period = int(f.read().strip())
            if quota > 0 and period > 0:
                cores = max(1, (quota + period - 1) // period)
        except Exception:
            pass
    try:
        for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
            try:
                with open(path, encoding="utf-8") as f:
                    raw = f.read().strip()
            except OSError:
                continue
            if raw and raw != "max":
                limit = int(raw)
                if 0 < limit < (1 << 60):
                    mem_mb = limit // (1024 * 1024)
                    break
    except Exception:
        pass
    return cores, mem_mb


def _hw_facts():
    """(核数, 内存MB, 来源串)。环境变量优先 → cgroup → os.cpu_count/psutil → 线程族回退。

    2026-11-01：macOS 没有 /proc/cgroup，旧实现探测失败后核数写死 4、内存 None ——
    裸跑 process 只开 1 路、index 只用 4 线程、写批退化成 1 路（实测吃过 88 分钟）。
    这里补 os.cpu_count() 与 psutil/sysctl 总内存，让本机与 Linux 容器使用同一套事实。
    """
    cached = _HW_PROBE.get("facts")
    if cached:
        return cached
    cores = _probe_positive_int("HW_CORES")
    mem = _probe_positive_int("HW_MEM_MB")
    src = []
    if cores:
        src.append(f"HW_CORES={cores}")
    if mem:
        src.append(f"HW_MEM_MB={mem}")
    if not cores or not mem:
        cg_cores, cg_mem = _cgroup_facts()
        if not cores and cg_cores:
            cores = cg_cores
            src.append(f"cgroup→{cg_cores}核")
        if not mem and cg_mem:
            mem = cg_mem
            src.append(f"cgroup→{cg_mem}MB")
    if not cores:
        # 线程族显式配置优先于自动探测：用户设了就是要用它
        for name in ("HW_THREADS", "TORCH_NUM_THREADS", "OMP_NUM_THREADS"):
            cores = _probe_positive_int(name)
            if cores:
                src.append(f"回退 {name}={cores}")
                break
    if not cores:
        detected = os.cpu_count()
        if detected:
            cores = int(detected)
            src.append(f"os.cpu_count→{cores}核")
    if not mem:
        total = _mem_total_mb()
        if total:
            mem = total
            src.append(f"psutil/sysctl→{mem}MB")
    facts_out = (max(1, int(cores)) if cores else 4, mem if mem else None, " + ".join(src) or "探测失败→安全回退(4 核/内存按紧张)")
    _HW_PROBE["facts"] = facts_out
    return facts_out


def hw_cores():
    """离线负载可用核数（**不封顶**）。"""
    return _hw_facts()[0]


def hw_mem_mb():
    """可用内存（MB）；未知返回 None（调用方按"内存紧张"处理）。"""
    return _hw_facts()[1]


def hw_report():
    """审计行：为什么是 N 路（与 hw_profile 的 [hw] 行同一意图，日志里要能一眼归因）。"""
    cores, mem, src = _hw_facts()
    return f"cores={cores} mem={str(mem) + 'MB' if mem else '未知(按内存紧张回退)'} 来源={src}"


def _mem_available_mb():
    """当前可开内存 MB，**取保守口径（宁可报小、绝不报大）**。

    · 坑：Docker 默认不隔离 /proc/meminfo —— 容器里读到的常是**宿主机**的数（宿主可能
      剩 12G，cgroup 限额 8G 却已被本容器用满）。单信它会误判"有余量"→ 水位豁免放行
      → 检索与生成同驻 → cgroup OOM kill。因此这里同时读 cgroup 头寸
      （memory.max - memory.current；v1 用 usage/limit），与宿主 MemAvailable 取 min。
      报小的失真方向是安全的：current 把可回收的 file 页也算进占用 → 头寸偏小 → gate
      倾向照卸，不会导向"误判有余量"的死亡方向。
    · 探测不到时返回 None —— 调用方必须按"闸门不可用"跳过，而不是拿 None 当无穷大。
    2026-11-01：补 psutil.virtual_memory().available —— macOS 上这是唯一可用的读数，
    没有它 index 内存闸门会在本机永远 fail-open（等于没有保护）。
    """
    readings = []
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    readings.append(int(line.split()[1]) // 1024)
                    break
    except Exception:
        pass
    for _cur, _lim in (("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.max"),
                       ("/sys/fs/cgroup/memory.usage_in_bytes", "/sys/fs/cgroup/memory.limit_in_bytes")):
        try:
            with open(_cur, encoding="utf-8") as f1:
                _u = int(f1.read().strip()) // 1024
            with open(_lim, encoding="utf-8") as f2:
                _raw = f2.read().strip()
            if _raw == "max":
                continue
            _lim_kb = int(_raw) // 1024
            if _lim_kb > (1 << 40):      # v1"未设限额"是一个天文数——按无限处理，不产头寸
                continue
            readings.append(max(0, _lim_kb - _u))
        except Exception:
            continue
    try:
        import psutil
        readings.append(max(0, int(psutil.virtual_memory().available // (1024 * 1024))))
    except Exception:
        pass
    return min(readings) if readings else None


# 单路离线 worker 的常驻内存量级（解释器 + 库 + 一份工作集）；内存未知 → 只开 1 路（与
# hw_profile.sh「内存未知按紧张处理」同一回退）。核数封顶、内存封底，两个都是机器事实。
_OFFLINE_WORKER_MEM_MB = 768
# 每一路写批在内存里驻留的点批（WRITE_BATCH 条稠密向量 + 序列化副本）量级
_WRITE_WORKER_MEM_MB = 512


def offline_workers(mem_mb=None, unit_mb=_OFFLINE_WORKER_MEM_MB):
    """离线池并行度 = min(核数, 可用内存 / 单路常驻)。

    2026-11-01：内存口径从"整机总量"改为"当前可用量 - 512MB 安全垫" —— 同机还有
    serve/infinity 时把 8 路全开会把机器压进 swap；可用量未知才退回总量。
    """
    mem = hw_mem_mb() if mem_mb is None else mem_mb
    if mem_mb is None:
        avail = _mem_available_mb()
        if avail is not None:
            usable = max(512, avail - 512)
            mem = min(mem, usable) if mem else usable
    by_mem = max(1, mem // unit_mb) if mem else 1
    return max(1, min(hw_cores(), by_mem))


# （已删除）embed_batch_size()（2026-11-17 无效逻辑复审，43 行连实测梯度表）：批大小现按
# 链路各自单点——构建稠密走 RAG_HTTP_EMBED_BATCH，进程内备胎 ST encode 用库默认批；
# 本函数的唯一消费者只剩 [profile] 日志一行（读数无行为影响）。旧 torch 全量重算时代的
# 实测依据（MPS 16 最优、CPU 32 最优、<4096MB 退一档）随该路退役，见 git 历史。


# ── Qdrant 写批并发度：Little 定律 + 实测平台，不照抄核数 ──
# 并发 = 目标吞吐 × 单批往返时延（RTT），两个数都是**实测**的（本机 Qdrant，21255 点 /
# 22 批 × 1000 点，稠密 1024 维 + 稀疏 Document，与 index 写入路径同一套 points）：
#   1 路：写批墙钟 37.0 / 42.1s（505~574 点/秒），单批 = 构造 0.10s + 往返 1.57s
#   4 路：17.1 / 27.5 / 32.3s（658~1246 点/秒）
#   8 路：21.4 / 21.6 / 29.1s（730~982 点/秒）      ← 平台
#  12 路：21.5s（988 点/秒）                        ← 不再涨
# 故 Little 下限（1000 点/秒 × 1.5s ÷ 1000 点/批 = 1.5 → 2 路）只是"把往返等待藏住"的
# 下限；曲线要到 4~8 路才平，因为**客户端构造 points（emb.tolist + JSON）在 GIL 下也会
# 排队**，需要额外线程互相搭桥。取 max(4, 2×Little) 为平台起点，再用核数/内存/批数收口。
QDRANT_BATCH_RTT_S = 1.5        # 1 路并发时单批（1000 点）实测墙钟（秒）——原 1.0 是猜的
QDRANT_TARGET_PPS = 1000        # 实测平台吞吐（点/秒）


def qdrant_write_workers(batch_count, mem_mb=None):
    """Qdrant 写批/页并发度：Little 下限 × GIL 搭桥系数，再按核数、内存、批数收口。"""
    mem = hw_mem_mb() if mem_mb is None else mem_mb
    by_little = (QDRANT_TARGET_PPS * QDRANT_BATCH_RTT_S + WRITE_BATCH - 1) // WRITE_BATCH
    by_mem = max(1, mem // _WRITE_WORKER_MEM_MB) if mem else 1
    return max(1, min(hw_cores(), by_mem, max(1, batch_count), max(4, by_little * 2)))


# （已删除）embed_batch_note：批大小的日志解释函数，2026-10-15 commit 1c95edf 之后调用点
# 丢失（批大小来源日志改在调用处内联），全仓零调用；"值 + 依据"的日志职责已由
# hw_report() 直接承担，这个包装没有第二读者。


def _mem_total_mb():
    """整机总内存 MB：HW_MEM_MB → cgroup 限额 → psutil 总量 → macOS sysctl；失败 None。

    与 hw_mem_mb() 的区别：这里是"机器有多少"，不看当前可用量；预算档（精度/批大小）
    必须用稳定的整机事实，不能随浏览器开合而变化，否则构建与查询会得出两个 dtype。
    """
    env = _probe_positive_int("HW_MEM_MB")
    if env:
        return env
    _, cg_mem = _cgroup_facts()
    if cg_mem:
        return cg_mem
    try:
        import psutil
        return max(1, int(psutil.virtual_memory().total // (1024 * 1024)))
    except Exception:
        pass
    if sys.platform == "darwin":
        try:
            import subprocess
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=3
            ).stdout.strip()
            if out.isdigit():
                return max(1, int(out) // (1024 * 1024))
        except Exception:
            pass
    return None


_POWER_PROBE: dict = {"ts": 0.0, "state": None}


def _detect_power():
    """macOS 电源/低电量模式探测（30s 缓存）。非 macOS 或探测失败返回 None。"""
    now = time.time()
    if _POWER_PROBE.get("state") is not None and now - float(_POWER_PROBE.get("ts") or 0.0) < 30.0:
        return _POWER_PROBE["state"]
    state = None
    if sys.platform == "darwin":
        try:
            import subprocess
            batt = subprocess.run(
                ["pmset", "-g", "batt"], capture_output=True, text=True, timeout=3
            ).stdout
            source = "battery" if "Battery Power" in batt else ("ac" if "AC Power" in batt else "unknown")
            cfg = subprocess.run(
                ["pmset", "-g"], capture_output=True, text=True, timeout=3
            ).stdout
            low = False
            m = re.search(r"lowpowermode\s+(\d+)", cfg)
            if m:
                low = m.group(1) == "1"
            state = {"source": source, "low_power": low}
        except Exception:
            state = None
    _POWER_PROBE["state"] = state
    _POWER_PROBE["ts"] = now
    return state


def runtime_precision_policy(device=None, total_mb=None):
    """**查询侧精度预算档**（也是 index 的默认目标精度）。

    2026-11-01 决策：精度不再由人手工钉，而由"机器内存预算 + 设备"推导；构建期预检
    用同一函数预测查询侧档位，不一致就在**构建启动时**失败，而不是等到首轮检索。
      · GPU（MPS/CUDA）统一内存：<16GB → fp16（fp32 两组模型 4.4G + Ollama/应用会换页）；
        ≥16GB → fp32（质量档可用）。
      · CPU：恒 fp32（CPU fp16 更慢，且 CPU 上 fp32 才是既有质量口径）。
    显式 RAG_INFINITY_DTYPE 仍是最终覆写；构建与查询的档位一致性由 index 预检与
    embedpairs 记录（2026-11-10 嵌入服务化后入库档 = 服务端 --dtype，见 index_preflight）。
    """
    device = device or get_device()
    if total_mb is None:
        total_mb = _mem_total_mb()
    if device in ("mps", "cuda"):
        if total_mb and int(total_mb) >= 16384:
            return "fp32", f"GPU 统一内存 {total_mb}MB ≥ 16384MB，预算允许 fp32"
        return "fp16", f"GPU 统一内存 {total_mb or '未知'}MB < 16384MB，预算档 fp16（fp32 会换页）"
    return "fp32", "CPU 路径 fp32（CPU fp16 更慢且语义漂移）"


def runtime_infinity_dtype(scope=None):
    """infinity 的 --dtype：显式 RAG_INFINITY_DTYPE 优先；空/auto 时按内存预算档推导。"""
    raw = ""
    if scope is not None:
        raw = str(scope.get("RAG_INFINITY_DTYPE") or "")
    else:
        raw = str(os.getenv("RAG_INFINITY_DTYPE") or "")
    raw = raw.strip().lower()
    if raw in ("float16", "fp16", "half"):
        return "float16"
    if raw in ("float32", "fp32", "float"):
        return "float32"
    precision, _why = runtime_precision_policy()
    return "float16" if precision == "fp16" else "float32"


def detect_resources():
    """一次性汇总构建/查询都用得到的机器事实（供日志、预检、自适应参数使用）。"""
    cores = hw_cores()
    total = _mem_total_mb()
    avail = _mem_available_mb()
    device = get_device()
    power = _detect_power()
    try:
        load1 = float(os.getloadavg()[0])
    except Exception:
        load1 = None
    return {
        "cores": cores,
        "mem_total_mb": total,
        "mem_available_mb": avail,
        "device": device,
        "power": power,
        "load1": load1,
    }


def _resource_note(res):
    """电源/负载提示位（2026-11-10 嵌入服务化降级为**提示级**）：重活已经发生在 infinity
    服务进程里，预检拦分离侧也拦不住，只剩"提醒用户条件差、构建会不会慢"的观测价值。
    低电量/电池/高负载继续打日志，不再让 build 不可用。
    """
    power = res.get("power") or {}
    if power.get("low_power"):
        log("⚠️  低电量模式=1：系统限频会让 infinity 的重计算变慢（构建被动拉长，仅提示）")
    if power.get("source") == "battery":
        log("⚠️  电池供电：GPU 有效吞吐约减半（实测 13.7 vs ~27 块/s；仅提示，构建不失败）")
    if res.get("load1") is not None and res["load1"] > max(4.0, res["cores"] * 0.75):
        log(f"⚠️  当前 load1={res['load1']:.1f} 偏高：同机有其他负载，构建墙钟会被拉长（但不会失败）")


def index_preflight():
    """index 构建启动预检（2026-11-10 嵌入服务化改版）。

    旧版在这里做"精度链 + 内存闸门 + 自适应参数"（全部为进程内 torch 服务）。向量迁入
    模型服务后，重活在服务进程里，本地预检的边界收敛为两类：
      · **合同三证**：infinity 可达、served 名单含 EMBED_MODEL_NAME、嵌入身份可解
        （缺一像编译不过一样当场失败，不浪费一次全量重建）；
      · Qdrant 可达（别等嵌入跑完才在写入阶段发现连不上）。
    电源/负载降级 `_resource_note` 提示级。
    返回 {"identity": 嵌入身份, "http_batch": 客户端批大小}。
    """
    identity = _embed_http_identity(verify_service=True)
    log(
        f"[预检] 嵌入服务 {EMBED_URL}：model={identity['model']} 服务端版本={identity['version']}"
        f" dtype={identity['dtype']} 身份 content={identity['content_key']} code={identity['code_key']}"
    )
    res = detect_resources()
    _resource_note(res)
    # Qdrant 可达性：不要等嵌入跑完才在写入阶段发现连不上。
    try:
        _probe = _qdrant_client(timeout=max(5, min(QDRANT_TIMEOUT, 15)))
        _n = len(_probe.get_collections().collections)
        _probe.close()
        _mode = "gRPC" if _QDRANT_GRPC_STATE.get("ok") else "HTTP"
        log(f"Qdrant 就绪: {_n} 个集合（写入通道 {_mode}）")
    except Exception as exc:
        raise RuntimeError(
            f"Qdrant 未就绪或不可达（{QDRANT_HOST}:{QDRANT_PORT} / gRPC {QDRANT_GRPC_PORT}）："
            f"{type(exc).__name__}: {exc}。先 ./start.sh start（或单独起 Qdrant）再跑 index。"
        ) from exc
    return {"identity": identity, "http_batch": EMBED_HTTP_BATCH}


class _StdoutHandler(logging.StreamHandler):
    def emit(self, record):
        self.stream = sys.stdout
        try:
            super().emit(record)
        except Exception:
            self.handleError(record)


_LOG_FILE = None
# 日志文件默认名的单一定义处：文件 handler 与 Streamlit 报错提示（指向 rag.log）共用，
# 避免两处各写一个默认字符串，以后改默认名只改这一行。
DEFAULT_LOG_FILE = "rag.log"


def _file_handler():
    """共享日志文件（RAG_LOG_FILE，默认 rag.log）；打开失败退回仅控制台。

    必须轮转：固定 FileHandler 会无限增长，长跑几个月吃满容器可写层，届时"Qdrant 写不进"
    的根因被磁盘满掩盖，而运维是被指到这里来看根因的。轮转产生的 rag.log.N 不匹配
    .gitignore 的 *.log，故 .gitignore 里另有 *.log.* 一条。

    多进程安全交给 concurrent-log-handler（2026-11-11 审计后换芯）：CLI 与常驻服务可能
    同时写同一份 rag.log，它用 flock 串行化「查大小→轮转→写入」，并自带 stale-fd 复核
    （inode/dev 对不上就强制重开，等价于旧手写 _resync_borrowed_fd）与 fork 检测。
    包缺失/锁打不开时退回标准库 RotatingFileHandler（单进程安全，多进程轮转尽力而为），
    不让日志把主流程带崩。
    """
    global _LOG_FILE
    if _LOG_FILE is None:
        path = os.getenv("RAG_LOG_FILE", DEFAULT_LOG_FILE)
        try:
            from concurrent_log_handler import ConcurrentRotatingFileHandler as _Cls
        except ImportError:
            _Cls = RotatingFileHandler  # 降级阶梯：无 CLH 时退基类
        try:
            h = _Cls(path, maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8")
            h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        except Exception:
            h = None
        _LOG_FILE = h
    return _LOG_FILE


def get_logger(name):
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.addHandler(_StdoutHandler())
        fh = _file_handler()
        if fh is not None:
            logger.addHandler(fh)
        _lvl = os.getenv("RAG_LOG_LEVEL", "INFO").strip().upper() or "INFO"
        if _lvl not in logging._nameToLevel:
            # 一个笔误不该让所有命令起不来（import 期就崩）：告警 + 回退 INFO。
            logging.getLogger().warning("未知 RAG_LOG_LEVEL=%r，回退到 INFO（可用: DEBUG/INFO/WARNING/ERROR/CRITICAL）", _lvl)
            _lvl = "INFO"
        logger.setLevel(_lvl)
        logger.propagate = False
    return logger
console = get_logger("console")
logger = get_logger("rag_engine")


def log(*parts):
    console.info(" ".join(str(part) for part in parts))


# ── 运行态单例（模块级缓存/锁的统一定义处）──
# tokenizer、词表、别名解析结果都属于"每个进程只应有一份、且懒加载要加锁"的状态。
# Ollama 的 requests.Session **不在**这里：requests.Session 不保证线程安全，进程级
# 单例会让预热线程与多个会话线程并发共用同一个连接池。它按线程各持一份（_OLLAMA_SESSION_TLS，
# 线程结束随线程回收，keep-alive 收益不减），集合进 _RuntimeState 反而制造跨线程竞争。
# 集中放一个 _RuntimeState：多线程（预热线程/UI 脚本线程）与 Streamlit 多次 rerun 之间不会
# 出现"同一载荷两份缓存"的分叉；__init__ 里析构即可。属性全部在模块级初始化，保证任何
# 线程首个访问者拿到的都只这一份（_state_ref 双检锁）。
class _RuntimeState:
    def __init__(self):
        self.lexicon = None
        self.lexicon_lock = threading.Lock()
        self.gen_tokenizer = None
        self.gen_tokenizer_tried = False
        self.gen_tokenizer_lock = threading.Lock()
        self.alias_resolved = {}
        self.alias_degraded = False


_STATE = None
_STATE_LOCK = threading.Lock()


def _state_ref():
    """模块级运行态单例（双检锁）：任何线程首访问只构造一份，之后全部复用。"""
    global _STATE
    if _STATE is None:
        with _STATE_LOCK:
            if _STATE is None:
                _STATE = _RuntimeState()
    return _STATE


def _streamlit_runtime_state():
    """Streamlit 侧取同一份运行态：cache_resource 保证会话内复用，指向的就是模块单例。
    必须在 run_streamlit 里先于 engine 构建调用，让预热/首查询线程与脚本线程共用一份。"""
    import streamlit as st
    return st.cache_resource(show_spinner=False)(_state_ref)()

# ── L1 值对象：运行时能力画像（全仓唯一设备判定入口）──
# 业务代码只读字段，不再写 if device == "mps"/"cuda"；构造一次、处处复用。
# （2026-11-17 复审）embed_batch 字段删除：批大小已按链路单点（构建 RAG_HTTP_EMBED_BATCH、
# 进程内 ST 库默认），画像里只留可归因的观测字段。embed_batch_size() 随之退役（见 L363）。
@dataclass(frozen=True)
class RuntimeProfile:
    device: str
    dtype: str
    amp: bool
    threads: int


def build_runtime_profile() -> RuntimeProfile:
    """探测一次设备/精度/线程数；返回不可变画像。
    注意：这里会 import torch（经 get_device），只应在需要推理的入口（预热/引擎/索引）调用；
    CLI 的纯文件命令不应调用它，避免无谓的 torch 启动成本。
    """
    device = get_device()
    use_fp16 = _embed_use_fp16(device)
    return RuntimeProfile(
        device=device,
        dtype="float16" if use_fp16 else "float32",
        amp=use_fp16,
        threads=hw_cores(),
    )


# ── L1 AOP：横切计时（只记录，不改返回值；阈值以下不刷日志）──
def _timed(label: str, threshold_s: float = 2.0):
    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args, **kwargs):
            started = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - started
                if elapsed >= threshold_s:
                    log(f"⏱  {label}: {elapsed:.1f}s")
        return wrapper
    return decorator
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
API_URL = f"{OLLAMA_BASE_URL}/api/chat"
MODEL = os.getenv("MODEL", "qwen3.5:2b-q4_K_M")
# serve 的端口单点（2026-11-11 审计 A2；2026-11-22 编排重写后语义不变）：
#   · cmd_serve（app program）：env_int_any 依次读 RAG_LOCAL_PORT → RAG_APP_PORT，
#     缺省 8501 = .streamlit/config.toml 裸 run 的缺省端口（两者必须一致）。
#   · 本地：supervisord 载荷先 source .env，故 .env 里写 RAG_LOCAL_PORT 也生效；
#     容器：Dockerfile ENV 设 RAG_APP_PORT=7860（平台健康探测固定 7860）。
#   没有第二处端口真相：start.sh 不再读端口，旧的 RAG_HTTP_PORT/all 路径已删除。
APP_PORT = env_int_any(8501, "RAG_LOCAL_PORT", "RAG_APP_PORT")
# 思维链唯一开关：模型/页面/API/会话共用（默认关）；开启时只展示（历史与正文同栏）、永不进入生成上下文。
THINK = env_bool("RAG_THINK", False)
# num_ctx 与思维链开关解耦：**不再是配置项**（2026-10-31 定）。窗口是模型属性，
# 运行期由 model_context_window() 从 Ollama /api/show 的模型元数据动态读取（见下），
# 永远与当前 MODEL 的原生能力对齐；写死会在换模型/升级模型后静默用不满或超窗。
# num_predict 仍可配（默认 4096；≤0 = 不限长）。
NUM_PREDICT = env_int("RAG_NUM_PREDICT", 4096)
TIMEOUT = env_float_min("OLLAMA_TIMEOUT", 180, 1.0)
# 生成流的读空闲超时（无任何新数据即判超时）与整轮硬上限：**0 = 关闭（不限）**。
# 关闭后"卡死/无进展"不再自动变成显式错误 —— 生成会一直等/一直续写，只能由用户
# 点「停止生成」结束（本仓 .env 按"整轮输出不设时间上限"配置为 0）。
# 两者都不限制正常生成长度：正常流只要持续有 chunk 就不会触发。
STREAM_READ_TIMEOUT = env_float_min("RAG_STREAM_READ_TIMEOUT", 300, 0.0)
TURN_TIMEOUT = env_float_min("RAG_TURN_TIMEOUT", 1800, 0.0)
# ── 内存熔断（2026-10-28 定稿）：只有内存一条上限，没有人数 / 并发 / 排队限制。
# 一轮对话只有两种结局：正常输出，或水位触线后中止（等同「停止生成」）。
# 口径只有 psutil；触线只停生成，不卸载模型 —— 驻留/卸载交给 Ollama 自己的 keep_alive
# （上游默认 5m），应用层不编排组件行为。
# 95% 而不是 99%：OOM killer 在 anon 冲顶时瞬间动手，没有「最后 1%」的反应窗口。
MEM_GUARD = env_bool("RAG_MEM_GUARD", True)
MEM_KILL_PCT = env_float_min("RAG_MEM_KILL_PCT", 95.0, 50.0)
MEM_SAMPLE_MS = env_int_min("RAG_MEM_SAMPLE_MS", 500, 100)
# 采样温度：0=贪心（问答类检索场景的默认）；改它走 RAG_TEMPERATURE，不改代码。
TEMPERATURE = env_float("RAG_TEMPERATURE", 0.0)
# 惩罚回看窗口：repeat/presence/frequency 三类惩罚共用同一历史窗口（llama.cpp 采样链）。
# 64=Ollama 内置默认；128 拉长一倍去挡间隔更大的原文复读（思考链循环式复核）。
REPEAT_LAST_N = env_int_min("RAG_REPEAT_LAST_N", 64, 1)
# 输入窗口上限 = 动态模型窗口 - RAG_INPUT_RESERVE（token 度量）：窗口**全部给输入，不做输出
# 预留**。生成空间由服务端上下文移位腾出 —— 生成超窗时从最前面按 token 遗忘（先丢输入前文
# /历史，见 plan_generation）。RAG_NUM_PREDICT ≤ 0 时请求发 num_predict=-1，输出不限长。
# ── 采样/惩罚（Ollama options；单一来源见 _chat_options）──
# 截断类：temperature=0（贪心）时 top_p/top_k/min_p 全都不参与 argmax，设了也不影响输出；
# 保留它们，是为了温度>0 做 A/B 时有可复现的截断参数。`RAG_TOP_K` 已被「检索返回条数」
# 占用，采样侧统一加 gen_ 前缀。0 表示该截断不生效。
GEN_TOP_K = env_int_min("RAG_GEN_TOP_K", 20, 0)
GEN_TOP_P = env_float_min("RAG_GEN_TOP_P", 0.9, 0.0)
GEN_MIN_P = env_float_min("RAG_GEN_MIN_P", 0.0, 0.0)
# 惩罚类：直接改 logits，贪心下依然生效。模型自带 presence_penalty=1.5（`ollama show`），
# 对资料/提问里出现过的每个字词都减 1.5，会压制人名、术语的**正常复现** —— 默认显式归零
# 覆盖模型默认；要复现旧行为把 RAG_GEN_PRESENCE_PENALTY 写回 1.5。
GEN_PRESENCE_PENALTY = env_float("RAG_GEN_PRESENCE_PENALTY", 0.0)
GEN_FREQUENCY_PENALTY = env_float("RAG_GEN_FREQUENCY_PENALTY", 0.0)
GEN_REPEAT_PENALTY = env_float_min("RAG_GEN_REPEAT_PENALTY", 1.1, 0.0)
# 随机种子：-1=每次随机（temperature=0 下无影响）；固定正整数用于可复现采样。
GEN_SEED = env_int("RAG_GEN_SEED", -1)
# 生成侧**不设任何长度/时间闸、也不重试**：窗口（动态读模型原生上下文，token 度量）是唯一上限；超窗
# 由服务端上下文移位从最前面按 token 丢续写；空答/截断/报错原样交给上层。


_OLLAMA_SESSION_TLS = threading.local()
_MODEL_HTTP_TLS = threading.local()


def _model_http_session():
    """模型服务 HTTP 连接复用：线程本地 requests.Session。

    与 _ollama_session 同一策略：不自己实现连接池，用 requests 自带适配器；
    线程本地避免 requests.Session 跨线程共享内部状态；keep-alive 由库维护。
    """
    session = getattr(_MODEL_HTTP_TLS, "session", None)
    if session is None:
        import requests
        from requests.adapters import HTTPAdapter
        session = requests.Session()
        adapter = HTTPAdapter(pool_connections=8, pool_maxsize=32)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        _MODEL_HTTP_TLS.session = session
    return session


def _ollama_session():
    """Ollama HTTP 连接复用：**线程本地** Session 走 keep-alive，省每请求的 TCP 握手。

    旧写法是进程级单例 Session：requests.Session 官方不保证线程安全，预热线程与多个
    会话线程并发复用同一连接池/适配器会竞争内部状态，且一份会话的连接故障会传染到所有
    会话。线程本地各持一份后 keep-alive 收益不减，跨线程竞争消失。
    """
    session = getattr(_OLLAMA_SESSION_TLS, "session", None)
    if session is None:
        import requests
        session = requests.Session()
        _OLLAMA_SESSION_TLS.session = session
    return session


_OLLAMA_CLIENT_TLS = threading.local()


def _ollama_sdk_client():
    """Ollama **官方 SDK**（ollama 包）的线程本地 Client —— 生成侧唯一传输通道（B3/C1）。

    与 _ollama_session 同一策略：线程本地复用连接（keep-alive 不减、跨线程零竞争）。
    超时在这里一次性定死，语义与旧 requests timeout=(10.0, _read_timeout) 逐条对齐：
      · connect/write/pool = 10s —— 连接阶段始终有闸（Ollama 没起/端口不通要快速暴露）；
      · read = RAG_STREAM_READ_TIMEOUT（0=不限 → None）—— 输出阶段按配置可以无限等。
    该配置是进程级常量，Client 生命周期与线程一致，不存在"改配置不生效"的窗口。
    线程本地 Client 不随请求关闭（连接池常驻，同旧 Session）；单次流式响应由 SDK 的
    上下文管理器在流结束/生成器关闭时回收（提前 return 的路径靠生成器 GC 兜底）。
    """
    client = getattr(_OLLAMA_CLIENT_TLS, "client", None)
    if client is None:
        import httpx
        import ollama
        read_timeout = STREAM_READ_TIMEOUT if STREAM_READ_TIMEOUT > 0 else None
        client = ollama.Client(host=OLLAMA_BASE_URL, timeout=httpx.Timeout(10.0, read=read_timeout))
        _OLLAMA_CLIENT_TLS.client = client
    return client


# ── 动态上下文窗口（唯一来源：Ollama 模型元数据，不再配置）──────────────────
_MODEL_CTX_CACHE = {"value": None, "warned": False}
_MODEL_CTX_LOCK = threading.Lock()
_MODEL_CTX_FALLBACK = 8192   # 唯一兜底：Ollama 不可达时（此时也生成不了）的保守窗口


def _hardware_ctx_cap():
    """整机内存档位 → 可承载的上下文窗口上限（token）。**不是配置项**，由总内存派生。

    为什么模型原生窗口不能直接全用：KV cache 随窗口线性增长（q8_0 每 token ≈22.3KB；
    8G 档 131072 档 ≈2.86G/路），8G 机器再叠 infinity 双模型（≈2.2G）+ 生成权重（1.6G）
    必换页。2026-10-31 本地 8G 实测：num_ctx=131072 时 9.3s 内内存到 95.9%，熔断中止。
    档位取实测稳定值：≤9G→32768（KV≈0.75G），≤18G→65536（≈1.5G），更大→用满模型原生值。
    psutil 不可用时返回 None（不钳制，交给调用方用模型原生值）。
    """
    try:
        import psutil
        total_gb = psutil.virtual_memory().total / (1024 ** 3)
    except Exception:
        return None
    if total_gb <= 9:
        return 32768
    if total_gb <= 18:
        return 65536
    return None


def model_context_window():
    """动态读取当前生成模型的**原生上下文窗口**（token）。

    为什么不再配置（2026-10-31）：窗口是**模型属性**，不是部署参数。旧 RAG_NUM_CTX 写死
    32768/131072 后，换模型/升级模型会静默变成"只用了一部分能力"或"超过模型原生上限"；
    同一份 .env 也会被本地与远程不同硬件共用同一个数。改为运行期从 Ollama /api/show 的
    model_info 读 `*.context_length`（llama 架构键名如 `llama.context_length`），与当前
    MODEL 永远同源；窗口相关的输入上界/历史预算全部由它派生，不再有配置项。

    **硬件钳制**：模型原生窗口只是上限，能否装下由整机内存决定。最终窗口 =
    min(模型原生值, _hardware_ctx_cap())；后者按总内存档位派生（≤9G→32768、≤18G→65536、
    更大→原生值），不是配置项。2026-10-31 本地 8G 实测 131072 会内存熔断 → 不能只看模型。

    失败语义（fail-open 但有记录）：Ollama 不可达时返回 _MODEL_CTX_FALLBACK 并告警一次；
    **不缓存失败**，下一轮重试（应用先于 ollama 就绪启动是合法时序）。成功值进程内缓存：
    模型元数据与整机内存档位在一次进程生命周期内不变，不必每轮计算/打 HTTP。
    """
    cached = _MODEL_CTX_CACHE["value"]
    if cached is not None:
        return cached
    with _MODEL_CTX_LOCK:
        cached = _MODEL_CTX_CACHE["value"]
        if cached is not None:
            return cached
        value = None
        try:
            resp = _ollama_session().post(
                f"{OLLAMA_BASE_URL}/api/show", json={"model": MODEL}, timeout=10,
            )
            if resp.status_code == 200:
                info = (resp.json() or {}).get("model_info") or {}
                vals = []
                for key, raw in info.items():
                    if not str(key).endswith(".context_length"):
                        continue
                    try:
                        iv = int(raw)
                    except (TypeError, ValueError):
                        continue
                    if iv > 0:
                        vals.append(iv)
                if vals:
                    value = max(vals)
            elif not _MODEL_CTX_CACHE["warned"]:
                _MODEL_CTX_CACHE["warned"] = True
                log(f"⚠️  [ctx] Ollama /api/show 返回 HTTP {resp.status_code}，本次回退 {_MODEL_CTX_FALLBACK} token（下轮重试）")
        except Exception as exc:
            if not _MODEL_CTX_CACHE["warned"]:
                _MODEL_CTX_CACHE["warned"] = True
                log(f"⚠️  [ctx] 读取模型 {MODEL} 原生窗口失败: {type(exc).__name__}: {exc}；本次回退 {_MODEL_CTX_FALLBACK} token（下轮重试）")
        if value is None:
            return _MODEL_CTX_FALLBACK
        native = value
        cap = _hardware_ctx_cap()
        if cap is not None and value > cap:
            value = cap
        _MODEL_CTX_CACHE["value"] = value
        if value != native:
            log(
                f"[ctx] 模型 {MODEL} 原生窗口 {native} token；整机内存档位可承载 ≤{value} → "
                f"动态窗口 {value}（Ollama /api/show + 内存档位派生，不配置）"
            )
        else:
            log(f"[ctx] 模型 {MODEL} 原生上下文窗口: {value} token（Ollama /api/show 动态读取，不再配置 RAG_NUM_CTX）")
        return value


# ── 生成客户端：Ollama 流式对话 ──
# 事件词表封闭产出（stream_chat + run_turn）：retrieval → thinking / delta / error / done。
EVENT_RETRIEVAL = "retrieval"
EVENT_THINKING = "thinking"
EVENT_DELTA = "delta"
EVENT_ERROR = "error"
EVENT_DONE = "done"


def _chat_options(temperature=None, num_ctx=None, num_predict=None):
    """Ollama 生成参数的单一定义处：生成请求与预热都从这里取。

    只显式列出应用要**钉死**的项；没列出的才交给模型自带默认。模型默认里
    `presence_penalty=1.5` 对本 RAG 场景偏强，已在此显式覆盖，避免"静默继承一个
    没人注意到的高惩罚"。
    """
    _predict = int(NUM_PREDICT if num_predict is None else num_predict)
    opts = {
        "temperature": TEMPERATURE if temperature is None else temperature,
        "num_ctx": int(model_context_window() if num_ctx is None else num_ctx),
        # ≤0 = 不限长，映射到 Ollama 的 -1（默认即无限）；正数才是硬上限。
        "num_predict": _predict if _predict > 0 else -1,
        "top_k": int(GEN_TOP_K),
        "top_p": float(GEN_TOP_P),
        "min_p": float(GEN_MIN_P),
        "repeat_last_n": int(REPEAT_LAST_N),
        "repeat_penalty": float(GEN_REPEAT_PENALTY),
        "presence_penalty": float(GEN_PRESENCE_PENALTY),
        "frequency_penalty": float(GEN_FREQUENCY_PENALTY),
        "seed": int(GEN_SEED),
    }
    # num_gpu 只在这里组装（**必须在 options 里**，顶层同名字段 Ollama 不认）：
    # 值 = _gen_gpu_branch（auto=None 不发/引擎自调；人工档=显式值），运行期恒定。
    _ng = _gen_gpu_branch()["num_gpu"]
    if _ng is not None:
        opts["num_gpu"] = _ng
    return opts


# ── 算力自调：把"GPU/CPU 怎么分"整体交给 llama.cpp（组件自调，应用零经验判断）──
# num_gpu 的语义（Ollama options，即 llama.cpp 的 n_gpu_layers）= 要塞进 GPU 的层数，是
# **强制指令**：999 只是"比层数都大的哨兵"→ 全 GPU（装不下= OOM 报错，不是 spill）。
# **动态自调是它的另一端：不发该字段（服务端默认 -1）**——llama.cpp 原生算法就是：
# GPU 优先逐层装满显存（KV 按层跟随），装不下的层整层 spill 到 CPU；应用不做任何估算。
# 历史教训（不再作为默认依据）：某 65k KV 档实测自调把 47% 的层留在 CPU——那台机器后
# 若确认显存实则够用，由操作者显式设 999 验证/修正（人工逃生门，不是默认经验）。
# 应用只需保证"绝不把 999 误发给纯 CPU 机器"（= 必然失败的初始化/白付一次请求延迟）：
# auto 恒不发字段，CPU 机器与 GPU 机器由引擎同一行为自然覆盖。检测（_detect_gen_device）
# 仅为 [gen-gpu] 日志的观测标记——行为分支不复存在。换分层=换 kernel（Metal vs CPU BLAS
# 浮点累加顺序不同），运行期档位不翻转：自调是服务端在加载时一次定死的，中途不变。
_GPU_DETECTED = None
_GPU_DETECT_LOCK = threading.Lock()


def _detect_gen_device():
    """环境 GPU 检测：'nvidia' / 'mps' / None。判不出就 None（宁可 CPU 档，不误报 GPU）。

    判据刻意按"零成本优先"排序：nvidia-smi 醒着（Linux/Windows 的 CUDA 必随驱动同装）
    直接定档；macOS 用 torch.backends.mps 判 Metal；Linux 没有 nvidia-smi 即判纯 CPU，
    **不 import torch**——检测在 CPU 容器上零开销。
    """
    import shutil
    import subprocess
    import sys
    if shutil.which("nvidia-smi"):
        try:
            probe = subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=5, check=False)
        except Exception:
            return None
        return "nvidia" if probe.returncode == 0 else None
    if sys.platform == "darwin":
        try:
            import torch
            return "mps" if torch.backends.mps.is_available() else None
        except Exception:
            return None
    return None


# 检测结果 → 分档标签的**字典映射**（不是 if-else 链）：新增设备类型只加一行。
# auto（现在）对所有检测结果动作一致：num_gpu=None（不发字段，引擎自调）；差异只在
# 日志标签。若未来需要"某设备再显式发值"，改这一行数据即可，不改逻辑。
_GPU_BRANCH_TABLE = {
    "nvidia": {"name": "nvidia（引擎自调：GPU 优先装满，不足层 spill 到 CPU）", "num_gpu": None},
    "cuda":   {"name": "cuda（引擎自调：GPU 优先装满，不足层 spill 到 CPU）",   "num_gpu": None},
    "mps":    {"name": "mps/metal（引擎自调：统一内存由 Metal 自管）",        "num_gpu": None},
    None:     {"name": "cpu（无 GPU，纯 CPU）",                                   "num_gpu": None},
}


def _gen_gpu_branch():
    """本次进程的生成分档（进程内恒定、自缓存一次）：{"name": 可读名, "num_gpu": 要发的值}。

    显式 RAG_GEN_NUM_GPU（0/-1/999/整数）= 人工逃生门：值原样进请求（999=强制全 GPU，
    装不下报错；0=全 CPU）。auto（默认）= 组件自调：num_gpu 恒为 None（不发字段），
    llama.cpp/GPU 后端自己逐层装满显存、不足 spill 到 CPU——应用不做经验估算。
    请求路径只读字典；检测+日志只在首个调用点发生一次，运行期档位不翻转
    （服务端加载时一次定死，中途无翻转分支）。
    """
    global _GPU_DETECTED
    if _GPU_DETECTED is None:
        with _GPU_DETECT_LOCK:
            if _GPU_DETECTED is None:
                if GEN_NUM_GPU in ("auto", None):   # 空值与 auto 同义（都不发字段，见 .env 注释）
                    _detected = _detect_gen_device()   # 只检测一次：nvidia-smi 只跑一发，日志与行为同源
                    _GPU_DETECTED = _GPU_BRANCH_TABLE[_detected]
                    log(f"[gen-gpu] 检测环境: {_detected!r}"
                        f"（auto = 不发 num_gpu，引擎自调：GPU 优先装满、不足层 spill 到 CPU）")
                else:
                    _GPU_DETECTED = {"name": f"manual (num_gpu={GEN_NUM_GPU})", "num_gpu": GEN_NUM_GPU}
                    log(f"[gen-gpu] 生成分档: {_GPU_DETECTED['name']}"
                        f"（人工档位，运行期恒定）")
    return _GPU_DETECTED


# ── 内存熔断：唯一的水位判定（2026-10-28 定稿）────────────────────────────────
# 只用 psutil 一个口径。注意：Docker 默认不隔离 /proc/meminfo，容器里 psutil 读到的可能是
# 宿主机数字而不是 cgroup 限额 —— 首次采样会打一行 [mem] 日志，部署后拿它和容器配额对一次
# 即可确认（总数对不上就说明红线按宿主算，需要平台侧隔离或改用 cgroup 口径）。
_MEM_LOGGED = False             # 首次采样日志只打一次，别每 500ms 刷屏


def _mem_pressure():
    """(used_pct, avail_mb, total_mb)；psutil 拿不到时全为 None，调用方须容忍。"""
    try:
        import psutil
        vm = psutil.virtual_memory()
        return float(vm.percent), int(vm.available) // (1024 * 1024), int(vm.total) // (1024 * 1024)
    except Exception:
        return None, None, None


def _mem_over_line():
    """触发时返回归因串，否则 None；量不到内存 → 不熔断（等同闸门不存在）。"""
    global _MEM_LOGGED
    if not MEM_GUARD:
        return None
    pct, avail, total = _mem_pressure()
    if pct is None:
        if not _MEM_LOGGED:
            _MEM_LOGGED = True
            log("⚠️  内存熔断不可判定：psutil 读不到内存 → 本次运行熔断不生效（检查 psutil 安装）")
        return None
    if not _MEM_LOGGED:
        _MEM_LOGGED = True
        log(f"[mem] psutil: 使用 {pct:.1f}% 可用 {avail}MB / {total}MB（红线 {MEM_KILL_PCT:.0f}%）")
    if pct >= MEM_KILL_PCT:
        return f"水位 {pct:.1f}% ≥ {MEM_KILL_PCT:.0f}%（可用 {avail}MB / {total}MB）"
    return None


def stream_chat(messages, *, temperature=None, num_ctx=None, num_predict=None, think=None):
    """temperature/num_ctx/num_predict 缺省取全局生效值；显式传入即覆盖。

    run_turn 的同名参数就是经此生效的 —— 若它只把参数传给 plan_generation（算预算）
    而请求仍用全局值，就会出现"预算按 A 算、请求按 B 发"的静默分叉。
    调用方自定义的 chat 可调用对象必须接受 run_turn 实际传入的关键字参数
    （num_ctx / num_predict；temperature 未传时取全局生效值）。

    think=None 取全局 RAG_THINK；显式传入即覆盖。
    本函数**不设输出长度闸、也不重试**：输出与思考都不限长，窗口（num_ctx）是唯一上限，
    超窗由服务端上下文移位从最前面按 token 遗忘续写；空答/截断/报错原样交给上层。
    **设内存熔断**（RAG_MEM_GUARD / RAG_MEM_KILL_PCT，默认 95%）：触线即中止本轮（与
    「停止生成」同效，产出 EVENT_ERROR 而非 done，故残缺答案不会进历史）；不排队、不限
    人数、不卸载模型（驻留/卸载交给 Ollama keep_alive）。
    **时间闸均可关闭（0=不限）**：读空闲 RAG_STREAM_READ_TIMEOUT、整轮上限 RAG_TURN_TIMEOUT。
    配置为 0 后卡死不会自动报错，只能手动「停止生成」——这是"输出不限时间"的显式代价。
    传输层自 2026-11-22（B3/C1）改用 ollama **官方 SDK**（ollama.Client，线程本地复用，
    见 _ollama_sdk_client）：NDJSON 解析/流式迭代交给 SDK，本函数只保留上面全部闸门、
    think 开关与事件合同（error 与 done 互斥、done 附带四段时间字段，逐字未动）。
    """
    options = _chat_options(temperature, num_ctx, num_predict)
    use_think = THINK if think is None else bool(think)
    _mem_checked = 0.0         # 上次采样墙钟（monotonic）
    dropped_thinking = 0
    try:
        # 发起前先看一次水位：模型加载是**一次性大分配**，且发生在 POST 返回之前 —— 等第一个
        # chunk 回来再采样就晚了。这不是准入/排队（不限制谁能问），只是把同一套熔断语义提前
        # 执行一次：触线就当作「生成刚开始就被叫停」，产出 EVENT_ERROR 而非 done。
        _pre = _mem_over_line()
        if _pre:
            log(f"🛑 内存熔断（发起前）：{_pre} → 本轮不发起生成")
            yield EVENT_ERROR, f"内存水位过高（{_pre}），已中止本轮生成；请稍后重试"
            return
        # try 内发起请求：SDK/依赖缺失、连接失败都要走 EVENT_ERROR，而不是从生成器里
        # 抛出去砸消费侧（ollama 官方 SDK 由 _ollama_sdk_client 惰性 import，失败同样
        # 落在这层）。不发请求级 keep_alive：驻留/卸载交给 Ollama 服务端自身策略（上游
        # 默认 5m），应用层不编排组件行为。超时三段语义定义在 _ollama_sdk_client。
        client = _ollama_sdk_client()
        # 不做"设备类失败 → 换 CPU 档重发"：分档由 _gen_gpu_branch 启动期定死，请求期
        # 既不检测也不翻转（那是兼容旧行为里"白试一次失败才收敛"的浪费延迟路径）。
        # HTTP 非 200 与流内 {"error":...} 由 SDK 升成 ResponseError，在 except 里按
        # 旧合同产出 EVENT_ERROR（error 与 done 互斥）—— 手写状态码分支不再存在。
        # （2026-11-22 B3/C1：NDJSON 解析整体交官方 ollama SDK，本函数只保留闸门、
        #   think 开关与事件合同；块粒度与旧 NDJSON 行粒度相同，闸门触发点零变化。）
        _gen_started = time.monotonic()
        for resp in client.chat(
            model=MODEL, messages=messages, stream=True, think=use_think, options=options,
        ):
            # 整轮硬上限检查必须在最前：异常/恶意流若持续发空块而无任何有效数据，
            # 读空闲超时（对"无数据"计数）时任一块都不再绕过。
            if TURN_TIMEOUT and (time.monotonic() - _gen_started) > TURN_TIMEOUT:
                yield EVENT_ERROR, f"生成超时：本轮超过 {TURN_TIMEOUT:.0f}s（RAG_TURN_TIMEOUT）"
                return
            # 内存熔断：按墙钟采样（不按块数 —— chunk 密度随模型/负载变化，块数不是时间）。
            # 放在任何 continue 类分支之前：空块刷屏时同样要能熔断。
            _now = time.monotonic()
            if MEM_GUARD and _now - _mem_checked >= MEM_SAMPLE_MS / 1000.0:
                _mem_checked = _now
                _trip = _mem_over_line()
                if _trip:
                    log(f"🛑 内存熔断：{_trip} → 中止本轮生成")
                    yield EVENT_ERROR, f"内存水位过高（{_trip}），已中止本轮生成；请稍后重试"
                    return
            # SDK 返回 pydantic ChatResponse；转 dict 后沿用旧合同的取值形状
            # （message/done/done_reason/四段时间字段；exclude_none ≈ 旧的"缺字段"语义）。
            chunk = resp.model_dump(exclude_none=True)
            message = chunk.get("message") or {}
            # 生产端唯一闸门：关着时事件流里不存在 EVENT_THINKING。
            if message.get("thinking"):
                if use_think:
                    yield EVENT_THINKING, message["thinking"]
                else:
                    # 开关关着却收到思维链 = 模型侧没听 think=false；按开关丢弃并告警一次。
                    dropped_thinking += 1
                    if dropped_thinking == 1:
                        log("⚠️  RAG_THINK 关闭但模型仍在返回思维链：已按开关丢弃；"
                            "请确认该模型支持 think=false，否则这部分预算白花")
            if message.get("content"):
                yield EVENT_DELTA, message["content"]
            if chunk.get("done"):
                # 时间字段一并转发：Ollama 的 done 块自带 eval_duration / prompt_eval_duration /
                # load_duration（纳秒）。少转一个就少一个免费口径 —— 整轮 tok/s 与首字延迟
                # 都能从这三个数直接算出来，不需要应用层自己计时（自计时会把排队/加载混进去）。
                yield EVENT_DONE, {
                    "done_reason": chunk.get("done_reason"),
                    "eval_count": chunk.get("eval_count"),
                    "prompt_eval_count": chunk.get("prompt_eval_count"),
                    "eval_duration": chunk.get("eval_duration"),
                    "prompt_eval_duration": chunk.get("prompt_eval_duration"),
                    "load_duration": chunk.get("load_duration"),
                    "total_duration": chunk.get("total_duration"),
                }
    except Exception as exc:
        _ename = type(exc).__name__
        # ollama.ResponseError = HTTP 非 200（SDK 把服务端正文原样带在 error 里，与旧
        # r.text[:300] 同源）或流内 {"error":...}（SDK 默认 status_code=-1）。必须 return
        # 而不是 continue：本函数对外承诺「error 与 done 互斥」，消费侧（唯一的消费方
        # _run_assistant_turn 只在 done 时入历史）全靠这条 —— 否则「被错误打断的残缺答案」
        # 会同时满足 done 与非空被写进历史，而页面只渲染了错误。
        try:
            import ollama as _ollama_sdk
            _is_resp_err = isinstance(exc, _ollama_sdk.ResponseError)
        except Exception:
            _is_resp_err = False
        if _is_resp_err:
            if getattr(exc, "status_code", -1) == -1:
                yield EVENT_ERROR, f"[Ollama] {exc}"
            else:
                yield EVENT_ERROR, f"HTTP {exc.status_code} {str(exc)[:300]}"
            return
        # 归因必须分开：ConnectionError 家族绝大多数是**连接建立失败/被重置**（Ollama 没起、
        # 端口不通、服务重启瞬间），把它的文案写成"等待超过读空闲超时无新数据"会指错方向
        # （调大 RAG_STREAM_READ_TIMEOUT 毫无用处）。真正属于读空闲的只有 ReadTimeout；
        # RAG_STREAM_READ_TIMEOUT=0 时读阶段无闸，此时 Timeout 只可能来自连接阶段（10s）。
        # 名字集 = requests（旧传输）与 httpx（SDK 传输）两侧异常类名的并集：
        # ConnectError/ConnectTimeout/RemoteProtocolError/PoolTimeout 是 httpx 对
        # 连不上/重置/池耗尽的叫法，按同一处方给「先查 ollama serve/URL」的指引。
        if _ename in ("ReadTimeout", "Timeout"):
            if STREAM_READ_TIMEOUT > 0:
                yield EVENT_ERROR, (f"生成超时：连接已建立但等待超过 {STREAM_READ_TIMEOUT:.0f}s 无新数据"
                                    f"（{_ename}；可调 RAG_STREAM_READ_TIMEOUT / 看 ollama 日志）")
            else:
                yield EVENT_ERROR, (f"生成超时：{_ename}: {exc}"
                                    f"（RAG_STREAM_READ_TIMEOUT=0 已关闭读空闲超时，本错误来自连接阶段）")
        elif _ename in ("ConnectionError", "ConnectError", "ConnectTimeout", "RemoteProtocolError", "PoolTimeout"):
            yield EVENT_ERROR, (f"生成失败：连不上 Ollama 或连接被重置（{_ename}: {exc}）"
                                f"—— 先确认 ollama serve 在跑、OLLAMA_BASE_URL/NO_PROXY 正确，再看 ollama 日志")
        else:
            yield EVENT_ERROR, f"{_ename}: {exc}"


# 内存策略（2026-10-28 定稿）：只有内存一条上限 —— 不做互斥 / 排队 / 人数 / 并发闸，
# 也不卸载模型。生成中按 RAG_MEM_SAMPLE_MS 采样，触到 RAG_MEM_KILL_PCT（默认 95%）就
# 中止本轮（EVENT_ERROR，与「停止生成」同效）。驻留与卸载全交给下列组件自身策略：
#   · Ollama：按服务端 OLLAMA_KEEP_ALIVE 自身策略（上游默认 5m）决定驻留/卸载；
#   · 检索：懒加载，首次用到后在进程内常驻；
#   · Qdrant：自身配置管理。
# 熔断之后仍被 OOM kill 的，兜底路径不变：supervisord 就地重启（autorestart，只重启进程）。


# ── 领域与检索侧配置 ──
# 全部可配置；默认值面向通用垂直领域，核心代码不假设语料形态、文件名或来源字段。
# RAG_BOOKS_DIR 是 RAG_DATA_DIR 的遗留别名（仍生效，老部署迁移用；新配置只写 RAG_DATA_DIR）
DATA_DIR = os.getenv("RAG_DATA_DIR") or os.getenv("RAG_BOOKS_DIR") or "corpus"
DOC_GLOB = os.getenv("RAG_DOC_GLOB", "*.txt")
SOURCE_FIELD = (os.getenv("RAG_SOURCE_FIELD") or "source").strip() or "source"
SOURCE_LABEL = os.getenv("RAG_SOURCE_LABEL", "来源")
_RESERVED_SOURCE_FIELDS = {
    "chunk_id", "id", "child_text", "parent_text", "chunk_index", "total_chunks",
    "contextual_text", "parent_id", "parent_chunk_count", "build_id", "lexicon_id",
    # 见 INDEX_BUILD_ID_FIELD 一组：这两个字段名也是内部保留键，不能被来源字段占用
    "chunk_fingerprint",
    # 以下不是 payload 字段，而是**对外输出**要用的键：SOURCE_FIELD 原样写进检索
    # steps（STEP_RECALL/RRF/CANDIDATES/RESULTS）与资料装配行（_context_formatter），
    # 同名即就地覆盖 —— score/text/context/n/
    # rerank_score/source_label/point_id 会静默变成来源字符串（响应看着正常，字段全错）。
    # source 是默认值本身，不能列入，否则启动必炸。
    "score", "text", "context", "n", "rerank_score", "source_label", "point_id",
}
if SOURCE_FIELD in _RESERVED_SOURCE_FIELDS:
    raise ValueError(
        f"RAG_SOURCE_FIELD={SOURCE_FIELD!r} 与内部字段冲突，"
        f"不能使用 {sorted(_RESERVED_SOURCE_FIELDS)}"
    )
TOP_K = env_int_min("RAG_TOP_K", 10, 1)
RERANK_TOP_K = env_int_min("RAG_RERANK_TOP_K", 20, 1)
# 2026-10-30 起（用户两度拍板"不用截断"）：**候选池截断/预算收缩机制整体退场**——重排吃下
# 全体"父块去重后"候选（上界 = RECALL_LIMIT × 通道数），不存在静默或显式的收口。理由落在
# 两处：落 RRF 名次 10+ 的候选一旦被截就永远拿不到重排分数（cross-encoder 与 RRF 名次常有
# 出入，错杀不可回补）；重排算力已外置（infinity 同实例双模型），20 条在 cuda ≈0.3s /
# mps ≈0.84s。torch 降档若嫌慢，调小 RAG_RECALL_LIMIT 或换回 http，而不是恢复截断。
# 本键只剩一个派生职责：**RAG_RECALL_LIMIT 未显式设置时的跟随默认**（0=跟随）。
RERANK_BATCH = env_int_min("RAG_RERANK_BATCH", 32, 1)  # padding 隔离下分数与批大小无关；候选<=20 单批一次过
# 截断上限：**只对进程内 torch 备胎生效**（CrossEncoder 的 max_length）与 steps 的
# "被截断"列。http 后端的 /rerank 契约没有 max_length 字段（infinity 只吃
# query/documents/top_n），文档长度由服务端按模型自身上限截断 —— 2026-11-24 用户拍板：
# 该配置项整体退役（RETIRED_ENV_KEYS），不再保留"配了却不生效"的旋钮；torch 备胎沿用
# 历史 384 硬编码（现行生产 .env 走 http，此值只影响降档对拍）。
RERANK_MAX_LENGTH = 384
RERANK_ON = env_choice("RAG_RERANK_ON", "child", ("child", "parent"))
PRELOAD_MODELS = env_bool("RAG_PRELOAD", True)  # api/serve 启动时后台预热模型与词典，首查询冷加载提前到启动期
# 检索侧嵌入后端：torch=进程内（降档逃生口）；http=现成的 OpenAI 兼容嵌入服务（infinity
# 单实例托管 bge-m3 + bge-reranker-v2-m3，2026-10-30 起 .env=http/http；本地与容器统一由
# supervisord 编排（conf 直书 argv，2026-11-22 起）。**2026-11-10 嵌入服务化后 index
# 的稠密重算同样走 http_embeddings**（index_preflight 合同三证 = infinity 可达 / served
# 名单含 EMBED_MODEL_NAME / 嵌入身份可解——build 依赖服务在线）；别名快照收编路零重算；
# 进程内 torch 只剩降档档位与 embedpairs 对拍基准。**重排同样已外置**：RAG_RERANK_BACKEND=
# http 时走 infinity 的 /v1/rerank，torch=进程内。
# 非法取值启动即报错。
EMBED_BACKEND = env_choice("RAG_EMBED_BACKEND", "torch", ("torch", "http"))
# OpenAI 兼容 base_url：以 /v1 结尾（OpenAI SDK 惯例），客户端拼 "{url}/embeddings"。
# infinity 的 --url-prefix /v1 与之对应；若服务端无前缀则把 RAG_EMBED_URL 设为
# http://host:port（端点变 /embeddings）。RAG_EMBED_URL 的 /v1 就是契约的一部分。
EMBED_URL = (os.getenv("RAG_EMBED_URL") or "http://127.0.0.1:8001/v1").rstrip("/")
# http 端按 OpenAI /v1/embeddings 契约通信（infinity 等现成服务都实现它）；model 字段填
# 服务端注册名（infinity 的 --served-model-name，默认即模型目录 basename）。
EMBED_MODEL_NAME = (os.getenv("RAG_EMBED_MODEL_NAME") or "bge-base-zh-v1.5").strip() or "bge-base-zh-v1.5"
# 嵌入服务 HTTP 超时（秒）：指向 embed 容器。首请求含服务端冷加载，预热线程已把它提前到
# 启动期，这里取中档超时就够（冷启动失败有预热告警兜底）。
MODEL_HTTP_TIMEOUT = env_int_min("RAG_MODEL_HTTP_TIMEOUT", 60, 1)
# 重排后端与嵌入对称：torch=进程内（默认）；http=现成的 Cohere/Jina 风格 /rerank 服务，
# 与嵌入共用同一个 infinity 进程（一个进程托管两个模型、共享一份 torch 运行时；infinity
# 的 /rerank 就是"本地版 Cohere rerank"）。**重排的 http 契约比嵌入严**：响应必须一次
# 给回**全部**候选的分数、服务端不得裁剪 —— 少给一条就直接报错，因为按子集排序会静默
# 破坏"对全体候选统一打分"这条不变量。
RERANK_BACKEND = env_choice("RAG_RERANK_BACKEND", "torch", ("torch", "http"))
RERANK_URL = (os.getenv("RAG_RERANK_URL") or EMBED_URL).rstrip("/")
RERANK_MODEL_NAME = (os.getenv("RAG_RERANK_MODEL_NAME") or "bge-reranker-v2-m3").strip() or "bge-reranker-v2-m3"
# ── 驻留策略：不做互斥/排队，只保留内存熔断（2026-10-28 定稿）──────────────────
# 2026-10-24 的「应用层不做任何闸」已被 stream_chat 里的熔断取代；这里保留它剩下的核心
# 取舍：不编排检索/生成模型的内存装卸、不发请求级 keep_alive（熔断也不卸载）。
# 每个进程仍按自身策略使用内存：
#   · Ollama：按服务端 OLLAMA_KEEP_ALIVE 自身策略（上游默认 5m）决定生成模型驻留/卸载；
#   · 检索：懒加载，首次用到后在进程内常驻（不再每轮 release）；
#   · Qdrant：自身配置管理。
# 熔断没追上（采样滞后 / 瞬时分配）而被 OOM kill 时，仍由 supervisord 就地重启（autorestart）。
# RAG_PRELOAD=0 仍表示启动不预热（懒加载，进程自身行为，与编排无关）。
# 生成模型的 GPU 层数（llama.cpp 的 -ngl，Ollama 暴露为 options.num_gpu）：
#   空/auto = 不发该字段，全权交给 llama.cpp 原生动态分层：GPU 优先逐层装满显存
#             （KV 按层跟随），装不下的层整层 spill 到 CPU——组件自调，应用零经验判断。
#             [gen-gpu] 日志里的设备检测只作观测标签，不参与行为决策（有无 GPU 同语义）。
#   0       = 全 CPU
#   999     = 强制全 GPU（固定档；装不下=显式报错，不是 spill——人工逃生门）
#   -1      = 与空/auto 等效（服务端把 -1 解释为自动）
# **只改"谁来算"，不改数值**；但换分层 = 换 kernel（Metal vs CPU BLAS），浮点累加顺序不同，
# 贪心解码的长答案可能不再逐字可复现 —— 要严格复现就把档位固定住、不要每轮变。
_gpu_raw = (os.getenv("RAG_GEN_NUM_GPU") or "").strip()
GEN_NUM_GPU = None
if _gpu_raw:
    if _gpu_raw.lower() == "auto":
        GEN_NUM_GPU = "auto"
    else:
        try:
            GEN_NUM_GPU = int(_gpu_raw)
        except ValueError:
            raise ValueError(f"RAG_GEN_NUM_GPU 必须是整数或 auto（空/auto=引擎自调、0=全 CPU、999=强制全 GPU），收到 {_gpu_raw!r}") from None
        if GEN_NUM_GPU < -1:
            raise ValueError(f"RAG_GEN_NUM_GPU 不能小于 -1（-1=自动），收到 {GEN_NUM_GPU}")
CHILD_MAX_TOKENS = env_int_min("RAG_CHILD_MAX_TOKENS", 128, 1)
PARENT_MAX_TOKENS = env_int_min("RAG_PARENT_MAX_TOKENS", 512, 1)
# 以下三项旧写法是 env_int（无下限）：负的重叠/最小值能一路进到 splitter，
# 每个文档都抛 ValueError 让 process 全量失败（报错点还落在组件内部，指不到配置）。
CHUNK_OVERLAP = env_int_min("RAG_CHUNK_OVERLAP", 32, 0)
PARENT_MIN_TOKENS = env_int_min("RAG_PARENT_MIN_TOKENS", 192, 0)
# Contextual Retrieval 第一档（A2，2026-11-19）：子块前拼「同一父块内的前文 N 字」。
# 这份前缀同时进稠密/稀疏/重排输入（_index_text 与 rerank_text_for 同源），但**不进**
# 生成上下文（plan_generation 读 parent_text）——只为召回/重排补指代，不把前文当答案。
# 0 = 关闭（回到 contextual_text == child_text）。该值进切分指纹：切换 = 换一代分块，
# 两代产物不混用；向量缓存按文本键自然区分（前缀变了就是新文本）。
CONTEXTUAL_PREFIX_CHARS = env_int_min("RAG_CONTEXTUAL_PREFIX_CHARS", 120, 0)
# （已删除）RAG_CHILD_MIN_TOKENS：子块最小长度由 overlap 与句子边界决定，全仓**零消费点**
# 且早已从切分指纹 payload 移除（留在指纹里只会让"改它"触发一次无意义的全量重建）。
# 2026-11-17 死码复审连解析一并删除；旧 .env 若有残留由 config-audit 的 RETIRED 名单具名报错。
if CHILD_MAX_TOKENS > PARENT_MAX_TOKENS:
    raise ValueError(f"RAG_CHILD_MAX_TOKENS={CHILD_MAX_TOKENS} 不能大于 RAG_PARENT_MAX_TOKENS={PARENT_MAX_TOKENS}")
if CHUNK_OVERLAP >= CHILD_MAX_TOKENS:
    raise ValueError(
        f"RAG_CHUNK_OVERLAP={CHUNK_OVERLAP} 必须小于 RAG_CHILD_MAX_TOKENS={CHILD_MAX_TOKENS}："
        f"子块切分要求 overlap < capacity，否则每篇文档都在 splitter 里抛 ValueError（process 全量失败）"
    )
# （已删除）RAG_EMBED_BATCH_SIZE / embed_batch_size()（2026-11-17 无效逻辑复审）：批大小
# 现按链路各自单点——构建稠密走 RAG_HTTP_EMBED_BATCH（L1425），进程内备胎 ST encode 用库
# 默认批；这个全局旋钮的唯一消费者只剩 [profile] 日志一行（读数无行为影响）。旧 torch
# 全量重算时代的实测梯度表（MPS 16 最优/CPU 32 最优）已随该路退役，见 git 历史。
# （已删除）SEMANTIC_EMBED_DEVICE / INDEX_DEVICE：组件化后不再有"分块期嵌入设备"，索引/
# 检索设备统一走 get_device（mps > cuda > cpu，全仓唯一判定入口）与各后端自身。
QDRANT_HOST = os.getenv("QDRANT_HOST") or os.getenv("RAG_QDRANT_HOST") or "localhost"
QDRANT_PORT = env_int_any(6333, "QDRANT_PORT", "RAG_QDRANT_PORT")
# docker-compose.yml 的 QDRANT__SERVICE__API_KEY 取的就是它：不接这条通路，一旦设置了
# key，应用侧每个 Qdrant 请求都会 401，且日志里没有任何地方能填 key（失效原型：静默）。
QDRANT_API_KEY = (os.getenv("QDRANT_API_KEY") or os.getenv("RAG_QDRANT_API_KEY") or "").strip() or None
# Qdrant 客户端超时（秒）：普通查询走它，批量重建（sparse）在调用点给 2 倍。
# 0 之前由各调用点各自写死 60/30/120 —— 有的默认、有的没设，故障表现既不透明也不一致。
QDRANT_TIMEOUT = env_int_min("RAG_QDRANT_TIMEOUT", 60, 1)
# Qdrant 写入通道：gRPC（2026-11-01 用户决策）。HTTP 单批 body≈24MB 已逼近
# service.max_request_size_mb=32 的天花板；gRPC 同批约 7MB，且无 JSON 编解码开销。
# 探测失败自动回退 HTTP（老服务端/端口未开时构建不至于失败），状态在进程内缓存。
QDRANT_GRPC_PORT = env_int_min("RAG_QDRANT_GRPC_PORT", 6334, 1)
QDRANT_PREFER_GRPC = env_bool("RAG_QDRANT_GRPC", True)
# Qdrant 写批并发度（index）：0/未设 = 派生（见 qdrant_write_workers，规则来自实测 RTT +
# Little 定律）；显式值只用来压测/限流，正常路径不该填。sparse 的页并发共用同一个派生。
INDEX_WRITE_WORKERS = env_int_min("RAG_INDEX_WRITE_WORKERS", 0, 0)
# Streamlit 会话内 count 缓存时长（秒）：rerun 期间点数不会变，TTL 内直接复用缓存值，
# 省每次 rerun 一趟网络。index 重建生效后最迟 TTL 走完就取新值；0 = 禁用缓存。
COLLECTION_COUNT_TTL_S = env_int_min("RAG_COLLECTION_COUNT_TTL_S", 300, 0)
COLLECTION_BASE = os.getenv("RAG_COLLECTION_BASE", "rag_documents_v1")
COLLECTION_NAME = COLLECTION_BASE
COLLECTION_ALIAS = os.getenv("RAG_COLLECTION_ALIAS", "rag_current")
USE_COLLECTION_ALIAS = env_bool("RAG_USE_COLLECTION_ALIAS", True)
EMBED_MODEL_PATH = os.getenv("RAG_EMBED_MODEL_PATH", "./models/bge-base-zh-v1.5")
# 与 http 后端的默认 RERANK_MODEL_NAME（bge-reranker-v2-m3）**必须同一个模型**：
# torch 路径按 PATH 加载、http 路径按 NAME 请求，旧默认 torch=base/http=v2-m3 —— 未显式
# 配置的部署里一切换后端重排结果就变、分数还不可比；耗时观测表也按 v2-m3 校准的。
RERANK_MODEL_PATH = os.getenv("RAG_RERANK_MODEL_PATH", "./models/bge-reranker-v2-m3")
# 权重供给归构建期（base 镜像 / tools/fetch_models.sh）：运行时**不等待、不下载**。
# 旧实现曾在 entrypoint 后台下载窗口里 while + sleep(2) 轮询目录（RAG_WEIGHTS_BACKGROUND /
# RAG_MODEL_WAIT_SECS，最长 900s）—— 自写等待已整体删除（2026-11-22）：目录不在就 fail-fast，
# 由编排层（supervisord/平台）决定重启，进程内不睡。
_ARTIFACTS_DIR = os.getenv("RAG_ARTIFACTS_DIR", "./artifacts")

# ── 分块产物存储（2026-11-09 定型）：单表 JSON 文档库 ──
# artifacts/chunks.db stdlib sqlite3（WAL）：docs(store, key, data) 三列，store 是分区
# （chunks/meta/manifest），key 文档键，data 整份 JSON 文档——**字段结构零定义、想存
# 什么存什么，业务用时再按描述选取**（SQLite JSON1 官方文档同款用法）；实测 61MB/
# 21255 条真实产物：全量读 0.145s（json.load 0.179s）、单事务写 0.578s（换崩溃回滚）、
# 盘面 88MB vs 64MB（字段名随行重复，如实付）。原子性外包 C 库事务：COMMIT 前被杀/
# 掉电 = 回滚上一完整提交，旧式双 rename 舞台（"新 chunks + 旧 meta"窗口）整类消失。
# 本地工作区数据（运行期闸门不读产物库，镜像不携带）；发布链仍消费派生小 JSON：
# CHUNKS_META_JSON（process 后导出）与 INDEX_MANIFEST_JSON（index 收尾导出），路径与
# 字节契约不变。CHUNKS_JSON（61MB 平铺数组）退役：不再写不再读，路径常量仅供
# compare-chunks 比对历史 JSON 归档。
CHUNKS_JSON = os.path.join(_ARTIFACTS_DIR, "chunks.json")
CHUNKS_DB = os.path.join(_ARTIFACTS_DIR, "chunks.db")
STORE_CHUNKS, STORE_META, STORE_MANIFEST = "chunks", "meta", "manifest"
CHUNKS_META_JSON = os.path.splitext(CHUNKS_JSON)[0] + ".meta.json"
CHUNKS_META_VERSION = 1
# ── 发布契约：索引清单（artifacts/index_manifest.json）────────────────────────
# index **成功收尾**时写一份"这份索引是谁建的"（分块/词表/模型内容指纹 + 物理集合名），
# 供构建期离线核对（verify-build）与发布前对账。为什么必须有它：镜像里只有产物
# （artifacts/、storage/）没有 chunks.json，Docker 构建期无从判断"产物是否与当前代码/
# 语料/模型同源"——远程部署实测就是带着 923236fe7e4acc7c 的旧索引指纹起服务，运行期
# 闸门（_check_chunk_freshness）到首轮检索才报错（失效原型：坏产物静默进镜像）。
# 清单必须进 commit（.gitignore 由发布侧放行）；且只在成功收尾写 —— 失败半截绝不留清单，
# 否则"看起来完整"的清单会把坏产物判成同源（判据恒真 + 静默）。
INDEX_MANIFEST_JSON = os.path.join(_ARTIFACTS_DIR, "index_manifest.json")
INDEX_MANIFEST_VERSION = 1
# 嵌入对拍接收凭证（embedpairs 绿灯落盘；index 的"旧档收编"复用它做机器担保）。
PARITY_RECEIPT_JSON = os.path.join(_ARTIFACTS_DIR, "embed_parity.json")
# 嵌入走模型服务时客户端一次提交的条数：服务端 --batch-size 在 infinity 侧只会再细分成
# 它自己的批，客户端提交粒度影响的是一次 HTTP 往返的体积与排队。只在"真的缺向量"路径
# 生效（收编/复用路径不经过它）。默认 32 ≈ 服务端批 8 的 4 倍，留出队列缓冲。
EMBED_HTTP_BATCH = env_int_min("RAG_HTTP_EMBED_BATCH", 32, 1)
# 旧 npz 缓存常量（EMBED_CACHE_DIR/EMBED_CACHE_ENABLED）随 2026-11-10 嵌入服务化退役：
# 向量的唯一存储现在是 Qdrant 集合，稠密复用走"身份凭证 + 服务端快照克隆"（见
# _parity_receipt_validate / build_index）。
# 入库编码精度档口径变化：precision 现在记录的是**服务端 --dtype**（RAG_INFINITY_DTYPE/
# 已推导档，runtime_infinity_dtype 单一事实源）；RAG_EMBED_FORCE_FP32 仍属查询侧
# torch 后端的口径（进程内推理），不再决定入库精度。
EMBED_FORCE_FP32 = env_bool("RAG_EMBED_FORCE_FP32", False)
DOC_CHUNK_DIR = os.path.join(_ARTIFACTS_DIR, "docs")  # 单文档分块缓存：只重分块增/改的文档
LEXICON_DIR = os.getenv("RAG_LEXICON_DIR", "./lexicon")
WRITE_BATCH = 1000
INDEX_BUILD_ID_FIELD = "build_id"
LEXICON_ID_FIELD = "lexicon_id"
CHUNK_FINGERPRINT_FIELD = "chunk_fingerprint"
_PAYLOAD_SPEC = ( ("chunk_id", "id", ""), ("child_text", "child_text", ""), ("parent_text", "parent_text", ""), (SOURCE_FIELD, "source", ""), ("chunk_index", "chunk_index", 0), ("total_chunks", "total_chunks", 0), ("contextual_text", "contextual_text", ""), ("parent_id", "parent_id", ""), ("parent_chunk_count", "parent_chunk_count", 0), )
# chunks.json 的记录字段：除来源字段用 payload 键（=RAG_SOURCE_FIELD）外，其余都用规范键 k。
# 不能直接用 _PAYLOAD_SPEC 的 f：chunk_id 的 payload 键是 "chunk_id"、记录键却是 "id"。
_RECORD_CORE_FIELDS = {k for _f, k, _d in _PAYLOAD_SPEC if k != "source"}
_RECORD_FIELDS = _RECORD_CORE_FIELDS | {SOURCE_FIELD}
# ★ 来源字段的**历史别名键**只有这一份定义：读取（_source_of）、检索过滤
# （_source_filter）、比较器放行（_ALLOWED_CHUNK_FIELDS/_SOURCE_ALIASES）全部派生自它。
# 旧写法是三份互不派生的字面量 —— 未来改一处漏两处，来源过滤会恒空命中且不报错（静默）。
SOURCE_PAYLOAD_FIELDS = tuple(dict.fromkeys((SOURCE_FIELD, "source", "book")))
# 召回阶段只取必要 payload：parent_text 占单条约 55% 字节，等 rerank 定 top_k 后再批量补。
# RERANK_ON=parent 时重排前就需要 parent_text，调用点会按需把它加回选择器。
RECALL_PAYLOAD_FIELDS = tuple(dict.fromkeys(
    ("chunk_id", "child_text", "chunk_index", "total_chunks", "contextual_text",
     "parent_id", "parent_chunk_count") + SOURCE_PAYLOAD_FIELDS
))

# ── 单轮效益台账（可选诊断，默认关闭）──────────────────────────────────────
# 每轮一行 JSON（固定字段、追加式），摘要工具 tools/turn_stats.py。默认不开：项目不做
# 基准测量；需要排查某次/某档性能时临时把 RAG_TURN_STATS=1，看完即关。
#   · prompt_tokens_est = 装配侧估算的整条 prompt token（message_tokens）
#   · prompt_eval_count = 服务端实际 prefill 的 token 规模（Ollama done 事件给值）
# 两者之比 ≈1 → 只有新增段被 prefill；≫1 → 整段重算。
TURN_STATS_ENABLED = env_bool("RAG_TURN_STATS", False)
TURN_STATS_FILE = (os.getenv("RAG_TURN_STATS_FILE") or "").strip() or os.path.join(_ARTIFACTS_DIR, "turns.jsonl")
# 台账轮转（2026-11-24）：单文件超过 10MiB 即整文件 rename，保留 2 代（.1/.2）。台账是
# 一行一 JSON 的追加文件，工具只读当前文件；旧读数在备份里可手工查。轮转失败只告警，
# 绝不让诊断路径变成故障源（与日志 handler 同一原则）。
TURN_STATS_MAX_BYTES = 10 * 1024 * 1024
TURN_STATS_BACKUPS = 2

# 观测（2026-11-10 组件解耦，OTel 核心）：设 RAG_OTLP_ENDPOINT 才生效——未设 = 每轮零
# 成本 no-op（连 opentelemetry 都不 import，全程懒加载）。OTLP HTTP 端点（Logfire /
# OTel Collector / 任何 OTLP 后端通用），服务名默认 rag-chatbot，采样全量（单用户
# 系统、每轮一条 span，量小）。与台账分工：turns.jsonl 是本位（本地排障全功能），
# trace 是外部窗口（面板上面看时延瀑布），两者吃**同一份 fields**——口径永不分叉。
RAG_OTLP_ENDPOINT = (os.getenv("RAG_OTLP_ENDPOINT") or "").strip()
RAG_OTEL_SERVICE = (os.getenv("RAG_OTEL_SERVICE") or "").strip() or "rag-chatbot"
# metrics 默认跟 traces 共用同一口（端点路径末段 traces→metrics，query 原样保留），
# 也可显式 RAG_OTLP_METRICS_ENDPOINT 覆盖（含 traces 未开只想发 metrics 的场景）；
# RAG_OTLP_METRICS=0 单独关掉 metrics，traces 不受影响。
RAG_OTLP_METRICS = env_bool("RAG_OTLP_METRICS", True)
_otel_state = {"tried": False, "tracer": None, "provider": None}
_OTEL_INIT_LOCK = threading.Lock()
_otel_metrics_state = {"tried": False, "meter": None, "provider": None, "instruments": None}
_OTEL_METRICS_LOCK = threading.Lock()


def _otel_metrics_endpoint():
    """traces 端点 → metrics 端点：只替换路径末段，query/fragment 原样保留。

    显式 RAG_OTLP_METRICS_ENDPOINT 优先。末段不是 traces 时不猜（猜错会把 metric
    发到 traces 路径上，后端静默丢弃），交给显式配置。
    """
    explicit = (os.getenv("RAG_OTLP_METRICS_ENDPOINT") or "").strip()
    if explicit:
        return explicit
    if not RAG_OTLP_ENDPOINT:
        return ""
    from urllib.parse import urlsplit, urlunsplit
    parts = urlsplit(RAG_OTLP_ENDPOINT)
    head, _, last = parts.path.rstrip("/").rpartition("/")
    if last != "traces":
        return ""
    return urlunsplit((parts.scheme, parts.netloc, f"{head}/metrics", parts.query, parts.fragment))


def _otel_tracer():
    """懒初始化 OTel：端点未设 → None；包缺失/初始化失败 → 一次性告警后永久退场。
    观测是增收益位不是依赖——崩了绝不拖累对话主链路（与日志/台账同一哲学）。

    并发形态（2026-11-11 修）：懒初始化包着**双检锁**。旧实现无锁——两线程同时首问，
    各自走一遍 init：set_tracer_provider 全局只能设一次，后到者被 OTel 拒绝并告警、
    BatchSpanProcessor 白建一份导出线程。锁内重查 _otel_state 后，第二线程直接复用。
    provider 记进 _otel_state 并 atexit shutdown：BatchSpanProcessor 持有后台导出
    线程 + 待发 span 队列，不 shutdown = 进程退出时最后一批 trace 静默丢失（恰是
    用户关页面前的最后一问，观测最有价值的一批）。"""
    if _otel_state["tracer"] is not None:
        return _otel_state["tracer"]
    if _otel_state["tried"] or not RAG_OTLP_ENDPOINT:
        return None
    with _OTEL_INIT_LOCK:
        if _otel_state["tracer"] is not None:
            return _otel_state["tracer"]
        if _otel_state["tried"]:
            return None
        _otel_state["tried"] = True
        try:
            from opentelemetry import trace as ot_trace
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
            provider = TracerProvider(resource=Resource.create({"service.name": RAG_OTEL_SERVICE}))
            exporter = OTLPSpanExporter(endpoint=RAG_OTLP_ENDPOINT)
            provider.add_span_processor(BatchSpanProcessor(exporter))
            ot_trace.set_tracer_provider(provider)
            _otel_state["provider"] = provider
            _otel_state["tracer"] = ot_trace.get_tracer(RAG_OTEL_SERVICE)
            if not _otel_state.get("atexit"):
                _otel_state["atexit"] = True
                atexit.register(_otel_shutdown)
            log(f"🔭 OTel 观测已开 → {RAG_OTLP_ENDPOINT}（service={RAG_OTEL_SERVICE}）")
            return _otel_state["tracer"]
        except Exception as exc:
            log(f"⚠️  opentelemetry 不可用，观测退场（不影响对话）: {type(exc).__name__}: {exc}")
            return None


def _otel_instruments(meter):
    """一次性建好全部 instrument（名字/单位/标签口径集中在这里）。"""
    return {
        "turns": meter.create_counter(
            "rag.turn.count", description="单轮完成数（按 status/done_reason）"),
        "turn_duration": meter.create_histogram(
            "rag.turn.duration", unit="s", description="整轮墙钟（检索 + 生成）"),
        "phase_duration": meter.create_histogram(
            "rag.phase.duration", unit="s", description="分段耗时（phase 属性区分）"),
        "ttft": meter.create_histogram(
            "rag.turn.ttft", unit="s", description="首字延迟"),
        "tps": meter.create_histogram(
            "rag.turn.tps", unit="{token}/s", description="服务端解码速率"),
        "prompt_tokens": meter.create_histogram(
            "rag.turn.prompt_tokens_est", unit="{token}", description="装配侧 prompt token 估算"),
    }


def _otel_meter():
    """懒初始化 metrics：与 tracer 同款双检锁 + 失败一次即退场。

    metrics 与 traces 独立：traces 没开也能单独发 metrics（显式给端点即可）。
    端点默认由 traces 端点派生（末段 traces→metrics，见 _otel_metrics_endpoint）。"""
    if _otel_metrics_state["meter"] is not None:
        return _otel_metrics_state["meter"]
    if not RAG_OTLP_METRICS or _otel_metrics_state["tried"]:
        return None
    endpoint = _otel_metrics_endpoint()
    if not endpoint:
        _otel_metrics_state["tried"] = True
        if RAG_OTLP_ENDPOINT:
            log("ℹ️  metrics 未启用：端点路径末段不是 traces，且未设 RAG_OTLP_METRICS_ENDPOINT")
        return None
    with _OTEL_METRICS_LOCK:
        if _otel_metrics_state["meter"] is not None:
            return _otel_metrics_state["meter"]
        if _otel_metrics_state["tried"]:
            return None
        _otel_metrics_state["tried"] = True
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
            OTLPMetricExporter,
        )
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
        from opentelemetry.sdk.resources import Resource
        provider = MeterProvider(
            resource=Resource.create({"service.name": RAG_OTEL_SERVICE}),
            metric_readers=[PeriodicExportingMetricReader(OTLPMetricExporter(endpoint=endpoint))],
        )
        meter = provider.get_meter(RAG_OTEL_SERVICE)
        _otel_metrics_state["instruments"] = _otel_instruments(meter)
        _otel_metrics_state["provider"] = provider
        _otel_metrics_state["meter"] = meter
        if not _otel_state.get("atexit"):
            _otel_state["atexit"] = True
            atexit.register(_otel_shutdown)
        log(f"📈 OTel metrics 已开 → {endpoint}（service={RAG_OTEL_SERVICE}）")
        return meter


def _otel_emit_metrics(fields: dict, phases: dict | None):
    """把同一份 fields/phases 记成 metric：turn 计数/整轮时长/分段时长/首字/TPS。

    属性只放低基数维度（status/done_reason/phase），query/error 原文不进标签。
    """
    meter = _otel_meter()
    if meter is None:
        return
    instruments = _otel_metrics_state["instruments"] or {}
    status = str(fields.get("status") or "unknown")
    turn_attrs = {"status": status}
    if fields.get("done_reason"):
        turn_attrs["done_reason"] = str(fields.get("done_reason"))
    instruments["turns"].add(1, turn_attrs)
    turn_start = fields.get("turn_start")
    if isinstance(turn_start, (int, float)):
        instruments["turn_duration"].record(max(0.0, time.time() - float(turn_start)), turn_attrs)
    ttft = fields.get("ttft_s")
    if isinstance(ttft, (int, float)):
        instruments["ttft"].record(float(ttft), {"status": status})
    tps = fields.get("tps")
    if isinstance(tps, (int, float)):
        instruments["tps"].record(float(tps))
    prompt_tokens = fields.get("prompt_tokens_est")
    if isinstance(prompt_tokens, (int, float)):
        instruments["prompt_tokens"].record(float(prompt_tokens))
    if isinstance(phases, dict):
        for name, rec in phases.items():
            if not isinstance(rec, dict):
                continue
            start, end = rec.get("start"), rec.get("end")
            if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
                continue
            phase_attrs = {"phase": name}
            if "cache_hit" in rec:
                phase_attrs["cache_hit"] = bool(rec["cache_hit"])
            instruments["phase_duration"].record(max(0.0, float(end) - float(start)), phase_attrs)


def _otel_shutdown():
    """atexit 兜底：把 trace/metrics 两个 provider 的待发队列 flush 出去再关线程。
    shutdown 已含 flush（OTel 语义）；失败只告警——退出路径不许被观测反向拖死。"""
    for label, provider in (
        ("trace", _otel_state.get("provider")),
        ("metrics", _otel_metrics_state.get("provider")),
    ):
        if provider is None:
            continue
        try:
            provider.shutdown()
        except Exception as exc:
            log(f"⚠️  OTel {label} provider.shutdown() 失败（退出收尾，忽略）: {type(exc).__name__}: {exc}")


def otel_emit_turn(fields: dict, phases: dict | None = None):
    """单轮 trace：直接吃 record_turn_stats 的同一份 fields（口径单一真相，不二次加工）。

    span 树是**轮末回溯式**构造的：先建父 span `rag.turn`（start = fields.turn_start，
    end = 现在），再把 fields.phases 里记录的相对秒换算成绝对时间，逐个补建子 span。
    为什么不在运行中开 live span：run_turn 是 generator，Stop 走 GeneratorExit，
    要把 span 生命周期绑进正文就得整体 try/finally 改写（约一百行）；而"未完成的轮
    既不落台账也不落 trace"本就是既定口径，回溯构造与它严格同义。

    子 span 的父子关系取自 phases 里的 parent 字段（retrieve.* 挂 retrieve，prefill/
    decode 挂 generate），缺省挂 rag.turn；时间戳与台账同源，不在 emit 侧重新计时。
    traces 与 metrics 各自懒初始化、各自可关；任何一路失败都只告警不抛（与
    record_turn_stats 同）——观测不许把一轮对话拖崩。"""
    tracer = _otel_tracer()
    try:
        phases = phases if phases is not None else fields.get("phases")
        if tracer is not None:
            from opentelemetry.trace import Status, StatusCode, set_span_in_context

            start_ns = int(
                (fields.get("turn_start")
                 or (time.time() - float(fields.get("retrieval_elapsed") or 0)
                     - float(fields.get("gen_elapsed") or 0))) * 1e9
            )
            attrs = {
                "turn.status": fields.get("status"),
                "turn.num_ctx": fields.get("num_ctx"),
                "turn.request_predict": fields.get("request_predict"),
                "turn.history_turns": fields.get("history_turns"),
                "turn.rewrite_used": bool(fields.get("rewrite_used")),
                "turn.retrieval_s": fields.get("retrieval_elapsed"),
                "turn.gen_s": fields.get("gen_elapsed"),
                "turn.prompt_tokens_est": fields.get("prompt_tokens_est"),
                "turn.history_tokens": fields.get("history_tokens"),
                "turn.context_tokens": fields.get("context_tokens"),
                "turn.over_window": fields.get("over_window"),
                "turn.answer_chars": fields.get("answer_chars"),
                "turn.ttft_s": fields.get("ttft_s"),
                "turn.tps": fields.get("tps"),
                "turn.prefill_ratio": fields.get("prefill_ratio"),
                "turn.done_reason": fields.get("done_reason") or "",
                "turn.error": fields.get("error") or "",
                "turn.phase_count": len(phases) if isinstance(phases, dict) else 0,
            }
            # OTel 属性值必须是标量/同形单层列表：None 一律剔除（"未知"不写成 0/""）。
            attrs = {k: v for k, v in attrs.items() if v is not None}
            span = tracer.start_span("rag.turn", start_time=start_ns, attributes=attrs)
            # ── 子 span：先父后子（按点名深度排序），父 span 必须先存在才能作为 context ──
            spans = {}
            if isinstance(phases, dict):
                for name in sorted(phases, key=lambda n: (n.count("."), n)):
                    rec = phases.get(name)
                    if not isinstance(rec, dict):
                        continue
                    start, end = rec.get("start"), rec.get("end")
                    if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
                        continue
                    parent_name = rec.get("parent") or ""
                    parent = spans.get(parent_name, span)
                    child_start = start_ns + int(float(start) * 1e9)
                    child_end = max(child_start, start_ns + int(float(end) * 1e9))
                    child = tracer.start_span(
                        f"rag.{name}", context=set_span_in_context(parent), start_time=child_start,
                    )
                    child.set_attribute("rag.phase", name)
                    if rec.get("cache_hit"):
                        child.set_attribute("rag.query_cache_hit", True)
                    child.end(end_time=child_end)
                    spans[name] = child
            if fields.get("status") == "done":
                span.set_status(Status(StatusCode.OK))
            else:
                span.set_status(Status(StatusCode.ERROR, description=str(fields.get("error") or "")[:300]))
            span.end(end_time=int(time.time() * 1e9))
        # metrics 与 traces 吃同一份 fields/phases；traces 没开也照常发。
        _otel_emit_metrics(fields, phases)
    except Exception as exc:
        log(f"⚠️  trace/metrics 发送失败（不影响本轮）: {type(exc).__name__}: {exc}")


def _rotate_jsonl(path, max_bytes, backups):
    """按大小轮转 JSONL（path → path.1 → … → path.N）。失败只告警。"""
    if max_bytes <= 0 or not os.path.exists(path) or os.path.getsize(path) < max_bytes:
        return
    for idx in range(backups - 1, 0, -1):
        src = f"{path}.{idx}"
        if os.path.exists(src):
            os.replace(src, f"{path}.{idx + 1}")
    os.replace(path, f"{path}.1")


def _append_jsonl_row(path, fields, label, rotate_bytes=0, backups=1):
    """台账式 JSONL 追加的共享内核（单轮/构建两份台账同款落盘协议）：
    目录自动建、首列 ts、ensure_ascii=False、写失败只告警不抛 —— 故障不能把台账
    升级成故障源（诊断路径不许崩，与日志 handler 的兜底同一原则）。

    rotate_bytes > 0 时先做整文件轮转（保留 backups 代）；轮转+追加在同一把进程锁内，
    避免 UI 多线程同时写台账时把行写进刚被 rename 的旧文件句柄。"""
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        row = {"ts": round(time.time(), 3)}
        row.update(fields)
        with _process_box("jsonl_append_lock", threading.Lock):
            if rotate_bytes:
                _rotate_jsonl(path, rotate_bytes, backups)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception as exc:
        log(f"⚠️  {label}写入失败（不影响本轮/本次构建）: {type(exc).__name__}: {exc}")


def record_turn_stats(fields: dict):
    """追加一条单轮台账。开关见 TURN_STATS_ENABLED；落盘协议见 _append_jsonl_row。"""
    if not TURN_STATS_ENABLED:
        return
    _append_jsonl_row(TURN_STATS_FILE, fields, "单轮台账", TURN_STATS_MAX_BYTES, TURN_STATS_BACKUPS)


# ── 构建台账（离线过程度量）───────────────────────────────────────────────────
# 与单轮台账同一落盘式样（追加式每行一条 JSON、写失败只告警），但口径刻意不同：
# **只记成功收尾的 stage**。失败半截的构建不产生任何产物（chunks.json/meta 保持上一版、
# 孤儿集合被清理），它的"耗时/命中分布"没有可比口径，硬记进台账只会污染 p50/p95；
# 失败本身留在 rag.log（异常摘要 + 完整栈）里，不复述。
# 摘要工具 tools/build_stats.py：复用率、向量来源（clone/hybrid/http）、嵌入/写批吞吐、
# 构造-往返分解。
BUILD_STATS_ENABLED = env_bool("RAG_BUILD_STATS", True)
BUILD_STATS_FILE = (os.getenv("RAG_BUILD_STATS_FILE") or "").strip() or os.path.join(_ARTIFACTS_DIR, "builds.jsonl")


def record_build_stats(fields: dict):
    """追加一条构建台账（process/index/sparse 成功收尾时各一条）。

    默认开（RAG_BUILD_STATS=0 关）：一行几百字节，换"每轮构建做了多少活、慢在哪一段"
    的可复盘读数。落盘协议见 _append_jsonl_row（与单轮台账同一内核）。
    """
    if not BUILD_STATS_ENABLED:
        return
    _append_jsonl_row(BUILD_STATS_FILE, fields, "构建台账")


def _source_of(record):
    """读来源字段，兼容配置字段与旧 book 字段。"""
    if not isinstance(record, dict):
        return ""
    for key in SOURCE_PAYLOAD_FIELDS:
        value = record.get(key)
        if value not in (None, ""):
            return str(value)
    return ""


def _chunk_value(chunk, key, default=""):
    """_PAYLOAD_SPEC 字段读取；source 兼容旧产物的 book 键。"""
    if key == "source":
        return _source_of(chunk) or default
    return chunk.get(key, default)


def chunk_payload(chunk, build_id, lexicon_id, chunk_fingerprint):
    payload = {f: _chunk_value(chunk, k, d) for f, k, d in _PAYLOAD_SPEC}
    payload[INDEX_BUILD_ID_FIELD] = build_id
    payload[LEXICON_ID_FIELD] = lexicon_id
    # 记录本索引是**哪一份分块产物**建起来的。检索侧拿它与当前切分指纹比对，等价于
    # 词表指纹那道闸门：没有它，process 之后的旧 chunks/Qdrant 会被 serve/api 静默
    # 继续服务（stages 报过期，但没人看），用户拿到的是无声的旧知识库。必填：不填 =
    # 新档没建指纹却能静默入库（失效原型：静默）。唯一调用点 build_index 已传。
    payload[CHUNK_FINGERPRINT_FIELD] = chunk_fingerprint
    return payload
RRF_K = env_int_min("RAG_RRF_K", 60, 0)
RRF_DENSE_WEIGHT = env_float_min("RAG_RRF_DENSE_WEIGHT", 1.0, 0.0)
RRF_SPARSE_WEIGHT = env_float_min("RAG_RRF_SPARSE_WEIGHT", 1.0, 0.0)
if not RRF_DENSE_WEIGHT and not RRF_SPARSE_WEIGHT:
    raise ValueError("RAG_RRF_DENSE_WEIGHT 与 RAG_RRF_SPARSE_WEIGHT 不能同时为 0：两条召回通道都退出等于检索恒为空。")

# 服务端融合（2026-11-10 "拿来即用"组件解耦）：把"双通道并发 + 客户端 RRF + payload 随交"
# 里**融合这一段**归位给存储引擎——Qdrant Query API 一次调用：dense/sparse 两个 prefetch +
# FusionQuery("rrf") 在服务端出名次序列，payload 随交。与客户端 weighted_rrf 的语义对齐：
# ① 权重——服务端 RRF 不接受通道权重，故只在两通道权重同为默认 1.0 时启用；非默认权重
#   自动回落客户端融合（只告警一次）。哪天真需要差异化权重，先核对 Qdrant per-prefetch
#   weight 能力，再考虑回收本开关。
# ② 上限——prefetch 各取 RAG_RRF_DENSE/SPARSE 召回深度 RECALL_LIMIT（与旧路径逐通道深度
#   一致），融合输出上限 RECALL_LIMIT×2 = 旧 weighted_rrf 的 limit=RECALL_LIMIT×通道数；
#   到重排之前依旧没有任何截断。
# ③ 深度追踪（return_steps）例外走旧路径：STEP_RECALL 的"每通道名次"只有客户端造得出来，
#   追踪语义优先于省一次往返——两路径互斥且并存，`evaluate` 随时对拍。
SERVER_FUSION = env_bool("RAG_SERVER_FUSION", True)
_SERVER_FUSION_WARNED = False

# 查询级缓存（C3 触发制落地，2026-11-10 组件解耦）：hybrid_search 结果 TTLCache，键 =
# (query, top_k, source)。查中即返回**零 RTT / 零重排**的同读；命中值是 deepcopy 快照
# （调用方可能改写结果条目，共享对象会被两轮写坏）。TTL=0 关闭。三条边界：
# ① 指纹闸门照常每轮执行（fail-closed 不因缓存放开）——缓存只省"闸门过后的往返"；
# ② 索引重建/别名整体换点后，TTL 窗口内旧命中最长存活 60s（.env 注释已写明，嫌大调小）；
# ③ return_steps 深追踪与空结果不进缓存——追踪要每步可复现；空结果避免偶发故障被
#   poison 60s（正常空召回本来就极罕见且确定，重查一次代价可控）。
RAG_QUERY_CACHE_TTL = env_int_min("RAG_QUERY_CACHE_TTL", 60, 0)
RAG_QUERY_CACHE_MAX = env_int_min("RAG_QUERY_CACHE_MAX", 64, 1)
def _query_cache_lock():
    """查询缓存的进程级锁（与缓存本体同寿命）。

    缓存必须是进程级（见 _process_box：Streamlit 每轮重建模块），锁就必须同寿命：
    锁留在模块级时，两个浏览器会话各自持**不同的锁**去改同一份 TTLCache —— cachetools
    不是线程安全的（__getitem__ 会动 LRU 链表、__setitem__ 可能触发驱逐），跨会话并发
    读写有真实竞态。锁与缓存一起放进盒子，才不会"锁了等于没锁"。
    """
    return _process_box("query_cache_lock", threading.Lock)


def _process_box(name, factory):
    """进程级单例盒子：跨 Streamlit「脚本重跑」存活（2026-11-22，换页治理配套）。

    为什么必须有这一层：Streamlit 每次 rerun 都会新建 __main__ 模块并把脚本 exec 一遍
    （script_runner 里的 module = _new_module("__main__")），所以本文件里**所有模块级
    变量在 UI 下每轮交互都归零**。查询缓存若挂在模块变量上，等价于每轮新建一个空
    TTLCache，跨轮永不命中（TTL 设多长都是摆设）；同理 _GPU_DETECTED / _MODEL_CTX_CACHE
    也每轮重算。sys 是进程内唯一不会被替换掉的对象，盒子挂它上面：CLI 与 UI 两种跑法
    语义一致，不引入新依赖，也不需要 st.cache_resource（CLI 下没有 st）。

    factory 只在首次构造时调用；返回 None 也算"已构造"（缺 cachetools 时不再反复重试）。
    """
    box = getattr(sys, "_rag_process_box", None)
    if box is None:
        box = {}
        sys._rag_process_box = box
    if name not in box:
        box[name] = factory()
    return box[name]


def _build_query_cache():
    try:
        from cachetools import TTLCache
    except ImportError:
        return None
    return TTLCache(maxsize=RAG_QUERY_CACHE_MAX, ttl=RAG_QUERY_CACHE_TTL)


def _query_cache():
    """懒建 TTLCache（cachetools 是查询缓存的"拿来即用"件：LRU+TTL 一并让库做）。
    缺包/异常只降级（返回 None = 缓存整体退场）——查询缓存是增收益位不是正确性
    依赖，语义上永远可以不命中，不许它成为第二轮故障源。

    实例存**进程级盒子**（_process_box）而非模块变量：模块变量在 Streamlit 下每轮
    rerun 归零，缓存会变成"每轮一个空缓存"，永远不命中（见 _process_box 注释）。
    读路径（get/deepcopy）不持锁：TTLCache 自身操作是原子性的（GIL 下 dict 级），
    锁只保护"建"，不为每次命中付锁价。"""
    if not RAG_QUERY_CACHE_TTL:
        return None
    with _query_cache_lock():
        cache = _process_box("query_cache", _build_query_cache)
    note = _process_box("query_cache_note", dict)
    if cache is None:
        if not note.get("warned"):
            note["warned"] = True
            log("⚠️  cachetools 未安装：查询级缓存退场（检索照常逐轮直查）")
        return None
    if not note.get("ready"):
        note["ready"] = True
        log(f"🟢 查询缓存已开：TTL {RAG_QUERY_CACHE_TTL}s，容量 {RAG_QUERY_CACHE_MAX} 条（进程级，跨 rerun 存活）")
    return cache
_RECALL_LIMIT_RAW = env_int("RAG_RECALL_LIMIT", 0)
if _RECALL_LIMIT_RAW < 0:
    raise ValueError(f"环境变量 RAG_RECALL_LIMIT={_RECALL_LIMIT_RAW!r} 不能为负数（0 表示跟随 RAG_RERANK_TOP_K，当前 {RERANK_TOP_K}）")
RECALL_LIMIT = _RECALL_LIMIT_RAW or RERANK_TOP_K
DEDUP_BY_PARENT = env_bool("RAG_DEDUP_BY_PARENT", True)

# ── 图谱通道（必选，Kùzu 嵌入式图库）──────────────────────────────────────────
# 2026-11-22 决策：Graph 是必选第三路，但不再自写 HTTP 服务；Kùzu 是外部嵌入式
# 图数据库（单文件，Cypher），随应用进程打开。缺图/异代/查询失败 = 本轮失败。
GRAPH_DB = os.path.join(_ARTIFACTS_DIR, "graph.kuzu")  # Kùzu 单文件；无自写服务
GRAPH_MANIFEST_JSON = os.path.join(_ARTIFACTS_DIR, "graph_manifest.json")
GRAPH_DB_VERSION = 3  # v3: Kùzu 嵌入式；chunk/aliases/code/DB meta 同代校验


def _kuzu():
    """外部图库 Kùzu 的唯一导入点。本地开发允许 .deps 兜底；生产由 requirements 安装。"""
    try:
        import kuzu  # noqa: PLC0415 - 惰性导入，CLI 不需要图库时不加载
        return kuzu
    except ImportError:
        _deps = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".deps")
        if _deps not in sys.path:
            sys.path.insert(0, _deps)
        import kuzu  # noqa: PLC0415
        return kuzu
# RRF 里的图谱权重：低于双路默认 1.0，先让图谱"只补漏、不抢戏"；按 eval 消融再调。
GRAPH_WEIGHT = env_float_min("RAG_GRAPH_WEIGHT", 0.45, 0.0)
# 单次查询最多返回多少条图谱候选（进 RRF 前）。24 ≈ 双路各 10 条的量级。
GRAPH_TOP_K = env_int_min("RAG_GRAPH_TOP_K", 24, 1)
# 查询命中实体上限：防"长问句里几十个人名"把图扩展打成全表扫描。
GRAPH_MAX_ENTITIES = env_int_min("RAG_GRAPH_MAX_ENTITIES", 6, 1)
# 图通道软超时：只约束服务内 Python/sqlite 组合段；超时按 fail-closed 处理（本轮失败）。
# 40ms 在冷启动/并发下会误伤；250ms 仍远低于一次 rerank，给本地 SQLite 足够余量。
GRAPH_TIMEOUT_MS = env_int_min("RAG_GRAPH_TIMEOUT_MS", 1000, 1)
# 熔断：连续失败 N 次后整体关闭 COOLDOWN 秒，再半开探测。图坏了不能拖垮问答。
GRAPH_BREAKER_FAILS = env_int_min("RAG_GRAPH_BREAKER_FAILS", 3, 1)
GRAPH_BREAKER_COOLDOWN_S = env_int_min("RAG_GRAPH_BREAKER_COOLDOWN_S", 60, 1)
# 高频实体降权阈值：df/N 超过它（如"共产党""中国"）权重压到 1/5，避免图通道被通用词灌满。
GRAPH_MAX_DF_RATIO = env_float_min("RAG_GRAPH_MAX_DF_RATIO", 0.35, 0.01)
# 共现边入图门槛：至少在 N 个父块里一起出现才算关系（1 次共现 = 噪声）。
GRAPH_BUILD_MIN_PAIR = env_int_min("RAG_GRAPH_BUILD_MIN_PAIR", 2, 1)
GRAPH_BUILD_MAX_COMMUNITIES = env_int_min("RAG_GRAPH_BUILD_MAX_COMMUNITIES", 400, 1)
# 自动实体挖掘：别名表只覆盖 35 个规范名，靠它撑不起关系图。用"称谓/机构/事件"
# 后缀模式从语料里补人、组织、事件；只收高频词，且与人工词表去重。0 = 只用手工词表。
GRAPH_BUILD_MINE_MIN = env_int_min("RAG_GRAPH_BUILD_MINE_MIN", 4, 1)
GRAPH_BUILD_MINE_LIMIT = env_int_min("RAG_GRAPH_BUILD_MINE_LIMIT", 400, 0)
# 原值"为这个句子生成表示以用于检索相关文章："（bge 官方查询指令）；按全裸 prompt 配置置空走裸查询嵌入。
BGE_QUERY_INSTRUCTION = os.getenv("RAG_EMBED_QUERY_INSTRUCTION", "")
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
BM25_MODEL_NAME = "qdrant/bm25"


def bm25_options():
    """稀疏通道的 BM25 配置。**分词与停用词都交给 Qdrant**（2026-10-14 组件化）。

    · tokenizer 由 "word" 改为 "multilingual"。实测（同一批文档 + 查询"中国革命的对象是谁"）：
      "word" / "whitespace" / "prefix" 对中文整句**零召回**（没空格 → 整句 1 个 token），
      "multilingual" 正确命中（相关 5.069 vs 无关 0.221）。故 Python 侧的 jieba 预分词整层删除。
    · stopwords 用 Qdrant 内置中文表（"chinese"）；关掉时用 {} —— 字符串 "none" 不是合法值
      （实测 400 Bad Request），"没有停用词"要用空对象表达。
    """
    return {
        "tokenizer": "multilingual",
        "stemmer": {"type": "none"},
        "stopwords": "chinese" if STOPWORDS_ENABLED else {},
        "ascii_folding": True,
    }


def history_to_messages(history):
    """会话 → 模型消息：只取 role/content；页面旁路字段（thinking/trace）永不进入生成上下文。"""
    out = []
    for m in history or []:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if not content or not str(content).strip():
            continue
        # 非字符串统一 str()：原样 append 会把 int/对象等非 str 内容直接送进 JSON 请求体，
        # Ollama 侧要么 400 要么静默 ToString，两种都与"发出去的是这段原文"的预期不符。
        out.append({"role": m.get("role") or "user", "content": str(content)})
    return out


def strip_current_turn(history, query):
    msgs = list(history or [])
    if not msgs or not query:
        return msgs, False
    last = msgs[-1]
    if (isinstance(last, dict) and last.get("role") == "user" and (last.get("content") or "").strip() == query.strip()):
        return msgs[:-1], True
    return msgs, False


def get_device():
    """全仓唯一设备判定入口：mps > cuda > cpu（2026-11-17 与 _detect_build_device 合一）。

    torch 缺失/损坏时退 cpu（CLI 纯文件命令不付 torch 启动成本；预检/资源汇总走同款
    容错）——真需要推理的路径随后会在 load_embedding_model 等加载点以具名错误暴露，
    这里吞异常不掩盖任何"能跑但装错设备"的静默分叉。"""
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _float16_ok(device):
    return device in ("mps", "cuda")


def _embed_use_fp16(device):
    """嵌入侧 fp16 政策（**单一事实源**）：GPU（mps/cuda）默认 fp16 **权重**；
    RAG_EMBED_FORCE_FP32=1 取消 fp16 权重档 —— 权重精度（load_embedding_model 的
    model_kwargs / load_reranker_model 的 automodel_args）与精度档展示（serve 的
    [profile] 行）必须**同源读这里**，任何一处各写一份都会产生"标签说 fp32、算的
    却是 fp16"的静默口径分裂（正是本仓反复点名的"两处各写一份必然分叉"原型）。

    2026-11-17 换 ST 后无 autocast：精度=权重（fp16 权重下旧版 autocast 本就幂等冗余，
    随手工前向一并退役）。本函数**不入**任何 code 指纹清单：档位是运行期（环境）配置
    而非代码变更 —— 改档不失效任何旧缓存、也不需要触发全量重算。
    """
    return _float16_ok(device) and not EMBED_FORCE_FP32


# ── 模型加载与向量化 ──
def _model_dir_ready(path):
    return bool(path) and os.path.isdir(path) and bool(os.listdir(path))


def _require_model_dir(path, what, hint):
    """模型目录检查：**只判断，不等待**（fail-fast）。

    旧实现会在 entrypoint 后台下载时 while + sleep(2) 轮询目录出现（最长 900s）——
    那是自己写等待，已删。权重供给归构建期（base 镜像/tools/fetch_models.sh）；目录
    不在就是没准备好，立刻抛出带下一步动作的错误，由编排层决定是否重启，不在进程里睡。
    """
    if _model_dir_ready(path):
        return path
    raise RuntimeError(f"{what}模型目录缺失或为空: {path!r} —— {hint}")


def load_embedding_model(device=None, model_path=None):
    """嵌入模型加载：sentence-transformers 单一实现（2026-11-17 换芯）。

    服务端 infinity 的 torch 引擎就是 ST 的补丁版（SentenceTransformerPatched）——
    本地备胎换 ST 后两端**同库同源**：strip / CLS 池化 / L2 归一全部是 ST 原生行为，
    旧手写 AutoModel 的复刻对齐史终结（曾因尾部 \n 多出一个 ▁ token 偏 ~0.003 cos，
    见 embedpairs 探针注释；复刻与原版之间永远存在漂移面，同库即无漂可谈）。

    精度仍按设备派生（_embed_use_fp16 单一事实源）：GPU = fp16 权重（ST model_kwargs
    的 torch_dtype 承载——fp16 权重下旧版 autocast 本就幂等冗余，随手工前向一并删除）；
    CPU = fp32（fp16 在 CPU 上不加速反而更慢）。RAG_EMBED_FORCE_FP32=1 = 质量优先档
    （GPU 也 fp32）。
    截断显式钉 st.max_seq_length=512：查询侧短文本，与旧手写 max_length=512 同款上限
    （bge-m3 tokenizer 上限 8192 太宽，不钉会在超长输入上与手写时代分叉）。

    返回 (tokenizer, model, device) 三元组形态不变：tokenizer 供 trace 的 token 预算列
    （与 load_rerank_tokenizer_only 同款用途），model = SentenceTransformer 对象
    （embed() 对它调 encode）。
    """
    import torch
    from sentence_transformers import SentenceTransformer
    device = device or get_device()
    dtype = torch.float16 if _embed_use_fp16(device) else torch.float32
    model_path = _require_model_dir(
        model_path or EMBED_MODEL_PATH, "嵌入",
        "创空间看运行日志的 [entrypoint] 权重下载行（下载完成后再试）；"
        "本地确认 RAG_EMBED_MODEL_PATH 指向可用的模型目录",
    )
    st = SentenceTransformer(model_path, device=device, model_kwargs={"torch_dtype": dtype})
    st.max_seq_length = 512
    return st.tokenizer, st, device


def load_reranker_model(device=None):
    """重排模型加载：CrossEncoder（与嵌入同日换芯，两端同源理由同 load_embedding_model）。

    automodel_args torch_dtype = 权重精度按设备派生（_float16_ok 政策与旧版逐字同款）；
    max_length 显式钉 RERANK_MAX_LENGTH（旧手写同款）。返回 (tokenizer, model, device)
    三元组形态不变：tokenizer 供 trace 预算列，model = CrossEncoder（rerank_indices
    对它调 predict）。
    """
    import torch
    from sentence_transformers import CrossEncoder
    device = device or get_device()
    dtype = torch.float16 if _float16_ok(device) else torch.float32
    model_path = _require_model_dir(
        RERANK_MODEL_PATH, "重排",
        "创空间看运行日志的 [entrypoint] 权重下载行（下载完成后再试）；"
        "本地确认 RAG_RERANK_MODEL_PATH 指向可用的模型目录",
    )
    ce = CrossEncoder(
        model_path, max_length=RERANK_MAX_LENGTH, device=device,
        automodel_args={"torch_dtype": dtype},
    )
    return ce.tokenizer, ce, device


def load_rerank_tokenizer_only():
    """http 重排后端下只加载 tokenizer（几十 MB），不加载权重。

    steps 的 token 预算列需要它；拿不到就返回 None，由调用点把这几列留空 —— 不编造数字，
    也不因为"算不出 trace 的辅助列"而让检索失败。
    """
    try:
        from transformers import AutoTokenizer
        if not _model_dir_ready(RERANK_MODEL_PATH):
            return None
        return AutoTokenizer.from_pretrained(RERANK_MODEL_PATH)
    except Exception as exc:
        log(f"⚠️  http 重排：本地重排 tokenizer 加载失败（steps 的 token 预算列将留空）: {type(exc).__name__}: {exc}")
        return None


def embed(texts, tokenizer, model, device, is_query=False):
    """嵌入薄壳：sentence-transformers encode（2026-11-17 换芯）。

    is_query 时客户端拼 BGE_QUERY_INSTRUCTION 指令前缀——与 http 后端同口径
    （两端各自拼，契约一致，见 _http_embed 同款代码）。
    strip / CLS 池化 / L2 归一全部由 ST 承载：normalize_embeddings=True 与旧手写
    F.normalize(p=2, dim=1) 同语义；strip 是 ST tokenize 前的原生行为（服务端
    infinity 继承同一份 ST，两端同库同源）。tokenizer 形参保留（调用点三元组形态
    不变），ST 内部自用。

    旧 _embed_batch（AutoModel 手工前向 + autocast）已删——它就是 ST 语义的逐字
    复刻，换库后由库本体承担；等价性验收走 embedpairs 三侧对拍（cos≥0.999 闸）。
    """
    if is_query:
        texts = [BGE_QUERY_INSTRUCTION + t for t in texts]
    return model.encode(texts, normalize_embeddings=True)


# ── 分块：归一、分句、父子打包 ──
# 段落硬边界判据：只认**真正空行**（两个连续换行，允许 \r）。句内单个 \n 是软折行，
# 属合法排版；而"行内只含空格/TAB 的空行"（\n[ \t]*\n）sentencex 并不当边界 ——
# 旧正则把它也算作硬边界，于是"空行带尾随空格、空行后紧跟闭引号（”）"这类合法 txt
# 会在这里直接抛错，把 process 整体打崩（与 D1 同类：报错还把原因误指成 sentencex 变了）。
NORMALIZE_QUOTES = env_bool("NORMALIZE_QUOTES", True)


# 文本归一化组件（2026-10-14 组件化）：
#   · ftfy —— 修**编码层**的坏：mojibake（"ï¿½"这类）、错编码的引号/连字。
#     只用它修编码，其余全部关掉：ftfy 默认还会 uncurl_quotes（把弯引号拉直，直接
#     与 fix_quotes 打架）、fix_character_width（改全角宽度）、fix_line_breaks（动换行，
#     与"不归一 CRLF"的决定冲突）。判据是"一个功能只能有一个实现"。
#   · OpenCC —— 繁简/异体归一（t2s）。简化字语料上是恒等变换；作用是让**同一实体的
#     两种写法**在稀疏与稠密两侧不再分叉。置空则跳过转换。
FTFY_FIX = { "fix_encoding": True, "unescape_html": False, "remove_terminal_escapes": False, "fix_latin_ligatures": False, "fix_character_width": False, "uncurl_quotes": False, "fix_line_breaks": False, "fix_surrogates": False, "remove_control_chars": False, }
TEXT_OPENCC = (os.getenv("RAG_TEXT_OPENCC") or "t2s").strip()
_OPENCC_INSTANCE = None
_OPENCC_LOCK = threading.Lock()


def _opencc():
    """惰性取 OpenCC 转换器（首次调用才 import，符合"第三方依赖全部惰性"）。

    双检锁：预热线程与首个查询并发归一时，旧写法会各建一份转换器（一份白占内存一份
    被 GC，词典加载白付一趟）。与 lexicon 单例双检锁同一纪律。
    """
    global _OPENCC_INSTANCE
    instance = _OPENCC_INSTANCE
    if instance is None:
        with _OPENCC_LOCK:
            if _OPENCC_INSTANCE is None:
                from opencc import OpenCC
                _OPENCC_INSTANCE = OpenCC(TEXT_OPENCC)
        instance = _OPENCC_INSTANCE
    return instance


def normalize_text(text):
    """归一化组件入口：ftfy 修编码 → OpenCC 繁简归一。"""
    import ftfy
    text = ftfy.fix_text(text, **FTFY_FIX)
    if TEXT_OPENCC:
        text = _opencc().convert(text)
    return text


def fix_quotes(text):
    """把直引号 " 归一到弯引号：**单遍二值状态机，所有引号字符共同参与状态**。

    判据只有一条：**当前位置是否处在"已开未闭"的引号里** —— 在内则为闭引号，
    在外则为开引号。“ ” 与已判定的 " 一起维护这个状态。

    为什么不能靠"看前一个字符"（旧实现的做法）：旧规则把"直引号左侧紧邻
    句读/空白/括号/右引号"当作**必为开引号**的硬信号（`_OPEN_QUOTE_CTX`）。
    该前提在真实语料上常常是**反的**，实测（某真实语料，2426 个直引号）：
        `："` 出现   0 次   —— 直引号从不作开引号（开引号一律写 “，5777 次）
        `？"` 出现 915 次   —— 句末标点后的直引号是**闭**引号
        `！"` 出现 402 次、`。"` 45 次
    即"紧跟句读"恰恰是**闭引号**的特征。按旧规则，2426 个直引号里有 2094 个
    被判成开引号，其中 1734 个紧跟中文标点 —— 结果把该文本的引号不配平从
    1600 个未配对 “ 推到 3362 个（`“` 7896 / `”` 4534），把该函数本想修的
    引号错位**做成了一倍**（真实语料里的坏样本）。

    为什么不能只靠 `_paired_curly_positions`（只让成对弯引号参与状态）：
    它把 “ 与 ” 配对，**不承认直引号也是一个闭引号**。混合型文本里大量 “ 的闭合者
    就是 "，于是它们被判为"孤儿"、不参与状态 —— 复算显示只有 332 个直引号
    在状态内（即能被判为闭引号），剩下 ~1700 个仍然是错的。

    为什么"孤儿引号"不再是问题：孤儿的统计口径本身就来自旧算法的假设。
    在"所有引号一起维护状态"的模型下，一个 “ 由谁闭合不再需要预先知道 ——
    每个引号字符都只是把状态翻一次，局部结构因此始终成立。

    纯直引号型文本（`他说"你好"`）的行为与旧规则 2（成对交替）完全一致，
    混合型文本也正确；`NORMALIZE_QUOTES=0` 是逃生开关。
    """
    if '"' not in text:
        return text

    out = []
    inside = False
    for ch in text:
        if ch == '"':
            if inside:
                out.append("\u201d")
                inside = False
            else:
                out.append("\u201c")
                inside = True
        else:
            out.append(ch)
            # 弯引号同样参与状态：只承认直引号的"开"、不承认它的"闭"，
            # 正是上一版失效的根源。
            if ch == "\u201c":
                inside = True
            elif ch == "\u201d":
                inside = False
    return "".join(out)


# （已删除）分块期嵌入单例 _get_embed_model/_EMBED_MODEL/_EMBED_TOKENIZER：2026-10-14
# 组件化后语义定界改由 semantic-text-splitter 按结构递归切分，process 不再做逐句嵌入，
# 这三个名字全仓已无任何调用点；留着只会让人以为"分块还要加载嵌入模型"。


# （已删除）_mps_empty_cache：分块/建索引用语义分块（句级小批量，内存占用 <0.5GB）与
# http 嵌入服务，都不再触碰 MPS 缓存池；2026-10-15 commit 1c95edf 之后零调用点，
# 留着只会误导人以为"每批要清 MPS 缓存"（实测该调用在 8G 上反而触发水位异常抛错，
# 见 .env MPS 段注释：empty_cache 也会触碰 LOW/HIGH 水印校验）。


def _token_counter(tokenizer):
    """容量回调：把"块 ≤ N"表达成 **token** 上限（与改造前同一把尺子）。"""
    def _count(text):
        return len(tokenizer.encode(text, add_special_tokens=False))
    return _count


def _merge_tiny_parents(parents, tokenizer):
    """把过短的父块并入相邻父块 —— 组件不做合并，这是旧 _merge_small_texts 的等价物。

    只做**拼接**，且只在"合并后仍 <= PARENT_MAX_TOKENS"时合并：上限是硬不变量，块太短只是
    质量问题（短父块没有上下文可给，9.8% 的父块曾短于 40 token）。trim=False 的块自带边界
    空白，直接相加即逐字无损。
    """
    out = list(parents)
    if not out:
        return out
    count = _token_counter(tokenizer)
    i = 0
    while i < len(out) - 1:
        if count(out[i]) < PARENT_MIN_TOKENS and count(out[i] + out[i + 1]) <= PARENT_MAX_TOKENS:
            out[i] = out[i] + out[i + 1]
            del out[i + 1]
        else:
            i += 1
    return out


def _hierarchical_split(text, tokenizer):
    """父子分块：**机械部分交给 semantic-text-splitter**，父子契约不变。

    2026-10-14 组件化。改造前这里是"逐句嵌入 + 余弦阈值定界（_semantic_split）+ 平衡打包
    + 小块合并"的一大套自研逻辑（process 的耗时大头也在那批逐句嵌入上）。现在：

      · 父块：capacity=PARENT_MAX_TOKENS，按段落/句子结构递归切分
      · 子块：在每个父块内部再切，capacity=CHILD_MAX_TOKENS、overlap=CHUNK_OVERLAP
      · 容量用**本仓库的 tokenizer** 度量（from_callback），故"父≤512 / 子≤128 token"
        与改造前同源同义；tokenizer 参数因此仍是必需的（旧实现只把它往下游传）
      · trim=False —— 实测这是"**切分逐字无损**"不变量成立的必要条件：
        trim=True 会吃掉块边界空白，join(chunks) != text

    返回 [(child_text, parent_text), ...]。子块恒为父块子串（组件在父块**内部**再切，
    天然成立）；纯空白块照旧原样产出，由调用方（build_chunks）统一丢弃并留痕。
    """
    from semantic_text_splitter import TextSplitter
    count = _token_counter(tokenizer)
    # **只给上限**：实测（40 篇）区间容量在这个组件里不是"合并小块"的意思 —— 父块区间
    # (192,512) 会把父块从 411 涨到 672、短父块从 30 涨到 110，子块区间还会让子块翻倍
    # （4240 vs 2014）；子块区间更会直接撞 ValueError(overlap >= 容量下界) 让 process 全量失败。
    parent_splitter = TextSplitter.from_callback(count, PARENT_MAX_TOKENS, trim=False)
    child_splitter = TextSplitter.from_callback(count, CHILD_MAX_TOKENS, overlap=CHUNK_OVERLAP, trim=False)
    for parent_text in _merge_tiny_parents(parent_splitter.chunks(text), tokenizer):
        for child_text in child_splitter.chunks(parent_text):
            yield (child_text, parent_text)


def read_book_text(filepath):
    """严格解码文档文本；遇到非法 UTF-8 字节时精确报错，并降级为 U+FFFD。

    不用 errors="ignore" 静默丢弃坏字节（实测多份文档各有 2 处），
    否则损坏位置和内容都无从追查。这里坏字节被替换成 U+FFFD（可检测、可回溯）。

    不做 CRLF 归一：实测 sentencex 自身就把 \r\n\r\n 当句边界且输出不含 \r
    （含 8436 个 CR 的文档同样如此），全部文档的句子序列与归一前逐元素完全相同。

    最后做引号归一（NORMALIZE_QUOTES），见 fix_quotes。
    """
    with open(filepath, "rb") as f:
        raw = f.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        log(
            f"    ⚠️  {os.path.basename(filepath)} 非法 UTF-8 字节: "
            f"偏移 {e.start}-{e.end}，字节 {raw[e.start:e.end]!r}（已替换为 U+FFFD）"
        )
        text = raw.decode("utf-8", errors="replace")
    text = normalize_text(text)
    if NORMALIZE_QUOTES:
        text = fix_quotes(text)
    return text


read_document_text = read_book_text  # 通用别名；保留 read_book_text 以兼容分块指纹
# 指纹单元 = 真正决定切分结果的自研代码。引号归一、文档读取（含 ftfy+OpenCC 归一化）、
# 父子分块（semantic-text-splitter 的调用参数与容量回调）、token 计数器与短父块合并。
# 分块组件的**版本**另在 config 指纹里（splitter 项）。
# normalize_text/_opencc 必须在这里：read_book_text 只是**调用**它们，改归一化实现
# （换清洗项、换 OpenCC 配置语义）不改 read_book_text 的源码 —— 漏掉就是"改了归一化、
# 指纹不动、旧分块静默沿用"（fix_quotes 早已在列，两者是同一层的实现）。
# _contextual_text：A2 前文前缀规则；它改 contextual_text 原文（入库文本），漏掉就是
# "改了前缀口径、指纹不动、旧向量静默复用"。
_CHUNKING_CODE_UNITS = (
    "fix_quotes",
    "read_book_text",
    "normalize_text",
    "_opencc",
    "_hierarchical_split",
    "_token_counter",
    "_merge_tiny_parents",
    "_contextual_text",
)


def _package_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return "unknown"


def _source_fingerprint(names, hexlen=16):
    """inspect.getsource 指纹的共享内核（分块指纹 / 嵌入 http 身份键两处共用；已删的
    _embed_code_fingerprint 是第三份同型，随 npz 缓存退役）。各名源码串接后 sha256 取
    前 hexlen 位；名字查不到（退役/未定义）记 <unavailable> 哨兵参与哈希 —— 指纹因此
    与任何真实值都不同（fail-closed），不会静默匹配旧产物。

    调用者自身**不得进 names**：指纹哈希的是别人的源码，改本函数不会换键（无需担心
    本函数演进触发重建）。
    """
    import inspect
    parts = []
    for name in names:
        fn = globals().get(name)
        try:
            parts.append(f"{name}:{inspect.getsource(fn)}")  # type: ignore[arg-type]
        except (OSError, TypeError):
            parts.append(f"{name}:<unavailable>")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:hexlen]


def _chunking_code_fingerprint():
    return _source_fingerprint(_CHUNKING_CODE_UNITS)


def _chunking_config_fingerprint():
    # embed_model_content：同路径换权重必须触发重分块/重建缓存；目录不可用时它是哨兵，
    # 这时**单独报"嵌入模型目录缺失"**，而不是让指纹比对去打"请重跑 process+index"
    # （那条路正需要这个目录，报错会把排查方向指反）。
    _model_content = _model_content_fingerprint()
    if _model_content == _MODEL_CONTENT_UNKNOWN:
        raise RuntimeError(
            f"嵌入模型目录缺失或为空: {EMBED_MODEL_PATH!r} —— 无法计算切分指纹，"
            f"也就无法判断分块/索引是否新鲜（重跑 process 与 index 都需要这个目录，"
            f"先恢复权重：本地看 RAG_EMBED_MODEL_PATH，创空间看运行日志的权重下载行）"
        )
    payload = { "child_max_tokens": CHILD_MAX_TOKENS, "parent_max_tokens": PARENT_MAX_TOKENS, "parent_min_tokens": PARENT_MIN_TOKENS, "chunk_overlap": CHUNK_OVERLAP, "contextual_prefix_chars": CONTEXTUAL_PREFIX_CHARS, "normalize_quotes": NORMALIZE_QUOTES, "text_opencc": TEXT_OPENCC, "ftfy_fix": json.dumps(FTFY_FIX, sort_keys=True), "embed_model": EMBED_MODEL_PATH, "embed_model_content": _model_content,         # 分块组件版本：升级它会改变切分边界，漏掉就会让"产物过期"不被发现（组件版本进指纹的通用理由；曾指涉已退场的 sentencex）
        "splitter": _package_version("semantic-text-splitter"), "chunking_code": _chunking_code_fingerprint(), }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16], payload


def _chunking_fingerprint(sources, config_fp=None):
    """**存盘与比对共用的唯一切分指纹** = 配置指纹 + 源文本 sha 指纹。

    为什么必须把源文本并进来：索引 payload 里的 chunk_fingerprint 是检索侧 fail-closed
    闸门的唯一判据（_check_chunk_freshness）。只算配置时，"改了语料 + 只跑 process"会让
    索引里的旧指纹与"当前"仍然相等 —— 闸门恒等放行，serve 静默继续服务旧知识库，只有
    stages 能发现（失效原型：静默 + 判据恒真）。两侧都调这一个函数，口径不可能分叉。
    """
    if config_fp is None:
        config_fp = _chunking_config_fingerprint()[0]
    blob = f"{config_fp}|{json.dumps(sources, sort_keys=True, ensure_ascii=False)}"
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _sources_fingerprint(paths):
    """每份源文档的 sha 指纹（1MB 流式读：源文件很大时不必一次性载入内存）。

    只供"语料有没有变"判断，语义不变：流式分块哈希与整文件一次哈希结果一致。
    """
    out = {}
    for path in paths:
        with open(path, "rb") as f:
            h = hashlib.sha256()
            while True:
                block = f.read(1024 * 1024)
                if not block:
                    break
                h.update(block)
            out[os.path.relpath(path, DATA_DIR)] = h.hexdigest()[:16]
    return out


class _DocGlobConfigError(FileNotFoundError):
    """RAG_DOC_GLOB 写死成无通配符的文件名、且该文件不存在 —— 这是**配置错误**，
    与"目录缺失"（环境污染，按未构建处理）语义不同：上层 gate 借此把"corpus 非空但没
    建库"的误导（用户先重跑 process 而非先修 glob）阻断掉。"""


def _document_paths():
    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(f"找不到数据目录: {DATA_DIR}")
    paths = sorted(
        p for p in glob.glob(os.path.join(DATA_DIR, DOC_GLOB), recursive=True)
        if os.path.isfile(p)
    )
    if not paths and not glob.has_magic(DOC_GLOB):
        # 区分两种"一个都没匹配"：glob 里**没有通配符**等于写死了文件名，匹配不到就是配置
        # 指错了（保留 raise，且用专门子类 —— _corpus_has_searchable_content 需要钳住
        # "配置错误 ≠ corpus 非空"）；目录存在、通配符没命中则是**合法边界** —— 语料被清空，
        # 必须返回空列表走 0 文档分支，否则空语料让 process/index 双双失败、知识库永远
        # 清不掉（旧写法一律 raise：把"清空"这个正常操作变成不可达状态）。
        raise _DocGlobConfigError(
            f"{DATA_DIR} 中没有匹配 {DOC_GLOB!r} 的文档"
            f"（该 glob 不含通配符，等于指定了单个文件名 —— 检查 RAG_DOC_GLOB 与 RAG_DATA_DIR）"
        )
    return paths


_DOC_NAME_CACHE: dict = {}


def _document_names(paths):
    """{绝对路径: source 名}（唯一化表）：**完整相对路径全量参与，只在冲突时加短哈希**。

    候选名 = 相对路径去扩展名 + 路径分隔符编码成 "__"，与旧产物逐字相同 —— 未冲突时
    source 名、point id、文档缓存名都不变（换名会让重建后的检索基线不可比）。旧实现只对
    "名字里含 __"加哈希，于是**同 stem 不同扩展**（a.txt / a.md，放宽 RAG_DOC_GLOB 后很
    常见）派生同一个 source/id/parent_id：两篇文档在 payload 与文档缓存里互相覆盖，而且
    因名字相同、判据恒真，每次 process 都要重算这两篇（失效原型：多份 + 静默覆盖）。
    冲突组内一律追加相对路径短哈希；含 "__" 的候选（路径分隔符编码与文件名撞名）照旧加。
    """
    key = (DATA_DIR, DOC_GLOB, tuple(paths))
    names = _DOC_NAME_CACHE.get(key)
    if names is None:
        rels = {p: os.path.relpath(p, DATA_DIR) for p in paths}
        groups: dict = defaultdict(list)
        for p, rel in rels.items():
            groups[os.path.splitext(rel)[0].replace(os.sep, "__")].append(p)
        names = {}
        for candidate, members in groups.items():
            if len(members) == 1 and "__" not in candidate:
                names[members[0]] = candidate
                continue
            for p in members:
                names[p] = f"{candidate}_{hashlib.sha256(rels[p].encode('utf-8')).hexdigest()[:16]}"
        _DOC_NAME_CACHE.clear()   # 表很小；只留最近一次（换 DATA_DIR/GLOB 时不残留旧映射）
        _DOC_NAME_CACHE[key] = names
    return names


def _doc_cache_path(source_name):
    return os.path.join(DOC_CHUNK_DIR, source_name + ".json")


def _load_doc_chunks(source_name, sha, fingerprint):
    """单文档分块缓存：内容 sha 与切分指纹一致才复用；否则重算（增删改增量的关键）。
    这里的 fingerprint 是**分块配置指纹**（config_fp，与文档集无关），不是语料级全局
    指纹 —— 后者把全部文档并在一起，任何一篇变化都会让所有未变文档失配（见 build_chunks
    的 jobs 注释）。判定用的是 OR：sha 或 fingerprints 任一失配都重算；历史缓存里存全局
    指纹 → 升级后首轮全 miss 一次性重算，此后恢复增量命中。"""
    path = _doc_cache_path(source_name)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("source") != source_name:
            return None
        if cached.get("sha256") != sha or cached.get("chunking_fingerprint") != fingerprint:
            return None
        chunks = cached.get("chunks")
        if not isinstance(chunks, list):
            return None
        if chunks and set(chunks[0]) != _RECORD_FIELDS:
            return None
        return chunks
    except Exception as exc:
        log(f"    ⚠️  文档缓存不可用，将重算 {source_name}: {type(exc).__name__}: {exc}")
        return None


def _write_json_atomic(path, obj, indent=None):
    """JSON 原子落盘的共享内核（文档缓存/chunks meta/index manifest/对拍凭证/评估报告
    五处同型，2026-11-17 去重复审合并）：tmp(path+".tmp") + os.replace —— 进程被杀/
    写半截都不会留下"看起来完整"的假产物，读侧要么见旧文件要么见新文件。目录自动建；
    写失败就地清掉半截 tmp（失败语义单点，调用方只管记日志/决定是否致命）。"""
    tmp = path + ".tmp"
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=indent)
        os.replace(tmp, path)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _save_doc_chunks(source_name, sha, fingerprint, chunks):
    try:
        path = _doc_cache_path(source_name)
        _write_json_atomic(path, { "source": source_name, "sha256": sha, "chunking_fingerprint": fingerprint, "chunks": chunks })
    except Exception as exc:
        log(f"    ⚠️  文档缓存写入失败（本次分块不受影响）: {type(exc).__name__}: {exc}")


def _gc_doc_chunks(keep_names):
    """删除已不存在文档的分块缓存（增删改里的「删」）；顺带清掉中断遗留的 .tmp。
    失败不影响分块。"""
    try:
        if not os.path.isdir(DOC_CHUNK_DIR):
            return
        removed = 0
        tmp_removed = 0
        for name in os.listdir(DOC_CHUNK_DIR):
            path = os.path.join(DOC_CHUNK_DIR, name)
            if name.endswith(".json.tmp"):
                # 写入中断遗留的半截文件：不属于任何文档缓存，旧逻辑匹配不到后缀永不清理
                os.remove(path)
                tmp_removed += 1
            elif name.endswith(".json") and name[:-5] not in keep_names:
                os.remove(path)
                removed += 1
        if removed:
            log(f"清理 {removed} 个已删除文档的分块缓存")
        if tmp_removed:
            log(f"清理 {tmp_removed} 个中断遗留的分块缓存临时文件")
    except Exception as exc:
        log(f"    ⚠️  文档缓存清理失败（不影响本次分块）: {type(exc).__name__}: {exc}")


# ── 分块产物与门禁 ──
# 分块并行：**按文档分发、按原顺序收集**。每篇文档互相独立（读自己的文件、切自己的文本、
# 写自己的 artifacts/docs/<name>.json 缓存），串行的唯一理由只是历史上只有一条 for 循环。
# 主进程只做三件事：分发、按下标归位、按原顺序汇总 —— 故产物与串行逐字节相同。
_CHUNK_WORKER: dict = {}
_ORIGINAL_LOG = log  # 分块期 log 会被临时接管，这里留一份原件（接管函数用它兜底）


def _chunk_capture_log(*parts):
    """分块期的 log 落进缓冲区。worker 直接往 stdout/rag.log 写会让并行日志交错、顺序与
    串行不一致；统一回主进程按文档顺序打印（顺序、内容与串行逐行相同）。"""
    sink = _CHUNK_WORKER.get("messages")
    if sink is None:
        _ORIGINAL_LOG(*parts)
    else:
        sink.append(" ".join(str(part) for part in parts))


def _chunk_worker_tokenizer():
    """worker 进程内的分词器单例：Rust tokenizers 直读 tokenizer.json（不再装 transformers）。

    2026-11-01 提速：旧实现每篇文档都走 HF AutoTokenizer，且 worker 冷启动要 import
    transformers（2.4-5.7s/进程）。这里直接 tokenizers.Tokenizer 读 tokenizer.json ——
    与 HF 同一份底层实现、逐 id 相等（实测 8 篇全篇 encode 0 差异），启动只 import
    tokenizers；再叠一层"文本→token 数"记忆化（父/子 splitter 与合并回调会重复数同一段）。
    tokenizers 缺失/无 tokenizer.json 时自动回退 HF，语义不变。
    """
    tok = _CHUNK_WORKER.get("tokenizer")
    if tok is not None:
        return tok

    class _CachedTokenizer:
        """最小接口：只需 encode(text, add_special_tokens=False) → 带 len 的 id 列表。"""

        __slots__ = ("_encode", "_cache", "_chars", "_max_entries", "_max_chars")

        def __init__(self, encode_fn):
            self._encode = encode_fn
            self._cache: dict = {}
            self._chars = 0
            self._max_entries = 200_000
            self._max_chars = 64 * 1024 * 1024

        def encode(self, text, add_special_tokens=False):
            cached = self._cache.get(text)
            if cached is not None:
                return cached
            ids = self._encode(text, add_special_tokens)
            if len(self._cache) < self._max_entries:
                self._cache[text] = ids
                self._chars += len(text)
                if self._chars > self._max_chars:
                    self._cache.clear()
                    self._chars = 0
            return ids

    try:
        import tokenizers as _tokenizers
        path = os.path.join(EMBED_MODEL_PATH, "tokenizer.json")
        raw = _tokenizers.Tokenizer.from_file(path)

        def _rust_encode(text, add_special_tokens):
            return raw.encode(text, add_special_tokens=add_special_tokens).ids

        tok = _CachedTokenizer(_rust_encode)
        _CHUNK_WORKER["tokenizer_kind"] = "rust"
    except Exception as exc:
        from transformers import AutoTokenizer
        hf = AutoTokenizer.from_pretrained(EMBED_MODEL_PATH)

        def _hf_encode(text, add_special_tokens):
            return hf.encode(text, add_special_tokens=add_special_tokens)

        tok = _CachedTokenizer(_hf_encode)
        _CHUNK_WORKER["tokenizer_kind"] = f"hf-fallback({type(exc).__name__})"
    _CHUNK_WORKER["tokenizer"] = tok
    return tok


def _contextual_text(child_text, parent_text, offset, prefix_chars):
    """A2：父块内前文前缀（只取**同一父块内**、本块之前的文字）。

    offset = child_text 在 parent_text 中的起始下标。offset <= 0（父块首块/定位失败）
    不加前缀：既没有"前文"，也绝不跨父块硬拼上一块的尾巴 —— 那会把另一个主题的
    句子混进向量，召回变好只是巧合。prefix_chars <= 0 时原样返回（功能关闭）。
    """
    if prefix_chars <= 0 or offset <= 0:
        return child_text
    return parent_text[max(0, offset - prefix_chars):offset] + child_text


def _chunk_one_document(job):
    """单文档分块（串行/并行共用**同一份实现**）：命中缓存即返回缓存块，缺失才分块并
    **自己写自己那份缓存**（各自写各自的文件，主进程只汇总）。

    返回 (文档下标, 块列表或 None, 是否命中缓存, 错误串或 None, 日志行列表)。
    """
    global log
    i, filepath, source_name, sha, fingerprint, total = job
    messages: list = []
    prev_log = log
    log = _chunk_capture_log
    _CHUNK_WORKER["messages"] = messages
    try:
        cached = _load_doc_chunks(source_name, sha, fingerprint)
        if cached is not None:
            messages.append(f"[{i + 1}/{total}] 复用未变文档: {source_name}（{len(cached)} 块）")
            return i, cached, True, None, messages
        messages.append(f"[{i + 1}/{total}] 处理: {source_name} ...")
        text = read_document_text(filepath)
        pairs = []
        for child_text, parent_text in _hierarchical_split(text, _chunk_worker_tokenizer()):
            pairs.append((child_text, parent_text))
        kept = [(c, p) for c, p in pairs if c.strip()]
        dropped = len(pairs) - len(kept)
        if dropped:
            messages.append(f"    ⚠️  丢弃 {dropped} 个纯空白块（不含任何文字）")
        if not kept:
            # 空文档（0 字节/纯空白）是**合法边界**，不是本轮失败：按 0 块正常结算并留痕。
            # 旧写法在此 raise -> failures 短路 -> 整轮拒绝发布产物：一篇空文件就能让
            # 其余文档的增改全都不入库，且 process 永远退出 1（卡死式静默）。
            messages.append(f"    ⚠️  文档 {source_name} 分块后无有效内容（0 块）：按空文档结算，不影响其余文档")
            _save_doc_chunks(source_name, sha, fingerprint, [])
            return i, [], False, None, messages
        # pairs 是整篇的 (child, parent) 文本对，kept 是它的子集 —— 两者并存就是
        # 这篇文档的文本在峰值里翻倍。kept 起不再需要 pairs。
        del pairs
        parent_ids: dict = {}
        for _, parent_text in kept:
            if parent_text not in parent_ids:
                parent_ids[parent_text] = f"{source_name}_p{len(parent_ids)}"
        doc_chunks = []
        # 前缀定位游标按父块单调前移：overlap 让下一块起点落在上一块内部，所以游标只
        # 前进到"上一块起点 + 1"，不能跳到上一块末尾（否则会漏掉重叠区起点）。
        parent_cursor: dict = {}
        for chunk_idx, (child_text, parent_text) in enumerate(kept):
            start = parent_cursor.get(parent_text, 0)
            offset = parent_text.find(child_text, start)
            if offset < 0:
                # 子块恒为父块子串（trim=False）；万一定位失败退回首次出现 —— 前缀可能
                # 偏一点，但绝不因此丢块/报错（缓存是增收益位，分块是正确性底座）。
                offset = parent_text.find(child_text)
            if offset >= 0:
                parent_cursor[parent_text] = offset + 1
            chunk_dict = { "child_text": child_text, "parent_text": parent_text, "chunk_index": chunk_idx, "total_chunks": len(kept), "parent_id": parent_ids[parent_text], "parent_chunk_count": 0, "contextual_text": _contextual_text(child_text, parent_text, offset, CONTEXTUAL_PREFIX_CHARS), "id": f"{source_name}_{chunk_idx}", }
            chunk_dict[SOURCE_FIELD] = source_name
            doc_chunks.append(chunk_dict)
        _save_doc_chunks(source_name, sha, fingerprint, doc_chunks)
        return i, doc_chunks, False, None, messages
    except Exception as exc:
        # 逐文档兜底：单篇坏数据/异常不再拖垮整个 process（与串行逐句一致）
        return i, None, False, f"{type(exc).__name__}: {exc}", messages
    finally:
        _CHUNK_WORKER["messages"] = None
        log = prev_log


# ── 分块产物库（sqlite3 文档单表）的唯一读写口：全部读方/写方只走这几个函数 ──
def _chunks_db_open():
    """打开产物库并确保 schema：WAL + busy_timeout（幂等建表，读侧同样可用）。"""
    conn = sqlite3.connect(CHUNKS_DB, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("CREATE TABLE IF NOT EXISTS docs(store TEXT NOT NULL, key TEXT NOT NULL, data TEXT NOT NULL)")
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS uq_docs_store_key ON docs(store, key)")
    return conn


def chunks_db_read():
    """读全量分块产物 → (meta 或 None, [记录…])。rowid 序 = 写入时的数组序。"""
    conn = _chunks_db_open()
    try:
        row = conn.execute("SELECT data FROM docs WHERE store=? AND key=?", (STORE_META, "current")).fetchone()
        meta = json.loads(row[0]) if row else None
        chunks = [json.loads(r[0]) for r in conn.execute(
            "SELECT data FROM docs WHERE store=? ORDER BY rowid", (STORE_CHUNKS,))]
        return meta, chunks
    finally:
        conn.close()


def chunks_meta_db_read():
    """轻量读：库里 meta 单文档（快路径/新鲜度共享），无 meta 文档返回 None。"""
    conn = _chunks_db_open()
    try:
        row = conn.execute("SELECT data FROM docs WHERE store=? AND key=?", (STORE_META, "current")).fetchone()
        return json.loads(row[0]) if row else None
    finally:
        conn.close()


def chunks_meta_read():
    """读分块 meta：产物库优先，库不存在/无 meta 时回退到同代 JSON 派生副本。

    容器按设计不带 `chunks.db`（~90MB，仅本地 process/graph-build 需要；Dockerfile
    不 COPY、.dockerignore 排除），但 `artifacts/chunks.meta.json` 随镜像发布。
    Graph 打开与运行期新鲜度判断在容器里只能读这份 JSON —— 旧实现只读库，缺库即
    “缺少分块指纹，Graph 必选，拒绝加载”，生产构建/启动必挂（2026-11-27 远程
    BuildFailed 实证）。JSON 是 `chunks_db_write` 单事务提交后的原子派生副本，
    字段与库内 meta 同源；库存在且可读时仍以库为准，不让派生副本反客为主。
    """
    if os.path.exists(CHUNKS_DB):
        try:
            meta = chunks_meta_db_read()
        except Exception as exc:  # noqa: BLE001 - 库损坏/被锁必须回退 JSON，不能拖垮 Graph
            log(f"⚠️  读取 {CHUNKS_DB} 失败，回退 {CHUNKS_META_JSON}: {type(exc).__name__}: {exc}")
            meta = None
        if meta is not None:
            return meta
    try:
        with open(CHUNKS_META_JSON, encoding="utf-8") as f:
            meta = json.load(f)
        return meta if isinstance(meta, dict) else None
    except (OSError, ValueError):
        return None


def chunks_db_write(meta, chunks):
    """单事务发布整份产物（chunks + meta 同一 COMMIT）：中途被杀/掉电 = 回滚上一完整
    提交，无撕裂窗口。成功后立即导出 chunks.meta.json 派生兼容副本（发布链消费）。"""
    conn = _chunks_db_open()
    try:
        with conn:
            conn.execute("DELETE FROM docs WHERE store=? OR store=?", (STORE_CHUNKS, STORE_META))
            conn.execute("INSERT INTO docs VALUES(?,?,?)",
                         (STORE_META, "current", json.dumps(meta, ensure_ascii=False)))
            conn.executemany("INSERT INTO docs VALUES(?,?,?)",
                             ((STORE_CHUNKS, c["id"], json.dumps(c, ensure_ascii=False)) for c in chunks))
    finally:
        conn.close()
    _write_json_atomic(CHUNKS_META_JSON, meta, indent=2)


def _manifest_db_write(manifest):
    """发布清单主拷贝进产物库（store=manifest，单事务 upsert），随后立即导出
    INDEX_MANIFEST_JSON 兼容副本——发布链（Dockerfile/ms_release/verify-build）照旧
    消费那份文件，路径与字节契约不变。"""
    conn = _chunks_db_open()
    try:
        with conn:
            conn.execute("INSERT INTO docs VALUES(?,?,?) ON CONFLICT(store, key) DO UPDATE SET data=excluded.data",
                         (STORE_MANIFEST, "current", json.dumps(manifest, ensure_ascii=False)))
    finally:
        conn.close()
    _write_json_atomic(INDEX_MANIFEST_JSON, manifest, indent=2)


def _chunks_fast_path_meta(paths, name_of, sources_now, fingerprint):
    """process 快路径判据：指纹未变、产物在、每篇文档缓存都在 → 连读产物库都省掉。

    只读库里 meta 单文档 + stat 每个文档缓存（不解析全量产物）；判据与全量路径共用
    同一套指纹（meta.fingerprint 已含 config + 源 sha），缓存内容损坏由下一次真实重算兜底。
    """
    if not os.path.exists(CHUNKS_DB):
        return None
    try:
        meta = chunks_meta_db_read()
        if meta is None:
            return None
        if meta.get("meta_version") != CHUNKS_META_VERSION:
            return None
        if meta.get("fingerprint") != fingerprint or meta.get("sources") != sources_now:
            return None
        for p in paths:
            cache_path = _doc_cache_path(name_of[p])
            if not os.path.exists(cache_path) or os.path.getsize(cache_path) < 64:
                return None
        return meta
    except Exception:
        return None


def build_chunks():
    # 清理孤儿 tmp（两处来源：旧版 tmp+rename 协议的历史残留、派生导出被中断的 .tmp）：
    # 进到这里说明本轮没有别的 writer 在跑（process 单进程串行），直接清掉。
    for _stale_tmp in (CHUNKS_JSON + ".tmp", CHUNKS_META_JSON + ".tmp"):
        try:
            os.remove(_stale_tmp)
        except OSError:
            pass
    # tokenizer 不在这里预加载：分块 worker（串行路径也用同一个函数）按需在自己的进程里
    # 加载一次；全部命中缓存时一个 token 都不用分（旧写法无条件加载，warm 路径白花几秒）。
    t_start = time.time()
    paths = _document_paths()
    config_fp, config_snapshot = _chunking_config_fingerprint()
    sources_now = _sources_fingerprint(paths)
    # ★ 存盘指纹 = 配置指纹 + 源文本 sha（见 _chunking_fingerprint）。旧写法只把配置算进
    #   fingerprint，源文件 sha 单独躺在 meta['sources'] 里：改了语料只跑 process 不跑 index
    #   时，索引 payload 里的 chunk_fingerprint 与"当前"仍然相等，serve 侧闸门恒等放行
    #   → 用户静默拿到旧知识库（只有 stages 能发现）。
    fingerprint = _chunking_fingerprint(sources_now, config_fp)
    name_of = _document_names(paths)
    names_now = set(name_of.values())
    if paths:
        log(f"找到 {len(paths)} 个文档: {', '.join(os.path.basename(p) for p in paths)}")
    else:
        # 目录存在、通配符一个都没命中 = 语料被清空（合法边界，见 _document_paths）：
        # 按 0 文档结算，产物库 chunks 写入 0 条 + meta 空 sources，知识库才有"清空"这条路。
        log(f"⚠️  {DATA_DIR} 中没有匹配 {DOC_GLOB!r} 的文档：按空语料结算（产物库写成 0 条）")
    all_chunks = []
    reused = 0
    failures: list = []
    total = len(paths)
    workers = min(total, offline_workers()) if total else 1
    # 2026-11-01 快路径：指纹与文档缓存全部命中时，旧路径仍要逐篇 json.load 60MB 再重写
    # 61MB（实测 0.9s 里 ~83% 都是这两件事）。这里只 stat 缓存文件就收工。
    fast_meta = _chunks_fast_path_meta(paths, name_of, sources_now, fingerprint) if total else None
    if fast_meta is not None:
        _gc_doc_chunks(names_now)
        _wall_s = time.time() - t_start
        log(f"process 快路径: 指纹未变、{total}/{total} 篇文档缓存齐全 → 跳过重算与产物重写")
        log(f"process 墙钟: {_wall_s:.1f}s（复用 {total}/{total} 篇，并行 {workers} 路；{hw_report()}）")
        record_build_stats({
            "stage": "process",
            "wall_s": round(_wall_s, 3),
            "docs": total,
            "chunks": fast_meta.get("total_chunks"),
            "parents": fast_meta.get("total_parents"),
            "reused": total,
            "workers": workers,
            "chunks_per_s": None,
            "fingerprint": fingerprint,
        })
        return 0
    # 逐文档兜底语义不变：单篇坏数据/异常只跳过自己，末尾因 failures 短路返回、不覆盖
    # 产物库 —— 分块产物一旦入库，索引就会静默少文档。
    # per-doc 缓存判据用「分块配置指纹 + 本文档 sha」，**不是**语料级全局 fingerprint：
    # 全局值把全部文档的 sha 并在一起（_chunking_fingerprint），任何一篇增/删/改都会
    # 让所有未变文档的缓存判据失配 → 名义上的"增量"在每次语料变化时都退化为全库重算
    # （997 篇全部过 tokenizer 重分块），per-doc sha 比对同时沦为死代码。config_fp 只
    # 描述"切分规则/组件版本变过没有"，与文档集无关；索引 payload 的 chunk_fingerprint
    # 仍用全局值（防止改语料不重跑 index 的旧指纹误导检索，两处用途分开）。
    # 升级后旧 doc-cache 里存的是全局指纹 → 首轮全 miss 一次性重算，之后永久增量命中。
    jobs = [
        (i, filepath, name_of[filepath], sources_now[os.path.relpath(filepath, DATA_DIR)], config_fp, total)
        for i, filepath in enumerate(paths)
    ]
    # LPT 调度：大文档先发（处理时间与字节数相关性 0.98），减少 8 路池的尾部拖尾；
    # 结果仍按 done[idx] 原下标归位，产物顺序与串行逐字节一致。
    _doc_sizes: dict = {}
    for _p in paths:
        try:
            _doc_sizes[_p] = os.path.getsize(_p)
        except OSError:
            _doc_sizes[_p] = 0
    dispatch = sorted(jobs, key=lambda j: (-_doc_sizes.get(j[1], 0), j[0]))
    log(f"分块并行度: {workers} 路（{hw_report()}）；按文档分发、按原顺序收集，产物与串行逐字节一致")
    done: list = [None] * total
    cursor = 0

    def _absorb_ready():
        """把已完成的**前缀**按原顺序并入产物：日志顺序、all_chunks 顺序都与串行完全一致
        （并行只改变"谁先算完"，不改变"按什么顺序汇总"）。"""
        nonlocal cursor, reused
        while cursor < total and done[cursor] is not None:
            idx, chunks, was_reused, err, messages = done[cursor]
            for line in messages:
                log(line)
            source_name = jobs[idx][2]
            if err is not None:
                log(f"[{idx + 1}/{total}] ❌ {source_name} 分块失败，继续下一篇: {err}")
                failures.append((source_name, err))
            else:
                all_chunks.extend(chunks)
                if was_reused:
                    reused += 1
            done[cursor] = None  # 已汇总：立刻放掉这条结果（块本身已并入 all_chunks）
            cursor += 1

    if workers > 1:
        from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
        try:
            pool = ProcessPoolExecutor(max_workers=workers)
        except Exception as exc:
            log(f"    ⚠️  无法创建分块进程池（{type(exc).__name__}: {exc}），回退串行分块")
            workers = 1
    if workers > 1:
        # 窗口化提交（在飞 ≤ 2×并行度）：结果不必全量驻留，Ctrl-C 也只需等在飞的那几篇，
        # 不会把 997 篇一次性提交后再空等收尾。
        with pool:
            pending: dict = {}
            next_job = 0
            while next_job < total or pending:
                while next_job < total and len(pending) < workers * 2:
                    job = dispatch[next_job]
                    next_job += 1
                    pending[pool.submit(_chunk_one_document, job)] = job[0]
                finished, _ = wait(list(pending), return_when=FIRST_COMPLETED)
                for fut in finished:
                    idx = pending.pop(fut)
                    try:
                        done[idx] = fut.result()
                    except Exception as exc:
                        # worker 崩溃/结果不可 pickle：按单篇失败结算，其余文档照算
                        done[idx] = (idx, None, False, f"{type(exc).__name__}: {exc}", [])
                    _absorb_ready()
    else:
        for job in jobs:
            done[job[0]] = _chunk_one_document(job)
            _absorb_ready()
    _gc_doc_chunks(names_now)
    if reused:
        log(f"增量：复用 {reused}/{len(paths)} 个未变文档，只重算了 {len(paths) - reused} 个")
    if failures:
        log("")
        log(f"❌ {len(failures)}/{len(paths)} 个文档分块失败（其余已处理）:")
        for fail_name, fail_err in failures:
            log(f"   - {fail_name}: {fail_err}")
        log("分块产物库保持上一版（残缺产物不入库），失败文档未写缓存；修复后重跑 process 即可增量续算。")
        log(f"process 墙钟: {time.time() - t_start:.1f}s（复用 {reused}/{total}，失败 {len(failures)}；未写产物）")
        return 1
    if all_chunks and set(all_chunks[0]) != _RECORD_FIELDS:
        raise RuntimeError(f"分块记录字段与 _PAYLOAD_SPEC 不一致：多 {sorted(set(all_chunks[0]) - _RECORD_FIELDS)}、少 {sorted(_RECORD_FIELDS - set(all_chunks[0]))}，必须同步")
    parent_counts = Counter(c["parent_id"] for c in all_chunks)
    for c in all_chunks:
        c["parent_chunk_count"] = parent_counts[c["parent_id"]]
    os.makedirs(_ARTIFACTS_DIR, exist_ok=True)
    # 单事务发布（sqlite 文档库）：chunks + meta 同一 COMMIT，COMMIT 前进程被杀/掉电
    # = 回滚到上一完整提交——"新 chunks + 旧 meta"混搭窗口整类消失，无需两份 tmp。
    # 成功后派生 chunks.meta.json 兼容副本（镜像打包/verify-build 产物同代核对消费，
    # 路径字节契约不变）。
    meta = { "meta_version": CHUNKS_META_VERSION, "fingerprint": fingerprint, "chunking_config": config_snapshot, "sources": sources_now, "total_chunks": len(all_chunks), "total_parents": len(parent_counts), "reused_documents": reused, "build_time": datetime.datetime.now().isoformat(timespec="seconds"), }
    chunks_db_write(meta, all_chunks)
    log("分块统计:")
    for b, cnt in sorted(Counter(_source_of(c) or "?" for c in all_chunks).items()):
        log(f"  {b}: {cnt} 条")
    log(f"  总计: {len(all_chunks)} 条，父块 {len(parent_counts)} 个")
    log(f"已发布: {CHUNKS_DB}（chunks {len(all_chunks)} 条 + meta 单文档，单事务提交）")
    log(f"派生元信息: {CHUNKS_META_JSON}（指纹 {fingerprint}）")
    _wall_s = time.time() - t_start
    # 缓存命中 / 耗时可视化：一眼看出"这轮到底做了多少活、花了多久、卡在哪一段"。
    log(
        f"process 墙钟: {_wall_s:.1f}s"
        f"（复用 {reused}/{total} 篇，重算 {total - reused} 篇，并行 {workers} 路；{hw_report()}）"
    )
    record_build_stats({
        "stage": "process",
        "wall_s": round(_wall_s, 3),
        "docs": total,
        "chunks": len(all_chunks),
        "parents": len(parent_counts),
        "reused": reused,
        "workers": workers,
        "chunks_per_s": round(len(all_chunks) / _wall_s, 1) if _wall_s > 0 else None,
        "fingerprint": fingerprint,
    })
    return 0


def verify_chunks_freshness():
    if not os.path.exists(CHUNKS_DB):
        raise FileNotFoundError(f"找不到 {CHUNKS_DB}，请先运行: python chatbot.py process")
    meta = chunks_meta_db_read()
    if meta is None:
        raise FileNotFoundError(f"{CHUNKS_DB} 里没有 meta 文档，请重跑: python chatbot.py process")
    if meta.get("meta_version") != CHUNKS_META_VERSION:
        raise RuntimeError(f"{CHUNKS_DB} 的 meta_version={meta.get('meta_version')}，当前代码是 {CHUNKS_META_VERSION}，请重跑 process")
    config_fp, config_snapshot = _chunking_config_fingerprint()
    paths = _document_paths()
    sources_now = _sources_fingerprint(paths)
    # 与 build_chunks **同一个函数**算存盘指纹：配置 + 源文本一起进哈希，两侧不可能分叉。
    fingerprint = _chunking_fingerprint(sources_now, config_fp)
    old_sources = meta.get("sources") if "sources" in meta else meta.get("books")
    if meta.get("fingerprint") != fingerprint:
        if old_sources != sources_now:
            changed = sorted( set(old_sources or {}) ^ set(sources_now) ) or [
                k for k in sources_now if (old_sources or {}).get(k) != sources_now[k]
            ]
            raise RuntimeError(f"{DATA_DIR}/ 中匹配 {DOC_GLOB!r} 的文档在分块之后发生了变化: {changed}，请重跑 process")
        diff = { k: (meta.get("chunking_config", {}).get(k), v) for k, v in config_snapshot.items() if meta.get("chunking_config", {}).get(k) != v }
        raise RuntimeError(f"分块产物的切分指纹 {meta.get('fingerprint')} 与当前 {fingerprint} 不一致，配置差异（旧→新）: {diff}，请重跑 process")
    return meta


# ── 词表：别名归一与停用词 ──
ALIASES_ENABLED = env_bool("RAG_ALIASES", True)
STOPWORDS_ENABLED = env_bool("RAG_STOPWORDS", True)
ALIASES_FILE = os.getenv("RAG_ALIASES_FILE") or os.path.join(LEXICON_DIR, "aliases.txt")
STOPWORDS_FILE = os.getenv("RAG_STOPWORDS_FILE") or os.path.join(LEXICON_DIR, "stopwords.txt")
if not os.path.exists(STOPWORDS_FILE):
    _legacy_stopwords = os.path.join(LEXICON_DIR, "stopwords_classical.txt")
    if os.path.exists(_legacy_stopwords):
        log("⚠️  %s 不存在，回退使用旧文件名 stopwords_classical.txt"
            % STOPWORDS_FILE)
        STOPWORDS_FILE = _legacy_stopwords
def load_lexicon():
    """词表（别名归一 + 停用词）单例：懒加载 + 双检锁 + 无锁快路径。

    快路径（2026-10-30，与 _get_gen_tokenizer 同款）：CPython 属性读原子、词表元组一经
    构造即不可变（成员此后纯读），查询热路径（每轮别名归一都过这里）不再取锁。锁只保护
    "首次构造"；最坏情形是并发首调双重构造——同内容各建一份，落败份被丢弃，等价无害。
    """
    state = _state_ref()
    lex = state.lexicon
    if lex is not None:
        return lex
    with state.lexicon_lock:
        if state.lexicon is not None:
            return state.lexicon
        alias_map, stopwords = {}, set()
        if ALIASES_ENABLED:
            alias_map = _read_aliases(ALIASES_FILE)
        if STOPWORDS_ENABLED:
            stopwords = _read_stopwords(STOPWORDS_FILE)
        if alias_map:
            surfaces = sorted(alias_map, key=len, reverse=True)
            from ahocorasick import Automaton
            alias_re = Automaton()
            for _surface in sorted(set(surfaces)):
                alias_re.add_word(_surface, _surface)
            alias_re.make_automaton()
        else:
            alias_re = None
        state.lexicon = (alias_map, alias_re, stopwords)
        return state.lexicon


def _alias_owner_conflicts(groups):
    """词面归属的**跨组歧义**清单：[(词面, [规范名…]), …]。

    parse_aliases 的报问题与运行时加载（_read_aliases 的 fail-closed 执法）共用这一份
    分类——单一判据来源，防"校验器与运行时对冲突的定义分叉"（一贯失效原型：判据与
    实现不同源）。只把"同一词面同时归属多个规范名"算冲突：这种情况下 first-wins 托底
    会按**文件序**静默定归属，运行结果取决于表内行序。同规范名拆多组不算冲突：两组的
    全部词面都归一到同一名，映射结果与合并后逐字一致，只属数据卫生（保持告警）。
    """
    owner_of: defaultdict = defaultdict(set)
    for g in groups:
        for s in [g["canonical"]] + g["aliases"]:
            owner_of[s].add(g["canonical"])
    return [(s, sorted(c)) for s, c in owner_of.items() if len(c) > 1]


def parse_aliases(path):
    groups, problems = [], []
    if not os.path.exists(path):
        problems.append("文件不存在：%s" % path)
        return groups, problems
    try:
        with open(path, encoding="utf-8") as fh:
            file_lines = fh.readlines()
    except UnicodeDecodeError as exc:
        # 文件存在但不是合法 UTF-8（GBK/坏字节导出表）：与"文件缺失"同属"词表不可用"——
        # 按空词表降级 + 告警（别名归一跳过），绝不能把解码异常沿途上抛让首查询/预热
        # 直接崩。校验器（lexicon 命令）的 problems 输出会显示根因；这里以 problems
        # 而非 raise 传达，与 _load_doc_chunks 的"坏档→告警→按重算降级"同一口径。
        problems.append(f"文件不是合法 UTF-8，词表按不可用继续（请以 UTF-8 重存）: {path}（{type(exc).__name__}: {exc}）")
        return groups, problems
    for lineno, raw in enumerate(file_lines, 1):
            body = raw.split("#", 1)[0]
            if not body.strip():
                continue
            if raw.rstrip("\r\n").endswith("\t"):
                problems.append("第 %d 行：行尾有多余 TAB（空字段）" % lineno)
            fields = body.rstrip("\r\n").split("\t")
            fields = [f.strip() for f in fields]
            if any(f == "" for f in fields):
                problems.append("第 %d 行：存在空字段 %r" % (lineno, fields))
                fields = [f for f in fields if f]
            if len(fields) < 2:
                problems.append( "第 %d 行：只有规范名没有别名 %r（不产生任何归一收益）" % (lineno, fields) )
                continue
            canonical, aliases = fields[0], fields[1:]
            if len(set(aliases)) != len(aliases):
                dup = [a for a, n in Counter(aliases).items() if n > 1]
                problems.append("第 %d 行：组内别名重复 %s" % (lineno, dup))
            if canonical in aliases:
                problems.append("第 %d 行：规范名 %s 又出现在别名里" % (lineno, canonical))
            groups.append( {"canonical": canonical, "aliases": aliases, "line": lineno, "note": raw.split("#", 1)[1].strip() if "#" in raw else ""} )
    canon_seen = defaultdict(list)
    surface_owner = defaultdict(list)
    for g in groups:
        canon_seen[g["canonical"]].append(g["line"])
        for s in [g["canonical"]] + g["aliases"]:
            surface_owner[s].append(g["canonical"])
    for canon, lns in canon_seen.items():
        if len(lns) > 1:
            problems.append("规范名 %s 出现在多个组（行 %s）" % (canon, lns))
    # 冲突分类单一来源（消息文本逐字保留——自检输出有用户与文档对照；分类判据与运行时
    # 执法 _read_aliases 共用 _alias_owner_conflicts，防两边对"冲突"的定义分叉）。
    for surface, uniq in _alias_owner_conflicts(groups):
        problems.append( "词面 %s 同时归属多个规范名 %s —— 归一目标冲突" % (surface, uniq) )
    for surface, owners in surface_owner.items():
        if len(owners) > 1 and len(set(owners)) == 1:
            problems.append("词面 %s 在同一组内重复出现" % surface)
    return groups, problems


def parse_stopwords(path):
    words: list = []
    problems: list = []
    if not os.path.exists(path):
        problems.append("文件不存在：%s" % path)
        return words, problems
    try:
        with open(path, encoding="utf-8") as fh:
            file_lines = fh.readlines()
    except UnicodeDecodeError as exc:
        # 同 parse_aliases：坏编码词表按"不可用"降级 + 告警，不上抛。
        problems.append(f"文件不是合法 UTF-8，词表按不可用继续（请以 UTF-8 重存）: {path}（{type(exc).__name__}: {exc}）")
        return words, problems
    for lineno, raw in enumerate(file_lines, 1):
            word = raw.split("#", 1)[0].strip()
            if not word:
                continue
            if any(ch.isspace() for ch in word):
                problems.append("第 %d 行：一个词里出现空白字符 %r" % (lineno, word))
            words.append((word, lineno))
    seen = Counter(w for w, _ in words)
    for w, n in seen.items():
        if n > 1:
            problems.append("停用词重复：%s（%d 次）" % (w, n))
    return words, problems


def _read_aliases(path):
    """运行时词表加载：委托 parse_aliases，与校验器同一套格式。

    失败按语义分两档（对齐指纹闸门"对不上就不许检索"的哲学）：
      · 资源类——文件缺失 / 非 UTF-8 / 解析不出组：**显式降级**，空词表 + ⚠️ 归一跳过、
        服务继续（可用性档，与 _load_doc_chunks "坏档→告警→按重算降级"同一口径；
        内容面上的对齐仍由词表指纹闸门兜住——字节一变 lexicon_id 就变、拦检索）；
      · 逻辑类——跨组词面归属冲突：**fail-closed raise**（2026-10-29 起，原 first-wins
        托底 = 运行结果随表内文件序静默二选一，词面归属静默偏移）。这在加载时就能确定性
        判出，不拦就是"能跑但用错表"。执法放在本函数这个所有入口共用的咽喉（查询 /
        入库 sparse / 评估都要过 normalize_aliases → load_lexicon），不是只闸 serve 启动。
    """
    groups, problems = parse_aliases(path)
    fatal = _alias_owner_conflicts(groups)
    if fatal:
        for problem in problems:
            log(f"⚠️  别名表 {problem}")
        raise RuntimeError(
            "别名表存在归一目标冲突（词面归属歧义）: %s —— %s。"
            "放行会按文件序静默定归属（词面归属偏移）；删掉冲突词面或把组拆并后重试，"
            "完整自检: python chatbot.py lexicon"
            % (path, "; ".join("词面 %s 同时归属 %s" % (s, c) for s, c in fatal))
        )
    for problem in problems:
        log(f"⚠️  别名表 {problem}")
    mapping: dict = {}
    for group in groups:
        for surface in [group["canonical"]] + group["aliases"]:
            mapping.setdefault(surface, group["canonical"])
    if not mapping:
        log(f"⚠️  别名表缺失/为空/无法解析，跳过别名归一: {path}")
        return {}
    log(f"别名表加载完成: {len(mapping)} 个词面 → {len(set(mapping.values()))} 个规范名")
    return mapping


def _read_stopwords(path):
    """运行时停用词加载：委托 parse_stopwords，同 _read_aliases。"""
    entries, problems = parse_stopwords(path)
    for problem in problems:
        log(f"⚠️  停用词表 {problem}")
    words = {word for word, _lineno in entries}
    if not words:
        log(f"⚠️  停用词表缺失或为空，跳过停用词过滤: {path}")
        return set()
    log(f"停用词表加载完成: {len(words)} 个词")
    return words


def _distinct_lexicon_ids(client, collection, page_size=1000):
    """滚动全量收集集合里出现过的 lexicon_id（只带这一个 payload 键），返回
    [(指纹, 点数), ...]，集合为空返回 []；点数用于混合态时把残留规模打出来。

    必须全量而非抽首点：sparse 逐页原地更新，中断/跳页留下"已更新前缀 +
    旧指纹后缀"，而 scroll 首点恒属已更新前缀 —— 抽 1 个点必过，旧稀疏向量就
    静默参与融合（判据恒真的抽样形态）。单次进程只取这一个键，23 页滚动开销可忽略。
    """
    seen: dict = {}
    offset = None
    while True:
        pts, offset = client.scroll(
            collection_name=collection, limit=page_size, offset=offset,
            with_payload=[LEXICON_ID_FIELD], with_vectors=False,
        )
        for p in pts:
            lid = (p.payload or {}).get(LEXICON_ID_FIELD)
            seen[lid] = seen.get(lid, 0) + 1
        if offset is None:
            break
    return sorted(seen.items(), key=lambda kv: str(kv[0]))


def qdrant_server_version(client=None):
    """Qdrant 服务端版本；取不到就**抛错**（不让调用方拿到一个可能恒等的常量）。

    真正的稀疏编码器在服务端：BM25 的分词器、停用词表、IDF 都由它实现。升级 Qdrant
    就可能换词空间，而词表指纹是稀疏侧唯一的 fail-closed 判据 —— 版本不进指纹时，
    升级后 stages 照报 C 阶段新鲜，稀疏向量静默错配（失效原型：静默）。
    """
    created = client is None
    if created:
        from qdrant_client import QdrantClient
        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, api_key=QDRANT_API_KEY, timeout=QDRANT_TIMEOUT)
    try:
        info = client.info()
    finally:
        if created:
            try:
                client.close()
            except Exception:
                pass
    version = getattr(info, "version", None)
    if not version:
        raise RuntimeError(
            "无法从 Qdrant 读取服务端版本（info().version 为空）：稀疏编码器在服务端，"
            "版本未知则词表指纹无从判断（Qdrant 不可达时请先把它起起来）"
        )
    return str(version)


def _lexicon_fingerprint_parts(server_version):
    """词表指纹的**输入清单**（单点定义）：离线可算的部分 + 调用方给的 Qdrant 服务端版本。

    拆出这个构造器的唯一理由：verify-build 要在**不连 Qdrant** 的构建期重算出**同一个**
    指纹（服务端版本由 index_manifest 记录、作为参数传入；其余输入——别名表内容/路径、
    BM25 选项、6 个源码单元——本地全部可读）。两侧调的是同一个构造器，不是第二套算法；
    顺序即哈希序，改顺序/改内容都会改变所有既有索引的指纹（必须重跑 index/sparse）。
    失效原型：构建期用"另一套近似算法"判同源，两套算法迟早分叉，闸门看起来在跑却恒真。
    """
    parts = []
    try:
        with open(ALIASES_FILE, "rb") as f:
            parts.append(hashlib.sha256(f.read()).hexdigest())
    except OSError:
        parts.append("missing")
    # 显式加入解析后的运行时配置值，防止环境变量变更但文件内容相同时指纹不变
    parts.append(f"ALIASES_FILE={ALIASES_FILE}")
    parts.append(f"aliases={int(ALIASES_ENABLED)},stopwords={int(STOPWORDS_ENABLED)}")
    # 分词/停用词已交给 Qdrant（bm25_options 的 tokenizer 与 stopwords 就是词空间的定义），
    # 故不再有 jieba 版本项与标点集项；选项本身仍必须进指纹（改 tokenizer 就是改词空间）。
    parts.append("bm25=" + json.dumps(bm25_options(), sort_keys=True))
    # Qdrant 服务端版本：稀疏编码器在服务端，升级它就可能换词空间（见 qdrant_server_version）。
    parts.append("qdrant_server=" + str(server_version))
    # BM25 模型名与解析/归一链路源码同样决定稀疏词空间：漏掉会让换编码后指纹不变、
    # stages 误报 C 新鲜，稀疏索引静默错配。
    parts.append("bm25_model=" + BM25_MODEL_NAME)
    import inspect
    # parse_stopwords/_read_stopwords 不在列表里：它们的产物只进 lexicon 自检，
    # 不影响稀疏词空间（同"与实现同源"的理由）。
    for name in ("parse_aliases", "_read_aliases", "load_lexicon", "normalize_aliases", "sparse_text", "sparse_encode"):
        fn = globals().get(name)
        try:
            parts.append(f"{name}:" + inspect.getsource(fn))  # type: ignore[arg-type]
        except (OSError, TypeError):
            parts.append(f"{name}:<unavailable>")
    return parts


def lexicon_fingerprint(client=None):
    """词表与稀疏编码器指纹；任一变 → 只需 sparse，不牵连稠密与分块。

    ★ 只哈希**真正参与运行期归一**的文件（ALIASES_FILE，load_lexicon 会读它）。
      lexicon/stopwords.txt 运行期从不被使用 —— 停用词走 Qdrant 内置 chinese 表
      （见 bm25_options），RAG_STOPWORDS_FILE 只服务于 python chatbot.py lexicon 自检。
      旧写法无条件把它哈希进指纹：改这个文件检索行为一点不变，却会让闸门报"词表与索引
      不一致"、拦住全部检索并强制跑一次 sparse（失效原型：判据与实现不同源）。
      若将来把该文件真正下发到 bm25_options()["stopwords"]，必须把它（的内容）重新纳入
      指纹，否则改停用词不动指纹 = 稀疏词空间静默错配。
    """
    blob = "|".join(_lexicon_fingerprint_parts(qdrant_server_version(client)))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _lexicon_fingerprint_offline(server_version):
    """不连 Qdrant 重算词表指纹（verify-build 专用）：与 lexicon_fingerprint 共用同一份
    parts 构造器（_lexicon_fingerprint_parts），只把服务端版本换成 index_manifest 记录值。
    "离线"是指进程不建 QdrantClient —— 指纹本身仍逐字等同运行期值，才算真闸门。"""
    blob = "|".join(_lexicon_fingerprint_parts(server_version))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def normalize_aliases(text):
    """别名归一：Aho-Corasick **最长优先、从左到右不重叠**（与旧正则交替换逐字等价）。

    2026-10-14 组件化：匹配引擎换成 pyahocorasick（C 实现）。等价性由 lexicon 自检的
    「与线上实现对拍」守着 —— 那条判据拿参照实现与这里逐字比对，不一致就报错。
    """
    if not text:
        return text
    alias_map, automaton, _ = load_lexicon()
    if automaton is None:
        return text
    best = {}
    for end, surface in automaton.iter(text):
        start = end - len(surface) + 1
        cur = best.get(start)
        if cur is None or len(surface) > len(cur):
            best[start] = surface
    if not best:
        return text
    out, i, n = [], 0, len(text)
    while i < n:
        surface = best.get(i)
        if surface is not None:
            out.append(alias_map[surface])
            i += len(surface)
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def sparse_text(text):
    """稀疏通道的文本准备：**只做领域别名归一**，分词与停用词都交给 Qdrant。

    改造前这里是 jieba 的 cut_for_search 分词 + 标点过滤 + 停用词过滤，并为此维护一把串行锁
    （jieba 分词非线程安全，并发会产出被截断的分词 → 稀疏 Document 变空 → Qdrant 才回 422，
    属"静默错配"）。现在切词在服务端（tokenizer=multilingual），Python 侧只剩"别名归一"
    这一件真领域知识，分词器与锁一并删除。
    """
    normalized = normalize_aliases(text or "")
    # 纯标点/空白：服务端切不出任何 term，空文档会让 BM25 静默失败 → 用哨兵占位
    return normalized if any(ch.isalnum() for ch in normalized) else _EMPTY_SPARSE_TEXT


_EMPTY_SPARSE_TEXT = "\u200b"  # sparse_text 判空时的哨兵（零宽空格）


def sparse_encode(text):
    from qdrant_client import models
    return models.Document(text=sparse_text(text), model=BM25_MODEL_NAME, options=bm25_options())


def sparse_terms_of(text):
    """稀疏通道**有没有可检索内容**（不再是"有哪些词"）。

    分词在服务端，Python 拿不到 term 列表，所以判据退一步：别名归一后还剩字母/数字就有
    内容，纯标点/纯空白就没有。调用方（hybrid_search）据此既不融合也不召回 —— 与改造前
    "分词为空即退化为纯稠密"是同一条判据口径，只是粒度从"逐词"变成"有没有"。
    返回列表是为了保持调用方的形状不变（判真值 + 记进 steps）。
    """
    prepared = sparse_text(text)
    return [] if prepared == _EMPTY_SPARSE_TEXT else [prepared]


def _index_text(rec):
    """**入库文本的唯一来源**：稠密向量、稀疏向量、稠密缓存键都取这一个字段。

    为什么必须是同一份：`contextual_text` 与 `child_text` 是两个字段（`_PAYLOAD_SPEC`
    各存一份），旧代码稠密取前者、稀疏取后者、stages 的缓存键又写成
    `contextual_text or child_text` 的兜底 —— 三份规则。两者今天只在 A2 前缀处不同
    （contextual_text = 父块内前文 + child_text），一旦再分叉，**同一个点的稠密与
    稀疏向量就描述了不同文本**，检索静默变差且无处可查。这里把规则收敛成一份，
    缺字段直接报错而不是悄悄换字段。
    """
    text = rec.get("contextual_text")
    if not isinstance(text, str):
        raise RuntimeError(
            f"分块记录缺 contextual_text（id={rec.get('id')!r}）——"
            "稠密/稀疏/缓存键都取它，请重跑 process"
        )
    return text


# （已删除）_embed_code_fingerprint/_EMBED_CODE_FINGERPRINT：npz 稠密缓存时代「改嵌入代码
# 作废缓存」的指纹机，随 2026-11-10 嵌入服务化退役（稠密向量存 Qdrant 集合本体，无缓存
# 文件可作废）；2026-11-17 复审确认零调用且其源码清单里的 _embed_batch 已被 ST 换芯删除
# ——globals().get 返 None 使 getsource 抛 TypeError 被 except 吞，属坏死静默死码。同型
# 指纹机现存两处活体（_chunking_code_fingerprint / _embed_http_code_key），见各自函数。


# 模型目录不可用时的哨兵：表示"**无从判断**"，而不是某个哈希值。它进切分指纹后必然与
# 任何真实产物都不相等（fail-closed），并由 _chunking_config_fingerprint 单独报"嵌入模型
# 目录缺失"，而不是报"重跑 process+index" —— 那条路正需要这个目录（归因不能指反）。
_MODEL_CONTENT_UNKNOWN = "unknown"
_MODEL_FULL_HASH_MAX = 4 * 1024 * 1024   # 小文件（config/tokenizer/池化头/词表）全量哈希
_MODEL_HEAD_BYTES = 4096
_MODEL_TAIL_BYTES = 65536


def _model_content_fingerprint():
    """嵌入模型目录内容指纹（相对路径 + 大小 + 内容特征）。

    原实现用 mtime_ns：容器启动时下载模型会更新 mtime，导致切分指纹漂移，
    进而触发「分块产物与索引不一致」闸门。改用内容特征，同一份模型内容不变即指纹不变，
    容器重建/重新下载不再漂移。

    · **跳过隐藏文件/目录**（HF 的下载记账目录、.part 暂存）：下载器元数据与模型内容
      无关，有无会让指纹凭空分叉。清单文件（config/tokenizer/权重）才是内容身份。
    · **目录不可用返回哨兵**（不存在/为空）：旧实现 except OSError 后对空列表求哈希，
      静默返回常量 e3b0c44298fc —— "模型目录没了"因此看起来像一个正常指纹，一路走到
      "请重跑 process+index"，而那条路正需要这个目录（失效原型：静默 + 归因错）。
    · **小文件全量、大文件头 + 尾**：旧实现只读每个文件前 4096 字节，同大小、4KB 之后
      的改动（换权重、截断、同尺寸不同版本）完全检测不到，指纹不变 → 稠密缓存与分块
      指纹被静默复用。
    """
    if not _model_dir_ready(EMBED_MODEL_PATH):
        return _MODEL_CONTENT_UNKNOWN
    parts = []
    for root, dirs, files in os.walk(EMBED_MODEL_PATH):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for fn in sorted(files):
            if fn.startswith("."):
                continue
            path = os.path.join(root, fn)
            rel = os.path.relpath(path, EMBED_MODEL_PATH)
            try:
                st = os.stat(path)
                h = hashlib.sha256()
                with open(path, "rb") as f:
                    if st.st_size <= _MODEL_FULL_HASH_MAX:
                        h.update(f.read())          # 小文件全量：一个字节都不放过
                    else:
                        h.update(f.read(_MODEL_HEAD_BYTES))
                        if st.st_size > _MODEL_TAIL_BYTES:
                            f.seek(st.st_size - _MODEL_TAIL_BYTES)
                            h.update(f.read(_MODEL_TAIL_BYTES))
                        # 长度也入哈希：头尾恰好相同、只有中段长度不同也能区分
                        h.update(str(st.st_size).encode("ascii"))
                parts.append(f"{rel}:{st.st_size}:{h.hexdigest()[:8]}")
            except OSError:
                parts.append(f"{rel}:missing")
    if not parts:
        return _MODEL_CONTENT_UNKNOWN
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:12]


def _expected_embed_dim():
    """嵌入维度的无模型读法：直接读模型目录的 config.json。

    build_index 的三条稠密供给路（收编/重算/空语料）与维度交叉校验共用这一份：
    同路径换了个不同维度的模型时，少了这道校验就会静默复用旧向量。加载路径仍以
    已加载模型的 config 为准；这里读不到就返回 None，由各分支自己 fail-closed 报错
    （config.json 都缺的模型目录本身已是异常）。
    """
    try:
        with open(os.path.join(EMBED_MODEL_PATH, "config.json"), encoding="utf-8") as f:
            dim = json.load(f).get("hidden_size")
        return int(dim) if dim else None
    except Exception:
        return None


def _embed_http_code_key():
    """http 嵌入客户端链路的代码指纹：`http_embeddings`（唯一请求实现）+ `_model_http_json`
    + 查询后端。改动任何一处（加校验、改指令前缀、改池化口径）都会换键 → 全量重算。"""
    return _source_fingerprint(("http_embeddings", "_model_http_json", "HttpEmbeddingBackend"), hexlen=12)


def _infinity_server_version():
    """infinity 服务端版本号（进嵌入身份）。服务端与 CLI 同机同 venv（start.sh 启动），
    读本包元数据即等价；个别环境读不到 → "unknown" 哨兵（fail-closed：身份钉不住角
    就别声称钉住了，谁消费这个键就会看到 unknown 而不是静默匹配）。"""
    try:
        from importlib.metadata import version as _pkg_version
        return _pkg_version("infinity-emb")
    except Exception:
        return "unknown"


def _infinity_served_models(timeout=5.0):
    """GET {EMBED_URL}/models 的 served 名单（失联/应答不符合 OpenAI 形态就抛）。

    构建预检用：服务不在、或名单里没有 EMBED_MODEL_NAME，就像编译不过一样启动期失败。
    """
    import requests
    url = EMBED_URL + "/models"
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    data = resp.json().get("data")
    if not isinstance(data, list) or not data:
        raise RuntimeError(f"模型服务 {url} 应答缺少 data 名单（OpenAI 形态违约）")
    return [m.get("id") for m in data if isinstance(m, dict) and m.get("id")]


_EMBED_HTTP_IDENTITY: dict | None = None


def _embed_http_identity(verify_service: bool = False):
    """**嵌入身份**（2026-11-10 嵌入服务化）：谁计算向量 + 用的哪个模型。

    字段：engine / model / version（infinity 服务端） / dtype（服务端启动参数口径，
    记录但不进哈希 —— 客户端读不到服务端 --dtype，位级差异由 embedpairs 对拍背书）
    / content_key / code_key。

    · content_key = sha256(model 名 | 服务端版本 | 模型目录内容)[:12]：换 served 名、
      升 infinity、本地换权重三者任一都会换键。模型目录内容在此出现是**钉权重**的
      锚点（服务端与本地同目录，目录内容即权重指纹；切分指纹也用它，但那是它自己
      的用途，两处消费互不影响）。
    · code_key = sha256(http 客户端链路源码)[:12]（见 _embed_http_code_key）。
    · verify_service=True：先探 GET /models（预检合同三证之一），名单缺
      EMBED_MODEL_NAME 当场抛 —— 构建启动即失败，不浪费一次全量重建。
    结果进程内记忆（缓存单例）：一次构建多段消费同一个身份，不重复探服务端。
    """
    global _EMBED_HTTP_IDENTITY
    served = _infinity_served_models() if verify_service else None
    if _EMBED_HTTP_IDENTITY is None:
        model = EMBED_MODEL_NAME
        ver = _infinity_server_version()
        blob = json.dumps({"model": model, "version": ver, "model_dir_content": _model_content_fingerprint()},
                          sort_keys=True, ensure_ascii=False)
        _EMBED_HTTP_IDENTITY = {
            "engine": "infinity-http",
            "model": model,
            "version": ver,
            "dtype": runtime_infinity_dtype(),
            "content_key": hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12],
            "code_key": _embed_http_code_key(),
        }
    identity = dict(_EMBED_HTTP_IDENTITY)
    if served is not None and identity["model"] not in served:
        raise RuntimeError(
            f"模型服务 {EMBED_URL}/models 的 served 名单 {served} 不含配置的 {identity['model']!r}："
            f"服务端改了 --served-model-name 或起了别的服务 —— "
            f"改 RAG_EMBED_MODEL_NAME 对齐，或把 infinity 恢复成 start.sh 的原参数"
        )
    return identity


def _parity_receipt_read():
    """读对拍接收凭证 embed_parity.json（没有/损坏/形态不对 → None）。"""
    if not os.path.exists(PARITY_RECEIPT_JSON):
        return None
    try:
        with open(PARITY_RECEIPT_JSON, encoding="utf-8") as f:
            rec = json.load(f)
    except Exception:
        return None
    return rec if isinstance(rec, dict) else None


def _parity_receipt_validate(receipt, identity, collection):
    """凭证消费端（fail-closed）：黑名单一眼可读；返回 (合法?, 原因)。

    判据缺一不可（2026-11-10 定标，两条 cos 线 + 三条身份线）：
      · min_cos ≥ 0.999 —— A/B 引擎对拍线（本地 torch vs http，探针句不含尾部空白，
        引擎级必须严格一致）；
      · min_cos_collection_http ≥ 0.99 —— C 侧库内锚定线：legacy 库是 torch 老路
        （不 strip）产物，服务端 ST 规范剥空白，尾部含空白文本的 cos 实测带为
        [0.995439, 1.0)（全库 40 点扫样；无尾部空白的点全部精确 1.000000）。该线仍
        远高于任何真换模型/换池化/换归一的掉幅（0.85-0.95 一档）。**凭证必须由
        C 侧对拍产生**（authorize 的对象就是"那些库内向量"）；
      · 凭证里的 http 身份 = 当前身份（服务没被换，权重/版本/客户端代码全同）；
      · 凭证锚定的集合 = 要被复用的集合（对拍就是**那些向量**本身，不是"同模型"的
        泛化声明）；
      · 有时间戳且不早于当前身份可用（防止拿旧版本服务的凭证放过新版本）。
    """
    if not isinstance(receipt, dict):
        return False, "凭证缺失"
    try:
        cos = float(receipt.get("min_cos", 0.0))
    except (TypeError, ValueError):
        return False, "凭证 min_cos 不可读"
    if cos < 0.999:
        return False, f"A/B 对拍 min_cos={cos} 低于 0.999"
    try:
        cos_c = float(receipt.get("min_cos_collection_http", 0.0))
    except (TypeError, ValueError):
        return False, "凭证 min_cos_collection_http 不可读（须由三侧对拍的 embedpairs 重新生成）"
    if cos_c < 0.99:
        return False, f"C 侧库内锚定 min_cos={cos_c:.6f} 低于 0.99（余白带下限之上才算合法）"
    rid = receipt.get("http_identity") or {}
    if (rid.get("content_key") != identity["content_key"]
            or rid.get("code_key") != identity["code_key"]):
        return False, (f"凭证身份 {rid.get('content_key')}/{rid.get('code_key')}"
                       f" ≠ 当前 {identity['content_key']}/{identity['code_key']}")
    if receipt.get("collection") != collection:
        return False, f"凭证锚定集合 {receipt.get('collection')} ≠ 目标 {collection}"
    ts = float(receipt.get("ts", 0) or 0)
    if ts <= 0:
        return False, "凭证无时间戳"
    return True, (f"A/B min_cos={cos:.6f} / C 侧 min_cos={cos_c:.6f} "
                  f"集合={receipt.get('collection')} ts={int(ts)}")


def _parity_receipt_write(receipt):
    """原子写对拍接收凭证（embedpairs 绿灯时调用件交换）。"""
    _write_json_atomic(PARITY_RECEIPT_JSON, receipt, indent=2)


# ── 索引构建 ──
# qdrant-client 的本地推理器是**每客户端一份、且内部没有锁**的：
# qdrant_client/embed/model_embedder.py 用 self._embed_storage[model_name] 暂存待发 Document，
# 同一客户端上两个线程同时走同名 Document 就会互相 drain，实测
# IndexError: pop from empty list（另一批表现为 422 "dense vector must not be empty"）。
# 触发点是任何带 Document 的请求。
# 解法自始至终都是**结构化隔离而不是加锁**（锁跨 HTTP 往返 = 全局排队，与并行目标相反）：
#   写批 → per-worker client（每个线程一份推理器，build_index/_reindex）；
#   检索 → 有界池租借（_sparse_client_lease/_SparseLease，≤4 份私有推理器并发可用；
#          曾是"会话线程专属"，随 2026-11-11 泄漏修复换池，隔离语义不变：租期内独占）。
# 曾经的模块级 _QDRANT_INFERENCE_LOCK 已随"稀疏召回客户端专用化"整体删除。


def _upsert_batch_with_retry(client: Any, collection_name: str, points: list, retries: int = 1) -> str | None:
    """单批 upsert：瞬时故障立即重试 retries 次；仍失败返回错误串，由调用方记账后继续写其余批。
    继续写只为更快暴露完整失败面 —— 末尾 write_failures 非空一律 raise、不切别名，旧集合继续服务。
    重试不睡眠：写批已并发发出，等待只会占住 worker 槽；瞬时故障立即重发反而更快。

    本函数不属于任何锁的临界区：调用方（build_index 的写批）给每个 worker 线程一个
    自己的 client，Document 的本地拆包天然不会跨线程；共享 client 上包 HTTP 往返的
    模块锁会让 4 路写批退化成 1 路，那条路已被"客户端专用化"取代——不存在了。"""
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            client.upsert(collection_name=collection_name, points=points)
            return None
        except Exception as exc:
            last = exc
            if attempt < retries:
                log(f"    ⚠️  upsert 失败，立即重试（{attempt + 1}/{retries}）: {type(exc).__name__}: {exc}")
    return f"{type(last).__name__}: {last}"


_QDRANT_GRPC_STATE: dict = {"ok": None}


def _qdrant_client(*, timeout=None, prefer_grpc=None):
    """构建/重建专用 Qdrant 客户端：优先 gRPC，探测失败自动回退 HTTP。

    只用于写入链路（index/sparse）——在线检索客户端保持原样，避免改变查询语义。
    gRPC 对 Document（Qdrant 内置 BM25 稀疏）由 qdrant-client 官方转换，无需改点构造。
    """
    from qdrant_client import QdrantClient
    timeout = QDRANT_TIMEOUT if timeout is None else timeout
    prefer = QDRANT_PREFER_GRPC if prefer_grpc is None else prefer_grpc
    if prefer and _QDRANT_GRPC_STATE.get("ok") is not False:
        try:
            client = QdrantClient(
                host=QDRANT_HOST,
                port=QDRANT_PORT,
                grpc_port=QDRANT_GRPC_PORT,
                prefer_grpc=True,
                api_key=QDRANT_API_KEY,
                timeout=timeout,
            )
            if _QDRANT_GRPC_STATE.get("ok") is None:
                client.get_collections()   # 真探一次：端口没开/服务端版本旧会在这里失败
                _QDRANT_GRPC_STATE["ok"] = True
                log(f"  Qdrant 写入通道: gRPC 127.0.0.1:{QDRANT_GRPC_PORT}")
            return client
        except Exception as exc:
            _QDRANT_GRPC_STATE["ok"] = False
            log(f"    ⚠️  Qdrant gRPC 不可用，回退 HTTP: {type(exc).__name__}: {exc}")
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, api_key=QDRANT_API_KEY, timeout=timeout)


def _current_alias_target(client, alias=COLLECTION_ALIAS):
    """别名当前**实际**指向的集合；读不到返回 None。

    失败路径的文案与恢复动作都以此为准：旧写法在 catch 里凭空断言"检索端仍指向旧集合"，
    而 DeleteAlias 成功、CreateAlias 失败时别名其实已经被删空 —— 报错把排查方向指反。
    """
    try:
        return next((a.collection_name for a in client.get_aliases().aliases if a.alias_name == alias), None)
    except Exception as exc:
        log(f"    ⚠️  读取别名 {alias} 失败，无法判定其实际指向: {type(exc).__name__}: {exc}")
        return None


# ── 发布契约：索引清单的读写 ──────────────────────────────────────────────────
def _qdrant_storage_root():
    """Qdrant 本地存储目录：与 supervisord 启动 qdrant 时设的 QDRANT__STORAGE__STORAGE_PATH
    **同源**（env 优先，默认 <项目根>/storage）。verify-build 完全离线，判断"集合有没有
    随镜像带上"只能看这个目录 —— 读 Qdrant 存储布局是唯一不连服务的判据。"""
    env_path = (os.getenv("QDRANT__STORAGE__STORAGE_PATH") or "").strip()
    if env_path:
        return env_path
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "storage")


def _qdrant_snapshots_dir():
    """Qdrant 快照根目录：服务端默认 ./snapshots（相对 **Qdrant 进程** CWD）。

    本仓 Qdrant 由 supervisord（conf 直书 argv）从项目根启动（CWD = 项目根），index 与之同 CWD，
    两端眼中的目录一致 —— shard 快照克隆（build_index 收编路）的硬链/拷贝必须落到
    snapshots/<目标集合>/shards/<id>/ 下：服务端 recover 的 location 只按"目标集合
    自己的快照目录 + 裸文件名"解析（2026-11-10 实证；绝对路径/相对路径表达式全 404）。
    Qdrant 跑在不同 CWD/卷里时，把 QDRANT_SNAPSHOT_DIR 指向其快照根。
    """
    return os.path.abspath(os.getenv("QDRANT_SNAPSHOT_DIR") or "snapshots")


def write_index_manifest(*, chunk_fingerprint, lexicon_id, collection, build_id, points, embed_model_content, qdrant_server, embed_precision=None, embed_identity=None, migration=None):
    """把本次索引的**身份**写成 artifacts/index_manifest.json（发布契约）。

    只在 build_index 的**成功收尾**调用：点数不变量、维度校验、别名切换全部通过之后。
    失败路径绝不能写 —— 半截索引若留下"看起来完整"的清单，构建期 verify-build 会把坏
    产物判成同源（失效原型：判据恒真 + 静默），这比没有清单更坏。

    每个字段都对应一类"镜像里看不出来"的失效：
      · chunk_fingerprint：镜像里的 corpus/切分代码/嵌入模型内容必须与建索引那一份同源，
        否则运行期闸门要到**首轮检索**才报错（远程部署事故：923236fe… 旧指纹进了镜像）。
      · lexicon_fingerprint + qdrant_server：词表指纹把 Qdrant 服务端版本也哈希进去，
        离线重算需要这个版本号（verify-build 不连 Qdrant），故一并记录。
      · collection：物理集合名（别名模式带 build_id 后缀），verify-build 据此核对
        storage/collections/<name> 是否随镜像带上。
      · embed_precision：本次入库向量的**计算路径档位**（2026-11-10 起记服务端 --dtype
        档 fp16/fp32，来自 embed_identity.dtype；corpus 清空时为 null 无从记录）。
      · embed_identity（additive，2026-11-10）：**谁的嵌入身份**产出这份索引的稠密向量
        （engine/model/version/dtype/content_key/code_key）。下一次 index 的收编闸门拿
        它与当前身份对账（相等才允许服务端快照克隆）；v2 清单身份不匹配 → 违约走重算。
        旧清单没有此字段 = legacy，收编资格由对拍凭证（embed_parity.json）承接。
      · migration（additive）：收编双凭证 —— mode/from_collection/prev_identity/credit/
        min_cos/at。全量重算时为 null：不是迁移就不撒谎。
      · build_id/points/built_at/embed_model_content：排障时一眼定位"这份镜像是哪次构建"。
    """
    manifest = {
        "manifest_version": INDEX_MANIFEST_VERSION,
        "chunk_fingerprint": chunk_fingerprint,
        "lexicon_fingerprint": lexicon_id,
        "collection": collection,
        "build_id": build_id,
        "points": int(points),
        "embed_model_content": embed_model_content,
        "embed_precision": embed_precision,
        "embed_identity": embed_identity,
        "migration": migration,
        "qdrant_server": qdrant_server,
        "built_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    os.makedirs(_ARTIFACTS_DIR, exist_ok=True)
    # 发布契约主拷贝进分块产物库（单事务 upsert），随后立即导出 INDEX_MANIFEST_JSON
    # 兼容副本：Dockerfile/ms_release/verify-build 的消费路径与文件契约不变。
    _manifest_db_write(manifest)
    log(f"索引清单: {INDEX_MANIFEST_JSON}（分块指纹 {chunk_fingerprint}、集合 {collection}、{points} 点；主拷贝在 {CHUNKS_DB}，此文件为派生副本）")


def read_index_manifest():
    """读 index_manifest.json；缺失/损坏/版本不符都抛**具名**错误（verify-build 的判据）。

    缺清单不是"跳过检查"：那是旧版 index 的产物，构建期无从判断同源（fail-closed）。
    """
    if not os.path.exists(INDEX_MANIFEST_JSON):
        raise FileNotFoundError(
            f"找不到 {INDEX_MANIFEST_JSON}：索引清单是发布契约（构建期 verify-build 靠它判断"
            f"镜像内产物与代码/语料/模型是否同源），请先运行 python chatbot.py index 生成"
            f"（旧版本 index 不写清单，也要重跑一次）"
        )
    with open(INDEX_MANIFEST_JSON, encoding="utf-8") as f:
        manifest = json.load(f)
    if not isinstance(manifest, dict):
        raise RuntimeError(f"{INDEX_MANIFEST_JSON} 不是 JSON 对象（坏文件），请重跑 index")
    if manifest.get("manifest_version") != INDEX_MANIFEST_VERSION:
        raise RuntimeError(
            f"{INDEX_MANIFEST_JSON} 的 manifest_version={manifest.get('manifest_version')!r}，"
            f"当前代码是 {INDEX_MANIFEST_VERSION}，请重跑 index 重新生成清单"
        )
    return manifest


# ── 构建期向量缓存（内容哈希 → 稠密向量）─────────────────────────────────────
# 为什么需要它：clone 闸门要求整库切分/词表/身份全同（见 build_index 的收编闸门），
# 语料改一个字就退化成 21255 条全量 HTTP。缓存把「位置式重建」解耦成「按文本取向量」：
# 同一身份下同文本必然同向量，于是改一篇只补算那一篇的块。
#
# 三条硬约束（写在这里，防止后来者"优化"掉正确性）：
#   ① 键里只放「身份 + 真正被嵌入的文本」（_index_text），**不放** chunk_id/source/
#      build_id/chunk_fingerprint —— 放任何一个，改文件名或重跑 process 就整库 miss；
#   ② 身份进键（content_key/code_key/dtype/dim）：换模型、升 infinity、改嵌入客户端
#      链路、切 fp16/fp32 都必须换 epoch，绝不跨代混用向量；
#   ③ 缓存是加速位不是正确性来源：损坏/只读/写失败一律降级为全量 HTTP，绝不挡构建。
# 存储选 stdlib sqlite3（与 artifacts/chunks.db 同一套 WAL + busy_timeout 范式），
# 不引入 diskcache/Redis：缓存可整体删除，失败域与产物库隔离。
VECTOR_CACHE_FILE = (os.getenv("RAG_VECTOR_CACHE_FILE") or "").strip() or os.path.join(_ARTIFACTS_DIR, "vector_cache.sqlite3")
VECTOR_CACHE_ENABLED = env_bool("RAG_VECTOR_CACHE", True)
# IN (...) 的批量上限：SQLite 老版本的 SQLITE_MAX_VARIABLE_NUMBER 默认 999，取 500 留余量。
_VECTOR_CACHE_LOOKUP_BATCH = 500


def _vector_cache_key(epoch, text):
    """内容键 = sha256(epoch \\0 text)；\\0 把身份段与文本段分开，杜绝拼接歧义。"""
    return hashlib.sha256((epoch + "\x00" + text).encode("utf-8")).hexdigest()


def _vector_cache_epoch(identity, dim):
    """一代向量的身份串：任何一项变化都换 epoch（旧代由 gc 回收）。"""
    return (
        f"{identity.get('content_key')}|{identity.get('code_key')}|"
        f"{identity.get('dtype')}|{int(dim)}"
    )


class _VectorCache:
    """artifacts/vector_cache.sqlite3：key → float32 blob。

    对外只做「按内容键批量取 bytes / 批量写 bytes / 回收旧代与过期文本」，numpy
    编解码留在 build_index（这一层不 import numpy，保持存储与推理解耦）。所有方法
    都不抛：失败时置 enabled=False 并只告警一次，调用方看到的就是"全部 miss"。
    """

    def __init__(self, epoch, path=None):
        self.epoch = epoch
        self.path = path or VECTOR_CACHE_FILE
        self.conn = None
        self.enabled = VECTOR_CACHE_ENABLED
        self._warned = False
        # 本次构建起点：prune 只删"这之前写入且本次没续命"的行，构建中别的进程写的
        # 行（时钟正常时 ts ≥ 起点）不会被误删。
        self._started = time.time()

    def _warn(self, message):
        if not self._warned:
            self._warned = True
            log(f"⚠️  向量缓存不可用（本次构建继续，按全量重算处理）: {message}")

    def _connect(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=30)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS vec("
            "key TEXT PRIMARY KEY, epoch TEXT NOT NULL, dim INTEGER NOT NULL, "
            "vec BLOB NOT NULL, ts REAL NOT NULL)"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS vec_epoch ON vec(epoch)")
        return conn

    def _open(self):
        if not self.enabled:
            return None
        if self.conn is not None:
            return self.conn
        try:
            self.conn = self._connect()
        except sqlite3.DatabaseError as exc:
            # 坏库：改名留档（可供排查），再重建一次。只尝试一次，失败就本次禁用。
            if self.conn is not None:
                with contextlib.suppress(sqlite3.Error):
                    self.conn.close()
            self.conn = None
            if not os.path.exists(self.path):
                # 打不开且文件根本没建出来（典型：目录只读/不可写），不是"损坏"。
                self._warn(f"无法创建或打开（{type(exc).__name__}: {exc}）")
                self.enabled = False
                return None
            stale = f"{self.path}.corrupt-{int(time.time())}"
            try:
                os.replace(self.path, stale)
                for suffix in ("-wal", "-shm"):
                    with contextlib.suppress(OSError):
                        os.remove(self.path + suffix)
                self.conn = self._connect()
                self._warn(f"库文件损坏（{type(exc).__name__}: {exc}），已改名 {stale} 并重建")
            except (sqlite3.Error, OSError) as exc2:
                self._warn(f"库文件损坏且无法重建（{type(exc2).__name__}: {exc2}）")
                self.enabled = False
                self.conn = None
        except (sqlite3.Error, OSError) as exc:
            self._warn(f"{type(exc).__name__}: {exc}")
            self.enabled = False
            self.conn = None
        return self.conn

    def get_many(self, keys, dim):
        """{key: float32 bytes}；长度不符的行跳过（当 miss，不删不抛）。"""
        out = {}
        conn = self._open()
        if conn is None:
            return out
        expected = int(dim) * 4
        try:
            for start in range(0, len(keys), _VECTOR_CACHE_LOOKUP_BATCH):
                batch = keys[start:start + _VECTOR_CACHE_LOOKUP_BATCH]
                placeholders = ",".join("?" * len(batch))
                for key, blob in conn.execute(
                    # 占位符只由 "?" 拼成，键值全走参数绑定 —— 不是注入面（S608 误报）。
                    f"SELECT key, vec FROM vec WHERE key IN ({placeholders})", batch,  # noqa: S608
                ):
                    if isinstance(blob, (bytes, bytearray)) and len(blob) == expected:
                        out[key] = bytes(blob)
        except sqlite3.DatabaseError as exc:
            self._warn(f"读取失败（{type(exc).__name__}: {exc}），剩余部分按 miss 处理")
            self.enabled = False
        return out

    def put_many(self, rows):
        """rows: iterable[(key, float32 bytes, dim)]；单事务写入，失败即停用。"""
        conn = self._open()
        if conn is None:
            return
        rows = list(rows)
        if not rows:
            return
        now = time.time()
        try:
            with conn:
                conn.executemany(
                    "INSERT INTO vec(key, epoch, dim, vec, ts) VALUES(?,?,?,?,?) "
                    "ON CONFLICT(key) DO UPDATE SET epoch=excluded.epoch, dim=excluded.dim, "
                    "vec=excluded.vec, ts=excluded.ts",
                    [(key, self.epoch, int(dim), blob, now) for key, blob, dim in rows],
                )
        except sqlite3.DatabaseError as exc:
            self._warn(f"写入失败（{type(exc).__name__}: {exc}），后续补算不再落盘")
            self.enabled = False

    def prune(self, keep_keys):
        """成功收尾后：给本次语料实际用到的键续命，删掉本代里已消失文本的旧行。

        为什么需要：同一 epoch 里反复改语料/重切分会不断累积"历史文本"的向量，而
        gc 只在换模型/精度时才动手 —— 不回收的话缓存会按重建次数线性长（整库级
        重切分一次就多一份 87MB）。这里以"本次构建是否用过"为准，语义与缓存本身
        一致：不在当前语料里的键，下次也命不中。

        只删 ts < 本次构建起点的行（本次写入的 ts 更新、命中行在这里统一续命），
        不做 VACUUM —— 删出来的页会被后续写入复用，每次构建重写整个文件不值得。
        """
        conn = self._open()
        if conn is None:
            return 0
        keys = list(keep_keys)
        now = time.time()
        try:
            with conn:
                for start in range(0, len(keys), _VECTOR_CACHE_LOOKUP_BATCH):
                    batch = keys[start:start + _VECTOR_CACHE_LOOKUP_BATCH]
                    conn.execute(
                        # 同上：占位符只由 "?" 拼成，键值走参数绑定（S608 误报）。
                        f"UPDATE vec SET ts=? WHERE key IN ({','.join('?' * len(batch))})",  # noqa: S608
                        [now, *batch],
                    )
                deleted = conn.execute(
                    "DELETE FROM vec WHERE epoch=? AND ts < ?", (self.epoch, self._started),
                ).rowcount
            if deleted:
                log(f"🧹 向量缓存回收过期文本 {deleted} 条（同代、本次语料未用到）")
            return deleted
        except sqlite3.DatabaseError as exc:
            log(f"⚠️  向量缓存回收失败（不影响索引，可手动删 {self.path}）: {type(exc).__name__}: {exc}")
            return 0

    def gc(self):
        """成功收尾后删掉其它 epoch（换模型/切精度后的旧代），并回收文件空间。"""
        conn = self._open()
        if conn is None:
            return 0
        try:
            with conn:
                deleted = conn.execute("DELETE FROM vec WHERE epoch != ?", (self.epoch,)).rowcount
            if deleted:
                conn.execute("VACUUM")
                log(f"🧹 向量缓存回收旧代 {deleted} 条（当前 epoch {self.epoch[:12]}）")
            return deleted
        except sqlite3.DatabaseError as exc:
            log(f"⚠️  向量缓存回收失败（不影响索引，可手动删 {self.path}）: {type(exc).__name__}: {exc}")
            return 0

    def close(self):
        if self.conn is not None:
            with contextlib.suppress(sqlite3.Error):
                self.conn.close()
            self.conn = None


def build_index():
    import time
    import uuid

    import numpy as np
    from qdrant_client.models import (
        CreateAlias,
        CreateAliasOperation,
        DeleteAlias,
        DeleteAliasOperation,
        Distance,
        Modifier,
        PayloadSchemaType,
        PointStruct,
        SparseVectorParams,
        VectorParams,
    )
    # 构建启动预检（2026-11-10 服务化改版）：合同三证（infinity 可达 / served 名单含
    # 配置模型 / 嵌入身份可解）+ Qdrant 可达，全部在读语料之前判定；不一致像"编译不过"
    # 一样当场失败，不浪费一次全量重建。
    policy = index_preflight()
    meta = verify_chunks_freshness()
    _meta_db, all_chunks = chunks_db_read()
    # ★ 记录键集必须与当前契约一致：改 RAG_SOURCE_FIELD 后只跑 index（没跑 process）时，
    # 切分指纹与源 sha 都不变、stages 四段全绿，而旧键读不到 -> payload 来源全空、
    # 来源过滤恒零命中（静默）。这里 fail-closed 并指名要重跑 process。
    if all_chunks and set(all_chunks[0]) != _RECORD_FIELDS:
        _miss = sorted(_RECORD_FIELDS - set(all_chunks[0]))
        _extra = sorted(set(all_chunks[0]) - _RECORD_FIELDS)
        raise RuntimeError(f"{CHUNKS_DB} 记录键集与当前契约不一致（多 {_extra}、少 {_miss}）——通常是改了 RAG_SOURCE_FIELD 等字段配置，请重跑 process 后再 index")
    log(f"加载分块数据: {len(all_chunks)} 条（{meta.get('total_parents', '?')} 个父块）")
    build_id = uuid.uuid4().hex
    lexicon_id = lexicon_fingerprint()
    # 记进 payload 的是**产物自己的**指纹（verify_chunks_freshness 刚核对过与当前一致），
    # 检索侧拿它与当前指纹比对，process 后忘了重跑 index 就会当场报错而不是静默用旧库。
    chunk_fingerprint = meta.get("fingerprint")
    log(f"索引建造标识: {build_id}")
    log(f"分块指纹: {chunk_fingerprint}（检索侧据此判断分块是否过期）")
    log(f"词表指纹: {lexicon_id}（别名 {ALIASES_ENABLED} / 停用词 {STOPWORDS_ENABLED}）")
    total = len(all_chunks)
    t0 = time.time()
    # ── 嵌入供给（2026-11-10 嵌入服务化，替代原 npz 缓存机器）─────────────────
    # 稠密向量的唯一存储是 Qdrant 本体，供给分三路：
    #   · 收编（服务端快照克隆）：别名旧集合 = 同批语料的上一代向量。闸门 = 点数/维度/
    #     距离/指纹采样/身份（v2 清单）或对拍凭证（legacy 清单）全过 →
    #     create_shard_snapshot → 硬链进目标集合快照目录 → recover（裸文件名）→
    #     校验。零重算；点 id/payload/稀疏/HNSW 图随快照**逐位**原样带走
    #     （2026-11-10 探针实证：count=21255、status=green、payload_schema 保留）。
    #     点级 build_id 原样继承**不重写**（同日归因实验：全量 set_payload 触发
    #     optimizer 段改写重建 HNSW，平分边界查询召回次序跨跳漂移——同构克隆不写
    #     4/4 预取逐位，照抄写入 3/4 分叉即历跳漂移同形；点级 build_id 运行期无
    #     消费者，新 build 身份只进 manifest/集合名/台账）。
    #   · 内容哈希缓存 + HTTP 补算：闸门不过（换模型/升服务/语料变/无旧库/凭证缺失/收编被关）
    #     时，先按 _index_text 查 artifacts/vector_cache.sqlite3，命中向量按位置回填（逐位复用），
    #     未命中文本全库去重后分批 http 补算并即时落盘（见 _VectorCache）。缓存不可用/损坏
    #     = 退化为旧的全量 HTTP，行为不变；中断不提供断点分片（重跑代价 = 再走一遍收编门或补算；
    #     Phase 4 把检查点粒度回到"upsert 即检查点"）。
    #   · 空语料：0 点集合 + 切别名（合法边界，原实现语义不变）。
    identity = policy["identity"]
    http_batch = policy["http_batch"]
    _dtype_prec = {"float16": "fp16", "float32": "fp32"}
    target_precision = _dtype_prec.get(str(identity.get("dtype") or ""))
    if target_precision is None:
        raise RuntimeError(
            f"嵌入身份的 dtype {identity.get('dtype')!r} 无法映射入库精度档位（预期 float16/float32）"
            "——检查 RAG_INFINITY_DTYPE 与 infinity 启动参数"
        )
    # 台账口径（2026-11-10）：vectors_source = 稠密向量实际来源；precision = 服务端
    # --dtype 档位（identity['dtype']）；device 语义退役（嵌入发生在服务进程里）。
    vectors_source, reuse_points, recompute_points = None, 0, 0
    precision = target_precision
    batch_size = None
    _embed_wall = 0.0
    _write_wall = 0.0
    max_workers = None
    _c_avg = _h_avg = None
    clone_src = None
    clone_meta: dict | None = None
    vector_cache = None        # 仅 clone 拒绝后启用；成功收尾 prune+gc，finally close
    vector_epoch = None
    vector_keys = None         # 本次语料实际用到的内容键（成功收尾时据此回收同代旧行）
    embeddings = None          # 重算路 = 整块 float32 矩阵；收编/空语料路恒 None
    # 稠密维度：模型目录 config.json 的 hidden_size 无模型读法（三条供给路的共同防线）。
    # 读不出 → None，空语料/收编分支各自 fail-closed 报错；重算路用服务端实际输出回填。
    dense_dim = _expected_embed_dim()
    if dense_dim is not None:
        dense_dim = int(dense_dim)
    # client/别名目标前移：收编闸门要在任何计算之前消费"本轮之前的别名指向"。
    # 固定 REST 客户端：快照克隆 API 是 REST-only（gRPC 通道没有 recover_shard_snapshot）。
    client = _qdrant_client(prefer_grpc=False)
    alias_ok = USE_COLLECTION_ALIAS
    if alias_ok:
        try:
            client.get_aliases()
        except Exception as exc:
            log(f"    ⚠️  Qdrant 不支持集合别名，回退为 delete+create 全量重建: {exc}")
            alias_ok = False
    target_collection = f"{COLLECTION_NAME}__{build_id[:8]}" if alias_ok else COLLECTION_NAME
    # 本轮之前别名指向的集合（收编源候选；别名切换失败恢复也要知道"旧库是谁"）。
    prev_alias_target = _current_alias_target(client) if alias_ok else None
    # 清单（构建前快照）：收编路据此判定上一代构建的嵌入身份；缺 embed_identity 字段
    # 即 legacy 清单——收编资格退回对拍凭证一条路（见下方闸门）。
    manifest_read = None
    try:
        with open(INDEX_MANIFEST_JSON, encoding="utf-8") as f:
            manifest_read = json.load(f)
        if not isinstance(manifest_read, dict):
            manifest_read = None
    except (OSError, ValueError):
        manifest_read = None
    if not total:
        # 空产物 =「已清空」的合法边界（corpus 被清空，见 _document_paths / build_chunks）：
        # 与正常重建同法写入 0 点新集合并切别名 —— 写出就是一个**已清空**的知识库，
        # 而不是在此 raise 把"清空"变成不可达状态（serve/stages 永远指向死路）。
        # 清空集合同样需要一个稠密维度：嵌入模型目录缺失在 verify_chunks_freshness 的
        # 切分指纹里已先行报错，这里 config.json 缺 hidden_size 是最后防线。
        if not dense_dim:
            raise RuntimeError(
                f"嵌入模型目录读不出稠密维度（config.json 缺失或 hidden_size 为空，{EMBED_MODEL_PATH!r}）："
                "空集合同样需要维度，先恢复模型目录再重跑 index"
            )
        vectors_source = "empty"
        precision = batch_size = None
        log("⚠️  分块产物库为空（corpus 已清空）：跳过嵌入阶段，按清空语义写入 0 点集合并切换别名")
    else:
        if not dense_dim:
            raise RuntimeError(
                f"嵌入模型目录读不出稠密维度（config.json 缺失或 hidden_size 为空，{EMBED_MODEL_PATH!r}）："
                "收编与重算两条路都需要维度，先恢复模型目录再重跑 index"
            )
        # ── 收编闸门（服务端快照克隆门，fail-closed）────────────────────────
        # 判据（任一不过 → 给出唯一原因并走 http 全量重算，绝不静默混用旧向量）：
        #   ① 收编未被 RAG_INDEX_NO_RECYCLE 显式关闭；
        #   ② 别名指向的旧集合可读，点数 == 产物条数，shard 数 == 1（克隆按 shard 进行）；
        #   ③ 稠密向量参数 == 期望维度、距离 COSINE，稀疏配置在位；
        #   ④ 采样点（头/中/尾）payload：切分指纹/词表指纹逐位等、维度等、build_id 在位；
        #   ⑤ 身份凭证二选一：清单 embed_identity == 当前身份（上一代构建是服务向量），
        #      或 legacy 清单走对拍凭证四判据（min_cos≥0.999 / 身份等 / 锚定集合等 / 时间戳在位）。
        _why: list = []
        if env_bool("RAG_INDEX_NO_RECYCLE", False):
            _why.append("RAG_INDEX_NO_RECYCLE=1（显式关闭收编）")
        elif not (alias_ok and prev_alias_target):
            _why.append("无别名旧集合可收编" if alias_ok else "别名不可用")
        else:
            src_info = None
            try:
                src_info = client.get_collection(prev_alias_target)
            except Exception as exc:
                _why.append(f"旧集合 {prev_alias_target} 不可读: {type(exc).__name__}: {exc}")
            if src_info is not None:
                _vp = next(iter(src_info.config.params.vectors.values()), None)
                _spv = getattr(src_info.config.params, "sparse_vectors", None) or {}
                _shn = getattr(src_info.config.params, "shard_number", None)
                try:
                    src_points = client.count(collection_name=prev_alias_target, exact=True).count
                except Exception as exc:
                    src_points = -1
                    _why.append(f"旧集合点数读取失败: {type(exc).__name__}: {exc}")
                man_coll = manifest_read.get("collection") if manifest_read else None
                if src_points >= 0 and src_points != total:
                    _why.append(f"点数 {src_points} ≠ 产物 {total}")
                if _shn and int(_shn) > 1:
                    _why.append(f"旧集合 {int(_shn)} 分片：shard 克隆只支持单分片")
                if _vp is None or getattr(_vp, "size", None) != dense_dim:
                    _why.append(f"稠密维度 {getattr(_vp, 'size', None)} ≠ 目录声明 {dense_dim}")
                if getattr(_vp, "distance", None) != Distance.COSINE:
                    _why.append(f"距离 {getattr(_vp, 'distance', None)} ≠ COSINE")
                if _spv.get(SPARSE_VECTOR_NAME) is None:
                    _why.append("稀疏向量配置缺失")
                if man_coll != prev_alias_target:
                    _why.append(f"清单集合 {man_coll!r} ≠ 旧集合 {prev_alias_target!r}")
                if not _why:
                    _ids = sorted({0, total // 2, total - 1})   # 收编后同一组 id 复检
                    _pts = []
                    try:
                        _pts = client.retrieve(collection_name=prev_alias_target, ids=_ids, with_payload=True, with_vectors=True)
                    except Exception as exc:
                        _why.append(f"采样读取失败: {type(exc).__name__}: {exc}")
                    if not _why and len(_pts) < len(_ids):
                        _why.append(f"采样只取到 {len(_pts)}/{len(_ids)}（旧库残缺）")
                    _old_build = None
                    if not _why:
                        _bad = []
                        for _p in _pts:
                            _pl = dict(_p.payload or {})
                            _dvec = (_p.vector or {}).get(DENSE_VECTOR_NAME)
                            if _pl.get(CHUNK_FINGERPRINT_FIELD) != chunk_fingerprint:
                                _bad.append(f"点{_p.id} 切分指纹 {_pl.get(CHUNK_FINGERPRINT_FIELD)!r} ≠ {chunk_fingerprint}")
                            if _pl.get(LEXICON_ID_FIELD) != lexicon_id:
                                _bad.append(f"点{_p.id} 词表指纹 {_pl.get(LEXICON_ID_FIELD)!r} ≠ {lexicon_id}")
                            if _dvec is None or len(_dvec) != dense_dim:
                                _bad.append(f"点{_p.id} 实际维度 {None if _dvec is None else len(_dvec)} ≠ {dense_dim}")
                            if not _pl.get(INDEX_BUILD_ID_FIELD):
                                _bad.append(f"点{_p.id} 缺 {INDEX_BUILD_ID_FIELD}")
                            _old_build = _old_build or _pl.get(INDEX_BUILD_ID_FIELD)
                        if _bad:
                            _why.append("采样对不上: " + "; ".join(_bad[:2]))
                        else:
                            # 身份凭证（⑤）：上一代"谁算的向量"由谁背书 —— v2 清单自报身份等
                            # 于当前身份，或 legacy 清单 + embedpairs 对比凭证。两路都过不了
                            # 就收编不成立；v2 清单身份不匹配时不许退回对拍凭证（防身份洗白）。
                            _prev_identity = manifest_read.get("embed_identity") if manifest_read else None
                            _credit: tuple | None = None
                            if isinstance(_prev_identity, dict):
                                if _prev_identity == identity:
                                    _credit = ("v2-manifest", None)
                                else:
                                    _why.append(
                                        f"清单 embed_identity（{_prev_identity.get('content_key')}"
                                        f"/{_prev_identity.get('code_key')}）≠ 当前（{identity['content_key']}"
                                        f"/{identity['code_key']}）——换过模型/升级过服务/改过嵌入代码"
                                    )
                            else:
                                _rr = _parity_receipt_read()
                                _okr, _whyr = _parity_receipt_validate(_rr, identity, prev_alias_target)
                                if _okr:
                                    _credit = ("parity-receipt", float((_rr or {}).get("min_cos", 0.0)))
                                else:
                                    _why.append(f"对拍凭证不适用: {_whyr}（跑 python chatbot.py embedpairs 生成）")
                            if _credit is not None:
                                clone_src = prev_alias_target
                                clone_meta = {
                                    "credit": _credit[0],
                                    "min_cos": _credit[1],
                                    "prev_identity": _prev_identity,
                                    "old_build": _old_build,
                                    "sample_ids": _ids,
                                }
                                vectors_source = "clone"
                                reuse_points = total
                                recompute_points = 0
        if clone_src:
            log(f"稠密收编闸门通过: {clone_src}（凭据 {clone_meta['credit']}，{total} 点零重算）")
        else:
            log(f"稠密收编不适用（{'；'.join(_why)}）→ 内容哈希缓存 + 服务补算（{total} 条）")
            vectors_source = "http"
            recompute_points = total
    # ── 缓存查询 + HTTP 补算（收编闸门不过时的稠密供给路径；收编/空语料路跳过整段）──
    if total and not clone_src and dense_dim is None:
        # 模型目录读不出 hidden_size（自定义/裁剪目录）：缓存行的长度校验没有基准，
        # 本次跳过缓存直接全量 HTTP，并在拿到结果后回填维度 —— 与接入缓存前逐字同形。
        # 这里**不能**拿 None 去建 epoch（int(None) 直接抛），空语料/自定义模型都会踩。
        log(
            f"批量生成 Embedding（服务端 {EMBED_URL} model={identity['model']} batch={http_batch} 条/请求）："
            f"共 {total} 条（本次不用向量缓存：模型目录读不出维度）"
        )
        matrix_rows: list = []
        _last_prog = time.time()
        for _st in range(0, total, http_batch):
            _batch_texts = [_index_text(c) for c in all_chunks[_st:_st + http_batch]]
            _vecs = http_embeddings(_batch_texts, is_query=False)
            matrix_rows.append(np.asarray(_vecs, dtype="float32"))
            _done = _st + len(_batch_texts)
            if _done == total or time.time() - _last_prog > 2.0:
                log(f"  嵌入进度 {_done}/{total}（{time.time() - t0:.0f}s）")
                _last_prog = time.time()
        matrix = np.vstack(matrix_rows) if matrix_rows else np.zeros((0, 0), dtype="float32")
        _embed_wall = time.time() - t0
        batch_size = http_batch
        if matrix.shape[0] != total:
            raise RuntimeError(f"向量条数 {matrix.shape[0]} 与分块数 {total} 不一致")
        dense_dim = int(matrix.shape[1])
        log(f"  模型目录读不出维度，回填服务端实测 {dense_dim}")
        embeddings = matrix
        del matrix, matrix_rows
    elif total and not clone_src:
        vector_epoch = _vector_cache_epoch(identity, dense_dim)
        vector_cache = _VectorCache(vector_epoch)
        _texts = [_index_text(c) for c in all_chunks]
        _keys = [_vector_cache_key(vector_epoch, text) for text in _texts]
        vector_keys = _keys
        _hit_blobs = vector_cache.get_many(_keys, dense_dim)
        matrix = np.empty((total, dense_dim), dtype="float32")
        _hit_mask = [False] * total
        _hits = 0
        _bad_rows = 0
        for _i, _key in enumerate(_keys):
            _blob = _hit_blobs.get(_key)
            if _blob is None:
                continue
            _arr = np.frombuffer(_blob, dtype="float32")
            # 单行坏（长度不符/NaN/Inf）当 miss：不删、不抛，补算时会被覆盖写。
            if _arr.shape != (dense_dim,) or not bool(np.isfinite(_arr).all()):
                _bad_rows += 1
                continue
            matrix[_i] = _arr
            _hit_mask[_i] = True
            _hits += 1
        _miss_idx = [_i for _i, _ok in enumerate(_hit_mask) if not _ok]
        # 全库去重（不是批内）：同一段文本只算一次 HTTP，位置按 _text_positions 回填。
        _text_positions: dict = {}
        _order: list = []
        for _i in _miss_idx:
            _text = _texts[_i]
            if _text not in _text_positions:
                _text_positions[_text] = []
                _order.append(_text)
            _text_positions[_text].append(_i)
        reuse_points, recompute_points = _hits, total - _hits
        vectors_source = "hybrid" if _hits else "http"
        log(
            f"向量缓存: 命中 {_hits}/{total}（epoch {str(vector_epoch)[:12]}），"
            f"需补算 {total - _hits} 条（去重后 {len(_order)} 条文本）"
            + (f"；{_bad_rows} 条坏行按 miss 处理" if _bad_rows else "")
        )
        _http_used = False
        _done = _hits
        _last_prog = time.time()
        for _st in range(0, len(_order), http_batch):
            _batch = _order[_st:_st + http_batch]
            _vecs = http_embeddings(_batch, is_query=False)
            _rows = []
            for _text, _vec in zip(_batch, _vecs):
                _arr = np.asarray(_vec, dtype="float32")
                # http_embeddings 已按模型目录校对过单批维度；这里守住"批间一致"。
                if _arr.shape != (dense_dim,):
                    raise RuntimeError(
                        f"向量维度 {_arr.shape} 与模型目录声明的 ({dense_dim},) 不一致 ——"
                        " 服务端换模型/池化，或模型目录与服务端口径漂移"
                        "（排查 RAG_EMBED_MODEL_PATH 与 infinity 的模型目录）"
                    )
                for _i in _text_positions[_text]:
                    matrix[_i] = _arr
                _rows.append((_vector_cache_key(vector_epoch, _text), _arr.tobytes(), dense_dim))
            # 算完即落盘：中途被杀，下次至少能复用已算部分（缓存是加速位，写失败只停用）。
            vector_cache.put_many(_rows)
            _http_used = True
            _done += sum(len(_text_positions[_text]) for _text in _batch)
            if _done == total or time.time() - _last_prog > 2.0:
                log(f"  嵌入进度 {_done}/{total}（缓存命中 {_hits}；{time.time() - t0:.0f}s）")
                _last_prog = time.time()
        # 嵌入阶段墙钟到这里的分界：收编路 ≈ 克隆耗时；缓存/重算路含本地读 + HTTP 往返。
        # 写批墙钟分开记（_write_wall），台账里两段独立可读——"慢"要能指认到哪个阶段。
        _embed_wall = time.time() - t0
        batch_size = http_batch if _http_used else None
        # 双重防线：条数与维度在入库前当场对账（服务端单批真伪已由 http_embeddings 的
        # 合同三查守住；这里守住"批间一致 + 模型目录声明一致"）。
        if matrix.shape[0] != total:
            raise RuntimeError(f"向量条数 {matrix.shape[0]} 与分块数 {total} 不一致")
        if matrix.shape[1] != dense_dim:
            raise RuntimeError(
                f"向量维度 {matrix.shape[1]} 与模型目录声明的 {dense_dim} 不一致 ——"
                "http_embeddings 单批已校对 hidden_size，这里再不一致意味着模型目录与服务端口径漂移，"
                "排查 RAG_EMBED_MODEL_PATH 与 infinity 的模型目录"
            )
        embeddings = matrix
        del matrix

    try:
        # ── 目标集合构造（三路共用）＋ 收编克隆 ─────────────────────────────────
        def _target_create():
            """建目标集合（非别名模式先删旧库）：空语料/收编/重算三路同一份集合构造。"""
            if not alias_ok:
                try:
                    client.delete_collection(collection_name=target_collection)
                except Exception as exc:
                    # 只放行"本来就不存在"（首次建库的合法情形）。其它失败（超时/闪断/busy）不能
                    # 静默吞掉：下一步 create_collection 会以同名冲突裸崩、发生在 write_failures
                    # 收尾**之前** —— 不删孤儿集合、不报"谁在服务"，报错方向还被指反。这里先说
                    # 真实根因、再重试一次，都失败就带上下文退出。
                    _not_present = ("not found" in str(exc).lower()
                                    or getattr(exc, "status_code", None) == 404)
                    if _not_present:
                        log(f"    （旧集合 {target_collection} 不存在：首次建库，略过删除）")
                    else:
                        # 旧实现 sleep(2) 后手写重试一次（自写等待/重试已删，2026-11-22）：
                        # 删不掉就是删不掉，带上下文立刻失败；让人看到真实根因再决定重跑。
                        raise RuntimeError(
                            f"重建前的旧集合 {target_collection} 删除失败（{type(exc).__name__}: {exc}）"
                            f"—— 旧集合仍在时同名 create 必然冲突，先手动清理："
                            f"curl -X DELETE {QDRANT_HOST}:{QDRANT_PORT}/collections/{target_collection}"
                        ) from exc
            client.create_collection(
                collection_name=target_collection,
                vectors_config={DENSE_VECTOR_NAME: VectorParams(size=dense_dim, distance=Distance.COSINE)},
                sparse_vectors_config={SPARSE_VECTOR_NAME: SparseVectorParams(modifier=Modifier.IDF)},
            )
            for field, schema in ((SOURCE_FIELD, PayloadSchemaType.KEYWORD), ("parent_id", PayloadSchemaType.KEYWORD)):
                try:
                    client.create_payload_index(collection_name=target_collection, field_name=field, field_schema=schema)
                except Exception as exc:
                    log(f"    ⚠️  payload 索引 {field} 创建失败（过滤会退化为扫描）: {exc}")

        # 旧实现在克隆后 while + sleep(2) 轮询 status=green / optimizer ok（最长 300s）。
        # 自写等待已删（2026-11-22）：recover_shard_snapshot(..., wait=True) 由 Qdrant 客户端
        # 组件负责"服务端恢复完成才返回"，随后的 count/检索校验本就是 fail-closed 的数据面
        # 证明——再加一层客户端轮询只是把组件的职责抄一遍。

        def _clone_into_target():
            """服务端 shard 快照克隆（收编核心；机制探针 2026-11-10 实证）：

            create_shard_snapshot（424MB/1.4s，含 HNSW 图与 payload 索引）→ 硬链进
            snapshots/<目标集合>/shards/0/ → recover_shard_snapshot(location=裸文件名，
            服务端按目标集合自己的快照目录解析) → count/维度/build_id 存在性校验 →
            等 status=green + optimizer ok。**不重写点级 build_id**（理由见上方供给
            注释与下方手术注释）。"""
            import shutil
            _snap_name = None
            _dst_file = None
            _t = time.time()
            try:
                snap = client.create_shard_snapshot(collection_name=clone_src, shard_id=0, wait=True)
                _snap_name = getattr(snap, "name", None)
                if not _snap_name:
                    raise RuntimeError(f"源快照创建失败: {snap!r}")
                _root = _qdrant_snapshots_dir()
                _src_file = os.path.join(_root, clone_src, "shards", "0", _snap_name)
                _dst_dir = os.path.join(_root, target_collection, "shards", "0")
                _dst_file = os.path.join(_dst_dir, _snap_name)
                if not os.path.exists(_src_file):
                    raise RuntimeError(
                        f"快照文件不在预期位置: {_src_file} —— Qdrant 默认把 shard 快照落在"
                        " ./snapshots/<集合>/shards/0/（相对 Qdrant 进程 CWD）。若 Qdrant 由"
                        " start.sh 从别的 CWD/容器启动，把 QDRANT_SNAPSHOT_DIR 指到其快照根后重跑"
                    )
                os.makedirs(_dst_dir, exist_ok=True)
                try:
                    os.link(_src_file, _dst_file)
                except OSError as link_exc:
                    log(f"    （硬链失败 {type(link_exc).__name__}，回退整份拷贝快照文件）")
                    shutil.copy2(_src_file, _dst_file)
                log(f"  快照就绪（{time.time() - _t:.1f}s，含 HNSW 图与 payload）")
                client.recover_shard_snapshot(collection_name=target_collection, shard_id=0, location=_snap_name, wait=True)
                # 校验（fail-closed）：全量点数 + 采样维度/payload 身份。
                _cnt = client.count(collection_name=target_collection, exact=True).count
                if _cnt != total:
                    raise RuntimeError(f"克隆后点数 {_cnt} ≠ 产物 {total}：快照恢复不完整，拒绝切别名")
                for _p in client.retrieve(collection_name=target_collection, ids=clone_meta["sample_ids"], with_payload=True, with_vectors=True):
                    _vec = (_p.vector or {}).get(DENSE_VECTOR_NAME)
                    if _vec is None or len(_vec) != dense_dim:
                        raise RuntimeError(f"点 {_p.id} 稠密维度不符（快照恢复不可信）")
                    if not (_p.payload or {}).get(INDEX_BUILD_ID_FIELD):
                        raise RuntimeError(f"点 {_p.id} 缺 {INDEX_BUILD_ID_FIELD}（快照恢复不可信）")
                # build_id **不重写**（2026-11-10 手术，用户拍板）：原实现在此全量
                # set_payload（filter 旧值→写新值，本版形参是 points 可传 Filter）。
                # 归因实验实锤该写触发 optimizer 段改写 → HNSW 重建，平分/边界查询的
                # 召回次序跨跳漂移（同构克隆不写 4/4 预取逐位；照抄写入 3/4 分叉 =
                # 历跳实测漂移同形）。点级 build_id 是"向量来源代"血统标记，运行期无人
                # 消费（门禁/收编校验只查存在性；检索不读；指纹对账全在 manifest 层）——
                # 原样继承 = 新旧集合物理逐位同源。新 build 身份由 manifest
                # （build_id/集合名/migration 血统链）与台账承载。
                _info_c = client.get_collection(collection_name=target_collection)
                _have = set(_info_c.payload_schema or {})
                for _field in (SOURCE_FIELD, "parent_id"):
                    if _field not in _have:
                        log(f"    ⚠️  payload 索引 {_field} 未随快照恢复，补建")
                        client.create_payload_index(collection_name=target_collection, field_name=_field, field_schema=PayloadSchemaType.KEYWORD)
                log(f"  克隆完成: {total} 点 / 维度 {dense_dim} / 点级 build_id 原样继承 {clone_meta['old_build'][:8]}（{time.time() - _t:.1f}s）")
            except Exception:
                # 收编半途的残件清理后如实上抛：孤儿目标集合 + 快照残件不留盘。
                if _dst_file:
                    try:
                        os.remove(_dst_file)
                    except OSError:
                        pass
                if _snap_name:
                    try:
                        client.delete_shard_snapshot(collection_name=clone_src, shard_id=0, snapshot_name=_snap_name)
                    except Exception:
                        pass
                try:
                    client.delete_collection(collection_name=target_collection)
                except Exception as cleanup_exc:
                    log(f"  ⚠️  收编失败后的孤儿集合 {target_collection} 清理失败，需手动回收: {cleanup_exc}")
                raise
            # 成功：源快照记录与硬链副本都退役（数据已并入目标 shard）。
            try:
                client.delete_shard_snapshot(collection_name=clone_src, shard_id=0, snapshot_name=_snap_name)
            except Exception as exc:
                log(f"    ⚠️  源快照 {_snap_name} 删除失败（磁盘文件可手动删）: {exc}")
            try:
                os.remove(_dst_file)
            except OSError:
                pass

        # 三路统一先造集合（非别名模式先删旧库），收编路紧接着服务端克隆。
        _target_create()
        if not total:
            log("  空语料：0 点集合就绪，稍后切别名")
        elif clone_src:
            log(f"稠密收编: 服务端克隆 {clone_src} → {target_collection}（凭据 {clone_meta['credit']}）")
            _clone_into_target()
        else:
            log(f"写入 Qdrant (稠密+稀疏混合) → 集合 {target_collection}")
        write_failures: list = []
        # 写批机器只在 http 全量重算路跑（2026-11-10）：克隆路的点与 build_id 都已在
        # clone 内就位，空语料路无点可写 —— batch_starts 置空，并发池对空批自然 no-op，
        # 台账的 write 字段记空值；不变量段照旧用 count 复核点数（克隆后 = total）。
        batch_starts = list(range(0, total, WRITE_BATCH)) if vectors_source in ("http", "hybrid") else []
        batch_sizes = {i: min(i + WRITE_BATCH, total) - i for i in batch_starts}

        # 线程本地客户端：ModelEmbedder 每客户端一份，per-worker 客户端 = per-worker 推理器，
        # 于是本地推理不需要跨线程互斥（见上方注释）。只用公开 API，不碰 qdrant-client 私有成员；
        # 客户端随 worker 线程存活到本次 index 结束 —— 池关闭后由 _worker_clients 统一 close
        # （长期驻留进程里反复 build_index 若失败路径泄 client，每轮挂一堆不 close 的连接池）。
        _worker_state = threading.local()
        _worker_clients: list = []
        _worker_clients_lock = threading.Lock()

        def _worker_client():
            c = getattr(_worker_state, "client", None)
            if c is None:
                c = _qdrant_client()
                with _worker_clients_lock:
                    _worker_clients.append(c)
                _worker_state.client = c
            return c

        _write_times: list = []   # 每批的 (构造, 往返) 秒数：并发度就是按这两个数派生的（见下）

        def _write_batch(i):
            # 批次内任何异常（点构造 / 稀疏 Document 拆包 / MemoryError / KeyboardInterrupt…）
            # 都必须转成错误串交回调用方：从 fut.result() 抛出会**跳过整段 write_failures 收尾**
            # （不删孤儿集合、不报"谁在服务"、连集合名都不留 —— 失效原型：自崩）。
            try:
                _t_construct = time.perf_counter()
                batch_chunks = all_chunks[i:i + WRITE_BATCH]
                batch_embeddings = embeddings[i:i + WRITE_BATCH]
                points = []
                for j, (chunk, emb) in enumerate(zip(batch_chunks, batch_embeddings)):
                    # 稀疏与稠密取同一份文本（_index_text），不让两条通道描述不同内容
                    points.append(PointStruct( id=i + j, vector={ DENSE_VECTOR_NAME: emb.tolist(), SPARSE_VECTOR_NAME: sparse_encode(_index_text(chunk)), }, payload=chunk_payload(chunk, build_id, lexicon_id, chunk_fingerprint), ))  # type: ignore[union-attr]
                _t_http = time.perf_counter()
                _err = _upsert_batch_with_retry(_worker_client(), target_collection, points)
                _write_times.append((_t_http - _t_construct, time.perf_counter() - _t_http))
                return i, _err
            except BaseException as exc:  # noqa: BLE001 - 见上：必须转成错误串，不能越过收尾
                return i, f"{type(exc).__name__}: {exc}"

        # 各批彼此独立（point id 由 batch 起始下标决定，与写入先后无关），故并发发往 Qdrant：
        # 墙钟 ≈ 批次往返 × 批数 ÷ 并发度，而非逐批之和。**每 worker 一个客户端**是这里的
        # 并发前提：qdrant-client 的 ModelEmbedder（Document 的本地拆包器）是每客户端一份且
        # 内部无锁的，共用一份客户端时多线程会互相 drain _embed_storage（IndexError / 422），
        # 旧修法用一把模块锁把整次 upsert（含 HTTP 往返）串行化 —— 4 路写批于是退化成 1 路，
        # 与"并发发往 Qdrant"这句注释相反。分开客户端后每份推理器只被自己的线程使用，
        # 本地推理天然串行，HTTP 往返真正并发。
        max_workers = INDEX_WRITE_WORKERS or qdrant_write_workers(len(batch_starts))
        if batch_starts:
            log(
                f"  Qdrant 写批并发: {max_workers} 路（{len(batch_starts)} 批 × {WRITE_BATCH} 点；"
                f"Little: 目标 {QDRANT_TARGET_PPS} 点/秒 × 实测单批 {QDRANT_BATCH_RTT_S}s ÷ {WRITE_BATCH} 点/批；{hw_report()}）"
            )
        from concurrent.futures import ThreadPoolExecutor, as_completed
        _write_t0 = time.time()
        done_points = 0
        completed = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_write_batch, i) for i in batch_starts]
            for fut in as_completed(futures):
                i, err = fut.result()
                completed += 1
                done_points += batch_sizes[i]
                if err:
                    write_failures.append((i, err))
                    log(f"    ⚠️  写入批次 [{i}, {min(i + WRITE_BATCH, total)}) 失败，其余批继续: {err}")
                if completed % 5 == 0 or completed == len(batch_starts):
                    log(f"  Qdrant 写入进度: {min(done_points, total)}/{total}")
        # 池已关闭 → worker 线程全部结束；逐个 close 它们的客户端（不等 GC）。
        for _wc in list(_worker_clients):
            try:
                _wc.close()
            except Exception:
                pass
        _write_wall = time.time() - _write_t0
        if done_points:
            log(f"  写批墙钟: {_write_wall:.1f}s / {done_points} 点（{done_points / max(_write_wall, 1e-9):.0f} 点/秒，{max_workers} 路并发）")
        _c_avg = sum(c for c, _h in _write_times) / len(_write_times) if _write_times else None
        _h_avg = sum(h for _c2, h in _write_times) / len(_write_times) if _write_times else None
        if _write_times:
            # 分解：构造 = 纯 Python（emb.tolist + PointStruct + 服务端 Document 包装），往返 = HTTP。
            # 两者之比正是"要几路并发"的依据 —— 构造被 GIL 串行，只有往返能真正重叠。
            log(f"  写批分解: 单批构造 {_c_avg:.2f}s + 往返 {_h_avg:.2f}s（并发 {max_workers} 路）")
        write_failures.sort()
        if write_failures:
            # 半截集合是本次失败留下的孤儿：别名没切、检索不读它，而下一次 index 会用新的
            # build_id 另起集合 —— 不清理就永久占盘，且当次失败日志里连名字都不留（直到某次
            # 成功运行的 stragglers 扫描才被发现）。能删就删，删不掉给出手动回收命令。
            orphan_hint = ""
            if alias_ok:
                try:
                    client.delete_collection(collection_name=target_collection)
                    log(f"  已清理未完成的集合 {target_collection}（未切别名，重跑 index 会新建）")
                except Exception as cleanup_exc:
                    orphan_hint = f"；孤儿集合 {target_collection} 需手动回收: curl -X DELETE {QDRANT_HOST}:{QDRANT_PORT}/collections/{target_collection}（{type(cleanup_exc).__name__}: {cleanup_exc}）"
            # 两种模式下"谁在服务"是相反的：别名模式旧集合还在并继续服务；非别名模式
            # 上面已把旧集合删掉，残缺的目标集合就是当前服务集合 —— 报错必须说清。
            serving = (
                f"集合 {target_collection} 未切别名，旧集合继续服务"
                if alias_ok
                else f"集合 {target_collection} 是非别名模式的服务集合（旧集合已在写入前删除），当前点数残缺，检索会吃到不完整结果"
            )
            raise RuntimeError(
                f"{len(write_failures)} 批写入失败（批次起始 {[fi for fi, _ in write_failures][:5]}）："
                f"{serving}；"
                f"失败示例 {write_failures[0][1]}{orphan_hint}。网络/Qdrant 恢复后重跑 index"
                f"（收编路会从当前别名集合自动克隆，这次失败不影响下次）。"
            )
        info = client.get_collection(collection_name=target_collection)
        # 不变量「索引点数 = 产物记录数」在这里当场把关，不只靠 stages 事后发现。
        # 非别名路径下旧集合若没删掉（delete_collection 失败/集合不存在时报错被吞），写入只覆盖
        # id 0..total-1，旧点会以 id >= total 残留。**它们不是"检索不到"**：检索是做向量搜索、
        # 没有任何 id 过滤，残留点会被正常召回并返回陈旧正文（旧文案把方向说反了）。
        # 所以这里不是报错了事，而是**按实现清理**：先删 id >= total 的残留点，再复核点数。
        written = client.count(collection_name=target_collection, exact=True).count
        _src_label = {"http": "写入完成", "hybrid": "写入完成（部分向量复用）", "clone": "收编部署完成"}.get(vectors_source, "空集合就绪")
        log(f"  Qdrant {_src_label}: {written} 条")
        if written != total:
            residual = []
            offset = None
            while True:
                pts, offset = client.scroll( collection_name=target_collection, limit=WRITE_BATCH, offset=offset, with_payload=False, with_vectors=False )
                residual.extend(p.id for p in pts if isinstance(p.id, int) and p.id >= total)
                if offset is None:
                    break
            if residual:
                client.delete(collection_name=target_collection, points_selector=residual)
                written = client.count(collection_name=target_collection, exact=True).count
                log(f"  已清理 {len(residual)} 个 id >= {total} 的残留点（旧集合未删净），复核点数: {written}")
        if written != total:
            raise RuntimeError(
                f"集合 {target_collection} 点数 {written} != 分块记录数 {total}："
                "残留点（id >= 分块记录数）会被检索正常召回并返回陈旧正文（检索不做 id 过滤）；"
                "清理后仍不一致，请删掉该集合后重跑 index，或启用 RAG_USE_COLLECTION_ALIAS"
            )
        coll_dense_size = next(iter(info.config.params.vectors.values())).size  # type: ignore[union-attr]
        # 显式 raise 而非 assert（-O 会剥离 assert，维度错配就静默放行了）
        if coll_dense_size != dense_dim:
            raise RuntimeError(f"集合稠密维度 {coll_dense_size} 与本次编码维度 {dense_dim} 不一致（集合名 {target_collection}）")
        log(f"  集合向量空间: 稠密 {list(info.config.params.vectors.keys())} (size={coll_dense_size}) + 稀疏 {list(info.config.params.sparse_vectors.keys())}")  # type: ignore[union-attr]
        log("  索引构建完成: 稠密向量 + 稀疏向量（Qdrant 内置 BM25，分词在服务端 multilingual）")
        if alias_ok:
            # 别名切换存在竞态窗口：get_aliases 到 update_collection_aliases 间其他进程可能修改别名。
            # 采用重试 + 验证策略：只重试一次（共 2 次尝试），每次切换后验证别名确实指向新集合。
            # 但 DeleteAlias + CreateAlias 是**两个非事务操作**：Delete 成功而 Create 失败（重试
            # 耗尽）会把别名删空 —— 检索端下一个请求全线挂，而旧文案写的是"检索端仍指向旧集合"，
            # 方向正好相反（失效原型：状态 + 报错指错方向）。故：①失败分支按"本轮之前的目标"
            # 先发一次恢复性 CreateAlias（失败仅告警）；②文案按 client.get_aliases() 的**实际**
            # 结果组织；③成功路径用"本轮之前的目标"删旧集合 —— 重试后循环内变量可能已变成
            # 本次的 target（切成功但读回旧缓存），那时真正的旧集合就永远不会被删。
            # 本轮之前别名指向的集合已在嵌入段提前读好（prev_alias_target，收编闸门消费过
            # 同一份值）；此处只在它为空（冷启动）时于 attempt==0 补读一次。
            switched = False
            max_retries = 2
            for attempt in range(max_retries):
                try:
                    current_target = next(
                        (a.collection_name for a in client.get_aliases().aliases if a.alias_name == COLLECTION_ALIAS),
                        None,
                    )
                    if attempt == 0 and prev_alias_target is None:
                        prev_alias_target = current_target
                    # 空别名冷启动不能对不存在的 alias 提交 Delete（部分 Qdrant 版本整批失败）；有旧别名才删，Create 恒提交。
                    ops: list = []
                    if current_target is not None:
                        ops.append(DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=COLLECTION_ALIAS)))
                    ops.append(CreateAliasOperation(create_alias=CreateAlias(collection_name=target_collection, alias_name=COLLECTION_ALIAS)))
                    client.update_collection_aliases(change_aliases_operations=ops)
                    # 验证别名切换成功
                    aliases_after = client.get_aliases().aliases
                    new_target = next((a.collection_name for a in aliases_after if a.alias_name == COLLECTION_ALIAS), None)
                    if new_target == target_collection:
                        switched = True
                        log(f"  别名已切换: {COLLECTION_ALIAS} → {target_collection}" + (f"（原 {prev_alias_target}）" if prev_alias_target else "（冷启动，无旧别名）"))
                        break
                    log(f"  ⚠️  别名切换验证失败（尝试 {attempt + 1}/{max_retries}）：别名指向 {new_target}，期望 {target_collection}")
                except Exception as exc:
                    log(f"  ⚠️  别名切换异常（尝试 {attempt + 1}/{max_retries}）：{exc}")
            if not switched:
                actual = _current_alias_target(client)
                if actual is None and prev_alias_target:
                    # 别名此刻可能是被本轮 DeleteAlias 删掉的：先把它指回旧集合，别让检索裸奔。
                    try:
                        client.update_collection_aliases(change_aliases_operations=[CreateAliasOperation(create_alias=CreateAlias(collection_name=prev_alias_target, alias_name=COLLECTION_ALIAS))])
                        actual = prev_alias_target
                        log(f"  ♻️  别名已恢复到 {prev_alias_target}（本轮切换失败，先保证检索端有可用集合）")
                    except Exception as exc:
                        log(f"  ⚠️  恢复别名到 {prev_alias_target} 失败: {type(exc).__name__}: {exc}")
                        actual = _current_alias_target(client)
                raise RuntimeError(
                    f"别名切换失败：新集合 {target_collection} 已建好；别名 {COLLECTION_ALIAS} 实际指向 "
                    f"{actual if actual else '（不存在 —— 检索端当前不可用，需人工恢复）'}。"
                    f"修好后重跑 index（收编路可从旧集合自动克隆），或直接用 Qdrant 别名 API 指回可用集合。"
                )
            if prev_alias_target and prev_alias_target != target_collection:
                try:
                    client.delete_collection(collection_name=prev_alias_target)
                    log(f"  旧集合已清理: {prev_alias_target}")
                except Exception as exc:
                    log(f"    ⚠️  旧集合 {prev_alias_target} 删除失败（仅占磁盘，检索不受影响）: {exc}")
            try:
                stragglers = [ x.name for x in client.get_collections().collections if x.name != target_collection and x.name.split("__")[0] == COLLECTION_NAME ]
            except Exception:
                stragglers = []
            if stragglers:
                log(f"  ⚠️  检测到 {len(stragglers)} 个同名前缀历史集合（检索已不读）: {stragglers}")
                log("     确认新索引可用后可回收磁盘（保留仅占空间）：")
                for name in stragglers:
                    log(f"       curl -X DELETE {QDRANT_HOST}:{QDRANT_PORT}/collections/{name}")
        else:
            log(f"  ⚠️  未使用别名：检索端读 {COLLECTION_NAME}，重建期间该集合会短暂不可用")
        log(f"  索引建造标识: {build_id}")
        # 台账与清单都在"点数不变量与别名切换已通过"之后：写坏的索引不产生读数，也不写
        # 会被构建期 verify-build 当同源消费的清单。
        record_build_stats({
            "stage": "index",
            "wall_s": round(time.time() - t0, 3),
            "embed_s": round(_embed_wall, 3),
            "write_s": round(_write_wall, 3),
            "chunks": total,
            # 2026-11-10 口径：稠密向量来源与点数构成（取代旧 cache_hit/cache_miss）。
            "vectors_source": vectors_source,       # clone | hybrid | http | empty
            "reuse_points": reuse_points,           # clone=全部点；hybrid=缓存命中；http=0
            "recompute_points": recompute_points,   # clone=0；hybrid/http=实际补算
            "vector_epoch": (vector_epoch[:12] if vector_epoch else None),  # 缓存代；排查全 miss 第一眼
            "precision": precision,                 # 服务端 --dtype 档位（fp16/fp32），空语料 None
            "http_batch": http_batch if recompute_points else None,
            "batch_size": batch_size,
            "dense_dim": dense_dim,
            "write_workers": max_workers,
            "write_batches": len(batch_starts),
            "construct_s": round(_c_avg, 3) if _c_avg is not None else None,
            "rtt_s": round(_h_avg, 3) if _h_avg is not None else None,
            "chunk_fingerprint": chunk_fingerprint,
            "lexicon_id": lexicon_id,
            "build_id": build_id[:8],
        })
        # 发布契约：只有走到这里（点数不变量、维度、别名切换全过）才写索引清单；失败
        # 路径一条都不写——写坏的清单会让构建期 verify-build 把坏产物判成同源。
        # 清单写失败直接抛（index 退出码 1）：镜像里没有清单 = 构建期闸门必定拦下，
        # 与其让坏产物上线后到首轮检索才暴露，不如在重建现场就报出来。
        migration = None
        if clone_src:
            # 收编双凭证（additive）：稠密向量来自哪个集合、上一代身份是什么、由哪份凭据
            # 背书。verify-build/stages/排障据此可复述整条收编链；全量重算写 None（不是
            # 迁移就不撒谎）。
            migration = {
                "mode": "shard-snapshot-clone",
                "from_collection": clone_src,
                "prev_identity": clone_meta["prev_identity"],
                "credit": clone_meta["credit"],
                "min_cos": clone_meta["min_cos"],
                "at": int(time.time()),
            }
        write_index_manifest(
            chunk_fingerprint=chunk_fingerprint,
            lexicon_id=lexicon_id,
            collection=target_collection,
            build_id=build_id,
            points=written,
            embed_model_content=_model_content_fingerprint(),
            embed_precision=precision,
            qdrant_server=qdrant_server_version(client),
            embed_identity=identity,
            migration=migration,
        )
        # 只有走到这里（清单已落盘）才回收别的 epoch：失败半截不许把"还能回滚到旧代"
        # 的缓存删掉。先 prune 同代旧行、再 gc 旧代；两者内部都吞异常，绝不反向影响
        # 已经成功的索引。
        if vector_cache is not None:
            if vector_keys:
                vector_cache.prune(vector_keys)
            vector_cache.gc()
        log(f"总耗时: {time.time() - t0:.1f} 秒")
    finally:
        if vector_cache is not None:
            vector_cache.close()
        try:
            client.close()
        except Exception:
            pass


# ── 检索原语 ──
def rerank_indices(query, documents, model, top_k=TOP_K, batch_size=RERANK_BATCH):
    """重排打分：CrossEncoder.predict（2026-11-17 换芯，与 load_reranker_model 配对）。

    旧手写 tokenizer(pairs)+手工前向是 ST 批处理语义的逐字复刻，随换芯一并删除——
    服务端 infinity 的重排引擎也是 ST（CrossEncoderPatched），两端同库同源。截断
    长度由 load_reranker_model 的 max_length=RERANK_MAX_LENGTH 承载（旧 max_length
    形参与手工 padding 一起退役）；tokenizer/device 形参同样退役（CrossEncoder 内部
    自管，调用点三元组里的 tokenizer 仍返回给 trace 用）。

    activation_fct 显式 Identity：CrossEncoder 默认激活是 nn.Sigmoid（config 无
    sbert_ce_default_activation_function 且 num_labels==1 时），单调不改序但**改分数
    展示**——旧口径是裸 logits，score 面向日志/置信度阈值，必须逐值同口径。
    """
    import numpy as np
    import torch
    if not documents:
        return []
    scores = model.predict(
        [(query, d) for d in documents], batch_size=batch_size,
        activation_fct=torch.nn.Identity(), show_progress_bar=False,
    )
    all_scores = np.asarray(scores).tolist()
    # 稳定排序 + 与 http 后端一致的 tie-break（分数并列时按原下标升序，见 _http_rerank 的
    # sorted(-score, index)）：np.argsort 默认 quicksort 不稳定，并列表在 rr_k 边界两侧时
    # torch/http 两后端会把**不同**条目送进 top_k —— 切后端静默改变结果。
    order = np.argsort(-np.asarray(all_scores), kind="stable")
    ranked = [(int(i), float(all_scores[i])) for i in order]
    return ranked[:top_k]


def weighted_rrf(rankings, k=RRF_K, limit=None):
    scores: dict = {}
    resources: dict = {}
    first_seen: dict = {}
    seq = 0
    for name, ids, weight in rankings:
        if not weight:
            continue
        for rank, doc_id in enumerate(ids, 1):
            if doc_id not in scores:
                scores[doc_id] = 0.0
                resources[doc_id] = []
                first_seen[doc_id] = seq
                seq += 1
            scores[doc_id] += weight / (k + rank)
            resources[doc_id].append(f"{name}#{rank}")
    items = sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))
    if limit is not None:
        items = items[:limit]
    return [(doc_id, score, resources[doc_id]) for doc_id, score in items]


def _qdrant_dense_hits(client, collection, dense_query, limit, query_filter=None, with_payload=False):
    return client.query_points( collection_name=collection, query=dense_query, using=DENSE_VECTOR_NAME, limit=limit, with_payload=with_payload, query_filter=query_filter, ).points


def _qdrant_sparse_hits(client, collection, sparse_query, limit, query_filter=None, with_payload=False):
    # 带 Document 的请求里含本地 BM25 推理（每客户端一份、内部无锁）：client 必须是
    # **租期内独占**（有界池 _SparseLease，见池区块注释）——推理/缓冲天然调用期私有，
    # 不共享即无竞态，并发召回之间既无锁也无排队（原全局锁已随客户端专用化删除）。
    return client.query_points( collection_name=collection, query=sparse_query, using=SPARSE_VECTOR_NAME, limit=limit, with_payload=with_payload, query_filter=query_filter, ).points


def _sparse_recall_note(exc, sparse_query):
    term_count = len((sparse_query.text or '').split())
    return f"稀疏通道召回失败，本次退化为纯稠密检索: {type(exc).__name__}: {exc}；分词 {term_count} 个 term"


def dual_channel_recall(client, collection, dense_query, sparse_query, limit, query_filter=None, with_payload=False, tolerate_sparse_error=False, use_dense=True, use_sparse=True, sparse_client=None):
    from concurrent.futures import ThreadPoolExecutor
    dense_hits = []

    if not use_sparse:
        return (_qdrant_dense_hits(client, collection, dense_query, limit, query_filter, with_payload) if use_dense else []), [], ""
    sparse_hits = []
    # 稀疏通道必须传独占 client（带 Document 的本地推理私有于租期）；None 一律视为违约，
    # 当场报错而不是静默降级成共用 client（那会重现跨线程 drain —— 静默丢召回）。
    if sparse_client is None:
        raise RuntimeError("dual_channel_recall 需要独占稀疏 client（sparse_client），见 _SparseLease 租借")

    # 双通道并发：两个 Qdrant 往返并行发，墙钟 = max(dense, sparse) 而非和。
    with ThreadPoolExecutor(max_workers=2) as pool:
        future_dense = pool.submit(_qdrant_dense_hits, client, collection, dense_query, limit, query_filter, with_payload) if use_dense else None
        future_sparse = pool.submit(_qdrant_sparse_hits, sparse_client, collection, sparse_query, limit, query_filter, with_payload)
        if future_dense is not None:
            dense_hits = future_dense.result()
        try:
            sparse_hits = future_sparse.result()
        except Exception as exc:
            if not tolerate_sparse_error:
                raise
            return dense_hits, [], _sparse_recall_note(exc, sparse_query)
    return dense_hits, sparse_hits, ""


def _degraded(steps, note):
    log(f"⚠️  {note}")
    if steps is not None:
        steps.setdefault(STEP_DEGRADE, []).append(note)


def channel_rankings(dense_hits, sparse_hits, suffix=""):
    return [ (name, ids, weight) for name, ids, weight in ( (f"dense{suffix}", [p.id for p in dense_hits], RRF_DENSE_WEIGHT), (f"sparse{suffix}", [p.id for p in sparse_hits], RRF_SPARSE_WEIGHT), ) if weight ]


def rerank_text_for(candidate):
    if RERANK_ON == "parent":
        return candidate.get("parent_text") or candidate.get("child_text", "")
    return candidate.get("contextual_text") or candidate.get("child_text", "")


def dedup_candidates_by_parent(candidates):
    kept, folded, seen = [], [], set()
    for c in candidates:
        key = c.get("parent_id") or c.get("parent_text") or c.get("id")
        if key in seen:
            folded.append(c)
            continue
        seen.add(key)
        kept.append(c)
    return kept, folded


# ═══════════════════════════════════════════════════════════════════════════
# 图谱切面（L3，单文件版）：实体索引 → 关系图 → 社区摘要 → 第三路召回
# ═══════════════════════════════════════════════════════════════════════════
# 这一节回答一个问题：不新增模块、不新增服务、默认开启，图谱能不能只做"检索
# 候选集组装"里的第三路 ranking？答案是可以，代价是这里全部代码 + hybrid_search
# 里约 20 行 seam。设计上刻意分成三段：
#   · 离线 _GraphBuilder：读 chunks.db + aliases + corpus，写 graph.kuzu（旁路，不碰
#     process/index 的指纹与主流程）；
#   · 纯函数：实体类型、span 去重、字符 bigram、社区切分 —— 无 IO，可单测；
#   · 在线 _GraphBackend：只读 Kùzu，plan() 决定"这轮用不用"，rank() 产出
#     point_id 排名；rank() 内部异常由熔断器记数并转成 error ranking，检索侧
#     (_async_graph_rank) 再把它升级为 GraphUnavailableError —— Graph 必选，本轮失败。
# 资源压制：查询期只跑 Aho-Corasick（内存）+ 有索引的 Kùzu 点查；实体数、候选数、
# 超时、熔断全部是硬上限。图缺席时 _graph_backend() **抛错**（不是返回 None）：
# "可选图"的历史档位已随 Graph 必选一并删除。
# ───────────────────────────────────────────────────────────────────────────
_GRAPH_CODE_UNITS = ("_graph_spans", "_graph_entity_type", "_graph_communities", "_graph_bigrams",
                     "_graph_mine_clean", "_graph_code_fp", "_GraphBuilder")
_GRAPH_SOURCE_RE = re.compile(r"^(?P<book>.+?)\s+第(?P<vol>[0-9]+)卷\s+(?P<num>\d+)\s+(?P<title>.+)$")
_GRAPH_SENTENCE_RE = re.compile(r"[。！？!?；;\n]+")
_GRAPH_PUNCT_RE = re.compile(r"[\s\W_]+", re.UNICODE)
_GRAPH_GLOBAL_CUES = ("主要", "主题", "总体", "概括", "总结", "整体", "全局", "哪些方面", "共同点", "共识", "分歧", "脉络", "概述", "讲了什么", "主要内容", "大致")
_GRAPH_CUES = ("提出", "反对", "支持", "领导", "认为", "指出", "主张", "批评", "帮助", "加入", "退出", "建立", "成立", "参加", "担任", "属于", "发生于", "导致", "影响", "比较", "区别", "合作", "对抗", "依靠")
_GRAPH_TYPE_SUFFIXES = (
    ("org", ("党", "团", "会", "政府", "军", "部", "委", "局", "院", "校", "社", "联盟", "国际", "组织", "协会", "委员会", "银行", "公司")),
    ("event", ("运动", "战争", "起义", "革命", "改革", "会议", "谈判", "合作", "协定", "事变", "条约", "战役")),
    ("concept", ("主义", "思想", "路线", "政策", "理论", "制度", "专政", "阶级", "经济", "文化", "关系", "问题", "观点", "主张")),
    ("work", ("文集", "选集", "全集", "著作", "讲话", "报告", "决议", "宣言", "纲领")),
)
# 自动挖掘的三类词面。顺序是刻意的：长者优先（"朱德总司令" 不能被切成 "朱德总"+"司令"），
# 频率门槛在 _mine_entities 里统一执法 —— 正则只负责"像不像"，频次负责"是不是真的"。
_GRAPH_MINE_PATTERNS = (
    # 刻意不收"同志"：语料里它大量作普通名词（"中国同志""希望同志们"），会把
    # 前面的任意 2-3 字抓成人名；真正的"××同志"已在别名表里有人工映射。
    ("person", re.compile(r"([\u4e00-\u9fa5]{2,3})(?:总司令|先生|将军|元帅|司令|主席|总理|部长|委员长|总书记|书记)")),
    ("org", re.compile(r"([\u4e00-\u9fa5]{2,12}(?:共产党|国民党|共青团|工会|农会|政府|委员会|联合会|协会|红军|八路军|新四军|解放军|军|党|团))")),
    ("event", re.compile(r"([\u4e00-\u9fa5]{2,12}(?:运动|战争|起义|革命|改革|会议|谈判|合作|协定|事变|条约|战役))")),
)
# 挖掘过滤：正则只回答"像不像"，这里回答"是不是一个词"。三类证据都不需要模型：
#   · 整词黑名单：高频虚词/指代/量词，出现频率极高但没有图谱价值；
#   · 前缀剥离：`在国民党` / `和国民党` / `我们党` 这类跨词边界捕获，剥掉介词后
#     若剩不足 2 字或落入黑名单就丢弃（`在国民党` → `国民党` 保留）；
#   · 首尾虚词：`我们的` / `错误的` / `一部分` / `大多数` 由尾字直接判死。
_GRAPH_MINE_BLOCK = frozenset({
    "我们", "你们", "他们", "她们", "它们", "咱们", "大家", "自己",
    "这个", "那个", "这些", "那些", "哪个", "哪些", "某些", "各种", "各个",
    "一个", "一些", "一切", "一种", "一样", "一定", "一般", "一起", "一直",
    "因为", "所以", "但是", "然而", "而且", "并且", "虽然", "如果", "即使",
    "中央", "地方", "第一", "第二", "第三", "最后", "其中", "其他", "其它",
    "主义", "主义的", "问题", "关系", "方面", "时候", "同志", "先生",
    "许多", "很多", "不少", "有些", "有的", "所有", "全部", "部分", "大部分",
    "这样", "那样", "怎样", "如何", "为什么", "什么", "怎么", "中国", "人民团",
    "会议", "战争", "革命", "运动", "合作", "政府", "委员会", "协会",
    "条约", "协定", "事变", "战役", "起义", "改革", "谈判",
})
# 长前缀优先：`对于革命` 必须先剥 `对于` 再判，否则会剩 `于革命`。
# 单字介词（在/对/向…）只在剩余仍 ≥3 字时才剥：否则 `和平谈判` 会被剥成
# `平谈判`、`在野党` 会被剥成 `野党` —— 剥前缀本身也会制造噪声。
_GRAPH_MINE_STRIP = tuple(sorted({
    "对于", "关于", "至于", "由于", "为了", "因为", "所以", "但是", "然而", "而且",
    "并且", "虽然", "如果", "即使", "这次", "这些", "这个", "那些", "那个",
    "我们", "你们", "他们", "她们", "它们", "咱们", "一切", "任何", "所有",
    "许多", "很多", "有些", "有的", "每个", "各个", "某个", "其他", "其它",
    "大部分", "一部分", "召开", "扩大", "参加", "反对", "建立", "成立", "发展",
    "进行", "开展", "实行", "坚持", "依靠", "加强", "发动", "组织", "团结",
    "打倒", "清算", "是", "在", "对", "向", "从",
    "把", "被", "为", "以", "因", "由", "于", "而", "则", "并",
}, key=lambda s: (-len(s), s)))
# 裸词后缀：介词剥完只剩这些词 = 跨词捕获，直接判死（`在战争`/`对于革命`）。
# 注意只在剥前缀后的 rest 上检查，不进全局黑名单 —— `红军`/`革命` 自己是合法实体。
_GRAPH_MINE_BARE = frozenset({
    "战争", "革命", "运动", "会议", "谈判", "合作", "条约", "协定", "事变",
    "战役", "起义", "改革", "政府", "党", "军", "团", "工会", "农会",
})
_GRAPH_MINE_ANY_BAD = frozenset("的了着过们这那哪每各某其该此些个")
_GRAPH_MINE_ORG_ANY_BAD = frozenset("的了着过们这那哪每各某其该此些个我你他她它咱使和与及或")
_GRAPH_MINE_PERSON_LEAD = frozenset("的有在要全委第每各某其该此本些个很最更也都还只才就便")
# 单字介词开头且剥不掉（剩余不足 2 字）= 跨词碎片：`是党`/`在军` 一律判死。
# 介词本身已在 strip 表里，剥得掉的走 strip 分支，走不到这里。
_GRAPH_MINE_STRAY_LEAD = frozenset("是在对向从把被为以因由于而则并")
# 量词开头 = 跨词碎片（`各单位代表会议` 被切成 `位代表`+`会议`）。
_GRAPH_MINE_MEASURE_LEAD = frozenset("位个种批条份次届")
# 截断词的右邻上下文：`民众团体`→`民众团`、`党内党外`→`党内党`，match 后紧跟
# 这些字说明词没取完，丢弃。
# 只对 org 生效：event 的 match 后是"会议内容"这类正常续接，不能连坐。
# 不能收 `组`/`内`/`员`：`共产党组织`/`共产党内`/`中国共产党员` 的合法匹配
# `共产党` 正好以这些字续接，收进来会把整批合法提及丢掉。
_GRAPH_MINE_CUT_NEXT = frozenset("体外队委")
# 动词/能愿动词开头 = 剥掉代词前缀后的残渣（`我们要团结`→`要团`、
# `我们要在党内`→`要在党`、`帮助国民党`→动词+机构）。机构/事件名不会以这些字起头。
_GRAPH_MINE_VERB_LEAD = frozenset("要需能会可应须必帮")
_GRAPH_MINE_PERSON_TAIL = frozenset(
    "的了着过们些个样么呢吧啊呀吗是在和与及或就都也又还只才便很最更不没无有之"
    "所在把被从向对为以因由于而则已将正常总共第会党军团部委政府运动会议数多许全部分"
)
_GRAPH_MINE_EDGE_TAIL = frozenset("的了着过们这那哪每各某其该此些个")


def _graph_mine_clean(name, kind):
    """把正则捕获清洗成可入图的词面；不合格返回 None。

    纯函数、无 IO：构建期调用，查询期不跑。清洗是幂等的（重复调用结果不变），
    因此同一脏词面的多次出现会在 Counter 里合并成同一键。
    """
    name = (name or "").strip()
    changed = True
    while changed:
        changed = False
        for prefix in _GRAPH_MINE_STRIP:
            if not name.startswith(prefix) or len(name) <= len(prefix):
                continue
            rest = name[len(prefix):]
            # 多字前缀（含动词：`参加革命`→`革命`）允许剥到 1 字再由长度检查丢弃；
            # 单字介词要求剩余 ≥2 字，避免把 `和平` 之外的正常词剥坏。
            # 剥完只剩裸词 = 跨词捕获（`在战争`→`战争`、`对于革命`→`革命`），直接判死。
            if len(prefix) > 1 or len(rest) >= 2:
                if rest in _GRAPH_MINE_BARE or (len(prefix) > 1 and rest in _GRAPH_MINE_BLOCK):
                    return None
                name = rest
                changed = True
                break
    if len(name) < 2 or len(name) > 12 or name in _GRAPH_MINE_BLOCK:
        return None
    if any(ch in _GRAPH_MINE_ANY_BAD for ch in name):
        return None
    if kind == "person":
        if name[0] in _GRAPH_MINE_PERSON_LEAD or name[-1] in _GRAPH_MINE_PERSON_TAIL:
            return None
    else:
        # 连词/使动词只对机构名判死：`和国民党` 是跨词捕获，`和平谈判` 是合法事件。
        if kind == "org" and any(ch in _GRAPH_MINE_ORG_ANY_BAD for ch in name):
            return None
        if name[0] in _GRAPH_MINE_STRAY_LEAD or name[0] in _GRAPH_MINE_MEASURE_LEAD \
                or name[0] in _GRAPH_MINE_VERB_LEAD or name[-1] in _GRAPH_MINE_EDGE_TAIL:
            return None
    return name


def _graph_code_fp(hexlen=12):
    """图谱代码指纹 = 函数源码指纹 + 全部 `_GRAPH_*` 配置常量的值。

    `_source_fingerprint` 只哈希 `inspect.getsource(fn)`，看不见模块级词表的
    **值** —— 改 `_GRAPH_MINE_BLOCK` 这类清洗集合不会换指纹，旧 graph.kuzu
    仍被判"同代码"继续带病加载。这里把所有 `_GRAPH_*` 常量的 repr 一并哈希，
    词表一变 build_id 与运行期校验立即失配（fail-closed）。
    frozenset 的 repr 顺序随进程哈希随机化，必须排序后再 repr。
    """
    def _dump(value):
        if isinstance(value, (frozenset, set)):
            return type(value).__name__ + "(" + repr(sorted(value)) + ")"
        if isinstance(value, tuple):
            return "(" + ", ".join(_dump(item) for item in value) + ")"
        return repr(value)

    # 只收纯数据常量：`_GRAPH_BACKEND_LOCK` 等对象的 repr 含内存地址，
    # 收进来会让指纹每次进程都变（假"不同代"，图永远被判过期）。
    _DATA = (str, bytes, int, float, bool, type(None), tuple, list, set, frozenset, dict)
    config = [f"{name}={_dump(value)}" for name, value in sorted(globals().items())
              if name.startswith("_GRAPH_") and isinstance(value, _DATA)]
    return hashlib.sha256(
        (_source_fingerprint(_GRAPH_CODE_UNITS, hexlen=64) + "|" + "\n".join(config)).encode("utf-8")
    ).hexdigest()[:hexlen]


def _graph_eid(kind, name):
    return "e_" + hashlib.sha1(f"{kind}\x00{name}".encode("utf-8")).hexdigest()[:12]


def _graph_entity_type(name):
    for kind, suffixes in _GRAPH_TYPE_SUFFIXES:
        if name.endswith(suffixes):
            return kind
    return "term"


def _graph_spans(text, automaton, *, max_hits=64):
    """Aho-Corasick 命中 → 非重叠区间：长词优先，短词只有在不压长词时才保留。

    这一步是实体精度的关键：别名表里"国民党"与"国民党右派"同时命中时，只留后者；
    否则同一段文本会同时给两个实体计分，图扩展被短词灌水。
    """
    if not text or automaton is None:
        return []
    raw = []
    for end, value in automaton.iter(text):
        surface, eid = value
        raw.append((end - len(surface) + 1, end, eid, surface))
        if len(raw) >= max_hits * 4:
            break
    raw.sort(key=lambda x: (-(x[1] - x[0] + 1), x[0]))
    kept, occupied = [], []
    for start, end, eid, surface in raw:
        if any(not (end < s or start > e) for s, e in occupied):
            continue
        kept.append((start, end, eid, surface))
        occupied.append((start, end))
        if len(kept) >= max_hits:
            break
    return kept


def _graph_bigrams(text):
    cleaned = _GRAPH_PUNCT_RE.sub("", (text or "").lower())
    if len(cleaned) < 2:
        return Counter()
    return Counter(cleaned[i:i + 2] for i in range(len(cleaned) - 1))


def _graph_cosine(a, b):
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def _graph_communities(adjacency, *, max_size=40, max_communities=GRAPH_BUILD_MAX_COMMUNITIES):
    """确定性连通邻域切分：按度数选种子，沿最强边 BFS，单社区封顶 max_size。

    不用 Leiden/Louvain：当前实体规模（千级）下没有收益，反而引入依赖与随机性。
    封顶 + 多种子是有意的——稠密共现图容易长成一个巨无霸社区，巨无霸的摘要没有
    区分度，全局检索会退化成"每次返回同一批文档"。
    """
    remaining = set(adjacency)
    out = []
    while remaining:
        seed = max(remaining, key=lambda n: (len(adjacency[n]), n))
        remaining.discard(seed)
        comp, queue = [seed], [seed]
        while queue and len(comp) < max_size:
            node = queue.pop(0)
            for nb, _w in sorted(adjacency.get(node, {}).items(), key=lambda kv: (-kv[1], kv[0])):
                if nb in remaining:
                    remaining.discard(nb)
                    comp.append(nb)
                    queue.append(nb)
                    if len(comp) >= max_size:
                        break
        if len(comp) >= 2:
            out.append(comp)
    out.sort(key=lambda c: (-len(c), c[0]))
    return out[:max_communities]


@dataclass(frozen=True)
class _GraphEntity:
    eid: str
    name: str
    kind: str
    surfaces: tuple[str, ...]


@dataclass(frozen=True)
class _GraphPlan:
    mode: str
    query: str
    entities: tuple[tuple[str, float], ...]
    source: str | None = None


@dataclass(frozen=True)
class _GraphHit:
    point_id: int
    score: float
    via: str


@dataclass(frozen=True)
class _GraphCommunity:
    cid: str
    summary: str
    point_ids: tuple[int, ...]
    entity_names: tuple[str, ...]
    bigrams: Counter
    norm: float


@dataclass(frozen=True)
class _GraphRanking:
    mode: str
    hits: tuple[_GraphHit, ...] = ()
    entities: tuple[dict, ...] = ()
    communities: tuple[dict, ...] = ()
    elapsed_ms: float = 0.0
    error: str | None = None

    @property
    def point_ids(self):
        return [h.point_id for h in self.hits]

    def to_step(self):
        return {
            "模式": self.mode,
            "命中实体": list(self.entities),
            "社区": list(self.communities),
            "候选": [{"point_id": h.point_id, "score": round(h.score, 4), "via": h.via} for h in self.hits],
            "耗时_ms": self.elapsed_ms,
            "降级": self.error,
        }


class _GraphTimeout(Exception):
    pass


class _GraphBreaker:
    """连续失败 → 冷却 → 半开。图坏了只影响图通道，不影响整轮问答。"""

    __slots__ = ("_lock", "_fails", "_open_until")

    def __init__(self):
        self._lock = threading.Lock()
        self._fails = 0
        self._open_until = 0.0

    def allow(self):
        with self._lock:
            return time.time() >= self._open_until

    def ok(self):
        with self._lock:
            self._fails = 0

    def fail(self):
        with self._lock:
            self._fails += 1
            if self._fails >= GRAPH_BREAKER_FAILS:
                self._fails = 0
                self._open_until = time.time() + GRAPH_BREAKER_COOLDOWN_S
                return True
            return False


class _GraphBuilder:
    """离线构建：chunks.db + aliases + corpus → graph.kuzu。

    输入只读、输出旁路：不写 chunks.db、不碰 Qdrant、不改变分块/索引指纹。
    构建产物自带 chunk_fingerprint；运行期对不上就自动退场（fail-open），因此
    "先 index 后 graph-build" 与 "先 graph-build 后 index" 都不会带病上线。
    """

    def __init__(self, chunks, meta, *, aliases_path=ALIASES_FILE, stopwords_path=STOPWORDS_FILE,
                 limit=None, min_pair_weight=GRAPH_BUILD_MIN_PAIR,
                 max_communities=GRAPH_BUILD_MAX_COMMUNITIES, include_titles=True):
        self.all_chunks = chunks
        self.rows = list(enumerate(chunks))
        if limit:
            self.rows = self.rows[:int(limit)]
        self.chunk_by_pid = dict(self.rows)
        self.meta = meta or {}
        self.aliases_path = aliases_path
        self.stopwords_path = stopwords_path
        self.min_pair_weight = int(min_pair_weight)
        self.max_communities = int(max_communities)
        self.include_titles = bool(include_titles)
        self._entity_by_id: dict[str, _GraphEntity] = {}
        self._work_by_source: dict[str, str] = {}
        self._mentions: dict[tuple[str, int], list] = {}
        self._entity_df = Counter()
        self._entity_chunks: dict[str, list] = defaultdict(list)
        self._parent_hits: dict[str, Counter] = defaultdict(Counter)
        self._parent_text: dict[str, str] = {}
        self._parent_anchor: dict[str, tuple] = {}
        self._seen_parents: set[str] = set()

    # ── 1. 实体词典：别名表 + 文档标题（作品实体） ──
    def _prepare_entities(self):
        surface_map = _read_aliases(self.aliases_path)
        stopwords = _read_stopwords(self.stopwords_path)
        groups: dict[str, list[str]] = defaultdict(list)
        for surface, canonical in surface_map.items():
            if len(surface) < 2 or surface in stopwords:
                continue
            groups[canonical].append(surface)
        entities: list[_GraphEntity] = []
        by_surface: dict[str, str] = {}
        for canonical, surfaces in groups.items():
            uniq = tuple(dict.fromkeys([canonical] + [s for s in surfaces if len(s) >= 2]))
            kind = _graph_entity_type(canonical)
            eid = _graph_eid(kind, canonical)
            ent = _GraphEntity(eid, canonical, kind, uniq)
            entities.append(ent)
            for surface in uniq:
                by_surface.setdefault(surface, eid)
        if self.include_titles:
            seen_sources = set()
            for _pid, chunk in self.rows:
                source = _source_of(chunk)
                if not source or source in seen_sources:
                    continue
                seen_sources.add(source)
                match = _GRAPH_SOURCE_RE.match(source)
                title = (match.group("title") if match else source).strip().strip("“”\"'‘’《》〈〉 ")
                if len(title) < 4 or title in by_surface:
                    continue
                eid = _graph_eid("work", title)
                entities.append(_GraphEntity(eid, title, "work", (title,)))
                by_surface[title] = eid
                self._work_by_source[source] = eid
        mined, extra_surfaces = self._mine_entities(by_surface, stopwords, entities) if GRAPH_BUILD_MINE_LIMIT else ([], {})
        if extra_surfaces:
            # `少奇` / `恩来` / `小平` 这类简称并入已有的完整实体（作为额外词面），
            # 不再单独造一个"半个人名"实体：否则图里同时有 `刘少奇` 和 `少奇`，
            # 查询只命中其中一个，1 跳扩展会把同一批文档重复计分。
            entities = [
                _GraphEntity(ent.eid, ent.name, ent.kind,
                             tuple(dict.fromkeys(ent.surfaces + tuple(extra_surfaces.get(ent.eid, ())))))
                for ent in entities
            ]
        entities.extend(mined)
        self._entity_by_id = {ent.eid: ent for ent in entities}
        log(f"🕸 实体词典: {len(entities)} 个实体（别名表 {len(surface_map)} 个词面 + "
            f"作品 {len(self._work_by_source)} 个 + 自动挖掘 {len(mined)} 个，"
            f"并入简称 {sum(len(v) for v in extra_surfaces.values())} 个）")
        return entities, by_surface

    def _mine_entities(self, by_surface, stopwords, entities):
        """从语料补三类实体：称谓后的人名、机构后缀词、事件后缀词。

        只用正则 + 频次，不调 NER/LLM：21k chunks 上是一次线性扫描，且词面可解释。
        与手工别名表冲突时手工表优先（by_surface 已占位），保证查询侧既有归一不被覆盖。
        返回 (新实体, 需要并入已有实体的额外词面)。
        """
        counts = {kind: Counter() for kind, _pattern in _GRAPH_MINE_PATTERNS}
        for _pid, chunk in self.rows:
            text = chunk.get("child_text") or ""
            if not text:
                continue
            for kind, pattern in _GRAPH_MINE_PATTERNS:
                for m in pattern.finditer(text):
                    # 右邻上下文判"词没取完"：`民众团体` 匹配到 `民众团` 就丢；
                    # 只对 org —— event 后接"会议内容"是正常续接，`中国共产党员`
                    # 的合法匹配 `中国共产党` 后是"员"，也不在集合里。
                    if (kind == "org" and m.end() < len(text)
                            and text[m.end()] in _GRAPH_MINE_CUT_NEXT):
                        continue
                    name = _graph_mine_clean(m.group(1), kind)
                    if name is None or name in stopwords or name in by_surface:
                        continue
                    counts[kind][name] += 1
        by_kind: dict[str, list[_GraphEntity]] = defaultdict(list)
        for ent in entities:
            by_kind[ent.kind].append(ent)
        extra: dict[str, list[str]] = defaultdict(list)
        out = []
        for kind, counter in counts.items():
            # 频次优先、同频长词优先：`彭德怀` 先于 `德怀` 落库，后者才有"宿主"可并。
            ranked = sorted(counter.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))
            for name, hits in ranked[:GRAPH_BUILD_MINE_LIMIT]:
                if hits < GRAPH_BUILD_MINE_MIN:
                    break
                if name in by_surface:
                    continue
                host = None
                for ent in by_kind[kind]:
                    if len(ent.name) <= len(name):
                        continue
                    if ent.name.startswith(name) or ent.name.endswith(name):
                        # 取最短的更长实体：`少奇` 应并入 `刘少奇`，而不是更长的别名串。
                        if host is None or len(ent.name) < len(host.name):
                            host = ent
                if host is not None:
                    extra[host.eid].append(name)
                    by_surface[name] = host.eid
                    continue
                eid = _graph_eid(kind, name)
                ent = _GraphEntity(eid, name, kind, (name,))
                out.append(ent)
                by_kind[kind].append(ent)
                by_surface[name] = eid
        return out, extra

    @staticmethod
    def _automaton(entities, by_surface):
        import ahocorasick
        automaton = ahocorasick.Automaton()
        for ent in entities:
            for surface in ent.surfaces:
                automaton.add_word(surface, (surface, ent.eid))
        automaton.make_automaton()
        return automaton

    # ── 2. 提及扫描：child_text 计实体，parent_text 供关系抽取 ──
    def _scan(self, automaton):
        work_ids = {ent.eid for ent in self._entity_by_id.values() if ent.kind == "work"}
        for n, (pid, chunk) in enumerate(self.rows, 1):
            text = chunk.get("child_text") or ""
            source = _source_of(chunk)
            parent = chunk.get("parent_id") or ""
            counter: Counter = Counter()
            first_pos: dict[str, int] = {}
            for start, _end, eid, _surface in _graph_spans(text, automaton):
                counter[eid] += 1
                first_pos.setdefault(eid, start)
            is_first = parent not in self._seen_parents
            self._seen_parents.add(parent)
            work_eid = self._work_by_source.get(source) if self.include_titles else None
            if work_eid:
                title = self._entity_by_id[work_eid].name
                if is_first or title in text:
                    counter[work_eid] += 1
                    first_pos.setdefault(work_eid, text.find(title))
            if not counter:
                continue
            chunk_id = chunk.get("id") or str(pid)
            for eid, hits in counter.items():
                key = (eid, pid)
                row = self._mentions.get(key)
                if row is None:
                    self._mentions[key] = [hits, first_pos.get(eid, -1), chunk_id, source]
                else:
                    row[0] += hits
                self._entity_df[eid] += 1
                self._entity_chunks[eid].append((pid, chunk_id, source, hits))
                if eid not in work_ids:
                    self._parent_hits[parent][eid] += hits
            parent_text = chunk.get("parent_text") or text
            self._parent_text.setdefault(parent, parent_text)
            self._parent_anchor.setdefault(parent, (pid, chunk_id, source, text[:160]))
            if n % 2000 == 0:
                log(f"🕸 扫描进度 {n}/{len(self.rows)}（提及 {len(self._mentions)}）")
        log(f"🕸 提及扫描完成: {len(self._mentions)} 条 entity×chunk（{len(self._entity_df)} 个实体命中）")

    # ── 3. 关系：共现边 + 线索词边（都带 evidence） ──
    def _relations(self, automaton):
        work_ids = {ent.eid for ent in self._entity_by_id.values() if ent.kind == "work"}
        pair_weight: Counter = Counter()
        pair_anchor: dict[tuple[str, str], tuple] = {}
        for parent, counter in self._parent_hits.items():
            top = [eid for eid, _hits in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
                   if eid not in work_ids][:10]
            anchor = self._parent_anchor.get(parent, (0, "", "", ""))
            for i in range(len(top)):
                for j in range(i + 1, len(top)):
                    a, b = sorted((top[i], top[j]))
                    pair_weight[(a, b)] += 1
                    pair_anchor.setdefault((a, b), anchor)

        cue_weight: Counter = Counter()
        cue_anchor: dict[tuple[str, str, str], tuple] = {}
        for parent, text in self._parent_text.items():
            anchor = self._parent_anchor.get(parent, (0, "", "", ""))
            emitted = 0
            for sentence in _GRAPH_SENTENCE_RE.split(text):
                if len(sentence) < 6:
                    continue
                spans = [sp for sp in _graph_spans(sentence, automaton) if sp[2] not in work_ids]
                if len(spans) < 2:
                    continue
                ordered = []
                seen = set()
                for start, end, eid, _surface in sorted(spans, key=lambda sp: sp[0]):
                    if eid not in seen:
                        seen.add(eid)
                        ordered.append((start, end, eid))
                for cue in _GRAPH_CUES:
                    pos = sentence.find(cue)
                    if pos < 0:
                        continue
                    left = [eid for start, end, eid in ordered if end <= pos]
                    right = [eid for start, end, eid in ordered if start >= pos + len(cue)]
                    if not left or not right:
                        continue
                    key = (left[-1], right[0], cue)   # (head, tail, kind) —— 三元的顺序别再动
                    if key[0] == key[1]:
                        continue
                    cue_weight[key] += 1
                    cue_anchor.setdefault(key, (*anchor, sentence[:160]))
                    emitted += 1
                    if emitted >= 12:
                        break
                if emitted >= 12:
                    break

        relations = []
        for (a, b), weight in pair_weight.items():
            if weight >= self.min_pair_weight:
                anchor = pair_anchor.get((a, b), (0, "", "", ""))
                relations.append((a, b, "共现", int(weight), anchor[1], anchor[2], anchor[3]))
        for (a, b, rel_kind), weight in cue_weight.items():
            anchor = cue_anchor.get((a, b, rel_kind), (0, "", "", "", ""))
            relations.append((a, b, rel_kind, int(weight), anchor[1], anchor[2],
                              anchor[4] if len(anchor) > 4 else anchor[3]))
        log(f"🕸 关系: {len(relations)} 条（共现 {sum(1 for r in relations if r[2] == '共现')} + 线索词 {sum(1 for r in relations if r[2] != '共现')}）")
        return relations

    # ── 4. 社区：邻域切分 + 抽取式摘要（不调用 LLM） ──
    def _communities(self, relations):
        adjacency: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for head, tail, _kind, weight, *_rest in relations:
            if head == tail:
                continue
            adjacency[head][tail] += weight
            adjacency[tail][head] += weight
        comps = _graph_communities(adjacency, max_communities=self.max_communities)
        communities = []
        for comp in comps:
            score: Counter = Counter()
            for eid in comp:
                for pid, _chunk_id, _source, hits in self._entity_chunks.get(eid, ())[:200]:
                    score[pid] += hits
            ranked = [pid for pid, _s in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))]
            reps, seen_sources = [], set()
            for pid in ranked:
                chunk = self.chunk_by_pid.get(pid)
                if chunk is None:
                    continue
                source = _source_of(chunk)
                if source in seen_sources:
                    continue
                seen_sources.add(source)
                reps.append(pid)
                if len(reps) >= 8:
                    break
            if not reps:
                continue
            names = [self._entity_by_id[eid].name for eid in sorted(comp, key=lambda e: (-len(adjacency[e]), e))[:6]]
            sources = []
            for pid in reps:
                source = _source_of(self.chunk_by_pid[pid])
                if source and source not in sources:
                    sources.append(source)
            snippet = (self.chunk_by_pid[reps[0]].get("child_text") or "").strip().replace("\n", " ")[:80]
            summary = "；".join(names) + "。" + ("相关文献：" + "、".join(sources[:3]) + "。" if sources else "") + snippet
            cid = "c_" + hashlib.sha1(",".join(sorted(comp)).encode("utf-8")).hexdigest()[:10]
            communities.append({"id": cid, "size": len(comp), "summary": summary,
                                "entity_ids": comp, "point_ids": reps})
        log(f"🕸 社区: {len(communities)} 个（最大 {max((c['size'] for c in communities), default=0)} 个实体）")
        return communities

    def build_parts(self):
        """只算不落盘：实体/关系/社区。SQLite 与 Kùzu 写入共用同一份产物。"""
        entities, by_surface = self._prepare_entities()
        automaton = self._automaton(entities, by_surface)
        self._scan(automaton)
        relations = self._relations(automaton)
        communities = self._communities(relations)
        return entities, relations, communities

    def _manifest(self, entities, relations, communities):
        chunk_fp = self.meta.get("fingerprint") or ""
        try:
            with open(self.aliases_path, "rb") as fh:
                aliases_fp = hashlib.sha256(fh.read()).hexdigest()[:16]
        except OSError:
            aliases_fp = "<unavailable>"
        code_fp = _graph_code_fp()
        build_id = hashlib.sha256(
            f"{chunk_fp}|{aliases_fp}|{code_fp}|{GRAPH_DB_VERSION}|{self.min_pair_weight}|"
            f"{self.max_communities}|{self.include_titles}|{len(self.rows)}|"
            f"{GRAPH_BUILD_MINE_MIN}|{GRAPH_BUILD_MINE_LIMIT}".encode("utf-8")
        ).hexdigest()[:16]
        stats = {
            "entities": len(entities),
            "mentions": len(self._mentions),
            "relations": len(relations),
            "communities": len(communities),
            "chunks": len(self.rows),
        }
        return {
            "graph_manifest_version": GRAPH_DB_VERSION,
            "build_id": build_id,
            "built_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "chunk_fingerprint": chunk_fp,
            "aliases_fingerprint": aliases_fp,
            "code_fingerprint": code_fp,
            "storage": "kuzu",
            "params": {"min_pair_weight": self.min_pair_weight,
                       "max_communities": self.max_communities,
                       "include_titles": self.include_titles},
            **stats,
        }

    def build_kuzu(self):
        """写 Kùzu 单文件图库：外部嵌入式组件，无 HTTP 服务、无 SQLite 查询层。"""
        import csv
        import shutil
        import tempfile

        kuzu = _kuzu()
        started = time.perf_counter()
        entities, relations, communities = self.build_parts()
        meta = self._manifest(entities, relations, communities)
        tmp = GRAPH_DB + f".tmp-{os.getpid()}"
        with contextlib.suppress(OSError):
            os.remove(tmp)
        db = kuzu.Database(tmp)
        conn = kuzu.Connection(db)
        work = None
        try:
            for ddl in (
                "CREATE NODE TABLE Entity(id STRING, name STRING, kind STRING, surfaces STRING, df INT64, degree INT64, PRIMARY KEY(id))",
                "CREATE NODE TABLE Chunk(id INT64, source STRING, PRIMARY KEY(id))",
                "CREATE NODE TABLE Community(id STRING, summary STRING, size INT64, entity_ids STRING, point_ids STRING, PRIMARY KEY(id))",
                "CREATE NODE TABLE Meta(key STRING, value STRING, PRIMARY KEY(key))",
                "CREATE REL TABLE MENTIONS(FROM Entity TO Chunk, hits INT64, first_pos INT64)",
                "CREATE REL TABLE RELATES(FROM Entity TO Entity, kind STRING, weight INT64, source STRING, evidence STRING)",
                "CREATE REL TABLE IN_COMMUNITY(FROM Community TO Entity)",
            ):
                conn.execute(ddl)
            work = tempfile.mkdtemp(prefix="rag_kuzu_")

            def _csv(name, header, rows):
                path = os.path.join(work, name)
                with open(path, "w", newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    writer.writerow(header)
                    writer.writerows(rows)
                return path

            def _clean(value):
                return str(value or "").replace("\n", " ").replace("\r", " ")

            degree = Counter()
            for rel in relations:
                degree[rel[0]] += 1
                degree[rel[1]] += 1
            ent_csv = _csv("entities.csv",
                           ["id", "name", "kind", "surfaces", "df", "degree"],
                           [[e.eid, e.name, e.kind, json.dumps(list(e.surfaces), ensure_ascii=False),
                             int(self._entity_df.get(e.eid, 0)), int(degree.get(e.eid, 0))] for e in entities])
            chunk_src = {}
            for (eid, pid), row in self._mentions.items():
                chunk_src.setdefault(pid, row[3] if len(row) > 3 else "")
            chunk_csv = _csv("chunks.csv", ["id", "source"],
                             [[int(pid), _clean(src)] for pid, src in chunk_src.items()])
            mention_csv = _csv("mentions.csv", ["from", "to", "hits", "first_pos"],
                               [[eid, int(pid), int(row[0]), int(row[1])]
                                for (eid, pid), row in self._mentions.items()])
            rel_csv = _csv("relations.csv",
                           ["from", "to", "kind", "weight", "source", "evidence"],
                           [[rel[0], rel[1], rel[2], int(rel[3]),
                             _clean(rel[4] if len(rel) > 4 else ""),
                             _clean(rel[6] if len(rel) > 6 else (rel[5] if len(rel) > 5 else ""))]
                            for rel in relations])
            comm_rows, inc_rows = [], []
            for community in communities:
                comm_rows.append([community["id"], _clean(community["summary"]), int(community["size"]),
                                  json.dumps(community["entity_ids"], ensure_ascii=False),
                                  json.dumps(community["point_ids"], ensure_ascii=False)])
                for eid in community["entity_ids"]:
                    inc_rows.append([community["id"], eid])
            comm_csv = _csv("communities.csv", ["id", "summary", "size", "entity_ids", "point_ids"], comm_rows)
            inc_csv = _csv("in_community.csv", ["from", "to"], inc_rows)
            meta_csv = _csv("meta.csv", ["key", "value"],
                            [[k, json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v]
                             for k, v in meta.items()])
            for table, path in (("Entity", ent_csv), ("Chunk", chunk_csv), ("Community", comm_csv),
                                ("Meta", meta_csv), ("MENTIONS", mention_csv),
                                ("RELATES", rel_csv), ("IN_COMMUNITY", inc_csv)):
                conn.execute(f"COPY {table} FROM '{path}' (HEADER=true, PARALLEL=false)")
        finally:
            with contextlib.suppress(Exception):
                conn.close()
            with contextlib.suppress(Exception):
                db.close()
            if work:
                shutil.rmtree(work, ignore_errors=True)
        os.replace(tmp, GRAPH_DB)
        _write_json_atomic(GRAPH_MANIFEST_JSON, meta, indent=2)
        elapsed = time.perf_counter() - started
        log(
            f"🕸 Kùzu 图库完成: {meta['entities']} 实体 / {meta['mentions']} 提及 / "
            f"{meta['relations']} 关系 / {meta['communities']} 社区，"
            f"耗时 {elapsed:.1f}s，产物 {GRAPH_DB}（build {meta['build_id']}）"
        )
        return meta


class _KuzuGraphBackend:
    """Kùzu 嵌入式图库：只读连接 + 与旧 SQLite 后端同形的 plan/rank。

    没有 HTTP 服务、没有自写图服务进程；Kùzu 是外部组件，随应用进程打开单文件。
    Streamlit 多会话线程共用一把 RLock（查询毫秒级）；图构建后需重启应用重新打开。
    """

    def __init__(self, path, meta, entities, automaton, db, conn):
        self.path = path
        self._meta = meta
        self._entities = entities
        self._ac = automaton
        self._db = db
        self._conn = conn
        self._lock = threading.RLock()
        self._breaker = _GraphBreaker()
        self._communities = None
        self.epoch = str(meta.get("build_id") or "")
        self._n_chunks = int(meta.get("chunks") or 0)

    @classmethod
    def open(cls, path=None):
        path = path or GRAPH_DB
        if not os.path.exists(path):
            return None
        try:
            with open(GRAPH_MANIFEST_JSON, encoding="utf-8") as fh:
                meta = json.load(fh)
        except (OSError, ValueError):
            meta = {}
        db = conn = None
        ok = False
        try:
            kuzu = _kuzu()
            # 只读打开：允许多个 CLI/评估进程与应用并发读；graph-build 写临时文件后原子替换。
            db = kuzu.Database(path, read_only=True)
            conn = kuzu.Connection(db)
            rows = []
            res = conn.execute("MATCH (m:Meta) RETURN m.key, m.value")
            while res.has_next():
                rows.append(res.get_next())
            db_meta = {str(k): str(v) for k, v in rows}
            if not meta:
                meta = db_meta
            version = int(meta.get("graph_manifest_version") or db_meta.get("graph_manifest_version") or 0)
            if version != GRAPH_DB_VERSION:
                log(f"❌ Graph Kùzu 版本 {version} ≠ {GRAPH_DB_VERSION}；重跑 graph-build")
                return None
            if int(db_meta.get("graph_manifest_version") or 0) != version:
                log("❌ Graph Kùzu Meta 版本与 manifest 不一致；重跑 graph-build")
                return None
            for key in ("build_id", "chunk_fingerprint", "code_fingerprint", "aliases_fingerprint"):
                mv, dv = meta.get(key), db_meta.get(key)
                if mv is not None and dv is not None and str(mv) != str(dv):
                    log(f"❌ Graph Kùzu Meta {key} 与 manifest 不一致；重跑 graph-build")
                    return None
            current = chunks_meta_read()
            current_fp = (current or {}).get("fingerprint")
            if not current_fp:
                log("❌ 缺少分块指纹，Graph 必选，拒绝加载")
                return None
            if str(meta.get("chunk_fingerprint") or "") != str(current_fp):
                log("❌ Graph 与当前分块不同代；重跑 graph-build")
                return None
            current_code = _graph_code_fp()
            if str(meta.get("code_fingerprint") or "") != current_code:
                log("❌ Graph 代码指纹不符；重跑 graph-build")
                return None
            try:
                with open(ALIASES_FILE, "rb") as fh:
                    current_aliases = hashlib.sha256(fh.read()).hexdigest()[:16]
            except OSError:
                current_aliases = "<unavailable>"
            if str(meta.get("aliases_fingerprint") or "") != current_aliases:
                log("❌ Graph 别名指纹不符；重跑 graph-build")
                return None
            entities = {}
            res = conn.execute("MATCH (e:Entity) RETURN e.id, e.name, e.kind, e.surfaces, e.df, e.degree")
            while res.has_next():
                row = res.get_next()
                entities[str(row[0])] = {
                    "name": str(row[1]), "kind": str(row[2]),
                    "surfaces": tuple(json.loads(row[3] or "[]")),
                    "df": int(row[4] or 0), "degree": int(row[5] or 0),
                }
            import ahocorasick
            automaton = ahocorasick.Automaton()
            for eid, info in entities.items():
                for surface in info["surfaces"]:
                    if surface:
                        automaton.add_word(surface, (surface, eid))
            automaton.make_automaton()
            backend = cls(path, meta, entities, automaton, db, conn)
            ok = True
            log(f"🕸 Kùzu 图已加载: {len(entities)} 实体 / {int(meta.get('relations') or 0)} 关系 / "
                f"{int(meta.get('communities') or 0)} 社区（build {backend.epoch[:8]}）")
            return backend
        except Exception as exc:
            with contextlib.suppress(Exception):
                if conn is not None:
                    conn.close()
            with contextlib.suppress(Exception):
                if db is not None:
                    db.close()
            log(f"❌ Kùzu 图加载失败（{type(exc).__name__}: {exc}）")
            return None
        finally:
            # 版本/指纹不匹配的早退分支也走这里：显式关连接，不靠 CPython 析构。
            if not ok:
                with contextlib.suppress(Exception):
                    if conn is not None:
                        conn.close()
                with contextlib.suppress(Exception):
                    if db is not None:
                        db.close()

    def close(self):
        with self._lock:
            with contextlib.suppress(Exception):
                if self._conn is not None:
                    self._conn.close()
            with contextlib.suppress(Exception):
                if self._db is not None:
                    self._db.close()
            self._conn = None
            self._db = None

    def stats_line(self):
        return (f"kuzu:{os.path.basename(self.path)} · {len(self._entities)} 实体 / "
                f"{int(self._meta.get('relations') or 0)} 关系 / "
                f"{int(self._meta.get('communities') or 0)} 社区 · {self.epoch[:8]}")

    def _rows(self, sql, params=None):
        res = self._conn.execute(sql, params or {})
        out = []
        while res.has_next():
            out.append(res.get_next())
        return out

    def plan(self, query, source=None):
        if not query or not query.strip():
            return None
        if not self._breaker.allow():
            return None
        entities = self._match_entities(query)
        global_query = any(cue in query for cue in _GRAPH_GLOBAL_CUES)
        if not entities and not global_query:
            return None
        mode = "hybrid" if entities and global_query else ("global" if global_query else "local")
        return _GraphPlan(mode, query, tuple(entities), source)

    def _match_entities(self, query):
        out, seen = [], set()
        for _start, _end, eid, surface in _graph_spans(query, self._ac):
            if eid in seen:
                continue
            seen.add(eid)
            out.append((eid, min(2.0, 1.0 + 0.12 * len(surface))))
            if len(out) >= GRAPH_MAX_ENTITIES:
                break
        return out

    def _idf(self, eid):
        info = self._entities.get(eid)
        if not info:
            return 0.0
        n = max(1, self._n_chunks)
        df = max(1, info["df"])
        value = math.log(1.0 + n / df)
        if df / n > GRAPH_MAX_DF_RATIO:
            value *= 0.2
        return max(0.15, min(3.0, value))

    def _deadline(self, deadline):
        if time.perf_counter() > deadline:
            raise _GraphTimeout(f"Graph 通道超时（>{GRAPH_TIMEOUT_MS}ms）")

    def _rank_local(self, plan, deadline):
        scores: dict[int, float] = defaultdict(float)
        via: dict[int, str] = {}
        used = []
        for eid, query_weight in plan.entities:
            self._deadline(deadline)
            info = self._entities.get(eid)
            if not info:
                continue
            used.append({"id": eid, "name": info["name"], "type": info["kind"], "df": info["df"]})
            idf = self._idf(eid)
            sql = ("MATCH (e:Entity {id:$eid})-[m:MENTIONS]->(c:Chunk) "
                   + ("WHERE c.source=$source " if plan.source else "")
                   + "RETURN c.id, m.hits ORDER BY m.hits DESC LIMIT 40")
            params = {"eid": eid}
            if plan.source:
                params["source"] = plan.source
            for point_id, hits in self._rows(sql, params):
                scores[int(point_id)] += query_weight * idf * (1.0 + 0.25 * min(int(hits), 4))
                via.setdefault(int(point_id), f"entity:{info['name']}")
            neighbors = self._rows(
                "MATCH (e:Entity {id:$eid})-[r:RELATES]-(n:Entity) "
                "RETURN n.id, max(r.weight) AS w ORDER BY w DESC LIMIT 8",
                {"eid": eid},
            )
            for nb, weight in neighbors:
                self._deadline(deadline)
                neighbor = self._entities.get(str(nb))
                if not neighbor:
                    continue
                neighbor_idf = self._idf(str(nb))
                sql2 = ("MATCH (n:Entity {id:$nb})-[m:MENTIONS]->(c:Chunk) "
                        + ("WHERE c.source=$source " if plan.source else "")
                        + "RETURN c.id, m.hits ORDER BY m.hits DESC LIMIT 12")
                params2 = {"nb": str(nb)}
                if plan.source:
                    params2["source"] = plan.source
                for point_id, hits in self._rows(sql2, params2):
                    scores[int(point_id)] += 0.35 * query_weight * neighbor_idf * min(1.5, float(weight) / 3.0)
                    via.setdefault(int(point_id), f"hop:{info['name']}->{neighbor['name']}")
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:GRAPH_TOP_K]
        return [_GraphHit(pid, score, via.get(pid, "graph")) for pid, score in ranked], used

    def _ensure_communities(self):
        if self._communities is not None:
            return self._communities
        with self._lock:
            if self._communities is not None:
                return self._communities
            out = []
            for cid, summary, entity_ids, point_ids in self._rows(
                    "MATCH (c:Community) RETURN c.id, c.summary, c.entity_ids, c.point_ids ORDER BY c.size DESC"):
                ids = json.loads(entity_ids or "[]")
                names = tuple(self._entities[eid]["name"] for eid in ids if eid in self._entities)
                bigrams = _graph_bigrams(summary)
                norm = math.sqrt(sum(v * v for v in bigrams.values())) if bigrams else 0.0
                out.append(_GraphCommunity(str(cid), str(summary), tuple(json.loads(point_ids or "[]")), names, bigrams, norm))
            self._communities = tuple(out)
            return self._communities

    def _rank_global(self, plan, deadline):
        communities = self._ensure_communities()
        query_bigrams = _graph_bigrams(plan.query)
        query_norm = math.sqrt(sum(v * v for v in query_bigrams.values())) if query_bigrams else 0.0
        if not query_bigrams or not query_norm:
            return [], []
        scored = []
        for community in communities:
            self._deadline(deadline)
            dot = sum(v * community.bigrams.get(k, 0) for k, v in query_bigrams.items())
            cosine = dot / (query_norm * community.norm) if community.norm else 0.0
            overlap = sum(1 for name in community.entity_names if name and name in plan.query)
            score = cosine + 0.08 * overlap
            if score > 0.02:
                scored.append((score, community))
        scored.sort(key=lambda kv: (-kv[0], kv[1].cid))
        top = scored[:3]
        hits = []
        pools = [list(community.point_ids) for _score, community in top]
        # 轮转取点：top 社区轮流各取一条，凑满 GRAPH_TOP_K 即停。
        # **progressed 是必须的终止条件（2026-11-22 实测修复）**：pools 是"列表的列表"，
        # 每轮只是把内层 list 取空，pools 本身永远非空 —— 一旦 top-3 社区的点位加起来
        # 不足 GRAPH_TOP_K（小社区/长尾查询很常见），旧写法 while 条件恒真、for 里全部
        # continue，于是进程 100% CPU 死转、永不检查 deadline、整轮检索被它拖死
        # （实测：一次"这个知识库讲的是什么"卡死 3 分钟以上，页面零输出；faulthandler
        #  栈落在本行）。取空即返回已凑到的条数，排序语义与旧实现逐条一致。
        progressed = True
        while pools and progressed and len(hits) < GRAPH_TOP_K:
            progressed = False
            for (score, community), pool in zip(top, pools):
                if not pool:
                    continue
                hits.append(_GraphHit(pool.pop(0), score, f"community:{community.cid}"))
                progressed = True
                if len(hits) >= GRAPH_TOP_K:
                    break
        used = [{"id": c.cid, "summary": c.summary[:120], "score": round(s, 3)} for s, c in top]
        return hits, used

    @staticmethod
    def _merge(local_hits, global_hits):
        merged, seen = [], set()
        for hit in local_hits:
            if hit.point_id not in seen:
                seen.add(hit.point_id)
                merged.append(hit)
        for hit in global_hits:
            if hit.point_id not in seen:
                seen.add(hit.point_id)
                merged.append(_GraphHit(hit.point_id, hit.score * 0.8, hit.via))
        return merged[:GRAPH_TOP_K]

    def rank(self, plan):
        started = time.perf_counter()
        deadline = started + GRAPH_TIMEOUT_MS / 1000.0
        try:
            with self._lock:
                local_hits, used_entities = ([], []) if plan.mode == "global" else self._rank_local(plan, deadline)
                global_hits, used_communities = ([], []) if plan.mode == "local" else self._rank_global(plan, deadline)
            hits = self._merge(local_hits, global_hits)
            self._breaker.ok()
            return _GraphRanking(plan.mode, tuple(hits), tuple(used_entities), tuple(used_communities),
                                 round((time.perf_counter() - started) * 1000, 2))
        except _GraphTimeout as exc:
            tripped = self._breaker.fail()
            message = str(exc) + (f"（熔断 {GRAPH_BREAKER_COOLDOWN_S}s）" if tripped else "")
            log(f"⚠️  Kùzu 图通道超时: {message}")
            return _GraphRanking(plan.mode, error=message,
                                 elapsed_ms=round((time.perf_counter() - started) * 1000, 2))
        except Exception as exc:
            tripped = self._breaker.fail()
            message = f"{type(exc).__name__}: {exc}"
            if tripped:
                message += f"（熔断 {GRAPH_BREAKER_COOLDOWN_S}s）"
            log(f"⚠️  Kùzu 图通道失败: {message}")
            return _GraphRanking(plan.mode, error=message,
                                 elapsed_ms=round((time.perf_counter() - started) * 1000, 2))


# ── Graph 错误类型（Kùzu 嵌入式；无 HTTP 客户端/服务）──────────────────────────
class GraphUnavailableError(RuntimeError):
    """Graph 图库不可用/图过期/查询失败——strict 模式下必须让本轮失败。"""


_GRAPH_BACKEND: _KuzuGraphBackend | None = None
_GRAPH_BACKEND_LOCK = threading.Lock()


def _graph_backend():
    """进程级 Kùzu 图后端单例；缺失/异代直接抛 GraphUnavailableError。

    Graph 是**必选**第三路（2026-11-22 定稿）：没有"可选图 / 返回 None"的档位——旧签名
    的 require 形参从未被读过（vulture 100% 置信），而 4 个调用点写着 require=True、
    上方注释又说"缺席返回 None"，三种说法互相矛盾。删掉形参，语义只剩一条：
    拿不到图就是本轮失败。
    """
    global _GRAPH_BACKEND
    if _GRAPH_BACKEND is not None:
        return _GRAPH_BACKEND
    with _GRAPH_BACKEND_LOCK:
        if _GRAPH_BACKEND is not None:
            return _GRAPH_BACKEND
        backend = _KuzuGraphBackend.open()
        if backend is None:
            raise GraphUnavailableError(
                f"Graph Kùzu 图库不可用（{GRAPH_DB}）：先运行 python chatbot.py graph-build"
            )
        _GRAPH_BACKEND = backend
        log(f"🕸 Kùzu 图后端已连接: {backend.stats_line()}")
        return backend


def _graph_reset():
    """测试/重建用：丢掉客户端；下次 _graph_backend() 重新握手。"""
    global _GRAPH_BACKEND
    with _GRAPH_BACKEND_LOCK:
        if _GRAPH_BACKEND is not None:
            _GRAPH_BACKEND.close()
        _GRAPH_BACKEND = None


def confidence_signal(scores, sources=None):
    """检索分数概览：只统计、不判定（不产生拒答）。"""
    vals = [float(s) for s in scores]
    n_sources = len({s for s in (sources or []) if s}) if sources is not None else None
    if not vals:
        return {"top": None, "median_rest": None, "spread": None, "ratio": None, "mean": None, "min": None, "n": 0, "n_sources": n_sources}
    top = max(vals)
    rest = sorted(vals)[:-1]
    if rest:
        mid = len(rest) // 2
        median_rest = (rest[mid] if len(rest) % 2 else (rest[mid - 1] + rest[mid]) / 2)
    else:
        median_rest = top
    spread = top - median_rest
    mean = sum(vals) / len(vals)
    return { "top": top, "median_rest": median_rest, "spread": spread, "ratio": spread / (abs(top) + 1.0), "mean": mean, "min": min(vals), "n": len(vals), "n_sources": n_sources }


def results_confidence(results):
    return confidence_signal( [r.get("rerank_score") for r in results], [_source_of(r) for r in results], )


def resolve_collection_name(client, *, strict=False):
    """别名 → 本次该用的集合名。strict=True 时**禁止降级**：调用方是 sparse 这类原地写
    路径 —— get_aliases 瞬时故障降级成"直读物理名"后，若本轮间别名已指向重建后的新
    集合，update_vectors 会打在旧集合上产生混合态（与 INDEX_LOCK 注释描述的失效原型
    一致）。写路径拿不到目标就该立刻失败，而不是按猜测继续写。"""
    if not USE_COLLECTION_ALIAS:
        return COLLECTION_NAME
    state = _state_ref()
    # 正缓存：别名解析成功后记住结果（缓存的是别名字符串本身，Qdrant 查询时再路由到
    # 当前集合 —— reindex 切别名自动跟随，无旧集合坑）。只缓存成功，失败每次重试，
    # 且把"本次处于降级"记到 state：调用方（cmd_stages/probe）据它对外告警，
    # 避免"看起来正常、实际在直读旧集合"的静默状态。
    if state.alias_resolved.get("name"):
        return state.alias_resolved["name"]
    try:
        aliases = client.get_aliases().aliases
    except Exception as exc:
        if strict:
            raise RuntimeError(
                f"别名 {COLLECTION_ALIAS} 目标读取失败（{type(exc).__name__}: {exc}）——"
                "sparse 是原地写路径（update_vectors + 指纹回写都要落在别名目标上），"
                "别名目标未知时禁止按猜测的物理集合名继续。恢复 Qdrant 后重跑。"
            ) from None
        state.alias_degraded = True
        log(f"⚠️  读取集合别名失败，回退直接访问 {COLLECTION_NAME}: {exc}")
        return COLLECTION_NAME
    names = {a.alias_name for a in aliases}
    if COLLECTION_ALIAS in names:
        state.alias_resolved["name"] = COLLECTION_ALIAS
        state.alias_degraded = False
        return COLLECTION_ALIAS
    if strict:
        raise RuntimeError(
            f"别名 {COLLECTION_ALIAS} 不存在，物理名 {COLLECTION_NAME} 不一定是检索目标"
            "—— sparse 是原地写路径，禁止在目标未知时按猜测继续（先跑 index 重建别名）。"
        )
    state.alias_degraded = True
    return COLLECTION_NAME


# ── 生成装配：上下文、预算、裁剪 ──
# 资料是否带编号与来源：带编号时模型能按 [n] 引用，客户端能把 [n] 回指到资料清单
# （资料行 [n] 与这里的 n 同源，都出自 _context_formatter 的枚举）；来源名还让模型能判断这条资料与提问是否
# 同域。关掉即回到"纯 parent_text"旧行为。
CONTEXT_LABELS = env_bool("RAG_CONTEXT_LABELS", True)
# 资料边界标签（与编号/来源正交）：每条资料包一层 <document>…</document>。资料消息与
# 本轮提问同为 user 角色，全裸模式（LABELS=0 且不发 system）下资料正文里的祈使句
# （"请听我说"之类）会被模型当成对它的指令——标签是"这是数据不是指令"的唯一防线。
# 要连标签也裸掉（回到纯拼接）设 RAG_CONTEXT_TAGS=0。
CONTEXT_TAGS = env_bool("RAG_CONTEXT_TAGS", True)
# 资料元数据：以**结构化标签**给出（模型最易解析的形式）——
#   <document index="1" source="书一" id="a1" chunk="3/12" score="0.91">
#   正文……
#   </document>
# 属性名固定英文、值一律转义，缺字段即省略该属性。与 RAG_CONTEXT_LABELS / RAG_CONTEXT_TAGS
# 的关系：META=1 时以这个「带属性的 <document>」输出并**接管包裹**（不再看 TAGS/LABELS）；
# META=0 时才回到 LABELS（[n]（来源）标头）与 TAGS（裸 <document> 包裹）的旧行为。
CONTEXT_META = env_bool("RAG_CONTEXT_META", True)


def _context_meta_open_tag(i, r, source):
    """单条资料的结构化开始标签：<document index=.. source=.. id=.. chunk=.. score=..>。

    属性值走 quoteattr（正确转义引号/&/<），来源名或 id 里含特殊字符也不会破坏结构。
    缺字段省略对应属性；index 恒有（资料清单/引用回指靠它）。
    """
    from xml.sax.saxutils import quoteattr
    attrs = [("index", str(i))]
    if source:
        attrs.append(("source", str(source)))
    if r.get("id"):
        attrs.append(("id", str(r.get("id"))))
    ci, ct = r.get("chunk_index"), r.get("total_chunks")
    if ct:
        attrs.append(("chunk", f"{int(ci or 0) + 1}/{int(ct)}"))
    score = r.get("rerank_score")
    if score is not None:
        attrs.append(("score", f"{float(score):.2f}"))
    return "<document " + " ".join(f"{k}={quoteattr(v)}" for k, v in attrs) + ">"


# ── 表驱动：上下文资料格式（meta / labels / tags / plain 四种策略）──
def _context_head(i, source):
    return f"[{i}]" + (f"（{SOURCE_LABEL}：{source}）" if source else "")


def _format_context_meta(i, r, source):
    # 结构化档：一条资料 = 一个带属性 <document> 块，元数据与正文同处一个元素。
    text = r.get("parent_text") or ""
    return f"{_context_meta_open_tag(i, r, source)}\n{text}\n</document>"


def _format_context_labels(i, r, source):
    text = r.get("parent_text") or ""
    return "\n".join(part for part in (_context_head(i, source), text) if part)


def _format_context_tags(i, r, source):
    text = r.get("parent_text") or ""
    head = _context_head(i, source) if CONTEXT_LABELS else ""
    body = "\n".join(part for part in (head, text) if part)
    return f"<document>\n{body}\n</document>"


def _format_context_plain(i, r, _source):
    return r.get("parent_text") or ""


_CONTEXT_FORMATTERS = {
    "meta": _format_context_meta,
    "labels": _format_context_labels,
    "tags": _format_context_tags,
    "plain": _format_context_plain,
}


def _context_formatter():
    """按配置选一个 formatter：META 优先（接管 labels/tags），否则 tags > labels > plain。"""
    if CONTEXT_META:
        return _CONTEXT_FORMATTERS["meta"]
    if CONTEXT_TAGS:
        return _CONTEXT_FORMATTERS["tags"]
    if CONTEXT_LABELS:
        return _CONTEXT_FORMATTERS["labels"]
    return _CONTEXT_FORMATTERS["plain"]


def context_blocks(results):
    """按检索顺序返回每一条资料的独立块（与资料装配的拼接单元一致）。

    独立成块是为了让生成侧按**整条资料**从尾部让位：截掉哪几条，sources 就只报哪几条，
    诊断不会比模型实际看到的多。格式由 _CONTEXT_FORMATTERS 表选择，不再在循环里堆 if。
    """
    if not results:
        return []
    formatter = _context_formatter()
    return [formatter(i, r, _source_of(r)) for i, r in enumerate(results, 1)]


# （已删除）context_sources()：旧「来源清单行构造器」（response-era steps.context_sources
# 的行形态），响应改 stream event 后零调用——上面的 context_blocks/_context_formatter 路
# 是其活体替代。2026-11-17 死码复审删除。


# 不发 system：system prompt 已整体移除，恒为空字符串（原回答规则与领域身份句不再可配）。
# 检索资料**恒以 user 角色**随本轮提问发出：RAG_CONTEXT_ROLE 已删除，不再有"资料寄生成
# system"的入口（README「核心不变量：资料不寄生 system」）。
RAG_USE_CONTEXT = env_bool("RAG_USE_CONTEXT", True)

# 多轮检索改写（2026-11-10 定档）：检索永远只见本轮原始 query，历史只进生成——第二轮
# "那它呢？"单独进召回时指代无对象。手标对拍实测（evalsets/multi_turn.sample.jsonl +
# `evaluate --compare-rewrite`）：gold 改写上限 ΔRecall@5 来源层 +0.45~0.55、父块层
# +0.30~0.40、块层 +0.20~0.25 → 改写值得做。改写器复用生成模型：把「最近 N 轮 + 本轮
# 问」合成一条独立完整查询再进召回。
# 约束：仅 history>0 时触发（首轮零开销）；失败**永不阻断本轮**——改写是增收益位不是
# 可靠性依赖，崩了就退回原查询继续检索（只告警）；无重试（与生成侧同一哲学）
# 单次串行小请求（NUM_PARALLEL=1 下排在检索前），温度 0、输出 token 封顶。
RAG_REWRITE = env_bool("RAG_REWRITE", False)
REWRITE_MAX_TURNS = env_int_min("RAG_REWRITE_MAX_TURNS", 3, 1)      # 进改写上下文的最大完整轮数（user+assistant 各记一条）
REWRITE_MAX_TOKENS = env_int_min("RAG_REWRITE_MAX_TOKENS", 96, 8)   # 改写输出的 token 上界（一行查询够用）
REWRITE_TURN_CLIP_CHARS = 600   # 每条历史消息在改写上下文里最多保留的字符：防超长历史把改写 prompt 撑爆


# 下限 0：负值会让输入上界 I = 动态窗口 - RESERVE **超过真实窗口**（plan_generation 的
# 交叉校验只拦 I ≤ 0，拦不住"上界比窗口还大"），装配于是把超长 prompt 发出去，由服务端
# 移位悄悄丢前文。窗口本身由 model_context_window() 动态解析，这里只留模板 token 的余量。
GEN_INPUT_RESERVE = env_int_min("RAG_INPUT_RESERVE", 256, 0)
# 交叉校验已挪到 plan_generation（那里拿得到本轮实际 num_ctx）：import 期不再需要窗口值，
# 因此应用可以先于 Ollama 就绪启动，首次生成时再动态解析模型窗口。
# 生成历史的硬上限（token）：把"历史最多塞多少"从窗口余量里独立出来。
# 0=不设上限（行为与不带该配置完全一致，只受窗口余量约束）。
# 生效形式是 min(窗口余量, 本上限)：本上限只做第二道、更严的约束，永不越过窗口安全边界。
GEN_HISTORY_MAX_TOKENS = env_int_min("RAG_GEN_HISTORY_MAX_TOKENS", 0, 0)
# 原值"……（已按上下文预算截断）"；按全裸 prompt 配置置空：截断无痕，空内容条照旧被整条丢弃。
_TRUNCATION_MARK = ""
# 生成侧精确计数。Ollama 不暴露分词接口（/api/tokenize 恒 404），因此直接用模型自带的
# tokenizer 词表——这是"对应模型自己的方式"，与生成端同源、无需照抄任何切分规则：
#   1) RAG_GEN_TOKENIZER_PATH 指定的 tokenizer.json / HF 目录（推荐；本项目 tokenizer.json
#      由 tools/build_gen_tokenizer.py 从模型 GGUF 重建，词表/merges/切分规则均来自模型自身）；
#   2) 兜底：按 MODEL 的 Ollama manifest 定位 GGUF，用 llama-cpp-python vocab_only 分词；
#   3) 保守估算：1 字=1 token 偏高、不越界但少用窗口。
# 任一级失败只降级，不中断生成；日志如实说明用了哪一级。
GEN_TOKENIZER_PATH = os.getenv("RAG_GEN_TOKENIZER_PATH", "")
# 显式指定生成模型的 GGUF；留空则按 MODEL 自动定位。
GEN_GGUF_PATH = os.getenv("RAG_GEN_GGUF_PATH", "")
# Ollama 模型目录（manifests/ + blobs/）。容器里由镜像 OLLAMA_MODELS 指到烘焙好的
# /app/ollama_models，本地原生默认 ~/.ollama/models。
OLLAMA_MODELS_DIR = os.getenv("OLLAMA_MODELS") or os.path.expanduser("~/.ollama/models")
# 懒加载必须上锁：无锁时并发首请求会一个走"加载中=估算"、一个等完拿到真 tokenizer，
# 同一次生成装配里前后两段计数各按一套口径（预算裁剪与硬上界分叉）。缓存放 _RuntimeState：
# 预热线程/API 请求/Streamlit rerun 之间共用一个进程内的同一份。
def _find_ollama_gguf(model, models_dir=OLLAMA_MODELS_DIR):
    """按 Ollama manifest 定位 model 层的 GGUF blob。

    manifest 布局对自 Ollama registry：<models_dir>/manifests/registry.ollama.ai/library/
    <name>/<tag>；取 mediaType 以 image.model 结尾的层 digest，拼成 blobs/sha256-<digest>。
    定位失败抛异常，由调用方降级（不吞错，日志里能看到具体原因）。
    """
    name, tag = model.split(":", 1) if ":" in model else (model, "latest")
    manifest = os.path.join(models_dir, "manifests", "registry.ollama.ai", "library", name, tag)
    with open(manifest, encoding="utf-8") as fh:
        layers = json.load(fh)["layers"]
    digest = next(layer["digest"].split(":", 1)[1] for layer in layers
                  if layer["mediaType"].endswith("image.model"))
    return os.path.join(models_dir, "blobs", "sha256-" + digest)


class _LlamaCppTokenizer:
    """把 Ollama 背后的 llama.cpp 直接当 tokenizer：零切分规则、与生成端逐字节一致。

    vocab_only=True 只读词表、不加载权重张量；encode 走 llama_tokenize（与 Ollama 运行期
    同一份实现，故计数精确）。对外只暴露 encode()（与 tokenizers / transformers 对齐），
    _count_tokens 沿用同一入口。首次构造有一次性词表加载开销，故由 caller 懒加载。
    """

    def __init__(self, gguf_path):
        from llama_cpp import Llama
        self._llm = Llama(model_path=gguf_path, vocab_only=True, verbose=False)

    def encode(self, text, add_special_tokens=False):
        # add_bos=False 与 tokenizers 路径的 add_special_tokens=False 对齐：本函数按"条"计数，
        # BOS 属于整条 prompt、由服务端模板加一次，不在这里重复计。
        return self._llm.tokenize(text.encode("utf-8"), add_bos=False)


def _load_gen_tokenizer(path):
    """加载生成模型 tokenizer（官方标准件优先，所有模型通用）：

    - 文件（tokenizer.json）→ tokenizers.Tokenizer.from_file；
    - 目录：先读目录里的 tokenizer.json（tokenizers，最轻、不依赖 transformers），
      再退 transformers.AutoTokenizer（兼容 SentencePiece 等没有 tokenizer.json 的模型）。

    两者都只读模型官方的分词文件，不做任何 GGUF/词表重建；与 transformers 的完整依赖解耦。
    """
    if os.path.isfile(path):
        from tokenizers import Tokenizer
        return Tokenizer.from_file(path)
    _tj = os.path.join(path, "tokenizer.json")
    if os.path.isfile(_tj):
        try:
            from tokenizers import Tokenizer
            return Tokenizer.from_file(_tj)
        except Exception:
            pass  # 旧版 tokenizers 读不了新格式时，先试兼容副本，再走 AutoTokenizer
    _tj_legacy = os.path.join(path, "tokenizer.legacy.json")
    if os.path.isfile(_tj_legacy):
        try:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(_tj_legacy)
            log("ℹ️  官方 tokenizer 与当前 tokenizers 版本不兼容，使用兼容派生副本（同词表，计数差 ~0.006%）")
            return tok
        except Exception:
            pass
    last = None
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(path)
    except Exception as exc:
        last = exc
    try:
        from tokenizers import Tokenizer
        return Tokenizer.from_file(_tj)
    except Exception:
        raise last if last is not None else RuntimeError("tokenizer 加载失败")


def _count_tokens(tok, text):
    """统一两种返回：transformers 的 encode → list[int]；tokenizers 的 encode → Encoding。"""
    ids = tok.encode(text, add_special_tokens=False)
    if isinstance(ids, (list, tuple)):
        return len(ids)
    return len(ids.ids)


def _load_gen_tokenizer_default():
    """按优先级取生成侧 tokenizer：模型自带 tokenizer.json → GGUF llama.cpp → None（估算）。

    每一级都"加载即验证"（编一次冒烟串）：编不了就当该级失败、降级到下一级，绝不让坏
    tokenizer 挂上去导致每次调用静默出错。优先 tokenizer.json 是刻意的：它是从模型自身
    GGUF 重建的标准分词件（tools/build_gen_tokenizer.py，可重放），与生成端同源，也不依赖
    llama.cpp wheel 对新模型的支持程度。
    """
    if GEN_TOKENIZER_PATH:
        # 来源一致性校验（2026-10-24）：tokenizer.json 是派生数据；换模型后若忘记重跑
        # tools/build_gen_tokenizer.py，这里仍会指向旧模型的词表 → token 预算错算。
        # 用 meta 里记录的 GGUF sha256 与当前 MODEL 的 GGUF blob 比对（文件名即 digest，
        # 不重算 1.5GB 文件），不一致就**不用**旧 tokenizer，退回 GGUF/估算（保守安全）。
        _tok_ok = True
        if os.path.isdir(GEN_TOKENIZER_PATH):
            _meta_path = os.path.join(GEN_TOKENIZER_PATH, "tokenizer.meta.json")
            _tok_file = os.path.join(GEN_TOKENIZER_PATH, "tokenizer.json")
        else:
            _meta_path = os.path.splitext(GEN_TOKENIZER_PATH)[0] + ".meta.json"
            _tok_file = GEN_TOKENIZER_PATH
        if os.path.isfile(_tok_file) and os.path.isfile(_meta_path):
            try:
                with open(_meta_path, encoding="utf-8") as fh:
                    _tmeta = json.load(fh)
                _want = str(_tmeta.get("gguf_sha256") or "")
                _meta_model = str(_tmeta.get("model") or "").strip().lower()
                _cur_model = str(MODEL or "").strip().lower()
                _cur_gguf = GEN_GGUF_PATH
                if not _cur_gguf:
                    try:
                        _cur_gguf = _find_ollama_gguf(MODEL)
                    except Exception:
                        _cur_gguf = ""
                _cur = os.path.basename(_cur_gguf or "")
                _cur = _cur[len("sha256-"):] if _cur.startswith("sha256-") else ""
                _bad_reason = ""
                if _want and not _cur:
                    # fail-closed：meta 记了 GGUF 指纹却定位不到当前 blob —— 当前 MODEL 不在
                    # registry.ollama.ai 命名空间（HF 拉取）、OLLAMA_MODELS_DIR 配错、或
                    # GEN_GGUF_PATH 是不带 sha256- 前缀的文件名。校验**无法完成**就视作没通过
                    # （用户已确认取舍：彻底保守）——函数头承诺的"无法判断 → 退回 GGUF/估算"
                    # 不再被静默改判"通过"（sha 数字只在大概率场景中被模型名校验兜住）。
                    _bad_reason = (f"GGUF 指纹无从校验（meta 记录 {_want[:12]}…；当前 blob 未定位，"
                                   f"GEN_GGUF_PATH={GEN_GGUF_PATH or '未配置'}，ollama manifest 未命中 sha256- 前缀文件名）")
                elif _want and _cur and _want != _cur:
                    _bad_reason = f"GGUF 不一致（meta={_want[:12]}… 当前={_cur[:12]}…）"
                elif _meta_model and _cur_model and _meta_model != _cur_model:
                    _bad_reason = f"模型名不一致（meta={_meta_model!r} 当前={_cur_model!r}）"
                if _bad_reason:
                    _tok_ok = False
                    log(f"⚠️  tokenizer 与当前 MODEL 不匹配：{_bad_reason}；"
                        f"为避免 token 预算错算，改用 GGUF/估算兜底；请更新 artifacts/gen_tokenizer/ 的官方 tokenizer")
                _want_sha = str(_tmeta.get("tokenizer_sha256") or "")
                if _tok_ok and _want_sha:
                    import hashlib
                    with open(_tok_file, "rb") as _fh:
                        _got_sha = hashlib.sha256(_fh.read()).hexdigest()
                    if _want_sha != _got_sha:
                        _tok_ok = False
                        log(f"⚠️  tokenizer.json 校验失败（meta={_want_sha[:12]}… 实际={_got_sha[:12]}…），改用 GGUF/估算兜底")
            except Exception as exc:
                log(f"ℹ️  tokenizer 来源 meta 读取失败（{_meta_path}），跳过一致性校验: {type(exc).__name__}: {exc}")
        if _tok_ok:
            try:
                tok = _load_gen_tokenizer(GEN_TOKENIZER_PATH)
                _count_tokens(tok, "冒烟")
                log(f"✅ 生成 tokenizer：{GEN_TOKENIZER_PATH}（模型自带）")
                return tok
            except Exception as exc:
                log(f"⚠️  tokenizer.json 加载失败（{GEN_TOKENIZER_PATH}），尝试 GGUF 兜底: {type(exc).__name__}: {exc}")
                log("   提示：官方 tokenizer.json 需要 tokenizers>=0.21.2（requirements.txt 已锁）；"
                    "本地环境过旧时请先 pip install -r requirements.txt")
    gguf = GEN_GGUF_PATH
    if not gguf:
        try:
            gguf = _find_ollama_gguf(MODEL)
        except Exception:
            gguf = None
    if gguf and os.path.isfile(gguf):
        try:
            tok = _LlamaCppTokenizer(gguf)
            _count_tokens(tok, "冒烟")
            log(f"✅ 生成 tokenizer：llama.cpp（GGUF={gguf}）")
            return tok
        except Exception as exc:
            # 兜底失败是预期分支（wheel 对新 pre-tokenizer 支持滞后）：只降级、不打 ⚠️。
            log(f"ℹ️  GGUF 分词兜底不可用（{type(exc).__name__}: {exc}），改用估算计数")
    return None


def _get_gen_tokenizer():
    state = _state_ref()
    # 快路径无锁读引用：CPython 下属性读是原子的，tokenizer 一旦挂好就是常量，后续
    # estimate_tokens 紧循环（_cut_to_tokens 二分、message_tokens 逐条）不再每步取锁。
    # 锁只保护"首次加载"，失败（gen_tokenizer=None）仍退 lock 路径、不重试。
    tok = state.gen_tokenizer
    if tok is not None:
        return tok
    with state.gen_tokenizer_lock:
        if state.gen_tokenizer_tried:
            return state.gen_tokenizer
        state.gen_tokenizer_tried = True
        state.gen_tokenizer = _load_gen_tokenizer_default()
        return state.gen_tokenizer


def estimate_tokens(text):
    """生成侧 token 计数：配了生成模型 tokenizer 就用真值，否则用保守估算。

    所有生成装配的预算/裁剪/硬上界都只经过这一个函数，换 tokenizer 不会出现"预算按 A
    算、裁剪按 B 算"的分叉。真 tokenizer 对纯空白可能返回 0，无影响：空内容条本就被
    history_to_messages 过滤。
    """
    if not text:
        return 0
    tok = _get_gen_tokenizer()
    if tok is not None:
        return _count_tokens(tok, text)
    cjk = sum(1 for ch in text if ord(ch) >= 0x2E80)
    other = len(text) - cjk
    return cjk + (other + 3) // 4


def message_tokens(messages):
    return sum(estimate_tokens(m.get("content") or "") for m in messages)


def _truncate_history_to_budget(msgs, budget):
    """历史超预算：按**整轮**淘汰 —— 从最旧的 user 起，到下一个 user 之前，整轮**全部**丢。

    一轮 = 一条 user + 其后的所有连续 assistant（通常一条）。轮是语义最小单位：半个提问 +
    半个回答只会给模型看残句，所以历史**不做 token 级部分截断**——要么整轮留、要么整轮走。
    队首恒为 user（孤儿 assistant 单独清掉）。就地修改 msgs（调用方已持有副本）。
    返回 (丢弃条数, 是否截断, 被截断的是否 user) —— 后两者恒为 False，只为统计兼容。
    """
    total = message_tokens(msgs)
    dropped = 0
    while msgs and total > budget:
        end = 1
        while end < len(msgs) and msgs[end].get("role") != "user":
            end += 1
        for m in msgs[:end]:
            total -= estimate_tokens(m.get("content") or "")
        del msgs[:end]
        dropped += end
    # 队首恒为 user（整轮淘汰已保证；防御孤儿残留）
    while msgs and msgs[0].get("role") != "user":
        msgs.pop(0)
        dropped += 1
    return dropped, False, False


def build_generation_messages(system, history, query, max_history_tokens, context=None, input_cap=None, context_blocks=None):
    budget = max(0, int(max_history_tokens))
    msgs = [dict(m) for m in history_to_messages(history)]
    # 调用方可能把本轮提问也塞进 history（漏了 [:-1]），甚至连续塞了多份。必须剥干净：
    # 否则模型会收到同一问题两份。本轮提问只在末尾追加这一次。
    while True:
        msgs, dropped = strip_current_turn(msgs, query)
        if not dropped:
            break
    # 超限整条丢弃；截断后首条历史恒为 user。
    dropped_messages, truncated, truncated_user = _truncate_history_to_budget(msgs, budget)
    context = context or ""
    ctx_tokens = estimate_tokens(context) if context else 0
    # ── 整条 prompt 的硬上界：估算 token 恒 ≤ input_cap ──
    # 历史按整轮淘汰（见 _truncate_history_to_budget）；锚点（system→资料→提问）才做 token
    # 级截取。永不抛异常或整体放弃；提问只截前缀、绝不整条删掉，保证最后一条 user 消息存在。
    cap = None if input_cap is None else max(0, int(input_cap))
    cap_trimmed = frame_truncated = context_truncated = query_truncated = context_partial = False
    # 供 sources 对齐：模型实际收到几条资料；None=调用方没给块信息，无法对齐
    context_docs_kept = len(context_blocks) if context_blocks is not None else None
    # 历史 token 无条件先计一次：返回汇总 used_tokens 要用，且下面 cap 分支复用同一
    # 口径。只在 cap 分支内赋值会让 input_cap=None 的默认参数路径在汇总处
    # UnboundLocalError —— 默认路径一用就崩的潜在缺陷。
    h_tok = message_tokens(msgs)
    if cap is not None:
        sys_tok = estimate_tokens(system or "")
        q_tok = estimate_tokens(query)
        # 各段计数只算一次：预算裁剪与硬上界逐段共用同一口径，不会"这段按 A 算、那段按 B 算"。
        # 历史是真正的滑动队列：先按"上界扣掉 system+资料+提问"的剩余额度再 FIFO 一次。
        # 这样硬上界覆盖整条 prompt（不只是历史）——即使调用方给的 max_history_tokens
        # 比窗口还宽，也不会越界。
        body_cap = cap - sys_tok - ctx_tokens - q_tok
        if h_tok > body_cap:
            cap_trimmed = True
            extra_dropped, extra_trunc, extra_user = _truncate_history_to_budget(msgs, max(0, body_cap))
            h_tok = message_tokens(msgs)
            dropped_messages += extra_dropped
            truncated = truncated or extra_trunc
            truncated_user = truncated_user or extra_user
        # 历史让位后锚点（system+资料+提问）自身仍超上界：继续按 FIFO（system→资料→提问）
        # 截取到 token 粒度。提问只截前缀，保证"有输入"。
        over = (sys_tok + ctx_tokens + h_tok + q_tok) - cap
        if over > 0:
            cap_trimmed = True
            if system:
                new_sys = _cut_to_tokens(system, max(0, sys_tok - over))
                over -= sys_tok - estimate_tokens(new_sys)
                frame_truncated = True
                system, sys_tok = new_sys, estimate_tokens(new_sys)
            if over > 0 and context:
                context_truncated = True
                # 先按整条资料从尾部丢：sources 与模型实际看到的一一对应。只有单条资料
                # 自身仍超上界时才退回 token 级前缀截取（保留 [n] 标头）。
                kept = list(context_blocks) if context_blocks else []
                if kept:
                    # 逐块 token 预计算：去掉最后一块时同步扣掉它自己的 token 与间距
                    # 分隔符，O(1) 内联递减，避免每步重复 join+估算整条。
                    # ★ 判据必须用**真实拼接**的计数：estimate_tokens 不可加（BPE 会跨边界合并，
                    #   估算档还逐块各自取整），所以 sum(块)+n*sep 与整条拼接的 token 数并不相等
                    #   （实测本仓库 tokenizer：k=2 为 646/645、k=5 为 1731/1727）。旧写法用加性
                    #   "运行计数"当判据、再把它与实际拼接比对后 raise —— 只要有 ≥2 条资料且触发裁剪，
                    #   这条路径必然自崩，把整轮打成 RuntimeError（本质是记账自检先崩）。
                    #   候选 ≤ RECALL_LIMIT×2 条（不截断后进重排的全部去重候选），每步重算一次
                    #   join+估算的成本可忽略。
                    k = len(kept)
                    while k > 1:
                        k -= 1
                        if sys_tok + h_tok + q_tok + estimate_tokens("\n\n".join(kept[:k])) <= cap:
                            break
                    kept = kept[:k]
                    context = "\n\n".join(kept)
                    ctx_tokens = estimate_tokens(context)
                    allow = max(0, cap - sys_tok - h_tok - q_tok)
                    if ctx_tokens > allow:
                        context = _cut_to_tokens(context, allow)
                        ctx_tokens = estimate_tokens(context)
                        context_partial = True
                    context_docs_kept = len(kept) if context else 0
                else:
                    ctx_tokens = estimate_tokens(context)
                    context = _cut_to_tokens(context, max(0, ctx_tokens - over))
                    ctx_tokens = estimate_tokens(context)
                over = (sys_tok + ctx_tokens + h_tok + q_tok) - cap
            if over > 0 and query:
                query = _cut_to_tokens(query, max(0, q_tok - over))
                query_truncated = True
    out = []
    # 资料恒以 user 角色承载（RAG_CONTEXT_ROLE 已删除）：不与历史/本轮提问分叉出别的
    # 角色，也就没有"排在历史之后的 system 消息被 chat template 静默丢弃"这条失效路径。
    # system 恒为空（本仓库不发 system prompt），故这里实际不会产出 system 消息。
    if system:
        out.append({"role": "system", "content": system})
    out += msgs
    if context:
        out.append({"role": "user", "content": context})
    out.append({"role": "user", "content": query})
    # 硬上界不变量：整条 prompt 估算 token 恒 ≤ 输入上界（README §10 明文）。
    # raise 而非 assert：-O 下不失效；估算口径与装配同源，正常路径恒成立，越界即装配 bug。
    if cap is not None and message_tokens(out) > cap:
        raise RuntimeError(f"整条 prompt 估算 {message_tokens(out)} tok 超过输入上界 {cap}")
    return { "messages": out, "system_text": system, "context_text": context, "dropped_messages": dropped_messages, "used_tokens": h_tok, "context_tokens": ctx_tokens, "budget": budget, "truncated": truncated, "truncated_user": truncated_user, "input_cap": cap, "cap_trimmed": cap_trimmed, "frame_truncated": frame_truncated, "context_truncated": context_truncated, "context_partial": context_partial, "context_docs_kept": context_docs_kept, "query_truncated": query_truncated, }


def _cut_to_tokens(text, max_tokens, mark=_TRUNCATION_MARK):
    if max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    budget = max_tokens - estimate_tokens(mark)
    if budget <= 0:
        budget, mark = max_tokens, ""
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens(text[:mid]) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + mark


def plan_generation(results, history, query, num_ctx, use_context=True):
    system = ""  # 不发 system prompt（恒空字符串）；use_context 只决定检索资料是否注入
    # 资料正文与逐条对齐共用同一份块列表：一次构造。截到哪几条，诊断（sources/context_docs_kept）
    # 就只报哪几条 —— 不再有第二条拼资料的路径。
    ctx_blocks = (context_blocks(results) if use_context else [])
    context = "\n\n".join(ctx_blocks) if ctx_blocks else ""
    q_tokens = estimate_tokens(query)
    # 输入窗口上限 = 模型上下文长度（token 度量）减 chat template 特殊 token 的余量。
    # 不做输出预留：生成超窗时由服务端上下文移位从最前面按 token 遗忘（先丢输入前文/历史）；
    # 输出不限长（num_predict ≤ 0 → 请求 -1）。
    input_cap = max(0, int(num_ctx) - GEN_INPUT_RESERVE)
    # 外部调用方可以传进任意 num_ctx，这里同样拦（窗口默认值由 model_context_window 动态解析）。
    # 不拦的后果是"看似正常发出、实则空提问"（失效原型：静默）。
    if input_cap <= 0:
        raise ValueError(
            f"num_ctx={num_ctx} 扣除 RAG_INPUT_RESERVE={GEN_INPUT_RESERVE} 后输入上界 ≤ 0："
            f"装配不出有效提问（调大 num_ctx 或调小 RAG_INPUT_RESERVE）"
        )
    # 历史预算单点出处：输入上界扣掉 system、资料、本轮提问后剩下的额给历史。与
    # build_generation_messages 内的 body_cap 同式，预算先算好、装配时按同一算式兜底硬上界。
    # 配置只做第二道上限：更严才收紧，0 或比窗口余量宽时不改变行为。
    context_tokens = estimate_tokens(context) if context else 0
    budget = max(0, input_cap - estimate_tokens(system or "") - context_tokens - q_tokens)
    if GEN_HISTORY_MAX_TOKENS > 0:
        budget = min(budget, GEN_HISTORY_MAX_TOKENS)
    # 精确算式（不看 budget<0）：归零仍装不下才报警，避免"归零但实际没超"的假阳性。
    over_window = (estimate_tokens(system or "") + context_tokens + q_tokens > input_cap)
    gen = build_generation_messages( system, history, query, context=context, context_blocks=ctx_blocks, max_history_tokens=budget, input_cap=input_cap, )
    gen["query_tokens"], gen["over_window"] = q_tokens, bool(over_window or gen["cap_trimmed"])
    if over_window:
        log("⚠️  本轮提问+资料超出输入窗口（历史已全部让位仍不足）：按 system→资料→提问 截到窗口内，提问只截前缀")
    # prompt 的 token 估算在这里**只算一次**并存进 stats：run_turn 的台账直接取用
    # （prompt_tokens_est ↔ 服务端 prompt_eval_count，两者比值≈1 说明只有本轮增量被
    # prefill；≈≫1 说明整段重算——README §11.4 的重载税台账就靠这一对）。
    gen["prompt_tokens_est"] = message_tokens(gen["messages"])
    if gen["prompt_tokens_est"] > int(num_ctx) * 0.9:
        log("ℹ️  输入占用窗口超过 90%：生成空间靠服务端上下文移位腾出（从最前面按 token 遗忘，先丢历史/资料前文）")
    return { "system": gen["system_text"], "context": gen["context_text"], "messages": gen["messages"], "stats": gen }


STEP_SPARSE_TERMS = "稀疏查询文本 (服务端分词)"
STEP_GRAPH = "图谱通道"
STEP_RECALL = "单通道召回"
STEP_RRF = "RRF 融合"
STEP_CANDIDATES = "候选落地分块表"
STEP_DEDUP = "父块去重"
STEP_RERANK = "Rerank 重排"
STEP_RESULTS = "检索汇总"
STEP_RESULT_COUNT = "检索汇总条数"
STEP_CONFIDENCE = "置信度"
STEP_DEGRADE = "降级"
TRACE_NOTES = {
    "去重": "同一父块下的兄弟子块只保留融合名次最好的一个；上下文装配用的是 parent_text，不去重会让同一段父文本重复出现",
    "条数": "返回条数少于 top_k 只可能是『去重后不同父块本身不够』；不补同父子块，见 hybrid_search 末尾的说明",
}


def chunk_from_payload(payload, point_id):
    payload = payload or {}
    out = {k: payload.get(f, d) for f, k, d in _PAYLOAD_SPEC}
    # source 兼容旧索引的 book 字段（payload 里只有 book 时 _PAYLOAD_SPEC 取不到值）
    out["source"] = _source_of(payload)
    out["id"] = payload.get("chunk_id") or str(point_id)
    out["point_id"] = point_id
    return out


def _empty_search_result(steps):
    """空结果出口：只写置信度（不判拒答），按 return_steps 形态返回。"""
    if steps is not None:
        steps[STEP_CONFIDENCE] = results_confidence([])
    return ([], steps) if steps is not None else []


def _model_http_json(url, payload):
    """模型服务的 HTTP JSON 调用（唯一实现；RAGEngine._http_json 是给实例内的 thin 委托）。

    必须看状态码与非 200 正文、必须是 dict 且无 error 字段 —— 三者任一缺失都会把
    "服务端坏了"伪装成"链路正常"（失效原型：预热/嵌入只看异常不看码）。
    """
    t0 = time.time()
    r = _model_http_session().post(url, json=payload, timeout=MODEL_HTTP_TIMEOUT)
    if r.status_code != 200:
        raise RuntimeError(f"模型服务 {url} 返回 HTTP {r.status_code}: {r.text[:200]}")
    try:
        data = r.json()
    except ValueError:
        raise RuntimeError(f"模型服务 {url} 响应不是合法 JSON: {r.text[:200]}") from None
    if not isinstance(data, dict) or data.get("error"):
        raise RuntimeError(f"模型服务 {url} 响应异常: {str(data)[:200]}")
    log(f"  模型服务 {url} {round(time.time() - t0, 3)}s")
    return data


def http_embeddings(texts, is_query=False):
    """OpenAI 兼容 /v1/embeddings 一次调用（唯一实现）；类方法与对拍探针共用这一份。

    合同三查全部 fail-closed（"服务端被换模型"这类**静默错配检索空间**只在这里拦）：
      ① 返回条数 = 输入条数 —— 服务端私下裁剪/分页都算违约；
      ② 返回 model 名 = 配置 EMBED_MODEL_NAME（infinity 的 --served-model-name）——
         连到别的模型/服务直接报错，而不是拿错空间的向量继续检索；
      ③ 向量维度 = 本地模型目录 config.json 声明的 hidden_size —— 同名不同维度
         （换 revision/换模型族）当场拦。池化/精度的位级差异拦不住，交给 embedpairs。
    查询指令前缀由客户端拼（BGE_QUERY_INSTRUCTION），保证 torch/http 两端同口径。
    """
    if is_query:
        texts = [BGE_QUERY_INSTRUCTION + t for t in texts]
    off = EMBED_URL + "/embeddings"
    data = _model_http_json(off, {"input": texts, "model": EMBED_MODEL_NAME})
    served = data.get("model")
    if served != EMBED_MODEL_NAME:
        raise RuntimeError(
            f"模型服务 {off} 自报 model={served!r} ≠ 配置 {EMBED_MODEL_NAME!r}"
            "（改 --served-model-name 或 RAG_EMBED_MODEL_NAME，两端必须同字）"
        )
    rows = data.get("data")
    if not isinstance(rows, list) or len(rows) != len(texts):
        raise RuntimeError(
            f"模型服务 {off} 返回 {len(rows) if isinstance(rows, list) else '非列表'} 条向量 ≠ 输入 {len(texts)} 条"
        )
    vectors = []
    for row in rows:
        v = row.get("embedding") if isinstance(row, dict) else None
        if not isinstance(v, list):
            raise RuntimeError(f"模型服务 {off} 返回向量字段缺失")
        vectors.append(v)
    dim = _expected_embed_dim()
    if dim and vectors and len(vectors[0]) != dim:
        raise RuntimeError(
            f"模型服务 {off} 返回维度 {len(vectors[0])} ≠ 模型目录声明的 {dim}"
            "（服务端换模型/池化就拦在这；位级精度差异用 embedpairs 判）"
        )
    return vectors


# ── 适配器层（L3）：协议 + OOP 资源；引擎只依赖协议 ──
class EmbeddingBackend(Protocol):
    """查询向量接口：torch 进程内 / HTTP 服务两种实现，调用点单一。"""
    def embed_query(self, query: str) -> list[float]: ...


class RerankBackend(Protocol):
    """重排接口：返回 ([(候选下标, 分数)], tokenizer_or_none)。"""
    def rerank(self, query: str, texts: Sequence[str], top_k: int): ...


class TorchEmbeddingBackend:
    """进程内 torch 嵌入：复用引擎已有的懒加载与推理锁（模型只驻留一份）。"""

    def __init__(self, engine: "RAGEngine"):
        self._engine = engine

    def embed_query(self, query: str) -> list[float]:
        engine = self._engine
        tokenizer, model, device = engine._get_embed()
        # 与旧路径逐字同序：先取模型，再进推理锁，锁内复核引用，避免检查-使用窗口。
        with engine._inference_lock():
            if engine._embed is None or engine._embed[1] is not model:
                tokenizer, model, device = engine._get_embed()
            query_emb = embed([query], tokenizer, model, device, is_query=True)
        return query_emb[0].tolist()


class HttpEmbeddingBackend:
    """OpenAI 兼容嵌入服务（infinity 等）：查询指令前缀由客户端拼好。"""

    def __init__(self, engine: "RAGEngine"):
        self._engine = engine

    def embed_query(self, query: str) -> list[float]:
        return self._engine._http_embed([query], is_query=True)[0]


class TorchRerankBackend:
    """进程内重排：与查询侧稠密前向共用同一把推理锁。"""

    def __init__(self, engine: "RAGEngine"):
        self._engine = engine

    @_timed("rerank", threshold_s=5.0)
    def rerank(self, query: str, texts: Sequence[str], top_k: int):
        engine = self._engine
        rr_tok, rr_model, _ = engine._get_rerank()
        with engine._inference_lock():
            if engine._rerank is None or engine._rerank[1] is not rr_model:
                rr_tok, rr_model, _ = engine._get_rerank()
            reranked = rerank_indices(query, list(texts), rr_model, top_k=top_k)
        return reranked, rr_tok


class HttpRerankBackend:
    """Cohere 风格 /rerank：服务端只出分数；tokenizer 仅供 trace 预算列。"""

    def __init__(self, engine: "RAGEngine"):
        self._engine = engine

    def rerank(self, query: str, texts: Sequence[str], top_k: int):
        engine = self._engine
        # 并行：tokenizer 首次加载/编码进一次性工作线程，rerank HTTP 留在**调用线程**发出
        # —— 连接复用靠线程本地 Session（_model_http_session）：HTTP 若放去新建线程，每次
        # 都是一池子里的一次性 Session（keep-alive 架空 + 从不 close，socket 靠 GC 兜底）。
        # 改为并行"tokenizer"这一侧，http 往返仍在本线程，池容器的连接被整轮复用。
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(engine._get_rerank_tokenizer_only)
            rr = engine._http_rerank(query, list(texts), top_k)
            return rr, future.result()


class OllamaChatBackend:
    """生成侧适配器：把流式事件协议收在一个对象里；换生成服务只换实现。"""

    def stream(self, messages, *, num_ctx=None, num_predict=None):
        return stream_chat(messages, num_ctx=num_ctx, num_predict=num_predict)


_CHAT_BACKEND = OllamaChatBackend()


class _EvalNoRerankBackend:
    """离线评估专用的"无重排"后端：把候选**按到场顺序**原样返回。

    hybrid_search 的编排恒在父块去重之后重排；评估默认不加载重排权重（不上 Ollama、
    不吃重排那份 2G 内存），用这个桩把「RRF 融合序 + 父块去重」的顺序 1:1 映射到输出，
    于是 `evaluate` 不带 --rerank 时读数度量的是"双通道召回 + 融合 + 去重"的排位质量，
    --rerank 时走真重排链路，两条数字可直接对拍。

    返回 ([(下标, 分数)], None)：分数只作占位（保序递减），tokenizer 给 None ——
    hybrid_search 里所有 rr_tok 分支都做了判空（token 列写 None，不编造数字）。
    """

    def rerank(self, query, texts, top_k):
        return [(i, -float(i)) for i in range(len(texts))][:top_k], None


# ── 异步三通道（L3/L4）：asyncio + AsyncQdrantClient + httpx ──────────────────
# 为什么不是线程：Python 线程对 CPU 不加速（GIL）；查询路径的并行全是 I/O
# （infinity 嵌入/重排、Qdrant、Kùzu 图库）与原生 BM25，asyncio 足够且没有锁。
# 三路在同一事件循环里并发：dense(embed→Qdrant) / sparse(encode→Qdrant) / graph(HTTP)。
@dataclass(frozen=True)
class _AsyncFetch:
    name: str
    points: tuple
    ms: float


async def _async_model_http_json(http, url, payload):
    t0 = time.perf_counter()
    r = await http.post(url, json=payload)
    if r.status_code != 200:
        raise RuntimeError(f"模型服务 {url} 返回 HTTP {r.status_code}: {r.text[:200]}")
    try:
        data = r.json()
    except ValueError:
        raise RuntimeError(f"模型服务 {url} 响应不是合法 JSON: {r.text[:200]}") from None
    if not isinstance(data, dict) or data.get("error"):
        raise RuntimeError(f"模型服务 {url} 响应异常: {str(data)[:200]}")
    log(f"  模型服务 {url} {round(time.perf_counter() - t0, 3)}s")
    return data


async def _async_embed_query(http, query):
    off = EMBED_URL + "/embeddings"
    data = await _async_model_http_json(http, off, {
        "input": [BGE_QUERY_INSTRUCTION + query], "model": EMBED_MODEL_NAME,
    })
    served = data.get("model")
    if served != EMBED_MODEL_NAME:
        raise RuntimeError(f"模型服务 {off} 自报 model={served!r} ≠ 配置 {EMBED_MODEL_NAME!r}")
    rows = data.get("data")
    if not isinstance(rows, list) or len(rows) != 1:
        raise RuntimeError(f"模型服务 {off} 返回条数 ≠ 1")
    vec = rows[0].get("embedding") if isinstance(rows[0], dict) else None
    if not isinstance(vec, list):
        raise RuntimeError(f"模型服务 {off} 返回向量字段缺失")
    dim = _expected_embed_dim()
    if dim and len(vec) != dim:
        raise RuntimeError(f"模型服务 {off} 返回维度 {len(vec)} ≠ {dim}")
    return vec


async def _async_rerank(http, query, documents, top_k):
    if not documents:
        return [], None
    data = await _async_model_http_json(http, RERANK_URL + "/rerank", {
        "model": RERANK_MODEL_NAME, "query": query,
        "documents": documents, "top_n": len(documents),
    })
    rows = data.get("results")
    if not isinstance(rows, list) or len(rows) != len(documents):
        got = len(rows) if isinstance(rows, list) else "非列表"
        raise RuntimeError(f"重排服务 {RERANK_URL}/rerank 返回 {got} 条 ≠ 候选 {len(documents)} 条")
    scores = [None] * len(documents)
    for row in rows:
        if not isinstance(row, dict):
            raise RuntimeError(f"重排服务返回非对象条目: {row!r}")
        idx = row.get("index")
        score = row.get("relevance_score", row.get("score"))
        if not isinstance(idx, int) or not (0 <= idx < len(documents)) or score is None:
            raise RuntimeError(f"重排服务条目缺 index/score: {row!r}")
        if scores[idx] is not None:
            raise RuntimeError(f"重排服务重复返回下标 {idx}")
        scores[idx] = float(score)
    if any(s is None for s in scores):
        raise RuntimeError("重排服务缺少候选分数（必须对全体候选统一打分）")
    return sorted(((i, s) for i, s in enumerate(scores)), key=lambda p: (-p[1], p[0]))[:top_k], None


async def _async_graph_rank(http, query, source, backend):
    """Graph 是 Kùzu 嵌入式库：这里不发起 HTTP；调用同步驱动（查询毫秒级）。

    backend 由调用方（engine._graph）传入，**不再在函数内取全局单例**：
    否则 `RAGEngine(graph=False)` 只关掉了缓存键里的 epoch，检索仍会偷偷跑图，
    `evaluate --no-graph` 就成了假消融（两臂同一套检索）。
    """
    plan = backend.plan(query, source=source)
    if plan is None:
        # 熔断打开 / 无实体且无全局线索：本轮图通道不参与。
        # 旧实现这里强造 global plan，把 allow() 与 plan() 的判据一起架空。
        return _GraphRanking("off")
    try:
        # Kùzu 是同步嵌入式驱动：放线程里跑，别让单条查询堵住同一 gather 的
        # dense/sparse 回调。硬超时只解除等待，线程仍会跑完（Kùzu 查询毫秒级）。
        ranking = await asyncio.wait_for(
            asyncio.to_thread(backend.rank, plan),
            timeout=GRAPH_TIMEOUT_MS / 1000.0 + 1.0,
        )
    except asyncio.TimeoutError as exc:
        backend._breaker.fail()
        raise GraphUnavailableError(f"图查询超时（>{GRAPH_TIMEOUT_MS}ms）") from exc
    if ranking.error:
        raise GraphUnavailableError(ranking.error)
    return ranking


def _payload_selector(fields):
    from qdrant_client import models
    return models.PayloadSelectorInclude(include=list(fields))


def _recall_fields():
    return RECALL_PAYLOAD_FIELDS if RERANK_ON != "parent" else RECALL_PAYLOAD_FIELDS + ("parent_text",)


async def _async_dense(http, qc, query, collection, qfilter, limit, dense_query=None):
    t0 = time.perf_counter()
    if dense_query is None:
        dense_query = await _async_embed_query(http, query)
    res = await qc.query_points(
        collection_name=collection, query=dense_query, using=DENSE_VECTOR_NAME,
        limit=limit, with_payload=_payload_selector(_recall_fields()), query_filter=qfilter,
    )
    return _AsyncFetch("dense", tuple(res.points), (time.perf_counter() - t0) * 1000.0)


async def _async_sparse(qc, query, collection, qfilter, limit):
    t0 = time.perf_counter()
    sparse_query = sparse_encode(query)
    res = await qc.query_points(
        collection_name=collection, query=sparse_query, using=SPARSE_VECTOR_NAME,
        limit=limit, with_payload=_payload_selector(_recall_fields()), query_filter=qfilter,
    )
    return _AsyncFetch("sparse", tuple(res.points), (time.perf_counter() - t0) * 1000.0)


async def _async_retrieve(engine, query, collection, qfilter, top_k, source, dense_query=None):
    """三路并发 + N 路 RRF + 去重 + 重排 + top_k parent_text；严格失败，无降级。"""
    from qdrant_client import AsyncQdrantClient

    started = time.perf_counter()
    timings = {}
    import httpx
    from contextlib import AsyncExitStack
    async with AsyncExitStack() as stack:
        http = await stack.enter_async_context(httpx.AsyncClient(timeout=MODEL_HTTP_TIMEOUT))
        qc = AsyncQdrantClient(
            host=QDRANT_HOST, port=QDRANT_PORT, api_key=QDRANT_API_KEY,
            timeout=QDRANT_TIMEOUT, prefer_grpc=QDRANT_PREFER_GRPC,
        )
        stack.push_async_callback(qc.close)
        _t0 = time.perf_counter()
        _sparse_ok = bool(RRF_SPARSE_WEIGHT) and bool(sparse_terms_of(query))
        tasks = []
        if RRF_DENSE_WEIGHT:
            tasks.append(_async_dense(http, qc, query, collection, qfilter, RECALL_LIMIT, dense_query))
        else:
            tasks.append(asyncio.sleep(0, result=_AsyncFetch("dense", (), 0.0)))
        if _sparse_ok:
            tasks.append(_async_sparse(qc, query, collection, qfilter, RECALL_LIMIT))
        else:
            tasks.append(asyncio.sleep(0, result=_AsyncFetch("sparse", (), 0.0)))
        async def _graph_task(_backend):
            _g = time.perf_counter()
            _r = await _async_graph_rank(http, query, source, _backend)
            return _r, (time.perf_counter() - _g) * 1000.0

        # engine._graph is None = 本轮显式关闭图谱（`evaluate --no-graph` 消融臂）。
        # 此时既不加载图库、也不发图查询，保证 A/B 两臂真正不同。
        _graph_backend_now = engine._graph_or_none()
        if _graph_backend_now is None:
            tasks.append(asyncio.sleep(0, result=(_GraphRanking("off"), 0.0)))
        else:
            tasks.append(_graph_task(_graph_backend_now))
        dense_fetch, sparse_fetch, (graph_rank, graph_ms) = await asyncio.gather(*tasks)
        timings["recall"] = (time.perf_counter() - _t0)
        timings["dense"] = dense_fetch.ms
        timings["sparse"] = sparse_fetch.ms
        timings["graph"] = graph_ms
        rankings = []
        for fetch, weight in ((dense_fetch, RRF_DENSE_WEIGHT), (sparse_fetch, RRF_SPARSE_WEIGHT)):
            if fetch.points and weight:
                rankings.append((fetch.name, [p.id for p in fetch.points], weight))
        if graph_rank.hits and GRAPH_WEIGHT:
            rankings.append(("graph", graph_rank.point_ids, GRAPH_WEIGHT))
        n_channels = max(1, len(rankings))
        _t_fuse = time.perf_counter()
        fused = weighted_rrf(rankings, k=RRF_K, limit=RECALL_LIMIT * n_channels)
        chunks = {}
        for hit in (dense_fetch.points + sparse_fetch.points):
            chunks[hit.id] = chunk_from_payload(hit.payload, hit.id)
        graph_only = [pid for pid in graph_rank.point_ids if pid not in chunks]
        if graph_only:
            try:
                recs = await qc.retrieve(collection_name=collection, ids=graph_only,
                                         with_payload=_payload_selector(_recall_fields()), with_vectors=False)
            except Exception as exc:  # noqa: BLE001 - 图候选回取失败只跳过该通道，不拖垮整轮
                log(f"⚠️  图候选回取失败（{type(exc).__name__}: {exc}），本轮跳过 {len(graph_only)} 条")
                recs = []
            for hit in recs:
                chunks[hit.id] = chunk_from_payload(hit.payload, hit.id)
        candidates = []
        candidate_fused_rank = {}
        missing = 0
        for rank, (point_id, _score, _res) in enumerate(fused, 1):
            if point_id in chunks:
                candidates.append(chunks[point_id])
                candidate_fused_rank[chunks[point_id]["id"]] = rank
            else:
                missing += 1
        if missing:
            log(f"⚠️  {missing} 条融合命中缺 payload（图候选回取缺失/已删除），本轮跳过")
        if not candidates:
            return {
                "rankings": rankings, "fused": fused, "candidates": [], "folded": [],
                "graph_rank": graph_rank, "reranked": [], "rr_tok": None,
                "cand_texts": [], "timings": timings, "started": started,
                "dense": dense_fetch, "sparse": sparse_fetch,
            }
        pre_dedup = len(candidates)
        folded = []
        if DEDUP_BY_PARENT:
            candidates, folded = dedup_candidates_by_parent(candidates)
        timings["fuse"] = (time.perf_counter() - _t_fuse)
        cand_texts = [rerank_text_for(c) for c in candidates]
        rr_k = min(top_k, len(candidates))
        _t_rr = time.perf_counter()
        if RERANK_BACKEND == "http":
            reranked, rr_tok = await _async_rerank(http, query, cand_texts, rr_k)
        else:
            # torch 降档逃生口：只在这一处同步调用；生产 .env=http。
            reranked, rr_tok = engine._rerank_backend.rerank(query, cand_texts, rr_k)
        timings["rerank"] = (time.perf_counter() - _t_rr)
        _t_parent = time.perf_counter()
        need_parent = [candidates[idx]["point_id"] for idx, _s in reranked
                       if not candidates[idx].get("parent_text")]
        if need_parent:
            by_id = {}
            recs = await qc.retrieve(collection_name=collection, ids=need_parent,
                                     with_payload=_payload_selector(["parent_text"]), with_vectors=False)
            for hit in recs:
                by_id[hit.id] = (hit.payload or {}).get("parent_text") or ""
            for idx, _s in reranked:
                pid = candidates[idx]["point_id"]
                if pid in by_id:
                    candidates[idx]["parent_text"] = by_id[pid]
        timings["parent"] = (time.perf_counter() - _t_parent)
        timings["total"] = (time.perf_counter() - started)
        return {
            "rankings": rankings, "fused": fused, "candidates": candidates,
            "folded": folded, "pre_dedup": pre_dedup, "graph_rank": graph_rank,
            "reranked": reranked, "rr_tok": rr_tok, "cand_texts": cand_texts,
            "timings": timings, "started": started, "dense": dense_fetch,
            "sparse": sparse_fetch, "candidate_fused_rank": candidate_fused_rank,
        }

# ── 检索引擎（L4：只依赖上面协议 + 纯函数）──
# ── 稀疏召回 client 有界池（2026-11-11 审计 F7：threading.local 的根治）────────
# 旧实现 = 每会话线程各建一份 QdrantClient（threading.local）。两个根因级问题：
#   · **泄漏**：Streamlit 的会话线程随页面刷新增长，client（各自带连接池 + 一份本地
#     BM25 推理器 ModelEmbedder）只增不减、进程活着就永不关闭；
#   · 修成"单例共享"也不行：带 Document 的请求做**客户端本地推理**（ModelEmbedder 每
#     client 一份、内部无锁），并发共用一份 = 推理互相 drain（IndexError/422）。
# 有界池是两头的交集：≤4 份私有推理器可同时租用（单用户松散并发 §9 足够；稀疏召回是
# "本地 BM25 推理 + 一次 RTT"的短调用），第 5 路借用会阻塞等待最近的归还——有界排队
# 换无界泄漏，正是池化存在的理由。LifoQueue 后借先还：最近归还的最热、连接状态最新。
# 租借必须走 with（_SparseLease）：异常路径也归还，池不会因一次抛错漏一个额度。
_SPARSE_POOL_MAX = 4
_sparse_pool = None          # queue.LifoQueue；None = 池未建（首次租借时惰性建）
_sparse_pool_made = []       # 建过的全部 client（在池/被借出都算；atexit 全关）
_sparse_pool_lock = threading.Lock()


def _sparse_pool_close():
    """进程退出关掉所有稀疏 client（连接不关留给 GC 也能收，但 qdrant-client 的
    close 会显式断 socket——等 GC 的关闭时机不确定，退出日志里可能留 EPIPE 噪音）。
    单个 close 失败用 contextlib.suppress 吞（退出路径无补救动作，失败只影响它自己
    一个连接；不写 try/except 的原因见 F8 的 lint 面：except Exception 是基线计费项，
    退出路径的吞错不值得花一次基线额度）。"""
    for c in _sparse_pool_made:
        with contextlib.suppress(Exception):
            c.close()


def _sparse_client_lease():
    """租出一份稀疏 client；池空且未满则惰性建（双检锁），满则阻塞等最近的归还。

    阻塞只在"4 路并发都在途"时发生，归还粒度是单次召回调用（秒级）——不会造成
    级联等待。返回前不做任何健康检查：client 的重连由 qdrant-client 自己做，
    检查一次 RTT 的代价远大于让单次失败走调用方的兜底路径。"""
    global _sparse_pool
    if _sparse_pool is None:
        with _sparse_pool_lock:
            if _sparse_pool is None:
                _sparse_pool = queue.LifoQueue(maxsize=_SPARSE_POOL_MAX)
                atexit.register(_sparse_pool_close)
    try:
        return _sparse_pool.get_nowait()
    except queue.Empty:
        pass
    with _sparse_pool_lock:
        if len(_sparse_pool_made) < _SPARSE_POOL_MAX:
            from qdrant_client import QdrantClient
            c = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, api_key=QDRANT_API_KEY, timeout=QDRANT_TIMEOUT)
            _sparse_pool_made.append(c)
            return c
    return _sparse_pool.get()   # 已满：阻塞等归还（见函数头注释）


class _SparseLease:
    """with 租借语义的稀疏 client：__exit__ 无条件归还（异常也归还）。

    为什么是类不是 @contextmanager：生成器上下文在 finally 前的每一行都可能被
    看错的缩进改变语义；类把"借/还"焊死在两个方法里，任何调用点都只能成对使用。"""
    __slots__ = ("client",)

    def __enter__(self):
        self.client = _sparse_client_lease()
        return self.client

    def __exit__(self, exc_type, exc, tb):
        _sparse_pool.put(self.client)
        return False


class RAGEngine:
    def _graph_or_none(self):
        """当前图后端；被 `_graph_reset()` 失效后自动重新握手。

        返回 None 仅表示本引擎显式关闭图谱（`graph=False` 消融臂）。graph-build 在同
        进程重建后会 close 旧句柄并清模块单例；引擎缓存的引用若不刷新，下一次检索就会
        拿 `execute()=None` 的旧连接（2026-11-25 测试实证）。重新握手走 `_graph_backend()`
        的单例锁，常态下只是一次全局判空，不增加可感知开销。
        """
        g = self._graph
        if g is not None and getattr(g, "_conn", None) is None:
            g = _graph_backend()
            self._graph = g
        return g

    def __init__(self, client=None, embed=None, rerank=None, graph=None):
        # graph=None → 必选 Kùzu 图库；False → 仅测试/消融（不暴露为部署模式）；
        # True → 强制尝试加载（db 仍缺失时只告警，不阻塞）。默认值必须保持 None：
        # 旧调用方 `RAGEngine()` 的行为不变，这是"默认开启"不破坏既有部署的契约。
        self._graph = None if graph is False else _graph_backend()
        self._embed = embed
        self._rerank = rerank
        self._rerank_tok = None          # http 重排下只留 tokenizer（steps 用），不加载权重
        self._rerank_tok_failed = False
        self._client = client
        self._collection_name = COLLECTION_NAME
        self._lexicon_checked = False
        self._chunk_fp_checked = False
        self._fp_gate_collection = None  # 闸门只对已核对的集合生效；别名切换后必须重检
        self._chunk_fp_logged = False  # 首次指纹比对留痕一次（部署后从日志即可判"产物是否同源"）
        # 稀疏召回 client = 模块级有界池（_sparse_client_lease/_SparseLease，见池头注释）；
        # 池是进程级共享（RAGEngine 每轮新建，池不随引擎生灭）。
        # 加载（懒初始化）与推理分开两把锁：加载慢、推理短，共用一把会拖慢并发查询。
        # 查询侧前向/rerank 用推理锁串行（MPS 单模型不做真并行），加载持初始化锁。
        self._model_init_lock = threading.Lock()
        self._model_infer_lock = threading.Lock()
        # L3 适配器：设备/后端差异只在这里选一次；下游 hybrid_search 只有一条路径。
        self._embedding_backend: EmbeddingBackend = (
            TorchEmbeddingBackend(self) if EMBED_BACKEND == "torch" else HttpEmbeddingBackend(self)
        )
        self._rerank_backend: RerankBackend = (
            TorchRerankBackend(self) if RERANK_BACKEND == "torch" else HttpRerankBackend(self)
        )
    @property
    def collection_name(self):
        return self._collection_name
    def _get_client(self):
        # 本类唯一没加锁的懒加载单例（检查与赋值之间是双建窗口）：两个线程各建一个
        # QdrantClient，各自带一份连接池与**一份本地推理器**（ModelEmbedder 是每客户端
        # 一份、内部无锁），稀疏 Document 推理会跨实例错配。与另两个单例同款双检。
        if self._client is None:
            with self._model_init_lock:
                if self._client is None:
                    from qdrant_client import QdrantClient
                    self._client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, api_key=QDRANT_API_KEY, timeout=QDRANT_TIMEOUT, )
        return self._client
    # （已删除）_sparse_client：2026-11-11 换模块级有界池。threading.local 的"每会话
    # 线程一份"随 Streamlit 会话线程只增不减（泄漏且永不 close），共用单份又会因客户端
    # 本地推理（ModelEmbedder 每 client 一份、无锁）互相 drain——有界池给"≤4 份并发
    # 私有 + with 租借"，见文件池区块（_sparse_client_lease/_SparseLease）。

    def _server_fusion_points(self, collection, dense_query, sparse_query, recall_limit, fusion_limit, query_filter):
        """Qdrant Query API 服务端融合：一次往返 = 双路召回 + RRF 名次融合 + payload 随交。

        客户端必须用 **sparse client**：sparse prefetch 带 models.Document（本地 BM25 推
        理私有于租期内的 client，见池区块注释——共用会跨线程 drain）。过滤条件进每个
        prefetch（通道级 filter，与旧路径 per-channel query_points 的 query_filter 等价）；
        with_payload=True 沿旧路径 2026-10-30 的同款技巧，"回取"仍不是一个独立往返段。
        返回服务端 RRF 序的 ScoredPoint 列表（score = 服务端 RRF 分）。

        服务端 RRF 的 K 与并列决序是 Qdrant 侧实现细节，与 weighted_rrf（K=60、按首通道
        先见序决并列）可能有微差：启用前后用 `evaluate` 对拍，数字齐平即语义等价
        （2026-11-10 实测见 README §10.2）。⚠️ 并列 RRF 分的决序在服务端**非确定**
        （同分文档 top1/top2 可随连跑互换，证据链见 README §10.2"两层噪声"条目）——
        读数级对拍须 `RAG_SERVER_FUSION=0` 走客户端决序（确定）；在线无感（互换双方都在最前）。
        调用失败由 hybrid_search 兜"纯稠密"逐字对齐
        旧路径的 tolerate_sparse_error 语义。
        """
        from qdrant_client import models
        # 稀疏 client 从有界池租借：query_points 的全程独占（本地 BM25 推理不可并发共用），
        # with 保证融合调用抛错时也归还。
        with _SparseLease() as sc:
            res = sc.query_points(
                collection_name=collection,
                prefetch=[
                    models.Prefetch(query=dense_query, using=DENSE_VECTOR_NAME, filter=query_filter, limit=recall_limit),
                    models.Prefetch(query=sparse_query, using=SPARSE_VECTOR_NAME, filter=query_filter, limit=recall_limit),
                ],
                query=models.FusionQuery(fusion="rrf"),
                limit=fusion_limit,
                with_payload=True,
            )
        return res.points

    def _resolve_collection(self):
        self._collection_name = resolve_collection_name(self._get_client())
        return self._collection_name
    def count(self):
        client = self._get_client()
        self._resolve_collection()
        if not client.collection_exists(self._collection_name):
            return 0
        return client.count(collection_name=self._collection_name).count
    def _get_embed(self):
        # 权重就绪不再"在锁外轮询等待"：缺目录由 load_embedding_model 里的
        # _require_model_dir 立即报具名错误（fail-fast），锁内只负责"同一模型只加载一份"。
        with self._model_init_lock:
            if self._embed is None:
                self._embed = load_embedding_model()
            return self._embed
    def _get_rerank(self):
        with self._model_init_lock:
            if self._rerank is None:
                self._rerank = load_reranker_model()
            return self._rerank
    def _get_rerank_tokenizer_only(self):
        """http 重排后端下只取 tokenizer（几十 MB）：steps 的 token 预算列要用它算，
        但没有理由为它加载 2 G 的权重。拿不到就返回 None，调用点整列留空——不编造数字。"""
        with self._model_init_lock:
            if self._rerank_tok is None and not self._rerank_tok_failed:
                self._rerank_tok = load_rerank_tokenizer_only()
                self._rerank_tok_failed = self._rerank_tok is None
            return self._rerank_tok
    def _http_rerank(self, query, documents, top_k):
        """Cohere 风格 /rerank（infinity 等）：客户端做排序与截断，服务端只出分数。

        不变量：**对全体候选统一打分**。故请求 top_n = 候选总数，并强制校验返回条数与
        index 齐全 —— 服务端少给一条、重复一条都直接报错，绝不在子集上排序。
        """
        if not documents:
            return []
        data = self._http_json( RERANK_URL + "/rerank", { "model": RERANK_MODEL_NAME, "query": query, "documents": documents, "top_n": len(documents), }, )
        rows = data.get("results")
        if not isinstance(rows, list) or len(rows) != len(documents):
            _got = len(rows) if isinstance(rows, list) else "非列表"
            raise RuntimeError(
                f"重排服务 {RERANK_URL}/rerank 返回 {_got} 条 ≠ 候选 {len(documents)} 条"
                "（重排必须对全体候选统一打分，服务端不得裁剪）"
            )
        scores: list = [None] * len(documents)
        for row in rows:
            if not isinstance(row, dict):
                raise RuntimeError(f"重排服务 {RERANK_URL}/rerank 返回了非对象条目: {row!r}")
            idx = row.get("index")
            score = row.get("relevance_score", row.get("score"))
            if not isinstance(idx, int) or not (0 <= idx < len(documents)) or score is None:
                raise RuntimeError(f"重排服务 {RERANK_URL}/rerank 条目缺 index/score: {row!r}")
            if scores[idx] is not None:
                raise RuntimeError(f"重排服务 {RERANK_URL}/rerank 重复返回候选下标 {idx}")
            scores[idx] = float(score)
        missing = [i for i, s in enumerate(scores) if s is None]
        if missing:
            raise RuntimeError(f"重排服务 {RERANK_URL}/rerank 缺少候选下标 {missing[:5]} 的分数（共 {len(missing)} 条）")
        ranked = sorted(((i, s) for i, s in enumerate(scores) if s is not None), key=lambda p: (-p[1], p[0]))
        return ranked[:top_k]
    def _http_json(self, url, payload):
        return _model_http_json(url, payload)
    def _http_embed(self, texts, is_query=False):
        return http_embeddings(texts, is_query=is_query)
    def _inference_lock(self):
        return self._model_infer_lock
    def _check_chunk_freshness(self, index_fp):
        """分块新鲜度闸门（与词表闸门对称）：process 之后未重跑 index 时，检索会静默
        继续吃旧分块——stages 报过期但没人看，用户拿到的是无声的旧知识库。fail-closed：
        对不上或无从判断就显式抛错，而不是"看似正常"地服务过期分块。只查一次、且**通过
        （一致）才置位**：失败/抛错都不置位，后续每轮检索都会重试，直到重建对齐为止。"""
        if self._chunk_fp_checked:
            return
        if index_fp is None:
            # 旧索引没记指纹：不是"一致"，是**无从判断**。静默放行 = 过期索引假新鲜。
            raise RuntimeError(
                "索引未记录分块指纹（旧索引），无法与当前切分指纹比对："
                "可能在服务过期分块，请运行 `python chatbot.py index` 重建后再检索。"
            )
        # fail-closed：本地路径只涉及文件读取与哈希（不碰网络），失败就显式报错，
        # 不允许"暂缓核对"——旧写法吞掉异常继续检索，等于把"结果未知"当"一致"放行，
        # 坏指纹缓存过期索引能谎称新鲜整整一个进程生命周期。
        # 与 build_chunks / verify_chunks_freshness 用**同一个**函数：配置 + 源文本 sha。
        # 只算配置时，"改语料 + 只跑 process"会让索引里的旧指纹与"当前"仍然相等，
        # 闸门恒等放行 —— 用户静默吃到旧知识库（失效原型：静默 + 判据恒真）。
        paths = _document_paths()
        current = _chunking_fingerprint(_sources_fingerprint(paths))
        if not self._chunk_fp_logged:  # 每进程只留痕一次：部署后从运行日志判"产物是否同源"
            self._chunk_fp_logged = True
            log(f"🔧 分块指纹: 索引={index_fp} / 当前={current}（一致才放行检索）")
        if index_fp == current:
            self._chunk_fp_checked = True
            return
        raise RuntimeError(
            f"分块产物与索引不一致（索引 {index_fp} / 当前 {current}）：检索会吃到过期分块，"
            f"请运行 `python chatbot.py process && python chatbot.py index` 重建后再检索。"
        )
    def _check_lexicon_consistency(self, index_lexicon_id):
        if self._lexicon_checked:
            return
        if index_lexicon_id is None:
            # 与分块指纹同理：无记录 ≠ 一致，旧索引的稀疏词空间无从判断。
            raise RuntimeError(
                "索引未记录词表指纹（旧索引）：稀疏通道新旧无从判断，"
                "请运行 `python chatbot.py sparse` 重建后再检索。"
            )
        # fail-closed：与分块闸门同理由。词表指纹要读 Qdrant 里的词表点，失败≠暂缓——
        # 计算失败（词表损坏/点缺失）意味着稀疏通道状态未知，安静放行就是静默错配。
        # 唯一的分寸在网络抖动（Qdrant 瞬断/超时）：状态未知≠已知不一致，拦截本轮再
        # 等一轮比 503 报"词表不一致"更符合下游预期——与网络类暂缓口径保持一致。
        try:
            current = lexicon_fingerprint(self._get_client())
        except Exception as exc:
            _msg = str(exc).lower()
            _net = (
                isinstance(exc, (ConnectionError, TimeoutError))
                or "connect" in _msg
                or "timed out" in _msg
                or "timeout" in _msg
            )
            if _net:
                log(f"⚠️  词表指纹网络读取失败，暂缓一致性核对（下轮重试）：{type(exc).__name__}: {exc}")
                return
            raise
        if index_lexicon_id == current:
            self._lexicon_checked = True
            return
        raise RuntimeError(
            f"词表与索引不一致（索引 {index_lexicon_id} / 当前 {current}）："
            f"稀疏通道词空间已错配，召回会静默下降，"
            f"请运行 `python chatbot.py sparse` 重建后再检索。"
        )
    def _gate_check_collection_fingerprint(self, client, collection):
        """检索开跑前的指纹闸门：分块指纹取一条 payload 核对，词表指纹全量滚动核对。
        fail-closed——对不上或无从判断就抛错（见 _check_*）；未入库/读不到时不拦截
        （交由检索主路径报"尚未入库"），避免把 503 误报成"指纹不一致"。"""
        if collection != self._fp_gate_collection:
            # reindex 后别名指向新集合：旧集合的"已核对"不能继承（fail-open 窗口）。
            self._chunk_fp_checked = False
            self._lexicon_checked = False
            self._fp_gate_collection = collection
        if self._chunk_fp_checked and self._lexicon_checked:
            return
        try:
            pts, _ = client.scroll( collection_name=collection, limit=1, with_payload=True, with_vectors=False )
        except Exception as exc:
            log(f"⚠️  指纹闸门读集合 {collection} 失败，暂缓核对: {type(exc).__name__}: {exc}")
            return
        if not pts:
            return
        payload = pts[0].payload or {}
        # 分块指纹抽首点成立：一个集合只由一次 index 写成（新集合 + 原子切别名），
        # 集合内恒一。词表指纹不成立 —— sparse 原地更新会留下混合态，
        # 首点恒属已更新前缀（见 _distinct_lexicon_ids），必须全量滚动。
        self._check_chunk_freshness(payload.get(CHUNK_FINGERPRINT_FIELD))
        try:
            lex_ids = _distinct_lexicon_ids(client, collection)
        except Exception as exc:
            log(f"⚠️  指纹闸门全量读取词表指纹失败，暂缓核对: {type(exc).__name__}: {exc}")
            return
        if not lex_ids:
            return
        if len(lex_ids) > 1:
            # 混合态 = 判定不一致（读取本身成功）：fail-closed，且不置位 —— 重试到
            # sparse 重建对齐为止，与 _check_* 的"通过才置位"同规则。
            raise RuntimeError(
                f"集合 {collection} 内词表指纹混合（{dict(lex_ids)}），sparse 中断/跳页残留，"
                f"新旧稀疏向量正在混同参与融合，请运行 `python chatbot.py sparse` 重建后再检索。"
            )
        self._check_lexicon_consistency(lex_ids[0][0])
    def _source_filter(self, source):
        if not source:
            return None
        from qdrant_client import models
        # 过滤键必须与读取侧 _source_of 同一套兼容面（SOURCE_PAYLOAD_FIELDS 已是这三键的
        # 唯一来源，别再自拼一份）：旧索引 payload 里只有 book/source，只按 SOURCE_FIELD
        # 过滤 = 命中恒空且不报错（静默空结果）。should=任一键命中即可；未建索引的旧键
        # 走扫描，22k 点规模可接受。
        return models.Filter(should=[ models.FieldCondition(key=k, match=models.MatchValue(value=source)) for k in SOURCE_PAYLOAD_FIELDS ])
    def _hybrid_search_legacy(self, query, top_k=TOP_K, return_steps=False, source=None, book=None, timing=None):
        source = source if source is not None else book
        steps: dict | None = {} if return_steps else None
        # 分段计时的唯一出口（timing=None 时全部 no-op）：值是 perf_counter 的
        # (起, 止) 绝对秒，由调用方换算成相对 turn 起点的偏移。不塞进 steps 的理由：
        # steps 只在深追踪（return_steps=True）时构造，而分段耗时每一轮都要有。
        _t_entry = time.perf_counter()

        def _mark(name, start, end=None):
            if timing is not None:
                timing[name] = (start, time.perf_counter() if end is None else end)
        # 空查询守卫已移除（2026-10-29）：空/纯标点查询不再提前拦空，直接透传主链路 ——
        # 稀疏侧由 _EMPTY_SPARSE_TEXT 哨兵兜底（召回恒空 → 走下面"稀疏通道"降级条目），
        # 稠密侧照常 embed_query；空查询等价于"无可召回的普通查询"，出口仍是空结果。
        self._resolve_collection()
        client = self._get_client()
        collection = self._collection_name
        # 指纹闸门（fail-closed）：每轮检索开跑前核对分块/词表指纹，通过后只核对一次；
        # 失败不置位、每轮重试（见 _check_chunk_freshness/_check_lexicon_consistency）。
        self._gate_check_collection_fingerprint(client, collection)
        _mark("gate", _t_entry)
        query_filter = self._source_filter(source)
        # 图谱切面的"是否启用"必须在服务端融合判据之前定：生产路径（steps=None）默认走
        # 服务端 RRF，但它只吃 dense+sparse 两个 prefetch。只有本轮真的要挂第三路时才
        # 退回客户端 weighted_rrf，普通查询继续保留服务端融合的快路径。
        # plan() 是纯内存决策（Aho-Corasick + 关键词），不碰 sqlite；rank() 才在融合前跑。
        _graph = self._graph_or_none()
        _graph_epoch = _graph.epoch if _graph is not None else ""
        _graph_plan = _graph.plan(query, source=source) if _graph is not None else None
        # 查询缓存命中路径（2026-11-10 组件解耦）：只省"闸门过后的整条检索链"；命中值
        # 是快照的 deepcopy，深追踪/空结果不进缓存（见 RAG_QUERY_CACHE_TTL 配置注释）。
        # 键里带 graph epoch：graph-build 换代后 TTL 内的旧结果立即失效，不会把旧图
        # 的扩展结果端给新语料（与 collection/build_id 同族的语义）。
        _qc = None if steps is not None else _query_cache()
        _qck = None
        if _qc is not None:
            # 键里必须带集合名：index 切别名到同指纹的新集合时，TTL 内的旧结果不能
            # 继续冒充新库读数（旧键只有 query/top_k/source/graph_epoch，切库后仍命中）。
            _qck = (self._collection_name, query, top_k, source, _graph_epoch)
            with _query_cache_lock():
                _qcached = _qc.get(_qck)
            if _qcached is not None:
                log(f"🟢 查询缓存命中（TTL {RAG_QUERY_CACHE_TTL}s 内）：top_k={top_k} source={source!r}")
                if timing is not None:
                    timing["cache_hit"] = True
                    _mark("total", _t_entry)
                return copy.deepcopy(_qcached)
        # 逐段计时（2026-10-29 起；2026-10-30 随 payload 合并调整口径）：检索的墙钟 =
        # 召回段 max(嵌入+稠密RTT, 稀疏RTT)（payload 随召回交付，没有独立回取 RTT）
        # + 融合落地（RRF+去重+截断）+ 重排前向。可并行的都已并行，重排是一次批量
        # forward、加并发救不了 —— "还差什么"是数据问题，不是问题清单：先把三段实测出来，
        # 只按最大的那段动手（同 rerank 预算的观测理念：先观测、给建议、决定权在人）。
        _t0_recall = time.perf_counter()
        _recall_payload = (RECALL_PAYLOAD_FIELDS if RERANK_ON != "parent"
                           else RECALL_PAYLOAD_FIELDS + ("parent_text",))
        # 稀疏查询先编码：HTTP 嵌入是网络等待，稀疏 Qdrant 召回可在同一时间并发跑，
        # 墙钟从"嵌入 + 双路召回"降到 max(嵌入+稠密, 稀疏)。torch 后端保持原路径。
        sparse_query = sparse_encode(query)
        _sparse_terms = sparse_terms_of(query)
        if steps is not None:
            steps[STEP_SPARSE_TERMS] = _sparse_terms
        if bool(RRF_SPARSE_WEIGHT) and not _sparse_terms:
            if RRF_DENSE_WEIGHT:
                _degraded(steps, "稀疏通道：查询无可检索内容（纯标点/空白），本次退化为纯稠密检索")
            else:
                _degraded(steps, "稀疏通道：查询无可检索内容（纯标点/空白），且稠密通道权重为 0，本次无可用召回")
        _use_sparse = bool(RRF_SPARSE_WEIGHT) and bool(_sparse_terms)
        # 2026-11-21 单一固定路径：图谱必选 => 永远走客户端 N 路 RRF。
        # 服务端融合（Qdrant FusionQuery）从运行期退役，不再存在"有图/无图换路径"的分支。
        # 旧实现保留在 _server_fusion_points 仅作历史对照，hybrid_search 不再调用。
        _use_server_fusion = False
        dense_query = None
        dense_hits = []
        sparse_hits = []
        note = ""
        _server_fused = None   # 服务端融合的命中（ScoredPoint 列表）；仅该路径非 None
        # 单一编排路径：稠密向量由适配器产出，不看 torch/http；稀疏召回可在嵌入期间并发。
        if bool(RRF_DENSE_WEIGHT) and _use_sparse:
            if _use_server_fusion:
                # 服务端融合：仍先 embed（查询稠密向量由嵌入服务产），再一次 Query API 往返
                # 完成"双路召回 + 服务端 RRF + 随交 payload"。墙钟 = embed + 1×RTT
                # （旧形态是 embed ∥ 两条并发 RTT，这里把两条 RTT 合成一条）。
                _t_embed0 = time.perf_counter()
                dense_query = self._embedding_backend.embed_query(query)
                _mark("recall.embed", _t_embed0)
                _t_dual0 = time.perf_counter()
                try:
                    _server_fused = self._server_fusion_points(
                        collection, dense_query, sparse_query, RECALL_LIMIT, RECALL_LIMIT * 2, query_filter,
                    )
                except Exception as exc:
                    # 容错对齐旧路径 tolerate_sparse_error：融合请求分不出是哪条通道坏，
                    # 兜底打一次**纯稠密**（稠密侧真坏会在这条兜底里照常抛 = fail-closed，
                    # 不二次吞错；只有"稠密通、稀疏坏"落到这条注）。
                    note = (f"服务端融合调用失败，本次退化为纯稠密检索: {type(exc).__name__}: {exc}；"
                            f"分词 {len((sparse_query.text or '').split())} 个 term")
                    dense_hits = _qdrant_dense_hits(client, collection, dense_query, RECALL_LIMIT, query_filter, True)
                _mark("recall.dual", _t_dual0)
            else:
                from concurrent.futures import ThreadPoolExecutor
                # 并发形态定型（2026-10-30）：用**阻塞线程池**，不引入 asyncio。判据是工作
                # 形状 —— 每轮只有 2-3 个长延迟 IO 调用（嵌入 http + 双路 recall），线程接
                # 长延迟阻塞是最优解；asyncio 的赢面在"成百上千个轻量并发"或宿主原生事件
                # 循环，Streamlit 单轮是同步栈（台账/停止按钮都在线程里），改造整轮换不来
                # 墙钟收益。qdrant-client 能做的尽量交给 client（payload 随查询返回即是一例）。
                # 稀疏 client 租借在池块**外层**：with 退出顺序与书写相反——先池 join
                # （worker 用完 sc）再归还租借；写在里层会在 worker 还没跑完时就还了额度。
                with _SparseLease() as sc, ThreadPoolExecutor(max_workers=1) as pool:
                    _t_sparse0 = time.perf_counter()
                    sparse_future = pool.submit(
                        _qdrant_sparse_hits, sc, collection, sparse_query, RECALL_LIMIT, query_filter, True,
                    )
                    _t_embed0 = time.perf_counter()
                    dense_query = self._embedding_backend.embed_query(query)
                    _mark("recall.embed", _t_embed0)
                    _t_dense0 = time.perf_counter()
                    dense_hits = _qdrant_dense_hits(client, collection, dense_query, RECALL_LIMIT, query_filter, True)
                    _mark("recall.dense", _t_dense0)
                    try:
                        sparse_hits = sparse_future.result()
                    except Exception as exc:
                        note = _sparse_recall_note(exc, sparse_query)
                    finally:
                        # 稀疏段止于"结果可取到"（含等待），不是提交时刻：瀑布图上它才是
                        # 与稠密段并排的那条并发腿。
                        _mark("recall.sparse", _t_sparse0)
        else:
            if RRF_DENSE_WEIGHT:
                _t_embed0 = time.perf_counter()
                dense_query = self._embedding_backend.embed_query(query)
                _mark("recall.embed", _t_embed0)
            # 租借只在 dual_channel_recall 调用期间独占（embed 在外完成，不占额度）。
            _t_dual0 = time.perf_counter()
            with _SparseLease() as sc:
                dense_hits, sparse_hits, note = dual_channel_recall( client, collection, dense_query, sparse_query, RECALL_LIMIT, query_filter=query_filter, with_payload=_recall_payload, tolerate_sparse_error=False, use_dense=bool(RRF_DENSE_WEIGHT), use_sparse=_use_sparse, sparse_client=sc, )
            _mark("recall.dual", _t_dual0)
        if note:
            _degraded(steps, note)
        _t0_fuse = time.perf_counter()
        _mark("recall", _t0_recall, _t0_fuse)
        _graph_rank = None
        if _server_fused is not None:
            # 服务端融合已在请求内完成：fused = 服务端 RRF 序（score 即服务端 RRF 分），
            # chunks 全部来自随交 payload。rankings 留空——STEP_RECALL/STEP_RRF 是
            # return_steps 的深追踪口径，本路径与之互斥（steps is None 才启用），
            # 深追踪与回落档走旧路径，不丢观测。
            rankings = []
        else:
            rankings = channel_rankings(dense_hits, sparse_hits)
            # ── 图谱切面：唯一一处"往候选集里加第三路" ──
            # 位置在双路召回之后、weighted_rrf 之前：RRF 已支持 N 路，去重/重排/
            # token 预算/生成全部零改动复用。失败只记一条降级，不抛、不阻断。
            if _graph_plan is not None:
                _t_graph0 = time.perf_counter()
                _graph_rank = _graph.rank(_graph_plan)
                _mark("graph", _t_graph0)
                if _graph_rank.hits and GRAPH_WEIGHT:
                    rankings.append(("graph", _graph_rank.point_ids, GRAPH_WEIGHT))
                if steps is not None:
                    steps[STEP_GRAPH] = _graph_rank.to_step()
                if _graph_rank.error:
                    _degraded(steps, f"图谱通道降级: {_graph_rank.error}")
        if steps is not None:
            steps[STEP_RECALL] = [ {"channel": ch, "rank": r, "point_id": pid} for ch, pids, _w in rankings for r, pid in enumerate(pids, 1) ]
        n_channels = max(1, len(rankings))
        # 融合上限 = 召回上界（RECALL_LIMIT × 通道数；服务端融合路径同值 = RECALL_LIMIT×2）：
        # 只把"本轮召回的命中"整体保留。
        # 2026-10-30 起（用户两度拍板"不用截断"）：此后到重排**没有任何截断**——
        # 候选池/预算收缩机制已删除，去重后的全体候选都进重排（见 RERANK_TOP_K 处注释）。
        chunks = {}
        if _server_fused is not None:
            fused = [(p.id, float(p.score), [f"qdrant/rrf#{i}"]) for i, p in enumerate(_server_fused, 1)]
            for _hit in _server_fused:
                chunks[_hit.id] = chunk_from_payload(_hit.payload, _hit.id)
        else:
            fused = weighted_rrf(rankings, k=RRF_K, limit=RECALL_LIMIT * n_channels)
            # payload 随召回返回（2026-10-30 起 with_payload=True，经 qdrant-client 同一次
            # query_points 交付）：省掉按 id retrieve 那次 RTT，"回取"不再是一个独立往返段。
            # 语义三等价：内容新鲜度仍由开跑前的指纹闸门保证（这里不重复取号，_fetch_chunks
            # 整体删除）；"命中后再 retrieve 撞上原子切换"的状态点也消失了——payload 是命中
            # 时刻的快照；payload 缺字段时 chunk_from_payload 兜默认值，与旧 retrieve 逐字一致。
            # fused 的 id 必然 ⊆ 本轮召回命中（rankings 就来自命中），不存在的键只剩"payload
            # 字段缺失被兜成空文本"这一种，与旧行为同形。
            for _hit in (dense_hits + sparse_hits):
                chunks[_hit.id] = chunk_from_payload(_hit.payload, _hit.id)
        # 图谱独有的 point_id 不在本轮双路命中里：一次批量 retrieve 补齐 payload，
        # 后面"候选落地分块表"、父块去重、重排、上下文装配全部按原路径消费它。
        # 只补缺、不覆盖；retrieve 失败按跳过处理（fused 里这些 id 会在候选落地时
        # 计入 missing 并打降级，不会把整轮打成异常）。
        if _graph_rank is not None and _graph_rank.hits:
            _graph_only = [hit.point_id for hit in _graph_rank.hits if hit.point_id not in chunks]
            if _graph_only:
                try:
                    for _hit in client.retrieve(collection_name=collection, ids=_graph_only, with_payload=_recall_payload):
                        chunks[_hit.id] = chunk_from_payload(_hit.payload, _hit.id)
                except Exception as exc:
                    _degraded(steps, f"图谱候选回取失败（{type(exc).__name__}: {exc}），本次跳过 {len(_graph_only)} 条")
        if steps is not None:
            steps[STEP_RRF] = [ { "resource": resources, "score": float(score), "id": (chunks.get(point_id) or {}).get("id", str(point_id)), "text": (chunks.get(point_id) or {}).get("child_text", ""), } for point_id, score, resources in fused ]
        candidates = []
        candidate_fused_rank = {}
        missing = 0
        for fused_rank, (point_id, _score, _res) in enumerate(fused, 1):
            if point_id in chunks:
                candidates.append(chunks[point_id])
                candidate_fused_rank[chunks[point_id]["id"]] = fused_rank
            else:
                missing += 1
        if missing:
            _degraded(steps, f"{missing} 条检索命中不在分块表中（索引可能正在重建），已跳过")
        if not candidates:
            _mark("fuse", _t0_fuse)
            _mark("total", _t_entry)
            return _empty_search_result(steps)
        if steps is not None:
            steps[STEP_CANDIDATES] = [[c["point_id"], c["id"]] for c in candidates]
        folded = []
        pre_dedup = len(candidates)
        if DEDUP_BY_PARENT:
            candidates, folded = dedup_candidates_by_parent(candidates)
        if steps is not None:
            steps[STEP_DEDUP] = { "enabled": DEDUP_BY_PARENT, "去重前候选": pre_dedup, "kept": len(candidates), "folded": len(folded) if DEDUP_BY_PARENT else 0, "folded_ids": [c["id"] for c in folded], "说明": (TRACE_NOTES["去重"] if DEDUP_BY_PARENT else "RAG_DEDUP_BY_PARENT=0：未做父块去重，同父兄弟子块会原样进入重排"), }
        if not candidates:
            _mark("fuse", _t0_fuse)
            _mark("total", _t_entry)
            return _empty_search_result(steps)
        _t0_rerank = time.perf_counter()
        _mark("fuse", _t0_fuse, _t0_rerank)
        cand_texts = [rerank_text_for(c) for c in candidates]
        rr_k = min(top_k, len(candidates))
        # 单一编排路径：torch/http 差异在适配器内部；这里只拿 (排序结果, tokenizer)。
        reranked, rr_tok = self._rerank_backend.rerank(query, cand_texts, rr_k)
        _mark("rerank", _t0_rerank)
        # parent_text 延迟到 top_k 再取：召回省 55% payload，代价是一次本地批量 retrieve。
        # 严格模式：取不到就让本轮失败（上下文装配不允许空 parent_text 静默降级）。
        _need_parent = [candidates[idx]["point_id"] for idx, _score in reranked
                        if not candidates[idx].get("parent_text")]
        if _need_parent:
            _parents = {}
            for _p in client.retrieve(collection_name=collection, ids=_need_parent,
                                      with_payload=["parent_text"], with_vectors=False):
                _parents[_p.id] = (_p.payload or {}).get("parent_text") or ""
            for idx, _score in reranked:
                _pid = candidates[idx]["point_id"]
                if _pid in _parents:
                    candidates[idx]["parent_text"] = _parents[_pid]
        # 三段的时间落点：召回（sparse_encode + 嵌入 + 双通道 + 随返 payload）/ 融合+落地
        # （RRF + 去重；截断机制已整体退场——见 RERANK_TOP_K 处注释）/ 重排。装配与出口
        # 同为纯 Python 的 ms 级，不单列 —— 剩余
        # 的量已经在最大段里看得见。空结果出口不产这行（没有重排，观测意义为零）。
        _r_ms = (_t0_fuse - _t0_recall) * 1000.0
        _f_ms = (_t0_rerank - _t0_fuse) * 1000.0
        _rr_ms = (time.perf_counter() - _t0_rerank) * 1000.0
        _big = "重排" if _rr_ms >= max(_r_ms, _f_ms) else ("融合+落地" if _f_ms >= _r_ms else "召回(嵌入+双路)")
        log(f"⏱️  检索分段: 召回 {_r_ms:.0f}ms / 融合+落地 {_f_ms:.0f}ms / 重排 {_rr_ms:.0f}ms（最大项: {_big}）")
        if steps is not None:
            rr_query_tokens = len(rr_tok.encode(query)) if rr_tok is not None else None
            # 使用 tokenizer 实际的特殊 token 数，而非硬编码。**两个口径都要**：
            #   encode(query) 已含句自身 special（[CLS]/[SEP]，单句 = pair=False 个）；
            #   真实约束是 q_text + pair_specials(CLS+SEP+SEP=3) + doc_text ≤ max_length，
            #   doc_text 预算 = M − (query_tokens − 单句 specials) − pair specials。
            # 旧写法直接 M − query_tokens − pair_specials = 真值再减单句 specials —— 当把
            # query 自身 special 算了第二遍，“被截断”列在还没截断时就会提前 ~2 token 假阳性。
            single_specials = rr_tok.num_special_tokens_to_add(pair=False) if rr_tok is not None else None
            special_tokens = rr_tok.num_special_tokens_to_add(pair=True) if rr_tok is not None else None
            rr_doc_budget = None
            if rr_query_tokens is not None and special_tokens is not None:
                rr_doc_budget = max(0, RERANK_MAX_LENGTH - (rr_query_tokens - single_specials) - special_tokens)
            rr_rows = []
            for idx, score in reranked:
                text = cand_texts[idx]
                full_tokens = len(rr_tok.encode(text)) if rr_tok is not None else None
                # text 必须是**送进 rerank 的那段**（cand_texts[idx]），不是 child_text：
                # RERANK_ON=parent 时两者不同，旧写法展示 child_text 却用 parent_text 算
                # tokens/被截断，对外 steps 自相矛盾。scored_field 说明这段来自哪个字段。
                row = { "id": candidates[idx]["id"], "fused_rank": candidate_fused_rank.get(candidates[idx]["id"]), "score": float(score), "tokens": full_tokens, "text": text, "scored_field": ("parent_text" if RERANK_ON == "parent" else "contextual_text") }
                row["送入上限"] = rr_doc_budget
                # http 重排且本地没有 tokenizer 时这两列无从计算：写 None（明确"未知"），
                # 不写 False —— 那会读成"没被截断"，是另一种静默。
                row["被截断"] = ((full_tokens - single_specials) > rr_doc_budget) if (full_tokens is not None and rr_doc_budget is not None) else None
                rr_rows.append(row)
            steps[STEP_RERANK] = rr_rows
        output = []
        for idx, score in reranked:
            c = candidates[idx]
            src = _source_of(c)
            # chunk_index/total_chunks 带上：资料元数据标头（_context_meta_header）的
            # "分块 x/y" 与 /ask 的 results 都读它；不带就等于标头里永远缺这一项。
            item = { "id": c["id"], "child_text": c["child_text"], "parent_text": c["parent_text"], "source": src, "contextual_text": c["contextual_text"], "rerank_score": score, "parent_id": c.get("parent_id", ""), "chunk_index": c.get("chunk_index"), "total_chunks": c.get("total_chunks"), }
            if SOURCE_FIELD != "source":
                item[SOURCE_FIELD] = src
            output.append(item)
        if len(output) < top_k:
            log(f"⚠️  去重后只有 {len(output)} 个不同父块，少于 top_k={top_k}；按实返回（不补同父子块）")
        confidence = results_confidence(output)
        if steps is not None:
            steps[STEP_RESULTS] = output
            steps[STEP_RESULT_COUNT] = { "返回": len(output), "请求 top_k": top_k, "候选池": len(candidates), "说明": TRACE_NOTES["条数"], }
            steps[STEP_CONFIDENCE] = confidence
        if _qc is not None and output:
            with _query_cache_lock():
                _qc[_qck] = copy.deepcopy(output)
        _mark("total", _t_entry)
        if return_steps:
            return output, steps
        return output


    # ── 生产检索入口：异步三通道 + 单一 RRF + 严格失败 ──────────────────────
    # 旧同步实现保留为 _hybrid_search_legacy 仅供对拍；本方法不读 SERVER_FUSION、
    # 不走 dense-only/sparse-only 回退、不把图谱当可选路径。
    def hybrid_search(self, query, top_k=TOP_K, return_steps=False, source=None, book=None, timing=None):
        source = source if source is not None else book
        steps: dict | None = {} if return_steps else None
        t_entry = time.perf_counter()
        self._resolve_collection()
        collection = self._collection_name
        client = self._get_client()
        self._gate_check_collection_fingerprint(client, collection)
        t_gate = time.perf_counter()
        query_filter = self._source_filter(source)
        _graph_now = self._graph_or_none()
        graph_epoch = _graph_now.epoch if _graph_now is not None else ""
        _qc = None if steps is not None else _query_cache()
        _qck = None
        if _qc is not None:
            _qck = (collection, query, top_k, source, graph_epoch)
            with _query_cache_lock():
                cached = _qc.get(_qck)
            if cached is not None:
                log(f"🟢 查询缓存命中（TTL {RAG_QUERY_CACHE_TTL}s 内）：top_k={top_k} source={source!r}")
                if timing is not None:
                    timing["gate"] = (t_entry, t_gate)
                    timing["cache_hit"] = True
                    timing["total"] = (t_entry, time.perf_counter())
                return copy.deepcopy(cached)

        dense_query = None
        if EMBED_BACKEND == "torch":
            # torch 逃生口：嵌入必须留在同步栈（torch/MPS 不适合丢进 asyncio 线程）。
            dense_query = self._embedding_backend.embed_query(query)
        try:
            res = asyncio.run(_async_retrieve(
                self, query, collection, query_filter, top_k, source, dense_query=dense_query,
            ))
        except RuntimeError as exc:
            if "asyncio.run() cannot be called" in str(exc):
                raise RuntimeError("hybrid_search 不能在已运行的事件循环内调用") from exc
            raise
        timings = res["timings"]
        log(
            f"⏱️  三通道: dense {timings.get('dense', 0):.0f}ms / "
            f"sparse {timings.get('sparse', 0):.0f}ms / graph {timings.get('graph', 0):.0f}ms / "
            f"rerank {timings.get('rerank', 0) * 1000:.0f}ms / total {timings.get('total', 0) * 1000:.0f}ms"
        )
        if timing is not None:
            _recall_s = timings.get("recall", 0.0)
            _recall_end = t_gate + _recall_s
            _fuse_end = _recall_end + timings.get("fuse", 0.0)
            _rerank_end = _fuse_end + timings.get("rerank", 0.0)
            timing["gate"] = (t_entry, t_gate)
            timing["recall"] = (t_gate, _recall_end)
            timing["dense"] = (t_gate, t_gate + timings.get("dense", 0.0) / 1000.0)
            timing["sparse"] = (t_gate, t_gate + timings.get("sparse", 0.0) / 1000.0)
            timing["graph"] = (t_gate, t_gate + timings.get("graph", 0.0) / 1000.0)
            timing["fuse"] = (_recall_end, _fuse_end)
            timing["rerank"] = (_fuse_end, _rerank_end)
            timing["total"] = (t_entry, time.perf_counter())

        rankings = res["rankings"]
        fused = res["fused"]
        graph_rank = res["graph_rank"]
        candidates = res["candidates"]
        folded = res["folded"]
        reranked = res["reranked"]
        rr_tok = res["rr_tok"]
        cand_texts = res["cand_texts"]
        if steps is not None:
            steps[STEP_SPARSE_TERMS] = sparse_terms_of(query)
            steps[STEP_GRAPH] = graph_rank.to_step()
            steps[STEP_RECALL] = [
                {"channel": ch, "rank": r, "point_id": pid}
                for ch, pids, _w in rankings for r, pid in enumerate(pids, 1)
            ]
            by_pid = {c["point_id"]: c for c in candidates}
            steps[STEP_RRF] = [
                {"resource": resources, "score": float(score),
                 "id": (by_pid.get(point_id) or {}).get("id", str(point_id)),
                 "text": (by_pid.get(point_id) or {}).get("child_text", "")}
                for point_id, score, resources in fused
            ]
            steps[STEP_CANDIDATES] = [[c["point_id"], c["id"]] for c in candidates]
            steps[STEP_DEDUP] = {
                "enabled": DEDUP_BY_PARENT,
                "去重前候选": res.get("pre_dedup", len(candidates)),
                "kept": len(candidates),
                "folded": len(folded),
                "folded_ids": [c["id"] for c in folded],
                "说明": TRACE_NOTES["去重"] if DEDUP_BY_PARENT else "RAG_DEDUP_BY_PARENT=0",
            }
        if not candidates:
            if timing is not None:
                timing["total"] = (t_entry, time.perf_counter())
            return _empty_search_result(steps)

        if steps is not None:
            if rr_tok is None and RERANK_BACKEND == "http":
                rr_tok = self._get_rerank_tokenizer_only()
            rr_rows = []
            for idx, score in reranked:
                text = cand_texts[idx]
                row = {
                    "id": candidates[idx]["id"],
                    "fused_rank": res.get("candidate_fused_rank", {}).get(candidates[idx]["id"]),
                    "score": float(score),
                    "tokens": len(rr_tok.encode(text)) if rr_tok is not None else None,
                    "text": text,
                    "scored_field": ("parent_text" if RERANK_ON == "parent" else "contextual_text"),
                    "送入上限": None,
                    "被截断": None if rr_tok is None else False,
                }
                rr_rows.append(row)
            steps[STEP_RERANK] = rr_rows

        output = []
        for idx, score in reranked:
            c = candidates[idx]
            src = _source_of(c)
            item = {
                "id": c["id"], "child_text": c["child_text"], "parent_text": c["parent_text"],
                "source": src, "contextual_text": c["contextual_text"],
                "rerank_score": score, "parent_id": c.get("parent_id", ""),
                "chunk_index": c.get("chunk_index"), "total_chunks": c.get("total_chunks"),
            }
            if SOURCE_FIELD != "source":
                item[SOURCE_FIELD] = src
            output.append(item)
        if len(output) < top_k:
            log(f"⚠️  去重后只有 {len(output)} 个不同父块，少于 top_k={top_k}；按实返回（不补同父子块）")
        confidence = results_confidence(output)
        if steps is not None:
            steps[STEP_RESULTS] = output
            steps[STEP_RESULT_COUNT] = {
                "返回": len(output), "请求 top_k": top_k,
                "候选池": len(candidates), "说明": TRACE_NOTES["条数"],
            }
            steps[STEP_CONFIDENCE] = confidence
        if _qc is not None and output:
            with _query_cache_lock():
                _qc[_qck] = copy.deepcopy(output)
        if timing is not None:
            timing["total"] = (t_entry, time.perf_counter())
        return (output, steps) if return_steps else output


# ── 单轮编排 ──
def _stream_chunks(events, ledger):
    """事件流 → st.write_stream 的文本块迭代器；同时把账本写进 ledger（供收尾装配）。

    这是原 drain_events 事件契约的唯一存续（消费点收缩为 UI 流式渲染一处；drain_events
    本体已随 write_stream 改造退场，契约检查迁入本函数，单一实现不搬家）：
      · 词表外的 kind（含二次 RETRIEVAL，首事件须已被 first_retrieval 取走）直接抛错——
        兜底会把「词表分叉」伪装成正常结尾；
      · done 契约上一次流只有一个，重复 = 生产方违约（真实历史形态：错误后服务端又补
        {"done":true}）。重复会掩盖失败轮、last-wins 静默覆盖，至少要告警——★ 只在
        "真的重复"才打这一行，别让每个正常轮次都在日志里留"生产方违约"。
    错误块只记账**不当正文流出**（收尾时经 st.error + hint 独立装配，rag.log 同步留痕）。
    ledger：{"thinking": [chunk…], "answer": […], "error": […], "done": dict}——done 空
    dict = 未见 done（Stop / 失败），由调用方按旧判据处理。
    """
    for kind, payload in events:
        if kind == EVENT_DONE:
            if ledger["done"]:
                log("⚠️  事件流出现重复 done（生产方违约：此前值被覆盖，done_reason 等字段以最新的为准）")
            ledger["done"] = payload
        elif kind == EVENT_THINKING:
            ledger["thinking"].append(payload)
            yield payload
        elif kind == EVENT_DELTA:
            ledger["answer"].append(payload)
            yield payload
        elif kind == EVENT_ERROR:
            log(f"⚠️  生成流中途错误: {payload}")
            ledger["error"].append(payload)
        elif kind == EVENT_RETRIEVAL:
            raise RuntimeError(f"事件契约被绕过：{EVENT_RETRIEVAL!r} 必须由消费方 next() 先行取走（first_retrieval）")
        else:
            raise RuntimeError(f"_stream_reply 收到词表外事件: {kind!r}（首事件须由消费方 next() 消费）")


def first_retrieval(events):
    """消费事件流的首事件（恒为 RETRIEVAL）并返回其 payload。

    事件契约被任何一侧绕过（比如上游调整了顺序）都必须在消费点显式暴露：靠 next() 的
    元组展开虽然不会崩，但会把 retrieval 误当成 thinking/delta 的下游通道。断言在此，
    让非契约形态当场报错而不是静默错位。
    """
    kind, payload = next(events)
    if kind != EVENT_RETRIEVAL:
        raise RuntimeError(f"事件契约被绕过：首事件不是 {EVENT_RETRIEVAL!r} 而是 {kind!r}")
    return payload


def _ms_from_ns(value):
    """Ollama 的纳秒时长 → 毫秒；缺失/非法/负数 → None（不编造 0）。"""
    try:
        ns = float(value)
        return round(ns / 1e6) if ns >= 0 else None
    except (TypeError, ValueError):
        return None


SLOW_TTFT_S = 60.0   # 首字 ≥ 这个数 = 极慢（模型冷加载 / 整段 prefill 重算）
SLOW_TPS = 1.0       # 解码 < 这个数 = 极慢（算力不足 / 换页）


def _slow_hint(ttft_s, tps):
    """慢轮归因（**只写日志**，不改任何行为）。阈值取"明显异常"档 —— 2vCPU 容器正常也就
    1–4 tok/s，按 3 tok/s 报警只会天天误报。"""
    hints = []
    if ttft_s is not None and ttft_s >= SLOW_TTFT_S:
        hints.append(f"首字 {ttft_s:.0f}s：查 load_duration/prefill（冷加载或整段重算）")
    if tps is not None and tps < SLOW_TPS:
        hints.append(f"解码 {tps:.1f} tok/s：算力/换页（对比内存水位与动态模型窗口）")
    return "；".join(hints) or None


def _tps_from_done(done_info):
    """整轮解码速率 = eval_count / eval_duration(ns)。缺任一或 ≤0 → None。"""
    if not isinstance(done_info, dict):
        return None
    try:
        n = int(done_info.get("eval_count") or 0)
        ns = float(done_info.get("eval_duration") or 0)
    except (TypeError, ValueError):
        return None
    if n <= 0 or ns <= 0:
        return None
    return round(n / (ns / 1e9), 2)


def rewrite_query(query, history, *, num_ctx):
    """多轮检索改写：把「最近 N 轮对话 + 本轮问」交给生成模型，合成一条独立完整、可独立
    召回的检索查询（指代消解）。手标上限收益见 evalsets/multi_turn.sample.jsonl +
    `evaluate --compare-rewrite`（ΔRecall@5 来源层 +0.45~0.55）。

    单次非流式请求：温度 0、`num_predict` 封顶、think 关（一行查询，不要思维链）、
    无检索/重排依赖（只占生成槽位一次；NUM_PARALLEL=1 下串行，实测 2B Q4 约 1~2s）。
    返回 (query_used, meta)：
      meta.used   —— 是否真的采用了改写结果（False = 任何失败/空输出，退回原 query）
      meta.elapsed —— 改写请求墙钟（用于 turns 台账诊断首字延迟，改写计入检索段）
    **失败永不阻断本轮**：这是增收益位不是可靠性依赖——阻塞式失败（模型没起、超时、
    HTTP 500）全都只落一条告警，检索带着原 query 继续。无重试（与生成侧同一哲学）。
    """
    msgs = [m for m in history_to_messages(history) if (m.get("role") or "") in ("user", "assistant")]
    msgs = [m for m in msgs if (m.get("content") or "").strip()]
    if not msgs:
        return query, {"used": False}
    tail = msgs[-2 * REWRITE_MAX_TURNS:]
    transcript = "\n".join(
        f"{'用户' if m.get('role') == 'user' else '助手'}：{(m.get('content') or '').strip()[:REWRITE_TURN_CLIP_CHARS]}"
        for m in tail
    )
    prompt = (
        "根据对话历史，把最后要检索的问题改写成一条独立完整、不依赖代词指代的中文检索查询。"
        "保留原问题的语义、限定词与疑问点，不新增对话里没有的假设，不要回答问题，"
        "只输出改写后的这一行查询，不要任何解释。\n\n"
        f"对话历史：\n{transcript}\n\n本轮要检索的问题：{query[:200]}\n改写后的查询："
    )
    t0 = time.monotonic()
    parts = []
    try:
        for kind, delta in stream_chat(
            [{"role": "user", "content": prompt}],
            num_ctx=num_ctx, num_predict=REWRITE_MAX_TOKENS, temperature=0.0, think=False,
        ):
            if kind == EVENT_DELTA:
                parts.append(delta if isinstance(delta, str) else str(delta))
            elif kind == EVENT_ERROR:
                raise RuntimeError(str(delta)[:200])
            elif kind == EVENT_DONE:
                break
    except Exception as exc:
        log(f"⚠️  检索改写失败，用原查询继续: {type(exc).__name__}: {str(exc)[:200]}")
        return query, {"used": False, "failed": type(exc).__name__, "elapsed": round(time.monotonic() - t0, 3)}
    elapsed = round(time.monotonic() - t0, 3)
    # 只取首个非空行：短输出下模型偶发自行加换行/空行；并剥离外层引号包裹（小模型
    # 常把中文引号当“补全话”加在两侧）。
    out = ""
    for line in "".join(parts).strip().splitlines():
        line = line.strip().strip("「」“”")
        if line:
            out = line
            break
    if not out:
        return query, {"used": False, "elapsed": elapsed}
    return out, {"used": True, "elapsed": elapsed, "chars": len(out)}


# ── 生成侧并行预热（2026-11-22）：把 Ollama 的模型装载搬进检索窗口 ──────────────
# 动机：一次问答里 Ollama 只在**检索之后**才被使用，而模型装载（冷启动 3~7s；8G 机器被
# 换页时实测 20s+）全部落在"检索结束 → 首字"这段静默期里。检索（本机 20~40s）期间
# Ollama 完全空闲，正好拿来做装载：空 prompt 的 /api/generate 是 Ollama 官方语义的
# "只装载不生成"，且装载参数与真请求同源（同一个 num_ctx → 同一个 runner，真请求
# 零重载；本机实测：空 prompt 预载 3.6s 后，紧接的 chat load_duration=0.0s）。
# 不改任何检索/生成参数、不改变答案；失败只记一条日志（增收益位，不是依赖）。
PREWARM_ON_TURN = env_bool("RAG_PREWARM_ON_TURN", True)
# 最小间隔（秒）：同一次请求链内多次调用不重复发；也防"连点提问"把预热堆在单槽
# （OLLAMA_NUM_PARALLEL=1）的 Ollama 前面排队。0 = 不限制。
PREWARM_MIN_INTERVAL_S = env_float_min("RAG_PREWARM_MIN_INTERVAL_S", 5.0, 0.0)


def _prewarm_state():
    """预热状态存进程级盒子：模块变量在 Streamlit 下每轮 rerun 归零，间隔闸会失效。

    锁也放进盒子（而不是模块级）：否则两次 rerun 各自持一把锁去改同一个 state，
    间隔闸形同虚设。
    """
    return _process_box(
        "prewarm_state",
        lambda: {"lock": threading.Lock(), "inflight": False, "last": 0.0, "warned": False},
    )


def _prewarm_generation(num_ctx):
    """后台预热生成模型（空 prompt = 只装载不生成），与检索并行、不阻塞本轮。

    只发**装载相关**参数（num_ctx / num_gpu）：采样参数与 runner 装载无关，不带；
    也不发 keep_alive —— 驻留/卸载仍归 Ollama 服务端策略（项目不编排组件行为）。
    """
    if not PREWARM_ON_TURN:
        return
    state = _prewarm_state()
    with state["lock"]:
        if state["inflight"]:
            return
        _now = time.monotonic()
        if PREWARM_MIN_INTERVAL_S and _now - state["last"] < PREWARM_MIN_INTERVAL_S:
            return
        state["inflight"] = True
        state["last"] = _now

    def _run():
        try:
            options = {"num_ctx": int(num_ctx)}
            _ng = _gen_gpu_branch()["num_gpu"]
            if _ng is not None:
                options["num_gpu"] = _ng
            r = _ollama_session().post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={"model": MODEL, "prompt": "", "options": options},
                timeout=min(float(TIMEOUT), 300.0),
            )
            if r.status_code != 200 and not state["warned"]:
                state["warned"] = True
                log(f"⚠️  [预热] 并行预热返回 HTTP {r.status_code}: {r.text[:120]}（不影响本轮）")
        except Exception as exc:
            if not state["warned"]:
                state["warned"] = True
                log(f"⚠️  [预热] 并行预热失败（不影响本轮）: {type(exc).__name__}: {exc}")
        finally:
            with state["lock"]:
                state["inflight"] = False

    threading.Thread(target=_run, daemon=True, name="prewarm-gen").start()


# ── 回答后的空闲预热（2026-11-23）：把 infinity 权重在"用户读答案"的间隙拉回内存 ──
# 本机 8G 实测（同一台、真服务）：
#   全冷一轮 = embed 11.9s + rerank 10.8s + 生成 11.8s ≈ 34.5s
#   回答结束后在空闲期后台打一发 embed+rerank（约 18~28s，用户正在看答案）
#   → 下一轮检索 = embed 7.2s + rerank 4.2s，整轮 ≈ 23.2s（-33%）
# 为什么算"零质量"：只对**同一个已配置模型**发两发最小推理请求，不改任何检索/生成输入；
# 新轮次一开始 token 就变，尚未开始的预热直接放弃（不与新检索抢内存）。
POSTWARM = env_bool("RAG_POSTWARM", True)
# 延迟（秒）：留出"答案已开始被阅读"的窗口；太早会和刚落地的生成抢内存。
POSTWARM_DELAY_S = env_float_min("RAG_POSTWARM_DELAY_S", 12.0, 0.0)


def _postwarm_state():
    return _process_box(
        "postwarm_state",
        lambda: {"lock": threading.Lock(), "token": 0, "inflight": False},
    )


def _cancel_postwarm():
    """新一轮开始：让尚未开跑的预热作废（已开跑的那发不打断，只作废后续）。"""
    state = _postwarm_state()
    with state["lock"]:
        state["token"] += 1


def _warm_infinity_once():
    """打一发最小推理把 embeddings/rerank 拉热；失败静默（增收益位，不是依赖）。"""
    import contextlib

    with contextlib.suppress(Exception):
        session = _model_http_session()
        timeout = min(float(MODEL_HTTP_TIMEOUT), 120.0)
        session.post(f"{EMBED_URL}/embeddings",
                     json={"model": EMBED_MODEL_NAME, "input": ["预热"]}, timeout=timeout)
        session.post(f"{RERANK_URL}/rerank",
                     json={"model": RERANK_MODEL_NAME, "query": "预热", "documents": ["片", "段"]},
                     timeout=timeout)


def _schedule_postwarm():
    """回答结束后排一次空闲预热；同一时刻只允许一个预热线程。"""
    if not POSTWARM:
        return
    state = _postwarm_state()
    with state["lock"]:
        state["token"] += 1
        token = state["token"]
        if state["inflight"]:
            return
        state["inflight"] = True

    def _run():
        try:
            if POSTWARM_DELAY_S:
                time.sleep(POSTWARM_DELAY_S)
            with state["lock"]:
                if token != state["token"]:
                    return      # 期间来了新轮次：放弃，别和新检索抢内存
            _warm_infinity_once()
        finally:
            with state["lock"]:
                state["inflight"] = False

    threading.Thread(target=_run, daemon=True, name="postwarm").start()


def run_turn(engine, query, history, *, top_k=None, source=None, book=None, use_context=None, num_ctx=None, num_predict=None, chat=None):
    source = source if source is not None else book
    chat = chat or _CHAT_BACKEND.stream
    top_k = TOP_K if top_k is None else top_k
    use_context = RAG_USE_CONTEXT if use_context is None else use_context
    num_ctx = model_context_window() if num_ctx is None else num_ctx
    # num_predict ≤ 0 = 不限长：请求发 -1，窗口是唯一上限；输入上界与 num_predict 无关
    # （见 plan_generation：输入窗口 = num_ctx - 模板余量，不做输出预留）。
    _raw_predict = int(NUM_PREDICT if num_predict is None else num_predict)
    request_predict = _raw_predict if _raw_predict > 0 else -1
    started = time.time()
    # 分段耗时的时间基：全程 perf_counter（单调、高分辨率），出口是「相对本轮起点的秒」。
    # OTel 的 span 树和 turns.jsonl 的 phases 都从这一份数据生成——口径不分叉。
    _pc0 = time.perf_counter()
    _phases: dict = {}

    def _phase(name, start, end=None, parent=None):
        rec = {
            "start": round(start - _pc0, 4),
            "end": round((time.perf_counter() if end is None else end) - _pc0, 4),
        }
        if parent:
            rec["parent"] = parent
        _phases[name] = rec
    # 本函数不再做内存编排（无 gate/卸载/release，2026-10-24 定稿）：
    # 检索模型首次加载后常驻，生成模型驻留由 Ollama 服务端策略决定；进程异常由 entrypoint
    # 的进程级巡检就地重启（README §11.4）。
    # 生成侧并行预热：检索期间 Ollama 不被使用，正好把"模型装载/显存分配"提前到那里
    # 做（空 prompt = 只装载不生成）。这一步**不改本轮任何请求参数**，只把静默期里
    # 本来要串行付的装载税挪到与检索并行的窗口；失败只记账（见 _prewarm_generation）。
    _prewarm_generation(num_ctx)
    _cancel_postwarm()      # 新轮开始：作废"上一轮排队的空闲预热"，不与本轮检索抢内存
    # 多轮检索改写：仅在开关开且 history>0 时发生（首轮零开销）；失败退回原 query
    # （rewrite_query 内部兜底，永不抛出）。改写耗时计入检索段 elapsed（它就是检索前置）。
    _rewrite_meta = None
    if RAG_REWRITE and history:
        _t_rw0 = time.perf_counter()
        query, _rewrite_meta = rewrite_query(query, history, num_ctx=num_ctx)
        _phase("rewrite", _t_rw0)
    _t_ret0 = time.perf_counter()
    _timing: dict = {}
    results = engine.hybrid_search(query, top_k=top_k, source=source, timing=_timing)
    _t_ret1 = time.perf_counter()
    _phase("retrieve", _t_ret0, _t_ret1)
    for _span_name, _span in _timing.items():
        if _span_name in ("cache_hit", "total"):
            continue
        _phase(f"retrieve.{_span_name}", _span[0], _span[1], parent="retrieve")
    if _timing.get("cache_hit"):
        _phases["retrieve"]["cache_hit"] = True
    confidence = results_confidence(results)
    elapsed = time.time() - started
    _t_plan0 = time.perf_counter()
    plan = plan_generation(results, history, query, num_ctx, use_context=use_context)
    _phase("plan", _t_plan0)
    # 唯一事件契约：首事件恒为 RETRIEVAL，之后 thinking/delta/error/done；检索为空也照常生成。
    # 诊断只报**实际发出**的内容：gen（plan["stats"]）就是装配真正执行后统计出来的
    # （context_docs_kept/context_partial/query_truncated/…），不再另拼一套 steps。
    yield EVENT_RETRIEVAL, { "query": query, "rewrite": _rewrite_meta, "results": results, "confidence": confidence, "gen": plan["stats"], "elapsed": elapsed }
    answer_chars = 0
    # 预算参数必须真的进请求（见 stream_chat 文档）：chat 可调用对象须接受这两个关键字。
    # **无重试、无长度/时间闸**：本轮生成原样转发，窗口（num_ctx）与上下文移位是唯一边界；
    # 空答 / done_reason=length / 报错照原样交给上层（空答不入历史、错误照常显式）。
    _gen_t0 = time.time()
    _gen_pc0 = time.perf_counter()
    # 两个"首块"口径必须分开（2026-11-22 修正）：
    #   _first_chunk_pc = 首个**任何类型**块的时刻（思维链也算）—— 用户在页面上看到
    #     "开始输出了"的真实时刻，也是 ttft/换页税该用的口径；
    #   _first_delta_pc = 首个**正文**块的时刻（旧口径）—— 只用于回答"思考了多久才写正文"。
    # 旧实现只记后者，think 开着时 300~900 个思维链 token 全被算进 "prefill"，
    # 台账里 ttft=37.3s 而服务端 prefill 只有 9.7s，凭空多出 27s 被错记成换页税。
    _first_chunk_pc = None
    _first_delta_pc = None
    _done_info = None
    _error_text = None
    for kind, delta in chat(plan["messages"], num_ctx=num_ctx, num_predict=request_predict):
        if kind in (EVENT_THINKING, EVENT_DELTA) and _first_chunk_pc is None:
            _first_chunk_pc = time.perf_counter()
        if kind == EVENT_DELTA:
            if _first_delta_pc is None:
                _first_delta_pc = time.perf_counter()
            answer_chars += len(delta)
        elif kind == EVENT_DONE:
            # done 的字段在台账里被消费前先快照（本函数要捕 done_reason/计数，转发的
            # dict 会继续携带原字段，消费方无感知差异）
            _done_info = {
                "done_reason": (delta or {}).get("done_reason"),
                "eval_count": (delta or {}).get("eval_count"),
                "prompt_eval_count": (delta or {}).get("prompt_eval_count"),
                "eval_duration": (delta or {}).get("eval_duration"),
                "prompt_eval_duration": (delta or {}).get("prompt_eval_duration"),
                "load_duration": (delta or {}).get("load_duration"),
            }
            delta = { **delta, "answer_chars": answer_chars, "elapsed": elapsed, }
        elif kind == EVENT_ERROR:
            _error_text = str(delta)[:300]
        yield kind, delta
    # ── 单轮台账（可选诊断）：done = 一次完整"检索→生成"循环；
    # error = 失败轮；两者都不落 = 被 Stop 中断（上游 close，本轮已知许不完整，不记）──
    _status = "done" if _done_info is not None else ("error" if _error_text else "stopped")
    if _status != "stopped":
        _gen_pc1 = time.perf_counter()
        _phase("generate", _gen_pc0, _gen_pc1)
        # phase 边界用**首个任何类型块**（思维链也算）：旧实现用首个正文块，think 开着时
        # 300~900 个思维链 token 全被算进 generate.prefill，OTel 瀑布里"预填充 37s"其实是
        # "预填充 9.7s + 思考 27s"，归因直接错。
        if _first_chunk_pc is not None:
            _phase("generate.prefill", _gen_pc0, _first_chunk_pc, parent="generate")
            _phase("generate.decode", _first_chunk_pc, _gen_pc1, parent="generate")
        if _first_delta_pc is not None and _first_chunk_pc is not None and _first_delta_pc > _first_chunk_pc:
            _phase("generate.thinking", _first_chunk_pc, _first_delta_pc, parent="generate")
        # prompt 估算由 plan_generation 算好存在 stats 里（整轮只算一次），这里直接取用
        _prompt_tok_est = plan["stats"].get("prompt_tokens_est")
        if _prompt_tok_est is None:
            _prompt_tok_est = message_tokens(plan["messages"])
        # ttft = 请求发出 → **首个任何类型块**（思维链也算），与函数文档"正文/思维"一致：
        # 用户看到"开始输出"就是这一刻。
        _ttft = round(_first_chunk_pc - _gen_pc0, 3) if _first_chunk_pc is not None else None
        # 正文首块（旧 ttft 口径）：think 开启时它比 ttft 晚得多，单列一项便于对历史数据
        # 保留可比性（tools/turn_stats.py 若按 ttft 画图，语义由这两列自己说明）。
        _content_first = (
            round(_first_delta_pc - _gen_pc0, 3) if _first_delta_pc is not None else None
        )
        _tps = _tps_from_done(_done_info)
        # 换页税（2026-11-22）：首字墙钟 − 服务端自报 prefill = 装载/换页/排队吃掉的时间。
        # 台账里 ttft 与 prefill_ms 各自都对，但"差"才是本机 8G 双模型栈互踢的代价：
        # 正常应接近 0；几百 ms~几秒=模型装载；20s 量级=权重被换出后重新读盘。
        # 只加观测，不改任何行为。
        _prefill_ms = _ms_from_ns((_done_info or {}).get("prompt_eval_duration"))
        _paged_in_ms = (
            max(0, round(_ttft * 1000) - _prefill_ms)
            if _ttft is not None and _prefill_ms is not None
            else None
        )
        _prefill_count = (_done_info or {}).get("prompt_eval_count")
        # prefill 比值 = 服务端实际 prefill / 装配侧估算：≈1 只有增量被 prefill（前缀缓存
        # 命中）；≫1 整段重算（多轮变慢的主因之一）。
        _ratio = (
            round(_prefill_count / _prompt_tok_est, 2)
            if isinstance(_prefill_count, (int, float)) and isinstance(_prompt_tok_est, (int, float))
            and _prefill_count > 0 and _prompt_tok_est > 0
            else None
        )
        _turn_fields = {
            "status": _status,
            "turn_start": round(started, 3),
            "num_ctx": num_ctx,
            "request_predict": request_predict,
            "history_turns": len(history or []),
            "retrieval_elapsed": round(elapsed, 3),
            "rewrite_used": bool(_rewrite_meta and _rewrite_meta.get("used")),
            "rewrite_ms": (_rewrite_meta or {}).get("elapsed"),
            "rewrite_chars": (_rewrite_meta or {}).get("chars"),
            "gen_elapsed": round(time.time() - _gen_t0, 3),
            "prompt_tokens_est": _prompt_tok_est,
            "history_tokens": plan["stats"].get("used_tokens"),
            "context_tokens": plan["stats"].get("context_tokens"),
            "query_tokens": plan["stats"].get("query_tokens"),
            "over_window": bool(plan["stats"].get("over_window")),
            # 分段耗时（相对本轮起点的秒）：OTel 的 span 树直接吃这一份，
            # 不在 emit 侧重新计时（追溯式 span 与台账同源）。
            "phases": _phases,
            "answer_chars": answer_chars,
            "prompt_eval_count": (_done_info or {}).get("prompt_eval_count"),
            "eval_count": (_done_info or {}).get("eval_count"),
            "done_reason": (_done_info or {}).get("done_reason"),
            # 首字延迟 = 请求发出到第一个正文/思维 chunk 的墙钟（含模型加载与 prefill）；
            # 解码速率只取服务端的 eval_count/eval_duration，两者不可混算（一个是墙钟、
            # 一个是服务端自计，混起来会把"加载慢"记成"吐字慢"）。
            "ttft_s": _ttft,
            "content_first_s": _content_first,
            "tps": _tps,
            "prefill_ratio": _ratio,
            "load_ms": _ms_from_ns((_done_info or {}).get("load_duration")),
            "prefill_ms": _prefill_ms,
            "paged_in_ms": _paged_in_ms,
            "error": _error_text,
        }
        record_turn_stats(_turn_fields)
        otel_emit_turn(_turn_fields)
        if _done_info is not None:
            _hint = _slow_hint(_ttft, _tps)
            log(
                "🧾 单轮台账: "
                f"prompt_eval_count={_prefill_count} "
                f"prompt_tokens_est={_prompt_tok_est} "
                f"prefill_ratio={_ratio if _ratio is not None else float('nan'):.2f} "
                f"eval_count={_done_info.get('eval_count')} answer_chars={answer_chars} "
                f"done_reason={_done_info.get('done_reason')!r} "
                f"retrieval={elapsed:.1f}s "
                f"ttft={_ttft if _ttft is not None else float('nan'):.1f}s "
                f"paged_in={(_paged_in_ms or 0) / 1000:.1f}s "
                f"tps={_tps if _tps is not None else float('nan'):.1f}"
                + (f" 🐢 慢轮: {_hint}" if _hint else "")
            )
        else:
            log(f"🧾 单轮台账: {_error_text}")
        # 轮末排一次空闲预热（Stop 不排：用户还在交互，预热只会抢内存）。
        _schedule_postwarm()


def cmd_process(args=None):
    log("阶段一: 处理数据 (读取 + 分块)")
    return build_chunks()


# ── index 单例锁：同一 artifacts 目录只允许一个重建（index/**sparse** 共用）在跑 ──
# 为什么必须 fail-fast（而不是等待/跳过）：两个 index 会写**同一个**清单/台账
# （write_index_manifest / record_build_stats 的 last-write-wins）并各自建/删集合，
# 别名在两轮之间来回摆，serve 读到反复换代 —— 半截状态比全量失败更难排查（2026-11-10 起
# 稠密写库本身是幂等 upsert，但"两轮构建相互踩"的别名/清单竞态仍在）。
# sparse 同样必须进这把锁：它按启动时的别名目标原地更新向量，index 中途切别名并删除旧集合，
# 会让 sparse 的页更新打到已删除的集合上，留下"已更新前缀 + 旧指纹后缀"的混合态。
# 语义：拿不到锁 = 明确报错退出（exit 1）。"另一个重建正在跑"与"本次跳过重建"是两件事，
# 后者会让调用方以为索引已经更新。
# 实现（2026-11-18 换芯）：filelock.FileLock → fcntl.flock（内核锁）。旧手写实现
# （O_CREAT|O_EXCL + pid/etime 判活 + PID 复用判据 + TOCTOU 复核，~120 行）整体删除：
# 锁的生命周期交给内核 —— 持有进程正常退出、崩溃、kill -9 都由内核自动释放，不存在
# "陈旧锁"这一状态，也就没有接管竞态与 PID 复用误判。锁文件常驻不删：flock 绑定 inode，
# 删除后新进程会锁到新 inode（互斥失效）；filelock 的 _release 同样只 close 不 unlink。
INDEX_LOCK_FILE = os.path.join(_ARTIFACTS_DIR, ".index.lock")
_INDEX_LOCK = FileLock(INDEX_LOCK_FILE, timeout=0)


def _index_lock_holder_text():
    """锁文件里的 `pid 起始时刻`：仅供报错展示（flock 的持有者 pid 不可查询）。"""
    try:
        with open(INDEX_LOCK_FILE, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def acquire_index_lock():
    """取 index 单例锁（index 与 sparse 共用：两个重建并发会互相毁掉共享状态）；
    拿到返回锁路径，被别人持有则抛 RuntimeError（调用方报错退出）。

    acquire(timeout=0) = 只试一次，抢不到立刻 Timeout（不等待、不跳过）。
    """
    # 先读持有者标记：抢锁失败时 filelock 打开锁文件用 O_TRUNC，现场内容已被清空，
    # 只能在尝试前取（读到上一任/空窗时展示"未知"，不拿空串当 pid）。
    holder = _index_lock_holder_text()
    try:
        _INDEX_LOCK.acquire(timeout=0)
    except Timeout:
        who = f"pid={holder}" if holder else "持有者信息未知"
        raise RuntimeError(
            f"另一个 index/sparse 正在运行（{who}，锁 {INDEX_LOCK_FILE}）——"
            f"并发重建会写坏同一份稠密缓存、把 sparse 写到被删除的集合上，本进程直接退出（不等待、不跳过）。"
            f"确认对方已结束后重跑；不要手动删 {INDEX_LOCK_FILE}（锁随持有进程由内核释放，删文件反而破坏互斥）。"
        ) from None
    # 锁内容只服务报错展示：写失败不影响互斥，告警后继续（pid 缺省为"未知"）。
    try:
        with open(INDEX_LOCK_FILE, "w", encoding="utf-8") as f:
            f.write(f"{os.getpid()} {datetime.datetime.now().isoformat(timespec='seconds')}\n")
    except OSError as exc:
        log(f"⚠️  index 锁信息写入失败（不影响互斥，仅报错时看不到持有者 pid）: {type(exc).__name__}: {exc}")
    return INDEX_LOCK_FILE


def release_index_lock():
    """释放锁。flock 只可能释放本进程自己持有的那份（无"误删接管者锁"面）；
    失败只告警，不影响重建结果。"""
    try:
        if not _INDEX_LOCK.is_locked:
            return
        # 清空持有者标记：下一个持有者写自己的之前，宁可展示"未知"也不显示上一任 pid。
        try:
            with open(INDEX_LOCK_FILE, "w", encoding="utf-8"):
                pass
        except OSError:
            pass
        _INDEX_LOCK.release()
    except Exception as exc:
        log(f"⚠️  释放 index 锁失败（不影响本次重建结果）: {type(exc).__name__}: {exc}")


def cmd_index(args=None):
    log("阶段二: 向量化入库")
    try:
        acquire_index_lock()
    except RuntimeError as exc:
        log(f"❌ {exc}")
        return 1
    try:
        # finally 覆盖正常返回、异常与 Ctrl-C（KeyboardInterrupt 也走 finally）：
        # 正常路径尽早释放；即使进程直接死亡，flock 也由内核回收，不存在"锁留在盘上"。
        build_index()
    finally:
        release_index_lock()
    return 0


def _corpus_has_searchable_content():
    """corpus 是否至少有一份文档含可检索内容（去 BOM/空白后的纯标点不算，同 build_chunks）。

    曾配查询谓词 _has_searchable_content 做"空查询守卫"；守卫 2026-10-29 已移除
    （查询直接透传检索），本函数现在只判语料侧，无对应查询谓词。
    """
    try:
        paths = _document_paths()
    except _DocGlobConfigError:
        # glob 配错（写死文件名且不存在）≠ "corpus 非空"：return True 会让 gate 报
        # "corpus 非空但从未构建、先跑 process"，用户照做要到 process 内部才看见根因。
        # 让配置错误原样上抛，由命令级兜底给出含检查 RAG_DOC_GLOB/DATA_DIR 的准确提示。
        raise
    except FileNotFoundError:
        # 目录缺失不是"语料为空"：交给上层按"未构建/配置错误"报出来，
        # 不能在这里把两者混成同一个"空语料"出口（否则会静默清库）。
        return True
    for path in paths:
        try:
            text = read_book_text(path)
        except Exception:
            continue
        # 去 BOM（\ufeff 不是 str.strip() 的字符集成员，必须显式剥）：与 docstring 同一口径
        if text.lstrip("\ufeff").strip():
            return True
    return False


def cmd_serve(args=None):
    """真服务单源：只把 env 的地址/端口翻译成 streamlit argv，然后 exec（无门禁、无守卫）。

    启动门禁（Qdrant/Ollama/图/指纹/infinity）已收敛到 probe（supervisord priority 20）；
    priority 只保证 probe 先 spawn，不等待其完成——app 与 probe 并行，7860 先监听。
    本函数是 supervisord app program 的 argv 单点，也是 `python chatbot.py serve` 的直跑入口。
    """
    address = (os.getenv("RAG_BIND_ADDRESS") or "127.0.0.1").strip() or "127.0.0.1"
    log(f"启动 Streamlit 服务: http://{address}:{APP_PORT}")
    # --server.address/--server.port 显式传：CLI 优先级高于 .streamlit/config.toml，
    # 覆盖 RAG_LOCAL_PORT 时两者同步；RAG_BIND_ADDRESS 缺省 127.0.0.1（与 config.toml
    # 回环意图一致），容器由 Dockerfile ENV 设 0.0.0.0。headless=true：无浏览器环境不挂 UI。
    os.execv(sys.executable, [ sys.executable, "-m", "streamlit", "run", __file__, "--server.address", address, "--server.port", str(APP_PORT), "--server.headless", "true", ])


def _retry_session(budget, status_retries=3):
    """带重试的 HTTP 会话：**等待与重试全部交给 urllib3.Retry 组件**，本文件不写循环。

    项目纪律（2026-11-22）：不手写轮询/自旋/sleep 等待——那不是业务逻辑，是传输层的
    职责，已由生态组件实现（HTTPAdapter + Retry：连接级指数退避、5xx 自动重试；
    "服务端还在装载"的等待由 read 超时承担）。本函数只做参数换算：把 budget（允许
    等的秒数）折算成连接重试次数（指数退避 2/4/8…s，单次上限 120s），sleep 由组件做。
    """
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    budget = max(10.0, float(budget))
    retries, slept = 1, 0.0
    while slept < budget and retries < 8:
        slept += min(120.0, 2.0 ** (retries + 1))
        retries += 1
    session = requests.Session()
    session.trust_env = False   # 127.0.0.1 不吃任何系统代理
    session.mount("http://", HTTPAdapter(max_retries=Retry(
        total=retries + status_retries,
        connect=retries,          # 端口还没起：组件按指数退避重连
        read=2, status=status_retries,    # 5xx（装载中）自动重试
        other=0,
        backoff_factor=2.0,
        status_forcelist=(500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "POST"}),
        raise_on_status=False,
    )))
    return session


def _probe_infinity(port, embed_model, rerank_model, budget):
    """infinity 真就绪探测：返回 (ok, 已用秒, 归因)。

    旧实现是 while + sleep(1/2) 自旋：先轮询 /health 再轮询两次真打，属于"自己写等待"。
    现在只发**两发请求**（embeddings 一发、rerank 一发）：端口未起由 urllib3.Retry 的
    connect 重试兜底，模型装载期由 read 超时兜底（服务端装载完成前不返回），瞬时 5xx
    由 status 重试兜底——全部是组件行为，本函数没有循环也没有 sleep。
    两侧都 200 = 就绪，并顺带预热首轮前向（用户第一问不背冷启动）。
    """
    base = f"http://127.0.0.1:{port}"
    # 读超时平分给两发请求，下限 30s：装载期服务端挂起不误杀。
    read_to = max(30.0, float(budget) / 2.0)
    session = _retry_session(budget)
    started = time.time()

    def _post(path, body):
        try:
            return session.post(f"{base}{path}", json=body, timeout=(3.0, read_to)).status_code
        except Exception as exc:
            return type(exc).__name__

    emb = _post("/v1/embeddings", {"model": embed_model, "input": ["就绪探测"]})
    if emb != 200:
        return False, time.time() - started, f"embeddings={emb}"
    rr = _post("/v1/rerank", {"model": rerank_model, "query": "就绪探测", "documents": ["片", "段"]})
    if rr != 200:
        return False, time.time() - started, f"rerank={rr}"
    return True, time.time() - started, f"embeddings({emb})+rerank({rr})"



def _ollama_models_present(models_dir):
    """Ollama 模型目录是否至少有一个 manifest（避免容器起来后生成 404 才发现）。"""
    manifests = os.path.join(models_dir or "", "manifests")
    for _root, _dirs, files in os.walk(manifests):
        if files:
            return True
    return False




_OLLAMA_CHAT_TEMPLATE = (
    "{{- if .Messages -}}\n"
    "{{- range .Messages -}}\n"
    "<|im_start|>{{ .Role }}\n"
    "{{ .Content }}<|im_end|>\n"
    "{{ end -}}\n"
    "<|im_start|>assistant\n"
    " thinking\n"
    "{{ end -}}"
)


def _ollama_gguf(models_dir):
    import glob
    candidates = glob.glob(os.path.join(models_dir or "", "*.gguf"))
    return candidates[0] if candidates else None


def _ensure_ollama_model(env, ollama_bin):
    """没有 manifest 但有 GGUF 时，在 Ollama 就绪后执行 ollama create（不是 shell）。"""
    import subprocess
    models_dir = env.get("OLLAMA_MODELS", "")
    if _ollama_models_present(models_dir):
        return True
    gguf = _ollama_gguf(models_dir)
    if not gguf:
        return False
    model = env.get("MODEL", "minicpm5-2b")
    modelfile = os.path.join(models_dir, "Modelfile.chatbot")
    try:
        with open(modelfile, "w", encoding="utf-8") as f:
            f.write(
                f"FROM {gguf}\n"
                f'TEMPLATE """{_OLLAMA_CHAT_TEMPLATE}"""\n'
                "PARAMETER stop <|im_end|>\n"
                "PARAMETER stop </s>\n"
            )
    except OSError as exc:
        log(f"❌ [probe] 无法写 Modelfile: {type(exc).__name__}: {exc}")
        return False
    log(f"[probe] ollama create {model} <- {os.path.basename(gguf)}")
    try:
        result = subprocess.run(
            [ollama_bin, "create", model, "-f", modelfile],
            env=env, capture_output=True, text=True, timeout=1800,
        )
    except Exception as exc:
        log(f"❌ [probe] ollama create 异常: {type(exc).__name__}: {exc}")
        return False
    if result.returncode != 0:
        log(f"❌ [probe] ollama create 失败: {(result.stderr or result.stdout)[-500:]}")
        return False
    return _ollama_models_present(models_dir)


# infinity 就绪预算（秒）的唯一缺省定义（2026-11-11 审计 A3 收敛；2026-11-22 服务消亡后
# 仍单点）：normative 缺省 = 300s 只在这里定义一次；.env 显式设 1200（容器 2vCPU 冷启动
# 实测预算，见 .env 检索侧段）。probe 与预热线都读这里，.env 没写该键时才用 300。
RAG_INFINITY_WAIT = env_int_min("RAG_INFINITY_WAIT", 300, 1)


# ── 启动期指纹自检（probe 专用，只读）──────────────────────────────────────────
def _startup_fingerprint_selfcheck(env):
    """把运行期指纹闸门的前提**提前**打到启动日志：索引里记的分块/词表指纹 vs 当前计算值。

    为什么要在启动期做：闸门（_check_chunk_freshness / _check_lexicon_consistency）只在
    **首轮检索**才触发 —— 部署验收时日志里压根没有 "🔧 分块指纹" 行，要么等用户发一次
    检索，要么上线后才发现旧产物进了镜像（远程部署事故：923236fe7e4acc7c 的旧索引在镜像
    里，首问才炸）。这里在 app spawn 之后、独立守护线程里跑一遍只读核对，把期望行提前写进
    运行日志；tools/ms_release.sh 轮询它作为确定性的发布判据（行格式与闸门日志逐字同款）。

    ★ 只读，绝不自动修复：启动期自动修复/复制 storage 都是**已否决方案** —— 那会把
      "数据与代码同源"偷换成"启动时猜一份"，问题被掩盖而不是被发现。不一致只打
      ❌ [probe] 行动话术交人工处理；异常只 warn，绝不因一次读取抖动拖垮容器      （"状态未知 ≠ 已知不一致"，与闸门的网络豁免同一口径）。
    返回 False = 已确认不一致（cmd_probe 据此退役容器）；True = 通过或跳过（状态未知不阻断）。
    """
    try:
        from qdrant_client import QdrantClient
        try:
            port = int(env.get("QDRANT_PORT") or QDRANT_PORT)
        except (TypeError, ValueError):
            port = QDRANT_PORT
        client = QdrantClient(
            host=(env.get("QDRANT_HOST") or QDRANT_HOST),
            port=port,
            api_key=(env.get("QDRANT_API_KEY") or QDRANT_API_KEY) or None,
            timeout=QDRANT_TIMEOUT,
        )
    except Exception as exc:
        log(f"⚠️  [probe] 启动期指纹自检：无法建立 Qdrant 客户端，跳过（不影响服务）: {type(exc).__name__}: {exc}")
        return True
    ok = True   # 已确认不一致会置 False；后续"读取失败/跳过"不能把它翻回 True
    try:
        coll = resolve_collection_name(client)
        try:
            if not client.collection_exists(coll):
                log(f"⚠️  [probe] 启动期指纹自检：集合 {coll} 不存在（尚未建库），跳过比对（不阻断启动）")
                return True
            pts, _ = client.scroll(
                collection_name=coll, limit=1, with_payload=[CHUNK_FINGERPRINT_FIELD], with_vectors=False,
            )
        except Exception as exc:
            log(f"⚠️  [probe] 启动期指纹自检：读取集合 {coll} 失败，跳过（不阻断启动）: {type(exc).__name__}: {exc}")
            return True
        if not pts:
            log(f"⚠️  [probe] 启动期指纹自检：集合 {coll} 为空（尚未入库），跳过指纹比对（不阻断启动）")
            return True
        # 分块指纹抽首点成立：一个集合只由一次 index 写成（新集合 + 原子切别名），集合内恒一。
        index_fp = (pts[0].payload or {}).get(CHUNK_FINGERPRINT_FIELD)
        try:
            current_fp = _chunking_fingerprint(_sources_fingerprint(_document_paths()))
        except Exception as exc:
            current_fp = None
            log(f"⚠️  [probe] 启动期指纹自检：无法计算当前切分指纹，跳过分块比对（不阻断启动）: {type(exc).__name__}: {exc}")
        if current_fp is not None:
            # 行格式与 _check_chunk_freshness 的闸门日志**逐字同款**：ms_release.sh 用它轮询。
            log(f"🔧 分块指纹: 索引={index_fp} / 当前={current_fp}（一致才放行检索）")
            if index_fp != current_fp:
                ok = False
                log("❌ [probe] 分块指纹不一致：索引由另一份分块产物建成，检索闸门会 fail-closed 拒绝检索。"
                    "处置：在有同一份语料/模型的环境重跑 python chatbot.py process && python chatbot.py index，"
                    "重建产物后重新发布（禁止容器内自动修复）。")
        # 词表指纹不抽首点：sparse 逐页原地更新，中断/跳页会留"已更新前缀 + 旧指纹后缀"，
        # scroll 首点恒属已更新前缀 —— 抽样必过，混合态被静默放过（与闸门共用 _distinct_lexicon_ids）。
        try:
            lex_ids = _distinct_lexicon_ids(client, coll)
            current_lex = lexicon_fingerprint(client)
        except Exception as exc:
            log(f"⚠️  [probe] 启动期指纹自检：词表指纹读取失败，跳过（不阻断启动）: {type(exc).__name__}: {exc}")
            return ok
        if not lex_ids:
            log(f"⚠️  [probe] 启动期指纹自检：集合 {coll} 内没有词表指纹（空集合/旧索引），跳过词表比对")
            return ok
        # 精度链自检（2026-11-01）：清单精度 = 查询侧将要使用的 dtype。构建期预检已保证同一
        # 台机器上两者一致；这里覆盖"构建机 ≠ 运行机"的部署场景，发布日志里能直接看到结论。
        try:
            _mpath = os.path.join(_ARTIFACTS_DIR, "index_manifest.json")
            _idx_prec = None
            if os.path.exists(_mpath):
                with open(_mpath, encoding="utf-8") as _mf:
                    _idx_prec = json.load(_mf).get("embed_precision")
            if EMBED_BACKEND == "http" or RERANK_BACKEND == "http":
                _query_dtype = runtime_infinity_dtype(env)
            else:
                _query_dtype = "float16" if _embed_use_fp16(get_device()) else "float32"
            _query_prec = "fp16" if _query_dtype == "float16" else "fp32"
            if _idx_prec:
                log(f"🧪 精度链: 索引={_idx_prec} / 查询={_query_prec}（backend={EMBED_BACKEND}/{RERANK_BACKEND}, dtype={_query_dtype}）")
                if _idx_prec != _query_prec:
                    ok = False
                    log(f"❌ [probe] 精度链不一致：索引={_idx_prec} 而查询={_query_prec}；"
                        "构建与运行不在同一预算档。处置：用目标机器的内存预算档重跑 index，"
                        "或显式 RAG_INFINITY_DTYPE 对齐后重新发布（禁止容器内自动修复）。")
        except Exception as exc:
            log(f"⚠️  [probe] 精度链自检异常（不影响服务）: {type(exc).__name__}: {exc}")
        if len(lex_ids) > 1:
            log(f"🧮 词表指纹: 索引=混合{json.dumps(dict(lex_ids), ensure_ascii=False)} / 当前={current_lex}")
            log("❌ [probe] 集合内词表指纹混合（sparse 中断/跳页残留：已更新前缀 + 旧后缀，新旧稀疏向量正混同参与融合）。"
                "处置：重跑 python chatbot.py sparse（或重建 index）后重新发布（禁止容器内自动修复）。")
            return False
        index_lex = lex_ids[0][0]
        log(f"🧮 词表指纹: 索引={index_lex} / 当前={current_lex}")
        if index_lex != current_lex:
            ok = False
            log("❌ [probe] 词表指纹与索引不一致：稀疏通道词空间错配，召回会静默下降。"
                "处置：重跑 python chatbot.py sparse 对齐后重新发布（禁止容器内自动修复）。")
    except Exception as exc:
        log(f"⚠️  [probe] 启动期指纹自检异常（不影响服务）: {type(exc).__name__}: {exc}")
        return ok
    finally:
        try:
            client.close()
        except Exception:
            pass
    return ok


# ── probe：supervisord 的一次性启动探针（2026-11-22 服务消除 S2/S7/S8/S10 的落点）──
# 进程生命周期全部交 supervisord（supervisord.conf 是唯一编排面：program + autorestart；
# cmd_all / run-* 已删除）。原 cmd_all 的"启动胶水"收敛为这条探针 —— 它不监督任何人，
# 跑完即退出：
#   qdrant/ollama 有界就绪 → 模型文件存在检查（运行时不再下载，S8）→ ollama manifest
#   缺才从本地 GGUF 补建（ollama create 是本地字节复制，非下载）→ Kùzu 图必选检查
#   （原 cmd_serve 启动门禁语义）→ 启动期指纹自检（tools/ms_release.sh 轮询
#   "🔧 分块指纹" 行做发布验收，必须在 infinity 冷加载等待**之前**打出）→
#   infinity 就绪探测（http 后端；一次请求 + 组件级重试，失败 fail-closed）→ 驻留预热（2026-11-01 教训：
#   boot 期预热不等访客，访客首问不背冷加载）。
# 失败处置继承 cmd_all 的退役语义：打 ❌ [probe] 行后 return 1；conf 载荷看到非 0 会给
# supervisord 发 SIGTERM → 编排整体退出 → 容器退出交平台重启。探针连 import 都没起来的
# 极端情况由载荷里的 bash 兜住（python 退出码非 0 一样杀 supervisord）。
def _probe_http_ready(name, url, budget):
    """HTTP 就绪探测：**一次调用 + 组件级重试**（有应答即算活着）。

    旧实现是 while + sleep(1) 自旋到 deadline（自写轮询）。现在端口未起由 urllib3.Retry
    的 connect 重试兜底、5xx 由 status 重试兜底、等待由 read 超时兜底——本函数没有循环。
    2xx/3xx/4xx 都算活着（4xx = 服务在应答；鉴权/404 不该被误判未就绪）。
    """
    read_to = max(5.0, min(float(budget), 60.0))
    session = _retry_session(budget)
    try:
        code = session.get(url, timeout=(3.0, read_to)).status_code
    except Exception as exc:
        code = type(exc).__name__
    if isinstance(code, int) and 200 <= code < 500:
        log(f"[probe] {name} 就绪: {url}")
        return True
    log(f"⚠️  [probe] {name} 未就绪: {url}（{code}）")
    return False


def _probe_ollama_served(env, timeout=5.0):
    """GET /api/tags 里有 MODEL 就算"生成模型可用"——容器与本地同一判据（不再靠目录推断）。"""
    import urllib.request
    try:
        base = ((env.get("OLLAMA_BASE_URL") or OLLAMA_BASE_URL) or "http://127.0.0.1:11434").rstrip("/")
        with urllib.request.urlopen(f"{base}/api/tags", timeout=timeout) as resp:
            models = json.load(resp).get("models") or []
        want = (env.get("MODEL") or MODEL).strip()
        names = {(m.get("name") or "").strip() for m in models}
        return want in names or f"{want}:latest" in names
    except Exception:
        return False


def _probe_place_gguf(env):
    """把 >100MB 的 GGUF 以 symlink 挂进 Ollama blob 库（不复制字节），返回其路径或 None。

    只覆盖原 _ensure_runtime_models 的"落位"子集：容器冷启动常见形态是"GGUF 在、
    manifest 没在"（OLLAMA_MODELS 是持久盘）。下载/兜底/组级校验已整体删除——
    S8/S12：运行时只做文件存在检查，权重供给归构建期（tools/fetch_models.sh 与 base 烤入）。
    """
    import glob as _glob
    root = os.path.dirname(os.path.abspath(__file__))
    models_dir = (env.get("OLLAMA_MODELS") or "").strip() or os.path.join(root, "ollama_models")
    big = None
    for d in (os.path.join(root, "_gguf"), os.path.join(root, "ollama_models"),
              "/mnt/workspace/models/_gguf", models_dir):
        if not d or not os.path.isdir(d):
            continue
        hits = [p for p in sorted(_glob.glob(os.path.join(d, "*.gguf")))
                if os.path.exists(p) and os.path.getsize(p) > 100_000_000]
        if hits:
            big = hits[0]
            break
    if big is None:
        return None
    if os.path.abspath(os.path.dirname(big)) == os.path.abspath(models_dir):
        return big   # 已在 blob 库里（烤镜像态），不建自指 symlink
    link = os.path.join(models_dir, os.path.basename(big))
    try:
        if os.path.islink(link):
            if os.path.realpath(link) == os.path.realpath(big):
                return link
            os.unlink(link)
        os.makedirs(models_dir, exist_ok=True)
        os.symlink(os.path.abspath(big), link)
        log(f"[probe] GGUF 落位: {os.path.relpath(link, root)} → {os.path.abspath(big)}")
        return link
    except OSError as exc:
        # 建不了（只读盘面等）：返回原路径试 create —— ollama create 的 FROM 用绝对路径，
        # 不依赖 symlink 也成立（blob 拷贝由服务端完成）。
        log(f"⚠️  [probe] GGUF symlink 不可建（{type(exc).__name__}: {exc}），按原路径尝试 create")
        return os.path.abspath(big)


def _warm_resident_model(env=None):
    """编排层自醒驻留探针（2026-11-1 新增；2026-11-22 起由 probe 在 boot 期同步调用）：
    boot 期把生成模型按**回合链同参**驻留进 llama-server，不依赖访客——本体实证：预热链
    挂在 Streamlit 脚本触发上，无人访问时 get_engine() 不执行 → 预热线不启动 → llama 零
    装载，访客首问必背冷加载。端点/payload/参数与 app 侧 _warm 生成探针逐字同源（/api/chat
    + num_ctx=model_context_window() 同一进程内缓存）：访客稍后到达时 app 探针 load 参数
    相同 → 不触发第二次装载（Ollama 仅在 load 参数不同时整模重载，双装载死因正是探针线
    不带 num_ctx）。失败/超时只 warn：回合冷加载兜底，不是正确性闸门。读超时 240s：
    32K 装载 2vCPU 实测 ~15-20s，10 倍余量。
    """
    import requests as _rq
    env = os.environ if env is None else env
    base = ((env.get("OLLAMA_BASE_URL") or OLLAMA_BASE_URL) or "http://127.0.0.1:11434").rstrip("/")
    # 旧实现在这里 while + sleep(1) 轮询 /api/version 60s。现在**不轮询**：直接把
    # chat 请求发出去，端口没起由 _retry_session 的组件级连接重试兜底，读超时 240s
    # 兜住装载期；失败只 warn（回合冷加载兜底，不是正确性闸门）。
    try:
        window = int(model_context_window())
    except Exception as exc:
        log(f"⚠️  [probe] 驻留探针跳过：窗口派生失败 {type(exc).__name__}: {exc}")
        return False
    _t0 = time.time()
    try:
        r = _rq.post(
            f"{base}/api/chat",
            json={"model": env.get("MODEL") or MODEL,
                  "messages": [{"role": "user", "content": ""}],
                  "stream": False, "think": False,
                  "options": {"num_predict": 8, "temperature": TEMPERATURE,
                              "num_ctx": window}},
            timeout=(10, 240),
        )
    except Exception as exc:
        log(f"⚠️  [probe] 驻留探针异常 {type(exc).__name__}: {exc}（不阻断，回合冷加载兜底）")
        return False
    if r.status_code == 200:
        log(f"[probe] 生成模型已驻留（探针 {time.time() - _t0:.1f}s，num_ctx={window}）——访客首问不背冷加载")
        return True
    else:
        log(f"⚠️  [probe] 驻留探针 HTTP {r.status_code}（不阻断，回合冷加载兜底）")
        return False


def cmd_probe(args=None):
    """一次性启动探针（见区块头注释）：全部通过 return 0；任一失败打 ❌ [probe] 后 return 1。

    conf 载荷把非 0 退出码翻译成"给 supervisord 发 SIGTERM"——继承 cmd_all 的
    "依赖不可用就退役容器交平台重启"语义，只是发起者从 Python 主循环换成了探针+编排。
    """
    if args is None:
        args = _build_parser().parse_args(["probe"])
    # 上一次容器/进程可能留下旧标记：先删，app 只认本轮 probe 成功后写的那一个。
    with contextlib.suppress(OSError):
        os.remove("/tmp/probe_ready")
    root = os.path.dirname(os.path.abspath(__file__))
    env = os.environ.copy()
    # 本地（OLLAMA_MODELS 常未设，生成模型在桌面版 Ollama 自己的库）也要给落位/manifest
    # 检查一个确定的目录；容器里 Dockerfile ENV 已设 /mnt/workspace/ollama_models，不动它。
    env.setdefault("OLLAMA_MODELS", os.path.join(root, "ollama_models"))
    # 1) Qdrant：冷载入预算 RAG_QDRANT_WAIT（缺省 300s —— "新数据层首启 + 2vCPU" 实证值）。
    try:
        qd_wait = max(30.0, float((env.get("RAG_QDRANT_WAIT") or "300").strip() or "300"))
    except ValueError:
        qd_wait = 300.0
    if not _probe_http_ready("qdrant", "http://127.0.0.1:6333/healthz", qd_wait):
        log("❌ [probe] Qdrant 未就绪（容器将退出交平台重启；冷载入预算可调 RAG_QDRANT_WAIT）")
        return 1
    # 2) Ollama 服务面。
    if not _probe_http_ready("ollama", "http://127.0.0.1:11434/api/version", 120.0):
        log("❌ [probe] Ollama 未就绪（容器将退出交平台重启）")
        return 1
    # 3) 模型文件存在检查（http 后端才需要；S8：运行时只做存在检查，缺失不再下载）。
    if EMBED_BACKEND == "http" or RERANK_BACKEND == "http":
        for var in ("RAG_EMBED_MODEL_PATH", "RAG_RERANK_MODEL_PATH"):
            rel = (env.get(var) or "").strip()
            target = os.path.abspath(os.path.join(root, rel)) if rel else "<未配置>"
            if not rel or not os.path.isdir(target):
                log(f"❌ [probe] 缺少模型目录 {var}={rel or '<未配置>'} → {target}"
                    "（权重随镜像烤入/构建期 tools/fetch_models.sh 供给；运行时不再兜底下载）")
                return 1
    # 4) 生成模型可用性：/api/tags 有 MODEL 才算；缺 manifest 时从本地 GGUF ollama create 补建。
    if not _probe_ollama_served(env):
        _probe_place_gguf(env)
        ollama_bin = (env.get("OLLAMA_BIN") or "").strip() or "ollama"
        if not _ensure_ollama_model(env, ollama_bin) or not _probe_ollama_served(env):
            log(f"❌ [probe] Ollama 模型 {env.get('MODEL') or MODEL} 不可用且无法本地补建"
                "（/api/tags 无此模型、也没有可 create 的 GGUF；请先 ollama pull 或构建期 tools/fetch_models.sh）")
            return 1
        log(f"[probe] Ollama 模型已本地补建: {env.get('MODEL') or MODEL}")
    # 5) Kùzu 图必选（fail-closed）：原 cmd_serve 启动门禁语义移到探针（app 不再背门禁，
    #    启动顺序上探针先于无穷就绪等待，图缺失在 boot 期即退役容器）。
    try:
        _gb = _graph_backend()
        log(f"[probe] Kùzu 图库: {_gb.stats_line()}")
    except GraphUnavailableError as exc:
        log(f"❌ [probe] Kùzu 图库不可用：{exc}（容器将退出交平台重启）")
        return 1
    # 6) 启动期指纹自检（同步）：指纹行供 ms_release 的 300s 窗口取证，probe 完成行
    #    另走 1500s 窗口；必须在下面的 infinity 冷加载等待（.env 预算 1200s）之前打出。
    #    确认不一致 = 启动失败。
    if _startup_fingerprint_selfcheck(env) is False:
        log("❌ [probe] 启动期指纹自检发现不一致 → 容器将退出交平台重启")
        return 1
    # 7) http 后端：infinity 就绪探测（一次请求，等待由 RAG_INFINITY_WAIT 折算的超时承担）。
    if EMBED_BACKEND == "http" or RERANK_BACKEND == "http":
        port = (env.get("RAG_INFINITY_PORT") or "8001").strip()
        ok, elapsed, detail = _probe_infinity(
            port,
            (env.get("RAG_EMBED_MODEL_NAME") or EMBED_MODEL_NAME),
            (env.get("RAG_RERANK_MODEL_NAME") or RERANK_MODEL_NAME),
            float(RAG_INFINITY_WAIT),
        )
        if not ok:
            log(f"❌ [probe] infinity 未就绪（{elapsed:.0f}s，{detail}；冷加载预算可调 RAG_INFINITY_WAIT）"
                "—— 容器将退出交平台重启")
            return 1
        log(f"[probe] infinity 就绪: embeddings/rerank 探测通过（冷加载 {elapsed:.0f}s）")
    # 8) 驻留预热（无论后端）：2vCPU 串行纪律 —— 排在 infinity 就绪之后，不与检索抢核。
    _warm_ok = _warm_resident_model(env)
    # 就绪标记：supervisord 的 app 进程等这个文件才启动（见 supervisord.conf）。
    # 预热失败属非阻断（首问冷加载兜底），不拦 app。
    try:
        with open("/tmp/probe_ready", "w", encoding="utf-8") as _f:
            _f.write("1")
    except OSError:
        pass
    log("[probe] 启动探针通过：qdrant/ollama/模型/图/指纹/infinity 就绪；"
        + ("预热就绪" if _warm_ok else "预热未完成（首问冷加载，不阻断）"))
    return 0


# ── 交互入口：Streamlit 主界面 ──
# 对话显示完全用默认主题：st.chat_message 的默认头像/气泡/间距，不做任何自定义。
def _render_stored_message(msg):
    """历史消息渲染：思维链与正文同栏输出、不做任何区分（只有 RAG_THINK 开启时才会入历史）。"""
    import streamlit as st
    text = msg.get("thinking", "") + msg.get("content", "")
    with st.chat_message(msg.get("role") or "assistant"):
        if text.strip():
            st.markdown(text)
        elif msg.get("error"):
            st.error(msg["error"])


# ── 表驱动：生成失败 → 下一步动作（顺序即优先级；加一类错误只加一行数据）──
def _is_missing_model(low: str) -> bool:
    return "http 404" in low or ("not found" in low and "model" in low)


def _is_oom(low: str) -> bool:
    return "signal: killed" in low or "out of memory" in low


def _is_http_500(low: str) -> bool:
    return "http 500" in low


def _is_connection(low: str) -> bool:
    return "econnrefused" in low or "connection" in low or "timed out" in low


def _is_device_failure(low: str) -> bool:
    return any(k in low for k in ("cuda", "metal", "mps", "vram", "gpu", "device", "insufficient memory"))


_GEN_FAILURE_HINTS = (
    (_is_missing_model,
     "生成模型不在 Ollama 里：看运行日志的 [entrypoint] 拉取行（后台拉取期间问答都会失败，拉完自动恢复）"),
    (_is_device_failure,
     "算力档位与设备实际能力不匹配（auto 不发该字段，此项多为显式 999/整数档跑不动）：改回 RAG_GEN_NUM_GPU=auto 让引擎自调，或 0 关回 CPU；驱动/显存问题则先修驱动"),
    (_is_oom,
     "生成进程被系统杀掉（内存超限）：看运行日志的 [entrypoint] [mem] 观测行；窗口已动态用满模型原生上限，持续 OOM 只能升级内存或换更小窗口的模型"),
    (_is_http_500,
     "生成服务返回 500：模型未就绪或进程已被杀，看运行日志的 [entrypoint] 与 /tmp/ollama.log"),
    (_is_connection,
     "连不上生成服务：确认 ollama serve 已启动、OLLAMA_BASE_URL 可达"),
)


def _gen_failure_hint(gen_error):
    """按错误文本给下一步动作：本地与创空间共用同一套判据，只说该错误本身指向的事实。

    顺序即优先级：具体判据在前、泛化判据在后。旧顺序把 "connection" 排在 "http 500"
    之前，含 connection 字样的 500 会被误报成"连不上生成服务"；同时整表漏掉了 404 ——
    而 entrypoint 故意把模型拉取放后台，"模型不在本地"是冷启动期最可能的一类错误。
    实现改为表驱动：新增一类错误只加 (predicate, hint) 一行。
    """
    low = (gen_error or "").lower()
    for matches, hint in _GEN_FAILURE_HINTS:
        if matches(low):
            return hint
    return None


def _stream_reply(events, status=None):
    """流式渲染本轮答案：生成失败与 num_predict 截断必须可见（静默失效违背项目不变量）。
    返回 (thinking, answer, gen_error, done)；done 为空即生成未正常结束（与入历史判据一致）。
    思维链与正文共用同一个输出栏、按到达顺序原样追加——无折叠区、无分开的占位、无任何区分。

    渲染器（2026-10-30 换下旧"0.1s 节流 + 整段替换"）：st.write_stream 官方增量 API，每个
    到账 chunk 只做追加，O(尾块) 替代 O(n)×10fps 的整段重画——长答案在 2vCPU 上不再与解码
    抢 CPU。旧节流常数与"流末 force 对齐防尾块丢"那步随追加式语义整体消失：write_stream
    自持元素、流尽自动终态，不存在"尾块丢失"状态点；错误仍走独立元素（st.error），与已
    流出的正文并存。

    status（可选，st.status 句柄，2026-11-22）：首块之前是服务端 prefill（本机 8G 档
    10~30s，且 Ollama 在 prefill 期间**不吐任何事件**），这段静默期以前在页面上就是
    "什么都没发生"。传进来就把状态条改到"等首字"，首个块一到立刻切终态——**先 next()
    取首块再 chain 接回流**，否则首块会被预取丢掉。首字延迟（从检索结束算起）直接写进
    状态行：台账里 ttft 是同一段墙钟，但只有这里能让用户看见。
    """
    import itertools
    import streamlit as st
    ledger = {"thinking": [], "answer": [], "error": [], "done": {}}
    stream = _stream_chunks(events, ledger)
    if status is not None:
        status.update(label="✍️ 检索完成，模型正在预填充（首字前无正文属正常）…")
    _t_first = time.perf_counter()
    first = next(stream, None)
    _ttft = time.perf_counter() - _t_first
    if status is not None:
        if first is None:
            status.update(label="⚠️ 未收到任何输出", state="error", expanded=False)
        else:
            status.update(label=f"✍️ 首字 {_ttft:.1f}s，输出中…")
    try:
        st.write_stream(stream if first is None else itertools.chain((first,), stream))
    except BaseException:
        # 用户点 Stop（ScriptControlException）或主动重跑：这是 Streamlit 的控制通道，
        # 必须原样上抛。状态条尽力改成终态——停止过程中再发 st 调用可能再抛同一种
        # 控制异常，故用 suppress 兜住**二次**控制异常（不是业务错误），随后 re-raise。
        if status is not None:
            with contextlib.suppress(BaseException):
                status.update(label="⏹ 已停止（用户中止）", state="complete", expanded=False)
        raise
    thinking = "".join(ledger["thinking"])
    answer = "".join(ledger["answer"])
    gen_error = "".join(ledger["error"])
    done = ledger["done"]
    if status is not None:
        if gen_error:
            status.update(label=f"⚠️ 生成中断（首字 {_ttft:.1f}s）：{gen_error[:60]}", state="error", expanded=False)
        elif done:
            status.update(label=f"✅ 首字 {_ttft:.1f}s · 输出 {len(answer)} 字 · 完成", state="complete", expanded=False)
    # 用户点 Stop ＝ 本轮什么都没发生：不补任何提示、不留任何收尾元素，直接返回。
    # 已流出的正文保留（那是自己叫停的现场）；"空答警告"也不该出现 —— 它不是生成失败。
    if not gen_error and not done:
        return thinking, answer, gen_error, done
    if gen_error:
        st.error(gen_error)
        hint = _gen_failure_hint(gen_error)
        if hint:
            st.caption(hint)
    elif not answer:
        # 空答案与错误必须一样显眼：think 开启时预算被思考吃光正是这样收场的
        # （done 齐全、正文 0 字）。⚠️ 成行追加在流式正文之后——追加式渲染没有可"整块
        # 替换"的占位元素，警示就是流后面的独立元素（与 st.warning 并存，都是显眼的）。
        st.markdown("⚠️")
        st.warning(
            "生成正常结束但没有产出任何正文"
            + (f"（done_reason={done.get('done_reason')}, eval_count={done.get('eval_count')}）"
               if done else "")
            + ("：思维链吃掉了输出预算，关掉 RAG_THINK 或调大 RAG_NUM_PREDICT。"
               if THINK else "：调大 RAG_NUM_PREDICT 或换个问法重试。")
        )
    if done and done.get("done_reason") == "length":
        # 调大 num_predict 在 think 开启时会连带撞内存墙（预算同时归思考与正文用），
        # 那种情形下先关思维链才是对的下一步。
        st.warning(
            "⚠️ 生成被 num_predict 截断（done_reason=length）：答案没写完。"
            + ("先关 RAG_THINK（思考与正文共用预算），确实需要思维链再调大 RAG_NUM_PREDICT。"
               if THINK else "调大 RAG_NUM_PREDICT。")
        )
    return thinking, answer, gen_error, done


def answer_is_good(gen_error, done, answer):
    """生成是否算"本轮成功"：无错误、有 done 事件、正文非空（trim 后）。
    只供 Streamlit 决定是否入历史（run_turn 的唯一 UI 消费方）；空答/done_reason=length
    原样交上层（done 事件如实携带 answer_chars），不存在"两侧各写一套判据"的问题。
    将来若新增 API 消费点，应让消费方各自声明起闸与否，不要把闸移进 run_turn 层。"""
    return not gen_error and bool(done) and bool(answer and answer.strip())


def _run_assistant_turn(engine, prompt, history):
    """跑一轮检索与生成并渲染；只有生成正常结束且答案非空才把助手消息写进会话历史。"""
    import streamlit as st

    def rollback_orphan_user():
        # 本轮 user 消息由 run_streamlit 先写进会话。失败必须撤掉，否则会话里留下一条
        # 没有配对的孤儿提问，下一轮会被当成历史重发给模型（症状：同题被答两遍）。
        # 只在确认"队尾正是本轮这条 user"时弹，防止误删更早的内容。
        msgs = st.session_state.messages
        if msgs and msgs[-1].get("role") == "user" and msgs[-1].get("content") == prompt:
            msgs.pop()

    def close_events():
        # 中断时**主动**收掉上游流：关掉 events 会一路
        # 触发 stream_chat 的 finally: r.close()，让 Ollama 端看到连接关闭。不主动 close
        # 就只能等异常处理完、脚本栈解开后靠引用计数 GC 触发 GeneratorExit —— 那是不确定的，
        # 断开的生成可能继续烧完 num_predict 才停，而这台 Ollama 是单槽的，期间后续请求全在排队。
        # 已实测（2026-10-11）：close() 循 run_turn 的 for 转发链把 GeneratorExit 打进最内层
        # stream_chat，其 finally 必然执行；生成器已闭/未起时 close() 是无害的 no-op。
        if events is not None:
            try:
                events.close()
            except Exception:
                pass

    events = None
    try:
        events = run_turn(engine, prompt, history, top_k=TOP_K)
        # 首事件恒为 retrieval，必须消费掉（_stream_reply 的事件契约，_stream_chunks 执法）。
        # 最简前端：不建状态栏、不展示资料清单，页面上只出现本轮输入与流式输出。
        first_retrieval(events)
        thinking, answer, gen_error, done = _stream_reply(events)
    except Exception as exc:
        # 只打「类型: 消息」无法定位（stat(None) 这类消息看不出是哪一行）：完整调用栈必须落盘，
        # 页面上同时给出最后一帧（file:line），部署环境读不到 rag.log 时也能直接定位。
        log(f"⚠️  本轮执行异常: {type(exc).__name__}: {exc}")
        log(traceback.format_exc().rstrip())
        frames = traceback.extract_tb(exc.__traceback__)
        own = [f for f in frames if os.path.basename(f.filename) == os.path.basename(__file__)]
        hit = own[-1] if own else (frames[-1] if frames else None)
        where = f"{hit.filename}:{hit.lineno} {hit.name}" if hit else "未知"
        st.error(
            f"本轮执行异常: {type(exc).__name__}: {exc}\n"
            f"出错位置: {where}\n"
            f"完整调用栈: {os.getenv('RAG_LOG_FILE', DEFAULT_LOG_FILE)}"
        )
        close_events()
        rollback_orphan_user()
        return
    except BaseException:
        # Stop 按钮/主动重跑抛的是 ScriptControlException（BaseException 子类），上面的
        # except Exception 接不住 —— 不回滚，孤儿 user 就永久留进会话历史（下一轮被当
        # 历史重发，同题被答两遍）。回滚后原样上抛：这个异常是 Streamlit 完成停止/重跑
        # 的通道，吞掉会把"停"变成"继续跑完"。
        # 先 close_events 再回滚：停止要求**确定**中止生成（关连接），不能只停在 UI 层。
        close_events()
        rollback_orphan_user()
        raise
    # 生成失败或空答案：不入历史（且 rollback 本轮 user）。gen_error 也进判据（不只依赖
    # "error 必不产出 done"这个上游契约）——一旦生产侧违约，残缺答案也不会被当成完整回复留下。
    if not answer_is_good(gen_error, done, answer):
        if gen_error:
            log(f"⚠️  生成失败，本轮回复未写入历史: {gen_error[:300]}")
        elif not done:
            log("⚠️  生成未正常结束（无 done 事件），本轮回复未写入历史")
        else:
            log("⚠️  生成为空答案，本轮回复未写入历史")
        rollback_orphan_user()
        return
    entry = {"role": "assistant", "content": answer}
    if THINK and thinking:
        entry["thinking"] = thinking
    st.session_state.messages.append(entry)


def _st_engine():
    import streamlit as st
    return st.cache_resource(show_spinner=False)(get_engine)()


# ── 登录门（唯一模式：本地手机号，2026-10-28 定稿）──────────────────────────────
# 1=启用（默认），0=关闭直接进应用。**不再接第三方 IdP**：没有 st.login / [auth] / OAuth。
# 身份 = 自报手机号（无密码、无短信、无验证码）—— 这是"内测识别"，不是认证；知道别人
# 号码就能冒用，安全边界只能靠"小范围 + 看日志"。
# 持久化只能靠 st.query_params（纯 Streamlit 没有写 Cookie 的 API）：同标签页刷新能保住，
# 换浏览器/新标签页要重新登录。
LOGIN_ENABLED = env_bool("RAG_LOGIN_ENABLED", True)
# 会话有效期：闲置滑窗 + 绝对上限。每次 rerun 续期（"用多久延多久"），超时回登录页。
LOGIN_IDLE_TTL_S = env_int_min("RAG_LOGIN_IDLE_TTL_S", 3600, 60)
LOGIN_ABS_TTL_S = env_int_min("RAG_LOGIN_ABS_TTL_S", 43200, 60)


def _login_state():
    """进程内会话表：sid -> {phone, fp, ip, xff, ua, created, last_seen}。"""
    return {"lock": threading.Lock(), "sessions": {}}


def _login_registry():
    """跨会话单例（官方扩展点 @st.cache_resource）。单进程有效；重启即全员重登。"""
    import streamlit as st
    return st.cache_resource(show_spinner=False)(_login_state)()


def _login_fingerprint(st):
    """设备指纹（best-effort）：UA + 语言 + 时区。**不绑 IP** —— 手机切网就掉线不值得。"""
    try:
        hdrs = st.context.headers
        raw = "|".join([
            hdrs.get("user-agent", ""),
            hdrs.get("accept-language", ""),
            st.context.timezone or "",
            st.context.locale or "",
        ])
    except Exception:
        raw = "unknown"
    return hashlib.sha256(raw.encode("utf-8", "ignore")).hexdigest()[:16]


def _login_client_info(st):
    """登录时记一次 ip/xff/ua：创空间前面有网关时 ip 是网关对端，真实客户端看 xff。"""
    try:
        hdrs = st.context.headers
        return {
            "ip": st.context.ip_address,
            "xff": hdrs.get("x-forwarded-for"),
            "ua": (hdrs.get("user-agent") or "")[:120],
        }
    except Exception:
        return {"ip": None, "xff": None, "ua": None}


def _login_purge(reg, now=None):
    """回收过期会话（调用方持锁）：闲置滑窗或绝对上限任一超时就删。返回回收条数。"""
    now = time.time() if now is None else now
    dead = [
        sid for sid, s in reg["sessions"].items()
        if now - s["last_seen"] > LOGIN_IDLE_TTL_S or now - s["created"] > LOGIN_ABS_TTL_S
    ]
    for sid in dead:
        reg["sessions"].pop(sid, None)
    return len(dead)


def _login_register(st, phone):
    """登记一次登录，返回新 sid。手机号原样存（只用于侧栏脱敏展示与日志尾号）。"""
    import secrets
    reg = _login_registry()
    sid = secrets.token_urlsafe(16)
    now = time.time()
    info = _login_client_info(st)
    fp = _login_fingerprint(st)
    with reg["lock"]:
        _login_purge(reg, now)
        reg["sessions"][sid] = {
            "phone": phone, "fp": fp, "created": now, "last_seen": now, **info,
        }
    # 手机号只落尾号；IP 两个都记（网关场景下 ip 不可用，xff 才是真客户端，是否透传待实测）。
    log(f"[auth] 登录 sid={sid[:8]} phone=***{phone[-4:]} ip={info['ip']} "
        f"xff={info['xff']} fp={fp} ua={info['ua']!r}")
    return sid


def _login_touch(sid, st=None):
    """每次 rerun 续期（滑动窗口）。token 无效/过期返回 None。

    设备指纹只做识别记录：变化时告警一次，不拦截（内测登录不是认证）。
    """
    if not sid:
        return None
    reg = _login_registry()
    now = time.time()
    with reg["lock"]:
        _login_purge(reg, now)
        sess = reg["sessions"].get(sid)
        if not sess:
            return None
        sess["last_seen"] = now
        if st is not None and sess.get("fp") and not sess.get("fp_mismatch") \
                and _login_fingerprint(st) != sess["fp"]:
            sess["fp_mismatch"] = True
            log(f"⚠️  [auth] sid={sid[:8]} 设备指纹变化（token 跨设备使用？仅记录，不拦截）")
        return dict(sess)     # 复制出去：调用方不持锁使用


def _login_forget(sid):
    if not sid:
        return
    reg = _login_registry()
    with reg["lock"]:
        reg["sessions"].pop(sid, None)


def _render_login_gate(st):
    """本地登录门：一个按钮 + 手机号。没有密码、验证码与第三方 IdP。"""
    import re
    with st.form("local_login"):
        phone = st.text_input("手机号", max_chars=11, placeholder="11 位手机号")
        submitted = st.form_submit_button("进入", use_container_width=True)
    if not submitted:
        return
    phone = (phone or "").strip()
    if not re.fullmatch(r"1[3-9]\d{9}", phone):
        st.error("手机号格式不对（11 位、1 开头）")
        return
    st.query_params["t"] = _login_register(st, phone)
    st.rerun()


def _log_session_stats(st):
    """登录数 / 会话数记录（只记录，不做准入）。

    Streamlit 运行时自带会话账本：Runtime.instance()._session_mgr.num_active_sessions() /
    list_active_sessions()。**这是内部 API（未公开、无兼容承诺）**，故整段 try/except：
    拿不到就记 None，绝不让观测行为影响主流程。IP 同理是 best-effort：创空间前面有网关时
    st.context.ip_address 是网关对端地址，真实客户端 IP 只能看 x-forwarded-for（是否透传
    取决于平台，故两个都记，便于部署后归因）。
    """
    try:
        from streamlit.runtime import Runtime
        n = Runtime.instance()._session_mgr.num_active_sessions()
    except Exception:
        n = None
    try:
        hdrs = st.context.headers
        ip = st.context.ip_address
        xff = hdrs.get("x-forwarded-for")
        ua = (hdrs.get("user-agent") or "")[:80]
    except Exception:
        ip = xff = ua = None
    log(f"[sess] active_sessions={n} ip={ip} xff={xff} ua={ua!r}")


def run_streamlit():
    import streamlit as st
    global _STATE
    # 纯 Streamlit，无任何 HTML/CSS/JS 注入：界面只用 Streamlit 原生组件与默认主题。
    # wide = 去掉居中最大宽度，整页铺满视口（Streamlit 原生布局参数）。
    st.set_page_config(page_title="console", layout="wide")
    # ── 登录门（本地手机号）：开关开着就必须先登录，没有任何第三方 IdP ──
    if LOGIN_ENABLED:
        _sid = str(st.query_params.get("t") or "").strip()
        _login_sess = _login_touch(_sid, st)
        if not _login_sess:
            if _sid:
                st.query_params.clear()   # 过期/无效 token 不留在地址栏
            _, _c, _ = st.columns([2, 1, 2])
            with _c:
                _render_login_gate(st)
            st.stop()
        st.sidebar.caption(f"👤 {_login_sess['phone'][:3]}****{_login_sess['phone'][-4:]}")
        if st.sidebar.button("退出登录", icon=":material/logout:", use_container_width=True):
            _login_forget(_sid)
            st.query_params.clear()
            st.rerun()
    # 登录数 / 会话数记录：每会话只记一次（rerun 会重跑脚本，不能每次都刷日志）。
    # 只观测、不设限 —— 人数与并发不做闸，能不能跑由内存熔断说了算。
    if not st.session_state.get("_sess_logged"):
        st.session_state["_sess_logged"] = True
        _log_session_stats(st)
    # 先把运行态单例钉到模块变量：脚本线程会在 cache_resource 之外再访问 load_lexicon 等
    # 懒加载，若预热/首查询线程抢先建了一份、脚本线程又建一份，就是"同一进程两套词表"。先
    # 赋值（值来自 cache_resource 指向的同一模块单例），其后所有懒加载都走这一个。
    _STATE = _streamlit_runtime_state()
    _gen_gpu_branch()   # 启动期把算力分档定死并打日志（此后问答路径零检测成本）
    engine = _st_engine()
    # 会话内 TTL 缓存 count：rerun（点数不会变）直接用值，不白等网络；index 中途切别名
    # 是生效过程，TTL 过期后的新 rerun 自然取新数。"按会话只取一次"的旧缓存能骗一整个
    # 长会话（index 已生效仍报 stale 点数）——收集后晚点引入的 TTL 缓存修复了"用户
    # 改了点数但 24h 都没刷新"的错觉。TTL<=0 视为禁用缓存（每次 rerun 都 re-count）。
    _now = time.time()
    _cached = st.session_state.get("collection_count")
    _cached_ts = st.session_state.get("collection_count_ts", 0)
    if _cached is None or COLLECTION_COUNT_TTL_S <= 0 or _now - _cached_ts >= COLLECTION_COUNT_TTL_S:
        try:
            st.session_state["collection_count"] = engine.count()
            st.session_state["collection_count_ts"] = _now
        except Exception as exc:
            st.session_state.pop("collection_count", None)
            st.session_state.pop("collection_count_ts", None)
            st.error(f"无法访问向量库: {type(exc).__name__}: {exc}")
            st.stop()
    if st.session_state["collection_count"] == 0:
        # 同 probe 的 Qdrant 等待：0 条不一定是"没建库"——corpus 空目录是清空语义的合法终态，
        # 让会话原样跑空知识库（检索零命中走纯对话兜底），语料非空才报错指路。
        # 语料全目录扫描跟随 collection_count 的 TTL 失效（B3 同款：TTL 内不重扫，防
        # 每次 rerun 都 O(corpus)——用户放/删文档最多一个 TTL 后被识别）。
        _corp = st.session_state.get("corpus_has_content")
        _corp_ts = st.session_state.get("corpus_check_ts", 0)
        if _corp is None or COLLECTION_COUNT_TTL_S <= 0 or _now - _corp_ts >= COLLECTION_COUNT_TTL_S:
            _corp = _corpus_has_searchable_content()
            st.session_state["corpus_has_content"] = _corp
            st.session_state["corpus_check_ts"] = _now
        if _corp:
            st.error("向量库为空，先跑：python chatbot.py process && python chatbot.py index")
            st.stop()
        st.info(
            "语料已清空，当前是空知识库：检索将一律零命中、问答退化为纯对话。"
            "放入文档后重跑 `python chatbot.py process && python chatbot.py index` 即可恢复检索。"
        )
    if "messages" not in st.session_state:
        st.session_state.messages = []
    for msg in list(st.session_state.messages):
        _render_stored_message(msg)
    # 思维链有无只看 RAG_THINK 配置：开启时思考与正文同行输出（前后端均不区分）。
    if prompt := st.chat_input("", submit_mode="stop"):
        # 孤儿 user 兜底：入队之后、进入 _run_assistant_turn 内部回滚接管之前，Stop/重跑
        # 异常可落在**任意渲染节点**（st.markdown / 进入 with 块），没有任何代码弹出这条
        # user —— 永久留在历史里，下一轮被当历史重发、同题被答两遍（症状原文见
        # _run_assistant_turn 的回滚注释）。用对象身份复核让来 pop：只会弹出"本函数 append
        # 的那条且尚未被 inner 处理"（inner 已回滚时 messages 末尾不再是同一对象，不会二次弹）。
        _user_msg = {"role": "user", "content": prompt}
        try:
            st.session_state.messages.append(_user_msg)
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                _run_assistant_turn(engine, prompt, st.session_state.messages[:-1])
        except BaseException:
            if st.session_state.messages and st.session_state.messages[-1] is _user_msg:
                st.session_state.messages.pop()
            raise


# ── 检索引擎单例与预热（Streamlit 与任何进程内调用共用）──
_ENGINE = None
_ENGINE_LOCK = threading.RLock()


def _warm_engine(engine):
    """后台预热：词表、嵌入/重排模型、生成模型常驻 Ollama；失败仅告警（首查询冷加载兜底）。"""
    def _warm():
        try:
            # L1 值对象只构造一次：把设备/精度/线程数打成一行，事后可归因。
            _profile = build_runtime_profile()
            log(f"[profile] device={_profile.device} dtype={_profile.dtype} amp={int(_profile.amp)} "
                f"threads={_profile.threads}")
            # 词表仍要预热（别名归一是查询路径上的同步调用）；jieba 已随分词组件化整体移除
            load_lexicon()
            # 嵌入/重排按后端预热：http=**等 infinity 真就绪再探**（2026-11-1 运行日志
            # 实证：预热线与 infinity 15s 冷加载赛跑——app 起监听后平台探测立刻触发
            # 预热，第一步 /v1/embeddings 就 ConnectionError 8001，整个 try 头部夭折
            # → 生成探针没跑、本周期 llama 零装载、首问必背冷加载）。改用与 probe
            # 同一实现的 _probe_infinity：成功即 embeddings/rerank 已真打
            # 一发（探针即预热）；失败只 warn，不把检索问题拖垮生成预热。
            _inf_ok = True
            if EMBED_BACKEND == "http" or RERANK_BACKEND == "http":
                port = (os.environ.get("RAG_INFINITY_PORT") or "").strip()
                if not port:
                    m = re.search(r":(\d+)", EMBED_URL)
                    port = m.group(1) if m else "8001"
                # 预热线预算 = min(300, RAG_INFINITY_WAIT 常量)。cap 300 是刻意的：
                # 预热是**增收益位**（失败只 warn，冷加载兜底），不许它把生成预热
                # 拖住 20 分钟（.env 设 1200 是给 probe 的"宁可久等"语义）。
                wait_budget = min(300.0, float(RAG_INFINITY_WAIT))
                _ok, _el, _detail = _probe_infinity(
                    port,
                    (os.environ.get("RAG_EMBED_MODEL_NAME") or EMBED_MODEL_NAME),
                    (os.environ.get("RAG_RERANK_MODEL_NAME") or RERANK_MODEL_NAME),
                    wait_budget,
                )
                _inf_ok = _ok
                if _ok:
                    log(f"[预热] infinity 就绪（{_el:.0f}s），embeddings/rerank 已预热")
                else:
                    log(f"⚠️  [预热] infinity 未就绪({_detail})，检索预热跳过，生成预热继续")
            if EMBED_BACKEND == "torch":
                engine._get_embed()
            if RERANK_BACKEND == "torch":
                engine._get_rerank()
            # 必须看状态码：对未拉取的模型 Ollama 返回 404 而 requests 不抛异常，
            # 旧写法丢弃返回值、直接打印"预热完成"。而 entrypoint 正是把生成模型拉取
            # 放在后台的，冷启动窗口内这次预热必然落在 404 上 —— 唯一的"已预热"信号
            # 成了假信号，首个真故障要等用户提问时的 500 才暴露。
            # 还必须看正文：think 开启时 num_predict 预算会被思考吃光，content 恒为空，
            # 只看状态码会把"能产出 0 个字的生成链路"报成预热成功（判据恒真）。
            # 故预热一律 think=false、给 8 token —— 它验的是链路能出字，不是验思维链。
            # 超时取 OLLAMA_TIMEOUT（不是硬编码 180）：慢冷启动（模型后台拉取/加载）下
            # 探针等得起，才不会把"还在加载"误报成"预热未完成"。
            _branch = _gen_gpu_branch()   # 启动/预热期定档并打一次日志，问答路径只读缓存
            # num_ctx 与回合链同源（2026-11-1 改）：stream_chat 每问都带 num_ctx=动态窗口，
            # 探针若按缺省 ctx 装载，KEEP_ALIVE=-1 驻留的也是错误 ctx —— 用户首问必触发
            # 二次整模重载（运行日志实证：探针 /api/chat 12.3s 装载刚完，02:31:20.6 又起
            # 第二份 llama-server 装载）。探针直接按同源 num_ctx 装载：单条预热线，装载即
            # 驻留正确 ctx，首问零重载。取值失败 model_context_window 内部自带回退档。
            _probe_options = {"num_predict": 8, "temperature": TEMPERATURE,
                              "num_ctx": int(model_context_window())}
            if _branch["num_gpu"] is not None:
                # 分档已定死（_gen_gpu_branch），探针失败**不再**翻档：预热本来就不该改变
                # 问答路径的行为，只负责让失败尽早、显眼地出现。
                _probe_options["num_gpu"] = _branch["num_gpu"]
            _probe_payload = { "model": MODEL, "messages": [{"role": "user", "content": ""}], "stream": False, "think": False, "options": _probe_options, }
            r = _ollama_session().post( API_URL, json=_probe_payload, timeout=TIMEOUT, )
            if r.status_code != 200:
                raise RuntimeError(
                    f"生成模型预热失败 HTTP {r.status_code}: {r.text[:200]}"
                    f"（算力分档 {_branch['name']}，num_gpu={_branch['num_gpu']}；"
                    "设备类失败时置 RAG_GEN_NUM_GPU=0 显式关回 CPU——分档不自动回退）"
                )
            data = r.json() if r.text else {}
            _reply = ((data or {}).get("message") or {}).get("content") if isinstance(data, dict) else None
            if not (_reply or "").strip():
                raise RuntimeError(
                    f"生成模型预热返回空正文（done_reason={(data or {}).get('done_reason')!r}, "
                    f"eval_count={(data or {}).get('eval_count')!r}）—— 链路通但一个字都没产出"
                )
            _warmed = "嵌入/重排/生成" if _inf_ok else "生成（嵌入/重排跳过：infinity 未就绪）"
            log(f"模型预热完成（{_warmed}，探针 {_reply.strip()[:20]!r}）")  # type: ignore[union-attr]
            try:
                with open("/tmp/warm_ready", "w", encoding="utf-8") as _wf:
                    _wf.write("1")
            except OSError:
                pass
        except Exception as exc:
            log(f"⚠️  预热未完成（不影响服务，首次查询冷加载）: {type(exc).__name__}: {exc}")
    threading.Thread(target=_warm, daemon=True).start()


def get_engine():
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            _ENGINE = RAGEngine()
            if PRELOAD_MODELS:
                _warm_engine(_ENGINE)
        return _ENGINE




# ── 工具：分块 A/B 比较 ──
DEFAULT_B = CHUNKS_DB
# 比对列**由 _PAYLOAD_SPEC 派生**（不再手写）：来源字段那一项在产物里的键名由
# RAG_SOURCE_FIELD 决定，比对时统一按规范名 "source" 走 _source_of 读取。
# 手写清单是"多份字段契约表示"里最容易分叉的一份：少一列时比较器遍历不到它，
# 两边都缺就一路打"✅ 完全一致"，字段静默消失无人知（check_schema 现在双向校验兜底）。
FIELDS = [("source" if k == "source" else k) for _f, k, _d in _PAYLOAD_SPEC]
# 记录里来源字段的键名由 RAG_SOURCE_FIELD 决定（可能不是 "source"），比较器必须一并放行。
# SOURCE_PAYLOAD_FIELDS 是这三键的**唯一定义处**（_source_of / _source_filter 共用）。
_LEGACY_CHUNK_FIELDS = {"book"}
_ALLOWED_CHUNK_FIELDS = set(FIELDS) | _LEGACY_CHUNK_FIELDS | {SOURCE_FIELD}
_SOURCE_ALIASES = set(SOURCE_PAYLOAD_FIELDS)


def load(path):
    if not os.path.exists(path):
        sys.exit(f"❌ 找不到文件: {path}")
    if path.endswith(".db"):
        if os.path.abspath(path) != os.path.abspath(CHUNKS_DB):
            sys.exit(f"❌ {path} 不是分块产物库（产物库只认 {CHUNKS_DB}；历史 JSON 归档直接传 .json 路径）")
        _load_meta, data = chunks_db_read()
        if not data:
            sys.exit(f"❌ {CHUNKS_DB} 里没有分块记录（store=chunks 为空），请先跑 process")
        return data
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        sys.exit(f"❌ {path} 不是 JSON 列表（分块产物归档应为记录数组）")
    return data


def show(text, limit=90):
    text = text.replace("\n", "\\n")
    return text[:limit] + ("…" if len(text) > limit else "")


def check_schema(a, b, path_a, path_b):
    """记录字段契约的**双向**校验：多字段（未登记）与少字段都必须报错。

    旧实现只拦"未登记字段"（多），不拦"缺字段"（少）：产物少一列时比较器按 FIELDS
    逐列取值，两列都缺就都取到 None、一路打「✅ 完全一致」—— 字段静默消失被报成通过
    （失效原型：判据只覆盖一半）。这里对两个文件各自的键集各查一次。
    """
    seen = set()
    for rows in (a, b):
        for r in rows:
            if isinstance(r, dict):
                seen |= set(r)
    unknown = sorted(seen - _ALLOWED_CHUNK_FIELDS)
    if unknown:
        sys.exit(f"❌ 分块产物出现未登记字段 {unknown}（{path_a} / {path_b}）：比较器只遍历 FIELDS，未登记字段会被静默忽略。请先登记进 FIELDS。")
    for label, rows in ((path_a, a), (path_b, b)):
        keys: set = set()
        for r in rows:
            if isinstance(r, dict):
                keys |= set(r)
        if not keys:
            continue   # 空文件没有记录可查（总量行已给结论），不当成"缺全部字段"
        missing = sorted(_RECORD_CORE_FIELDS - keys)
        if missing or not (keys & set(SOURCE_PAYLOAD_FIELDS)):
            sys.exit(
                f"❌ {label} 的分块记录缺字段 {missing}"
                f"（来源键需是 {sorted(SOURCE_PAYLOAD_FIELDS)} 之一）——"
                f"比较器按 FIELDS 逐列比对，缺列会被静默当成 None 与空值比较，打出假的「完全一致」。"
            )


def compare_chunks_diff(a, b, allow, path_a, path_b):
    check_schema(a, b, path_a, path_b)
    log("分块结果比较")
    log(f"  A: {path_a}")
    log(f"  B: {path_b}")
    log(f"  允许不同的字段: {sorted(allow) if allow else '（无，要求逐字节相同）'}")
    ok = True
    if len(a) == len(b):
        log(f"[1] 总量: A={len(a)} 条  B={len(b)} 条  ✅")
    else:
        log(f"[1] 总量: A={len(a)} 条  B={len(b)} 条  ❌ 相差 {len(b) - len(a):+d} 条")
        ok = False
    ca, cb = Counter(_source_of(c) or "?" for c in a), Counter(_source_of(c) or "?" for c in b)
    for src in sorted(set(ca) | set(cb)):
        na, nb = ca.get(src, 0), cb.get(src, 0)
        flag = "✅" if na == nb else f"❌ 相差 {nb - na:+d}"
        log(f"      {src}: A={na} B={nb} {flag}")
        if na != nb:
            ok = False
    n = min(len(a), len(b))
    diff: dict = {f: [] for f in FIELDS}
    for i in range(n):
        ra, rb = a[i], b[i]
        for f in FIELDS:
            va = _source_of(ra) if f == "source" else ra.get(f)
            vb = _source_of(rb) if f == "source" else rb.get(f)
            if va != vb:
                diff[f].append((i, va, vb))
    log("\n[2] 字段差异（按列表位置逐条比对）")
    for f in FIELDS:
        if n == 0:
            # 空侧比对：0 差异是"没东西可比"，不是"比过了都一致" —— 报 ✅ 是把无从
            # 判断伪装成通过（总量行已给正确结论，这里给哑签即可）。
            log(f"      {f:16s} —（无可比对记录）")
            continue
        cnt = len(diff[f])
        if cnt == 0:
            log(f"      {f:16s} ✅ 完全一致")
            continue
        allowed = f in allow
        mark = "🟡 在允许范围内" if allowed else "❌ 不允许的改动"
        if not allowed:
            ok = False
        log(f"      {f:16s} {mark}  差异 {cnt} 条 ({cnt / n * 100:.2f}%)")
        for i, va, vb in diff[f][:3]:
            log(f"          位置 {i}: A={show(str(va))}")
            log(f"           {' ' * len(str(i))}      B={show(str(vb))}")
    if diff["child_text"]:
        pos = [x[0] for x in diff["child_text"]]
        log(f"\n[3] ⚠️  正文出现差异，首个位置 = {pos[0]}，最后 = {pos[-1]}（共 {len(pos)} 条）")
        log("     若差异连续延伸到列表末尾，说明是分块边界漂移而非局部文本差异，不应接受该改动。")
    log("\n" + "=" * 78)
    if ok:
        log("✅ 比较通过：差异全部落在允许范围内")
    else:
        log("❌ 比较不通过：出现了不允许的差异")
    return 0 if ok else 1


def cmd_compare_chunks(args=None):
    if args is None:
        args = _build_parser().parse_args(["compare-chunks"])
    unknown = [f for f in args.allow if f not in _ALLOWED_CHUNK_FIELDS]
    if unknown:
        sys.exit(f"❌ --allow 出现未知字段: {unknown}（可用: {sorted(_ALLOWED_CHUNK_FIELDS)}）")
    # 自定义来源键名归一到比对列 "source"
    allow = {("source" if f in _SOURCE_ALIASES else f) for f in args.allow}
    a, b = load(args.a), load(args.b)
    sys.exit(compare_chunks_diff(a, b, allow, args.a, args.b))


# ── 工具：稀疏向量重建 ──
def cmd_sparse(args=None):
    """sparse 权重重建入口：**与 index 共用单实例锁**（INDEX_LOCK_FILE）。

    为什么必须互斥：sparse 按启动时解析的集合名**原地**更新向量，index 中途会原子切
    别名并删除旧目标集合 —— 并发时 sparse 的页更新会打到被删/被换的集合上，留下
    "已更新前缀 + 旧指纹后缀"的混合态（词表指纹闸门虽能事后兜住，但重建已白做）。
    拿不到锁 = 明确报错退出（exit 1），与 index 语义一致。
    """
    try:
        acquire_index_lock()
    except RuntimeError as exc:
        log(f"错误: {exc}")
        return 1
    try:
        return _sparse_rebuild()
    finally:
        release_index_lock()


def _sparse_rebuild():
    from qdrant_client import models
    # 批量重建会话较长：客户端给普通查询 2 倍超时，逐页 scroll 沿用 QDRANT_TIMEOUT。
    client = _qdrant_client(timeout=QDRANT_TIMEOUT * 2)
    # strict：sparse 是**原地写**（update_vectors/set_payload 全部落在"该写的那份集合"上）。
    # 非严格版在 get_aliases 瞬时失败时会静默降级为直读物理名 —— 若本轮间别名已指向重建
    # 后的新集合，这轮 sparse 会写偏、留混合态；锁注释里的失效原型照抄。写不了就别写。
    COLL = resolve_collection_name(client, strict=True)
    info = client.get_collection(COLL)
    total = info.points_count
    log(f"集合 {COLL}: {total} 条（Qdrant 内置 BM25，分词在服务端，options={bm25_options()}）")
    if not total:
        log(f"❌ 集合 {COLL} 为空，无事可做；请先运行: python chatbot.py process && python chatbot.py index")
        return 1
    lexicon_id = lexicon_fingerprint(client)
    # 写入前哨兵自检（fail-fast）：空文本短语必须查不到**任何**点（词表批量产物是惰性的，
    # online=False），一旦命中说明库里存在能把空短语编成稀疏"全词表"向量的非法条目 ——
    # 全部文档都在给它让权重，之后一路问零命中。这轮重建不落盘，先修词表。
    try:
        probe = client.query_points(
            COLL,
            query=models.Document(text=_EMPTY_SPARSE_TEXT, model=BM25_MODEL_NAME, options=bm25_options()),
            using=SPARSE_VECTOR_NAME,
            limit=1,
            timeout=QDRANT_TIMEOUT,
        )
    except Exception as exc:
        # 服务端把空 token 拒收（400/422/empty 类报错）同样符合契约：断言的是"不会算出稀疏向量"。
        # 匹配必须**词边界锚定**：裸子串 "400" 会命中 "timeout after 4000 ms"、点 id、随机
        # 数字 —— 真故障被误判"契约通过"，哨兵形同虚设（它存在的意义就是写盘前 fail-fast
        # 拦坏词表）。再叠一道否定排除：报文里含连接/断言类字样的不是拒收。
        import re as _re
        _msg = str(exc)
        _low = _msg.lower()
        _contract = bool(_re.search(r"\b(?:400|416|422)\b", _msg)) or "empty" in _low
        _noise = bool(_re.search(r"timed?\s*out|connect|refused|unauthor|forbidden|permission|tls|ssl|not\s*found", _low))
        if _contract and not _noise:
            log("  哨兵自检通过: 空短语被服务端拒收/0 命中（符合契约，不落库）")
        else:
            log(f"  ⚠️  哨兵自检无法执行（{type(exc).__name__}: {exc}），校验跳过——不拦截重建")
    else:
        if probe.points:
            log(
                f"❌ 哨兵校验失败: 空短语 {_EMPTY_SPARSE_TEXT!r} 命中 {len(probe.points)} 点 —— "
                "存在把空短语编成'全词表'向量的词表项，重建中止；先修 lexicon/stopwords 再重跑"
            )
            return 1
        log("  哨兵自检通过: 空短语 0 命中")
    t0 = time.time()
    done = 0
    offset = None
    scroll_failures = 0
    # 页更新与 scroll **互不依赖**：页内 id 互不相交，set_payload 写的是同一个 lexicon_id，
    # 故主线程串行推进 scroll 游标（游标链本身必须串行），页更新交给线程池并发发 ——
    # 墙钟从"每页 (scroll + update) 之和"压到"max(scroll, update) + 余量"。
    # 每线程一个 client：带 Document 的请求走客户端私有的 ModelEmbedder，共用会互相 drain。
    workers = INDEX_WRITE_WORKERS or qdrant_write_workers(-(-total // WRITE_BATCH))
    log(f"  稀疏页并发: {workers} 路（每页 {WRITE_BATCH} 点；{hw_report()}）")
    _sparse_worker_state = threading.local()

    def _sparse_worker_client():
        c = getattr(_sparse_worker_state, "client", None)
        if c is None:
            c = _qdrant_client(timeout=QDRANT_TIMEOUT * 2)
            _sparse_worker_state.client = c
        return c

    def _update_page(pts):
        try:
            ids = [p.id for p in pts]
            # 与 build_index 同一份文本（_index_text），否则重算的稀疏向量与稠密侧错配
            points = [ models.PointVectors( id=p.id, vector={SPARSE_VECTOR_NAME: sparse_encode(_index_text(p.payload or {}))}, ) for p in pts ]
            wc = _sparse_worker_client()
            wc.update_vectors(COLL, points=points)
            wc.set_payload(collection_name=COLL, payload={LEXICON_ID_FIELD: lexicon_id}, points=ids)
            return len(pts), None
        except Exception as exc:
            # 单页失败跳页继续，末尾 done != total 照样返回 1（继续但不静默）。
            return 0, f"{type(exc).__name__}: {exc}"

    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    abort = False
    eof = False
    in_flight: dict = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while (not (eof or abort)) or in_flight:
            # 窗口化：在飞页 ≤ 2×并发度（既不饿死 worker，也不把 21255 条 payload 全摊在内存里）
            while (not eof) and (not abort) and len(in_flight) < workers * 2:
                try:
                    pts, offset = client.scroll( COLL, limit=WRITE_BATCH, offset=offset, with_payload=True, with_vectors=False, timeout=QDRANT_TIMEOUT )
                except Exception as exc:
                    # scroll 失败推进不了页 → 同一页重试，只重试一次；连败 2 次即熔断。
                    scroll_failures += 1
                    if scroll_failures >= 2:
                        log(f"❌ scroll 连续失败 {scroll_failures} 次（{type(exc).__name__}: {exc}），无法推进，中止")
                        abort = True
                    else:
                        log(f"  ⚠️  scroll 失败（{scroll_failures}/2），重试同一页: {type(exc).__name__}: {exc}")
                    continue
                scroll_failures = 0
                if not pts:
                    eof = True
                    break
                in_flight[pool.submit(_update_page, pts)] = len(pts)
                if offset is None:
                    # 游标走完 = EOF。**必须在这里判**：qdrant 的 scroll 在 offset=None 时是
                    # "从头再来"，只看"空页"会绕回集合开头无限重扫（实测 done 涨到 130 万）。
                    eof = True
            if not in_flight:
                break
            finished, _unfinished = wait(list(in_flight), return_when=FIRST_COMPLETED)
            for fut in finished:
                size = in_flight.pop(fut)
                n_ok, err = fut.result()
                if err:
                    log(f"  ⚠️  批量更新失败，跳过本页 {size} 条: {err}")
                else:
                    done += n_ok
                    log(f"  {done}/{total}  ({time.time() - t0:.1f}s)")
    if abort:
        return 1
    log(f"词表指纹已回写: {lexicon_id}（{done} 条）")
    if done != total:
        log(f"❌ 只更新了 {done}/{total} 条，请重跑")
        return 1
    sample, _ = client.scroll(COLL, limit=5, with_vectors=True, timeout=30)
    log("  抽样校验（5 条点；**非全量契约**——全量契约由词表指纹闸门承担，抽样只看链路）:")
    for p in sample:
        sp = p.vector.get(SPARSE_VECTOR_NAME)  # type: ignore[union-attr]
        log(f"  校验 point {p.id}: 稠密 {len(p.vector.get(DENSE_VECTOR_NAME, []))} 维, 稀疏 {len(sp.indices) if sp else 0} terms")  # type: ignore[arg-type, union-attr]
    _sparse_wall = time.time() - t0
    record_build_stats({
        "stage": "sparse",
        "wall_s": round(_sparse_wall, 3),
        "collection": COLL,
        "workers": workers,
        "points": done,
        "batches": -(-total // WRITE_BATCH),
        "lexicon_id": lexicon_id,
    })
    log(f"完成: {done} 条，耗时 {_sparse_wall:.1f}s")
    return 0


# ── 工具：词表校验 ──
# 数据目录与词表路径全部走全局配置，不写死文档名或文件名。
ALIAS_PATH = ALIASES_FILE
STOP_PATH = STOPWORDS_FILE
FORBIDDEN_NEGATION = set("不无未莫非没别勿弗毋否亡沒無別罔靡")
FORBIDDEN_DEGREE = set("很太最更极極甚颇頗稍略愈越挺蛮太殊煞")
NOISE_CHARS = set( "的了着过们这那一二三四五六七八九十百千万见说道问答叫唤令教使与在和" "是有将把被大小老好众位个名字等来去出入上下前后里外中而又也都便就却" "只遂因故然若且乃其之于以为所曰我你他她它相再从向往到至及并同连皆亦" "复可会要想知听看望走行坐立笑哭怒喜心手头身口眼声气人家儿子们兮乎者" "也矣焉哉尔汝卿彼此谁每各另别样般些点儿" )


def die(msg: str) -> None:
    """致命错误：打日志后终止本次命令行调用。-O 下 raise 不失效（sys.exit 则是真退出）。"""
    log("错误：" + msg)
    raise SystemExit(1)


def load_documents():
    """读语料文档做词表统计。与分块侧共用 read_document_text：字面量加引号归一这些
    预处理保持一致——两处各写一套读取逻辑，同一文档在两个入口读出两种文本，词表与
    入库正文就描述的不是同一份语料。坏字节转成的 \ufffd 这里剥掉（统计词面无意义）。"""
    docs = []
    name_of = _document_names(_document_paths())
    for p in name_of:
        text = read_document_text(p).replace("\ufffd", "")
        docs.append((name_of[p], text))
    return docs


def raw_byte_report():
    lines = []
    _name_of = _document_names(_document_paths())
    for p in _name_of:
        name = _name_of[p]
        with open(p, "rb") as fh:
            data = fh.read()
        try:
            data.decode("utf-8")
            lines.append((name, len(data), "OK"))
        except UnicodeDecodeError as exc:
            lines.append( (name, len(data), "非法字节 @ %d-%d" % (exc.start, exc.end - 1)) )
    return lines


def count_in_documents(docs, terms):
    out = {}
    for t in terms:
        out[t] = {name: text.count(t) for name, text in docs}
    return out


def longest_first_scan(docs, surfaces):
    by_first = defaultdict(list)
    for s in surfaces:
        by_first[s[0]].append(s)
    for ch in by_first:
        by_first[ch].sort(key=len, reverse=True)
    matched: Counter = Counter()
    crossing: defaultdict = defaultdict(Counter)
    for _name, text in docs:
        i, n = 0, len(text)
        while i < n:
            cands = by_first.get(text[i])
            hit = None
            if cands:
                for s in cands:
                    if text.startswith(s, i):
                        hit = s
                        break
            if hit is None:
                i += 1
                continue
            end = i + len(hit)
            for j in range(i + 1, min(end, n)):
                for a in by_first.get(text[j], ()):
                    if j + len(a) > end and text.startswith(a, j):
                        crossing[a][hit] += 1
                        break
            matched[hit] += 1
            i = end
    return matched, crossing


def competitor_windows(docs, surface, surface_set, limit=4, min_count=2):
    found: Counter = Counter()
    L = len(surface)
    for _name, text in docs:
        start = 0
        while True:
            idx = text.find(surface, start)
            if idx < 0:
                break
            start = idx + 1
            for ext in (1, 2):
                s = idx - ext
                if s >= 0:
                    w = text[s:idx + L]
                    extra = w[:ext]
                    if len(w) == ext + L and all( "\u4e00" <= c <= "\u9fff" for c in w ) and all(c not in NOISE_CHARS for c in extra):
                        if w not in surface_set:
                            found[w] += 1
            r = idx + L
            if r < len(text):
                w = text[idx:r + 1]
                if len(w) == L + 1 and "\u4e00" <= text[r] <= "\u9fff" and text[r] not in NOISE_CHARS and w not in surface_set:
                    found[w] += 1
    return [(w, n) for w, n in found.most_common() if n >= min_count][:limit]


def cmd_verify_lexicon(args=None):
    # 参数经 _build_parser 上收（原为手写 sys.argv 解析：-q/--quiet + 两个可选位置参数）
    if args is None:
        args = _build_parser().parse_args(["lexicon"])
    quiet = bool(args.quiet)
    alias_path = args.alias_path or ALIAS_PATH
    stop_path = args.stop_path or STOP_PATH
    def out(*a):
        if not quiet:
            log(*a)
    problems, warnings = [], []
    out("RAG 词表校验（%s + %s）" % (alias_path, stop_path))   # -q 语义 = 只报问题：标题也是正常明细
    docs = load_documents()
    total_chars = sum(len(t) for _, t in docs)
    out("数据：%d 个文档，合计 %d 字符" % (len(docs), total_chars))
    for name, nbytes, status in raw_byte_report():
        out("    %-8s %9d 字节   UTF-8: %s" % (name, nbytes, status))
    out("    读取方式：utf-8 + errors='replace'（坏字节替换为 U+FFFD）")
    out("")
    out("-" * 78)
    out("[1] 别名表: %s" % alias_path)
    out("-" * 78)
    groups, ap = parse_aliases(alias_path)
    problems += ap
    if not groups:
        # 问题清单原本只在末尾统一打印：die 在这里先退出，根因（哪行没解析出来）就被吞，
        # 只剩"为空"这句结果，照着输出都不知道该改哪一行。
        for p in problems:
            log(f"  ❌ {p}")
        die("别名表为空或无法解析（根因见上）")
    surfaces = []
    for g in groups:
        surfaces.append(g["canonical"])
        surfaces.extend(g["aliases"])
    surface_set = set(surfaces)
    counts = count_in_documents(docs, surfaces)
    matched, crossing = longest_first_scan(docs, surfaces)
    out("别名组数：%d；词面总数：%d" % (len(groups), len(surfaces)))
    out("最长优先扫描：命中 %d 次" % sum(matched.values()))
    missing = [s for s in surfaces if sum(counts[s].values()) == 0]
    for s in missing:
        problems.append( "词面 %r 在 %s/ 中出现 0 次 —— 违反「规范名与别名都必须真实出现」" % (s, DATA_DIR) )
    out("")
    out("    规范名                次数   别名（次数）")
    out("    " + "-" * 72)
    for g in groups:
        c = sum(counts[g["canonical"]].values())
        al = "  ".join( "%s(%d)" % (a, sum(counts[a].values())) for a in g["aliases"] )
        out("    %-10s %8d   %s" % (g["canonical"], c, al))
    out("")
    out("-" * 78)
    out("[2] 子串冲突 / 遮蔽检测（对称替换 + 最长优先）")
    out("-" * 78)
    out("    独立=按最长优先扫描吃掉的次数；包含遮蔽=被更长条目吃掉的次数（同目标=安全）")
    out("    左重叠保护=更长的词面先命中，把短别名挡掉（保护性）")
    out("")
    owner_of = {}
    for g in groups:
        for s in [g["canonical"]] + g["aliases"]:
            owner_of[s] = g["canonical"]
    shadow_rows = []
    for g in groups:
        for a in g["aliases"]:
            tot = sum(counts[a].values())
            ind = matched[a]
            shadow = tot - ind
            if shadow > 0:
                contains = sorted( s for s in surface_set if s != a and a in s and len(s) > len(a) )
                overlaps = [s for s, _c in crossing[a].most_common()]
                same = all(owner_of[s] == g["canonical"] for s in contains)
                shadow_rows.append( (a, tot, shadow, ind, contains, overlaps, same, g["canonical"]) )
    if shadow_rows:
        for a, tot, shadow, ind, contains, overlaps, same, canon in shadow_rows:
            flag = "安全(同归一目标)" if same else "注意(归入别人!)"
            cross_n = sum(crossing[a].values())
            contain_n = max(shadow - cross_n, 0)
            csrc = "%d:%s" % (contain_n, "/".join(contains)) if contains else "0:-"
            osrc = ("%d:%s" % (cross_n, "/".join(overlaps))) if overlaps else "0:-"
            out("    %-8s 总%5d 独立%5d 遮蔽%5d | 包含 %-22s | 左重叠保护 %-16s %s" % (a, tot, ind, shadow, csrc, osrc, flag))
            if not same:
                warnings.append( "%s 的 %d 次出现被更长的条目 %s 先匹配走（分属 %s），不会再落到 %s，请确认更长条目归属" % (a, contain_n, "/".join(contains), "/".join(sorted({owner_of[s] for s in contains})), canon) )
    else:
        out("    （无：本表不含「别名是另一词面子串」的情况）")
    out("")
    out("    竞争窗口（不在词典、但包含某别名的更长汉字串，>=2 次才列出；启发式人工复核）")
    out("          判定原则：更长串与短别名同指=安全，异指则需剔除或加保护。")
    any_comp = False
    for g in groups:
        for a in g["aliases"]:
            wins = competitor_windows(docs, a, surface_set)
            if wins:
                any_comp = True
                out("      %-8s -> %s" % (a, "  ".join("%s(%d)" % w for w in wins)))
    if not any_comp:
        out("      （无）")
    out("")
    out("-" * 78)
    out("[3] 归一自检：最长优先 + 规范名恒等映射（调用方加载逻辑的参考实现）")
    out("-" * 78)
    flat = {}
    for g in groups:
        for s in [g["canonical"]] + g["aliases"]:
            flat[s] = g["canonical"]
    first_idx = defaultdict(list)
    for s in flat:
        first_idx[s[0]].append(s)
    for ch in first_idx:
        first_idx[ch].sort(key=len, reverse=True)
    canon_set = {g["canonical"] for g in groups}
    def normalize(text, identity_canonical=True):
        out_chars, i, n = [], 0, len(text)
        while i < n:
            hit = None
            for s in first_idx.get(text[i], ()):
                if not identity_canonical and s in canon_set:
                    continue
                if text.startswith(s, i):
                    hit = s
                    break
            if hit:
                out_chars.append(flat[hit])
                i += len(hit)
            else:
                out_chars.append(text[i])
                i += 1
        return "".join(out_chars)
    sample = []
    for _name, text in docs:
        step = max(1, len(text) // 120000)
        sample.append(text[::step])
    idem_bad, checked = [], 0
    for s in sample:
        once = normalize(s)
        twice = normalize(once)
        checked += len(s)
        if once != twice:
            bad = next( (i for i in range(min(len(once), len(twice))) if once[i] != twice[i]), min(len(once), len(twice)), )
            idem_bad.append((once[max(0, bad - 12):bad + 12], twice[max(0, bad - 12):bad + 12]))
    out("抽样 %d 字符做归一，规范名是否参与匹配：是" % checked)
    if idem_bad:
        for a, b in idem_bad[:3]:
            out("    非幂等样例：%r -> %r" % (a, b))
        problems.append( "归一不是幂等的（规范名未按恒等映射参与匹配，短别名会二次替换成叠加串）" )
    else:
        out("幂等性：通过 —— norm(norm(x)) == norm(x)，不会出现二次替换叠加")
    # 反例样例从当前词表动态构造：找「别名是规范名真子串」的一组
    demo = next(
        (g["canonical"] for g in groups
         if any(a and a in g["canonical"] and len(a) < len(g["canonical"]) for a in g["aliases"])),
        groups[0]["canonical"],
    )
    out("    反例演示（若加载方忘记把规范名映射到自身）：")
    out("      正确：%s" % normalize(demo))
    out("      错误：%s" % normalize(demo, identity_canonical=False))
    if normalize(demo) == normalize(demo, identity_canonical=False):
        warnings.append("参考实现的正/反例输出相同，说明该样例没覆盖到子串陷阱")
    # 对拍只在"校验的正是线上加载的那张表"时才有意义：normalize_aliases 读的是模块级
    # ALIASES_FILE，传入自定义路径时线上实现根本没换表，硬比只会报假"分叉"。
    same_table = os.path.abspath(alias_path) == os.path.abspath(ALIASES_FILE)
    if not same_table or not ALIASES_ENABLED:
        out("与线上实现对拍：跳过（校验 %s；线上加载 %s，别名开关 %s）" % (
            alias_path, ALIASES_FILE, "开" if ALIASES_ENABLED else "关"))
    else:
        mismatch = []
        for s in sample[:2]:
            got, want = normalize(s), normalize_aliases(s)
            if got != want:
                i = next((k for k in range(min(len(got), len(want))) if got[k] != want[k]), min(len(got), len(want)))
                mismatch.append((got[max(0, i - 12):i + 12], want[max(0, i - 12):i + 12]))
        if mismatch:
            for a, b in mismatch[:2]:
                out("    与线上实现不一致：%r (本文件参照实现) vs %r (normalize_aliases)" % (a, b))
            problems.append( "参照实现与 normalize_aliases 输出不一致 —— 两份实现已分叉，自检结论不可信")
        else:
            out("与线上实现对拍：通过 —— normalize_aliases 输出逐字相同")
    out("")
    out("-" * 78)
    out("[4] 停用词表: %s" % stop_path)
    out("-" * 78)
    swords, sp = parse_stopwords(stop_path)
    problems += sp
    words = [w for w, _ in swords]
    out("停用词数量：%d" % len(words))
    danger = []
    for w in words:
        bad_neg = sorted(set(w) & FORBIDDEN_NEGATION)
        bad_deg = sorted(set(w) & FORBIDDEN_DEGREE)
        if bad_neg or bad_deg:
            danger.append((w, bad_neg, bad_deg))
    if danger:
        for w, bn, bd in danger:
            problems.append( "停用词 %r 含禁止字：否定%s 程度%s —— 过滤后会破坏语义（「不读书」与「读书」会变成同一查询）" % (w, bn or "-", bd or "-") )
    else:
        out("危险性检查：通过 —— 无否定词（不/无/未/莫/非/没/别…）、无程度词（很/太/最/更/极/甚…）")
    name_conflict = sorted(set(words) & surface_set)
    for w in name_conflict:
        problems.append("停用词 %r 同时是别名词典里的词面（会把实体名过滤掉）" % w)
    if not name_conflict:
        out("交叉检查：停用词与别名词典无交集")
    zero_sw = [w for w in words if sum(count_in_documents(docs, [w])[w].values()) == 0]
    for w in zero_sw:
        warnings.append("停用词 %r 在语料中出现 0 次（留着无害，可删）" % w)
    out("")
    out("    停用词              次数    停用词              次数")
    out("    " + "-" * 60)
    sw_counts = count_in_documents(docs, words)
    pairs = [(w, sum(sw_counts[w].values())) for w in words]
    half = (len(pairs) + 1) // 2
    for i in range(half):
        left = "%-8s %8d" % pairs[i]
        right = "%-8s %8d" % pairs[i + half] if i + half < len(pairs) else ""
        out("    %s      %s" % (left, right))
    out("")
    out("=" * 78)
    if problems:
        log("发现问题 %d 处：" % len(problems))
        for p in problems:
            log("  [错误] " + p)
        return 1
    if warnings:
        log("提示 %d 处（不阻断）：" % len(warnings))
        for w in warnings:
            log("  [提示] " + w)
    log("全部通过：别名组 %d 组 / 词面 %d 个 / 停用词 %d 个，均已数据接地，无禁止类停用词。" % (len(groups), len(surfaces), len(words)))
    return 0


# ── 工具：阶段状态与最小重跑指引 ──
def _unknown_suffix(unknown) -> str:
    """存在未验证阶段时给最小重跑指引补一句：未验证 ≠ 通过，先恢复再重跑全套判据。
    旧表把 stale 与 unknown 混排后只看 stale —— 退出码两者同权（有效判据），指引却丢弃。"""
    return "" if not unknown else "；另有未验证阶段（并非通过，先恢复再跑: python chatbot.py stages）"


# ── 表驱动：阶段结论 -> 下一步动作（顺序即优先级；消息可为 (stale, unknown) -> str 以组合动态后缀）──
_STAGE_NEXT_ACTIONS = (
    (lambda stale, unknown: not stale and not unknown, lambda stale, unknown: "全部阶段新鲜，无需重跑。"),
    (lambda stale, unknown: "A" in stale, lambda stale, unknown: "最小重跑: python chatbot.py process && python chatbot.py index" + _unknown_suffix(unknown)),
    (lambda stale, unknown: "B" in stale or "D" in stale, lambda stale, unknown: "最小重跑: python chatbot.py index（稠密走缓存增量）" + _unknown_suffix(unknown)),
    (lambda stale, unknown: "C" in stale, lambda stale, unknown: "最小重跑: python chatbot.py sparse" + _unknown_suffix(unknown)),
    (lambda stale, unknown: "E" in stale, lambda stale, unknown: "最小重跑: python chatbot.py graph-build（Graph 必选）" + _unknown_suffix(unknown)),
)


def _stage_next_action(stale, unknown) -> str:
    for matches, message in _STAGE_NEXT_ACTIONS:
        if matches(stale, unknown):
            return message(stale, unknown) if callable(message) else message
    # stale 为空但有阶段没验过：绝不能落到"全部新鲜"。
    return "有阶段未能完成验证（原因见上）→ 恢复后重跑: python chatbot.py stages"


def cmd_embedpairs(args=None):
    """对拍探针（三侧对拍 + 接收凭证落盘）：本地 torch vs http 服务端 vs **库内实点**。

    同一批固定句子由 A（本地 torch）与 B（http 服务端）各自编码（is_query=False，无
    查询指令差），逐句算 cos；再加 C 侧：从当前 serving 集合按位采 5 个实点，payload
    的 contextual_text 原文送 http 重编码，与**库内已有向量**对算 —— 这一侧背书的不是
    "两引擎同号"，而是"库里那批向量 ≡ 服务端空间"，即 torch→http 收编（服务端 shard
    快照克隆）的信任锚。三侧 min cos ≥ 0.999 判通过，否则退出码 1。
    通过 → 原子写 artifacts/embed_parity.json 接收凭证：index 的收编闸门（legacy
    清单路）拿它与当前嵌入身份/目标集合对账，四判据齐全才允许零重算克隆。
    C 侧缺席（Qdrant 不在）= 对拍结论仍可读，但**凭证不落盘**（收编不可用，如实告知）。
    切换流程：.env 翻 http → start.sh 起 infinity → 跑本命令，绿了才 serve/index。
    """
    texts = (
        "毛泽东在延安文艺座谈会上的讲话",
        "抗日民族统一战线是怎样形成的",
        "新民主主义论是毛泽东的重要著作",
        "The quick brown fox jumps over the lazy dog",
        "空格   制\\t表  与  换行\\n混杂 —— 1949。",
        # 尾部换行探针（2026-11-10 加）：钉死"本地 embed 与服务端 ST 同样剥空白"——
        # 服务端 ST tokenize 前强制 strip；旧本地手写因尾部 \n 多出一个 ▁ token 而偏
        # ~0.003 cos（2026-11-17 本地换 ST 后该漂移源不存在，探针保留作回归钉）。
        "《湖南农民运动考察报告》、星火燎原，各子军将有待于续编。\n",
    )
    log(f"A 侧（本地 torch，is_query=False）编码 {len(texts)} 句，首次加载权重需数十秒…")
    tokenizer, model, device = load_embedding_model()
    _t0 = time.time()
    local = embed(texts, tokenizer, model, device, is_query=False)
    _lcl_s = time.time() - _t0
    log(f"B 侧（http {EMBED_URL}，model={EMBED_MODEL_NAME}）编码同 {len(texts)} 句…")
    _t0 = time.time()
    remote = http_embeddings(texts, is_query=False)
    _rem_s = time.time() - _t0
    import numpy as np
    worst = 1.0
    for i, text in enumerate(texts):
        a, b = np.asarray(local[i], dtype=float), np.asarray(remote[i], dtype=float)
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        worst = min(worst, cos)
        log(f"  [{i}] dim {a.shape[0]} → {b.shape[0]}  cos={cos:.6f}  {text[:14]!r}")

    # ── C 侧：库内实点锚定（收编信任锚）──────────────────────────────────
    # 阈值口径（2026-11-10 定标）：库 = torch 老路产物 vs 服务端 ST 规范（strip）。
    # 全库 40 点扫描：无尾部空白 16 点 min=1.000000（引擎逐位一致）；尾部含空白 24 点
    # min=0.995439（ST strip 余白噪声带）。**C 侧 ≥ 0.99** 的判据仍远高于任何真换模
    # 型/换池化/换归一的掉幅（那些在 0.85-0.95 一档），又让 legacy 库的知名缺陷带
    # 放行收编 —— 金丝雀逐位一致恰恰需要克隆老库，而不是 http 重算打穿旧向量空间。
    worst_c: float | None = None
    anchor_coll = None
    anchor_model = EMBED_MODEL_NAME
    anchor_ids: list = []
    try:
        from qdrant_client import QdrantClient
        _client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, api_key=QDRANT_API_KEY, timeout=QDRANT_TIMEOUT)
        # 锚点必须记**物理集合名**：收编闸门/stages/verify-build 的对账对象都是
        # manifest 里与别名指到的物理名（rag_documents_v1__<build8>），不是别名本身。
        anchor_coll = _current_alias_target(_client) if USE_COLLECTION_ALIAS else COLLECTION_NAME
        if not anchor_coll:
            raise RuntimeError("别名目标读取失败：无法判定当前 serving 的物理集合")
        _n = _client.count(collection_name=anchor_coll, exact=True).count
        _ids = sorted({0, 1, 2, _n // 2, _n - 1}) if _n else []
        pts = _client.retrieve(collection_name=anchor_coll, ids=_ids, with_payload=True, with_vectors=True) if _ids else []
        anchor_ids = [p.id for p in pts]
        c_texts = [str((p.payload or {}).get("contextual_text") or "") for p in pts]
        if len(pts) < len(_ids) or not all(c_texts):
            raise RuntimeError(f"采样只取到 {len(pts)}/{len(_ids)} 条或缺 contextual_text（fragment库残缺）")
        _t0 = time.time()
        remote_c = http_embeddings(c_texts, is_query=False)
        _rem_c_s = time.time() - _t0
        for k, p in enumerate(pts):
            v = p.vector or {}
            _cvec = v.get(DENSE_VECTOR_NAME)
            if _cvec is None:
                raise RuntimeError(f"点 {p.id} 无稠密向量（集合 {anchor_coll} 结构异常）")
            a, b = np.asarray(_cvec, dtype=float), np.asarray(remote_c[k], dtype=float)
            if a.shape[0] != b.shape[0]:
                raise RuntimeError(f"点 {p.id} 维度 {a.shape[0]} ≠ 服务端输出 {b.shape[0]}")
            cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            worst_c = cos if worst_c is None else min(worst_c, cos)
            _txt = (p.payload or {}).get("contextual_text") or ""
            log(f"  [C{k}] 点{p.id} dim {a.shape[0]} → {b.shape[0]}  cos={cos:.6f}  {_txt[:14]!r}")
        log(f"  C 侧 {len(pts)} 点（编号 {anchor_ids}）http 重编码 {_rem_c_s:.2f}s —— 库内向量 ≡ 服务端空间的逐点锚定")
    except Exception as exc:
        log(f"  ⚠️  C 侧不可用（{type(exc).__name__}: {exc}）—— Qdrant 未起或 serving 集合不可读？凭证将不落盘（index 收编不可用）")

    ok = worst >= 0.999 and (worst_c is None or worst_c >= 0.99)
    _verdict = "✅ 对拍通过" if ok else "❌ 对拍不通过"
    _detail = (f"A/B min cos={worst:.6f}（阈 0.999）"
               + (f" / C 侧 min cos={worst_c:.6f}（阈 0.99，余白带）" if worst_c is not None else " / C 侧缺席（凭证不落盘）"))
    log(
        _verdict + f"；本地 {_lcl_s:.2f}s / http {_rem_s:.2f}s / {len(texts)} 句 —— "
        + ("" if ok else "A/B 偏差 = 服务端模型/池化/归一与本地对不上；C 侧偏差过线 = 库内向量不是当前模型空间的产物。"
                        "先修对不上的那侧，再投入检索/index（余白带口径见 _parity_receipt_validate）")
    )
    if ok and worst_c is not None:
        # 三侧全绿 → 接收凭证（原写临时文件 + os.replace 原子落位）。
        receipt = {
            # 两条 cos 线（2026-11-10 定标）：min_cos = A/B 引擎对拍线（严格 ≥0.999）；
            # min_cos_collection_http = C 侧库内锚定线（legacy 库知名 ST-strip 余白带，
            # 阈值 ≥0.99；见 _parity_receipt_validate 的判据说明）。消费端逐条核对。
            "ts": int(time.time()),
            "min_cos": round(worst, 6),
            "min_cos_torch_http": round(worst, 6),
            "min_cos_collection_http": round(worst_c, 6) if worst_c is not None else None,
            "collection": anchor_coll,
            "anchor_points": anchor_ids,
            "model": anchor_model,
            "http_identity": _embed_http_identity(),
            "probes": {"torch_http": len(texts), "collection_http": len(anchor_ids)},
        }
        try:
            _parity_receipt_write(receipt)
            log(f"  接收凭证已落盘: {PARITY_RECEIPT_JSON}（index 收编闸门据此放行服务端快照克隆）")
        except Exception as exc:
            log(f"  ⚠️  凭证写入失败（不影响对拍结论，下次 embedpairs 重试）: {type(exc).__name__}: {exc}")
    elif ok and worst_c is None:
        log("  ⚠️  凭证未落盘（C 侧缺席）：index 的收编闸门将按不适用处理（只剩全量重算）；"
            "连上 Qdrant 且库内有 serving 集合后重跑 embedpairs 即可补发凭证")
    return 0 if ok else 1


def cmd_stages(args=None):
    """逐阶段比对指纹，给出最小重跑命令。
    A 分块（语料/切分变 → process） B 稠密（嵌入身份/凭证漂移 → index 重算或收编）
    C 稀疏（词表/BM25/编码变 → sparse） D 入库（集合缺失/点数不符 → index）"""
    stale = []
    cd_unknown = False

    log("[A] 分块产物")
    # 产物只读一次，A/B/C/D 共用同一份数据：读失败 = 产物坏了，B/D 都判不了。
    chunks = None
    read_failed = False
    if os.path.exists(CHUNKS_DB):
        try:
            _stage_meta, chunks = chunks_db_read()
        except Exception as exc:
            log(f"  ⚠️  读取 {CHUNKS_DB} 失败（产物可能损坏，重跑 process 修复）: {type(exc).__name__}: {exc}")
            read_failed = True
            cd_unknown = True
    n_chunks = len(chunks) if chunks is not None else None
    if read_failed:
        # 产物库读坏时 meta 仍可能是好的：只比 meta 会打出"A ✅ 新鲜"，与上方⚠️
        # 自相矛盾（坏产物被报成新鲜），D 段也会因拿不到点数而无从比对。坏产物 = A 过期。
        stale.append("A")
        log("  ❌ 分块产物库不可读（见上方）-> 需要: python chatbot.py process")
    else:
        try:
            meta = verify_chunks_freshness()
            fingerprint = meta.get("fingerprint")
            old = meta.get("sources") if "sources" in meta else meta.get("books") or {}
            log(f"  ✅ 新鲜（{len(old)} 个文档，指纹 {fingerprint}）")
        except Exception as exc:
            stale.append("A")
            log(f"  ❌ {exc}")

    log("[B] 稠密向量（嵌入身份）")
    if "A" in stale:
        log("  ⏭  A 过期，先重跑 process 再谈 B")
    elif chunks is None:
        log("  ⏭  缺/坏分块产物库，先跑 process（见上方提示）")
    else:
        try:
            # 2026-11-10 嵌入服务化替原 npz 缓存体检：稠密向量的存储是 Qdrant 集合本体，
            # "B 新鲜" = 上一代向量的身份与当前服务身份同键。
            #   · v2 清单：embed_identity 对账（换模型/升 infinity/改嵌入代码都会换键）；
            #   · legacy 清单：对拍凭证四判据承接（min_cos≥0.999 / 身份等 / 凭证集合 ==
            #     清单集合 / 时间戳在位）—— torch 时代的向量由此证明与 http 同锚。
            # 两者都不成立 = index 只能全量重算，B 必须标过期，不能让 A/C/D 全绿时打
            # "无需重跑"（判据恒真式假新鲜）。
            _b_identity = _embed_http_identity()
            _b_manifest = None
            try:
                with open(INDEX_MANIFEST_JSON, encoding="utf-8") as f:
                    _b_manifest = json.load(f)
            except (OSError, ValueError):
                pass
            _b_m_id = _b_manifest.get("embed_identity") if isinstance(_b_manifest, dict) else None
            _b_m_fp = _b_manifest.get("chunk_fingerprint") if isinstance(_b_manifest, dict) else None
            _b_m_coll = _b_manifest.get("collection") if isinstance(_b_manifest, dict) else None
            if not isinstance(_b_manifest, dict):
                stale.append("B")
                log("  ❌ 无 index_manifest -> 需要: python chatbot.py index（首次构建或清单已损坏）")
            elif isinstance(_b_m_id, dict):
                if _b_m_fp != fingerprint:
                    stale.append("B")
                    log(f"  ❌ 清单分块指纹 {_b_m_fp} ≠ 当前 {fingerprint}（process 之后没重跑 index）-> 需要: python chatbot.py index")
                elif _b_m_id == _b_identity:
                    log(f"  ✅ 嵌入身份冻结: {_b_m_id['model']} v{_b_m_id['version']} dtype={_b_m_id['dtype']}"
                        f" content={_b_m_id['content_key']} code={_b_m_id['code_key']}（向量在 {_b_m_coll}）")
                else:
                    stale.append("B")
                    log("  ❌ 清单身份 ≠ 当前嵌入身份（"
                        f"清单 {_b_m_id.get('content_key')}/{_b_m_id.get('code_key')} vs 当前"
                        f" {_b_identity['content_key']}/{_b_identity['code_key']}）—— 换过模型/升级过服务/改过嵌入代码"
                        " -> 需要: python chatbot.py index（全量重算）")
            else:
                _b_receipt = _parity_receipt_read()
                _b_ok, _b_why = False, "凭证文件不可读或缺失"
                if isinstance(_b_receipt, dict) and _b_receipt.get("collection") != _b_m_coll:
                    _b_why = f"凭证锚定集合 {_b_receipt.get('collection')!r} ≠ 清单集合 {_b_m_coll!r}"
                else:
                    _b_ok, _b_why = _parity_receipt_validate(_b_receipt, _b_identity, _b_m_coll)
                if _b_ok and _b_m_fp == fingerprint:
                    log(f"  ✅ 对拍凭证背书（legacy 清单 {_b_m_coll}，收编可用）: {_b_why}")
                else:
                    stale.append("B")
                    _detail = _b_why if (_b_ok or not isinstance(_b_receipt, dict)) else (
                        f"凭证可用但清单分块指纹 {_b_m_fp} ≠ 当前 {fingerprint}（process 之后没重跑 index）")
                    log(f"  ❌ {_detail} -> 需要: python chatbot.py embedpairs（生成凭证）或 python chatbot.py index（全量重算）")
        except Exception as exc:
            # 检查失败 = B 没验证过：不置位会让 A/C/D 全新鲜时打出"无需重跑"、exit 0，
            # 而 B 正可能过期（判据恒真式假新鲜）。CD 类"未验证"与"已过期"同权计数。
            cd_unknown = True
            log(f"  ⚠️  嵌入身份检查失败（B 未验证，不算新鲜）: {type(exc).__name__}: {exc}")

    log("[C] 稀疏向量（词表/BM25）与 [D] 入库（Qdrant）")
    # 产物读取与 Qdrant 连接分开兜底：chunks.json 截断/损坏是"产物坏了"，
    # 合并在一个 except 里一律报"连不上 Qdrant"会把根因指错。
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, api_key=QDRANT_API_KEY, timeout=QDRANT_TIMEOUT)
        coll = resolve_collection_name(client)
        if _state_ref().alias_degraded:
            log(f"  ⚠️  集合别名不可用，直接读 {COLLECTION_NAME}：重跑 index 切别名后不会自动跟随")
        if not client.collection_exists(coll):
            stale.append("C")
            stale.append("D")
            log("  [C] ❌ 集合不存在，稀疏向量随之不存在 -> 需要: python chatbot.py index")
            log("  [D] ❌ 集合不存在 -> 需要: python chatbot.py index")
        else:
            qd_count = client.count(collection_name=coll, exact=True).count
            lex_now = lexicon_fingerprint(client)
            if qd_count == 0:
                # 空集合没有点可比：报"旧索引/不一致"会把根因指错（真正的问题是没入库，
                # D 段已给出 index；词表指纹也随下次 index 一并写入）。
                log("  [C] ⏭ 集合为空，词表指纹无从比对（随 D/入库一并写入）")
            else:
                # 全量滚动而非抽首点：sparse 逐页原地更新，中断/跳页留下
                # "已更新前缀 + 旧指纹后缀"，scroll 首点恒属前缀 —— 抽样必过、
                # 旧稀疏向量静默参与融合（闸门侧同款缺陷，共用 _distinct_lexicon_ids）。
                lex_ids = _distinct_lexicon_ids(client, coll)
                if len(lex_ids) > 1:
                    stale.append("C")
                    log(f"  [C] ❌ 集合内词表指纹混合（{dict(lex_ids)}，sparse 中断/跳页残留）-> 需要: sparse")
                elif lex_ids[0][0] is None:
                    stale.append("C")
                    log("  [C] ❌ 索引未记录词表指纹（旧索引）-> 需要: sparse")
                elif lex_ids[0][0] != lex_now:
                    stale.append("C")
                    log(f"  [C] ❌ 词表/稀疏编码指纹不一致（索引 {lex_ids[0][0]} / 当前 {lex_now}）-> 需要: sparse")
                else:
                    log("  [C] ✅ 新鲜（稠密向量不受影响）")
            if n_chunks is None:
                # 产物缺失/不可读（A 段已判）：点数无从比对，绝不能落进 else 打"D ✅"。
                cd_unknown = True
                log(f"  [D] ⏭ 产物缺失/不可读，点数无法比对（集合 {qd_count} 条，先跑 process，见 A 段）")
            elif qd_count != n_chunks:
                stale.append("D")
                log(f"  [D] ❌ 点数不一致（集合 {qd_count} / 产物 {n_chunks}）-> 需要: index")
            else:
                log(f"  [D] ✅ 集合 {coll} 共 {qd_count} 条")
    except Exception as exc:
        log(f"  ⏭  连不上 Qdrant（{type(exc).__name__}: {exc}）→ C/D 未验证（不算新鲜）")
        cd_unknown = True

    # [E] 图谱是必选资产：缺失/异代/服务不可用都必须让 stages 红（退出码 1）。
    log("[E] 图谱（必选第三路）")
    if not os.path.exists(GRAPH_DB):
        stale.append("E")
        log("  ❌ 未构建 -> Graph 必选，需要: python chatbot.py graph-build")
    else:
        try:
            with open(GRAPH_MANIFEST_JSON, encoding="utf-8") as fh:
                _gm = json.load(fh)
            _current_fp = locals().get("fingerprint")
            _graph_fp = _gm.get("chunk_fingerprint")
            _gver = int(_gm.get("graph_manifest_version") or 0)
            _gcode = str(_gm.get("code_fingerprint") or "")
            _galias = str(_gm.get("aliases_fingerprint") or "")
            _ccode = _graph_code_fp()
            try:
                with open(ALIASES_FILE, "rb") as _af:
                    _calias = hashlib.sha256(_af.read()).hexdigest()[:16]
            except OSError:
                _calias = "<unavailable>"
            if _gver != GRAPH_DB_VERSION:
                stale.append("E")
                log(f"  ❌ 图版本 {_gver} ≠ 当前 {GRAPH_DB_VERSION} -> 需要: python chatbot.py graph-build")
            elif _current_fp and _graph_fp != _current_fp:
                stale.append("E")
                log(f"  ❌ 图谱与当前分块不同代（图 {_graph_fp} / 当前 {_current_fp}）-> 需要: python chatbot.py graph-build")
            elif _gcode != _ccode:
                stale.append("E")
                log(f"  ❌ 代码指纹不符（图 {_gcode} / 当前 {_ccode}）-> 需要: python chatbot.py graph-build")
            elif _galias != _calias:
                stale.append("E")
                log(f"  ❌ 别名指纹不符（图 {_galias} / 当前 {_calias}）-> 需要: python chatbot.py graph-build")
            else:
                log(f"  ✅ {_gm.get('entities', '?')} 实体 / {_gm.get('relations', '?')} 关系 / "
                    f"{_gm.get('communities', '?')} 社区（build {str(_gm.get('build_id', ''))[:8]}）")
        except Exception as exc:
            stale.append("E")
            log(f"  ❌ 图谱清单不可读（{type(exc).__name__}: {exc}）-> 需要: python chatbot.py graph-build")
    # manifest 之外再开一次 DB：旧 graph.kuzu + 新 manifest 的组合只有 open() 能识破。
    if "E" not in stale:
        try:
            _gb = _KuzuGraphBackend.open()
            if _gb is None:
                stale.append("E")
                log("  ❌ graph.kuzu 与 manifest 不同代/不可读 -> 需要: python chatbot.py graph-build")
            else:
                _gb.close()
        except Exception as exc:
            stale.append("E")
            log(f"  ❌ graph.kuzu 打开失败（{type(exc).__name__}: {exc}）-> 需要: python chatbot.py graph-build")

    log("")
    log(_stage_next_action(stale, cd_unknown))
    # 退出码与 lexicon/compare-chunks 对齐：有阶段过期或未验证 = 1，全新鲜才 0，
    # 自动化才能用退出码判断"要不要重跑"（以前恒 0，判据形同虚设）。
    return 1 if (stale or cd_unknown) else 0


# ── 图谱旁路：graph-build / graph-stats / graph-query ──────────────────────
# 三个命令都不进 process/index 主流程：graph.kuzu 是纯派生件，重建只读 chunks.db，
# 不写分块、不碰 Qdrant、不换别名。注意：Graph 是**必选**第三路（2026-11-22 定稿），
# 图缺失/异代在检索期是 fail-closed（本轮失败），只有重建动作本身与主流程解耦。
def cmd_graph_build(args=None):
    """从分块产物构建 graph.kuzu：实体 → 提及 → 关系 → 社区 → 只读 Kùzu。"""
    if args is None:
        args = _build_parser().parse_args(["graph-build"])
    if not os.path.exists(CHUNKS_DB):
        sys.exit(f"❌ 找不到 {CHUNKS_DB}，请先运行: python chatbot.py process")
    try:
        meta = verify_chunks_freshness()
    except Exception as exc:
        sys.exit(f"❌ 分块产物不新鲜/不可读，拒绝建图（先重跑 process）: {type(exc).__name__}: {exc}")
    _read_meta, chunks = chunks_db_read()
    if not chunks:
        sys.exit("❌ chunks.db 里没有分块记录，请先运行: python chatbot.py process")
    limit = int(getattr(args, "limit", 0) or 0)
    builder = _GraphBuilder(
        chunks, meta,
        limit=limit or None,
        min_pair_weight=int(getattr(args, "min_pair_weight", GRAPH_BUILD_MIN_PAIR)),
        max_communities=int(getattr(args, "max_communities", GRAPH_BUILD_MAX_COMMUNITIES)),
        include_titles=not bool(getattr(args, "no_titles", False)),
    )
    try:
        with FileLock(GRAPH_DB + ".lock", timeout=1):
            builder.build_kuzu()
    except Timeout:
        sys.exit(f"❌ 另一个 graph-build 正在写 {GRAPH_DB}（锁 {GRAPH_DB}.lock）")
    # 进程内句柄可能是旧库：重建后立刻失效，下一次查询重新加载（服务无需重启）。
    _graph_reset()
    return 0


def cmd_graph_stats(args=None):
    """只读统计：Kùzu 图库规模与 Top 榜。"""
    backend = _KuzuGraphBackend.open()
    if backend is None:
        sys.exit(f"❌ 找不到/无法加载 {GRAPH_DB}，请先运行: python chatbot.py graph-build")
    try:
        meta = backend._meta
        counts = {}
        for name, table in (("entities", "Entity"), ("mentions", "MENTIONS"),
                            ("relations", "RELATES"), ("communities", "Community")):
            counts[name] = int(backend._rows(f"MATCH ()-[r:{table}]->() RETURN count(r)")[0][0]) if table in ("MENTIONS", "RELATES") else int(backend._rows(f"MATCH (n:{table}) RETURN count(n)")[0][0])
        log(f"🕸 Kùzu 图库: {GRAPH_DB}")
        log(f"  build {meta.get('build_id', '?')} / 分块指纹 {meta.get('chunk_fingerprint', '?')} / 构建于 {meta.get('built_at', '?')}")
        log(f"  {counts['entities']} 实体 / {counts['mentions']} 提及 / {counts['relations']} 关系 / {counts['communities']} 社区")
        log("  Top 实体（按 df）:")
        for row in backend._rows("MATCH (e:Entity) RETURN e.name,e.kind,e.df,e.degree ORDER BY e.df DESC LIMIT 12"):
            log(f"    {row[0]}（{row[1]}）df={row[2]} degree={row[3]}")
        log("  Top 关系（按 weight）:")
        for row in backend._rows("MATCH (h:Entity)-[r:RELATES]->(t:Entity) RETURN h.name,r.kind,t.name,r.weight ORDER BY r.weight DESC LIMIT 12"):
            log(f"    {row[0]} --{row[1]}--> {row[2]}（{row[3]}）")
        log("  社区（按 size）:")
        for row in backend._rows("MATCH (c:Community) RETURN c.id,c.size,c.summary ORDER BY c.size DESC LIMIT 8"):
            log(f"    {row[0]} size={row[1]} {str(row[2])[:100]}")
    finally:
        backend.close()
    return 0


def cmd_graph_query(args=None):
    """调试图扩展：打印模式、命中实体、社区与最终 point_id 排名（可选原文）。"""
    if args is None:
        args = _build_parser().parse_args(["graph-query", "毛泽东"])
    backend = _graph_backend()
    if backend is None:
        sys.exit("❌ Graph Kùzu 图库缺失/过期；先跑 python chatbot.py graph-build")
    plan = backend.plan(args.query, source=getattr(args, "source", None))
    if plan is None:
        log("🕸 本轮未触发图谱通道（无实体命中，且不是全局/主题类问题）")
        return 0
    ranking = backend.rank(plan)
    if getattr(args, "json", False):
        print(json.dumps({"mode": plan.mode, "entities": ranking.entities,
                          "communities": ranking.communities, "hits": ranking.to_step()["候选"],
                          "elapsed_ms": ranking.elapsed_ms, "error": ranking.error},
                         ensure_ascii=False, indent=2))
        return 0
    log(f"🕸 模式={plan.mode} 耗时={ranking.elapsed_ms}ms 候选={len(ranking.hits)} 降级={ranking.error or '无'}")
    if ranking.entities:
        log("  命中实体: " + ", ".join(f"{e['name']}({e['id']}, df={e['df']})" for e in ranking.entities))
    if ranking.communities:
        log("  命中社区: " + " | ".join(f"{c['id']} {c['summary'][:60]}" for c in ranking.communities))
    chunks = None
    if getattr(args, "text", False):
        try:
            _meta, chunks = chunks_db_read()
        except Exception as exc:
            log(f"  ⚠️  读取分块原文失败: {type(exc).__name__}: {exc}")
    top_k = max(1, int(getattr(args, "top_k", 10) or 10))
    for rank, hit in enumerate(ranking.hits[:top_k], 1):
        text = ""
        if chunks is not None and 0 <= hit.point_id < len(chunks):
            text = (chunks[hit.point_id].get("child_text") or "").strip().replace("\n", " ")[:80]
        log(f"  #{rank:>2} point_id={hit.point_id} score={hit.score:.4f} via={hit.via} {text}")
    return 0


# ── 构建期/发布前：索引清单离线自检（verify-build）──────────────────────────
def cmd_verify_build(args=None):
    """构建期/发布前**离线**自检：index_manifest.json vs 当前代码/语料/模型（不连 Qdrant）。

    为什么必须有这一道：镜像里只有产物（artifacts/、storage/），没有 chunks.json —— Docker
    构建期无从判断"产物是否与当前代码/语料/模型同源"。远程部署实测就是带着
    923236fe7e4acc7c 的旧索引指纹进了镜像，运行期闸门直到**首轮检索**才报错
    （失效原型：坏产物静默进镜像，发布验收看不出来）。Dockerfile 里的
        RUN ["python", "chatbot.py", "verify-build"]
    让坏产物在**构建失败**时就停住；本地发布前也可以先跑一遍。

    检查项（任何一项不一致 = 打 ❌ 并退出码 1；全绿只打一行 ✅）：
      A 分块指纹：当前怎么算就怎么算（_document_paths + _sources_fingerprint +
        _chunking_fingerprint），与清单记录值比对 —— 覆盖"语料 / 切分配置 / 切分代码 /
        嵌入模型内容"四类漂移；
      B 嵌入模型内容指纹：显式单列，给排障一个精确指向（它也是 A 的输入之一）；
      C 词表指纹：用清单记录的 Qdrant 服务端版本离线重算（_lexicon_fingerprint_offline），
        覆盖"别名表内容 / BM25 选项 / 编码链路源码 / Qdrant 版本"漂移；
      D 集合目录：storage/collections/<清单 collection> 必须随镜像带上（别名模式下运行期
        读的是别名指向的物理集合，目录缺失 = 镜像里没有这份索引）。别名映射读到才核对、
        只告警不判死：Qdrant 别名文件格式随版本变化，不能当唯一判据；
      E 产物同代（可选）：chunks.meta.json 存在时，其分块指纹必须与清单一致 —— 防
        "process 之后没重跑 index"这种两代产物混进同一镜像。
      F 嵌入身份体检（离线只读）：清单 embed_identity vs 当前服务身份
        （_embed_http_identity；legacy 清单 → embed_parity.json 对拍凭证对账，四判据）。
        镜像里稠密向量的存储是 Qdrant 集合本体，"旧向量 == 服务端空间"由身份或凭证
        机器担保 —— 两者都缺 = 未验证镜像，构建期拦下（收编不可用的基底 + 全量重算
        起点不明，不该出仓）。
    全程只读、不建 QdrantClient、不写数据。
    """
    problems = []

    def _bad(msg):
        problems.append(msg)
        log(f"  ❌ {msg}")

    log("[verify-build] 离线自检：index_manifest vs 当前切分/词表/模型指纹（不连 Qdrant）")
    try:
        manifest = read_index_manifest()
    except Exception as exc:
        log(f"❌ verify-build 未通过: {type(exc).__name__}: {exc}")
        return 1
    log(f"  清单: 集合 {manifest.get('collection')}、{manifest.get('points')} 点、"
        f"构建于 {manifest.get('built_at')}（build_id {str(manifest.get('build_id'))[:8]}）")

    # A 分块指纹（与运行期闸门、build_chunks 调同一个函数：口径不可能分叉）
    current_fp = None
    try:
        current_fp = _chunking_fingerprint(_sources_fingerprint(_document_paths()))
    except Exception as exc:
        _bad(f"无法计算当前切分指纹（镜像内语料/模型目录不可用？）: {type(exc).__name__}: {exc}")
    if current_fp is not None:
        manifest_fp = manifest.get("chunk_fingerprint")
        log(f"  🔧 分块指纹: 索引={manifest_fp} / 当前={current_fp}（构建期闸门）")
        if manifest_fp != current_fp:
            _bad(
                f"分块指纹不一致（索引 {manifest_fp} / 当前 {current_fp}）：镜像内语料、切分配置、"
                f"切分代码或嵌入模型内容与建索引那一份不同源 —— 运行期闸门会在首轮检索拒绝检索。"
                f"请在构建环境重跑 python chatbot.py process && python chatbot.py index 后再构建镜像"
            )

    # B 嵌入模型内容指纹（A 的输入之一，单列只为排障时一眼定位）
    current_model = _model_content_fingerprint()
    manifest_model = manifest.get("embed_model_content")
    log(f"  🧬 模型内容指纹: 索引={manifest_model} / 当前={current_model}")
    if current_model == _MODEL_CONTENT_UNKNOWN:
        _bad(f"嵌入模型目录缺失或为空（{EMBED_MODEL_PATH!r}）：镜像里没有可用权重，切分指纹无从计算")
    elif manifest_model != current_model:
        _bad(
            f"嵌入模型内容指纹不一致（索引 {manifest_model} / 当前 {current_model}）：同路径换了权重/"
            f"增删了模型文件（如 1_Pooling 池化元文件），索引向量与当前模型不同源"
        )

    # C 词表指纹：服务端版本取清单记录值 → 完全不连 Qdrant 也能重算出同一个哈希
    manifest_lex = manifest.get("lexicon_fingerprint")
    server_version = manifest.get("qdrant_server")
    if not server_version:
        _bad("index_manifest 缺少 qdrant_server 字段（旧格式清单），无法离线重算词表指纹；请重跑 index")
    else:
        current_lex = _lexicon_fingerprint_offline(str(server_version))
        log(f"  🧮 词表指纹: 索引={manifest_lex} / 当前={current_lex}"
            f"（按清单记录的 Qdrant {server_version} 离线重算）")
        if manifest_lex != current_lex:
            _bad(
                f"词表指纹不一致（索引 {manifest_lex} / 当前 {current_lex}）：别名表内容、BM25 选项、"
                f"编码链路源码或 Qdrant 服务端版本变了 —— 稀疏通道词空间错配；"
                f"重跑 python chatbot.py sparse（并确认 Qdrant 版本与建索引时一致）"
            )

    # D 集合目录：离线能看见的"索引本体"，storage 必须随镜像带上
    coll = str(manifest.get("collection") or "").strip()
    if not coll:
        _bad("index_manifest 的 collection 字段为空，无法核对集合目录")
    else:
        coll_dir = os.path.join(_qdrant_storage_root(), "collections", coll)
        if os.path.isdir(coll_dir):
            log(f"  ✅ 集合目录: {coll_dir}")
        else:
            _bad(
                f"集合目录不存在: {coll_dir} —— storage/ 没随镜像带上（或 .dockerignore/commit 漏掉），"
                f"运行期 Qdrant 找不到清单记录的集合 {coll}"
            )
        # WAL 目录：git 不跟踪空目录 + .dockerignore 排除了 wal 大文件 → 镜像里可能没有
        # wal/。Qdrant 1.19.1 在 "Can't init WAL: NotFound ... /wal" 时直接 panic 退出
        # rc=101（2026-10-31 用 qdrant/qdrant:v1.19.1 容器 + 同一份 storage 精确复现：
        # 远程 DeployFailed 的真因，错过一次按"载入慢"误判）。空目录即可，WAL 内容不进镜像。
        shard_dirs = [
            p for p in glob.glob(os.path.join(_qdrant_storage_root(), "collections", "*", "*"))
            if os.path.isdir(p)
        ]
        wal_missing = [p for p in shard_dirs if not os.path.isdir(os.path.join(p, "wal"))]
        if wal_missing:
            _bad(
                f"{len(wal_missing)} 个 collection shard 缺 wal/ 空目录（Qdrant 启动会 panic rc=101）："
                f"{[os.path.basename(p) for p in wal_missing[:3]]} —— 构建层必须补 mkdir（Dockerfile 已含）"
            )
        else:
            log(f"  ✅ WAL 目录: {len(shard_dirs)} 个 shard 均已有 wal/（空目录即可，WAL 内容不必进镜像）")

        # 别名映射（只告警不判死）：运行期 resolve_collection_name 优先读别名，但别名文件
        # 格式随 Qdrant 版本变化，这里把它当"能读到才核对"的辅助判据，别让辅助判据变成
        # 构建假失败的来源。
        alias_file = os.path.join(_qdrant_storage_root(), "aliases", "data.json")
        try:
            with open(alias_file, encoding="utf-8") as f:
                aliases = json.load(f)
        except Exception as exc:
            log(f"  ⚠️  读不到别名文件 {alias_file}（跳过别名核对）: {type(exc).__name__}: {exc}")
        else:
            target = aliases.get(COLLECTION_ALIAS) if isinstance(aliases, dict) else None
            if target == coll:
                log(f"  ✅ 别名 {COLLECTION_ALIAS} → {coll}")
            else:
                log(
                    f"  ⚠️  别名 {COLLECTION_ALIAS} 实际指向 {target!r}，与清单集合 {coll} 不同："
                    f"运行期按别名读集合，请核对 storage 是否与清单同一次构建"
                )

    # E 产物同代（可选）：meta 在 git 白名单里、镜像里通常有；有就核对，没有只告警
    if os.path.exists(CHUNKS_META_JSON):
        try:
            with open(CHUNKS_META_JSON, encoding="utf-8") as f:
                meta_fp = json.load(f).get("fingerprint")
        except Exception as exc:
            log(f"  ⚠️  读不到 {CHUNKS_META_JSON}（跳过产物同代核对）: {type(exc).__name__}: {exc}")
        else:
            if meta_fp != manifest.get("chunk_fingerprint"):
                _bad(
                    f"chunks.meta.json 的分块指纹 {meta_fp} 与 index_manifest 的 "
                    f"{manifest.get('chunk_fingerprint')} 不同代（process 之后没重跑 index，或反之）："
                    f"同一镜像里混进了两次构建的产物"
                )
            else:
                log(f"  ✅ 产物同代: {CHUNKS_META_JSON} 与清单分块指纹一致")
    else:
        log(f"  ⚠️  {CHUNKS_META_JSON} 不存在（跳过产物同代核对）")

    # F 嵌入身份体检（离线只读，不 import torch / 不连 Qdrant）：2026-11-10 替原
    # npz 缓存体检。镜像里稠密向量的存储是 Qdrant 集合本体，npz 连"能否读出"都无从
    # 判断收编资格，真正的锚点转移为两代凭证：
    #   · v2 清单：embed_identity 与当前服务身份对账（离线可解，契约同样 fail-closed）；
    #   · legacy 清单（torch 时代产物）：embed_parity.json 凭证四判据，锚点对清单集合。
    # 坏旧产物的运行期表现是"index 静默全量重算 / 检索空间无法自证"—— 构建期拦下。
    log("[F] 嵌入身份体检（清单/凭证 vs 当前身份，离线只读）")
    _f_identity = None
    try:
        _f_identity = _embed_http_identity()
    except Exception as exc:
        _bad(f"嵌入身份无法解析: {type(exc).__name__}: {exc} —— 模型目录缺失或非法？先恢复 {EMBED_MODEL_PATH!r}")
    if _f_identity is not None:
        _f_m_id = manifest.get("embed_identity")
        _f_m_prec = manifest.get("embed_precision")
        _dtype_prec = {"float16": "fp16", "float32": "fp32"}
        if isinstance(_f_m_id, dict):
            if _f_m_id == _f_identity:
                log(f"  ✅ 清单身份 = 当前服务身份（{_f_m_id['model']} v{_f_m_id['version']}"
                    f" content={_f_m_id['content_key']} code={_f_m_id['code_key']}）")
            else:
                _bad("清单 embed_identity ≠ 当前身份 —— 镜像里的向量是另一代服务算的"
                     f"（清单 {_f_m_id.get('model')} v{_f_m_id.get('version')} {_f_m_id.get('content_key')}"
                     f"/{_f_m_id.get('code_key')} vs 当前 {_f_identity['model']} v{_f_identity['version']}"
                     f" {_f_identity['content_key']}/{_f_identity['code_key']}）；重跑 index 后重新打包")
            _want_prec = _dtype_prec.get(str(_f_m_id.get("dtype") or ""))
            if _f_m_prec and _want_prec and _f_m_prec != _want_prec:
                _bad(f"清单 embed_precision {_f_m_prec!r} ≠ 清单身份 dtype {_f_m_id.get('dtype')!r}"
                     f"（应映射为 {_want_prec!r}）—— 两字段自相矛盾，多半被手工改过，重跑 index 重写")
        else:
            # legacy 清单：对拍凭证承接（离线；锚点 = 清单自身记录的集合）。
            _f_receipt = _parity_receipt_read()
            _f_ok, _f_why = False, "凭证文件不可读或缺失"
            if isinstance(_f_receipt, dict) and _f_receipt.get("collection") != manifest.get("collection"):
                _f_why = f"凭证锚定集合 {_f_receipt.get('collection')!r} ≠ 清单集合 {manifest.get('collection')!r}"
            else:
                _f_ok, _f_why = _parity_receipt_validate(_f_receipt, _f_identity, manifest.get("collection"))
            if _f_ok:
                log(f"  ✅ 对拍凭证背书（legacy 清单 {manifest.get('collection')}）：{_f_why}")
            else:
                _bad(f"legacy 清单且对拍凭证不适用（{_f_why}）—— 本机跑一次 python chatbot.py embedpairs 生成"
                     "embed_parity.json 后重跑 verify-build；缺失凭证的镜像在下一次 index 只剩全量重算一条路")

    # G Graph 必选资产（服务只读 graph.kuzu；镜像缺图 = 运行期必失败）
    log("[G] Graph 必选资产（graph.kuzu + manifest 同代）")
    if not os.path.exists(GRAPH_DB):
        _bad(f"缺少 {GRAPH_DB}：Graph 必选，先跑 python chatbot.py graph-build 并把它带进镜像")
    else:
        try:
            with open(GRAPH_MANIFEST_JSON, encoding="utf-8") as f:
                _g = json.load(f)
            _gver = int(_g.get("graph_manifest_version") or 0)
            _gfp = _g.get("chunk_fingerprint")
            _gcode = str(_g.get("code_fingerprint") or "")
            _galias = str(_g.get("aliases_fingerprint") or "")
            _ccode = _graph_code_fp()
            try:
                with open(ALIASES_FILE, "rb") as _af:
                    _calias = hashlib.sha256(_af.read()).hexdigest()[:16]
            except OSError:
                _calias = "<unavailable>"
            if _gver != GRAPH_DB_VERSION:
                _bad(f"Graph 版本 {_gver} ≠ 当前 {GRAPH_DB_VERSION}；重跑 python chatbot.py graph-build")
            elif _gfp != manifest.get("chunk_fingerprint"):
                _bad(f"Graph 分块指纹 {_gfp} ≠ index_manifest {manifest.get('chunk_fingerprint')}；两代产物不能同镜像")
            elif _gcode != _ccode:
                _bad(f"Graph 代码指纹 {_gcode} ≠ 当前 {_ccode}；重跑 python chatbot.py graph-build")
            elif _galias != _calias:
                _bad(f"Graph 别名指纹 {_galias} ≠ 当前 {_calias}；重跑 python chatbot.py graph-build")
            else:
                log(f"  ✅ {_g.get('entities', '?')} 实体 / {_g.get('relations', '?')} 关系 / "
                    f"{_g.get('communities', '?')} 社区（build {str(_g.get('build_id', ''))[:8]}）")
        except Exception as exc:
            _bad(f"Graph 清单不可读（{type(exc).__name__}: {exc}）；重跑 python chatbot.py graph-build")
        if os.path.exists(GRAPH_DB):
            try:
                _gb = _KuzuGraphBackend.open()
                if _gb is None:
                    _bad("graph.kuzu 与 manifest 不同代/不可读；跑 python chatbot.py graph-build 后重新打包")
                else:
                    _gb.close()
            except Exception as exc:
                _bad(f"graph.kuzu 打开失败（{type(exc).__name__}: {exc}）；跑 python chatbot.py graph-build 后重新打包")

    if problems:
        log(f"❌ verify-build 未通过：{len(problems)} 项不一致（见上）—— 这份镜像不要发布")
        return 1
    log("✅ verify-build 通过：index_manifest 与当前代码/语料/模型同源（构建期闸门）")
    return 0


# ── 工具：离线检索评估（evaluate）────────────────────────────────────────────
# 与 compare-chunks 同一套工具约定：参数上收 _build_parser，命令函数只持主流程。
# 评估对象是**生产检索链路本身**（召回 → RRF → 父块去重 → 重排），不是纸面实现重写：
# 只有跑了同一条编排，读数才能直接迁移到在线行为（重排桩的取舍见 _EvalNoRerankBackend）。
EVAL_LEVELS = (  # (层级名, 评测集真值键, 输出字段) —— 层级真值谁有算谁，分母写进读数 n
    ("chunks", "chunks", "id"),
    ("parents", "parents", "parent_id"),
    ("sources", "sources", "source"),
)


def _eval_load(path, require_rewrite=False):
    """评测集加载：JSONL，行 = {"query": ..., "chunks"/"parents"/"sources": [...]}（真值任 1-3 层）。

    require_rewrite=True（--compare-rewrite 模式）时额外要求每行有非空 "gold_rewrite"（人工
    改写的独立完整问句，代表"改写器能做到的最好情形"），行内多余字段（如 prev_turn 上下文
    说明）被忽略不参与检索。行内未知字段不校验，保持评测集可自注释。
    结构性错误**当场报错并带行号**，绝不静默跳过：评估集里漏标/坏行的收场若是"跳过"，
    跳几行读数就静默漂移几分，没人知道是数据坏了还是模型差了（失效原型：静默）。空白行合法。
    """
    if not os.path.exists(path):
        sys.exit(f"❌ 找不到评测集: {path}")
    rows = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                sys.exit(f"❌ 评测集第 {lineno} 行不是合法 JSON: {exc}")
            if not isinstance(row, dict):
                sys.exit(f"❌ 评测集第 {lineno} 行不是对象")
            query = row.get("query")
            truth = {}
            for level, truth_key, _out in EVAL_LEVELS:
                vals = row.get(truth_key)
                if not isinstance(vals, list):
                    continue
                vals = [v for v in vals if isinstance(v, str) and v]
                if vals:
                    truth[level] = list(dict.fromkeys(vals))  # 去重并保序
            if not (isinstance(query, str) and query.strip()) or not truth:
                sys.exit(
                    f"❌ 评测集第 {lineno} 行缺 query 或三层真值（chunks/parents/sources）皆无 —— "
                    "没有真值的行只会产出 0 分读数，直接报错（fail-closed）"
                )
            entry = {"lineno": lineno, "query": query.strip(), "truth": truth}
            rid = row.get("id")
            if isinstance(rid, str) and rid.strip():
                # 评测集自带行标识（可选）：只做透传到 per_query 明细（人工对账用），不参与计算。
                entry["id"] = rid.strip()
            if require_rewrite:
                gold = row.get("gold_rewrite")
                if not (isinstance(gold, str) and gold.strip()):
                    sys.exit(
                        f"❌ 评测集第 {lineno} 行缺非空 gold_rewrite —— --compare-rewrite 的"
                        "对拍基线就是它（人工改写上限），缺了这一列 raw vs gold 无从对比（fail-closed）"
                    )
                entry["gold_rewrite"] = gold.strip()
            rows.append(entry)
    if not rows:
        sys.exit(f"❌ 评测集为空: {path}")
    return rows


def _eval_row_metrics(rank_list, rel, k):
    """单条查询在截断 k 的四个读数（二值相关度）: (recall@k, hit@k, mrr@k, ndcg@k)。

    计分内核 2026-11-11 起交 ir_measures/pytrec_eval（TREC 官方 trec_eval 的 C 实现，
    全量组件审计"最后一个可外部化手写块"落地）：R@k/Success@k/RR@k/nDCG@k 与旧手写
    公式同源定义（ndcg 理想 DCG 取 min(|T|,k)、1/log2(rank+1) 折扣、二值增益），本地
    边界样例已逐 case 对拍。

    口径保留在适配层（库只吃标准榜，不替我们做这些）：
    · 排名列表是系统**实际返回**的最终序（与在线同一份产物）；父块/来源是聚合顶层，
      同一条真值会在多行输出里重复出现，所以先取**截断 k 行的首次出现折叠序列**再喂库
      （原始行号在去重后不是排位，不能拿来算折扣）——按出现次数记账会把同一来源的重复
      行算成多次命中，实测 sources 层 recall@10 飙到 1.5（读数必须停在 [0,1]，分层指标
      才能互相比较）。MRR/hit 本就是首现语义，不受折叠影响。
    · 分母口径：recall 的分母是 |T|（真值集合），ndcg 的理想 DCG 取 min(|T|, k) ——
      标准定义；截断列表短于 k（去重后父块不够）按实算，不补齐不虚构。
    · run 分数给**严格递减**（-rank）：pytrec_eval 对同分按 docid 字典序重排（实测同分
      [zz,d1] 会把 d1 提前、RR 0.5→1.0），折叠序本身无并列名，严格递减让库读到与真实
      序一致的榜，tie 语义彻底不进入读数。
    · 空榜/空真值：短路 (0,0,0,0)（旧手写口径；rel 空 = 该层无真值，调用方不该进来；
      uniq 空 = 检索零结果）。
    """
    seen = set()
    uniq = []   # 窗口折叠：同名顶层条目只保留第一次出现
    for v in rank_list[:k]:
        if v not in seen:
            seen.add(v)
            uniq.append(v)
    if not uniq or not rel:
        return 0.0, 0, 0.0, 0.0
    import ir_measures  # 惰性：evaluate 子命令才用，all/UI 路径零加载成本
    qrels = [ir_measures.Qrel("q", docid, 1) for docid in rel]
    run = [ir_measures.ScoredDoc("q", doc, -rank) for rank, doc in enumerate(uniq)]
    got = {}
    for m in ir_measures.iter_calc(
        [x @ k for x in (ir_measures.R, ir_measures.Success, ir_measures.RR, ir_measures.nDCG)],
        qrels, run,
    ):
        got[m.measure] = m.value   # Measure 实例自带 hash/eq 直接当键；字符串形态随版本漂，不用
    return (got[ir_measures.R @ k], int(got[ir_measures.Success @ k]),
            got[ir_measures.RR @ k], got[ir_measures.nDCG @ k])


def cmd_evaluate(args=None):
    """离线检索评估：对评测集逐条跑生产检索链路，算排位质量读数；不依赖 Ollama。

    前置与在线检索同一条：Qdrant 在跑且指纹闸门通过（stages 全绿；闸门 here 同样 fail-closed）。
    读数层级按真值有哪层算哪层（chunks/parents/sources），宏平均并把分母（n）写进读数。
    --rerank 换真重排链路；默认走"融合序桩"，两条数字直接对拍出重排的净收益。
    --compare-rewrite（多轮查询改写的上限收益对拍，只测检索不算生成）：同集跑两遍，
      raw = 行内 query（在线现状：检索永远拿本轮原始问句，指代/省略的多轮问句直接召回），
      gold = 行内 gold_rewrite（人工改写的独立完整问句，代表"改写器能做到的最好情形"）。
      Δ(gold−raw) 即查询改写理论上限能买回的检索质量；gold 是人工构造的可望上限，
      不代表在线已接改写器，也不假设真实改写器能达到。
    """
    if args is None:
        args = _build_parser().parse_args(["evaluate"])
    compare = bool(getattr(args, "compare_rewrite", False))
    rows = _eval_load(args.evalset, require_rewrite=compare)
    k_list = sorted({int(k) for k in args.k})
    if not k_list or min(k_list) < 1:
        sys.exit("❌ --k 截断数必须 ≥ 1（示例: --k 1 3 5 10）")
    depth = max(k_list)
    rerank_used = bool(args.rerank)
    graph_flag = getattr(args, "graph", None)
    engine = RAGEngine(graph=graph_flag)
    if not rerank_used:
        # 桩换在适配器层（_rerank_backend）而非构造参数 rerank：后者存的是重排模型懒加载
        # 缓存（(tokenizer, model, device) 三元组），TorchRerankBackend 拿它直接三拆包，
        # 塞进去对象会在逐条查询时当代码炸掉；换 backend 才是真短路，重排权重不上内存。
        engine._rerank_backend = _EvalNoRerankBackend()
    log(
        f"离线评估: {len(rows)} 条查询，截断 {k_list}（深度 {depth}），"
        f"重排 {'真重排（' + RERANK_BACKEND + '）' if rerank_used else '不加载（RRF 融合序桩）'}，"
        f"嵌入 {'http 服务' if EMBED_BACKEND == 'http' else 'torch 进程内'}"
        f"，图谱 {'关' if engine._graph is None else '开（' + engine._graph.stats_line() + '）'}"
        + ("；compare-rewrite 对拍（raw=原始 query / gold=gold_rewrite，同链路同深度各跑一遍）" if compare else "")
    )
    # cells 聚合结构沿用（ ((_真值层的输出) ...) ）：单跑 key=(level, k)，对拍 key=(variant, level, k)
    # ——同一 defaultdict 多带一维前缀，两遍跑共用同一套 (_eval_row_metrics) 计分，不另造打分器。
    cells = defaultdict(list)   # (level, k) -> [(recall, hit, mrr, ndcg), ...]（对拍模式前缀 variant）
    failed = 0
    per_query = []
    wall_t0 = time.perf_counter()
    for row in rows:
        # 对拍模式每行两个变体各检索一次（同链路同深度同真值，读数才能同列对拍）：
        # raw = 在线现状（本轮原始问句直接召回），gold = 人工改写上限。异常按变体各记一次
        # 失败，互不遮蔽：raw 失败不停 gold，gold 失败不停 raw —— 对拍读数里哪边失败都要显形。
        variants = [("raw", row["query"])] if not compare else [
            ("raw", row["query"]), ("gold", row["gold_rewrite"]),
        ]
        outcomes = {}
        for variant, qtext in variants:
            try:
                _q_start = time.perf_counter()
                outcomes[variant] = (engine.hybrid_search(qtext, top_k=depth),
                                     round(time.perf_counter() - _q_start, 3))
            except Exception as exc:
                failed += 1
                outcomes[variant] = exc    # 事后 isinstance 区分：成功=(results, elapsed)，失败=Exception
                log(f"  ❌ #{row['lineno']}[{variant}] 查询失败（不计入任何指标）: {type(exc).__name__}: {exc}")
        if all(isinstance(o, Exception) for o in outcomes.values()):
            fail_entry = {"lineno": row["lineno"], "id": row.get("id"), "query": row["query"],
                          "errors": {v: f"{type(o).__name__}: {o}" for v, o in outcomes.items()}}
            if not compare:
                fail_entry["error"] = next(iter(fail_entry["errors"].values()))   # 旧报告字段兼容（单变体）
            per_query.append(fail_entry)
            continue   # 所有变体都失败：该行无任何读数可贡献
        # entry 顶层保持 raw 视角（旧报告结构兼容）；对拍模式的变体贴详情各自进 variants 子对象。
        # outcomes[variant] 期望 tuple；Exception 只会在上面 all-失败分支提前 continue 前出现，
        # 这里用 isinstance 分流即可两全（部分变体失败时成功变体照常计分）。
        raw_pack = outcomes.get("raw")
        entry = {"lineno": row["lineno"], "id": row.get("id"), "query": row["query"],
                 "results": len(raw_pack[0]) if isinstance(raw_pack, tuple) else 0,
                 "elapsed_s": raw_pack[1] if isinstance(raw_pack, tuple) else None,
                 "first_hit_rank": {}, "missed": {}}
        if isinstance(raw_pack, Exception):
            entry["error"] = f"{type(raw_pack).__name__}: {raw_pack}"
        if compare:
            entry["gold_rewrite"] = row["gold_rewrite"]
            entry["variants"] = {}
        for variant, _qtext in variants:
            outcome = outcomes.get(variant)
            if isinstance(outcome, Exception):
                continue   # 该变体失败：失败计数/明细已在上面落账，这里只停该变体的指标
            results, elapsed = outcome
            v_entry = {"results": len(results), "elapsed_s": elapsed, "first_hit_rank": {}, "missed": {}}
            marks = []
            for level, _truth_key, out_key in EVAL_LEVELS:
                truth = row["truth"].get(level)
                if not truth:
                    continue   # 该层没有真值：跳过聚合，汇总里该层不会出现
                rel = set(truth)
                rank_list = [r.get(out_key, "") for r in results]
                hit_ranks = [i for i, v in enumerate(rank_list, 1) if v in rel]
                v_entry["first_hit_rank"][level] = hit_ranks[0] if hit_ranks else None
                v_entry["missed"][level] = sorted(rel - set(rank_list))
                marks.append(f"{level}:✅r{hit_ranks[0]}" if hit_ranks else f"{level}:❌")
                for k in k_list:
                    cells[(variant, level, k) if compare else (level, k)].append(
                        _eval_row_metrics(rank_list, rel, k)
                    )
            if compare:
                entry["variants"][variant] = v_entry
                log(f"  #{row['lineno']:>4} [{variant:>4}] {elapsed:>6.2f}s {len(results):>2} 条  " + "  ".join(marks))
            else:
                entry["first_hit_rank"] = v_entry["first_hit_rank"]
                entry["missed"] = v_entry["missed"]
                log(f"  #{row['lineno']:>4} {elapsed:>6.2f}s {len(results):>2} 条  " + "  ".join(marks))
        per_query.append(entry)
    wall = time.perf_counter() - wall_t0

    def _metrics(key_of):
        """cells → 宏平均读数表：单跑/对拍共用同一聚合（对拍只是 key 多 variant 前缀），不另造打分器。"""
        out = {}
        for level, _tk, _out in EVAL_LEVELS:
            level_rows = []
            for k in k_list:
                got = cells.get(key_of(level, k))
                if not got:
                    continue
                level_rows.append({
                    "k": k,
                    "n": len(got),
                    "recall@k": round(sum(c[0] for c in got) / len(got), 4),
                    "hit@k": round(sum(c[1] for c in got) / len(got), 4),
                    "mrr@k": round(sum(c[2] for c in got) / len(got), 4),
                    "ndcg@k": round(sum(c[3] for c in got) / len(got), 4),
                })
            if level_rows:
                out[level] = level_rows
        return out

    if not compare:
        metrics = _metrics(lambda level, k: (level, k))
        log("排位读数（宏平均，分母 = 该层真值存在的查询数 n）:")
        for level, level_rows in metrics.items():
            log(f"  [{level}]")
            log(f"    {'k':>3} {'recall':>8} {'hit':>8} {'mrr':>8} {'ndcg':>8}")
            for r in level_rows:
                log(
                    f"    {r['k']:>3d} {r['recall@k']:>8.4f} {r['hit@k']:>8.4f}"
                    f" {r['mrr@k']:>8.4f} {r['ndcg@k']:>8.4f}  (n={r['n']})"
                )
    else:
        # 对拍输出：每层每 k 一行三段列（raw 列｜gold 列｜Δ=gold−raw 列）。终端表挑
        # recall/mrr/ndcg（任务主读数；四元组全量进 --out 的 JSON）。Δ 是本模式的主读数：
        # 正值 = 改写上限能买回的检索质量；接近 0 = 该项上指代/省略没有伤害检索。
        metrics = {"raw": _metrics(lambda l, k: ("raw", l, k)),
                   "gold": _metrics(lambda l, k: ("gold", l, k))}
        delta = {}
        log("对拍读数（宏平均；三段列 raw｜gold｜Δ=gold−raw；hit/n 只进 JSON 报告）:")
        log("    （宏观读法：Δrec/Δndcg 越正 = 多轮指代查询直接召回越吃亏、改写上限收益越大）")
        for level, _tk, _out in EVAL_LEVELS:
            log(f"  [{level}]")
            log(f"    {'k':>3} {'recall':>8} {'mrr':>8} {'ndcg':>8}"
                f" {'recall':>8} {'mrr':>8} {'ndcg':>8}"
                f" {'Δrec':>8} {'Δmrr':>8} {'Δndcg':>8}")
            delta_rows = []
            for k in k_list:
                got_r = cells.get(("raw", level, k))
                got_g = cells.get(("gold", level, k))
                if not got_r or not got_g:
                    continue   # 某一变体该 (层,k) 没有读数（多半是变体失败）：Δ 无从可减，跳过不猜

                def _col(g, i):
                    return sum(c[i] for c in g) / len(g)

                row = {
                    "k": k, "n": len(got_r), "n_gold": len(got_g),
                    "recall_raw": round(_col(got_r, 0), 4), "mrr_raw": round(_col(got_r, 2), 4),
                    "ndcg_raw": round(_col(got_r, 3), 4),
                    "recall_gold": round(_col(got_g, 0), 4), "mrr_gold": round(_col(got_g, 2), 4),
                    "ndcg_gold": round(_col(got_g, 3), 4),
                    "Δrecall@k": round(_col(got_g, 0) - _col(got_r, 0), 4),
                    "Δhit@k": round(_col(got_g, 1) - _col(got_r, 1), 4),
                    "Δmrr@k": round(_col(got_g, 2) - _col(got_r, 2), 4),
                    "Δndcg@k": round(_col(got_g, 3) - _col(got_r, 3), 4),
                }
                delta_rows.append(row)
                log(f"    {k:>3d} {row['recall_raw']:>8.4f} {row['mrr_raw']:>8.4f} {row['ndcg_raw']:>8.4f}"
                    f" {row['recall_gold']:>8.4f} {row['mrr_gold']:>8.4f} {row['ndcg_gold']:>8.4f}"
                    f" {row['Δrecall@k']:>+8.4f} {row['Δmrr@k']:>+8.4f} {row['Δndcg@k']:>+8.4f}")
            if delta_rows:
                delta[level] = delta_rows
        metrics["delta"] = delta
        # 改写"零收益"行数：raw 与 gold 每层首命中排位完全一致（双 miss 也算一致）——
        # 这些行说明该轮 query 的指代其实没伤命中，改写器对它们没有价差可赚（交回读数用）。
        n_both = n_flat = 0
        for e in per_query:
            vv = e.get("variants") or {}
            v_raw, v_gold = vv.get("raw"), vv.get("gold")
            if not (v_raw and v_gold):
                continue   # 某变体失败：该行不进零收益统计
            n_both += 1
            keys = set(v_raw["first_hit_rank"]) | set(v_gold["first_hit_rank"])
            if all(v_raw["first_hit_rank"].get(x) == v_gold["first_hit_rank"].get(x) for x in keys):
                n_flat += 1
        log(f"对拍小结: 两变体都成功 {n_both}/{len(rows)} 行；其中改写零收益（每层首命中排位完全一致）{n_flat} 行")
    log(f"评估墙钟: {wall:.1f}s（{len(rows)} 条，均 {wall / len(rows):.2f}s/条；失败 {failed} 条）")
    if failed:
        log("⚠️  有查询失败：读数不完备。先 python chatbot.py stages 确认四段新鲜，修好绿灯再重跑")
    if args.out:
        report = {
            "ts": round(time.time(), 3),
            "evalset": args.evalset,
            "rerank": rerank_used,
            "compare_rewrite": compare,
            "k": k_list,
            "depth": depth,
            "queries": len(rows),
            "failed": failed,
            "embed_backend": EMBED_BACKEND,
            "collection": engine.collection_name,
            "metrics": metrics,
            "per_query": per_query,
        }
        try:
            _write_json_atomic(args.out, report, indent=2)
            log(f"报告已写入: {args.out}")
        except Exception as exc:
            log(f"⚠️  评估报告写入失败（读数输出不受影响）: {type(exc).__name__}: {exc}")
    return 1 if failed else 0


# ── 配置审计（config-audit）：.env 键唯一存在过的静态闸门 ─────────────────────
# 为什么必须有这个命令：.env 是"只写不读"的文件——它声明 60+ 个键，却没有任何机器
# 可执行的契约保证每个键真的有人读。历史上攒出 5 个死键（代码不读、写了等于没写）
# 而一切表现正常：重启不报错、日志不提示，只有人肉翻代码才会发现（A1 审计
# 2026-11-11）。死配置是"静默失效"的原型；根治不是加一次性的清理 PR，而是把
# "谁消费哪些键"机读化，让每次对账都成为闸门——新死键一出现就红，而不是等下次审计。
#
# 消费真相（consumed）三个来源取并集——**宁多勿漏**：误放活键是审计事故（闸门
# 破坏信任），误收死键只是白名单宽松，方向必须偏向后者。
#   来源 1 · chatbot.py 的 AST：遍历所有字符串常量，键名形状（全大写下划线）即算
#      消费候选。为什么不用正则扫 chatbot.py 源码：注释/文档里的键名（如 env_bool
#      文档提到 RAG_EMBED_CACHE=flase）不是消费，正则分不清注释与表达式；AST 只见
#      语法树——env_* 帮助函数调用、os.getenv/os.environ.get/.setdefault/下标
#      读写、f-string 里的动态键片段，全部天然是字符串常量节点，一个遍历全覆盖，
#      注释则天然被剔除（parser 时不进 AST）。
#   来源 2 · start.sh / supervisord.conf 的正则字面量（剔除注释行后）：shell/INI
#      侧没有 AST；这两个文件是编排真相——把哪些键导出给谁、以什么 environment=
#      传给子进程。键名出现即算消费。刻意不扫 .env 自己：.env 的自我提及（"XX
#      已退场"的说明文字）会把死键洗白，对账就失去意义。
#   来源 3 · EXTERNAL_ENV_KEYS：被**外部服务**从进程环境读取的键。Ollama serve 读
#      OLLAMA_*、PyTorch 读 PYTORCH_MPS_*——本仓库源码零字面量（键值由 _load_dotenv
#      整体导出，键名从不出现在代码里），不登记就会被误判死键。HF_ENDPOINT 同为
#      外部消费，但 start.sh 白名单行已含其字面量（来源 2 覆盖），不重复登记。
#
# 三向对账（任一失败 exit 1；闸门语义 = 让"写了没读"在写入时暴露，而非在排障时）：
#   A. .env 生效键 ⊆ consumed ∪ RETIRED_ENV_KEYS —— 否则死键（写了没人读）
#   B. RETIRED_ENV_KEYS ∩ .env 生效键 = ∅ —— 退役键残留；单独名单的目的不是查出
#      它（死键检查也能查到）而是**把退役原因带进报错**，不用翻 git log 找去向
#   C. README §4 配置表的键 ⊆ consumed —— 文档承诺了不存在的键 = 假闸门，比死键
#      更毒：读者照文档配了、静默无效，还会反过来怀疑代码
# ⚠️ 改动 _env_* 帮助函数签名时同步 _ENV_HELPER_KEYS；新增 shell 消费键时确认它
#    在 start.sh 里的字面量形态能被 _ENV_KEY_RE 捕获（全大写下划线 ≥3 字符）。
# ⚠️ 已知盲区（2026-11-17 复审定档）：A 项的 consumed 取自 env_* 解析调用的字面量，
#    **解析了但值零消费**的旋钮会被算作"有消费点"（RAG_INDEX_MIN_FREE_MB=2048 曾凭
#    此存活多轮审计——值从未被读过，闸门连着空气）。对账查"读了谁"，不查"读了之后
#    有没有人用"；后者只能靠定期死码复审（本日复审连删 4 键，见 RETIRED_ENV_KEYS）。
#    兜底习惯：给 .env 的每行配置写清它换来什么行为；复审时逐键问"谁读它、读了干嘛"。

# 键名形状：首字符大写字母，之后大写/数字/下划线 ≥2 位。不收单双字符（无此短键）；
# 结尾必须落在字母数字上——白名单前缀样式（OLLAMA_*、PYTORCH_MPS_*）里的裸下划线
# 不是键，收进来只是噪音。
_ENV_KEY_RE = re.compile(r"[A-Z][A-Z0-9_]*[A-Z0-9]")

# 外部消费键：键值由外部服务进程自己读（见块首注释来源 3）。附带值域说明是为了
# 审计报告里能提示"这些键改了会影响什么"，不用去翻服务文档。
EXTERNAL_ENV_KEYS = {
    # Ollama 服务端：KV 缓存量化（q8_0 把 KV 体积减半，65536 窗口下 8G 内存是唯一活路）
    "OLLAMA_KV_CACHE_TYPE": "Ollama serve 读进程环境（f16/q8_0/q4_0）",
    # Ollama 服务端：FlashAttention 开关（KV 量化依赖它，写 1）
    "OLLAMA_FLASH_ATTENTION": "Ollama serve 读进程环境（1=开）",
    # Ollama 服务端：并发槽数（本项目单用户 + 8G 内存；2 路会让 KV 同乘 2）
    "OLLAMA_NUM_PARALLEL": "Ollama serve 读进程环境（1=单槽串行）",
    # torch MPS 分配闸门：HIGH 默认 1.7 会在 8G 统一内存上换页冻结（压到 1.0 后越界抛
    # 异常而不是拖死整机）；LOW 必须一起设——默认 1.4 > HIGH 1.0 会直接 RuntimeError
    "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "torch 初始化时读（≤1.0）",
    "PYTORCH_MPS_LOW_WATERMARK_RATIO": "torch 初始化时读（≤HIGH）",
}

# 退役键 → 退役原因（一句话讲清能力去了哪）。键名以字面量集中在此（不经 env_*），
# 审计的 B 项据此对 .env 残留报错。**这些键永远不会回到代码**：对应能力已整体删除，
# 不是"默认关闭"——别试图靠设值复活。
RETIRED_ENV_KEYS = {
    # 模型来源不再可配：构建期烘焙已移除（镜像不带权重），短名由 probe 的
    # ollama create 补建、权重文件由 base 镜像/tools/fetch_models.sh 供给——只剩 MODEL 短名一个口
    "RAG_GEN_MODEL_MODELSCOPE": "模型烘焙已移除：来源固定 ModelScope（tools/fetch_models.sh），选模型只改 MODEL",
    # 多连接下载移出 start.sh 后连接数硬编码（aria2 --split=16），键无处可读
    "RAG_OLLAMA_DL_CONNS": "fetch-models 移至 tools/fetch_models.sh：下载连接数已硬编码（aria2 --split=16）",
    "RAG_MODEL_DL_CONNS": "同上：检索模型下载连接数不再可配",
    # index_preflight 已收敛为"合同三证 + Qdrant 可达"（2026-11-10 嵌入服务化），精度
    # 由 runtime_infinity_dtype 单一事实源推导，全链 fp32 单一定档——覆写开关无对象
    "RAG_ALLOW_PRECISION_OVERRIDE": "精度预检闸门已删（全链 fp32 单一定档，无覆写可言）",
    "RAG_INDEX_PRECISION": "同上：目标精度跟随内存预算档推导，不再可指定",
    "RAG_INDEX_ALLOW_BATTERY": "电源/内存闸门已删（构建不再因电池/低电量拒绝，只 _resource_note 提示）",
    "RAG_INDEX_ALLOW_LOW_POWER": "同上",
    # 断点分片已删（chatbot.py index：中断不提供续算，重跑即全量）
    "RAG_EMBED_CHECKPOINT_CHUNKS": "断点续算已删：index 中断即重跑（无分片可续）",
    # npz 向量缓存随 2026-11-10 嵌入服务化整体退役：稠密向量存 Qdrant 集合本体，
    # 不再有磁盘缓存机器（EMBED_CACHE_DIR/EMBED_CACHE_ENABLED 常量同批删除）
    "RAG_EMBED_CACHE": "向量缓存已退役（嵌入服务化）：稠密向量存 Qdrant 本体，无磁盘缓存",
    # 分句走 semantic-text-splitter（无语言码概念）；sentencex 已从 requirements 移除
    "RAG_SENTENCE_LANG": "分句换 semantic-text-splitter：无语言码概念，sentencex 已移除",
    # 2026-11-17 死码/无效逻辑复审批量退役（四个键的解析行同日删除，见 chatbot.py 对应 tombstone）
    "RAG_INDEX_MIN_FREE_MB": "index 内存闸门已删（2026-11-10 服务化后预检只剩合同三证+Qdrant 可达；"
                             "2048 这行自服务化起就零消费——写它只是心理安慰，幻影闸门）",
    "RAG_EMBED_BATCH_SIZE": "全局批旋钮无消费者（构建走 RAG_HTTP_EMBED_BATCH，进程内 ST encode 用库默认），随 embed_batch_size() 退役",
    "RAG_CHILD_MIN_TOKENS": "子块最小长度零消费点（切分由 overlap+句界决定），早已不进切分指纹",
    "INDEX_DEVICE": "设备判定统一 get_device（mps>cuda>cpu），无独立索引设备（该键自诞生起零消费）",
    # 2026-11-22 服务代码归零：自写等待整套删除（HTTP 超时/urllib3 Retry/Qdrant wait=True
    # 接管），这两个键随之失去唯一消费者，按"能力已整体删除"具名退役
    "RAG_WEIGHTS_BACKGROUND": "自写权重等待已删：权重由构建期供给（Dockerfile/fetch-models），运行期 fail-fast",
    "RAG_MODEL_WAIT_SECS": "同上：模型等待秒数无消费者（已无自写等待）",
    # 2026-11-24 用户拍板：http 后端 /rerank 契约没有 max_length 字段，配置项整体退役；
    # 进程内 torch 备胎固定 384（见 RERANK_MAX_LENGTH 常量），不再提供"配了却不生效"的旋钮
    "RAG_RERANK_MAX_LENGTH": "http 后端 /rerank 无 max_length 字段（配置无效）；torch 备胎固定 384，键退役",
}


def _audit_literal_keys(path, strip_comments=True):
    """从非 Python 源文件提取环境键字面量（来源 2）。

    逐行剔除注释（# / ; 开头及其行内尾巴）后跑 _ENV_KEY_RE——注释里的键是文档，
    不是消费；不剔除会把 .env 说明文字里的键名洗白（本函数绝不用于 .env，原因同）。
    行内尾巴只剪 " #"/" ；" 起的注释，避免误伤值里的 #（URL fragment 罕见于这两个
    文件，宁可少剪）。
    """
    keys = set()
    try:
        with open(path, encoding="utf-8") as f:
            for raw in f:
                line = raw
                if strip_comments:
                    for _mark in ("#", ";"):
                        pos = line.find(f" {_mark}")
                        if pos >= 0:
                            line = line[:pos]
                        if line.lstrip().startswith(_mark):
                            line = ""
                for hit in _ENV_KEY_RE.findall(line):
                    keys.add(hit)
    except FileNotFoundError:
        pass  # 审计对象缺文件不崩：supervisord.conf 是可选编排，缺失=无消费贡献
    return keys


def _audit_ast_keys(path):
    """从 Python 源文件 AST 提取环境键消费点（来源 1，含注释剔除）。

    ast.walk 全树遍历 ast.Constant(str)：字符串常量是键名的唯一载体（env_* 调用、
    os.getenv、os.environ.get/setdefault/下标、f-string 静态段全在此）。f-string 的
    静态前缀（如 os.getenv(f"RAG_{name}") 里的 "RAG_"）会以裸前缀形态出现——带尾
    下划线的命中被 _ENV_KEY_RE 的形状约束自然丢弃，不误当键。
    """
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)
    keys = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            for hit in _ENV_KEY_RE.findall(node.value):
                keys.add(hit)
    return keys


def _audit_env_live_keys(path):
    """解析 .env 的生效赋值（非注释 KEY=...）→ {键: 行号}。

    规则与 start.sh/_load_dotenv 同源：空行/注释跳过、export 前缀剥离、键名形状
    校验（不符合键形的"赋值"不是环境键，静默跳过——审计只对账键名，不读值）。
    """
    live = {}
    with open(path, encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].lstrip()
            key, _sep, _val = line.partition("=")
            key = key.strip()
            if _sep and _ENV_KEY_RE.fullmatch(key):
                live[key] = lineno
    return live


def _audit_readme_s4_keys(path):
    """README §4（配置章）反引号包裹的键形 token = 文档承诺可配的键（来源：对账 C）。

    章节边界锚标题行（## 4. 配置 → 下一个 ## ），不锚行号（README 会持续演化）。
    反引号内容必须整段匹配键形：`RAG_QUERY_CACHE_*` 这类通配、`§10.2-D2` 这类
    引用、`streamlit` 这类小写自然排除——通配键族由其成员键逐个对账（.env 写了
    具体键就查具体键，文档里的通配不构成对账对象）。
    """
    keys = set()
    try:
        with open(path, encoding="utf-8") as f:
            in_s4 = False
            for raw in f:
                line = raw.rstrip("\n")
                if re.match(r"^## 4\.", line):
                    in_s4 = True
                    continue
                if in_s4 and re.match(r"^## ", line):
                    break  # 下一个二级标题 = §4 结束
                if in_s4:
                    for token in re.findall(r"`([^`]+)`", line):
                        if _ENV_KEY_RE.fullmatch(token):
                            keys.add(token)
    except FileNotFoundError:
        pass  # README 缺失不崩：只损失对账 C（正常部署里 README 与代码同仓）
    return keys


def cmd_config_audit(_args):
    """三向对账并打印报告；任何问题 exit 1（返回值经 main 转 exit code）。

    输出设计：每向一行 ✅/❌ + 明细缩进——失败者要看得出"删哪行/补哪键"，而不是
    只有总数。外部消费键中已进 .env 的会单独列出：它们是"仓库代码不读但生效"的
    唯一合法形态，列出来防止后人把 EXTERNAL_ENV_KEYS 误改成死键处理。
    """
    root = os.path.dirname(os.path.abspath(__file__))
    py_path = os.path.join(root, "chatbot.py")
    sh_path = os.path.join(root, "start.sh")
    sv_path = os.path.join(root, "supervisord.conf")
    env_path = os.path.join(root, ".env")
    readme_path = os.path.join(root, "README.md")

    consumed = set(_audit_ast_keys(py_path))
    py_n = len(consumed)
    consumed |= _audit_literal_keys(sh_path)
    consumed |= _audit_literal_keys(sv_path)
    consumed |= set(EXTERNAL_ENV_KEYS)  # 外部消费 = 本仓库不可见的真消费（来源 3）

    live = _audit_env_live_keys(env_path)
    s4 = _audit_readme_s4_keys(readme_path)

    log(f"配置审计：chatbot.py AST {py_n} 键 ∪ "
        f"start.sh/supervisord.conf 字面量 ∪ 外部 {len(EXTERNAL_ENV_KEYS)} 键 = 消费面 {len(consumed)}；"
        f".env 生效键 {len(live)}；README §4 键 {len(s4)}")

    problems = 0

    # A. .env 生效键 ⊆ consumed ∪ RETIRED（退役键由 B 单独报告，这里不重复计数）
    retired_live = sorted(k for k in live if k in RETIRED_ENV_KEYS)
    dead = sorted(k for k in live if k not in consumed and k not in RETIRED_ENV_KEYS)
    if dead:
        problems += len(dead)
        log(f"❌ A 死键 {len(dead)} 个（.env 声明但三个消费来源都不读——写了等于没写）:")
        for key in dead:
            log(f"      {key} (行 {live[key]})")
    else:
        log("✅ A .env 生效键全部有消费点（无死键）")

    # B. 退役键残留：报错附原因（RETIRED_ENV_KEYS 的存在意义，见块首）
    if retired_live:
        problems += len(retired_live)
        log(f"❌ B 退役键残留 {len(retired_live)} 个:")
        for key in retired_live:
            log(f"      {key} (行 {live[key]}) —— {RETIRED_ENV_KEYS[key]}")
    else:
        log("✅ B 退役键零残留")

    # 外部消费键信息位：在 .env 里的是合法配置（外部服务读进程环境）
    external_live = sorted(k for k in live if k in EXTERNAL_ENV_KEYS)
    log(f"   ℹ️ 外部消费键 {len(EXTERNAL_ENV_KEYS)} 个（仓库代码不读，外部服务从进程环境读）；"
        f"其中 .env 已配置 {len(external_live)}: {' '.join(external_live) if external_live else '—'}")

    # C. README §4 承诺的键 ⊆ consumed：文档不假闸门
    phantom = sorted(k for k in s4 if k not in consumed)
    if phantom:
        problems += len(phantom)
        log(f"❌ C README §4 幻影键 {len(phantom)} 个（文档承诺但无消费点——先修文档或恢复消费）:")
        for key in phantom:
            log(f"      {key}")
    else:
        log("✅ C README §4 配置表全部可兑现（无幻影键）")

    if problems:
        log(f"❌ 配置审计失败：{problems} 个问题（死键/退役残留/幻影键，见上）")
        return 1
    log("✅ 配置审计通过：.env 与文档承诺零死键")
    return 0


# ── deps-check：依赖 pin 对账（2026-11-12 audit A4）────────────────────────────
# 为什么要有它：requirements.txt 自称"本地现役环境的精确快照"，但快照会漂——审计
# 实测 9 个 pin 与本机现役版本不一致（transformers 4.53.2 vs 现役 4.44.2 等），
# "唯一真相文件"悄悄变成第二真相。这个命令把"清单 == 环境"变成可机检的不变量：
#   · 缺省（全量）：requirements.txt 每一条 == importlib.metadata 实装版本；
#     任一不符 exit 1。本地跑 = 校准闸门（改依赖后先跑它再提交）。
#   · --app-layer：只对账 Dockerfile 应用层两行 RUN ["pip","install"] 装的 pin，
#     清单**从 Dockerfile 现场解析**（Dockerfile 是唯一真相，这里不复制第二份）——
#     容器构建期跑（应用文件 COPY 之后、数据层之前），版本 ≠ Dockerfile 钉的值 =
#     镜像源/解析漂移当场构建失败，不等运行期。base 层钉的版本是镜像快照、不归
#     应用层管（换 base 才重对齐，见 Dockerfile 文件头分层定案），故有这个子模式。
def _deps_canonical(name):
    # PEP 503 名字归一：importlib.metadata 对大小写/下划线-连字符不做归一化查找，
    # `typing-extensions` vs `typing_extensions` 这类写法差异要显式拉平。
    return re.sub(r"[-_.]+", "-", name).lower().strip()


def _deps_read_pins_from_dockerfile():
    """Dockerfile 应用层 RUN ["pip","install",…] → [(name, pinned, lineno)]。

    exec-form JSON 数组整行解析（魔搭 parser 要求单行，见 Dockerfile 内注）；元素里
    含 "==" 的即 pin spec（选项 -i/--no-cache-dir 与 URL 值都不含），extras 标记
    `[torch,server]` 去掉后对账——extras 只影响装什么，不影响 dist 名。
    """
    root = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(root, "Dockerfile")
    pins = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            stripped = line.strip()
            if not stripped.startswith("RUN"):
                continue
            bracket = stripped[len("RUN"):].strip()
            if not (bracket.startswith("[") and bracket.endswith("]")):
                continue
            try:
                elems = json.loads(bracket)
            except ValueError:
                continue   # 非 exec-form 的普通 RUN（rm/python -c 那两行），跳过
            if not elems or elems[0] != "pip" or "install" not in elems[:2]:
                continue
            for spec in elems[1:]:
                if "==" not in spec or spec.startswith("-"):
                    continue   # 选项/URL/裸名（pip 本身），不参与对账
                name, _, ver = spec.partition("==")
                name = name.split("[", 1)[0]
                pins.append((name, ver.strip(), lineno))
    return pins


def cmd_deps_check(args):
    """pin 对账（全量 requirements.txt 或 --app-layer 的 Dockerfile 应用层子集）。"""
    if args.app_layer:
        pins = _deps_read_pins_from_dockerfile()
        if not pins:
            log("❌ deps-check --app-layer：Dockerfile 应用层没解析出任何 pin（RUN 行形态变了？）")
            return 1
        source = f"Dockerfile 应用层（{len(pins)} 个 pin）"
    else:
        root = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(root, "requirements.txt")
        pins = []
        with open(path, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                s = line.strip()
                if not s or s.startswith("#") or "==" not in s:
                    continue
                name, _, ver = s.partition("==")
                pins.append((name.split("[", 1)[0], ver.strip().split("#", 1)[0].strip(), lineno))
        if not pins:
            log("❌ deps-check：requirements.txt 没解析出任何 pin")
            return 1
        source = f"requirements.txt（{len(pins)} 个 pin）"

    import importlib.metadata as md
    problems = 0
    seen = set()
    for name, want, lineno in pins:
        canon = _deps_canonical(name)
        if canon in seen:
            log(f"⚠️  {name} 在清单里出现两次（行 {lineno}），以首条为准")
            continue
        seen.add(canon)
        try:
            got = md.version(name)
        except md.PackageNotFoundError:
            problems += 1
            log(f"❌ {name}=={want}（行 {lineno}）：环境未安装")
            continue
        # PEP 440 精确匹配语义：钉值是纯公共版本时，候选的本地版本段（+cpu 等）应忽略
        # —— pip 判 "already satisfied" 就是这个规则（容器/base 里 torch 实装 2.7.1+cpu、
        # 钉 2.7.1 合法满足；首例 2026-11-14 远程构建 [10/21] deps-check 误报实证）。
        # 真漂移照拦：公共版本不等（2.7.2+cpu vs 2.7.1）依旧报错构建失败。
        got_pub = got.split("+", 1)[0]
        want_pub = want.split("+", 1)[0]
        if got_pub != want_pub:
            problems += 1
            if args.app_layer:
                log(f"❌ {name}（Dockerfile 行 {lineno}）：钉 {want}，环境实装 {got}"
                    "—— 容器里这行 pip 装的就是钉值，此错 = 镜像源/解析漂移，构建应失败"
                    "（本地跑 --app-layer 时，容器专属钉如 click==8.1.8 不符属预期，不用管）")
            else:
                log(f"❌ {name}（行 {lineno}）：清单钉 {want}，环境实装 {got} —— 以环境为准改清单"
                    "（升级流程见 requirements.txt 头注），或 pip 安装对齐清单")
    if problems:
        log(f"❌ deps-check 失败：{source} 有 {problems} 处不符（见上）")
        return 1
    log(f"✅ deps-check 通过：{source} 与环境实装逐条一致")
    return 0


# ── 命令分发 ──
# 编排分工（2026-11-22 服务消亡，见 docs/reviews/service-elimination-plan-2026-11-22.md）：
# shell/supervisord 不再自带业务逻辑 —— 启动门禁 + 就绪探测 + 分块指纹自检 + 预热
# 全收敛为 probe（supervisord priority 20，非 0 退出给 supervisord 发 SIGTERM 退役容器）；
# infinity argv 直书 supervisord.conf（无 Python 包装层）；app 真服务单源 = cmd_serve（exec streamlit）。
COMMANDS = { "process": cmd_process, "index": cmd_index, "serve": cmd_serve, "probe": cmd_probe, "sparse": cmd_sparse, "compare-chunks": cmd_compare_chunks, "lexicon": cmd_verify_lexicon, "embedpairs": cmd_embedpairs, "stages": cmd_stages, "verify-build": cmd_verify_build, "evaluate": cmd_evaluate, "config-audit": cmd_config_audit, "deps-check": cmd_deps_check, "graph-build": cmd_graph_build, "graph-stats": cmd_graph_stats, "graph-query": cmd_graph_query, }


def _build_parser():
    """子命令解析器：命令集的单点真相 = COMMANDS（usage 与分发共用同一张表）。

    迁移前每个带参命令自己 new ArgumentParser 再 parse_args()——"一个命令有哪些参数"
    散在 4 处，帮助也各说各话。两处有意的行为变化（都从静默变报错）：
      - `process --help` 以前被零参命令静默忽略（照跑），现在打印该子命令的帮助
      - `lexicon a b c` 第三个位置参数以前被静默丢弃，现在 unrecognized arguments
    """
    parser = argparse.ArgumentParser(prog="chatbot.py", add_help=False)
    subs = parser.add_subparsers(dest="command")
    descriptions = {"compare-chunks": "分块结果 A/B 比较", "evaluate": "离线检索评估（不依赖 Ollama）", "embedpairs": "嵌入对拍探针：本地 torch vs http 服务（cos≥0.999 准入）", "verify-build": "构建期/发布前离线自检：index_manifest 与当前切分/词表/模型指纹（不连 Qdrant）", "config-audit": "配置审计：.env 死键 / 退役键残留 / README §4 幻影键三向对账（全离线）", "probe": "启动探针：Qdrant/Ollama/模型/图就绪闸 + 分块指纹自检 + infinity 就绪等待 + 常驻预热（supervisord 编排单点，非 0 退役容器）", "deps-check": "依赖 pin 对账：requirements.txt（缺省）或 Dockerfile 应用层（--app-layer）逐条 == 环境实装版本", "graph-build": "构建图谱旁路：chunks.db → graph.kuzu（实体/提及/关系/社区；不碰 process/index）", "graph-stats": "图谱只读统计：实体/关系/社区规模与 Top 榜", "graph-query": "调试图谱扩展：实体链接 → 1 跳/社区 → point_id 排名"}
    for name in COMMANDS:
        sub = subs.add_parser(name, add_help=True, description=descriptions.get(name))
        if name == "compare-chunks":
            sub.add_argument("a", help="基线文件（改动前存档的分块产物）")
            sub.add_argument("b", nargs="?", default=DEFAULT_B, help=f"对照文件（默认 {DEFAULT_B}）")
            sub.add_argument("--allow", action="append", default=[], help="允许不同的字段名，可重复指定，例如 --allow contextual_text")
        elif name == "deps-check":
            sub.add_argument("--app-layer", action="store_true", help="只对账 Dockerfile 应用层 RUN pip 装的 pin（容器构建期用；缺省对账全量 requirements.txt）")
        elif name == "lexicon":
            sub.add_argument("-q", "--quiet", action="store_true", help="只报告问题，不打印正常明细")
            sub.add_argument("alias_path", nargs="?", default=None, help=f"别名表路径（默认 {ALIAS_PATH}）")
            sub.add_argument("stop_path", nargs="?", default=None, help=f"停用词路径（默认 {STOP_PATH}）")
        elif name == "evaluate":
            sub.add_argument("evalset", help="评测集 JSONL：行=对象，query + chunks/parents/sources 真值数组（任 1-3 层）")
            sub.add_argument("--rerank", action="store_true", help="启用真重排（默认不加载重排器，度量 RRF 融合序）")
            sub.add_argument("--compare-rewrite", action="store_true", help="对拍模式：每行还须有 gold_rewrite，同集跑 raw(query)/gold(改写上限)两遍并输出 Δ 读数")
            sub.add_argument("--k", type=int, nargs="+", default=(1, 3, 5, 10), help="截断集，最大值兼作检索深度（默认 1 3 5 10）")
            sub.add_argument("--out", default=None, metavar="FILE", help="把汇总与逐条明细写成 JSON 报告（tmp+replace 原子写）")
            sub.add_argument("--graph", dest="graph", action="store_const", const=True, default=None,
                             help="显式启用图谱第三路（默认即启用；与 --no-graph 互为消融开关）")
            sub.add_argument("--no-graph", dest="graph", action="store_const", const=False,
                             help="仅测试/消融关闭图谱（不加载图库、图通道 0ms）；生产路径不提供该开关")
        elif name == "graph-build":
            sub.add_argument("--limit", type=int, default=0, help="只取前 N 个分块建图（烟雾测试；0=全量）")
            sub.add_argument("--min-pair-weight", type=int, default=GRAPH_BUILD_MIN_PAIR,
                             help=f"共现边入图门槛（默认 {GRAPH_BUILD_MIN_PAIR}）")
            sub.add_argument("--max-communities", type=int, default=GRAPH_BUILD_MAX_COMMUNITIES,
                             help=f"社区数上限（默认 {GRAPH_BUILD_MAX_COMMUNITIES}）")
            sub.add_argument("--no-titles", action="store_true", help="不把文档标题建成作品实体")
        elif name == "graph-query":
            sub.add_argument("query", help="待调试的查询文本")
            sub.add_argument("--source", default=None, help="只在该来源内扩展")
            sub.add_argument("--top-k", type=int, default=10, help="打印前 N 条（默认 10）")
            sub.add_argument("--text", action="store_true", help="附带分块原文（从 chunks.db 按 point_id 取）")
            sub.add_argument("--json", action="store_true", help="输出 JSON（给脚本消费）")
    return parser


def usage():
    log("用法: python chatbot.py <命令> [参数]")
    log("  " + " ".join(COMMANDS))
    log("Streamlit 界面: ./start.sh serve（或 python chatbot.py serve）")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        usage()
        return 0 if argv else 1
    name, rest = argv[0], argv[1:]
    if name not in COMMANDS:
        log(f"未知命令: {name}")
        usage()
        return 1
    # 旧协议保留：子命令运行期间 sys.argv 形态为 ["chatbot.py <name>", *rest]。参数已
    # 上收到 _build_parser，这条改写不再服务于解析，但调试/第三方脚本读 sys.argv 仍一致。
    sys.argv = [f"chatbot.py {name}"] + rest
    try:
        ns = _build_parser().parse_args([name, *rest])
    except SystemExit as exc:
        # argparse 的 --help(0)/参数错误(2)：从"就地终止进程"改为经 main 返回，退出码不变。
        return int(exc.code) if exc.code is not None else 0
    try:
        result = COMMANDS[ns.command](ns)
    except Exception as exc:
        # 命令级兜底：受控失败（摘要 + 完整栈 + 退出码 1），不再裸 traceback 中断。
        # SystemExit 不是 Exception 子类，cmd_serve 等显式 sys.exit 的退出码不受影响。
        log(f"❌ 命令 {name} 执行失败: {type(exc).__name__}: {exc}")
        log(traceback.format_exc().rstrip())
        return 1
    return int(result) if isinstance(result, int) else 0


if __name__ == "__main__":
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        _in_streamlit = get_script_run_ctx() is not None
    except Exception:
        _in_streamlit = False
    if _in_streamlit:
        run_streamlit()
    else:
        sys.exit(main())
