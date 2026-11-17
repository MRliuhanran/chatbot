#!/usr/bin/env python3
"""台账摘要工具的共享内核（build_stats / turn_stats，2026-11-17 去重复审合并）。

两工具保持 stdlib-only 独立 CLI；本模块只承载**与台账语义无关**的机械件——读 .env 单键、
JSONL 逐行解析、分位数、数字格式化、--json/--tail/缺文件的 CLI 骨架（两个 main() 曾逐字
同构仅差 3 处参数）。台账自身的语义（坏行判据 require、缺文件提示、聚合结构、人读输出）
全部留在各工具：共用的是协议，不是口径——这边改坏行判据不会偷偷改变某一边的统计。

直接 `python tools/xxx.py` 运行时 sys.path[0] 就是本目录，裸名导入可达；
`python -m tools.xxx` 形态由各工具把自己目录插到 sys.path 前列（见其 import 段）。
"""

import json
import math
import os

ENV_FILE = ".env"


def env_get(key, env_file=None):
    """从项目 .env 读单键（最小解析；进程环境优先由调用方自行覆盖）。"""
    try:
        with open(env_file or ENV_FILE, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line.startswith(f"{key}="):
                    return line.split("=", 1)[1].strip().strip("\"'")
    except OSError:
        pass
    return None


def load_rows(path, require=()):
    """读台账，返回 (合法行列表, 跳过的坏行数)。

    坏行 = json 失败、缺 ts、或缺 require 里任一键（如构建台账要求 stage——失败半截行
    不得混入"成功构建"口径）。require 默认空 = 单轮台账的宽松判据（error 行没有 stage）。
    """
    rows, bad = [], 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or "ts" not in row or any(k not in row for k in require):
                    bad += 1
                    continue
                rows.append(row)
            except ValueError:
                bad += 1
    return rows, bad


def pct(values, q):
    if not values:
        return None
    xs = sorted(values)
    return xs[max(0, math.ceil(q * len(xs)) - 1)]


def fmt(v):
    return "-" if v is None else f"{v:g}"


def run_cli(argv, env_key, default_file, missing_hint, summarize, print_human, load_require=()):
    """--json / --tail N / [FILE] 的 CLI 骨架（两工具 main() 的同构部分单点化）。

    语义由调用方注入：env_key + default_file 决定台账位置（显式 FILE 参数优先），
    missing_hint 是缺文件时的补救指引，summarize/print_human 决定输出形态，
    load_require 透传 load_rows 的坏行判据。返回进程退出码。
    """
    args = list(argv)
    as_json = "--json" in args
    args = [a for a in args if a != "--json"]
    tail = None
    if "--tail" in args:
        i = args.index("--tail")
        try:
            tail = int(args[i + 1])
            del args[i:i + 2]
        except (IndexError, ValueError):
            print("⚠️  --tail 需要跟一个数字，如 --tail 5")
            return 1
    path = args[0] if args else (env_get(env_key) or default_file)
    try:
        rows, bad = load_rows(path, require=load_require)
    except FileNotFoundError:
        print(f"还没有台账：{path} 不存在。{missing_hint}")
        return 0 if os.path.exists(os.path.dirname(path) or ".") else 1
    except OSError as exc:
        print(f"❌ 台账不可读: {type(exc).__name__}: {exc}")
        return 1
    if bad:
        print(f"⚠️  跳过 {bad} 个坏行（写入半截等，不影响其余汇总）")
    if not rows:
        print(f"台账为空：{path}")
        return 0
    if as_json:
        print(json.dumps(summarize(rows), ensure_ascii=False, indent=2))
        return 0
    if tail:
        for r in rows[-tail:]:
            print(json.dumps(r, ensure_ascii=False))
        return 0
    print_human(summarize(rows), path)
    return 0
