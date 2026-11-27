# P1-7a Docker 构建验证记录（2026-11-26）

> 结论：**应用层 Dockerfile 已真实构建通过**（含分片重组、graph.kuzu 还原、deps-check、verify-build 全绿）。
> 官方 base 镜像仓库在当前网络不可达，因此用本机已有镜像合成 base 完成验证；**生产 base 的 x86_64 构建仍需在仓库可达后补跑一次**。

## 1. 官方 base 不可达（外部阻塞）

```text
$ nslookup mshub-registry.cn-zhangjiakou.cr.aliyuncs.com
Address: 47.92.138.155

$ curl -v -m 10 https://mshub-registry.cn-zhangjiakou.cr.aliyuncs.com/v2/
* Trying 47.92.138.155:443...
* Connection timed out after 10002 milliseconds
```

- DNS 正常，TCP 443 连接超时；本机无代理环境变量。
- **Docker daemon 侧同样不可达**（排除 shell/curl 单侧网络问题）：
  `docker buildx imagetools inspect <base>` 报
  `dial tcp 47.92.138.155:443: i/o timeout`。
- 本机 16 个镜像中没有任何一个同时具备 `qdrant` 二进制 + `infinity_emb` + 模型权重，
  无法直接作为生产 base 的等价替代。

## 2. 本地合成 base 构建（应用层真实验证）

为验证 Dockerfile 本身（而不是假装通过），用本机 `rag-chatbot:latest`（Python 3.10 /
torch 2.7.1+cpu / 旧版应用）作合成 base，并对**仅验证用**的临时 Dockerfile 做三处注入：

| 注入 | 原因 | 是否进生产 Dockerfile |
|---|---|---|
| `COPY --from=hostartifacts chunks.db /app/artifacts/chunks.db` | 合成 base 没有 chunks.db；生产 base 自带 | 否 |
| `COPY --from=hostartifacts gen_tokenizer /app/artifacts/gen_tokenizer` | 合成 base 没有生成侧 tokenizer；生产 base 自带 | 否 |
| `RUN --mount=type=bind,from=models,target=/app/models python chatbot.py verify-build` | 合成 base 没有模型权重；生产 base 自带。只读挂载，不写镜像层 | 否 |
| `apt-get install build-essential` | 合成 base 是 arm64，`pytrec-eval-terrier 0.5.11` 只发布 x86_64 wheel；生产 base 是 x86_64 可直接装 wheel | 否 |

构建命令（命名上下文，不把 6.9G 模型塞进构建上下文）：

```bash
docker buildx build --load \
  -f /tmp/Dockerfile.verify \
  --build-arg BASE_IMAGE=rag-chatbot:latest \
  --build-context hostartifacts="$PWD/artifacts" \
  --build-context models="$PWD/models" \
  -t rag-chatbot:p1-7a-verify .
```

## 3. 构建结果

```text
#20 deps-check 通过：Dockerfile 应用层（21 个 pin）与环境实装逐条一致
#34 🔧 分块指纹: 索引=7f3b597a39e8d5ab / 当前=7f3b597a39e8d5ab
#34 🧬 模型内容指纹: 索引=7a66ee5161b0 / 当前=7a66ee5161b0
#34 🧮 词表指纹: 索引=d491515c19757aac / 当前=d491515c19757aac
#34 ✅ 集合目录 / WAL 目录 / 别名 / 产物同代
#34 ✅ 清单身份 = 当前服务身份
#34 ✅ Graph 1422 实体 / 5954 关系 / 41 社区（build c5034714）
#34 ✅ verify-build 通过
#35 naming to docker.io/library/rag-chatbot:p1-7a-verify
```

同时验证了本次新增的发布接线：

- `storage_pack/` 18 个 9MiB 分片在容器内 `cat | tar -x` 重组，`sha256sum -c` 全过；
- `artifacts/graph.kuzu` 从分片落到 `/app/artifacts/graph.kuzu`，Kùzu 可只读打开；
- Dockerfile 所有 `COPY` 源都能在 `HEAD` 树中找到（无“本地有、push 没有”的缺口）。

## 4. 验证中发现并修复的真实缺口

合成 base 暴露了两个“依赖 base 碰巧有”的隐式依赖，已在生产 Dockerfile 应用层显式钉版：

| 依赖 | 为什么必须进应用层 |
|---|---|
| `semantic-text-splitter==0.33.0` | `_chunking_config_fingerprint()` 把它的版本写进切分指纹；base 版本不同 → 容器现算指纹 ≠ 清单，verify-build 必红 |
| `pyahocorasick==2.3.1` | Graph Kùzu 实体匹配自动机；base 没有时 `verify-build [G]` 直接 `ModuleNotFoundError` |

这两条不是“为了合成 base 过关”的临时补丁：生产 base 是 10-28 的快照，Graph 代码 11-22 才成为必选，
不能假设 base 一定带 `pyahocorasick`；切分指纹更是必须与建索引环境同版。

## 5. 未完成项（明确挂账）

- **生产 base（x86_64）构建未跑**：`mshub-registry...` 不可达期间无法 `FROM` 官方镜像。
  仓库恢复后执行一次 `bash tools/ms_release.sh` 即可覆盖（preflight 已包含本次所有检查）。
- 合成 base 是 arm64，不能替代生产 x86_64 的 wheel/ABI 验证；本次只证明 Dockerfile 逻辑、
  数据接线、分片还原与 verify-build 判据正确。

## 6. 2026-11-27 首次真实生产构建：BuildFailed → 修复 → 复验

官方 base 仓库仍不可达，但 ModelScope 构建机在平台内网可以拉取 base，因此本次直接走
`tools/ms_release.sh` 的真实发布链路（push → build_image）完成生产验证。

### 6.1 失败现场

推送与触发均成功；构建进行 14 分钟后在 Dockerfile 最后一步失败：

```text
#29 [23/23] RUN ["python", "chatbot.py", "verify-build"]
  ✅ 1422 实体 / 5954 关系 / 41 社区（build c5034714）
  ❌ 缺少分块指纹，Graph 必选，拒绝加载
  ❌ graph.kuzu 与 manifest 不同代/不可读；跑 python chatbot.py graph-build 后重新打包
  ❌ verify-build 未通过：1 项不一致
ERROR: failed to solve: process "python chatbot.py verify-build" did not complete successfully: exit code: 1
```

### 6.2 根因

生产镜像按设计**不带 `chunks.db`**（~86MB，仅本地 `process`/`graph-build` 需要；
Dockerfile 不 COPY、`.dockerignore` 排除），只带同代派生的 `artifacts/chunks.meta.json`。
但 `_KuzuGraphBackend.open()` 只从 `chunks.db` 读当前分块指纹：

```python
current = chunks_meta_db_read() if os.path.exists(CHUNKS_DB) else None
current_fp = (current or {}).get("fingerprint")
if not current_fp:
    log("❌ 缺少分块指纹，Graph 必选，拒绝加载")
    return None
```

容器里 `CHUNKS_DB` 不存在 → `current=None` → 直接拒绝加载。此前的合成 base 验证
为了补 `gen_tokenizer` 一并注入了 `chunks.db`，把这个“本地有、生产没有”的缺口掩盖了；
这正是合成 base 不能替代真实生产构建的原因。

### 6.3 修复

新增 `chunks_meta_read()`：**库优先，库不存在/无 meta 时回退 `CHUNKS_META_JSON`**。
`CHUNKS_META_JSON` 是 `chunks_db_write()` 单事务提交后原子导出的派生副本，字段与库内
meta 同源；库存在时仍以库为准，不让派生副本反客为主。Graph 打开改用该函数。
新增 3 条回归：JSON 回退、两者皆缺返回 None、无 `chunks.db` 时 Graph 仍可打开。

### 6.4 复验

- 本地 `verify-build`：把 `artifacts/chunks.db` 临时移走（精确模拟容器）→ 通过；
- 合成 base **不再注入 `chunks.db`** 重新 `docker buildx build` → `verify-build` 通过，
  Graph 正常加载 1422 实体 / 5954 关系 / 41 社区；
- `pytest tests/test_graph.py`：8 passed；`./start.sh lint`：基线 221 → 221。

## 7. 2026-11-27 第二次生产构建：镜像构建成功，部署启动失败（supervisord 日志目录）

修复 Graph 回退后重新发布，状态从 `Building` 正常走到 `Deploying`（说明镜像构建与
`verify-build` 已通过），但约 1 分钟后转为 `DeployFailed`。运行日志：

```text
[2026-11-27 23:08:39] Error: The directory named as part of the path
/app/artifacts/logs/supervisord-main.log does not exist
[2026-11-27 23:08:40] Function instance exited unexpectedly(code 2, message:no such file or directory)
with start command 'supervisord -n -c /app/supervisord.conf'.
```

### 7.1 根因

`supervisord.conf` 的 `logfile=%(here)s/artifacts/logs/supervisord-main.log` 需要
`/app/artifacts/logs/` 预先存在；git 不跟踪空目录，Dockerfile 只 COPY 了 `artifacts/`
下几个文件，生产 base 也没有这个目录。本地 `./start.sh` 启动前会 `mkdir -p artifacts/logs`，
容器没有这层封装，于是 supervisord 直接拒启（退出码 2）。

### 7.2 修复

- Dockerfile 显式 `RUN ["mkdir", "-p", "/app/artifacts/logs"]`；
- 顺带加固：数据层 `rm -rf` 纳入 `/app/artifacts/chunks.db` 与 `chunks.json`。容器按设计
  只读 `chunks.meta.json`；若未来 base 重建时带进旧 `chunks.db`，`chunks_meta_read()`
  会优先读旧库指纹，导致 Graph 异代。现在从镜像层直接清掉这一类旧产物。

### 7.3 复验

- 合成 base（不注入 `chunks.db`）重新构建：`verify-build` 通过；
- 容器内 `test -d /app/artifacts/logs` → `DIR_OK`；
- 容器内 `timeout 8 supervisord -n -c /app/supervisord.conf`：正常打印
  `supervisord started` 并 spawn `ollama/qdrant/probe/app/infinity`，无
  `does not exist`（合成 base 缺 qdrant 二进制/模型，qdrant/infinity 退出属预期）。
