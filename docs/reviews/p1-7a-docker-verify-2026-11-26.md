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
