# 服务代码归零与业务代码最小化：修改清单

> 时间：2026-11-22
> 目标：不保留自写服务化代码；进程、图、模型、下载、发布尽量交给外部组件；业务胶水最少化。
> 边界：RRF、父块去重、token 预算、指纹闸门是业务不变量，不能为了少代码而外包。

## 0. 结论

**已执行（2026-11-22）**：S1 完成——graph_service.py 已删除，Graph 改为 Kùzu 嵌入式图库（artifacts/graph.kuzu，manifest v3）；应用/CLI 经外部 Kùzu driver 只读打开。

必须继续删除的自写服务：

1. ~~graph_service.py（158 行自建 HTTP 服务）~~ 已删除/已换 Kùzu
2. cmd_all + run-infinity + run-app（自写进程监督/看门狗，约 400 行）
3. start.sh（669 行自写起停/健康/pid 所有权/模型下载）
4. stream_chat（约 120 行自写 Ollama NDJSON 解析）
5. 图构建/查询（SQLite + 正则实体 + BFS 社区）
6. tools/ 自写发布/评估/统计（约 1300 行）
7. cmd_serve、_infinity_spec、模型引导、health 等待

目标形态：

    Streamlit（外部）
      → 检索/生成编排（Haystack 2.x 或极薄自定义）
          ├─ Qdrant（外部）
          ├─ 图数据库（Memgraph/Kùzu，外部）
          ├─ infinity（外部）
          └─ Ollama（外部 + 官方 SDK）
    进程编排：process-compose 或 supervisord
    模型：huggingface_hub / modelscope
    发布/评估：CI + ruff + pytest + ranx/ir_measures
    保留：指纹、token 预算、父块去重、上下文格式、严格错误

## 1. 自写服务：必须删除

| 编号 | 当前代码 | 替换方法 | 验收 |
|---|---|---|---|
| S1 | graph_service.py | 删除；Graph 改外部图数据库；应用用官方 driver | 无该文件、无 RAG_GRAPH_URL |
| S2 | cmd_all | process-compose/supervisord 的 program + autorestart | 删除 cmd_all |
| S3 | run-infinity / run-app | 编排配置直接写命令 | 删除两个入口 |
| S4 | cmd_serve | streamlit run 直接启动 | 删除端口/pid 探测 |
| S5 | start.sh 的 _start/_stop/_status/_owned_pid/_wait_http/_ensure_infinity | process-compose YAML | start.sh < 80 行 |
| S6 | _infinity_spec | 移到编排配置 | Python 内无 argv |
| S7 | _wait_http_ready/_wait_infinity_ready | wait4x/readiness probe | 删除 |
| S8 | _ensure_runtime_models/_ensure_ollama_model/_models_group_complete | 构建期 HF/ModelScope 下载 | 运行时只做文件存在检查 |
| S9 | _port_in_use/_streamlit_pids | 编排层单实例 | 删除 |
| S10 | _startup_fingerprint_selfcheck/_warm_resident_model | healthcheck/启动探针 | 删除线程 |
| S11 | Dockerfile ENTRYPOINT python chatbot.py all | process-compose/supervisord | 镜像入口替换 |
| S12 | fetch-models（start.sh） | huggingface-cli/modelscope | 删除自写下载 |

## 2. 自写客户端：换官方 SDK

| 编号 | 当前 | 替换 |
|---|---|---|
| C1 | stream_chat | ollama 官方 SDK；保留 mem guard/timeout 薄包装 |
| C2 | OllamaChatBackend | SDK 适配器 |
| C3 | HttpEmbeddingBackend | openai SDK（OpenAI 兼容） |
| C4 | HttpRerankBackend | cohere SDK 或 httpx 薄客户端 |
| C5 | GraphHttpBackend | Memgraph/Kùzu driver |
| C6 | _model_http_json | SDK；只保留返回值合同校验 |

## 3. Graph：不自写图服务与图算法

| 编号 | 当前 | 替换 |
|---|---|---|
| G1 | _GraphBuilder | 外部 NER（HanLP/spaCy/GLiNER）+ 图库导入 |
| G2 | _GraphBackend（SQLite） | Cypher/Kùzu 查询 |
| G3 | 正则实体挖掘 | 外部 NER；人工别名表保留 |
| G4 | BFS 社区 | GDS/MAGE/NetworkX |
| G5 | graph.db + manifest | 图库 + manifest（保留指纹） |
| G6 | graph-build/stats/query | 薄 CLI 调 driver |
| G7 | 图服务部署 | Memgraph 进程/容器；或 Kùzu 嵌入 |

### 选型

| 选项 | 形态 | 优点 | 代价 |
|---|---|---|---|
| Memgraph | 外部服务 | 轻、Cypher、MAGE、可网络部署 | 多进程/镜像；数据重建 |
| Neo4j | 外部服务 | 成熟、GDS | JVM 内存大 |
| Kùzu | 嵌入式库 | 零服务、低内存、Cypher | 不网络；算法靠 NetworkX |
| FalkorDB | 外部服务 | 轻 | 生态较少 |
| SQLite 直连 | 嵌入式库 | 无迁移 | 不是图数据库 |
| Qdrant 图模拟 | 外部服务 | 不新增组件 | 图语义弱 |

推荐：必须网络/独立部署选 Memgraph；8G 单机且零服务优先选 Kùzu。

## 4. RAG 编排：可选框架

| 编号 | 当前 | 可选替换 | 风险 |
|---|---|---|---|
| R1 | _async_retrieve/hybrid_search | Haystack 2.x AsyncPipeline | 父子块/标签/指纹需适配 |
| R2 | plan_generation/token 预算 | PromptBuilder | 精确 token 上界要保留 |
| R3 | run_turn 事件 | 框架 streaming | UI 契约重写 |
| R4 | evaluate | ranx/ir_measures | 折叠/层级口径 |
| R5 | 查询缓存/改写 | 框架/cachetools | 代际失效 |

建议：先删服务，再 Haystack spike；等价后再删自定义 pipeline。LlamaIndex 更图原生但 LLM 抽取成本高。

## 5. 工具/CI

| 编号 | 当前 | 替换 |
|---|---|---|
| T1 | tools/ms_release.sh（554 行） | GitHub Actions/ModelScope CI |
| T2 | tools/pack_big_storage.sh | git-lfs/oras；不支持则保留最小 split |
| T3 | tools/lint_gate.py | ruff + reviewdog/ruff-action |
| T4 | tools/canary_check.py | pytest + snapshot |
| T5 | turn_stats/build_stats/_stats_common（432 行） | DuckDB/jq/OTel |
| T6 | compare-chunks | deepdiff/jq |
| T7 | config-audit | pydantic-settings/import-linter |
| T8 | deps-check | pip check/pip-audit/uv |
| T9 | stages/verify-build | DVC/lakeFS 或 50 行 manifest 校验 |
| T10 | lexicon 自检 | pyahocorasick + pytest |

## 6. 保留的最小业务胶水

- 指纹闸门与 manifest（数据血缘）
- token 预算/历史整轮淘汰
- 父块去重
- RRF（10 行纯函数）
- document 标签/上下文格式
- 严格错误（不降级）
- 查询缓存键（代际失效）
- 评测层级/折叠口径（ir_measures/ranx 适配）

## 7. 迁移顺序

Phase 0：冻结 eval/canary；写三通道测试。
Phase 1：选图库；导入；删 graph_service、GraphHttpBackend、RAG_GRAPH_URL；换编排；删 start.sh/cmd_all/run-*。
Phase 2：stream_chat 换 ollama SDK；embed/rerank 换 openai/cohere；对拍 id 序。
Phase 3：NER/图算法外移；Cypher 替换 SQLite。
Phase 4：工具/CI 外移。
Phase 5：Haystack spike（可选）。

## 8. 需要拍板

1. 图数据库：Memgraph（网络）还是 Kùzu（嵌入/零服务）？
2. 是否引入 Haystack/LlamaIndex，还是保留薄自定义 pipeline？
3. ModelScope 是否允许 Memgraph 镜像/二进制与 graph 数据分片？

## 9. 一句话

先把服务交出去，再把业务压到不可再少的纯函数与适配层；不要用框架替换正确性不变量，也不要用自写服务换部署自由。

## 10. 实施状态（2026-11-22 落地）

| 编号 | 结论 | 落点 / 偏离说明 |
|---|---|---|
| S1 | ✅ 完成 | graph_service.py 已删；Kùzu 嵌入式（`artifacts/graph.kuzu` + manifest v3），应用/CLI 经 driver 只读 |
| S2 | ✅ 完成 | `cmd_all` 已删；启动胶水收敛为 `chatbot.py probe`（supervisord priority 20）；qdrant/ollama 的崩溃重启由端口预检 + `autorestart=unexpected` 承担（外部占用 → 复用退出；空闲 → 起真服务并看护） |
| S3 | ✅ 完成 | `run-infinity` / `run-app` 已删；infinity argv 直书 `supervisord.conf`，app 走 `cmd_serve` |
| S4 | ✅ 完成（字面偏离） | 端口/pid 探测、Qdrant/图门禁全部删除；`cmd_serve` 保留为 ~10 行 env→streamlit exec 适配器（单一端口真相 `APP_PORT`，`RAG_BIND_ADDRESS` 缺省 127.0.0.1）——不是"streamlit run 直接启动"的字面形态，但门禁已上移 probe |
| S5 | ✅ 完成（行数偏离） | start.sh 629 → 119 行（含头注释；逻辑全删，仅剩 `.env` 导出 + supervisorctl 转发 + 子命令透传 + setsid 脱离调用方进程组 + stop 等待旧 supervisord 真正退出/清理陈旧 socket）。计划目标 <80 行，119 行为可读性保留 check 聚合与后台存活保障 |
| S6 | ✅ 完成 | `_infinity_spec` 已删；Python 内无 infinity argv，conf 载荷与旧 spec 逐字对齐（两对 `--model-id/--served-model-name`） |
| S7 | ✅ 完成（部分保留） | `_wait_http_ready` / `_http_ready` 已删；probe 自带 `_probe_http_ok/_probe_wait_http`（未引入 wait4x）。`_wait_infinity_ready` **保留**：它是运行期 `_warm_engine` 与 probe 共用的两段式就绪判据，删除会丢"embeddings/rerank 真打一发"语义 |
| S8 | ✅ 完成（部分保留） | 下载/落位逻辑全删；probe 只做存在性检查 + 本地 GGUF `ollama create`。`_ensure_ollama_model`/`_ollama_models_present` 保留（无网络下载）；`_wait_infinity_ready` 见 S7 |
| S9 | ✅ 完成 | `_port_in_use` / `_streamlit_pids` 已删；单实例由编排层保证 |
| S10 | ✅ 完成（落点变更） | 线程已删；分块指纹自检 + 常驻预热**移入 `cmd_probe`**（保留 2026-11-01 冷启动教训与 ms_release 300s 指纹契约） |
| S11 | ✅ 完成 | `ENTRYPOINT ["supervisord","-n","-c","/app/supervisord.conf"]`；Dockerfile COPY conf，应用层 pin `supervisor==4.3.0` |
| S12 | ✅ 完成（迁移而非删除） | fetch-models 从 start.sh **迁出**至 `tools/fetch_models.sh`（自包含，运行时零调用）——保留外部 base 镜像构建能力；`.dockerignore` 以 `tools/*` + `!tools/fetch_models.sh` 放行该脚本 |
| C1 | ✅ 完成 | `stream_chat` 换官方 `ollama` SDK（0.6.3）；事件契约/熔断/超时薄包装保留 |
| C2 | — 不适用 | 无独立 `OllamaChatBackend` 需要适配（生成路径只有 `stream_chat`） |
| C3/C4/C6 | ⏸ 保留薄 httpx | openai/cohere SDK 未引入：现有薄客户端已满足合同校验（条数/模型名/维度），换 SDK 无收益且增加版本面 |
| C5 | ✅ 完成 | Kùzu driver |
| G1/G3/G4 | ⏸ 未采纳 | 外部 NER / Louvain 不引入：正则实体 + BFS 社区是业务口径（别名表人工维护），换库属独立工程 |
| G2/G5/G6/G7 | ✅ 完成 | Kùzu 查询 / graph.kuzu + manifest / 薄 CLI / 嵌入式零服务 |
| R1–R5 | ⏸ 拒绝 | Haystack/LlamaIndex 不引入：RRF/父块去重/token 预算/指纹闸门是业务不变量，薄自定义 pipeline 更可控 |
| T1–T10 | ⏸ 暂缓 | 发布/评估/统计工具仍被日常使用；迁 CI 属独立工程，不在本批 |
| B4 | ⏸ 暂缓 | 与本批无依赖，留待后续 |

**已知偏离汇总**（相对 §1/§2 的字面清单）：cmd_serve 保留薄适配器（S4）；fetch-models 迁移而非删除（S12）；`_wait_infinity_ready` 保留（S7）；指纹自检/预热落点改为 probe（S10）；start.sh 119 行（S5）。全部偏离均为"删除自写服务逻辑"目标下的最小保留，且均有运行期契约理由（端口单一真相 / 外部构建 / 运行期就绪判据 / ms_release 契约）。

**已知边界（非缺陷，S9 决策）**：qdrant/ollama 若复用了外部实例，本 program 以 EXITED 表示“不接管”，之后不会监视外部实例；外部实例消失需手动 `supervisorctl start qdrant|ollama`（旧 start.sh 的看门狗等待接管已随所有权逻辑删除）。容器内无外部实例，program 正常 RUNNING 并由 `autorestart` 看护。
