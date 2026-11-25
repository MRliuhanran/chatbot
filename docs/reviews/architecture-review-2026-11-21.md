# 架构复盘与极限优化清单

> 时间：2026-11-21（Asia/Shanghai）
> 对象：/Users/liuhranran/Documents/pycode/chatbot 当前工作树（含未提交改动）
> 性质：**一次性评审报告，不是"现行架构真相"**。现行真相仍是 README.md §5/§10 + 代码本身；本报告只回答"现在长什么样、为什么长成这样、下一步最值得动哪里"。
> 证据口径：代码/manifest/日志为 A 级；本次实际执行的只读命令与离线评估为 B 级；推断与建议为 C 级，均已标注。A/B 样本很小，不能当因果结论。

> **2026-11-21 决策更新（用户）**：图谱不是可选实验，而是**必选组件**。
> 本报告 §0 第 10 条、§6 A1/A7、§7.1、§8 中"默认关/可关闭/仅本地实验"的表述已被本决策覆盖；
> 必选的语义、改造清单、质量前提与验收标准见 **§11**。核心变化：图谱进入构建、启动、检索、发布、评测的硬路径；缺图/过期/不兼容 = 明确失败，不再静默退双路。
>
> **实施状态（2026-11-21 晚）**：graph_service.py 已删除；Graph 改为 **Kùzu 嵌入式图库**（外部组件、单文件、Cypher，无自写 HTTP 服务），`artifacts/graph.kuzu` + manifest v3，加载校验 chunk/aliases/code/DB meta；RAG_GRAPH_URL/GraphHttpBackend 已移除，start.sh/cmd_all/Dockerfile 不再编排 Graph 服务；召回 payload 已裁掉 parent_text（top_k 后批量补），查询缓存键已带集合名。**生产检索是 asyncio 三通道**（AsyncQdrantClient + httpx + Kùzu，dense/sparse/graph 并发；旧同步实现保留仅供对拍，不在路径上）。**仍未完成**：自写进程编排（cmd_all/run-*/start.sh）、自写 Ollama 客户端、构建流水线、retrieval 事件瘦身、AOP Channel 抽象、删除旧同步代码。**2026-11-22 更新**：上述"仍未完成"中的自写进程编排（cmd_all/run-*/start.sh 的起停/健康/pid 逻辑）已删除，统一改 supervisord 编排（probe 启动闸门 + 五 program）；`stream_chat` 已换 ollama 官方 SDK 0.6.3；实施明细与偏离见 `docs/reviews/service-elimination-plan-2026-11-22.md` §10；`RAG_STRICT_OWNERSHIP` 已随 start.sh 所有权逻辑退役并从 `.env` 删除。

---

## 0. 摘要（先给结论）

1. **这套系统的本质不是"聊天机器人"，而是一台高保障的 RAG 实验台**：单文件 11,296 行、381 个函数、六层依赖、四进程、五道发布闸门；它把"数据同源、可复现、失败可见"做到了远超一般个人项目的程度。
2. **在线主链路已经定型**：指纹闸门 → 可选改写 → 稠密+稀疏召回（默认 Qdrant 服务端 RRF）→ 图谱第三路（**必选组件**，见 §11）→ 父块去重 → **全体候选重排** → token 硬上界装配 → Ollama 流式生成 → Streamlit。
3. **当前工作树存在一个"未纳入治理"的图谱子系统**：chatbot.py 未提交新增约 1,949 行，RAG_GRAPH 默认 auto，本地 graph.db 已存在；但 README、.env、Dockerfile、发布脚本、config-audit 都不知道它。线上应用（pid 2230）实际加载的是 **旧代码构建的旧图**。
4. **图谱的 fail-open 已经出现实证缺口**：graph_manifest.json 记录 code_fingerprint=591f3a70fa99，当前代码算出 68373e91fe36，_GraphBackend.open() 仍返回可用（只校验了 chunk_fingerprint）。更严重的是，_GRAPH_CODE_UNITS 只含函数/类源码，**不含挖掘正则等模块常量**——即使补上 code_fp 校验，改常量仍不会被发现。
5. **图谱的质量证据目前是负面的**：同一份 22 条 live.sample.jsonl、不启用重排：无图 chunks R@1=0.4286；开图后 R@1=0.2381（旧图与新图读数相同）；父块 MRR 0.7833→0.7500；来源 MRR 0.9091→0.9318。**分层指标互有胜负，chunk 顶层明显变差**。n=21/22，不能判因果，但"默认开、无 A/B、无评测凭证"本身就不符合本仓库自己的决策标准。
6. **重排是当前最大的延迟尾部**：实测一次 /v1/rerank 墙钟 **936.8s**，另一次 /v1/embeddings **941.2s**；同一台 8G 机器上并发评估把单个 infinity worker 堵死。日志里的正常重排也要 1.4–10.8s/轮，召回 1–8s/轮。
7. **构建的瓶颈是嵌入而不是写库**：最近一次全量索引 wall_s=3630.6，其中 embed_s=3605.6；补算 14,497 条，约 **4 条/秒**。收编（clone）路径只要 5.9–10.2s，说明"增量/复用"机制是有效的，但"换模型/换切分"的代价极高。
8. **资产冗余和构建上下文膨胀**：chunks.json 61MB（已退役）、embeddings/*.npz 88MB（旧缓存）、vector_cache.sqlite3 95MB、chunks.db 86MB、graph.db 17MB。.dockerignore 排除了 vector_cache，却**没有排除 chunks.db/graph.db**，每次构建白传约 103MB。
9. **工程纪律的重心偏了**：正确性/数据血缘的投入接近饱和，而自动化测试、质量评测、引用可追溯、延迟预算、模块化这些"产品化"投入严重不足——没有测试框架、没有 CI、evalsets/ 最大 22 条、UI 不展示资料来源。
10. **下一步最值得做的不是再加一道闸门**，而是：① 把图谱升级为**必选主链路**——先修质量/指纹/部署，再 fail-closed（§11）；② 把"答案质量"变成可回归的指标；③ 把来源/引用做成用户可见能力；④ 把重排/生成延迟压到可接受区间；⑤ 给 11k 行单文件一个可测试的模块边界。

---

## 1. 我是怎么读的（方法与证据等级）

分五遍，每遍只回答一个问题：

| 遍 | 问题 | 做法 | 产出 |
|---|---|---|---|
| 1 | 它由哪些部件组成？ | 目录/行数、README §5/§10、归档架构文档、start.sh/Dockerfile/supervisord | 物理拓扑与六层图 |
| 2 | 数据怎么流动？ | 从 corpus/ 追到 chunks.db→Qdrant→检索→prompt→Ollama→Streamlit | 离线/在线两条链 |
| 3 | 为什么是现在这样？ | 读代码注释里的决策记录、git log、README §10.2 | 决策-代价表 |
| 4 | 哪些说法已经失效？ | 对 manifest、日志、当前代码做交叉核对；实测 graph 加载与 A/B | 5 条新证据 |
| 5 | 下一步动哪里？ | 按"影响×确定性×可逆性"排序，给出 0–2 天/2 周/6 周/12 周路线 | 优化组合与路线图 |

**证据等级**：A=代码/产物/日志直接可见；B=本次命令实测；C=推断/建议。文中会标注。**未做**：没有改任何仓库文件（除本报告）；没有重建正式 graph.db；没有完成带重排的 A/B（被 936s 的长尾打断，见 §5.4）。

---

## 2. 当前架构全景

### 2.1 一句话

本地/单容器部署的垂直领域 RAG 问答：corpus/*.txt 经归一化与父子分块，建 Qdrant 稠密（bge-m3, 1024d）+ 稀疏（BM25）索引；在线做双路召回、服务端 RRF、可选图谱扩展、父块去重、全候选重排、token 预算装配，交给本地 Ollama 的 2B 模型流式生成，Streamlit 单页展示。

### 2.2 物理拓扑

| 组件 | 本地地址 | 进程/归属 | 职责 | 关键数据 |
|---|---|---|---|---|
| Streamlit 应用 | 127.0.0.1:8501（容器 7860） | python chatbot.py serve / all，pid 2230 | UI、登录门、单轮编排、会话历史 | st.session_state（进程内） |
| Qdrant | 127.0.0.1:6333（gRPC 6334） | .bin/qdrant/qdrant，pid 2214 | 向量库、payload、服务端 RRF、BM25 | storage/ 约 230MB 占盘 |
| infinity | 127.0.0.1:8001 | infinity_emb，pid 见 .infinity.pid | bge-m3 嵌入 + bge-reranker-v2-m3 重排，同实例 | 模型权重 6.9GB |
| Ollama | 127.0.0.1:11434 | 外部实例（本机复用） | minicpm5-2b 流式生成 | 模型在 ~/.ollama |
| 图谱（可选） | 进程内 SQLite | 应用进程内 _GraphBackend | 实体链接/1 跳扩展/社区摘要 | artifacts/graph.db 17MB |

### 2.3 六层代码（chatbot.py）

| 层 | 内容 | 关键符号 | 规模/备注 |
|---|---|---|---|
| L1 | 配置/日志/硬件/运行态 | env_*、get_logger、RuntimeProfile、_RuntimeState | import 期求值；非法配置所有命令起不来 |
| L2 | 纯函数 | 归一化、父子切分、token 预算、RRF、去重、上下文格式 | 不碰网络/磁盘；但图谱的 _GraphBuilder 也放在这一带，边界已模糊 |
| L3 | 适配器 | EmbeddingBackend/RerankBackend/OllamaChatBackend，Torch/HTTP 实现 | 唯一允许 requests/qdrant_client/torch 的层 |
| L4 | RAGEngine | hybrid_search、_gate_check_collection_fingerprint、_server_fusion_points | 300 行 hybrid_search，当前最复杂函数 |
| L5 | 编排 | run_turn、CLI COMMANDS、cmd_all、cmd_stages | 单轮/构建/部署 |
| L6 | Streamlit | run_streamlit、_stream_reply、登录门 | 唯一 import streamlit |

规模事实（B）：wc -l chatbot.py = **11,296**；AST 顶层/嵌套函数 **381** 个；最长函数 build_index 788 行、hybrid_search 300 行、cmd_all 253 行、cmd_verify_lexicon 225 行、cmd_evaluate 220 行。

### 2.4 离线链路

    corpus/*.txt (997 篇, 7.8MB)
      → normalize_text / fix_quotes / OpenCC t2s
      → _hierarchical_split: parent ≤512 tok, child ≤128 tok, overlap 32, parent_min 192
      → _contextual_text: 子块前拼同父块最多 120 字前文
      → chunks.db (21,255 子块 / 4,852 父块) + artifacts/docs/*.json 逐篇缓存
      → index:
           ├─ clone: 服务端快照克隆旧集合（点数/维度/距离/指纹/身份全过）→ 5.9–10.2s
           ├─ hybrid: 内容哈希向量缓存命中 + HTTP 补算 → 本次 3,630s
           └─ empty: 合法空库
      → Qdrant collection rag_documents_v1__<build8> + alias rag_current
      → index_manifest.json（chunk_fp / lexicon_id / collection / points / embed_identity）
      → graph-build（可选，旁路）: chunks.db + aliases → entities/mentions/relations/communities → graph.db

    指纹：切分指纹（配置+源 sha+代码）、词表指纹（别名+停用词+BM25 编码+Qdrant 版本）、嵌入身份（服务版本/模型/dtype/content_key/code_key）。

关键产物（A）：

| 文件 | 大小 | 作用 | 现状 |
|---|---:|---|---|
| artifacts/chunks.db | 86MB | 分块唯一真相（sqlite） | 活跃；chunks.json 已退役但仍在盘 |
| artifacts/chunks.json | 61MB | 旧平铺数组 | 不再读写，可清理 |
| artifacts/docs/ | 997 文件 | 逐篇分块缓存 | 增量 process 用 |
| artifacts/vector_cache.sqlite3 | 95MB | 按文本内容哈希缓存稠密向量 | 活跃；.dockerignore 已排除 |
| artifacts/embeddings/*.npz | 88MB | npz 缓存时代遗留 | 不再读写，可清理 |
| artifacts/graph.db | 17MB | 图谱旁路 | **旧代码构建，仍被加载** |
| artifacts/index_manifest.json | 583B | 发布清单 | chunk_fp 7f3b597a39e8d5ab，collection rag_documents_v1__e30e7417 |
| storage/ | 230MB 占盘 | Qdrant 数据 | 大文件走 storage_pack/ |
| models/ | 6.9GB | bge-m3 + reranker + 备选模型 | 固定资产 |

### 2.5 在线链路（一轮问答）

1. **指纹闸门**：_gate_check_collection_fingerprint 读首点 payload 比 chunk_fp；全量 scroll 比词表指纹；失败/混合态直接抛错（fail-closed，不检索）。
2. **可选改写**：RAG_REWRITE=1 且 history>0 时，用生成模型做一次小请求；失败退回原 query。
3. **查询缓存**：RAG_QUERY_CACHE_TTL=60、RAG_QUERY_CACHE_MAX=64；键 = (query, top_k, source, graph_epoch)。
4. **图谱计划**（RAG_GRAPH=auto 且 db 可用时）：Aho-Corasick 实体链接 + 全局线索词 → local/global/hybrid；超时 40ms、连续失败 3 次熔断 60s。
5. **召回**：默认 _server_fusion_points 用 Qdrant Query API 一次往返做 dense+sparse prefetch + RRF；非默认权重/深追踪/有图谱计划时退回客户端 weighted_rrf。召回深度 RAG_RECALL_LIMIT=10（每通道），融合上限 20。
6. **图谱第三路**：_GraphBackend.rank 返回最多 24 个 point_id，按 GRAPH_WEIGHT=0.45 加入 RRF；图谱独有 id 再 retrieve 补 payload。
7. **父块去重**：同父块兄弟子块只留融合名次最好的一个。
8. **重排**：对去重后的**全体候选**调 infinity /v1/rerank（bge-reranker-v2-m3，top_n=候选数，服务端不得裁剪）；取 top_k=10。
9. **装配**：<document index=... source=... id=... chunk=... score=...> 包裹父块正文；历史整轮 FIFO 淘汰；输入上界 num_ctx - RAG_INPUT_RESERVE；num_ctx=min(模型原生, 内存档位)，8G 档为 32768。
10. **生成**：Ollama /api/chat NDJSON 流；RAG_THINK=1 时 thinking 与正文同栏；无输出长度闸（RAG_NUM_PREDICT=0 → -1）；无重试；内存熔断 95%；流读/整轮超时均为 0（不限）。
11. **UI**：st.write_stream 追加渲染；失败/空答/done_reason=length 显式提示；Stop 主动 events.close() 断上游；成功才入历史，孤儿 user 回滚。
12. **观测**：turns.jsonl（TTFT/tps/prefill_ratio/phases）+ OTel trace/metrics（未配端点时零成本）。

### 2.6 运行与部署

- 本地：start.sh 管 Qdrant/Ollama/infinity/应用；pid 文件 + 命令行归属判定；外部实例默认复用，RAG_STRICT_OWNERSHIP=1 拒绝。
- 容器：ENTRYPOINT python chatbot.py all，父进程监督 Qdrant/Ollama/infinity/Streamlit；两段式就绪；子进程崩溃指数退避重启。
- 可选：supervisord.conf 四 program；run-infinity --watch / run-app --watch 是看门狗。
- 发布：tools/ms_release.sh preflight（Qdrant 已停、verify-build、EXPECTED_FP、git 追踪/10MiB、离线三闸、竞态闸）+ 运行日志验收；storage_pack/ 分片绕过 10MiB 限制。
- 治理：config-audit（.env 死键/退役键/README 幻影键）、deps-check（PEP 440 对账）、lint（基线闸门）、stages（四阶段新鲜度）、canary（8 条逐位对拍）、check（五闸聚合）。

### 2.7 当前工作树状态（重要）

- git diff --stat：179 文件、+2,044/−345；chatbot.py **+1,949/−233**；README 仅 +20/−13；.env 未改。
- 新增图谱配置（RAG_GRAPH 等 12 个键）只在代码里，**README §4、.env、Dockerfile、config-audit 都没有**。
- graph.db/graph_manifest.json 被 .gitignore:30 忽略；Dockerfile 不 COPY、不构建；因此 **本地有图、部署无图**，行为静默分叉。
- 线上应用日志显示 "图谱已加载: 1548 实体 / 8453 关系 / 44 社区（build 63e159ed）"；这是旧代码构建的旧图（见 §5.1）。

---

## 3. 回溯：这套架构是怎么长出来的

### 3.1 时间线（从 README §10.2 与 git log 抽取）

| 时间 | 变更 | 解决的痛点 | 留下的代价 |
|---|---|---|---|
| 2026-10-24 | 驻留策略定稿：应用层不做内存编排 | 避免"卸载/加载抖动" | 冷启动与 OOM 交给 Ollama/进程巡检 |
| 2026-10-28 | 内存熔断 95%、登录门 | OOM 可控；平台 iframe 登录 | 触线直接失败，不排队 |
| 2026-10-29 | payload 随召回、计时、原子写 | 少一次 RTT；可归因 | 代码复杂度上升 |
| 2026-10-30 | 嵌入/重排服务化、上下文预算、路径收敛 | 进程内 torch 太重 | 多一个 infinity 进程与单点 |
| 2026-10-31 | 动态上下文窗口、容器两段式就绪 | 换模型不写死；绕开健康探测窗口 | 8G 档被钳到 32768 |
| 2026-11-10 | 服务端 RRF、查询缓存、OTel、重排全候选 | 快、可观测、少截断 | 单 worker、长尾、缓存一致性 |
| 2026-11-11 | pydantic 解析、supervisord、日志换芯、审计 | 配置/多进程/日志可靠 | 依赖与编排面扩大 |
| 2026-11-12~15 | 依赖/lint/配置/发布五闸、金丝雀 | 防"带病发布" | 发布流程重，人工成本高 |
| 2026-11-17 | sentence-transformers 换芯、死码清理 | 两端同源；减债 | 换芯即全量重建风险 |
| 2026-11-18 | filelock 替换手写锁 | 消灭"陈旧锁"状态 | 锁语义换内核 |
| 2026-11-19 | 向量缓存、contextual retrieval、span 树 | 构建增量；召回补指代；可观测 | 缓存代际/精度盲区 |
| 2026-11-21 | **图谱旁路（未提交）** | 想补"关系/全局"问题 | 治理、质量、部署三处未闭环 |

### 3.2 关键决策表：选择、放弃、代价

| 决策 | 被放弃的选项 | 当时的理由 | 今天的代价 |
|---|---|---|---|
| 单文件 chatbot.py | 包/多模块 | 一个 shell、一个 Python、一个 README；部署无 import 路径问题 | 11k 行、381 函数、无测试、审查困难 |
| fail-closed 指纹闸门 | 可用的旧库 + 警告 | 不让用户静默吃旧知识库 | 改语料不重跑 = 服务直接不可用 |
| 代码默认值为唯一权威 | .env 为配置中心 | 任何回答可归因到确定配置 | 配置项多、审计复杂、文档易漂 |
| 不发 system prompt、资料走 user | system 里写"只依据资料回答" | 小模型对 system 服从性差；最小 prompt | 无"必须引用"硬约束，模型先验可答 |
| 重排吃全体候选、不截断 | 候选池截断/预算收缩 | cross-encoder 与 RRF 名次常不一致，错杀不可回补 | 2vCPU 上 1–10s，长尾 936s |
| 动态窗口 = min(模型原生, 内存档) | 固定 RAG_NUM_CTX | 换模型不写死；8G 不 OOM | 8G 只能 32768，131k 能力用不上 |
| 生成不重试/不拒答/无长度闸 | 重试、拒答、max_tokens | 失败显式；不让系统替用户决定 | 空答/截断/长思考直接暴露给用户 |
| 会话只存 st.session_state | 持久化 | 单机自用；减少状态 | 刷新/重启即丢；FC 30min 杀 |
| 本地模型 + 本地检索 | 云 API | 隐私、成本、离线 | 2B 质量 + CPU/MPS 延迟上限 |
| 组件尽量外部化 | 手写 | 少造轮子 | 多进程/多依赖/单点竞争 |
| 图谱 auto 默认开 | off 或显式 on | "零配置、缺失即退" | 未评测的行为改变；部署/本地分叉 |

### 3.3 它真正优化的是什么

不是"最快"或"最准"，而是：

1. **数据血缘可证明**：任何一个索引都能说清"由哪份语料、哪版切分、哪个模型、哪版代码、哪个 Qdrant 产生"。
2. **确定性/可复现**：代码默认值、精确 pin、金丝雀逐位、canary 需要显式 --capture。
3. **失败可见**：空答、截断、降级、混合态、旧索引都显式红。
4. **本地/私有/低资源**：2B + 8G 可跑，全部离线。
5. **最小部署面**：一个 Python、一个 shell、一个 Dockerfile。

这些目标完成得很好。**但它们是"实验台"的目标，不是"产品"的目标。** 产品还需要：答案对不对、用户信不信、等待能不能忍、改动敢不敢发、多人能不能用。这些指标当前基本没有自动化。

---

## 4. 反思：十个结构性张力

### T1 治理的完备性 vs 未纳入治理的图谱

README 说"现行真相 = README §5/§10 + 代码"，每一个机制都有证据与决策记录。图谱 1,949 行、默认 auto、本地已生效，却没有 README、没有 .env、没有 config-audit、没有发布物、没有评测。这不是"功能未完成"，而是**治理标准被绕过**：一旦默认开，它就已经在生产行为里，不再是实验。

### T2 "正确性"被定义成数据新鲜度，而不是答案质量

五道闸门能保证"索引与语料同代"，但保证不了"召回的相关文档对不对"、"答案有没有依据"。图谱把噪声实体注入候选集，没有任何闸门能发现；canary 只对 8 条查询的 top-10 逐位对拍，对"质量变差"不敏感（只要基线跟着变）。

### T3 单文件的部署便利 vs 11k 行的维护成本

单文件确实让 Docker/部署简单；但 381 个函数、9 个 150+ 行函数、无类型检查、无单元测试，使"改一处、影响哪里"只能靠人读注释。图谱又加了 1.9k 行到同一文件。**部署便利的收益已经兑现，维护成本的账单正在到期。**

### T4 召回纯度 vs 延迟

"不截断"在质量上是对的，但代价被低估：20 条候选在 2vCPU 上重排 1–10s；有图谱时 44 条；单 infinity worker 一堵，整轮 900s+。当前没有"延迟预算"这个一等公民，只有事后日志。

### T5 2B 模型 + 无限输出 + 思维链 vs 用户体验

.env 里 RAG_THINK=1、RAG_NUM_PREDICT=0（不限长），8G 档 32768 窗口。2B 模型在思考链上可能吃掉大量输出预算，甚至出现"正常结束但正文 0 字"；UI 把 thinking 与正文同栏拼接，用户无法区分"在想"和"在答"。这不是 bug，是产品选择，但对"问答台"来说代价偏高。

### T6 可追溯性做了一半

prompt 里有 <document index=... source=...>，first_retrieval(events) 拿到了完整结果，然后 UI 丢弃。用户看不到"答案依据哪几条资料"，也无法点开原文。**这是当前投入产出比最高的产品缺口**：数据已经在手，只差渲染。

### T7 本地与部署的静默分叉

本地有 graph.db、MPS、32k 窗口、外部 Ollama；容器没有图、纯 CPU、2vCPU、1800s 强杀。README 说"性能不可能完全一致"，但**功能/行为也不一致**（图开/关），且没有 parity 测试。

### T8 观测很丰富，但不能驱动动作

turns.jsonl 有 20+ 字段、OTel 有 span 树/metrics，但没有 dashboard、没有告警、没有质量指标、没有缓存命中率聚合。诊断仍靠"人 grep 日志"。

### T9 资产治理 vs 磁盘现实

项目对"发布面 10MiB"极其严格，但本地 artifacts/ 里有 61MB 退役 JSON、88MB 退役 npz、95MB 缓存、86MB DB、17MB 旧图；构建上下文还会带上未排除的 DB。**对外严格、对内浪费**。

### T10 单用户假设 vs 公网部署现实

登录门是自报手机号（无密码），.env 现在 RAG_LOGIN_ENABLED=0；没有限流、没有配额、没有多租户。README 明确"不做"，但只要部署到公网，这就是风险而不是取舍。

---

## 5. 本次实测：十条新证据

### E1 图谱 DB 与代码不同代，但仍被加载（A/B）

- artifacts/graph_manifest.json：build_id=63e159ede7e50475、code_fingerprint=591f3a70fa99、aliases_fingerprint=a14672838d26420c、chunks=21255。
- 当前代码：_source_fingerprint(_GRAPH_CODE_UNITS, hexlen=12) = 68373e91fe36。
- _GraphBackend.open() 实测返回非 None，并打印"图谱已加载"。
- 原因：_GraphBackend.open() 只校验 graph_manifest_version 与 chunk_fingerprint；code_fingerprint/aliases_fingerprint 只写不读。
- 进一步：_GRAPH_CODE_UNITS 只列了 _graph_spans、_graph_entity_type、_graph_communities、_graph_bigrams、_graph_mine_clean、_GraphBuilder 的源码；_GRAPH_MINE_PATTERNS/_GRAPH_MINE_STRIP/_GRAPH_CUES 等模块常量不在指纹里。**即使补上 code_fp 校验，改正则也不会触发失效。**

### E2 旧图里有明显噪声实体；用当前代码重建后部分消失（A/B）

旧 graph.db 实测包含：

| 实体 | 类型 | df | 问题 |
|---|---|---:|---|
| 帮助 | person | 621 | 普通动词被当人名；量级足以污染图 |
| 希望 | person | 576 | 同上 |
| 平谈判 | event | 45 | 应为"和平谈判"，前缀剥离制造了残词 |
| 使党 | org | 59 | 跨词捕获 |
| 召开党 | org | 14 | 跨词捕获 |
| 人民团 | org | 121 | 应为"人民团体"或"全国人民团体" |
| 中国 | person | 3740 | 类型错误（且是最高频实体之一） |

用当前代码在 /tmp 重建（不动仓库）：**1,475 实体 / 30,201 提及 / 6,308 关系 / 38 社区，5.2s**。旧图是 1,548 / 38,150 / 8,453 / 44。当前代码已修掉 帮助、希望、使党、召开党，平谈判→和平谈判；仍有 全国人民团 这类残词。说明：
- 旧图质量确实更差；
- 当前挖掘仍有精度问题；
- 线上应用正在用更差的旧图（E1）。

### E3 图谱 A/B：chunk 顶层变差，source 略好（B，n 小）

同一 evalsets/live.sample.jsonl（22 条，真值层 n=21/20/22），不启用重排：

| 配置 | chunks R@1 | chunks MRR@10 | parents R@1 | parents MRR@10 | sources MRR@10 | 墙钟 |
|---|---:|---:|---:|---:|---:|---:|
| 服务端 RRF，无图 | **0.4286** | **0.4762** | 0.7000 | **0.7833** | 0.9091 | 23.3s（冷） |
| 客户端 RRF，无图 | **0.4762** | **0.5000** | **0.7500** | **0.8250** | 0.9091 | 5.6s |
| 开图（旧图） | 0.2381 | 0.3095 | 0.6000 | 0.7500 | 0.9318 | 4.8s |
| 开图（当前代码新图） | 0.2381 | 0.3095 | 0.6000 | 0.7500 | 0.9318 | 48.9s（受拥塞） |

观察：
- 开图与不开图的差异**不是单纯多了一路候选**：有图谱计划时 _use_server_fusion 强制为 False（hybrid_search 7075–7082），所有命中实体的查询都退回客户端融合。**图谱实验同时改变了融合路径**，两个变量混在一起。
- 旧图与新图读数完全相同，说明在这 22 条上，图谱候选对最终 top-10 的影响主要不是"新旧实体差异"，而更可能是"候选/融合路径"本身。也可能是两代图候选高度重合。无论哪种，**当前没有把图谱的净效应分离出来**。
- 小样本、无重排、query 缓存/服务状态可能影响；不能据此判死刑，但足以要求"默认关 + 评测凭证"。

### E4 重排/嵌入的延迟尾部：60s 超时没有兜住 936s（B）

- 日志：模型服务 .../v1/rerank 936.816s；并发评估中 .../v1/embeddings 941.191s。
- 配置：RAG_MODEL_HTTP_TIMEOUT 默认 60s；.env 未覆盖。
- 结论：requests 的 timeout=60 是 socket 读超时，不是整请求 deadline；服务端慢速/排队时实际墙钟可以远超 60s。单 infinity worker 被一个长请求占住，后续所有检索/重排排队。
- 这次带重排的 A/B 因此被中断；这本身是"单点 + 无 deadline + 无并发隔离"的实证。

### E5 查询缓存键缺"库代"（A，推断）

hybrid_search 缓存键（7044–7058）= (query, top_k, source, graph_epoch)。没有 collection、build_id、lexicon_id、chunk_fingerprint。指纹闸门在缓存之前跑，保证"当前索引与语料一致"；但 index 切别名到同指纹的新集合、或 sparse 重建词表后，TTL 内仍可能返回旧集合/旧词表的缓存结果。窗口最大 60s，影响有限，但属于"可解释性漏洞"：读数与直查不再逐条相同。

### E6 构建上下文白传 103MB（A）

.dockerignore 排除了 artifacts/chunks.json、artifacts/vector_cache.sqlite3*、artifacts/embeddings/、artifacts/docs/，但没有排除：
- artifacts/chunks.db 86MB（镜像不用，只 COPY chunks.meta.json）
- artifacts/graph.db 17MB（镜像不用）
- artifacts/graph_manifest.json、graph.db.lock
每次 docker build 都会把它们塞进构建上下文。对 CI 的传输/缓存都是纯浪费。

### E7 退役资产约 150MB（A）

- artifacts/chunks.json 61MB：CHUNKS_JSON 常量注释明说"退役，不再写不再读"。
- artifacts/embeddings/*.npz 88MB：npz 缓存时代遗留，当前 _VectorCache + Qdrant 本体已替代。
- 旧 graph.db 17MB：若按 E1 重建可替换。
可立即回收约 **149MB**；vector_cache/chunks.db 是活跃资产，不要误删。

### E8 全量重嵌入 1 小时，增量路径很快（B）

artifacts/builds.jsonl 最近一次 index：
- wall_s=3630.629，embed_s=3605.629，write_s=23.441；
- vectors_source=hybrid，reuse_points=6758，recompute_points=14497；
- http_batch=32，write_workers=4；
- 即 **14,497 条补算用了 1 小时，约 4 条/秒**；若 21,255 全量约 1.5 小时。
同文件的 clone 路径：wall_s=5.867 / 10.234，零重算。说明"增量/收编"是正确的，但"换模型/换切分"的代价必须被产品化（GPU/量化/更小模型/后台任务）。

### E9 没有测试与 CI（A）

全仓 grep '^def test_|^class Test' = 0；README §9 明确"没有测试框架与 CI"。当前质量靠 stages、canary、人工验收。canary 只 8 条，evalsets/ 最大 22 条；没有生成侧评测。

### E10 实时体感：TTFT 16–30s，重排 1–10s（B）

artifacts/turns.jsonl 最近几条：
- retrieval_elapsed 8.7–35.0s；ttft_s 16.4–30.8s；tps 15.9–53.7；num_ctx=32768；
- load_ms 3.3–8.6s；prefill_ms 3.4–20.9s；
- 日志 "检索分段" 显示重排 1.4–10.8s、召回 1–8s。
这些数字与 8G/2vCPU/MPS 的硬件上限一致，但用户等待已经接近"不可用"边缘。

---

## 6. 优化组合：极限头脑风暴

> 排序口径：P0=不做会继续产生错误行为/错误证据；P1=高价值且可逆；P2=中期能力；P3=研究性。
> "成本"是相对本仓库的工程成本，不是绝对人天。
> 每条都尽量给出"先做什么、怎么验收"；无法验收的条目不应进入 P0/P1。

### A. 图谱（P0 先止血）

| ID | 优化点 | 为什么/证据 | 动作 | 验收 | 优先级 |
|---|---|---|---|---|---|
| A1 | **必选，缺图即失败** | 用户决策：图谱不是可选实验 | 移除 auto/off 语义；构建/启动/检索都要求 graph.db 与 manifest 同代；缺失/过期/不兼容 → 明确失败并给重建命令（§11） | 新环境不建图无法启动/检索；旧图被拒载 | P0 |
| A2 | 加载校验 code/aliases/params | E1：code_fp 不符仍加载 | 打开时比对 code_fingerprint、aliases_fingerprint、chunk_fingerprint、params；不符拒载并给重建命令 | 构造旧图→open() 返回 None + 明确日志 | P0 |
| A3 | 指纹覆盖常量 | 正则/线索词改动不触发失效 | 把 _GRAPH_MINE_PATTERNS/_GRAPH_MINE_STRIP/_GRAPH_CUES 等纳入指纹 payload（或显式版本号） | 改正则→指纹变→旧图拒载 | P0 |
| A4 | 图谱与融合路径解耦 | 有图计划即禁用 server fusion，变量混淆 | 先做 dense+sparse 服务端融合，再把图谱 ranking 作为第三路在客户端合并；或统一客户端融合但单独开关 | 同一查询：server fusion 结果不变；graph 只追加候选 | P0 |
| A5 | 图谱实体精度评估 | E2：帮助/希望/平谈判/人民团 | 抽样 200 实体人工标注；给挖掘加"词性/频次/PMI/边界"约束；必要时引入小 NER（可选依赖） | 实体 precision ≥ 0.9（先定阈值）；噪声表清零 | P0 |
| A6 | 图谱净效应 A/B | E3：指标混在一起 | 固定 fusion/rerank，四组：无图/server、无图/client、有图/server、有图/client；n≥100 | 图谱增量带来的 nDCG 提升有置信区间；否则默认关 | P0 |
| A7 | 图谱构建进 stages/发布 | 本地有图、部署无图 | graph-build 成为构建硬阶段；graph.db+manifest 进 storage_pack/镜像；stages 增 [E]；verify-build/preflight 校验 | 镜像内必带同代图；缺图构建失败 | P0 |
| A8 | 增量建图 | 全量 5.2s 目前可接受，但语料增长会线性 | 按 doc sha 复用 mentions/relations；或先只做"增量实体/提及" | 改一篇只重算一篇 | P2 |
| A9 | 超时/熔断调参 | 40ms 在负载下频繁超时（日志实证） | 记录 p50/p95；默认 100–150ms；超时只退图不报错 | 查询 p95 图耗时 < 预算；降级率可观测 | P1 |
| A10 | 社区过滤尊重 source | _rank_global 未用 source | 社区候选按 source 过滤/加权 | source 过滤下不返回其他来源 | P1 |
| A11 | 图谱证据进 UI | 已有 entities/communities | 在来源面板显示"命中实体/关系/社区摘要" | 用户可见图谱贡献 | P2 |
| A12 | 删死代码 | _graph_cosine 无调用 | 删除；补 _graph_mine_clean 表单测试 | lint/测试通过 | P0 |

### B. 检索与重排

| ID | 优化点 | 为什么/证据 | 动作 | 验收 | 优先级 |
|---|---|---|---|---|---|
| B1 | 重排候选预算 | 20–44 条 × 2vCPU = 1–10s，长尾 936s | 加 RAG_RERANK_MAX_CANDIDATES（默认 24，0=全量）；只对"分数断层以下"裁剪；保留显式全量开关 | 同 nDCG 下 p95 延迟降 30%+ | P1 |
| B2 | 小/量化重排器 | models/ 已有 mxbai-xsmall、gte | 加 RAG_RERANK_MODEL_PATH 选择；离线 A/B nDCG vs 延迟 | 延迟降 2–5x，nDCG 损失 <1pp | P1 |
| B3 | 重排分数缓存 | 重复查询/图谱候选重复 | 按 (query_hash, text_hash) 缓存分数 TTL；与查询缓存分层 | 命中率/延迟可观测 | P2 |
| B4 | 重排失败降级 | 当前 http rerank 失败整轮失败 | RAG_RERANK_FAIL_OPEN=1：失败退回 RRF 序 + 显式"未重排"标记 | 服务挂时仍可答，UI 明示 | P1 |
| B5 | 嵌入模型选型 | 全量 1h，bge-m3 1024d | 用 bge-base-zh/bge-small-zh 做 A/B；维度/构建时间/质量 | 质量损失可接受时构建 < 20min | P1 |
| B6 | dtype/device A/B | 当前 fp32/MPS；8G 紧张 | fp16/bf16、ONNX int8、CPU/GPU 对照 | 质量不降、内存/延迟改善 | P2 |
| B7 | RRF 权重调参 | 双路 1:1，未按语料调 | 网格搜索 dense/sparse 权重；按 query 类型自适应 | nDCG 提升有 CI | P2 |
| B8 | 召回深度 | RAG_RECALL_LIMIT=10 | 试 15/20（配合 B1），看 Recall@k 与延迟 | 召回提升 > 成本 | P2 |
| B9 | BM25 调参 | Qdrant multilingual + 中文停用词 | k1/b、停用词、字段 boost；与别名表联动 | 稀疏通道单独评估 | P2 |
| B10 | 元数据过滤 | payload 只有 source/parent_id | 增加 book/volume/doc_num/title/year；UI 过滤 | 可按卷/篇过滤 | P1 |
| B11 | 分块参数实验 | 128/512/32 固定 | 96/160、384/640、overlap 0/64 网格；固定评测 | nDCG/延迟曲线 | P2 |
| B12 | contextual prefix A/B | 120 字默认；eval 仅 2 条 | 0/60/120/240 四臂；独立 artifacts | 收益 > 构建成本 | P1 |
| B13 | 重排字段 A/B | child vs parent | RAG_RERANK_ON 两臂；固定候选 | nDCG 决策 | P2 |
| B14 | 查询指令 A/B | RAG_EMBED_QUERY_INSTRUCTION 为空 | bge 官方指令 vs 裸查询 | 检索指标 | P2 |
| B15 | 多样性 | 父块去重后仍可能近重复 | MMR / 来源去重；top_k 内限制同源条数 | 人工相关性 | P3 |
| B16 | 两阶段重排 | 全候选一次 cross-encoder | 小模型 top-50 → 大模型 top-20 | 延迟/质量 | P2 |
| B17 | 选择性改写 | RAG_REWRITE=0；A1 收益 +0.45 | 仅指代词/省略检测时改写；规则/小模型 | 多轮 Recall 提升 | P1 |
| B18 | 多查询/HyDE | 未做 | 3 条改写 + RRF；成本上限 | 质量/延迟 | P3 |
| B19 | 去重策略 | 同父只留一条 | 保留 2 条同父（不同子块）做覆盖；评估 | 答案完整性 | P3 |

### C. 生成与上下文

| ID | 优化点 | 为什么/证据 | 动作 | 验收 | 优先级 |
|---|---|---|---|---|---|
| C1 | 输出预算 | RAG_NUM_PREDICT=0 不限长；2B 易跑飞 | 默认 2048 或动态 min(4096, 窗口余量)；-1 保留为显式 | 截断率/空答率下降 | P0 |
| C2 | 思维链默认关/折叠 | .env THINK=1，UI 同栏 | 默认关；开启时 st.expander 独立；思考 token 上限 | 首字/完成时间下降；用户可区分 | P0 |
| C3 | system prompt A/B | 现在恒空 | 加最小 system："仅依据资料；用 [n] 引用；资料不足要说明"；A/B | 引用率/正确率 | P1 |
| C4 | 引用强制与校验 | 无硬约束 | prompt 要求 [n]；生成后正则校验；缺引用给提示 | 引用率 ≥ 80% | P1 |
| C5 | 低置信/零命中策略 | 检索为空也生成 | 可选"资料不足"模板；或显式 warning；不默认拒答 | 用户可感知 | P1 |
| C6 | 上下文顺序 | 资料在前、提问在最后 | A/B：最相关资料靠近提问；或加"先看资料"指令 | nDCG/人工 | P2 |
| C7 | 历史摘要 | 整轮 FIFO，长会话丢早期 | 每 N 轮生成摘要；或保存"用户关注点" | 长会话连贯性 | P2 |
| C8 | 会话持久化 | B1 缓发；FC 30min 杀 | 按匿名 cookie/登录 id 落盘 sqlite；恢复 | 刷新/重启可续 | P1 |
| C9 | 注入防护 | 语料正文可含指令 | 标签转义；检测"忽略以上"；系统提示隔离 | 红队样例 | P2 |
| C10 | 输出预留 | RAG_INPUT_RESERVE=0 | 预留 min(512, 10% 窗口)；动态 | 不截断输入 | P2 |
| C11 | 停止/重生成/编辑 | 只有 Stop | 重生成、编辑上一条、复制 | UX | P2 |
| C12 | 模型回退 | 只有 minicpm5-2b | 若可用更大模型，按延迟/质量切换 | 质量提升 | P3 |

### D. 评测与质量（最该补的欠账）

| ID | 优化点 | 为什么/证据 | 动作 | 验收 | 优先级 |
|---|---|---|---|---|---|
| D1 | 评测集扩到 200–500 | 现 20/22；canary 8 | 分层：实体、关系、多跳、否定、指代、无答案、多轮；标注 sources/parents/chunks | 每层 n≥30；有置信区间 | P0 |
| D2 | 生成侧评测 | 完全没有 | 人工 rubric（正确/有据/引用/完整）+ LLM judge 校准 | 每版报告 | P0 |
| D3 | CI（离线） | 无 CI | 纯函数单测 + 小语料 fixture + 录制嵌入；不依赖服务 | PR 必过 | P0 |
| D4 | 单测/属性测试 | 381 函数零测试 | 优先：切分、预算、RRF、去重、缓存键、图谱清洗 | 覆盖率核心 ≥60% | P0 |
| D5 | 统计显著性 | 小样本易漂 | paired bootstrap、置信区间、最小可检测效应 | 不因噪声改默认 | P1 |
| D6 | 质量 dashboard | 只有 JSONL | 每版 nDCG/Recall/引用率/延迟/空答率 | 可看趋势 | P1 |
| D7 | 在线反馈 | 无 | 点赞/点踩/引用点击；匿名聚合 | 真实问题发现 | P2 |
| D8 | canary 扩容 | 8 条 | 30–50 条，覆盖新增图谱/改写 | 逐位或容差 | P1 |
| D9 | A/B 开关框架 | 环境变量散落 | 统一 flag 注册表 + 实验 ID；结果写 manifest | 可追溯 | P1 |
| D10 | 评测凭证进发布 | 无 | evalsets/receipts/<build>.json；发布前比对 | 回归即拦 | P2 |

### E. 架构与可维护性

| ID | 优化点 | 为什么/证据 | 动作 | 验收 | 优先级 |
|---|---|---|---|---|---|
| E1 | 模块化单体 | 11,296 行单文件 | 拆 rag/config.py、domain/、adapters/、retrieval/、graph/、ui/；保留 chatbot.py 入口 | 每模块 <1.5k 行；导入方向测试 | P1 |
| E2 | 导入边界 | 六层只靠注释 | import-linter 或自定义 AST 测试：L2 不 import L3+；L4 不 import UI | CI 拦截 | P1 |
| E3 | 类型检查 | 无 | pyright/mypy 渐进；先新代码 | 新代码 0 error | P2 |
| E4 | 配置 schema | 57+ 键手写 | pydantic BaseSettings（早已评估）；生成 config show/文档 | 配置漂移减少 | P2 |
| E5 | 事件契约 | 字符串 kind | TypedDict/dataclass；版本号 | 生产/消费同测 | P2 |
| E6 | 错误分类 | 大量 broad except | 自定义异常：GateError/ModelError/GraphError；UI 映射 | 归因更准 | P2 |
| E7 | 拆长函数 | build_index 788、hybrid_search 300 | 提取服务对象；先加测试再拆 | 复杂度下降 | P1 |
| E8 | 清死码/遗留 | chunks.json/npz/_graph_cosine | 删文件/常量；config-audit 扩展 | 无引用 | P0 |
| E9 | 单文件产物（若必须） | 部署约束 | 若保留单文件：用 zipapp/shiv 打包；源码仍分模块 | 部署仍一键 | P3 |
| E10 | 插件接口 | 只有 3 个 backend | Embedding/Rerank/Graph/Store 协议；配置选择 | 换模型不动主链 | P2 |
| E11 | 依赖策略 | 87 pin，手写对账 | uv/pip-tools 锁；保留 deps-check | 可复现 | P2 |
| E12 | 文档生成 | README 巨型 | 函数注释/配置表自动生成；README 只留决策 | 不再手抄 | P2 |

### F. 性能与资源

| ID | 优化点 | 为什么/证据 | 动作 | 验收 | 优先级 |
|---|---|---|---|---|---|
| F1 | 嵌入加速 | 4 条/秒，1h | GPU/MPS 调优、fp16、ONNX、batch；换小模型 | 构建 <20min | P1 |
| F2 | 构建并行/断点 | 单线程 process | 文档级并行；向量缓存已有；失败续算 | 构建时间线性下降 | P2 |
| F3 | 查询嵌入预热 | 冷启动 1–7s | keep-alive、启动预热、连接池 | 首问 <2s | P1 |
| F4 | 重排延迟 | 1–10s，936s 长尾 | 见 B1/B2/B4；infinity deadline/隔离 | p95 <3s | P0 |
| F5 | Qdrant 调优 | 默认 HNSW | gRPC、HNSW m/ef、on_disk、payload index | 召回/延迟 | P2 |
| F6 | Ollama 并发 | NUM_PARALLEL=1 | 2 路需内存实测；否则显式队列/提示 | 吞吐/稳定 | P2 |
| F7 | 上下文档位 | 8G→32768 | 试 16k/32k 的 TTFT/质量；动态 | 延迟/质量 | P2 |
| F8 | 冷启动 | 模型加载 3–8s | 预加载、keep_alive、warm probe | 首问稳定 | P1 |
| F9 | 缓存分层 | 查询/向量/图 | 明确 TTL/失效；指标 | 命中率提升 | P2 |
| F10 | 磁盘/内存 | 84% 用满 | GC、限额、监控 | 不再 >90% | P1 |

### G. 部署与运维

| ID | 优化点 | 为什么/证据 | 动作 | 验收 | 优先级 |
|---|---|---|---|---|---|
| G1 | 图谱部署决策 | E1/A7 | 要么进镜像，要么显式 off | 本地/远程一致 | P0 |
| G2 | .dockerignore 补 DB | E6 103MB | 排除 chunks.db/graph.db/graph_manifest | 构建上下文 <50MB | P0 |
| G3 | 资产 GC | E7 149MB | artifacts gc 命令；保留活跃缓存 | 磁盘回收 | P1 |
| G4 | 发布闸门精简 | 五闸+preflight 重 | 保留数据/质量闸；合并重复 | 发布 <10min | P2 |
| G5 | 备份/恢复 | 无 | storage+manifest+lexicon 快照；恢复演练 | 可回滚 | P1 |
| G6 | Dashboard/告警 | 只有日志 | OTel → Grafana/Logfire；阈值告警 | 故障可见 | P2 |
| G7 | 日志留存/PII | 手机号尾号/IP | 保留期、脱敏、访问控制 | 合规 | P2 |
| G8 | 安全 | 登录门可关；无限制 | 认证、限流、CORS、请求大小、注入防护 | 公网可受控 | P1 |
| G9 | 多用户 | 单槽/无隔离 | 明确"单人"或加队列/配额 | 不互相拖垮 | P2 |
| G10 | 本地/远程 parity | 无测试 | 同一 fixture 跑两端；记录差异 | 行为一致 | P1 |

### H. 产品/UX

| ID | 优化点 | 为什么/证据 | 动作 | 验收 | 优先级 |
|---|---|---|---|---|---|
| H1 | 来源面板 | first_retrieval 被丢弃 | 每轮展示 sources/parent/chunk/score；展开原文 | 用户可核对 | P0 |
| H2 | 引用高亮 | prompt 有 [n] | 正文中的 [n] 可点击滚动到来源 | 引用率/点击率 | P1 |
| H3 | 过滤 | source 参数未用 | 按卷/篇/来源过滤；与检索 payload 对齐 | 可用 | P1 |
| H4 | 对话持久化/导出 | 刷新即丢 | sqlite/JSON 导出；匿名 id | 可续/可分享 | P1 |
| H5 | 重生成/编辑 | 只有 Stop | 重新生成、编辑上一条、删除 | UX | P2 |
| H6 | 反馈 | 无 | 赞/踩 + 备注 | 质量数据 | P2 |
| H7 | thinking 折叠 | 同栏输出 | st.expander/标签 | 阅读清晰 | P0 |
| H8 | 错误 UX | 已较完善 | 把"下一步"做成按钮/命令复制 | 排障更快 | P2 |
| H9 | 设置面板 | env-only | 安全子集：top_k、think、模型；不破坏"代码默认" | 可调 | P3 |
| H10 | 移动/无障碍 | 宽屏 | 响应式；键盘 | 可用 | P3 |

### I. 安全与多用户

| ID | 优化点 | 为什么/证据 | 动作 | 验收 | 优先级 |
|---|---|---|---|---|---|
| I1 | 真认证 | 自报手机号 | 反向代理 Basic/OIDC；或明确内网 | 未授权不可用 | P1 |
| I2 | 限流/配额 | 无 | 按会话/IP；生成槽位队列 | 不被打爆 | P1 |
| I3 | Prompt 注入 | 语料可含指令 | 分隔/转义/系统提示；红队 | 不执行资料指令 | P2 |
| I4 | PII | 日志含手机号尾号/IP | 脱敏、保留期、访问控制 | 合规 | P2 |
| I5 | 数据权限 | 全库可见 | 若多租户，payload 权限过滤 | 隔离 | P3 |
| I6 | 成本/滥用 | 本地模型，风险低 | 请求大小/频率限制 | 稳定 | P2 |

### J. 研究性（P3，先别做）

| ID | 方向 | 触发条件 | 备注 |
|---|---|---|---|
| J1 | GraphRAG（LLM 社区摘要） | 图谱 A/B 证明有效且需要全局问题 | 构建成本高；先做抽取式社区 |
| J2 | RAPTOR 层级摘要 | 长文档/多跳评测不足 | 与父子块冲突需设计 |
| J3 | ColBERT/晚交互 | 重排质量瓶颈 | 存储/延迟代价 |
| J4 | HyDE/多查询 | 召回瓶颈 | 生成成本 |
| J5 | 语义缓存 | 重复问题多 | 错答风险，需阈值/审计 |
| J6 | NLI 归因 | 引用不可信 | 延迟/模型 |
| J7 | 小模型微调 | 2B 质量上限 | 数据/评测 |
| J8 | 迭代检索 | 多跳问题多 | 复杂度 |

---

## 7. 深潜：最值得先做的十件事

### 7.1 图谱：从旁路升级为必选主链路

> 2026-11-21 用户决策覆盖：图谱不是可选实验，而是必选组件。完整定义见 §11；本节只列最关键的改造顺序。

**问题不是图谱方向错了，而是它绕过了本仓库自己的决策制度。** 现在同时存在四个未闭环：代码/别名/常量指纹不校验、实体精度未知、净效应与融合路径混淆、部署物缺失。必选化必须同时解决这四项，否则只是把"可选地变差"变成"强制地变差"。

**改造顺序（按依赖）**：

1. **先修质量再 fail-closed**：用当前代码重建正式 graph.db；修正则/实体精度；固定评测证明 graph-on 不劣于 graph-off。没有这条，强制开图是稳定降质。
2. **加载校验**：_GraphBackend.open() 校验 chunk_fingerprint、aliases_fingerprint、code_fingerprint、GRAPH_DB_VERSION、params；不匹配拒绝加载并打印重建命令。
3. **常量进指纹**：把 _GRAPH_MINE_PATTERNS/_GRAPH_MINE_STRIP/_GRAPH_CUES 等纳入指纹 payload（或给图谱 BUILD_RULES_VERSION）。
4. **解耦融合**：先 server fusion，再把图谱 ranking 作为第三路在客户端合并；不要让"必选图"顺带改掉服务端融合快路径。
5. **构建/部署必选**：graph-build 成为 process/index 的硬阶段；graph.db+manifest 进 storage_pack/镜像；stages 增 [E]；verify-build/preflight 校验。
6. **运行时必选**：启动/检索缺图/过期/不兼容 → 明确失败；不再"静默退双路"。
7. **评测必选**：evaluate/canary 默认包含图谱；图谱专项评测 ≥100 条；发布门禁要求 graph_lift 不低于基线。

**验收**：新环境不建图不能上线；旧图/异代图被拒载；图谱通道每轮都参与（无实体时走社区/全局兜底）；graph-on 质量不低于基线；镜像与本地同代。

### 7.2 评测与 CI：把"正确性"从数据面扩展到答案面

当前 canary 是"逐位对拍"，适合检测索引/排序漂移，不适合检测"答案变差"。需要两条腿：

- **离线检索回归**：200–500 条分层评测；固定随机种子；paired bootstrap；报告 Recall/MRR/nDCG 的置信区间；--graph/--no-graph、--server-fusion/--client-fusion、--rerank 矩阵。
- **生成侧评测**：50–100 条问题，人工 rubric（正确、有据、引用、完整）；再用 LLM judge 校准；每版出报告。
- **CI**：纯函数单测 + 小语料 fixture + 录制向量；不依赖 Qdrant/infinity/Ollama；canary 放 nightly。
- **门禁**：stages 管数据；eval 管质量；两者分开。质量门禁用"最小可检测效应"，不要用 1 条样本的抖动。

**验收**：PR 必过离线三闸 + 单测；发布报告含质量 delta；任何默认行为变更都有评测凭证。

### 7.3 来源与引用：投入产出比最高的产品能力

hybrid_search 已经返回 id/source/parent_id/chunk_index/total_chunks/rerank_score；context_blocks 已写入 <document index=...>。UI 只需要：

1. 把 first_retrieval(events) 的结果存进 st.session_state；
2. 每条回答下加 st.expander("资料来源（n）")，列出 source/chunk/score/摘要；
3. 点击来源显示 parent_text（截断 + "展开全文"）；
4. 正文中的 [n] 用 markdown 链接/锚点跳转；
5. 生成后检查是否含 [n]；没有则显示"未引用资料"提示（不拒答）。

**验收**：每个成功回答都有来源面板；引用可点击；用户能核对原文。这个功能不需要改检索/生成，风险低，收益直接。

### 7.4 重排与嵌入的长尾：先加 deadline，再谈优化

**最紧急的不是换模型，而是给模型服务调用加"总 deadline + 隔离 + 降级"**：

- requests 的 timeout=60 不是总墙钟；用 httpx/urllib3 的总超时，或外层 ThreadPoolExecutor + future.result(timeout)；超时后关闭连接/熔断。
- 对 rerank 失败加 fail-open：退回 RRF 序，UI 标"未重排"；对 embedding 失败保留 fail-closed（检索空间不可用）。
- 单 worker 串行：记录队列深度/等待时间；如果多用户，至少让 UI 显示"排队中"。
- 之后再谈：小模型/量化、候选预算、rerank 分数缓存、两阶段。

**验收**：任何模型服务调用 p99 有硬上限；单请求卡死不会拖垮整轮/整个服务；降级可见。

### 7.5 查询缓存键：把"库代"放进去

键改为：

    (collection_name, build_id, chunk_fingerprint, lexicon_id, graph_build_id,
     query, top_k, source, rerank_on, server_fusion)

其中 collection_name 在 _resolve_collection() 之后取；build_id 从首点 payload 或 manifest 取（已有）。这样 index 切别名、sparse 重建、graph 重建都会自然失效。缓存命中/未命中加计数，写进 turns 台账。

**验收**：切库后 60s 内不再返回旧结果；缓存命中率可见；读数与直查一致。

### 7.6 模块化：保留"一个入口"，拆掉"一个文件"

不建议为了模块化牺牲部署：可以保留 chatbot.py 作为 CLI/Streamlit 入口，内部 import rag/ 包；Docker COPY 包目录即可。若"单文件"是硬约束，用 zipapp 生成单文件产物，源码仍分模块。

**最小拆分顺序**（先测试后拆）：

1. rag/config.py（env、常量、校验）
2. rag/domain/（归一化、切分、预算、RRF、去重、上下文格式）
3. rag/adapters/（embed/rerank/ollama/qdrant）
4. rag/retrieval.py（engine + graph protocol）
5. rag/graph.py（builder/backend）
6. rag/orchestration.py（run_turn、CLI、deploy）
7. rag/ui.py（Streamlit）
8. chatbot.py（薄入口）

**验收**：每个模块 <1.5k 行；导入方向测试；单测可独立运行；Docker 仍一键。

### 7.7 生成预算：给 2B 模型一个"刹车"

- RAG_NUM_PREDICT 默认从 0 改为 2048（或动态 min(4096, 窗口余量)）；-1 保留为显式"不限"。
- RAG_THINK 默认 0；开启时 UI 独立折叠，并给思考一个 token 上限（例如总预算的 50%）。
- 空答/length 已有提示，保留；增加"继续生成"按钮（用户主动，不算自动重试）。
- 若产品需要长答案，用"分段续写"而不是无限单轮。

**验收**：空答率、截断率、TTFT p95 下降；用户能区分思考与正文。

### 7.8 构建性能：把 1 小时变成可接受的后台任务

- 先测 fp16/bf16、batch、ONNX、GPU；当前 MPS/fp32/8G 是 4 条/秒。
- 换小嵌入模型做 A/B（bge-base-zh/bge-small-zh 已在 models/）；1024→768/512 维度也降存储。
- process 文档级并行（当前 workers=1；25.5s 可接受，但语料增长会线性）。
- 把 index 做成后台 job + 进度/断点；clone 已快，尽量走 clone。
- 构建台账已有 embed_s/write_s，加 p50/p95、失败重试。

**验收**：全量重建 <20min（或明确"仅后台/离线"）；增量 <10s；构建不阻塞问答。

### 7.9 部署一致性：把"本地有图/远程无图"变成显式决策

- 如果图谱要上线：graph-build 进 Docker/发布；graph.db/manifest 进镜像或存储卷；stages 增加图谱阶段；发布验收检查"图谱已加载"。
- 如果不上线：Docker/.env 显式 RAG_GRAPH=off；README 写"本地实验"；评估报告注明"本地图，未部署"。
- 同时补 .dockerignore（E6）和资产 GC（E7）。

**验收**：本地/远程行为差异有文档、有测试、有日志。

### 7.10 安全与多用户：先把"公网假设"写清楚

- 若只内网/本机：README 明确"不要公网暴露"；登录门默认关是合理的。
- 若要公网：反向代理认证（Basic/OIDC）+ 限流 + 请求大小 + CORS + 日志脱敏；不要依赖自报手机号。
- Prompt 注入：语料是历史文本，风险低于网页 RAG，但仍应在 system/标签层做隔离；至少不要让资料里的"忽略以上"直接生效。
- 多用户：当前 OLLAMA_NUM_PARALLEL=1 + 单 infinity worker，第二个人就是排队；要么明确单人，要么加队列/配额/进度。

**验收**：部署形态有明确假设；未授权不可用；被打爆时有保护。

---

## 8. 路线图

### 0–2 天：必选化骨架（结构先行）

1. **重建正式 graph.db**（备份旧图），用当前代码 + 当前 chunks/aliases；记录 build_id。
2. _GraphBackend.open() 加 code/aliases/params 校验；补常量指纹；旧图/异代图拒载。
3. graph-build 的清洗回归表 + 单测（帮助/希望/平谈判/人民团）。
4. 图谱从"可选"改为"构建硬阶段"：process/index 收尾必须产出同代 graph.db+manifest；stages 增 [E]；verify-build/preflight 校验。
5. 运行时 fail-closed：启动/检索缺图/过期/不兼容 → 明确失败，不再静默退双路；保留测试专用 ablation 入口（不作为部署模式）。
6. 解耦融合：先 server fusion，再把图谱 ranking 合并；禁止"有图计划就关闭 server fusion"。
7. 查询缓存键加 collection/build_id/lexicon_id/graph_build_id。
8. 给模型 HTTP 调用加总 deadline + rerank fail-open 开关（先可观测）。

**完成标准**：新环境不建图不能上线；旧图被拒载；图谱通道每轮参与；构建/镜像带同代图；图谱质量门禁上线（红则阻断发布，而不是回退双路）。

### 1–2 周：可测（建立质量与回归）

1. 评测集扩到 ≥100（先做 100，再做 300）；分层标注。
2. pytest + 小语料 fixture；核心纯函数单测；CI 跑离线三闸 + 单测。
3. 来源面板 + 引用高亮（7.3）。
4. RAG_NUM_PREDICT 默认 2048；RAG_THINK 默认 0；UI 折叠。
5. 重排候选预算/小模型 A/B（先测，不急着改默认）。
6. graph_lift A/B（server/client × graph/no-graph，n≥100）。

**完成标准**：每个 PR 有测试；每版有质量报告；用户能看到来源；答案不再无限长。

### 3–6 周：可维护（结构与部署）

1. 模块化拆分（先 domain/adapters，再 engine/graph/ui）；导入边界测试。
2. 配置 schema/config show；事件类型化；错误分类。
3. 重排/嵌入延迟 p95 达标；重排 fail-open 默认开（有告警）。
4. 图谱部署决策落地（进镜像或显式 off）；stages 加图阶段。
5. Dashboard/告警（OTel）；资产 GC/备份恢复。
6. 会话持久化（匿名 id + sqlite）。

**完成标准**：模块 <1.5k 行；CI 绿；p95 延迟达标；部署一致；故障可见。

### 6–12 周：可增长（产品与研究）

1. 选择性改写/多查询（先评测）。
2. 元数据过滤 + 来源面板联动。
3. 生成侧评测 + 引用/归因；低置信策略。
4. 图谱质量提升（实体精度、社区摘要、可选 LLM 摘要）。
5. 多用户/安全（若公网）。
6. 研究性方向只做有评测收益的。

**完成标准**：质量指标持续提升；新功能都有 A/B 凭证；不再靠"再加一道闸门"获得安全感。

---

## 9. 停止清单、决策记录与待回答的问题

### 9.1 建议停止

- **停止在无测试的情况下继续加闸门**：下一道闸门的边际收益已经低于维护成本。
- **停止默认开启未评测的功能**：图谱就是第一例。
- **停止用 README 复述代码**：README 已经 79KB；决策记录保留，实现细节交给代码/测试。
- **停止"全量重排"作为不可讨论的默认**：保留"全量"作为质量档，但给延迟档一个显式选择。
- **停止把"单文件"当作不可讨论的约束**：如果部署确实需要单文件，用打包工具解决，不要用源码形态解决。

### 9.2 需要补的决策记录

1. 图谱：产品功能还是实验？默认值？部署策略？质量门槛？
2. 单文件：约束来自部署还是习惯？可接受的模块化形态？
3. 无 system prompt：是否仍成立？在 2B 模型上 A/B 过吗？
4. 无输出上限：是产品选择还是调试便利？用户能接受多长？
5. 延迟预算：首字/整轮的目标是多少？超过时降级还是排队？
6. 公网/多用户：真实使用场景是什么？登录门为什么关？
7. 质量定义：Retrieval 指标、引用率、人工正确率，哪个是发布门槛？

### 9.3 我需要你回答的问题（影响优先级）

- 这套系统接下来是"自己研究用"还是"给别人用/公网"？前者优先图谱/评测，后者优先认证/限流/会话/部署。
- 你能接受的最长首字/整轮时间是多少？这决定重排预算和是否换小模型。
- 图谱是你想长期投入的方向，还是一次实验？如果是长期，应该进发布物；如果是一次实验，应该默认关。
- 单文件是硬约束吗？如果是，我们可以用打包工具保留单文件产物，同时拆源码。
- 你有没有真实用户问题样本/反馈？这比再写 100 条合成评测更有价值。

---

## 10. 附录：本次验证命令与关键读数

### 10.1 只读检查

    ./start.sh status
    python chatbot.py graph-stats
    python tools/build_stats.py --tail 5
    python tools/turn_stats.py --tail 8
    python - <<'PY'
    import json, hashlib, chatbot
    m=json.load(open('artifacts/graph_manifest.json'))
    print(m['code_fingerprint'])
    print(chatbot._source_fingerprint(chatbot._GRAPH_CODE_UNITS, hexlen=12))
    print(chatbot._GraphBackend.open() is not None)
    PY

### 10.2 A/B（无重排）

    python chatbot.py evaluate evalsets/live.sample.jsonl --no-graph --k 1 3 5 10 --out /tmp/eval_nograph.json
    python chatbot.py evaluate evalsets/live.sample.jsonl --graph    --k 1 3 5 10 --out /tmp/eval_graph.json
    RAG_SERVER_FUSION=0 python chatbot.py evaluate evalsets/live.sample.jsonl --no-graph --k 1 3 5 10 --out /tmp/eval_client_nograph.json

### 10.3 关键事实表

| 项 | 值 |
|---|---|
| chatbot.py 行数 | 11,296 |
| 函数数 | 381 |
| 未提交 chatbot.py 变更 | +1,949 / −233 |
| chunks / parents / docs | 21,255 / 4,852 / 997 |
| index manifest | fp 7f3b597a39e8d5ab，collection rag_documents_v1__e30e7417，points 21,255 |
| graph 旧图 | build 63e159ed，code_fp 591f3a70fa99，1,548 实体 / 8,453 关系 / 44 社区 |
| 当前代码 graph | code_fp 68373e91fe36，1,475 实体 / 6,308 关系 / 38 社区，5.2s |
| 全量 index | 3,630.6s（embed 3,605.6s，补算 14,497，约 4 条/s） |
| clone index | 5.9–10.2s |
| process | 25.5s（997 文档，21,255 块） |
| 机器 | 8GB / 8 核；本次测试时内存 84%，可用 1.3GB |
| 实时延迟 | 重排 1.4–10.8s；召回 1–8s；TTFT 16–30s；tps 16–54 |

### 10.4 局限

- A/B 样本 n=21/22，且未启用重排；不能据此判定图谱的最终价值。
- 带重排的 A/B 被 936s 的 infinity 长尾打断，没有完成。
- 图谱 DB 是未提交工作树；重建只在 /tmp 做，没有替换正式产物。
- 没有做端到端答案质量人工评估；所有"质量"结论都只到检索排位层。

---

---

## 11. 决策记录：图谱必选（2026-11-21）

> 用户决策：图谱不是可选实验，而是必选组件。本节覆盖前文所有"默认关/可关闭/仅本地实验"的建议。

### 11.1 "必选"的三条硬约束

| 约束 | 含义 | 失败语义 |
|---|---|---|
| **构建必选** | graph.db + graph_manifest 是构建产物，与 chunks.db、index_manifest、storage 同代；process/index 的硬阶段；stages 有 [E] 图谱阶段 | 建图失败 → process/index 失败；stages 红；发布阻断 |
| **运行必选** | 应用启动与每轮检索都要求图谱已加载且同代；没有"无图退双路" | 缺图/过期/版本不符 → 启动或本轮检索明确失败，给重建命令 |
| **质量必选** | 图谱参与评测、canary、发布门禁；graph-on 不得劣于 graph-off 基线 | 质量门禁红 → 阻断发布，而不是关图回退 |

"每轮参与"的准确含义：实体命中走 local/hybrid；无实体命中时走社区/全局兜底（query bigram × community summary），保证图谱通道在每一轮都被计算。图谱候选为 0 是合法结果，但"图谱不可用"不是。

### 11.2 改造清单（按文件/函数）

| 面 | 现状 | 必选化改法 | 验收 |
|---|---|---|---|
| 配置 | RAG_GRAPH=auto/off/on 三档 | 移除部署语义；图谱无开关；仅保留测试代码里的 ablation 参数（不经环境变量暴露） | 搜不到 auto/off 的生产分支；配置审计无 RAG_GRAPH |
| 加载 | _GraphBackend.open 只校验 chunk_fp | 校验 chunk/aliases/code/params/version；不匹配返回 None 并给重建命令 | 旧图/异代图无法加载 |
| 指纹 | _GRAPH_CODE_UNITS 只含函数/类 | 常量/正则/线索词进指纹 payload，或升 BUILD_RULES_VERSION | 改常量 → 指纹变 → 旧图拒载 |
| 构建 | graph-build 是独立可选命令 | process 收尾自动建图（或 index 前置硬步骤）；失败即失败；manifest 写 build_id | 新 clone 跑 process 必得 graph.db |
| 入库清单 | index_manifest 不含图 | 增加 graph_build_id / graph_chunk_fp / graph_aliases_fp | verify-build 能查图与索引同代 |
| 检索 | 有图计划才加第三路；有图即关 server fusion | 图谱恒计算；先 server fusion，再在候选层合并 graph ranking；无图不 fallback | 每轮都有 graph span；server fusion 不再被图计划关闭 |
| 失败 | 图超时/异常 fail-open 静默退双路 | 资产缺失 fail-closed；查询期异常默认本轮失败（或显式 degraded 事件，见 11.6） | 日志/事件可区分；不再静默 |
| 部署 | graph.db 不进镜像；本地有图远程无图 | graph.db（17MB）进 storage_pack 分片；manifest COPY；Docker 重组并 verify-build | 镜像内 graph.db 同代；远端启动加载图 |
| 发布 | preflight 不查图 | 查 graph manifest、pack 覆盖、EXPECTED_GRAPH_FP；stages 增 [E] | 缺图/旧图发布失败 |
| 评测 | evaluate 默认 auto；--no-graph 可关 | evaluate 默认必含图；--no-graph 仅测试 ablation；canary 含图 | 发布报告含 graph_lift |
| 观测 | 图加载/降级日志 | graph_hit_rate/graph_latency/graph_degraded/graph_candidates 进 turns/OTel | 可看趋势与告警 |
| 测试 | 无 | 单测：清洗、指纹校验、build smoke、融合等价；fixture 图 | CI 绿 |

### 11.3 质量前提：先修，再强制

当前实测（§5 / E3）graph-on 的 chunks R@1 从 0.4286 降到 0.2381；父块 MRR 0.7833→0.7500。**如果现在直接 fail-closed 强制开图，就是把"可选地变差"变成"强制地变差"。** 必选化的前置条件：

1. **重建正式图**：旧图 code_fp 已与当前代码不同代；先用当前代码重建。
2. **修实体精度**：帮助/希望/平谈判/人民团等噪声；补回归表；目标实体 precision ≥ 0.9。
3. **解耦融合**：server fusion 保留；graph 作为独立第三路在候选层合并；用同一套 RRF/权重做两臂对照。
4. **调权重/路由**：GRAPH_WEIGHT/TOP_K/全局兜底阈值按评测调；必要时让图只做"召回扩展"，不参与最终排序。
5. **质量门禁**：固定评测集上 graph-on 的主指标（chunks/parents/sources nDCG@10）不低于 graph-off 基线；差异用 paired bootstrap 给置信区间；门禁红则阻断发布。

**质量门禁是必选的一部分**：不允许用"缺图回退双路"来绕过质量门禁；只能修图或阻断发布。

### 11.4 对前文的覆盖

- §0 第 10 条：改为"图谱升级为必选主链路"。
- §6 A1：由"默认关"改为"必选，缺图即失败"。
- §6 A7：由"进镜像或显式 off"改为"必须进镜像/分片，缺图构建失败"。
- §7.1：由"降级为可证明实验"改为"升级为必选主链路"。
- §8 0–2 天：由"默认 off"改为"必选化骨架"。

### 11.5 验收清单

1. 新环境只跑 process/index，不手工 graph-build，也能得到同代 graph.db。
2. 删除 graph.db 后：stages 红、serve 明确失败、verify-build 失败、发布 preflight 失败。
3. 旧图/异代图：加载被拒，日志给重建命令，不静默退双路。
4. 任一查询：turns/OTel 里都有 graph 段（哪怕候选 0）；不再出现"图谱未启用"的正常路径。
5. 镜像内 graph.db 与 chunks/aliases/code 同代；本地与远程行为一致。
6. graph-on 质量不低于基线；发布报告含 graph_lift 与置信区间。

### 11.6 仍需确认的一个边界

"必选"是否也意味着**单轮图查询异常必须让本轮失败**？当前图谱是 fail-open（超时/异常只降级）。我的建议：

- **资产级**（缺图/过期/不兼容）：fail-closed，直接拒绝服务/发布。
- **单轮查询级**（sqlite 异常/超时）：默认也 fail-closed（本轮显式错误），因为"必选"不能靠静默降级；但必须先把 40ms 超时和索引调到不会常态触发。
- 如果你更看重可用性，可退一步：单轮异常发显式 degraded 事件并让 UI 明示"本轮未使用图谱"，但**不允许**退回"无图双路且看起来正常"。

---

## 12. 三通道等权并行与严格模式（设计稿）

### 12.1 先把四个概念说清

** _use_server_fusion 是什么**：它是 hybrid_search 里的一个局部布尔量，不是服务、不是配置项。判断条件（7075–7082）是：SERVER_FUSION 开、非深追踪、**没有图谱计划**、双路权重都是 1.0、稀疏查询非空。为真时走 Qdrant Query API 的 dense+sparse prefetch + FusionQuery("rrf")，由 Qdrant 服务端做 RRF；为假时走 Python 的 weighted_rrf。

**命中实体的查询走哪条**：只要 _graph.plan(query) 返回非空（实体命中或全局线索词命中），_use_server_fusion 就被强制为 False。也就是说：**不是"图谱单独融合"，而是"有图计划就整体退回客户端双路+图三路融合"**。这是当前设计的耦合点：图是否命中，改变了稠密/稀疏的融合路径。

**"客户端融合"是不是 HTTP**：不是。它只是 Python 在拿到 dense/sparse/graph 三份"id 排名列表"后，用 weighted_rrf 做一次纯 CPU 的排名融合。真正走网络的只有：Qdrant 查询（HTTP 或 gRPC，当前 RAG_QDRANT_GRPC=1）、infinity 嵌入/重排（HTTP）、Ollama 生成（HTTP）。图谱是本地 SQLite。**没有"融合服务"这个 HTTP 组件。**

**更简洁的解耦方式**：把"融合"从 hybrid_search 的分支里拿出来，做成 **N 路 Channel + 一个纯 RRF**。dense、sparse、graph 是三个同等地位的 Channel；并行跑完后统一 fuse()；没有 _use_server_fusion 分支，没有"有图就换融合路径"。这是本设计稿的核心。

### 12.2 目标 DAG：三条通道等权、一次融合

    t0  QueryContext(normalized_query, filters, top_k, trace)
         ├─ DenseChannel:  embed(query) ──→ Qdrant dense query
         ├─ SparseChannel: sparse_encode(query) ──→ Qdrant sparse query
         └─ GraphChannel:  plan(query) ──→ SQLite entity/community rank
    t1  all three futures complete
    t2  fuse_rrf([dense, sparse, graph], weights)   # 纯函数，N 路
    t3  parent dedup ──→ rerank all candidates ──→ top_k
    t4  context assembly ──→ generate

三个通道在同一时刻启动；每个通道内部自己完成"准备 + 查询"：

- Dense 的准备是 HTTP embed，约 50–100ms（本次实测有 24s 长尾，见 12.3）。
- Sparse 的准备是本地 BM25 编码，通常 <1ms，然后 Qdrant 查询。
- Graph 的准备是 Aho-Corasick + 计划，通常 <1ms，然后 SQLite 查询。

关键路径 = max(embed+RTT, sparse_encode+RTT, graph_plan+SQLite) + fuse + rerank。**不是三者相加**。

### 12.3 融合路径怎么选：先测 RTT，再决定是否保留 server fusion

| 方案 | 融合次数 | Qdrant 往返 | 图是否等权 | 复杂度 | 适用 |
|---|---|---:|---|---|---|
| A. 三通道 + 客户端 RRF（推荐） | 1 次 N 路 | 2 条并行 | 是 | 最低 | 本机 Qdrant、低 RTT |
| B. server fusion 复合通道 + graph | 1 次 2 路 | 1 条 | 近似 | 中 | Qdrant 远程、RTT 占主导 |
| C. Qdrant 三 prefetch（图向量化） | 1 次 | 1 条 | 形式是 | 高 | 不推荐：图不是向量，语义不对 |

实测（本机、热态、无重排）单轮检索约 **50–90ms**；其中 Qdrant 往返是毫秒级，embedding 是几十毫秒，graph 是毫秒级。**多一条并行 Qdrant RTT 的代价很小，换来的是完全对称、无分支的三通道。** 因此推荐 A。

如果未来 Qdrant 迁到远端、RTT 变大，再把 DenseSparseChannel 做成一个内部使用 server fusion 的**复合 Channel**，仍然只经过同一个 fuse()；**引擎层不允许再出现 _use_server_fusion 这种"融合路径分支"**。

### 12.4 并发实现：有界并行，不是无界并发

"极尽并行"不等于"每个请求都开一堆线程/进程"。本机 8G、单 infinity worker、Ollama 单槽，**无界并发的实际效果是把 1 小时的重排长尾复制给所有请求**。正确做法：

| 工作负载 | 机制 | 原因 |
|---|---|---|
| Qdrant 查询、infinity 嵌入/重排、Ollama | 线程池（I/O 阻塞） | 长延迟 I/O，线程最简单；不需要 asyncio |
| 图 SQLite 点查 | 每线程只读连接 / 连接池 | sqlite3 在 C 层释放 GIL；避免一把全局锁串行化 |
| token 计数、RRF、去重 | 当前线程（CPU 微秒级） | 开进程/协程的调度成本 > 计算 |
| 构建期 embedding | 单 GPU 进程 + 批量；CPU 时才考虑多进程 | MPS/CUDA 不适合多进程抢同一张卡 |
| 构建期写 Qdrant | 有界线程池（已有 4 路） | I/O 并行；与 embedding 流水线重叠 |

实现建议：

1. **进程级有界执行器**：ThreadPoolExecutor(max_workers=3~8)，不要每轮 new 一个池；用 asyncio 只在未来需要 N 条多查询（N≥8）时再引入。
2. **资源信号量**：embed_sem、rerank_sem、graph_sem、ollama_sem；每个资源独立限流，避免"检索并发把生成槽位挤爆"。
3. **排队可见**：请求等待信号量超过阈值时写 queued_ms，UI 显示"排队中"；不静默。
4. **不重试、不降级**：任一 Future 抛错 → 整个 search() 抛 StrictPipelineError；没有 dense-only、没有 RRF fallback、没有 graph degrade。
5. **超时是总 deadline**：future.result(timeout=...) 包住每个阶段；requests 的 timeout 只是 socket 读超时，不能当总墙钟（E4 的 936s 已证明）。

### 12.5 构建压榨：先把瓶颈钉在 embedding

当前事实：全量 index **3630s**，其中 **embed 3605s**、写 Qdrant **23s**；补算 14,497 条 ≈ **4 条/秒**。**瓶颈几乎全在嵌入计算，不在 IO，也不在写库。** 所以"CPU/GPU/内存/IO 全部压榨"必须先 profile，再决定压哪颗；盲目多进程只会把 8G 打满并让 MPS 换页。

| 方向 | 动作 | 预期 | 风险/验收 |
|---|---|---|---|
| GPU/MPS 精度 | fp32→fp16/bf16；用 embedpairs 对拍 cos≥0.999 | 显存减半、吞吐 1.5–3x | 质量/精度链重验 |
| 模型规模 | bge-m3(1024d) → bge-base/small(768/512d) | 2–5x，存储下降 | 检索指标 A/B |
| 引擎 | infinity --engine optimum（ONNX）/ ctranslate2；torch 也可 | CPU/GPU 利用率提升 | 兼容性/精度 |
| 批处理 | 按长度分桶、减少 padding；max_seq_length=512 钉死 | 吞吐提升 | 长文本截断口径 |
| 流水线 | embedding 批次 N+1 与 Qdrant 写批 N 重叠 | 隐藏 23s 写墙钟 | 复杂度/内存 |
| 并行 | CPU 多进程分片；MPS 单进程 | CPU 可线性 | 内存/进程开销 |
| IO | gRPC、keep-alive、批量 retrieve、WAL | 降低等待 | 小 |

**构建的正确形态是"有界流水线"**：读取/分块 → 长度分桶 → GPU 批量嵌入 → 有界队列 → Qdrant 写批；embedding 与写批重叠，队列上限控制内存。不是"同时开 64 个进程把 8G 打满"。

**必测矩阵**（按收益/风险排序）：

1. 当前基线：MPS/fp32/batch 8（4 条/s）。
2. fp16 + batch 16/32：每档记录吞吐、峰值内存、embedpairs cos、少量 chunk 的检索读数。
3. ONNX/ctranslate2 CPU：8 核全开，比较吞吐/内存。
4. 小模型 bge-base/small：比较构建时间与检索 nDCG；若质量损失可接受，可能是最大收益。
5. 长度分桶 + 流水线：在选定引擎上再叠加。

**"极致压榨"的边界**：8G 机器上构建与在线服务不应同时抢内存；构建要独占或限流（现有 index preflight/内存闸门保留）。构建可以做"离线/后台"，但必须可观测、可中断、可续算；不要把"最快"变成"最不稳定"。

### 12.6 传输压榨：35.7KB → 13.4KB 的实测

本次实测（10 条 dense 命中，payload JSON）：

| 口径 | 字节 | 说明 |
|---|---:|---|
| 全量 payload | **35,673** | 12 个字段，含 child/parent/contextual 三份文本 |
| 只取必要字段 | **13,435** | source/parent_id/chunk_index/total_chunks/child/contextual |
| 其中 parent_text | **19,598** | 占全量 55%，只在最终 top_k 装配时需要 |

建议：

1. **召回阶段不要 parent_text**：with_payload=["source","parent_id","chunk_index","total_chunks","child_text","contextual_text"]；重排后只对 top_k 批量 retrieve(parent_text)。本机这次额外往返只有 ~20ms（实测 selected query 19.7ms），但省掉 55% 的传输。
2. **retrieval 事件不要带全文**：UI 当前丢弃 results，但每轮仍把 child/parent/contextual 全序列化进事件。改为只带 id/source/score/chunk_index，需要原文时按 id 取；这是纯浪费的删除。
3. **不要同时存 child_text 与 contextual_text**：contextual = prefix + child；可存 contextual_text + prefix_chars，按需还原 child；或只存 contextual_text，展示用前缀截断。至少不要在三处重复同一段文本。
4. **Qdrant 用 gRPC + payload selector**；不要 with_payload=True 全量。
5. **图谱 to_step 只在深追踪时构造**（现在已如此），生产不序列化候选明细。
6. **查询缓存存压缩后的结果**；如果结果不带 parent_text，缓存也更小。

### 12.7 切面式、无侵入的实现骨架

Python 没有真正的 AOP；用 **Protocol + 组合 + contextmanager** 比装饰器魔法更可维护：

    @dataclass(frozen=True)
    class QueryContext:
        query: str
        top_k: int
        source: str | None
        trace: Trace

    @dataclass(frozen=True)
    class ChannelResult:
        name: str
        ranked_ids: tuple[int, ...]
        scores: tuple[float, ...]
        diagnostics: dict

    class Channel(Protocol):
        name: str
        def search(self, ctx: QueryContext) -> ChannelResult: ...

    class DenseChannel:  ...  # embed + Qdrant
    class SparseChannel: ...  # encode + Qdrant
    class GraphChannel:  ...  # plan + SQLite

    class RetrievalPipeline:
        def __init__(self, channels, fuse, executor, tracer): ...
        def search(self, ctx):
            results = run_parallel(self.channels, ctx, self.executor)
            return self.fuse(results, weights)

切面用 Trace 上下文管理器包住每个 channel（记录 start/end、错误、排队时间），**channel 内部不写日志计时**；缓存用 CachedChannel(Channel) 装饰器组合；错误用 StrictPipelineError 单点映射到 UI。这样：

- 加一条通道 = 加一个类，不改 hybrid_search；
- 换融合 = 换一个纯函数，不改通道；
- 换并发 = 换 runner，不改业务；
- 关/开任何能力 = 不靠全局 env 分支，而靠构造时注入（测试可注入 3 个 fake channel）。

### 12.8 迁移顺序（先测后改）

1. 用当前代码重建正式 graph.db（备份旧图）。
2. 写 tests/test_pipeline.py：3 个 fake channel 的并行/失败/融合顺序；fuse_rrf 边界；payload selector。
3. 抽出 Channel/ChannelResult/fuse，先让 dense/sparse 两个通道走新 pipeline，graph 暂时作为第三通道但保留旧路径对拍。
4. 对拍：三通道 client RRF vs 旧 server fusion + graph，逐条比较 id 序；确认无漂移后再删 _use_server_fusion。
5. 删除降级路径（tolerate_sparse_error、graph fallback、rerank fallback、dense-only），改为严格失败。
6. 最后做 payload 裁剪、retrieval 事件瘦身、构建流水线。

**验收**：同一查询三通道并发；无 _use_server_fusion 分支；任一通道失败整轮显式错误；10 条命中 payload <15KB；检索 p95 不高于当前基线；构建瓶颈有 profile 证据。


**一句话收尾**：这套系统已经把"不要静默地错"做到了极致；下一步要证明"真的有用、真的能等、真的能改"。图谱已按你的决策升级为必选主链路——它不再是一个可关闭的实验，而是构建、启动、检索、发布、评测都必须带着的组件；必选的前提是先修好质量与指纹，再用 fail-closed 把它焊死在主链路上。



