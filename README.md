# RAG 垂直领域知识库问答（单文件版）

本仓库是一个**本机单用户**的 RAG 问答应用：对本地 `corpus/` 的 `*.txt` 做分块、建稠密 + BM25 稀疏索引，在线用双通道召回 → RRF → 重排 → 上下文预算装配，交给 Ollama 流式生成；前端是 Streamlit。

> 📁 **docs/ 目录已归档**：`docs/architecture/` 四篇架构文档（2026-11-04 定稿）整体移入
> `docs/archive/architecture-2026-11-04/`（原样冻结，不再更新——行号与多处机制已被
> 2026-11-10/11 的组件解耦取代）。现行架构真相 = 本 README（§5 一句话版 + §10 已了结项
> 带证据）+ 代码本身；见 [`docs/README.md`](docs/README.md) 的取舍说明。

代码与脚本按“一个应用 Python + 一个 shell + 一个 README”组织；ModelScope 部署只额外增加**一个 Dockerfile**（不使用 compose）：

| 文件 | 作用 |
|---|---|
| **chatbot.py** | 应用 Python 文件：CLI + Streamlit + 检索/生成业务逻辑（Graph 走 Kùzu 嵌入式库） |
| **start.sh** | 薄封装：supervisord 起停/状态/日志转发、`.env` 导出、`chatbot.py` 子命令透传（编排真相在 `supervisord.conf`） |
| **README.md** | 唯一 Markdown 文档 |
| **Dockerfile** | 单容器 ModelScope 镜像（Qdrant + Ollama + Streamlit；Graph 是 Kùzu 嵌入式库；本文件只打应用层，base 镜像构建期复用 `tools/fetch_models.sh`） |
| `.env` | 配置覆盖层（代码默认值为唯一权威） |
| `requirements.txt` | 运行时依赖（全量 `==` 锁定） |
| `corpus/` `models/` `ollama_models/` `artifacts/` `storage/` `lexicon/` | 语料 / 检索模型 / Ollama 模型 / 分块产物 / Qdrant 数据 / 词表 |
| `qdrant_config/` `.streamlit/` | 本地 Qdrant 与应用配置 |

> 支持两种运行方式：本机原生（`start.sh`）或单容器 Docker（`Dockerfile`）。完整版（含 tools/ 辅助脚本与旧部署文件）保留在 git tag `backup/pre-minimal-20261025`。
>
> **Graph 是必选第三路**（2026-11-22 决策）：图库改为 **Kùzu 嵌入式图数据库**（外部组件、单文件、Cypher），不再有自写 graph HTTP 服务；应用进程直接打开 `artifacts/graph.kuzu`。缺图/过期 = fail-closed，不再有“无图退双路”。

## 1. 环境准备

1. Python 3.10：
   ~~~bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ~~~
2. Ollama 已安装，并准备 `.env` 中 `MODEL` 对应的模型（例如 MiniCPM5-2B）：
   ~~~bash
   ollama list
   # 没有就按模型名拉取；模型文件也可用本地导入
   ~~~
3. Qdrant 可执行文件放到 `.bin/qdrant/qdrant`（或设置 `QDRANT_BIN`）：
   ~~~bash
   chmod +x .bin/qdrant/qdrant
   ~~~
4. 检索模型目录存在：默认 `./models/bge-m3`（嵌入）与 `./models/bge-reranker-v2-m3`（重排）。

## 2. 快速开始

~~~bash
# 1) 起 Qdrant + Ollama + 应用（只复用本脚本启动的进程；外部实例会报错）
./start.sh start

# 2) 首次或语料变化后：分块 + 建索引（需要 Qdrant 在跑）
./start.sh process
./start.sh index

# 3) 打开浏览器
open http://127.0.0.1:8501
~~~

应用启动时校验索引与分块指纹；不一致会拒绝检索并提示重跑命令，这是有意的 fail-closed。

> 复用判据在 `supervisord.conf`：qdrant/ollama 启动前先做端口预检——端口已被外部实例占用则打印“复用”后 exit 0（EXITED，不空拉）；端口空闲才 exec 真服务并由 `autorestart` 看护崩溃。probe 只等健康，不争所有权（旧 start.sh 的 pid 文件/命令行匹配已删）。复用外部实例后本 program 退出，外部实例消失需手动 `supervisorctl start qdrant|ollama`。

## 3. 常用命令

| 命令 | 作用 |
|---|---|
| `./start.sh start` | 后台起 supervisord（Qdrant/Ollama/probe/app/infinity 按 priority 拉起；外部实例复用） |
| `./start.sh stop` | `supervisorctl shutdown`：停编排及全部子进程（等待真正退出；外部复用实例不动） |
| `./start.sh restart` | 先停后起（等旧 supervisord 真正退出；改代码/改 `.env` 后用） |
| `./start.sh status` | `supervisorctl status`（RUNNING/EXITED/FATAL） |
| `./start.sh logs` | `tail -F` 程序输出（`artifacts/logs/supervisord.log`） |
| `./start.sh serve` | 只前台起 Streamlit（调试） |
| `./start.sh process` | 分块（等价 `python chatbot.py process`） |
| `./start.sh index` | 建索引（成功收尾写 `artifacts/index_manifest.json`） |
| `./start.sh verify-build` | 构建期防呆：校验 `artifacts/index_manifest.json` 的 `chunk_fingerprint` 与当前语料/切分配置现算指纹一致（不等退出非 0；Dockerfile 与发布脚本都调它） |
| `./start.sh sparse` | 只重建稀疏向量（换词表后） |
| `./start.sh graph-build` | 从 `chunks.db` 重建 `artifacts/graph.kuzu`（Graph 必选；stages 会查同代） |
| `./start.sh graph-stats` | Graph 只读统计（实体/关系/社区规模 + Top 实体/关系/社区榜） |
| `python chatbot.py graph-query "问题"` | Graph 单查询调试：打印命中的实体/关系/社区与候选 point_id（不连 Qdrant） |
| `./start.sh stages` | 四阶段新鲜度检查，给出最小重跑命令 |
| `./start.sh config-audit` | 配置审计（全离线）：.env 生效键 × 代码消费面 × README §4 三向对账；死键/退役键残留/文档幻影键任一出现即非零退出 |
| `./start.sh deps-check` | 依赖 pin 对账（全离线）：`requirements.txt` 每条 `==` 与环境实装逐条比对，漂移即非零退出；`--app-layer` 只查 Dockerfile 应用层 RUN pip 装的 pin（容器构建期自检） |
| `./start.sh lint` | lint 基线闸门（全离线）：`ruff check .` 按（文件, 规则码）计数与 `tools/ruff-baseline.json` 比——**新发现失败、减少放行**；基线再生 `python tools/lint_gate.py --regen` 须随 commit 说明 |
| `./start.sh check` | 发布前统一闸门（聚合）：config-audit → deps-check → lint → stages → canary 顺序执行、任一红即停；`--offline` 只跑离线三闸（服务未起时）。stages/canary 要连 Qdrant/嵌入服务，须服务在线；发布流程 = `check`（在线）→ `stop` → `bash tools/ms_release.sh`（preflight 另兜底跑离线三闸，§10.2-A11） |
| `./start.sh lexicon` | 词表自检 |
| `./start.sh compare-chunks A [B]` | 两份分块产物对比 |
| `./start.sh evaluate <评测集> [...]` | 离线检索评估（Recall@k / MRR@k / nDCG@k；不依赖 Ollama，只测检索链路）；`--compare-rewrite` 对同一集跑 raw/gold 改写对拍（评测集每行须带 `gold_rewrite`） |
| `python tools/turn_stats.py` | 单轮台账摘要（`--json` / `--tail N`；读 `.env` 的 `RAG_TURN_STATS_FILE`，排查性能时临时开 `RAG_TURN_STATS=1`） |
| `python tools/build_stats.py` | 构建台账摘要（读 `artifacts/builds.jsonl`：向量复用率/来源分布/嵌入与写批墙钟） |
| `python tools/canary_check.py` | 金丝雀逐位对拍：8 条查询 top-10 五元组与 `evalsets/canary.baseline.json`（随仓库跟踪）全等；基线在钉死服务状态（`RAG_QUERY_CACHE_TTL=0`（检索固定走客户端三路 RRF））下捕获，重捕须 `--capture --force`（源状态合法换代的显式声明，裸 `--capture` 拒绝） |
| `bash tools/pack_big_storage.sh` | 大文件分片打包（**发布周期必跑**）：storage/ >10MiB 大文件出树留盘、按 ≤9MiB 分片 + sha256 manifest 入 `storage_pack/`——魔搭「非 LFS 单文件 >10MiB 拒收」的携带机制（§7.2）；自带 round-trip 自测，preflight④d 校验 pack 与磁盘同代（忘跑被拦），preflight⑥ 另盯增量推送面 |

**⚠️ 2026-11-22 服务代码归零（现行口径，覆盖下述历史描述）**：`chatbot.py` 的 `all` / `run-infinity` /
`run-app` 已删除，`cmd_serve` 的门禁/端口探测、`_infinity_spec`、`_ensure_runtime_models`、
`_wait_http_ready`、`_qdrant_gate`、`_port_in_use`、`_streamlit_pids` 一并退场；本地与容器统一由
`supervisord.conf` 编排（容器 `ENTRYPOINT ["supervisord","-n","-c","/app/supervisord.conf"]`，本地
`./start.sh start` 只负责起 supervisord）。下列段落记录的是删除**之前**的编排与决策，保留作历史；现行
命令以 `start.sh` 与 `supervisord.conf` 为准。

**supervisord 单编排入口（2026-11-22 起是唯一编排面）**：`supervisord.conf` 托管五个 program ——
qdrant/ollama（priority 10；端口被外部实例占用时 bind 失败自退 = 复用语义，`supervisorctl status` 里
EXITED 即“复用外部实例”）、probe（priority 20；启动闸门：Qdrant/Ollama/模型/图就绪 + 分块指纹自检 +
infinity 就绪等待 + 常驻预热；确认指纹不一致即以非 0 退出并向 supervisord 发 SIGTERM 退役容器）、
infinity（priority 15，与 probe 的等待并行；argv 直书 conf：两对 `--model-id/--served-model-name`，与旧
`_infinity_spec` 逐字对齐）、app（priority 30，先等 probe 写 `/tmp/probe_ready` 再 `chatbot.py serve` →
exec streamlit）。所有 program 输出经 `/dev/fd/1` 进 supervisord 的 stdout（容器 = docker logs，本地 =
`artifacts/logs/supervisord.log`），`🔧 分块指纹` 与 `[probe] 启动探针通过` 由此可被 ms_release 轮询。
常用：`./start.sh start|stop|restart|status|logs`。

所有命令最终都落到 `chatbot.py` 的 CLI；`start.sh` 只做服务编排与命令透传。

构建台账默认开（`RAG_BUILD_STATS=0` 关）：process / index / sparse 每次成功收尾在
`artifacts/builds.jsonl` 追加一行结构化读数（复用率、向量来源 `clone|hybrid|http|empty`、
嵌入与写批墙钟、写批构造-往返分解），摘要工具 `python tools/build_stats.py`（`--json` / `--tail N`）。

## 4. 配置

配置规则：**代码默认值为准，`.env` 只做覆盖层**。缺行 = 用默认值；写了代码不读取的键 = 失效；非法值启动即报错。"写了没人读"由 `./start.sh config-audit` 静态抓取（死键 / 退役键残留 / 本表幻影键三向对账，非零退出）——改 `.env` 后跑一遍，别靠排障发现。

常用变量：

| 变量 | 说明 |
|---|---|
| `MODEL` / `OLLAMA_BASE_URL` | 生成模型与 Ollama 地址 |
| `RAG_NUM_PREDICT` | 输出上限（0=不限长）；上下文窗口**不再配置**：运行期读 Ollama `/api/show` 的模型原生窗口，再按整机内存档位钳制（≤9G→32768、≤18G→65536、更大→原生值），输入上界/历史预算随之派生 |
| `RAG_DATA_DIR` / `RAG_DOC_GLOB` | 语料目录与匹配模式（默认 `corpus/*.txt`） |
| `RAG_EMBED_BACKEND` / `RAG_RERANK_BACKEND` | `http`（现行：同一 infinity 实例双模型，GPU=auto）/ `torch`（进程内降档） |
| `RAG_EMBED_MODEL_PATH` / `RAG_RERANK_MODEL_PATH` | 本地检索模型目录 |
| `RAG_TOP_K` / `RAG_RECALL_LIMIT` | 最终返回条数（默认 10：融合→去重→全体重排后按分数取前 10）/ 每通道召回深度（默认 10，重排候选不截断） |
| `RAG_CHILD_MAX_TOKENS` / `RAG_PARENT_MAX_TOKENS` / `RAG_CHUNK_OVERLAP` / `RAG_PARENT_MIN_TOKENS` | 分块容量与重叠（默认 128/512/32/192）；四项与下面一行都进切分指纹——改任意一项须重跑 process + index |
| `RAG_CONTEXTUAL_PREFIX_CHARS` | Contextual A2（默认 120）：子块前拼同一父块内前文 N 字，只进稠密/稀疏/重排输入，不进生成上下文；0 = 关闭（§10.2-A17） |
| `RAG_VECTOR_CACHE` / `RAG_VECTOR_CACHE_FILE` | 构建期「内容哈希 → 稠密向量」缓存（默认开 / 默认 `artifacts/vector_cache.sqlite3`）：clone 闸门不过时按文本复用向量；损坏/只读/写失败自动降级全量 HTTP，永不挡构建（§10.2-A15） |
| `RAG_REWRITE` / `RAG_REWRITE_MAX_TURNS` / `RAG_REWRITE_MAX_TOKENS` | 多轮检索改写（默认 0）：RAG_REWRITE=1 且有历史时，生成模型先把本轮问与最近几轮合成一条独立完整查询再进召回（`rewrite_query`，失败退原词、失败永不阻断本轮）；进改写上下文的最大完整轮数 / 改写输出 token 上界 |
| `RAG_SERVER_FUSION` | 检索编排服务端融合（默认 1）：双路召回 + RRF 融合 + 随交 payload = Qdrant Query API 一次调用（§10.2-D1）；0 回落客户端融合；权重非默认/深追踪自动走旧路径 |
| `RAG_GRAPH_WEIGHT` / `RAG_GRAPH_TOP_K` / `RAG_GRAPH_MAX_ENTITIES` | 图谱第三路进 RRF 的权重（默认 0.45，低于双路 1.0，先"只补漏不抢戏"）/ 单查询最多返回的图候选数（默认 24）/ 单查询最多命中的实体数（默认 6，防长问句把图扩展打成全表扫） |
| `RAG_GRAPH_TIMEOUT_MS` / `RAG_GRAPH_BREAKER_FAILS` / `RAG_GRAPH_BREAKER_COOLDOWN_S` | 图通道软超时（默认 1000ms，超时按 fail-closed 处理）/ 连续失败 N 次熔断（默认 3）/ 熔断冷却秒数（默认 60） |
| `RAG_GRAPH_MAX_DF_RATIO` | 高频实体降权阈值（默认 0.35）：`df/N` 超过它的通用词（"共产党""中国"）权重压到 1/5，避免图通道被灌满 |
| `RAG_GRAPH_BUILD_MIN_PAIR` / `RAG_GRAPH_BUILD_MAX_COMMUNITIES` | 共现边入图门槛（默认 2：至少在 2 个父块一起出现才算关系）/ 社区摘要上限（默认 400） |
| `RAG_GRAPH_BUILD_MINE_MIN` / `RAG_GRAPH_BUILD_MINE_LIMIT` | 自动实体挖掘的最低词频（默认 4）与产出上限（默认 400）；0 = 只用手工词表 `lexicon/aliases.txt` |
| `RAG_QUERY_CACHE_TTL` / `RAG_QUERY_CACHE_MAX` | 查询级缓存（cachetools TTLCache，默认 60s / 64 条；§10.2-D2）：同查询查中即零 RTT 返回；0 = 关；索引重建后 TTL 窗口内旧命中最长存留 TTL 秒 |
| `RAG_OTLP_ENDPOINT` / `RAG_OTEL_SERVICE` / `RAG_OTLP_METRICS` / `RAG_OTLP_METRICS_ENDPOINT` | 单轮 trace + metrics 推送（OTel OTLP HTTP，未设 = 零成本 no-op，连包都不 import）：Logfire / OTel Collector / 任何 OTLP 后端通用；服务名（默认 `rag-chatbot`），与 turns 台账同口径（§10.2-D3/A16）。metrics 默认复用 traces 端点（路径末段 `traces`→`metrics`，query 保留），`RAG_OTLP_METRICS=0` 单独关；端点是显式覆盖（traces 未开也可只发 metrics） |
| `RAG_LOGIN_ENABLED` / `RAG_LOGIN_IDLE_TTL_S` | 登录门开关（本地手机号模式，无第三方 IdP）/ 闲置过期秒数（默认 3600，每次使用顺延） |
| `RAG_MEM_GUARD` / `RAG_MEM_KILL_PCT` | 内存熔断开关 / 触发水位（默认 95%：触线中止本轮，等同"停止生成"） |
| `RAG_QDRANT_WAIT` | 容器启动期等 Qdrant `/healthz` 的预算秒数（默认 300；新数据层首启 + 2vCPU 冷载入实测超过旧 120s） |
| `RAG_TURN_STATS` | 单轮台账（**常开**定档：每轮一行 ~200B，持续留证据；排查期可临时置 0 回默认） |
| `RAG_BUILD_STATS` / `RAG_BUILD_STATS_FILE` | 构建台账（默认开；每轮 process/index/sparse 成功收尾各一行）/ 落盘路径（默认 `artifacts/builds.jsonl`） |

## 5. 架构一句话版

应用单文件内按依赖方向分层，**业务代码不按 CPU/GPU 或后端分叉**；Graph 是 Kùzu 嵌入式图库：

~~~text
L1 配置/日志/硬件/RuntimeProfile
L2 纯函数：归一化、分块、token 预算、RRF、去重、上下文格式
L3 适配器：EmbeddingBackend / RerankBackend / OllamaChatBackend / GraphHttpBackend（Torch/HTTP 实现）
L4 RAGEngine：只依赖 L3 协议，构造注入
L5 编排：run_turn、CLI 命令
L6 Streamlit UI（唯一 import streamlit 的层）
~~~

在线链路：分块/词表指纹闸门 → （`RAG_REWRITE=1` 且有历史时：多轮指代改写 `rewrite_query`）→ 稠密 + 稀疏 + **Graph 第三路**（Kùzu 嵌入式图库，`artifacts/graph.kuzu`）→ 客户端 N 路 `weighted_rrf`（单一固定路径；服务端 FusionQuery 已从运行期退役）→ payload 随召回一并交付 → 父块去重 → 全候选重排 → token 硬上界装配 → Ollama 流式生成。Graph 是必选组件：服务不可用/图过期 = 本轮失败，不会静默退双路。失败不入历史，Stop 主动断开上游流（Ollama 随断连取消服务端生成，2026-11-10 实测）。同查询 TTL 缓存查中即回（`RAG_QUERY_CACHE_*`，读数与直查逐条相同）；每轮收尾在台账之外同步发 OTLP trace 树与 metrics（`RAG_OTLP_ENDPOINT` 未设则零成本跳过）。

## 6. 数据重建与指纹

~~~bash
./start.sh process   # 改语料/切分参数
./start.sh index     # 改模型/新增内容（内容哈希增量）
./start.sh sparse    # 改词表/BM25
./start.sh graph-build  # 分块/词表变化后重建 Graph（必选资产）
./start.sh stages    # 判断该跑哪个，退出码 0=全新鲜
~~~

产物由指纹绑定：切分指纹、词表指纹、稠密缓存键。**不要改名/加装饰器/改空白**到 `chatbot.py` 中 `_CHUNKING_CODE_UNITS`、`_embed_http_code_key`、`lexicon_fingerprint` 列出的函数——`inspect.getsource` 变化会触发全量重建。（`_embed_code_fingerprint` 已随 2026-11-17 死码复审退役：npz 缓存时代指纹机，稠密向量改存 Qdrant 本体后无缓存文件可作废；现役指纹单元即上三者。）

嵌入缓存的两条运行期约定（2026-10-29 起）：

- **落盘位宽与文件名标签同源**：`fp16` 计算路径（GPU half 权重）的缓存真的存 float16（磁盘减半），
  `fp32`（CPU）保持 float32；读侧统一升 float32，在线 upsert 与质量口径不变。文件名四段键
  （治路径/内容/代码/精度）不受影响，**已有缓存不失效**。
- **index 成功收尾自动 GC**：换嵌入模型或改嵌入代码后，旧的 `code_key`/模型指纹缓存文件不再被
  任何一次运行读取，index 会顺手删掉它们（`*.tmp.npz` 中断残留照旧在起手时清）。不再手工删旧 npz。

`artifacts/index_manifest.json` 是索引的**发布清单**：`index` 成功收尾（点数量不变量与别名切换都通过之后）写入 `chunk_fingerprint` / `lexicon_id` / 集合名 / 分块数 / 模型内容指纹 / Qdrant 服务端版本；`verify-build` 与发布脚本以它的 `chunk_fingerprint` 为**唯一 EXPECTED_FP 来源**。它与 `storage/`、`chunks.meta.json` 是同一次 index 的产物，必须一起入仓、一起进镜像——这是部署侧“数据落后于应用”事故的根治点（见 §7）。清单缺失/读不到 = 发布前置失败，不允许“没有清单就放行”。

### 6.1 图谱资产（`artifacts/graph.kuzu` + `graph_manifest.json`）

`graph-build` 以 `artifacts/chunks.db` 为唯一输入，产出 Kùzu 单文件图库与发布清单（实体数 / 关系数 / 社区数 / chunk 指纹 / 词表指纹 / 图代码指纹 / build id）。实体有三路来源，全部离线、确定性、可解释：

1. **人工词表** `lexicon/aliases.txt`（77 词面 → 35 规范名）——优先级最高，别名统一并到规范名。
2. **文档标题作品实体**——语料文件名里的作品/文章名直接入图。
3. **正则 + 频次自动挖掘**——只补人 / 组织 / 事件，采用三层过滤：正则只判"像不像"、频次判"是不是"（默认 ≥4 次）、清洗词表判"不是一个词"（黑名单 / 前缀剥离 / 首尾虚词量词能愿动词判死 / 组织词右邻截断判死），再把简称并回宿主实体（`少奇`→`刘少奇`）。挖掘结果随代码常量一起进指纹，改词表即换代。

社区是**确定性连通邻域切分 + 抽取式摘要**（不调 LLM）：同一批 chunks 必然得到同一批社区，便于对拍。图的**代码指纹**（`_graph_code_fp()`）除源码外还哈希全部纯数据 `_GRAPH_*` 常量的**值**——因为 `inspect.getsource` 看不见模块级词表，只哈希函数会让"改了词表但 build_id 不变"的旧图被误判同代。只读侧 `_GraphBackend.open()` 用 manifest 与 Kùzu meta 双读校验 version / chunk / aliases / code 四项指纹，任一不符即拒绝加载并提示重跑 `graph-build`。

## 7. ModelScope 部署：一个 Dockerfile

**⚠️ 2026-11-22 服务代码归零（现行口径，覆盖下述历史描述）**：`chatbot.py` 的 `all` / `run-infinity` /
`run-app` 已删除；容器 `ENTRYPOINT` 改为 `supervisord -n -c /app/supervisord.conf`，本地
`./start.sh start` 只起 supervisord（infinity 的 argv 直书 conf，与旧 `_infinity_spec` 逐字对齐）。
下列段落记录的是删除**之前**的编排与决策，保留作历史；现行命令以 `start.sh` 与 `supervisord.conf` 为准。

本地运行 = 源文件 + start.sh；ModelScope 运行 = **一个 Dockerfile + 一个容器**。容器内 qdrant / ollama /
probe / streamlit / infinity 五进程由 `supervisord.conf` 托管（见 §3 现行口径）。**http 后端多托一个
infinity**（2026-10-30 起 `.env=http/http`：应用层 pip 装 `infinity-emb[torch,server]==0.0.76` +
`psutil` + `optimum==1.22.0`（bettertransformer 默认开，缺 optimum → acceleration.py NameError rc=3 起
即崩）+ `click==8.1.8`（typer<0.13 的解析关）+ `torch==2.7.1` 锁本，并 COPY 补齐 bge-m3 缺失的
`1_Pooling/config.json` 池化元文件——缺它 ST 引擎把路径当 HF repo id 启即崩）。probe 负责启动期就绪
（Qdrant/Ollama/模型/图 + infinity 两段式探测：health → embeddings+rerank 真打一发 ≤
`RAG_INFINITY_WAIT`），失败即退役容器交平台重启；app/infinity 的运行期崩溃由 supervisord 按
`autorestart` 重拉。不依赖 compose。运行环境是 FC 实例**每 1800s 强杀重启**（2026-11-1 运行日志实证）：
boot 侧 infinity 跳过 warmup calibration（就绪探测真打一发即预热，冷加载实测 14-17s），Ollama 三驻留
旋钮（`KEEP_ALIVE=-1`/`NUM_PARALLEL=1`/`MAX_LOADED_MODELS=1`）+ **probe 的自醒驻留预热**
（`_warm_resident_model`：不依赖访客，/api/chat + num_ctx=model_context_window() 与回合链逐字同源自醒，
访客到达后参数一致不触发二次装载）——模型在周期内驻留正确 ctx，用户第一问零重载。

**镜像分两层（2026-10-31 定案，指纹事故的根治）**：base 只放“重且不常变”的二进制与模型（qdrant/ollama、python 依赖、双检索模型权重、生成模型 GGUF）；`.env`/`start.sh`/`chatbot.py`/`1_Pooling` 与**全部可变数据**（`storage/`、`corpus/`、`lexicon/`、`qdrant_config/`、`artifacts/index_manifest.json` 及同代的 `artifacts/chunks.meta.json`）在同一次发布的应用层里一起 COPY，仓库是唯一事实源。此前 base 烤了 10-28 的旧 `storage/artifacts`、应用层却只换代码 → 数据永远落后于应用：2026-10-31 远程启动期分块指纹 `索引=923236fe7e4acc7c / 当前=3502968fe6f7039e` 不一致，检索闸门 fail-closed。可变数据随应用层发布后这个结构性缺口消失，另有构建期 `verify-build` 兜底。

### 7.1 Dockerfile 约束

- 所有 `RUN` 都是 **exec form 单行 JSON 数组**：`RUN ["pip","install",...]`，不经过 `/bin/sh -c`。**每个 RUN 的 JSON 数组必须写在同一行**——魔搭 dockerfile parser 会把跨行续行当成独立指令（2026-10-31 23:27 场 parse error line 20 实证）；
- 唯一入口：`ENTRYPOINT ["supervisord","-n","-c","/app/supervisord.conf"]`（start.sh 仅作为本地薄封装进镜像，容器不执行它）；
- qdrant / ollama 二进制直接从官方镜像 COPY，不在 Dockerfile 里下载/解压；
- 层顺序固定：**base → pip RUN → 应用文件（.env/start.sh/chatbot.py/池化元文件）→ 可变数据层 → verify-build**。应用文件与数据 COPY 都在 pip RUN 之后：改代码/改数据都不会重跑 16min 级依赖层，日常发布只重打后三层；torch 重件留在 base；
- 数据层先 `RUN ["rm","-rf","/app/storage","/app/corpus","/app/lexicon"]` 再 COPY：`COPY 目录` 是 merge 语义，不删会留下 base 旧 segment / 已删语料，容器内现算指纹与清单永远对不上；
- COPY `storage` 后必须**补空 `wal/` 目录**：git 不跟踪空目录、`.dockerignore` 又排除 wal 大文件（closed-*/open-*），缺目录时 Qdrant 1.19.1 启动直接 panic rc=101（`Can't init WAL: NotFound ... /wal`，2026-10-31 远程 DeployFailed 真因，已用官方 qdrant 容器同 storage 复现）；WAL 内容不必进镜像，正常 stop 已 flush 到 segment；`verify-build` 会复核每个 shard 的 `wal/` 存在；
- 构建最后一步 `RUN ["python","chatbot.py","verify-build"]`：清单指纹 ≠ 现算指纹直接构建失败（fail-fast，不把问题留到运行期闸门）；
- pip 索引钉 **pypi.org**（`--retries 10 --timeout 120` 兜一次性抖动，2026-11-14 落地）：香港 runner 跨境走 aliyun 镜像当天三抖——33s ReadTimeout（加 `--retries` 扛连接建立抖动）；但流中读停滞 127s 实证 retries 救不了（pip 只重试连接建立、不重试流中读）→ 索引干脆换 pypi.org。**与镜像源的等价性**：pypi.org 是官方上游本体（aliyun 只是它的同步镜像），同一 project 同一 wheel 同一字节，版本面同源——换索引不引入"依赖内容漂移"面；钉值 ≠ 实装的残余风险由 `deps-check --app-layer` 构建期 fail-fast 兜底（索引侧再抖也进不了镜像）；
- `HEALTHCHECK` 也是 exec form（`python -c ...`）。

> pip 等包管理器内部仍会执行自己的脚本，但 Dockerfile 本身没有 shell 形式的命令行。

### 7.2 构建与运行

**模型三层部署（2026-10-27 最快化定案；属于 base 的构建期，日常发布不重跑）**：① 镜像层烤权重——base 镜像的 `fetchmodels` stage 构建期拉魔搭 CDN，组级层缓存命中即零下载（`ARG MODELS_REV` 不变即命中）；② 持久盘 `/mnt/workspace` 暖 ollama blobs（重启零拷贝）；③ base 构建期兜底 `bash tools/fetch_models.sh`（自包含下载器，2026-11-22 从 start.sh 迁出；本仓库 `Dockerfile` 只打应用层、不执行下载）——运行期**不再下载**（S8/S12：probe 只做文件存在检查 + 本地 GGUF `ollama create`）。Running 后 probe 启动期即打印 `🔧 分块指纹`（发布脚本轮询该行做验收，上限 300s，不再靠固定 sleep 猜）。启动编排在 2026-10-31 远程 DeployFailed 后加固并沿用：**infinity 与 probe 并行拉起**（infinity 先监听，probe 等它就绪），**app 等 probe 完成标记后才监听**——消除“7860 先可用、检索依赖未就绪”的窗口；Qdrant 冷载入预算 `RAG_QDRANT_WAIT`（默认 300s）由 probe 执行。

| 资产 | 来源 |
|---|---|
| 检索/重排模型 | 镜像层（与本地同文件清单、逐文件字节校验）；base 镜像构建期 `tools/fetch_models.sh` 供给（运行时不下载） |
| GGUF 生成模型 | 镜像层 `/app/ollama_models`；启动后 `ollama create`（manifest 落持久盘，重启零拷贝） |
| `storage/` + `corpus/` + `lexicon/` + `qdrant_config/` + `artifacts/index_manifest.json` + `artifacts/chunks.meta.json` | **应用层 COPY**（不再是 base 快照）：本地 process/index 的同一次产物，与清单同时进镜像，指纹天然同源；`chunks.meta.json` 还让构建期 verify-build 能核对“process 与 index 同代”。**携带机制（2026-11-14 分片制）**：魔搭收紧「非 LFS 单文件 >10MiB 拒收」（pre-receive tree_limits_v1 实证，两天前的 18400f9 还能带 39MiB 过闸）→ 本代 12 个大文件（~354MiB：3 个 dense matrix 共 83MB + 8 个 qdrant 32MiB mmap 页 + `graph.kuzu` 15MB）出树，由 `storage_pack/` 9MiB 分片 + sha256 manifest 携带（`bash tools/pack_big_storage.sh` 生成并 round-trip 自测，Dockerfile COPY 后重组 + `sha256sum -c` 再进 verify-build；代价：pack 层 rm 后仍占层，本代 pack 159MB——若体积日后成约束，多阶段 `FROM base` 二次构建 + `COPY --from=builder /app` 是现成逃逸口，可把分片 COPY 层与 rm tombstone 从最终镜像省掉、回到旧重量，但魔搭 parser 对多阶段的支持未实证，动前先小步验证）；`artifacts/chunks.json`（61MB）已随 chunks.db sqlite 化退役出树——chatbot.py 不再写不再读，留盘不入仓 |
| `ollama_models/` | 可选复用宿主机 Ollama 模型：`-v ~/.ollama/models:/app/ollama_models:ro`；否则运行期把 GGUF 落 `OLLAMA_MODELS` 再 `ollama create` |

~~~bash
docker build -t rag-chatbot:modelscope .
docker run --rm -p 7860:7860 rag-chatbot:modelscope
# 打开 http://127.0.0.1:7860
~~~

容器内 supervisord（ENTRYPOINT）会：

1. **probe 做就绪闸**（模型存在性检查；缺组不再运行期下载——base 镜像构建期 `tools/fetch_models.sh` 供给）；
2. 并行拉起 Qdrant 与 Ollama（priority 10；端口被外部实例占用则复用退出），probe 等 `/healthz` 与 `/api/version` 就绪；
3. 若没有现成 manifest，用 `OLLAMA_MODELS/*.gguf` 执行 `ollama create`（持久盘时限一次拷贝，之后零启动成本）；
4. 校验 Kùzu 图库与分块/词表指纹（`🔧 分块指纹` 行），等 infinity 两段式就绪，做生成模型常驻预热；
5. qdrant/ollama/app/infinity 由 supervisord 托管，运行期崩溃按 `autorestart` 重拉（复用外部实例时本 program EXITED）；
6. probe 任一步失败 → 非 0 退出 → SIGTERM supervisord → 容器退出（平台重启自动重试）。

### 7.3 数据更新

唯一推荐路径（数据与应用永远同源，根因修复的落地步骤）：

~~~bash
./start.sh start            # process/index 需要 Qdrant 在跑
./start.sh process          # 语料/切分参数变了
./start.sh index            # 模型/内容变了；成功收尾会写 artifacts/index_manifest.json
./start.sh graph-build      # Graph 必选：分块/词表/图代码变了都要重建（写 graph.kuzu + graph_manifest.json）
./start.sh verify-build     # 本地先自检（镜像构建期、发布 preflight 还会各跑一次；已含 Graph 同代检查）
./start.sh stop             # 必须：让编排托管的 Qdrant 把 WAL 刷盘（外部实例需自行 kill），避免把运行中的 storage 打进镜像
bash tools/pack_big_storage.sh   # 2026-11-14 起必跑：>10MiB 大文件出树留盘、≤9MiB 分片+manifest 入 storage_pack/（round-trip 自测）
# storage/ 在 .gitignore 里，新索引文件必须 -f；漏了它镜像里的索引还是旧快照。
# `:(exclude)` 把 wal 挡在 add 之外（wal 不入仓不入镜像）——不挡的话 add -f 会把 wal 和
# 大文件一起 stage 进来，preflight④ 的 dirty 闸必拦且文案误导（git add -n 实证：排除后
# 待 add 的恰好只剩 >10MiB 大文件，交下一步处置）
git add -f -- storage ':(exclude)storage/**/wal/**'
# >10MiB 大文件由 pack 分片携带，从 index 清出去（pack 收尾会逐条列出「覆盖文件」，照抄路径）；
# 漏这步 ~354MiB 大 blob 会随 push 进构建上下文（preflight⑥ 拦，别赌远端 hook 的运气）
git rm -r --cached <pack 列出的覆盖文件>
git add -A storage_pack
git add artifacts/index_manifest.json artifacts/chunks.meta.json artifacts/graph_manifest.json
git commit -m "data: 重建索引/图谱并同步 manifest"
# ⚠️ Graph 必选后，artifacts/graph.kuzu（约 15MB，>10MiB）也必须随镜像/发布物走。
# 它被 .gitignore 忽略、不能直接入树，与 storage 大文件走同一份 storage_pack 分片
# （tools/pack_big_storage.sh 已纳入；Dockerfile 不再单独 COPY，从 pack 原位还原）。
bash tools/ms_release.sh    # preflight → push → 构建 → 运行日志验收
~~~

三道闸门用**同一个判据**：`index` 写的 `chunk_fingerprint`（清单）vs 当前语料/切分配置现算指纹。任何一处不一致都在本地/构建期 fail-fast，而不是上线后由检索闸门拒服务。2026-10-31 的 923/350 事故之所以能上到远程，就是因为旧结构里“数据在 base、代码在应用层”，两者根本没有同源校验。

进入运行中的容器重建**只作应急**（改的是当次容器，下次发布仍回到镜像数据；且 8G 档会与生成/检索争内存）：

~~~bash
docker exec -it <container> python chatbot.py process
docker exec -it <container> python chatbot.py index
docker exec -it <container> python chatbot.py verify-build
docker exec -it <container> python chatbot.py stages
~~~

### 7.4 功能、性能、效果

- **功能同源**：同一份 `chatbot.py`、`.env`、`storage/`、`corpus/`、`artifacts/index_manifest.json`（全部经应用层 COPY，且数据与清单来自同一次 index）；检索/生成模型与本地同一文件清单（构建期供给+字节校验，运行期不再下载）；没有 torch/http 或 CPU/GPU 的代码分叉。
- **效果一致**：检索模型、重排模型、生成模型、切分/索引参数都相同，质量口径一致。
- **性能不可能完全一致**：本地是 Metal/MPS，ModelScope 是 2vCPU 纯 CPU；重排、索引、首字延迟会明显慢于本机。这是硬件差异，不是代码差异。
- **8G 档性能预期（2026-11-24 决策 C）**：8G 统一内存装不下 infinity（~4.5G）+ Ollama（~2.25G）双栈——OS ~2.5G + 用户应用 ~2.4G + 服务 6.75G 结构性超载，每轮问答必然有一次 20s 级换页。**检索 15~30s、首字 20~50s 属硬件预期，不是故障**；已落地的是不损质量的可见性/预热/查询缓存。根治只有把 infinity 挪出本机或升到 16G。
- **质量优先（2026-11-24 决策）**：不启用"关 thinking / 缩 top_k / 缩窗口"等质量换速度档位，保持 `RAG_THINK=1`、`RAG_TOP_K=10`、窗口 32768（8G 档上限）。慢可以接受，答案质量不降。
- 上下文窗口自 2026-10-31 起**动态派生**（不再有 `RAG_NUM_CTX` 配置）：窗口 = min(模型原生上限，整机内存档位) —— ≤9G 内存取 32768（8G 档实测稳定），≤18G 取 65536，更大才用满模型原生 131072（8G 上直接用 131072 会内存熔断，实测 9.3s 触 95.9%）。OOM 时 supervisord 按 `autorestart` 重拉被杀的子进程（本地与容器同一份编排）。

### 7.5 并行

- **构建**：`pydeps`（依赖）/ `fetchmodels`（烤模型）/ `assets` 三个 stage 只在**重烤 base** 时并行；日常发布是单 stage：pip RUN（命中缓存）→ 应用文件层 → 可变数据层 → verify-build，只重打应用+数据层（改代码也不重装依赖）。
- **运行并行**：supervisord 按 priority 拉起 Qdrant/Ollama（10）→ infinity（15，与 probe 等待并行）→ probe（20）→ app（30，等 `/tmp/probe_ready`）；probe 完成模型/图/指纹就绪后才算启动成功，app/infinity 崩溃按 `autorestart` 重拉。

### 7.6 一键发布（tools/ms_release.sh）

~~~bash
bash tools/ms_release.sh                  # preflight → push(魔搭+GitHub) → deploy → 轮询 → 运行日志验收
bash tools/ms_release.sh --verify-only    # 只对当前运行日志做验收（不 push 不 deploy）
bash tools/ms_release.sh --no-deploy      # preflight + 只 push 不触发构建
bash tools/ms_release.sh --skip-preflight # 应急：跳过 preflight 全部闸门（EXPECTED_FP 仍尽量从清单取）
~~~

**preflight（默认开）**：① 本机 Qdrant 仍在跑则拒绝发布（提示先停编排；外部实例对 stop 是 no-op，需 `kill -TERM`，防止把正在写的 storage 打进镜像）；② `python chatbot.py verify-build` 失败即退出；③ 从 `artifacts/index_manifest.json` 取 `chunk_fingerprint` 作 `EXPECTED_FP`，取不到即退出；④ git 追踪完整性——清单必须已跟踪、`storage/` 新索引文件必须 `git add -f`（`git push` 只送已跟踪文件，漏了镜像还是旧 storage），否则拒绝发布；另含**大文件分片一致性闸**（2026-11-14 增补）：磁盘 >10MiB 集合（排除 wal/.deleted/.removed/.tmp，口径与 `pack_big_storage.sh` 逐字节一致）vs `storage_pack/manifest.txt` 路径集合（comm）+ sha256（shasum -c）任一不符 = pack 过期即拦；pack 覆盖的大文件从“遗漏新文件”名单豁免（设计性不入仓，走分片）；⑤ 离线三闸 config-audit / deps-check / lint（2026-11-14 接线，§10.2-A11——兜漏跑 `./start.sh check` 的代码/配置面）；⑥ **推送面 10MiB 体检**（2026-11-15 增补）：对「魔搭远端基线..HEAD」的增量 blob 复算 tree_limits_v1 口径（`git rev-list --objects` + `git cat-file -s`），>10MiB 即拦——11-14 的 REJECTED 炸在 40min 构建排队之后，本地同口径把拦截提前到 push 前（也覆盖 ④ 只看四个数据目录、盯不到的任意路径）；首次推送/离线取不到基线则 ℹ️ 明示跳过，远端 hook 仍兜底。①的失败文案**按 pidfile 所有权分流**：`.qdrant.pid` 存活且在运行名单 → `./start.sh stop`；否则是外部实例 → `kill -TERM` 提示（外部实例对 stop 是 no-op，2026-11-14 发布实证）。**竞态闸（2026-11-15 增补）**：preflight 锚定 `VALIDATED_SHA`、push 前比对——preflight→push 窗口内被并行会话推进的提交未经过本次 preflight，fail-closed 拒发、不自动重跑。

**Running 后验收（轮询运行日志，默认指纹行 300s、probe 完成 1500s、HTTP 健康 180s / 每 10s；`VERIFY_TIMEOUT` / `PROBE_TIMEOUT` / `HEALTH_TIMEOUT` / `VERIFY_INTERVAL` 可调）**：

1. 必须见到启动期 `🔧 分块指纹: 索引=… / 当前=…`（probe 启动即打）；**到点未见 = FAIL**（不再按“未见=ABSENT”放行），两侧必须相等且索引侧 = `EXPECTED_FP`；
2. 模型装载/落位行（可选：S8 后运行期不再下载/落位；镜像或持久盘已有 manifest 时 probe 不打印这类行，`ms_release` 对缺失仅提示不阻断）；
3. 必须见到 `[probe] 启动探针通过`（指纹行早于 infinity 冷加载，不能单独放行），且 `/_stcore/health` 返回 200；无 `RuntimeError`、无 `❌ [probe]`；infinity 就绪行尽力检查；启动期 `🧮 词表指纹` 行**两侧相等则 PASS、不等则 FAIL**（未见行不阻断——平台日志行会被 ~2KB 截断/丢行，故 `_run_logs` 用 `page_size=100` 取证，稀疏侧另有检索期闸门兜底）。
4. 触发部署后必须先观察到状态进入 `Building` 再接受 `Running`（`DEPLOY_GRACE` 内始终 Running = FAIL），防止在旧部署日志上“验收通过”；`--verify-only` 无法证明日志来自新部署，只做当前态体检。

构建超时默认自动重触发一次；`storage` 运行时 churn 不挡发布。

## 8. 常见问题

| 现象 | 处理 |
|---|---|
| `缺少 Qdrant 可执行文件` | 下载对应平台 Qdrant 放到 `.bin/qdrant/qdrant`，或 `QDRANT_BIN=/path/to/qdrant ./start.sh start` |
| 生成 404 / 模型不在 Ollama | `ollama list` 确认 `.env` 的 `MODEL` 已存在；冷启动拉取期间会失败 |
| 页面提示向量库为空 | 先 `./start.sh process && ./start.sh index` |
| `index` 提示可开内存不足 | 先 `./start.sh stop` 再重建（8G 档尤其注意） |
| 改代码/`.env` 不生效 | `./start.sh restart`（supervisord 会重建子进程；外部复用的 Ollama/Qdrant 不受本编排管理） |
| 配了 `http` 检索后端但查询报错 | 本地：`./start.sh status` 看 infinity 是否健康，起服务后先跑 `./start.sh embedpairs`（对拍 cos≥0.999 才准入）；容器：probe 等就绪，看运行日志的 `[probe] infinity 未就绪` 行 |
| 容器冷启动慢（首启） | 权重应随 base 镜像烤入 / 构建期 `tools/fetch_models.sh` 供给；运行期不再下载。若日志报模型目录或 GGUF 缺失，是镜像/持久盘资产不全，probe 会 fail-closed 退役容器 |

## 9. 边界

- 单机、**共享单库的多用户并发**：不做账号隔离/多租户、没有按用户的配额与队列；多会话可同时检索，生成槽位受 `OLLAMA_NUM_PARALLEL` 限制。登录门是**自报手机号识别**（无密码/短信/IdP），不是认证；会话存进程内，重启即全员重登。
- 不限制在线人数与并发数：内存是唯一闸门（`RAG_MEM_*`）。生成中触到水位线即中止本轮（等同"停止生成"，残缺答案不入历史）；不排队、不拒绝登录、不卸载模型（驻留交给 Ollama keep_alive）。
- 语料仅支持 `*.txt`。
- 生成侧不重试、不拒答、无输出长度闸（窗口是唯一上限）；这是显式设计。
- 没有测试框架与 CI；质量靠指纹闸门、`start.sh stages` 与人工验收。检索质量可用离线评估
  `evaluate` 命令（手标评测集，只测检索链路、不依赖 Ollama），但它不是常驻的回归防线，评测集是人工维护的。

## 10. 关注领域与缺口（基准 2026-11-10，锚函数名不锚行号）

> 本节只记"盯什么、缺什么、何时动"：已了结项一句话带证据归档，不展开；随变更更新 §10.4–§10.6
> （§10.1–§10.3 是快照）。锚点全部是当前代码里的真实符号。
> 编号沿源：A1–A7 承 2026-10-21「项目关注点覆盖度评估」会话的 A/B/C 清单（A1 多轮改写详述
> 在 §10.4，A5 降级矩阵即 §10.3 故障矩阵）；A8 起为评估后新增项，编号不复用。

### 10.1 六大领域 + 治理面 × 现状

| 领域 | 现状 |
|---|---|
| 模型内存 | 三闸定档：动态窗口（`model_context_window`，≤9G→32768）、`RAG_MEM_GUARD` 95% 熔断、Ollama 驻留旋钮（容器内 `OLLAMA_NUM_PARALLEL=1`）；32K 窗口单模型驻留实测 2.9G（§10.2-B3） |
| 检索构建 | 四阶段 + 指纹 fail-closed、`index_manifest.json` 发布清单（§7）、内容哈希增量缓存（文档分块 + 稠密向量两级；文档缓存按篇、向量缓存按文本，见 §10.2-A15） |
| 检索查询 | 双路召回 + 服务端 RRF 融合（Query API，§10.2-D1）→ 父块去重 → 全候选重排；同查询 TTL 缓存（§10.2-D2）；多轮指代改写已实装（默认关，§10.4） |
| 构建优化 | fp32 质量档 + 断点续算 + 自适应资源 + GPU 满档/gRPC 写入；双边台账：`artifacts/builds.jsonl`（`python tools/build_stats.py`）与 `turns.jsonl`（`python tools/turn_stats.py`，`RAG_TURN_STATS=1` 开） |
| 多轮上下文 | 令牌硬上界、整轮淘汰、失败不入历史；检索侧改写见 §10.4 |
| 多用户并行 | §9 定档：松散并发（内存是唯一闸门）；隔离/配额/队列有意不做（§10.5） |
| 治理面（评估后新增） | 依赖（`deps-check` 87 pin 逐条对账实装，A8；A12、A13 各 +1，A13 续钉 typer，A14 锁换芯（filelock 上移直接区，pin 总数不变））· 配置（`config-audit` 死键/幻影键三向对账，.env 生效键 57，A10/A13）· lint（基线 212 条闸门，A9 再生；现值 212，A12/A13/A14）· 行为（金丝雀 8 案例逐位对拍 + stages 四绿指纹）· 观测（`rag.turn` span 树 + metrics 与 turns 台账/`phases` 同源，D3/A16）；聚合入口 `./start.sh check` 五闸 + 发布 preflight 五步（A11） |

### 10.2 已了结项（快照，一句话证据）

- **A2 在线台账**：`RAG_TURN_STATS` → `artifacts/turns.jsonl`（run_turn 尾部 `record_turn_stats`：TTFT/tok/s/prefill 比值/上下文取舍/水位提示 + `phases` 分段耗时，A16），摘要 `python tools/turn_stats.py`；构建侧 `RAG_BUILD_STATS` 同构。
- **A3 检索侧评测**：`evaluate`（Recall@k/MRR@k/nDCG@k + `--compare-rewrite` raw/gold 对拍）；**生成侧"答得对不对"评测按 2026-11-10 定档不做**——若做也只是一次性功能工具（对拍 `quant_bench` 一类），不进闸门、非常驻防线。
- **A4 生成决策记录**：§9 已落（"不重试、不拒答、无输出长度闸；这是显式设计"）。
- **A6 Stop 服务端残留**（实测 2026-11-10，本地 minicpm5-2b）：2000 字流 6s 断开（等同 `Stop`/熔断走的 `r.close()` 路径）→ 静置 10s 探针 **3.7s 返回**（若服务端继续烧需等剩余生成时长的排队）→ **Ollama 随客户端断连取消生成**，条目关闭。
- **A7 数据同源**：两层镜像（§7.2）使可变数据随应用层同 COPY、`index_manifest.json` 是唯一 `EXPECTED_FP` 源（`verify-build` fail-fast + 发布脚本轮询 `🔧 分块指纹` 行）→ 结构性漂移缺口消失；旧三源（`bake.env`/`fetch_models.sh`/`deploy-check.sh`）已随极简化移除（tag `backup/pre-minimal-20261025`）。
- **A8 依赖 pin 校准与对账闸门**（2026-11-12）：requirements.txt 自称"本地现役快照"实测漂移 **9 处**（transformers 4.53.2→现役 4.44.2、tokenizers 0.21.2→0.19.1——两者必须同改，4.44.2 的约束是 tokenizers<0.20；protobuf 5.29.6→6.33.6，同时满足 opentelemetry-proto `<7` 与 streamlit `<8` 的唯一交集带；uvicorn 0.48.0→0.32.1、pytz 2025.2→2026.5、tqdm 4.67.1→4.70.1、typing-extensions 4.15.0→4.16.0、typing-inspection 0.4.1→0.4.4、urllib3 2.7.0→2.8.0）——"唯一真相文件"悄悄变第二真相。根治三件：① 九 pin 全部改回现役值（以环境为准，升级流程头注不变）；② **authlib 退役**（当年为 st.login 锁的 streamlit[auth] extra；登录路由已删、全仓零引用，tokenizers 同步上移直接依赖区——chatbot.py 直接 import）；③ 新子命令 `deps-check`（`./start.sh deps-check` 透传，全离线）：缺省把 requirements.txt 84 条逐条对 importlib.metadata 实装版本、任一漂移 exit 1；`--app-layer` 只对账 Dockerfile 应用层两行 RUN pip 的 pin（清单**现场从 Dockerfile 解析**，Dockerfile 是唯一真相；容器构建期自检——钉值 ≠ 实装 = 镜像源/解析漂移当场 fail-fast，Dockerfile 已在依赖层后加 `RUN ["python","chatbot.py","deps-check","--app-layer"]`；本地跑它时容器专属钉如 click==8.1.8 不符属预期）。验收：deps-check 全量 ✅ 84/84；stages 四绿指纹不变。**语义增补（2026-11-14，首例远程实证）**：比对改按 **PEP 440 精确匹配语义**——钉值为纯公共版本时剥掉两侧 `+local` 段再比（远程构建 [10/21] 实证：base 里 torch 实装 2.7.1+cpu、钉 2.7.1 被 pip 判 already satisfied，旧裸字符串比较误报"镜像源/解析漂移"→ 构建失败，是该闸上线后首次远程触发）；真漂移照拦（公共版本不等 2.7.2+cpu vs 2.7.1 依旧 exit 1），全量与 `--app-layer` 同语义。
- **A9 lint 面显式化与基线闸门**（2026-11-12）：根因——ruff 0.16.0（2026-07-23）把缺省 select 从 59 条扩到 **413 条**，本仓库此前无任何配置文件，lint 面完全由 ruff 版本内建缺省撑着；0.17 已定案把 DTZ005 等 7 条移出缺省集（本基线有 DTZ005×5），**升级即静默缩闸**。落地两件：① 仓库根 `ruff.toml`（12 家族 select + 21 条定点 ignore，每条带原因：CJK 噪音 RUF001/2/3、结构性设计 PLW0603/TRY003/TRY300/301/PERF203/SIM105、本机工具语境 S603/607/606/310/108/104、缺省面外多出的 B904/B905、流式解析惯用形 PLW2901 等）——在本仓库实测与 0.16.7 缺省面**逐码等值**（chatbot.py 224 条 / 15 码，全 finding 集含行列逐字节 diff 相同）；不设 target-version（缺省解析与无配置现状同源）。② `tools/lint_gate.py` + `./start.sh lint`：`ruff check .` 按（文件, 规则码）计数与 `tools/ruff-baseline.json`（228 条：chatbot.py 224 + tools 两脚本各 2——build_stats.py / canary_check.py；turn_stats.py / lint_gate.py 零 finding）比——**新发现/恶化失败、减少放行**（修债越修越少是好事）；基线再生是显式动作（`--regen`）须随 commit 说明。门自体零 finding（精确异常型 + 显式 check=False）。
- **A10 配置死键与假闸门**（2026-11-11）：新子命令 `config-audit`（`./start.sh config-audit` 透传，全离线）把"谁消费哪些键"机读化并三向对账——消费面 = `chatbot.py` AST 字符串常量（env_* 调用 / os.getenv / os.environ 读写 / f-string 键片段；注释不进 AST 天然剔除）∪ `start.sh`/`supervisord.conf` 剔注释字面量 ∪ `EXTERNAL_ENV_KEYS`（4 个外部消费键 `OLLAMA_KV_CACHE_TYPE` / `OLLAMA_FLASH_ATTENTION` / `PYTORCH_MPS_HIGH|LOW_WATERMARK_RATIO`：Ollama serve 与 torch 读进程环境，仓库源码零字面量，不登记必误判死键）；**任一向红 exit 1**：.env 生效键 ⊄ 消费面 = 死键、`RETIRED_ENV_KEYS`（10 键带退役原因）残留、README §4 反引号键 ⊄ 消费面 = 幻影键（文档假闸门比死键更毒）。清理即删 5 死键（`RAG_GEN_MODEL_MODELSCOPE` / `RAG_OLLAMA_DL_CONNS` / `RAG_MODEL_DL_CONNS` / `RAG_ALLOW_PRECISION_OVERRIDE` / `RAG_EMBED_CHECKPOINT_CHUNKS`，模型来源/下载连接数/精度契约/断点续算能力均已删）+ 精度档与构建预检两段失效注释重写；.env 生效键 63→58，审计转绿后成为常态闸门（新死键一出现即红）。
- **A11 发布闸门聚合与接线**（2026-11-14）：此前 config-audit/deps-check/lint 只是手动命令、发布 preflight 只管数据面——漏跑即带病发布。`./start.sh check` 五闸顺序聚合（config-audit → deps-check → lint → stages → canary，任一红即停；`--offline` 只跑离线三闸），分工与 `ms_release.sh` preflight 互补：check 管"代码/配置/行为"面（要求服务在线，stages/canary 连 Qdrant），preflight 管"数据快照"面（要求 Qdrant 已停：①已停 ②verify-build ③EXPECTED_FP ④git 追踪完整性 + 新增⑤离线三闸兜底）；发布流程 = `check`（在线）→ `stop` → `ms_release.sh`。验收：check 全绿（离线三闸 0 红 + stages 四绿指纹 `3502968fe6f7039e` + canary 8/8 ALL-BIT-EXACT）。**同日增补**：preflight④ 加大文件分片一致性闸（魔搭「非 LFS 单文件 >10MiB 拒收」实证 → storage 大文件出树、`storage_pack/` 9MiB 分片携带，机制详见 §7.2 携带机制与发布节 ④）。**2026-11-15 增补（11-14 发布复盘四项改进落地）**：① preflight⑥ **推送面 10MiB 体检**——`git rev-list --objects 基线..HEAD` + `git cat-file -s` 复算 tree_limits_v1 增量口径（不拦历史已入仓大文件），把 REJECTED 从 40min 构建排队之后提前到 push 前拦下；首推/离线取不到基线明示 ℹ️ 跳过（远端 hook 兜底）；列表截断用 awk NR 而非 head（pipefail 下 head 提前关读端会 SIGPIPE 误杀整闸）。② **竞态闸**——preflight 锚定 `VALIDATED_SHA`、push 前比对（5935454 的教训：并行会话 docs 提交落在 push 后 6 分钟，preflight→push 窗口没踩中是运气），窗口内新提交 fail-closed 拒发、不自动重跑（自动重跑只是把同一窗口往后赌一次）。③ preflight① 失败文案**按 pidfile 所有权分流**——`.qdrant.pid` 存活且在 pgrep 名单 = 本脚本实例 → `./start.sh stop`；否则外部实例 → `kill -TERM` 提示（2026-11-14 发布实证：外部实例对 stop 是 no-op，靠人工 kill 过闸，旧文案让 stop 假装有效）；脚本头部 ①/② 编号同步对齐代码顺序（原头部 ①=verify-build ②=Qdrant，与代码及本表相反）。④ **落档修正**：复盘原拟「`git add -f storage` → pack」的周期流程有雷——add -f 会把 10 个 >10MiB 大文件与 4 个 wal 文件一并 stage 进 index（`git add -n` 实证）→ §7.3 改为 pathspec 排除 wal（`':(exclude)storage/**/wal/**'`，实证排除后恰好只剩大文件）+ pack 收尾照抄 `git rm -r --cached` 覆盖文件。
- **C4 冷启动**：Ollama 三驻留旋钮 + 编排层自醒驻留探针（回报链 num_ctx 同源，访客到达不二次装载）+ infinity 两段式后台就绪（不做 warmup calibration）→ FC 每 1800s 强杀周期内首问零重载。
- **B3 内存并发**（实测 2026-11-10，`ollama ps` SIZE）：ctx2048 基线 1.7G → ctx32768 **2.9G**（KV≈+1.2G，预分配在加载期完成、并发请求不翻倍内存；6.2k token prefill 17.2s、解码 31 tok/s 正常）；本地外部 Ollama **未设** `OLLAMA_NUM_PARALLEL=1`（两路并发几乎同时完成、第二路吃前缀缓存），容器内 `all` 钉 1 = 单槽排队；触线由 `MEM_GUARD` 兜底 → 条目关闭（32768 窗口 ≥1 路生成 + 全组件 ≤8G 已实测）。
- **D1 检索编排 → Qdrant Query API 服务端融合**（2026-11-10 "拿来即用"解耦第①项）：检索三段（双通道并发 + 客户端 RRF + 按 id 回取）里的**融合段**归位存储引擎——`RAGEngine._server_fusion_points`（dense/sparse 两个 prefetch + `FusionQuery("rrf")`，payload 随交，墙钟 = embed + 1×RTT）。**验收 = 四组对拍全平**（live stub/rerank + multi_turn raw/gold × stub/rerank，全部 recall/mrr/ndcg 读数键逐个相等，0 漂移）；三档回落边界 = ① 非默认通道权重（服务端 RRF 不接受权重，告警一次走客户端融合）② `return_steps` 深追踪（保"每通道名次"可追溯，两路径互斥）③ 融合调用失败兜底纯稠密（对齐旧 `tolerate_sparse_error`；稠密真坏在兜底里照常抛 = fail-closed）。旧路径完全保留，`RAG_SERVER_FUSION=0` 随时重新对拍。
- **D2 查询缓存 → cachetools TTLCache**（第②项）：`RAG_QUERY_CACHE_TTL/MAX`（默认 60s / 64 条，0=关）。键=(query, top_k, source)，命中 = 零 RTT 零重排（实测 **13.67s → 0.0001s**，读数与直查逐条相同）；命中值 deepcopy 快照隔离（下游改写不污染缓存）；空结果与深追踪不进缓存；cachetools 缺装 = 一次性告警后缓存退场（增收益位不是正确性依赖）；指纹闸门照常每轮先行，fail-closed 不因缓存放开。
- **D3 观测 → OTel 核心（api/sdk/otlp-http 全家 1.42.1 锁齐）**（第③项）：`RAG_OTLP_ENDPOINT` 设了才生效——未设 = 每轮零成本 no-op（连 opentelemetry 都不 import，懒加载）；Logfire / OTel Collector / 任何 OTLP HTTP 后端**零代码**接入（Logfire 本身就是 OTel 包装，底层选 OTel 后"面板"永远只是配置项）。span `rag.turn` 与 turns 台账吃**同一份 fields**（字段单源加工不复读），起止 = `turn_start`（台账新字段）→ 收尾；2026-11-19 起改为**轮末回溯式整棵树**：`rag.turn` 下按 `phases` 补建 `rag.retrieve(.gate/.recall/.fuse/.rerank)`、`rag.plan`、`rag.generate(.prefill/.decode)` 等子 span（父子关系/时间戳与台账同源，不在 emit 侧重新计时）；同一份 phases 另发 metrics（`rag.turn.count/duration`、`rag.phase.duration`、`ttft/tps`）。全真链路冒烟：本地 OTLP 接收器收 655B protobuf span，`turn_start→ts` 差 = 检索+生成墙钟；离线 InMemory harness 校验 11 个子 span 的父子关系/包络/时长逐段一致。治理记录：本机曾 api 1.45.1 + sdk 1.42.1 混装（`_ExtendedAttributes` import 崩）→ 重装锁齐 1.42.1 后通过。
- **D4 进程编排 → supervisord**（第⑤项，2026-11-11；**2026-11-22 起是唯一编排面**）：根 `supervisord.conf` 五 program（qdrant/ollama priority 10：端口预检——外部实例已监听则打印复用并退出，端口空闲才起真服务并由 `autorestart` 看护；infinity 15 与 probe 等待并行，probe 20 启动闸门，非 0 退出即 SIGTERM supervisord 退役容器；app 30 等 `/tmp/probe_ready`；infinity 崩溃自动重拉）。命令逐字对齐旧 start.sh/cmd_all 的 argv（infinity 两对 `--model-id/--served-model-name` 直书 conf，`_infinity_spec` 已删）；.env 经 `bash -c 'set -a; . ./.env; …'` 注入（.env 是唯一事实源）。所有 program 输出经 `/dev/fd/1` 进 supervisord stdout（容器 = docker logs / 本地 = `artifacts/logs/supervisord.log`），`🔧 分块指纹` 300s + `[probe] 启动探针通过` 1500s + HTTP 200 的发布验收契约由此成立。supervisor==4.3.0 进 requirements 与 Dockerfile 应用层 pin（容器已用）。本地 `./start.sh start|stop|restart|status|logs`；容器 `ENTRYPOINT ["supervisord","-n","-c","/app/supervisord.conf"]`。
- **D5 配置校验 → pydantic TypeAdapter**（第⑥项，2026-11-11）：`env_int`/`env_float` 的解析内核换 `TypeAdapter(int/float)`（pydantic-core 的 Rust 实现，pydantic-settings 的底层即 pydantic）——下划线千分位/首尾空白/`nan`/`inf`/上溢到 `1e400=inf` 与内建全同。**唯一语义分叉 = 非 ASCII Unicode 十进制数字**（全角 `１２３`、阿拉伯-印度 `٣٤٥`：pydantic 拒、内建 `int()/float()` 收，`.env` 手改时全角是输入法事故常见产物）——为零漂移在 `except ValidationError` 里垫内建 `int()/float()` 兜底，兜底也失败才抛原 ValueError 具名文案；**函数签名与报错文案逐字节不动**。其余五函数（`env_bool` 词表语义与 pydantic BoolValidator 不同、`env_choice`/`env_int_min`/`env_float_min`/`env_int_any`）保持显式手写——配置边界留在能读的代码里。范围收缩记档：pydantic-settings 只作 pydantic 本体的家族落点，**BaseSettings 组模型未启用**（.env 键位散点手写依旧够用，触发制另议）。验收 = 行为矩阵 **69 case 新旧对拍全平**（含异常消息逐字节）+ stages 四绿（指纹 `3502968fe6f7039e` 不变）+ live 探针与 D1 收工基线全平；requirements 里 pydantic==2.11.7 同步升出传递闭包区。
- **D6 语料格式解析器终裁 docling**（第④项，选型记录不实施）：候选 docling（IBM，MIT）vs unstructured —— 定 **docling**：① PDF/DOCX/表格版式还原强（TableFormer）且统一导出 markdown/JSON，正好接现有 `*.txt` 产物链；② 纯 python 库，无独立服务/API 形态分叉，与"进程外只有三个推理服务"的项目边界一致；③ MIT 干净。unstructured 落选：依赖链重、优先服务端/API 形态、表格还原弱。触发时的动作：requirements 加 `docling==<本地快照>`；解析入口放 build 阶段（`*.txt` 管线在解析产物之后不变）；**解析器版本升格进 `_CHUNKING_CODE_UNITS` 指纹输入**——换解析器 = 全量重建，把"同语料同产物"守住闸门里。
- **全量组件审计**（2026-11-11，"能外部的都外部了吗"复核）：手写逻辑逐区过筛后分三类。**已外部**（16 领域全在跑）：streamlit / requests / qdrant-client+Query API（含服务端 RRF 与 qdrant/bm25）/ infinity-emb / semantic-text-splitter / ftfy / OpenCC / pyahocorasick / cachetools / opentelemetry 全家 / supervisord / pydantic TypeAdapter + pydantic-settings / python-dotenv / psutil / tokenizers。**手写有硬理由**（换库负收益，逐条）：evaluate 指标（折叠去重+四层粒度是自定义口径，见 `_eval_row_metrics`）、文件锁陈旧接管+PID 复用判定（filelock 不覆盖；**2026-11-18 翻案**：换 flock 后该问题整类消失，手写实现已删，见 §10.2-A14）、upsert 立即重发（无睡眠，与退避模型相反）、别名切换验证重试、NO_PROXY 双向写入、Ollama NDJSON 流解析（非 SSE，sseclient 不适用）、cgroup v2 cpu.max（psutil 不暴露）、生成/检索显式无重试（设计哲学，§9）。**两项闲置依赖退场**：tenacity==9.1.4（全仓库零 import，重试点全是业务语义）、sentencex==1.0.30（分句/分块 2026-10-14 起已走 TextSplitter，清单忘删；`RAG_SENTENCE_LANG` 同步退役）。卸载后 stages 四绿指纹不变 = 零作用实锤。**剩余候选同日落地（2026-11-11，用户拍板即时换）**：evaluate 指标计分内核换 ir_measures/pytrec_eval（TREC 官方 trec_eval 的 C 实现）——`_eval_row_metrics` 签名/返回型不变，折叠去重、四层粒度、Δ(gold−raw)、hit@k(=Success@k) 口径全留适配层；**pytrec_eval 对同分按 docid 字典序重排（实测同分 `[zz,d1]` 把 d1 提前、RR 0.5→1.0）→ run 分数严格递减（-rank）让库读到真实序，tie 语义不进读数**；本地边界样例 **207 组新旧公式对拍全平（最大浮点差 0.00e+00，连浮点都同源）**，live 冒烟读数与换芯前逐键相同（live 仅 2 条且未踩 tie 位，样本有限；计分等价性由 207 组边界对拍背书——读数级对拍的噪声问题见下条）；依赖 ir_measures==0.4.3 + pytrec-eval-terrier==0.5.11 联动锁（适配层按 Measure 对象取值，不依赖随版本漂的字符串形态）。
- **A12 外部化第二轮复审（回溯式）与日志换芯**（2026-11-16）：对 11-11 全量组件审计之后新冒出的候选清单，逐条回到决策现场实证，4 条翻案/维持记档、1 条落地。**翻案不拆（换库负收益，逐条证据）**：① embed/rerank torch 路径「删 ~300 行」——`.env` 检索侧早已 `RAG_EMBED_BACKEND=http` + `RAG_RERANK_BACKEND=http`（L332/335，8001 同实例托管 bge-m3+bge-reranker），torch 是检索侧有意保留的降档逃生口（.env 注释明写"可随时改回的降档"）+ embedpairs 对拍基准（build 侧稠密重算 2026-11-10 嵌入服务化后同样走 infinity http——index_preflight 合同三证含「infinity 可达」，index 台账最近 8 条 `vectors_source=clone` 收编零重算、更早 torch 时代 5 条 embed_s 5231s/1890s 实证；稀疏向量走 Qdrant 内置 BM25、与 infinity 无关）+ 索引/查询精度链分档，拆掉 = 焊死逃生口与对拍基准（复审连带勘误：EMBED_BACKEND 的 config 注释 L1270-1274 还是 10-30 旧口径「index 固定进程内 torch / compose 起 bge-base-zh-v1.5」，已同步改为服务化后事实——compose 已退役、模型已是 bge-m3）；② stream_chat 换官方 ollama SDK——365 行逐段分解后真 NDJSON 解析仅 ~15 行，其余全是业务语义（MEM_GUARD 三处采样含空行防绕过、TURN_TIMEOUT 空行防挂死、error/done 互斥承诺、done 块 6 个纳秒字段转发、requests 异常族三分支归因文案），SDK 换 httpx 底座后这套归因体系全部重写，净删 15 行负收益（对 11-11 审计「Ollama NDJSON 流解析手写」的结论做实证加深：连官方 SDK 也不划算）；③ docling 维持触发制记档（corpus 实测 997 个全 .txt，D6 触发条件未满足）；⑤ modelscope SDK 下载器维持记档（低频 + 三层兜底，SDK 只覆盖其中一层）。**复审中提出又自我否决**：deps-check 的 PEP440 比对换 packaging 库——手写仅 2 行且是刻意语义子集（钉值纯公共版本时剥 `+local` 对齐 pip already-satisfied，11-14 远程实证首例），换 packaging 反而要加 try/except + 新增依赖，负收益。**UI 层核实已原生化**（2026-10-30 起 `st.write_stream` / `st.chat_message` / `st.chat_input`）——外部化前沿比 11-11 判断更远。**落地（唯一幸存项 ④）日志多进程安全换芯 concurrent-log-handler==0.9.31**：手写 `_LockedRotatingFileHandler`（8b391f1，2026-10-09 引入）~79 行删除，`_file_handler` 惰性 import `ConcurrentRotatingFileHandler`、缺包退标准库 `RotatingFileHandler`（降级阶梯保留）。CLH 源码核查特性等价：per-write flock + stale-fd 的 inode/dev 复核强制重开（源码 L496-519，与手写 `_resync_borrowed_fd` 同构）+ fork 检测（L295）+ 锁重试上限（L641）。验收 = 3 进程 × 200 行同参数 harness 对拍三轮全 PASS（`maxBytes=4096`/`backupCount=15` 强制轮转：600/600 行守恒、无撕裂、无重复行、备份 13~14 个）+ 降级阶梯实证（stub ImportError → 退 `RotatingFileHandler`）+ 四闸全绿（config-audit 三向、deps-check 85 pin 逐条一致 + `--app-layer` 14 pin、lint 基线 228→现值 224 减少放行、stages 四绿、canary 8/8 ALL-BIT-EXACT）；requirements 直接依赖区 +1 pin（84→85）、Dockerfile 应用层 pip 行同步 +1（13→14）——软降级 ≠ 免装：不进容器 pip 行 = 多进程日志安全静默退化；**portalocker 遗留 pin（此前全仓零 import）获得真实消费点**：CLH `Requires-Dist: portalocker>=2.6.0`，pin 3.2.0 满足，requirements 补身份注释勿删。**一处预判被证伪并当场修正**：换芯前以为锁文件沿用 `rag.log.lock`（被 `.gitignore` 的 `*.log.*` 覆盖、无需改）——实测 CLH 的 `getLockFilename` 对 `*.log` 日志**去掉扩展名**改用 `.__` 前缀（源码 L308-309：`file.log → .__file.lock`），产物 `.__rag.lock` 恰在 `*.log.*` 之外；.gitignore 补 `.__*.lock`（四闸跑 stages/canary 时即产生该文件，`git status` untracked 噪音当场复现）。
- **A13 引擎同源换芯 + 死码/无效逻辑清理 + 去重复审**（2026-11-17）：三批连做，全程零重算（stages 四绿、嵌入身份 `code=acecba7f3ca6` 未变）。**第 0 批 ST 换芯**：进程内 torch 备胎的手写实现段（AutoModel 手工前向 + autocast + 手写 tokenizer batch）换 sentence-transformers==3.4.1——服务端 infinity 的 torch 引擎本就是 ST 补丁版（SentenceTransformerPatched / CrossEncoderPatched），本地同库 = 两端同源，strip / CLS 池化 / L2 归一全是 ST 原生行为，「手写复刻对齐史」终结（复刻与原版之间永远存在漂移面，同库即无漂可谈；曾因尾部 `\n` 多一个 ▁ token 偏 ~0.003 cos 的探针漂移源不复存在，探针保留作回归钉）。`load_embedding_model`→`SentenceTransformer`（fp16 权重档由 `model_kwargs` torch_dtype 承载，`max_seq_length=512` 显式钉死——bge-m3 tokenizer 上限 8192 太宽，不钉会在超长输入与手写时代分叉）、`load_reranker_model`→`CrossEncoder`（`automodel_args`、`max_length=RERANK_MAX_LENGTH`）、`embed`→`model.encode(normalize_embeddings=True)`、`rerank_indices`→`predict(activation_fct=torch.nn.Identity())`（CrossEncoder 默认激活 nn.Sigmoid 单调不改序但**改分数展示**，旧口径是裸 logits 必须逐值同口径）；`_embed_batch`/autocast 随手工前向删除（fp16 权重下 autocast 本就幂等冗余），`rerank_indices` 签名收窄为 `(query, documents, model, top_k, batch_size)`（tokenizer/device/max_length 形参退役）。**数值对拍**（HEAD 旧手写 vs 新 ST，同进程双模块）：嵌入 8/8 句 cos=1.000000（含尾部换行探针与查询侧）、重排 top-k 顺序一致 7 分数 |Δ|=0.000000——逐值等价而非"看起来一样"。requirements +1 pin（85→86）、Dockerfile 应用层 +1（14→15）：ST 是 infinity-emb[torch] 的条件依赖（>=3.0.1,<4.0.0），不钉则容器「装当天最新」与本地漂，且 ST 主版本间 encode 行为有差异。**第 1 批死码/无效逻辑删除**（逐条实证）：`_embed_code_fingerprint`+`_EMBED_CODE_FINGERPRINT`（npz 缓存时代「改嵌入代码作废缓存」的指纹机，2026-11-10 嵌入服务化后零调用，且其源码清单里的 `_embed_batch` 已被换芯删除 → `globals().get` 返 None、`getsource` 抛 TypeError 被 except 吞 = 坏死静默死码）；`context_sources`（response 时代 steps 诊断行的行构造器，响应改 stream event 后零调用，活体替代 `_context_formatter`/`context_blocks`）；`embed_batch_size()`+`EMBED_BATCH_SIZE`/`_BATCH_RAW`+`RuntimeProfile.embed_batch`（批大小已按链路单点：构建走 `RAG_HTTP_EMBED_BATCH`、进程内 ST encode 用库默认；唯一消费者只剩 [profile] 日志一行，读数无行为影响）；`CHILD_MIN_TOKENS`（子块最小长度全仓零消费点，切分由 overlap+句界决定）；`INDEX_DEVICE`（自诞生起零消费，设备判定统一 `get_device`）；`INDEX_MIN_FREE_MB`（**幻影闸门**：2026-11-10 服务化后源码常量零消费，.env 的 2048 从服务化起就连着空气——写它只是心理安慰；且它曾在多轮 config-audit 存活，因 A 项 consumed 取自 env_* 解析调用、**「解析了但值零消费」的旋钮会被算作有消费点**——盲区已在 chatbot.py 审计块头成文，兜底习惯 = .env 每行配置写清它换来什么行为）。RETIRED_ENV_KEYS +4 具名退役。**AST 复扫（死码遮蔽效应）**：死函数 0、死常量 0。**第 2 批去重**：`_append_jsonl_row`（单轮/构建两台账落盘协议合一）、`_source_fingerprint`（分块指纹 / 嵌入 http 身份键两处 inspect 指纹共享内核，改后输出与改前**逐位相等** 888afa9b7f3ff2c8 / acecba7f3ca6——指纹机制重构不换键、零重建）、`get_device` 吞异常成全仓唯一设备入口（删 `_detect_build_device`，torch 缺失退 cpu 同款容错）、`_write_json_atomic`（文档缓存/chunks meta/index manifest/对拍凭证/评估报告 5 处 tmp+replace 原子写合一，半截 tmp 清理收进内核）、`tools/_stats_common.py`（双台账工具共享 env_get/load_rows/pct/fmt/run_cli——共用的是协议不是口径，聚合口径留在各工具；human/--json 输出与 HEAD **逐字节一致**）。**判定保留**（逐条理由）：`lexicon_fingerprint`↔`_lexicon_fingerprint_offline`（共享内核仅 2 行收尾，合并要拆在线/离线两态判据分叉）、env_int/env_float 四兄弟（具名 API 面）、`_get_embed`↔`_get_rerank`（5 行×2 懒加载）、Torch 后端壳/embedpairs 对拍基准（A12 架构语义翻案仍有效）、start.sh `_ensure_infinity`（只做进程编排，argv 委托 run-infinity，非重复实现）。**验收全闸**：config-audit 三向（消费面 326→325、.env 生效键 58→57）、deps-check 86 pin ✅、lint 基线 228→现值 **216**（F401×5/F841×1/RUF059×1 清理 + BLE001 121→119、S110 20→18）、stages 四绿、verify-build ✅、embedpairs 三侧复跑全绿（A/B 6/6 cos=1.000000、C 侧 min=0.997519、接收凭证落盘 EXIT=0）、canary 8/8 **ALL-BIT-EXACT**（检索结果与重构前逐位一致）。**同日续作**（复审残余项清零）：① **typer 三方考证落钉**——infinity-emb 0.0.76 声明 `typer>=0.12.5,<0.13` → 容器 fresh 安装必得 0.12.5，配套 base 层 click==8.1.8 是**承重钉**（typer 0.12.5 与 click 8.2 不兼容，typer 0.15.1 起才支持；故上句 click 漂移记档不追改、typer 也**绝不进 Dockerfile**——钉 0.16 会与该约束冲突炸构建）；本地 typer 0.16.0 是被 chromadb/deepeval/spacy/weasel 等无关同居包拉进全局环境的（违反 infinity-emb 声明约束共存，降级会弄坏它们），`infinity_emb --help` EXIT=0 + 8001 服务运行实证可用——typer 补钉 0.16.0（86→87 pin，deps-check 盯住本地漂移，防 infinity-emb 重装时被 pip 按声明约束静默降成 0.12.5 破坏 CLI）。② build_stats.py 的 SIM401 预存项清理（`buckets.get(stage, unknown)`，输出与改前**逐字节一致**）。③ lint 基线再生 228→**215**（改善收敛：F401×5/F841/RUF059/SIM401 全清，基线不再虚标已修复项）。**幻影旋钮扫描**（config-audit 盲区的机检补刀）：99 个 env 派生常量逐个归类引用语义（f-string/If.test/调用外层），死常量 0、「只剩日志读数」嫌疑 1 个（SOURCE_LABEL，实查为 `_context_head` 资料行标签真消费）——本轮删除的 4 键是全部幻影，无漏网。
- **A14 index 单例锁 → filelock（flock 内核）+ 外部化七项终裁**（2026-11-18）：**动机**：原手写锁（`O_CREAT|O_EXCL` + `pid/ps etime` 判活 + PID 复用判据 + TOCTOU 复核，~120 行）的全部复杂度都在解决一个自造问题——锁文件是持久状态，于是必须处理持有者已死、pid 被复用、接管窗口内两人都自认持锁。flock 是内核态锁：持有进程正常退出、崩溃、`kill -9` 均由内核自动释放，**“陈旧锁”这一状态根本不存在**，接管理由与竞态窗口随之消失。落地 = `FileLock(INDEX_LOCK_FILE, timeout=0)`：抢不到抛 `Timeout` → 维持原 `RuntimeError` fail-fast 文案（不等待、不跳过）；锁内容只写 `pid 起始时刻` 供报错展示（flock 查不到持有者 pid；filelock 打开锁文件用 `O_TRUNC`，失败路径的内容已被清空，故标记在 acquire **前**读取）；`release` 清空标记后只 close **不 unlink**（删除会让后来者锁到新 inode = 互斥失效；flock 也只能释放自己的锁，原“只删自己那份”的判据整体退役）。**验收**：双进程 harness — A 持锁 → B `REFUSED 0.000s` 且报错含 A 的 pid → `kill -9` A → C `ACQUIRED 0.000s`（无陈旧锁接管等待）→ release 后 D 可再取、锁文件保持空内容；真实 `python chatbot.py sparse` 全量冒烟（21255 条 4.9s，词表指纹 `d491515c19757aac` 与 manifest 一致）；四闸全绿 = config-audit 4✅（消费面 325 / .env 57）、deps-check 87 pin ✅ + `--app-layer` 16 pin（仅 click 8.1.8 本地不符，预期）、lint 基线 215→**212**（DTZ005 5→3、PLW1510 8→7 随死码删除自然收敛，显式 `--regen`）、stages 四绿（`3502968fe6f7039e` / `code=acecba7f3ca6` / 21255）。锁代码不在任何指纹单元内，换锁零重建。**依赖面**：filelock==3.18.0 本就在闭包区（huggingface_hub 传递），按“直接 import 就显式钉”上移直接区（pin 总数 87 不变，闭包 66→65），Dockerfile 应用层同步补装（15→16 pin）。**同轮外部化终裁**（逐项实证后维持现方案）：指纹（pycodehash/dirhash/blake3 对 997 篇全 .txt 语料无收益，保持 hashlib+inspect）、原子写（atomicwrites 2018 停更，保持 os.replace；要持久性另加 fsync）、台账（JSONL+stdlib 口径正确，DuckDB 仅作将来分析升级条件项）、RRF（服务端 `FusionQuery("rrf")` 即最优）、父块去重（9 行业务口径，more-itertools/toolz 负收益）、上下文装配（Jinja2/ElementTree 对 f-string+quoteattr 负收益）。
- **A15 构建期向量缓存（内容哈希 → 稠密向量）**（2026-11-19）：**根因**：稠密向量供给只有两条路——clone（要求整库切分/词表/身份全同）与全量 HTTP；语料改一个字 clone 闸门就整体失配，21255 条全部重算。缓存把「位置式重建」解耦成「按文本取向量」：键 = `sha256(epoch \0 _index_text)`，epoch = `content_key|code_key|dtype|dim`（换模型/升 infinity/改嵌入客户端/切精度必换代）；键里**刻意不放** chunk_id/source/build_id/chunk_fingerprint（放任何一个，改名/重跑 process 就整库 miss）。**接线**：clone 闸门拒绝后开缓存 → 全量算键 → 批量查（500/批，避开 SQLite 变量上限）→ 按位置回填矩阵 → 未命中文本**全库去重**后按 `RAG_HTTP_EMBED_BATCH` 补算，每批即时落盘（中途被杀也能复用已算部分）；`vectors_source` 新增 `hybrid`，`reuse_points/recompute_points` 改为缓存命中/实际补算。**失败哲学**：stdlib sqlite3（WAL + busy_timeout，与 chunks.db 同范式，不引入 diskcache/Redis），坏库改名 `.corrupt-<ts>` 重建、只读/写失败一次性告警后停用、长度不符/NaN 行按 miss——缓存只加速不背书正确性，绝不挡构建。**回收**：成功写完清单后先 `prune`（续命本次语料键，删同代已消失文本，防整库重切分后缓存按代翻倍）再 `gc`（删非当前 epoch + VACUUM）；失败半截不回收。**验收**：纯本地 12 项单测（写入/读回逐位相等、坏行/坏库/只读降级、prune/gc 幂等）+ 小语料独立集 e2e 四场景（首建 http；语料不动全命中且向量逐位相等；改一篇只补算 1 条、未变文档逐位相等；`RAG_VECTOR_CACHE=0` 回到全量 HTTP），台账 `vector_epoch` 可复述缓存代；lint 212 不增。**盲区（承重说明）**：epoch 里的 `dtype` 是客户端推导值而非服务端实读，精度混用盲区与 clone 相同，最终 backstop 仍是 `embedpairs` 对拍。`.dockerignore` 排除缓存文件（本机可重建，不进镜像/构建上下文）。
- **A16 检索/生成分段耗时 → 轮末回溯 span 树 + metrics**（2026-11-19）：**分段**：`hybrid_search(..., timing=)` 记 `gate/recall(.embed/.dense/.sparse/.dual)/fuse/rerank/total`（`perf_counter` 绝对秒，查询缓存命中补 `cache_hit`）；`run_turn` 统一换算成「相对本轮起点的秒」写进台账 `phases`（`rewrite/retrieve/retrieve.*/plan/generate/generate.prefill/generate.decode`），TTFT 口径不变（生成请求发出→首正文 chunk）。**OTel**：不定 live span（`run_turn` 是 generator，Stop 走 GeneratorExit，硬包要整体缩进改写且"未完成轮不落台账"），改为轮末按 `phases` 回溯构造 `rag.turn` 整棵树：子 span 父子关系取 `parent` 字段、起止时间与台账同源，不在 emit 侧二次计时。**metrics**：同一份 fields/phases 发 `rag.turn.count`（status/done_reason）/`rag.turn.duration`/`rag.phase.duration`（phase 低基数标签）/`rag.turn.ttft`/`rag.turn.tps`/`rag.turn.prompt_tokens_est`；端点默认由 traces 端点派生（路径末段 `traces`→`metrics`、query/fragment 保留），末段不认识时不猜（需显式 `RAG_OTLP_METRICS_ENDPOINT`），`RAG_OTLP_METRICS=0` 单独关；traces/metrics 各自懒初始化、各自 atexit flush，任一路失败只告警。**验收**：真实检索 harness（假生成）——`retrieval_elapsed` 与 `retrieve` 段墙钟相等，所有子段落在父段区间内；InMemory 导出器 harness——11 个子 span 的父子关系/时间包络/时长与 phases 逐段一致，6 个 metric 各 1 条、phase 标签覆盖全部 11 个阶段。零配置时 trace/metrics 都是零成本 no-op。
- **A18 图谱第三路（Kùzu 嵌入式）与实体挖掘清洗**（2026-11-26）：**实装**：图库从自写 sqlite+HTTP 服务迁移到 Kùzu 单文件 `artifacts/graph.kuzu`（build `c5034714`：1422 实体 / 30057 提及 / 5954 关系 / 41 社区），检索链路固定为 `dense + sparse + graph` 三路客户端 `weighted_rrf`，`GRAPH_WEIGHT=0.45` 保守起步；`graph-build` 只读 `chunks.db`、全量约 3 秒。**挖掘清洗**：自动实体从 848 个噪声压到 474 个（Top 实体：中国共产党 2455 / 国民党 1629 / 抗日战争 1144 / 毛泽东 1138 / 蒋介石 997），三层过滤（正则判形态、频次判实体、清洗词表判非词）+ 简称并回宿主（`少奇`→`刘少奇`）。**指纹**：`_graph_code_fp()` 哈希源码 + 全部纯数据 `_GRAPH_*` 常量值，改词表即换代；`_KuzuGraphBackend.open()` 双读校验 version/chunk/aliases/code，缺图/异代返回 None → `_graph_backend()` 抛 `GraphUnavailableError` → `RAGEngine` 构造期 fail-closed（三层已实证）。**消融开关**：`evaluate --no-graph` 真正跳过图通道（`graph 0ms`、不加载图库），修掉了旧实现里 `_async_graph_rank` 取全局单例导致假消融的 bug。**评估证据**：live 集 22 条 `--no-graph` 全量有效（chunks@10 recall 0.5238 / MRR 0.4762，parents@10 recall 0.9000，sources@10 recall 0.9545，0 失败）；`--graph` 臂因本机 8GB 内存下 infinity（bge-m3 + bge-reranker fp32 ≈ 6.3GB）被系统换页/SIGKILL，仅 18/22 有效（parents@10 recall 1.0000 / MRR 0.8203，sources@10 recall 0.9444，无数量级伤害）——**严格 A/B 未完成，权重保持 0.45，换大内存机补跑**。单查询图扩展耗时 2-292ms，远低于一次嵌入/重排调用。
- **A17 Contextual Retrieval 第一档 A2（父块内前文 120 字）**（2026-11-19）：**规则**：子块 `contextual_text` = 同一父块内紧邻的、最多 120 字前文 + `child_text`；父块首块（offset=0）不加前缀，**绝不跨父块硬拼**（混入另一主题的句子会让召回变好只是巧合）。`_index_text` 是稠密/稀疏/向量缓存键的唯一来源，`rerank_text_for` 取 `contextual_text`，两处自动同源；生成装配读 `parent_text`，前缀不会泄进答案/引用。**指纹**：`RAG_CONTEXTUAL_PREFIX_CHARS`（默认 120，0=关闭）+ 规则函数 `_contextual_text` 都进切分指纹——切换值 = 换一代分块，两代产物不混用；旧文档缓存按指纹自然失配、向量缓存按文本键自然区分（前缀变了就是新文本）。**验收**：真实 process harness——长文 10 父块/50 子块，40 个带前缀；逐块断言前缀逐字来自同一父块、≤120 字、首块无前缀、定位在 overlap 下单调；关闭态 50 块 `contextual_text == child_text`；两种口径指纹不同。**评估约束**：`evalsets/live.sample.jsonl` 仅 2 条，暂不足以判定收益，A/B 需先扩样；对比时固定重排字段（两臂都走 `contextual_text`），并分别构建两代产物（`RAG_CONTEXTUAL_PREFIX_CHARS=0/120` + 独立 artifacts）。
- **检索读数非确定的两层噪声（2026-11-11 深反思发现）**：evaluate 连跑读数会漂——**(a) 服务端 RRF tie 决序**：Qdrant Query API 融合对并列 RRF 分（两文档各在一路 prefetch 同名次，归一化分逐位相等，实测 `0.5/0.5`）的排序不稳定，同进程连跑可互换 top1/top2（multi_turn lineno1 实测 3 连跑名次 2/2/1 交替，互换对为真值/非真值 → sources 层宏 mrr/ndcg ±0.02 级抖）；排除链 = embed 4 次逐位全等（差 0）→ 稠密路 8 次逐位全等 → 融合调用 tie 互换实锤 → 客户端 RRF 连跑两次全平（客户端按"首通道先见序"决并列 = 确定）。**(b) Qdrant 状态面偏移**：lineno9 跨天名次 3→4 但状态内三连跑全稳——tie 解释不了状态内稳定，应是 Qdrant 内部状态（如 segment 合并）改变固有名次，机制未深究。**影响与对策**：在线无感（互换文档都在最前）；**读数级对拍必须 `RAG_SERVER_FUSION=0`**（或把 tie 互换视为等价）；(b) 层在旧路径下同样存在——跨天对拍要么在同一状态窗口内完成，要么先跑已知金查询校准 Qdrant 状态再比；D1 当年"四组对拍全平"未踩抖动、结论仍成立，但"检索逐字节确定"这一对拍前提自此成文——今后任何读数对拍遇漂移，先分路定位（embed→单通道→融合）再定性，勿直接判回归。
- **D7 8G 性能定档 C + 质量优先**（2026-11-24 用户拍板）：实测 `num_batch` 512/1024/2048 = 560/560/562 tok/s（无效）；Ollama 常驻 37.6s/轮 vs 每轮卸载 29.6s/轮（后者含前缀缓存假象，真实仍在 30~40s）；内存账 = OS ~2.5G + 用户应用 ~2.4G + 双栈 6.75G > 8G，**双栈同驻不可能**。决策 C = 接受 8G 档 20~50s 首字为硬件预期，不采用关 thinking / 缩 top_k / 缩窗口等质量换速度档位。已落地的零质量收益：回答后空闲预热（`RAG_POSTWARM=1`、12s，实测 34.5s→23.2s，-33%；新轮开始自动作废、Stop 不排），以及进程级查询缓存/生成并行预热/换页与正文首字台账。
- **D8 `RAG_RERANK_MAX_LENGTH` 退役**（2026-11-24）：infinity `/rerank` 契约没有 `max_length` 字段（只吃 query/documents/top_n），该键在现行 http 生产链路上从未生效；配置项删除并进 `RETIRED_ENV_KEYS`（残留会具名报错），进程内 torch 备胎沿用固定 384（`RERANK_MAX_LENGTH` 常量），不再保留"配了却不生效"的旋钮。
- **D9 supervisord 外部实例复用边界**（2026-11-24 选 A）：端口预检命中外部 qdrant/ollama 时 program 打印复用并退出，外部实例若消失需手动重启（probe 只等启动期就绪）。接受该边界：本地日常以 `./start.sh` 为唯一入口，supervisord 主要服务容器；不恢复"外部实例哨兵"。
- **A19 发布链路 P1-7a 应用层真构建**（2026-11-26）：官方 base 仓库 `mshub-registry...` 当日 TCP 443 超时，无法 `FROM` 生产 base；改用本机 `rag-chatbot:latest` 合成 base（仅验证用临时 Dockerfile：补 `chunks.db`/`gen_tokenizer`、`verify-build` 期只读 bind mount 宿主 `models`、arm64 补 `build-essential` 编译 `pytrec-eval-terrier`——四处均不进生产 Dockerfile）完成一次真实 `docker buildx build`：`deps-check --app-layer` 21 pin 逐条一致、`storage_pack` 18 分片 `cat|tar` 重组 + `sha256sum -c` 全过、`graph.kuzu` 还原可读、`verify-build` 分块/模型/词表/Graph 指纹全同代（1422 实体 / 5954 关系 / 41 社区）。**暴露并修复两个隐式依赖**（base 碰巧有 ≠ 应用层可依赖）：`semantic-text-splitter==0.33.0`（切分指纹显式记录其版本，base 版本不同即 verify-build 红）、`pyahocorasick==2.3.1`（Graph 实体自动机，缺包 `_KuzuGraphBackend.open()` 直接 ImportError）；两条进 Dockerfile 应用层 pip 行。**未完成**：生产 x86_64 base 构建待仓库可达后由 `bash tools/ms_release.sh` 补跑（合成 base 是 arm64，不能替代 x86_64 wheel/ABI 验证）；完整证据 `docs/reviews/p1-7a-docker-verify-2026-11-26.md`。

### 10.3 故障矩阵（组件 × 当前行为，全部已取证）

| 组件 / 故障 | 现行为 | 凭据 |
|---|---|---|
| Qdrant 未起 / 崩 | 指纹与词表闸门 fail-closed 拒检索；supervisord 按 `autorestart` 退避重启 | 闸门 + `supervisord.conf` |
| Ollama 连不上 | connect 10s → `EVENT_ERROR`，本轮不入历史 | `stream_chat` |
| Ollama HTTP 5xx | 非 200 → `EVENT_ERROR HTTP xx`；流中 error 字段 → `[Ollama] …` | `stream_chat` |
| Ollama 卡死 | `RAG_STREAM_READ_TIMEOUT`（默认 300s）与 `RAG_TURN_TIMEOUT`（默认 1800s）；均 0 = 不限（"只能手动停止"是显式代价） | `stream_chat` docstring |
| 内存触线 95% | 生成中每次采样 → `EVENT_ERROR` 中止本轮（与"停止生成"同效） | `_mem_over_line` |
| http 嵌入/重排服务故障 | `_model_http_json` 三重合同 + 嵌入三条校验（条数/模型名/维度）→ `RuntimeError` 整轮失败，`st.error` + 不入历史，**无降级**（有意 fail-closed）；`RAG_MODEL_HTTP_TIMEOUT=60s` | `_model_http_json` |
| infinity boot 未就绪 | 两段式探测 → fail-closed 容器退出交平台重启 | `probe` |
| 应用进程崩 | supervisord 就地重启（autorestart） | `supervisord.conf` |

### 10.4 A1 多轮检索改写：已实装（默认关）

- **上限收益量化**（`--compare-rewrite`，2026-11-10，20 条手标指代题 raw 与 gold 各跑一遍）：ΔRecall@5 来源层 **+0.45~0.55**、父块层 +0.30~0.40、块层 +0.20~0.25（真重排自行补偿一部分但仍显著）；"改写零收益"样本仅 6~8/20。
- **实现**：`rewrite_query`（`run_turn` 检索前置）——仅 `RAG_REWRITE=1` 且 history>0 触发（首轮零开销）；最近 `RAG_REWRITE_MAX_TURNS` 轮 + 本轮问交生成模型一次性小请求（温度 0、`num_predict` 封顶、think 关），产出独立完整查询再进 `hybrid_search`；**失败崩了 / 空输出 → 退回原词继续检索**（只告警，永不阻断本轮）；端到端冒烟：指代查询正确改写且首条来源命中（warm ≈1.4s，冷首载一次 ≈4.9s）。
- **台账/事件**：`turns.jsonl` 加 `rewrite_used / rewrite_ms / rewrite_chars`；`retrieval` 事件带 `rewrite` 元。
- **启用**：**留库存定档（2026-11-10）：默认 0**——`.env` 置 `RAG_REWRITE=1` 随时通电；想到它的时机 = 真实多轮使用里出现"指代问题召回很差"的体感时，可先 `evaluate --evalset evalsets/multi_turn.sample.jsonl --compare-rewrite` 复核收益再开。

### 10.5 显式不做与缓发（随 §9/§10.4 定档，重议条件见各行）

- **B1 会话持久化（缓发，2026-11-10 定档暂不做）**：聊天历史在 `st.session_state`（进程内存）——刷新页面/重启进程即清零，重启后还需重登；自用可接受。**触发信号：服务给他人日常使用或重启频繁时**，方案为按登录 ID 落盘（半天量级）。**部署态补记（2026-11-14）**：FC 每 1800s 强杀重启（§7/§10.2-C4）→"重启频繁"这一触发条件在部署态名义上已满足，"自用可接受"实为接受每 30 分钟多轮上下文清零；且登录门现 `RAG_LOGIN_ENABLED=0`（代码缺省 `True`）——"按登录 ID 落盘"的身份前提当前不在，真触发时需先补身份（匿名 cookie id 或先开登录门）。
- **B4 数据面**：无文档级权限（全库对登录者可见；登录门关 `RAG_LOGIN_ENABLED=0` 时即对任何访客可见，公网部署需复核）、无限流（`OLLAMA_NUM_PARALLEL` 与内存是闸门）、语料正文不做提示词注入防护——三者与配额/多租户一道"有意不做"。
- **B5 日志留存（2026-11-14 实测更正，原条目描述失实）**：主链路 `log()` 调用**不落用户提问与检索正文**——`rag.log` 只有运行事件与计数（模型服务/检索分段耗时、事件码、告警行），`turns.jsonl` 只有指标与时间戳（`ttft_s`/`tps`/`rewrite_ms` 等 23 字段（含 `phases` 分段耗时），`answer_chars` 是计数非文本）；仍落登录审计：手机号**只落尾号**（`phone=***…`，`_login_register`）、IP/xff/UA 原样。10MB×3 轮转，未做脱敏/期限约定，自用可接受。
- **排队 / 账号隔离 / 多租户**：§9"内存是唯一闸门"的背面，全是有意不做。

### 10.6 触发制（记档不排期）

- **C1 索引增长**：HNSW/量化/mmap 全走默认，上量再测再定量。
- **C2 语料格式**：**已终裁 docling（§10.2-D6）**——触发（真来 pdf/docx 语料）即装即接，解析器版本入指纹链。
- **C3 查询级缓存**：**已落地（§10.2-D2，默认开）**——`RAG_QUERY_CACHE_TTL=0` 一键回收；`turns.jsonl` 复查命中率与收益后重议。
- **C5 上下文高级形态**（摘要压缩/选择性保留）：淘汰式够用，不做。
- **开关档案**：`RAG_REWRITE=0` 留库存（§10.4）；`RAG_TURN_STATS=1` 常开（§10.2-A2）；`RAG_SERVER_FUSION=1`（§10.2-D1，0=恒走旧路径）；`RAG_VECTOR_CACHE=1`（§10.2-A15，0=全量 HTTP）；`RAG_CONTEXTUAL_PREFIX_CHARS=120`（§10.2-A17，0=关闭）；`RAG_OTLP_ENDPOINT` 未设 = 观测零成本 no-op（§10.2-D3/A16）。
- **D5 配置校验**：**已落地（§10.2-D5，2026-11-11）**——`env_int`/`env_float` 换 pydantic TypeAdapter 内核（pydantic-settings 家族），签名/文案逐字节不变、69 case 行为矩阵对拍全平；BaseSettings 组模型 = 触发制（.env 键位散点手写依旧够用）。
