# ── 单容器 ModelScope 镜像：预构建 base（重/不常变）+ 应用与可变数据层（轻/常变）──
# base 镜像 tag：
#   mshub-registry.cn-zhangjiakou.cr.aliyuncs.com/modelscope-repo/independent-service:366944-7e8f3a80-2026-10-28-22-16-27
#
# 分层定案（2026-10-31，指纹事故后的根治结构）：
#   · base 只承载"重且不常变"的东西：ollama/qdrant 二进制、python 依赖、双检索模型权重、
#     生成模型 GGUF。要换这些才重烤一次 base（或换 BASE_IMAGE），日常发布不重跑重层。
#   · 可变数据（storage/ 索引、corpus/、lexicon/、qdrant_config/、artifacts/index_manifest.json
#     与同代的 artifacts/chunks.meta.json）与**同一份**应用文件（.env/start.sh/chatbot.py/池化
#     元文件）在应用层一起 COPY：仓库即唯一事实源，数据不可能再落后于应用。
#   · 构建期最后一步 `chatbot.py verify-build` fail-fast：清单指纹 ≠ 容器内现算指纹就构建失败。
#
# 事故由来（2026-10-31 远程 ModelScope 实证）：base（提交 7e8f3a8，10-28）烤进旧
# storage/artifacts/corpus/lexicon；应用层只换 .env/start.sh/chatbot.py/1_Pooling，数据永远
# 停在 base 的旧快照。本地 10-31 加入 models/bge-m3/1_Pooling/config.json 后切分配置指纹变化，
# 远程启动期分块指纹 索引=923236fe7e4acc7c / 当前=3502968fe6f7039e 不一致，检索闸门 fail-closed。
ARG BASE_IMAGE=mshub-registry.cn-zhangjiakou.cr.aliyuncs.com/modelscope-repo/independent-service:366944-7e8f3a80-2026-10-28-22-16-27
FROM ${BASE_IMAGE}

WORKDIR /app

# ── 部署环境覆写（2026-11-01，2026-11-22 复核）：容器是纯 CPU（2vCPU），查询侧 fp16
#    没有算力收益（反而多一层 fp16↔fp32 转换开销、个别算子未实现的风险）。.env 与这里
#    同为 float32（.env:367 落定）；conf 载荷 `set -a; . ./.env` 让 .env 覆盖继承环境
#    （.env 是唯一事实源），ENV 只是裸跑/兜底值。两端差异只剩本地 device=auto。
ENV RAG_INFINITY_DTYPE=float32
# ── 容器专属运行参数（.env 未设这些键，故 ENV 生效；conf 里 .env 优先于 ENV）──
#   RAG_APP_PORT/RAG_BIND_ADDRESS：平台暴露 7860，Streamlit 监听全部网卡（本地缺省
#     8501/127.0.0.1，见 chatbot.py APP_PORT 与 cmd_serve）。
#   QDRANT_BIN：base 镜像里 qdrant 二进制的绝对路径（本地缺省 .bin/qdrant/qdrant）。
#   OLLAMA_MODELS：base 镜像烤入权重的目录；KEEP_ALIVE=-1 常驻、NUM_PARALLEL=1 /
#     MAX_LOADED_MODELS=1 防 2vCPU/8G 被多模型并发打爆（与 2026-11-01 预热教训配套）。
#   PYTHONUNBUFFERED：probe 的 `🔧 分块指纹` 行必须即时进容器 stdout（ms_release 300s 契约）。
ENV RAG_APP_PORT=7860 RAG_BIND_ADDRESS=0.0.0.0 QDRANT_BIN=/usr/local/bin/qdrant OLLAMA_MODELS=/mnt/workspace/ollama_models OLLAMA_KEEP_ALIVE=-1 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 PYTHONUNBUFFERED=1

# http 后端依赖，一句话三块：
#   ① [torch,server]=infinity 引擎+HTTP 面板（typer<0.13 钉死 → 配套 click==8.1.8 防
#      未来 base 重建时 pip 现解 newer click 与 typer 0.12.5 CLI 解析不兼容
#      TypeError "Secondary flag is not valid for non-boolean flag"，2026-10-31 cage 实证）
#   ② optimum==1.22.0：bge-m3 走 torch 引擎时 EngineArgs.bettertransformer 默认 True，
#      acceleration.py:46 解引用 BetterTransformerManager；该符号属 optimum 可选 extra
#      （不在 [torch,server] 里），容器缺它 → NameError rc=3 启动即崩 + 30s 循环
#      （2026-10-31 cage 全量 traceback 实证：transformer/embedder/sentence_transformer.py:62
#      → acceleration.py:46）。1.22.0 = 本地实证组合的同版本。
#   ③ psutil：内存熔断（RAG_MEM_GUARD=1）的水位口径；torch==2.7.1 与 base 同版本锁死
#      防 pip 现解漂移。版本 = 本地实测组合 0.0.76。
# ⚠️ 这一行是单行 exec-form JSON 数组，**不能跨行续写**：魔搭 dockerfile parser 会把续行当成
#    独立指令（2026-10-31 23:27 场 parse error line 20 实证）。以下所有 RUN 同此约束。
#    2026-11-14 远程实证：香港 runner 拉 aliyun 镜像会抖（三轮证据：12min 慢速下载→
#    33s ReadTimeout→127s 流中读停滞，--retries 救不了流中卡死——pip 只重试连接建立
#    不重试流中读）→ ①--retries 10 --timeout 120 扛一次性抖动 ②索引换 pypi.org
#    （Fastly CDN 对香港直连；钉值全是公共包、torch 已 satisfied 不下载 → 产物与
#    aliyun 完全等价，只换链路质量）。裸值 "10"/"120" 不含 == 不进 deps-check 对账。
#    构建机无跨构建缓存（多轮 0 CACHED），每轮都真跑这行。
RUN ["pip", "install", "--no-cache-dir", "--retries", "10", "--timeout", "120", "-i", "https://pypi.org/simple", "infinity-emb[torch,server]==0.0.76", "psutil==7.0.0", "torch==2.7.1", "optimum==1.22.0", "click==8.1.8", "kuzu==0.11.3", "supervisor==4.3.0"]

# ── 应用文件层（必须在 pip RUN 之后）：改 .env / chatbot.py / start.sh 不该让上面这条
#    16min 级的依赖层缓存失效。2026-10-31 复核：旧顺序把 COPY .env/start.sh/chatbot.py
#    放在 pip 之前，任何代码改动都会重装依赖；数据层本来就在 pip 之后，本次把应用文件也
#    挪过来，日常发布 = 只重打「应用层 → 数据层 → verify-build」三层。──
COPY .env /app/.env
COPY start.sh /app/start.sh
COPY chatbot.py /app/chatbot.py
# 进程编排入口（2026-11-22 服务代码归零）：chatbot.py all / run-* 已删除，容器改为
# supervisord 直接托管 qdrant/ollama/probe/app/infinity 五个 program（argv 全在 conf 里；
# probe 非 0 退出即 SIGTERM supervisord 退役容器）。
COPY supervisord.conf /app/supervisord.conf
# supervisord 内部日志目录：git 不跟踪空目录，/app/artifacts 里只有上面 COPY 的几个文件；
# 不建则 supervisord 启动即拒启（2026-11-27 远程 DeployFailed 实证：
# "The directory named as part of the path /app/artifacts/logs/supervisord-main.log
# does not exist"）。本地 ./start.sh 会在启动前 mkdir，容器没有这层封装，必须显式建。
RUN ["mkdir", "-p", "/app/artifacts/logs"]
# Dockerfile 本体进镜像（2026-11-12 A4/A9）：① deps-check --app-layer 的 pin 唯一
# 真相就是本文件（清单现场从它解析），没有它容器内自检无从对账；② 运行期排障时
# 镜像自带"自己是怎么构建的"配方（base tag/pip 钉值都在），不再依赖构建机留档。
COPY Dockerfile /app/Dockerfile
# base 烤入层（10-28）的 bge-m3 缺 ST 池化元文件——modules.json 要求 1_Pooling/config.json，
# 缺了 infinity 的 ST 引擎把模型路径当 HF repo id → HFValidationError，rc=3 启动即崩
# （2026-10-31 本地实证）。应用层补 191B；将来重层换 base 时此覆盖幂等可留。
COPY models/bge-m3/1_Pooling/config.json /app/models/bge-m3/1_Pooling/config.json

# ── 2026-11-11 组件解耦新增依赖（轻、纯 py，自建小 pip 层：只失效本层）──────────
# cachetools = 查询级缓存（D2）；opentelemetry 全家 = OTLP 观测（D3，必须 api/sdk 同
# 版本锁齐——混版直接 import 崩，2026-11-10 本机实证）；pydantic-settings = 配置校验
# （D5，本地现役 2.14.1 已随传递闭包在场，显式化）；ir_measures/pytrec-eval-terrier
# = evaluate 计分内核（TREC 官方 trec_eval，manylinux cp310 wheel 有、无需 gcc）；
# scipy 显式锁 = pytrec 的传递依赖，不点名则容器装"构建当天最新"，与本地 1.15.3 漂。
# filelock（2026-11-18）= index/sparse 单例锁（chatbot.py 顶部直接 import；base 的
# huggingface_hub 链本会装，显式钉防解析漂移）；ollama（2026-11-22 B3）= 生成侧官方
# SDK（stream_chat 用它替代自写 NDJSON 解析；0.6.3 = 本地实证版本，依赖 httpx 0.28）。
# semantic-text-splitter（2026-11-26）= 切分指纹**显式记录其版本**（_chunking_config_fingerprint
# 的 splitter 字段）；base 里的版本若与建索引时不同，容器现算指纹必≠清单、verify-build
# 直接红——必须应用层显式钉成与本地同版。pyahocorasick（2026-11-26）= Graph Kùzu 实体
# 匹配自动机（必选第三路；base 可能没有，缺了 verify-build [G] 直接 ModuleNotFoundError）。
# 缺装时代码各自软降级（缓存退场/观测退场；evaluate 容器内跑会 ImportError；锁缺包则
# index/sparse 启动即 ImportError），装齐 = 容器与本地功能对等，不等的话容器悄悄少能力
# 还难发现。
# ⚠️ 单行 exec-form JSON 数组不能跨行续写（魔搭 parser 把续行当独立指令，见上）。
RUN ["pip", "install", "--no-cache-dir", "--retries", "10", "--timeout", "120", "-i", "https://pypi.org/simple", "cachetools==7.1.4", "pydantic-settings==2.14.1", "opentelemetry-api==1.42.1", "opentelemetry-sdk==1.42.1", "opentelemetry-exporter-otlp-proto-http==1.42.1", "ir_measures==0.4.3", "pytrec-eval-terrier==0.5.11", "scipy==1.15.3", "concurrent-log-handler==0.9.31", "sentence-transformers==3.4.1", "filelock==3.18.0", "ollama==0.6.3", "semantic-text-splitter==0.33.0", "pyahocorasick==2.3.1"]

# ── 应用层依赖自检（2026-11-12 audit A4）：两行 pip 装完立刻对账，任何一行钉的版本
#    ≠ 实装版本（镜像源劫持/解析漂移/单行笔误）当场构建失败，不等运行期炸在启动日志里。
#    --app-layer = 只对账本文件应用层 RUN 行自己装的 pin（清单由 deps-check 现场从
#    /app/Dockerfile 解析 —— 本文件已在应用文件层 COPY 进镜像，Dockerfile 是唯一
#    真相，chatbot.py 不复制第二份，改行即自动跟随）；base 层钉的版本是镜像快照、
#    不归应用层管（换 base 才重对齐，见文件头分层定案）。
# ⚠️ 单行 exec-form JSON 数组不能跨行续写（魔搭 parser 把续行当独立指令，见上）。
RUN ["python", "chatbot.py", "deps-check", "--app-layer"]

# ── 可变数据层（必须放在 pip RUN 之后：改数据只失效本层+verify 层，不重跑 16min 级依赖层）──
# 先删 base 里的旧快照再 COPY：COPY 目录是 merge 语义（只覆盖同名文件，不删除源端没有的文件）。
# 不删的后果：base 旧 collection 的 segment/raft 状态与新 collection 混在同一个 /app/storage
# （同一集合目录名合并后可能读到旧 segment），已从语料删掉的 txt 也会留在 /app/corpus，
# 于是容器内现算的语料/分块指纹与 manifest 永远对不上——正是 923/350 事故的形态。
# chunks.db/chunks.json 一并删：容器按设计只读 chunks.meta.json（chunks.db 是本地
# process/graph-build 的 86MB 中间库，chunks.json 是已退役的 61MB 旧派生）；base 若
# 恰好带过旧库，留着会让 chunks_meta_read() 优先读到旧指纹（2026-11-27 复盘加固）。
RUN ["rm", "-rf", "/app/storage", "/app/corpus", "/app/lexicon", "/app/artifacts/chunks.db", "/app/artifacts/chunks.json"]
COPY storage /app/storage
# ── 大文件分片重组（2026-11-14，2026-11-24 扩到 Graph）：魔搭收紧「非 LFS 单文件
#    >10MiB 拒收」（pre-receive tree_limits_v1；2026-11-01 的 18400f9 还能带 39MiB
#    matrix.dat 过闸，两周内收紧，且 hook 的 offending 名单只列前 4 个——本代 >10MiB
#    入仓文件实为 10 个）。storage 下大文件（dense matrix 83MB + 9 个 qdrant 预分配的
#    32MiB mmap 页）与 Graph 必选资产 artifacts/graph.kuzu（~15MB）不再直接入树，改由
#    storage_pack/ 分片携带（9MiB×N 普通对象，零 LFS 依赖——不赌构建机是否装 git-lfs）：
#    cat 分片重组 tar 流 → sha256 对 manifest 逐文件校验 → 删 pack。
#    分片由 tools/pack_big_storage.sh 生成并做本地 round-trip 自测；ms_release.sh
#    preflight④ 校验 pack 与磁盘同代（路径集合 + sha256）。已知代价：pack COPY 层
#    ~386MB 在 rm 后仍占一层（docker 分层语义），镜像比整 COPY 方案重 ~386MB。
# ⚠️ 单行 exec-form JSON 数组不能跨行续写（魔搭 parser 把续行当独立指令，见上）。
COPY storage_pack /app/storage_pack
RUN ["sh", "-c", "if ls /app/storage_pack/blob-* >/dev/null 2>&1; then cat /app/storage_pack/blob-* | tar -x -f - -C /app && sha256sum -c --quiet storage_pack/manifest.txt; fi; rm -rf /app/storage_pack"]
# 补空 wal/ 目录：**Qdrant 1.19.1 启动必需**。git 不跟踪空目录，且 .dockerignore 排除了
# wal 大文件（closed-*/open-*）→ 不补的话镜像里的 collection shard 没有 wal/ 目录，Qdrant
# 启动直接 panic 退出 rc=101："Can't init WAL: NotFound ... /wal"（2026-10-31 远程
# DeployFailed 真因；已用 qdrant/qdrant:v1.19.1 容器 + 同一份 storage 精确复现，空目录即可，
# WAL 内容不需要进镜像 —— 正常 stop 时已 flush 到 segment）。verify-build 会复核这些目录。
RUN ["python", "-c", "import glob,os; [os.makedirs(p+'/wal', exist_ok=True) for p in glob.glob('/app/storage/collections/*/*') if os.path.isdir(p)]"]
COPY corpus /app/corpus
COPY lexicon /app/lexicon
COPY qdrant_config /app/qdrant_config
# 同代 chunks.meta.json（98KB，git 白名单内）：verify-build 的 E 项在 /app/artifacts/chunks.meta.json
# 存在时要求其 fingerprint == manifest.chunk_fingerprint。**必须 COPY**——base（10-28 快照）里
# 那份旧 meta 的分块指纹是 923…，不覆盖就会让"两代产物混进同一镜像"的检查假失败；同时让镜像内
# 排障能看到与索引同代的 meta。chunks.json（64MB）仍不进镜像，它只服务本地重建，verify-build 不读。
# 注意：只覆盖这两个小文件，/app/artifacts 不做 rm —— base 的 gen_tokenizer 等仍要复用。
COPY artifacts/chunks.meta.json /app/artifacts/chunks.meta.json
# Graph 必选资产（2026-11-22）：graph_manifest.json（小文件，入树）+ graph.kuzu（~15MB，
# >10MiB 且被 .gitignore 忽略，不能直接入树——由上面的 storage_pack 分片携带并在 /app
# 原位还原）。这里只 COPY manifest；graph.kuzu 由 pack 的 tar -x -C /app 落到同目录。
# 缺图/不同代 verify-build 会在构建期拦下（[G] fail-closed）。
COPY artifacts/graph_manifest.json /app/artifacts/graph_manifest.json
# index 成功收尾写的发布清单：chunk_fingerprint/lexicon_id/集合名。与 storage 同一次 index 的
# 产物，必须一起进镜像（.gitignore 已放行、.dockerignore 未排除）。
COPY artifacts/index_manifest.json /app/artifacts/index_manifest.json
# 构建期 fail-fast：manifest.chunk_fingerprint 必须等于容器内用同一份 corpus/切分配置现算的
# 指纹；不等 = 本地忘跑 process/index 或拿了旧数据 → 直接构建失败，而不是上线后才由检索闸门
# 拒服务（2026-10-31 远程 索引=923…/当前=350… 事故）。同一命令也是发布脚本 preflight 的第一步。
RUN ["python", "chatbot.py", "verify-build"]

EXPOSE 7860
ENTRYPOINT ["supervisord","-n","-c","/app/supervisord.conf"]
