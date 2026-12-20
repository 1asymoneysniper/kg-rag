# HydroSafe KG+RAG

**[v0.2.0 · 第二轮迭代](CHANGELOG.md)**　新增独立共享审批、LangGraph 多轮问答和章节级原文检索。

HydroSafe KG+RAG 是面向加氢裂化 HAZOP 文档的知识库管理和问答工具。文档完成本地建图与向量索引后，即可跨对话查询。审批通过后向企业知识库共享。用户可追问历史结论或查阅原文，也可用关系卡片、关系分层或连通分组查看实体、关系和原文证据。

| 入口 | 用途 |
| --- | --- |
| [问答空间](http://127.0.0.1:8010/workspace) | 上传文档、提问和查阅引用 |
| [知识库管理台](http://127.0.0.1:8010/webui) | 跟踪文档处理进度、浏览和导出图谱、调试检索 |
| [审批后台](http://127.0.0.1:8012/) | 按文档版本预览、通过或驳回，查看操作记录 |
| [API 文档](http://127.0.0.1:8010/docs) | 查看 FastAPI 接口 |

## 系统如何工作

HAZOP 报告常把工况、偏差、原因、后果和保护措施写在同一行或分散在多处。只按固定窗口切分，可能丢失表格字段和上下文。只依靠片段相似度召回，也很难从设备位号沿已记录的关系查找相关原因和后果。HydroSafe 将**保留结构的原文索引**与**带出处的实体关系图谱**结合，让用户既能查原文，也能沿关系找到证据。

### 文档入库与图谱构建

```mermaid
flowchart TD
    Upload["报告、规程或其他文档"] --> Batch["FastAPI 接收文件并登记知识库、文档版本和哈希"]
    Batch --> Parse["解析表格、章节和段落"]
    Parse --> Chunk["按记录生成子块，按章节组织父块，保留原文位置"]
    Chunk --> Extract["BERT 编码 → SBCHA 实体识别 → RE-HOC 关系抽取"]
    Extract --> Review["审核候选关系，保留关系对应的原文片段"]
    Review --> Snapshot["本地图谱快照：NetworkX / GraphML"]
    Review --> Local["原文片段与实体别名向量：NanoVectorDB"]
    Snapshot --> Ready["本地问答、双路检索及图谱查看"]
    Local --> Ready
    Ready --> Gate{"共享审批通过？"}
    Gate -->|否| Private["保留本地使用"]
    Gate -->|是| Share["企业共享，正式数据库待接入"]
```

文档分块保留可用的页码、表行、段落、章节和设备位号。图谱关系另外保存原文片段与实体位置，用户可从关系卡片回到出处。待审和驳回版本仍可本地使用。Neo4j 和 Milvus 正式入库仍为待接入。 [分块实现](modules/rag/documents.py#L374) · [图谱存储](modules/session_kg/storage.py#L49)

### 在线检索与回答

```mermaid
flowchart TD
    Q["问题与本地或已共享文档范围"] --> Memory["读取 SQLite 会话状态，补全指代"]
    Memory --> Route{"LangGraph 规则优先，歧义时调用模型"}
    Route -->|原文检索| Raw["返回片段与位置"]
    Route -->|抽取、追溯或澄清| Other["调用抽取工具、回查历史证据或请求补充"]
    Route -->|知识问答| Dual["并行启动图谱检索与文档检索"]
    Dual --> Graph["图谱：位号、名称或别名匹配 → 邻居扩展 → 回查关系出处"]
    Dual --> Docs["原文：BM25 + 向量 → RRF 融合 → 标题与正文重排序 → 同节扩展"]
    Graph --> Merge["合并两路证据，核对工况并记录引用编号"]
    Docs --> Merge
    Merge --> Generate["基于证据生成回答"]
    Generate --> Check{"回答与引文校验"}
    Check -->|通过| Answer["回答、引用与原文位置"]
    Check -->|未通过| Evidence["回退展示检索证据"]
    Answer --> UI["以进度事件和答案分段回传页面"]
    Evidence --> UI
    Raw --> UI
    Other --> UI
```

- **从标题找到正文。** 例如，提问“介绍分馏原理”时，标题用于定位章节，系统再从同节取回解释原理的段落。每个子块保留独立的原文位置，便于逐条核对。[父子分块与重排序](modules/session_kg/sections.py)
- **显式关系补足片段检索。** 图谱以匹配的实体为起点，最多扩展两跳，找回相关的显式关系和对应原文。文档路独立召回片段，两路一起支持关系问题与原文查证。例如，用设备位号定位实体，再沿已记录的关系查找相关后果，同时检索报告或规程中的工况描述。 [图谱检索](modules/online_kg/phase2/search.py) · [双路检索](modules/online_kg/dual.py)
- **答案可以逐条核对。** 检索结果标注图谱关系和文档片段的出处。系统检查回答中的引用编号，校验失败时展示检索证据。 [引用校验](modules/online_kg/phase3/answer.py) · [会话检索](modules/session_kg/query.py)

## 快速启动

准备 Python 3.13 和支持项目 Vite 版本的 Node.js（22.12 或更高版本，使用推荐的 LTS 版本）。在项目根目录执行以下命令。Windows 用户可在 WSL 中执行。

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp -n .env.example .env
npm ci --prefix frontend
npm run build --prefix frontend
KG_RAG_PYTHON="$PWD/.venv/bin/python" ./start.sh
```

另开一个终端，在同一目录启动审批后台。

```bash
KG_RAG_PYTHON="$PWD/.venv/bin/python" ./start-review.sh
```

用户端默认使用 8010，审批后台默认使用 8012，可用 `REVIEW_PORT=8011 ./start-review.sh` 更换空闲端口。两个进程共用 `.rag-index/knowledge`。审批人姓名由操作者填写，仅适用于本机演示。

实际上传和问答需要按使用场景准备服务，然后编辑本地 `.env` 并重启。

| 场景 | 所需服务和配置 |
| --- | --- |
| 知识问答 | 准备下方模型权重和运行环境，配置 DashScope API Key 用于图谱清洗。配置 OpenAI 兼容的问答模型，使用外部 HTTPS 模型时填写对应的批准地址和模型 ID。复杂格式按需配置 MinerU。 |

本地模型运行环境使用 [模型依赖](modules/hoc/requirements.txt)，可在独立的 Python 3.11 环境中安装，并通过 `HAZOP_MODEL_PYTHON` 指定解释器。按以下路径放置已有权重。

- `models/bert-base-chinese/pytorch_model.bin`
- `modules/sbcha/weights/seed_42/best_model.pt`
- `modules/hoc/weights/seed_42/best_model.pt`

## 面试演示流程

1. 打开管理台的「文档管理」，上传一份可公开的 TXT。展示批次处理状态和就绪后的分块数。
2. 在审批前打开「知识图谱」，选中文件，点击关系查看原文证据。
3. 打开「检索调试」提问，核对图谱关系与文档片段的引用。
4. 在审批后台通过该版本，换一个浏览器验证文档已共享，原对话仍属于上传者。

本机演示使用浏览器 Cookie 区分上传者。清除 Cookie 或更换浏览器会失去对私有文档和历史对话的访问。旧版本没有上传者记录，旧文档与对话仅允许本机回环地址访问，已批准的文档可共享。审批后台可预览全部文档。当前没有企业账号认证，请保留本机监听配置。

## 目录

| 路径 | 内容 |
| --- | --- |
| `frontend/` | React 页面与 Vite 构建配置 |
| `modules/api/` | Web 页面及在线问答 API |
| `modules/rag/` | 文档解析、分块、检索及引文校验 |
| `modules/session_kg/`、`modules/online_kg/` | 本地图谱与双路知识问答 |
| `modules/sbcha/`、`modules/hoc/` | 实体和关系抽取模型实现 |
| `agent/` | LangGraph 工作流、意图路由、工具与多轮追问 |
| `.env.example`、`start.sh`、`start-review.sh` | 配置模板与本机启动脚本 |

原始工业文档、数据集、来源映射、模型权重、本机凭据和运行索引由使用者在本地准备。前端构建产物写入 `frontend/dist/`，由 FastAPI 提供。

## 开发与测试

Vite 开发服务使用 `npm run dev --prefix frontend`，默认将 `/api` 转发至本机 8010 端口。后端端口可通过 `PORT` 调整。后端测试使用测试替身。

```bash
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest -q modules/rag/test_online.py modules/session_kg modules/online_kg
```
