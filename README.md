# HydroSafe KG+RAG

HydroSafe KG+RAG 是面向加氢裂化 HAZOP 文档的知识库管理和问答工具。上传文档后可根据原文检索并回答问题，同时保留引用。上传时可选择构建会话知识图谱，以关系卡片、关系分层或连通分组查看实体、关系和原文证据。

| 入口 | 用途 |
| --- | --- |
| [问答空间](http://127.0.0.1:8010/workspace) | 上传文档、提问和查阅引用 |
| [知识库管理台](http://127.0.0.1:8010/webui) | 跟踪文档处理进度、浏览和导出图谱、调试检索 |
| [API 文档](http://127.0.0.1:8010/docs) | 查看 FastAPI 接口 |

## 系统如何工作

HAZOP 报告常把工况、偏差、原因、后果和保护措施写在同一行或分散在多处。只按固定窗口切分，可能丢失表格字段和上下文。只依靠片段相似度召回，也很难从设备位号沿已记录的关系查找相关原因和后果。HydroSafe 将**保留结构的原文索引**与**带出处的实体关系图谱**结合，让用户既能查原文，也能沿关系找到证据。

### 文档入库与图谱构建

```mermaid
flowchart TD
    Upload["报告、规程或会话文档"] --> Batch["FastAPI 接收文件并创建会话批次"]
    Batch --> Parse["解析表格、章节和段落"]
    Parse --> Chunk["按记录内边界分块，保留来源位置与设备位号"]
    Chunk --> Index["DashScope 向量 + 关键词索引 → Milvus"]
    Index --> Ready["文档索引就绪，可开始问答"]
    Batch --> Choice{"上传时是否勾选导入会话图谱"}
    Choice -->|是| Extract["BERT 编码 → SBCHA 实体识别 → RE-HOC 关系抽取"]
    Extract --> Review["审核候选关系，保留关系对应的原文片段"]
    Review --> Snapshot["会话图谱快照：NetworkX / GraphML"]
    Review --> Local["原文片段与实体别名向量：NanoVectorDB"]
    Snapshot --> Viewer["知识图谱页：点击关系查阅原文证据"]
```

文档分块保留可用的页码、表行、段落、章节和设备位号。图谱关系另外保存原文片段与实体位置，用户可从关系卡片回到出处。两种索引分别报告状态，图谱构建过程中，已就绪的文档仍可用于问答。 [分块实现](modules/rag/documents.py#L374) · [会话图谱存储](modules/session_kg/storage.py#L49)

### 在线检索与回答

```mermaid
flowchart TD
    Q["用户问题"] --> Mode{"FastAPI 按检索范围分派"}
    Mode -->|上传文档问答| RAG["从会话 Milvus 批次检索：关键词 + 向量"]
    Mode -->|会话图谱或装置知识库| Dual["并行启动图谱检索与文档检索"]
    Dual --> Graph["图谱：位号、名称或别名匹配 → 邻居扩展 → 回查关系出处"]
    Dual --> Docs["原文：关键词 + 向量 → 融合排序 → 召回相关片段"]
    Graph --> Merge["合并两路证据，分别记录来源与引用编号"]
    Docs --> Merge
    RAG --> Extract["提取候选事实，核对逐字引文"]
    Extract --> Generate["基于证据生成回答"]
    Merge --> Generate
    Generate --> Check{"回答与引文校验"}
    Check -->|通过| Answer["回答、引用与原文位置"]
    Check -->|未通过| Evidence["回退展示检索证据"]
    Answer --> UI["以进度事件和答案分段回传页面"]
    Evidence --> UI
```

- **显式关系补足片段检索。** 图谱以匹配的实体为起点，最多扩展两跳，找回相关的显式关系和对应原文。文档路独立召回片段，两路一起支持关系问题与原文查证。例如，用设备位号定位实体，再沿已记录的关系查找相关后果，同时检索报告或规程中的工况描述。 [图谱检索](modules/online_kg/phase2/search.py) · [双路检索](modules/online_kg/dual.py)
- **答案可以逐条核对。** 文档问答先核对模型提取的逐字引文，再对生成回答中的引用、数值、单位和否定等进行检查。KG+RAG 为图谱关系和文档片段分别标注出处。生成结果未通过校验时，界面可直接展示检索证据。 [文档问答](modules/rag/online.py) · [图谱答案校验](modules/online_kg/phase3/answer.py)
- **同一条问答链路支持不同数据范围。** 会话图谱问答在所选批次的本地图谱和向量索引中检索。装置知识库问答查询已发布的 Neo4j 图谱，并从 Milvus 或本地索引独立召回报告和规程。检索调试页展示两路的召回数量和失败状态，单路异常时可使用仍可用的证据。 [会话检索](modules/session_kg/query.py) · [装置知识库检索](modules/online_kg/dual.py)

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

服务启动后可直接打开上述界面。实际上传和问答需要按使用场景准备服务，然后编辑本地 `.env` 并重启。

| 场景 | 所需服务和配置 |
| --- | --- |
| 上传文档问答 | 运行 Milvus，配置连接地址、DashScope API Key，以及 OpenAI 兼容的问答模型。使用外部 HTTPS 模型时，将批准的 URL 和模型 ID 填为对应的问答配置。复杂文档按解析链路需要配置 MinerU，旧版 Word 转换需要 macOS 的 `textutil`。可先用 TXT 文件验证。 |
| 会话知识图谱 | 在上传时勾选「同时导入会话知识图谱」。准备模型运行环境、下方列出的 BERT、SBCHA 和 RE-HOC 权重，以及用于关系审核的 DashScope 配置。 |
| 已有装置知识库 | 准备已有的 Neo4j `kg-rag` 数据库，以及关联的 Milvus 文档集合或本地 RAG 索引。 |

本地模型运行环境使用 [模型依赖](modules/hoc/requirements.txt)，可在独立的 Python 3.11 环境中安装，并通过 `HAZOP_MODEL_PYTHON` 指定解释器。按以下路径放置已有权重。

- `models/bert-base-chinese/pytorch_model.bin`
- `modules/sbcha/weights/seed_42/best_model.pt`
- `modules/hoc/weights/seed_42/best_model.pt`

## 面试演示流程

1. 打开管理台的「文档管理」，上传一份可公开的 TXT。展示批次处理状态和就绪后的分块数。
2. 打开「检索调试」，选择「当前会话上传文档」，提一个能在该文件中定位答案的问题。展开引用，展示回答如何对应到原文。
3. 有本地模型权重时，在上传弹窗勾选「同时导入会话知识图谱」。构建完成后打开「知识图谱」，选中文件，再点击一条关系查看原文证据。

仅启动界面需要前后端依赖。第 1、2 步需要配置 Milvus 与模型服务。第 3 步还需要本地抽取权重。

## 目录

| 路径 | 内容 |
| --- | --- |
| `frontend/` | React 页面与 Vite 构建配置 |
| `modules/api/` | Web 页面及在线问答 API |
| `modules/rag/` | 文档解析、分块、检索及引文校验 |
| `modules/session_kg/`、`modules/online_kg/` | 会话图谱与装置知识库问答 |
| `modules/sbcha/`、`modules/hoc/` | 实体和关系抽取模型实现 |
| `.env.example`、`start.sh` | 配置模板与本机启动脚本 |

原始工业文档、数据集、来源映射、模型权重、本机凭据和运行索引由使用者在本地准备。前端构建产物写入 `frontend/dist/`，由 FastAPI 提供。

## 开发与测试

Vite 开发服务使用 `npm run dev --prefix frontend`，默认将 `/api` 转发至本机 8010 端口。后端端口可通过 `PORT` 调整。后端测试使用测试替身。

```bash
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest -q modules/rag/test_online.py modules/session_kg modules/online_kg
```
