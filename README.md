# HydroSafe KG+RAG

HydroSafe KG+RAG 是面向加氢裂化 HAZOP 文档的知识库管理和问答工具。上传文档后可根据原文检索并回答问题，同时保留引用。上传时可选择构建会话知识图谱，以关系卡片、关系分层或连通分组查看实体、关系和原文证据。

| 入口 | 用途 |
| --- | --- |
| [问答空间](http://127.0.0.1:8010/workspace) | 上传文档、提问和查阅引用 |
| [知识库管理台](http://127.0.0.1:8010/webui) | 跟踪文档处理进度、浏览和导出图谱、调试检索 |
| [API 文档](http://127.0.0.1:8010/docs) | 查看 FastAPI 接口 |

## 系统如何工作

```mermaid
flowchart LR
    UI["React 管理台与问答空间"] --> API["FastAPI"]
    API --> Parse["文档解析与分块"]
    Parse --> RAG["Milvus 文档索引"]
    API --> KG["可选：实体与关系抽取"]
    KG --> Graph["会话图谱与原文证据"]
    RAG --> Answer["检索、引文校验与流式回答"]
    Graph --> Answer
    Neo4j["已有 Neo4j 装置图谱"] --> Answer
    Answer --> UI
```

- 文档问答从上传材料中检索相关段落，并在回答中标出来源。
- 建图路径使用 SBCHA 识别实体、RE-HOC 抽取关系。图谱界面可从关系回到对应原文。
- 文档索引和图谱分别报告处理进度。文档索引就绪后即可提问，建图可以继续处理。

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
