# Memory RAG Agent：基于长期记忆的智能对话系统
融合 Faiss 向量检索、异步记忆管理、多 LLM 适配的智能对话系统，可自动提取/存储/复用用户长期记忆，该项目旨在解决大模型在长对话中“健忘”的问题，通过构建动态记忆管理机制，使 AI 能够更好地理解上下文并调用历史信息。

##  核心特性
- **记忆智能提取**：基于 LLM 自动解析对话中的用户关键信息（身份/偏好/近况），并按重要度打分。
- **异步记忆管理**：线程池+队列实现记忆入库异步化，避免阻塞对话流程。
- **多模型适配**：支持 DeepSeek/Kimi/豆包/智谱AI 等主流 LLM，统一 API 调用层。
- **向量检索优化**：Faiss 实现记忆的语义检索，结合时间衰减/重要度加权排序。
- **实时可视化**：Gradio 可视化界面，支持记忆日志实时刷新、对话状态监控。

##  技术栈
- **核心框架**：Gradio 6.8+（可视化）、Faiss（向量检索）、SentenceTransformer（文本嵌入）
- **LLM 适配**：OpenAI 兼容层（支持多供应商 API）
- **工程化**：异步线程、文件持久化、锁机制（并发安全）
- **环境**：Python 3.10+

##  项目结构
```plaintxt
memory_rag_system/
├── app/
│   ├── chat/          # 对话引擎（记忆复用、历史管理）
│   ├── embedding/     # 文本嵌入（bge-small-zh 加载/编码）
│   ├── llm/           # LLM 路由（多供应商 API 适配）
│   ├── memory/        # 记忆管理（异步提取、打分、检索）
│   ├── vector_store/  # 向量存储（Faiss 增删改查、冗余过滤）
│   ├── scripts/       # 辅助脚本（模型下载、Prompt 构建）
│   ├── gradio_app.py  # 可视化界面（Gradio 构建）
│   └── css.css        # 界面样式
├── data/              # 自动生成：记忆数据、日志、过滤样本
├── models/            # 自动生成：bge-small-zh 嵌入模型
├── main.py            # 入口文件
├── model_config.json  # LLM 配置（API Key/模型 ID 持久化）
└── requirements.txt   # 依赖清单
```

## 快速开始
### 安装依赖
```bash
pip install -r requirements.txt
```
### 模型下载
```bash
python app/scripts/embedding_download.py
```
### 启动系统
```bash
python main.py
```
访问 http://localhost:7860 即可进入对话界面

## 效果演示
![demo1](images/demo1.png)
![demo3](images/demo3.png)
![demo2](images/demo2.png)

## 核心设计
1. 记忆提取逻辑
- 对话累计 4 轮后触发异步记忆提取；
- LLM 按规则解析用户信息并打分（0.0-1.0，区分无意义 / 偏好 / 身份等）；
- 仅保留重要度 ≥0.5 的记忆，避免冗余。
2. 向量检索策略
- 语义相似度（70%）+ 记忆重要度（20%）+ 时间衰减（10%）加权排序；
- 相似记忆自动更新（避免重复存储），距离阈值 0.15。
3. 异步机制
- 记忆处理放入队列，独立线程消费，不阻塞实时对话；
- 队列清空时自动持久化 Faiss 索引，保证数据不丢失。