# Multimodal RAG with LangChain

这是一个基于 LangChain 的可交互多模态 RAG（检索增强生成）系统实现。

## 目录结构
- `data/`: 存放数据集 (Flickr30k)
- `models/`: 存放本地 CLIP 模型
- `output/`: 自动生成的向量库和元数据
- `app/`: 核心代码
- `main.py`: ETL 流程入口
- `query.py`: 交互查询入口
- `performance_test.py`: 性能测试脚本

## 快速开始

### 0. 极速体验 (Quickstart)
如果你没有准备好完整数据集，可以使用测试助手快速生成环境和假数据：
```bash
python setup_quickstart.py
```
该脚本会自动：
1. 下载 MinIO 服务端 (MacOS)
2. 生成测试图片和元数据
3. 打印启动指引

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 准备数据
- 下载 Flickr30k 数据集，将图片放入 `data/flickr30k_images/`
- 将 `results.csv` 放入 `data/`

### 3. 准备模型
- 系统默认使用 `openai/clip-vit-base-patch32`。
- 如果需要离线运行，请下载模型文件到 `models/clip-vit-base-patch32/`。

### 4. 启动 MinIO
你需要一个 MinIO 服务来存储和提供图片访问。
```bash
# 启动 MinIO (示例)
minio server ./minio_data --console-address ":9001"
```
确保 `app/config.py` 中的 MinIO 配置与你的服务一致。

### 5. 运行 ETL 流程
处理数据、上传图片、构建索引。
```bash
python main.py
```

### 6. 运行交互系统
命令行模式：
```bash
python query.py --mode cli
```

Web 模式 (Streamlit):
```bash
streamlit run query.py -- --mode web
```

### 7. 性能测试
对比 Faiss 与全量扫描的性能。
```bash
python performance_test.py
```
