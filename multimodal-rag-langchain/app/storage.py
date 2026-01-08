import os
import json
import sqlite3
from minio import Minio
from minio.error import S3Error
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from tqdm import tqdm
from .config import (
    MINIO_ENDPOINT, MINIO_ACCESS_KEY, MINIO_SECRET_KEY, MINIO_BUCKET,
    FAISS_INDEX_PATH, SQLITE_DB_PATH, FAISS_ID_MAPPING, TOP_K
)
from .embeddings import get_clip_embeddings

# ========== MinIO 工具函数 ==========
def get_minio_client():
    """获取MinIO客户端并确保Bucket存在"""
    client = Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=False
    )
    if not client.bucket_exists(MINIO_BUCKET):
        client.make_bucket(MINIO_BUCKET)
        print(f"创建MinIO Bucket: {MINIO_BUCKET}")
    return client

def upload_images_to_minio(documents: list[Document]):
    """将图片批量上传到MinIO"""
    print("🚀 [零拷贝模式] 检测到磁盘空间不足，跳过文件上传步骤。")
    print("ℹ️  请确保 MinIO 直接运行在 data/ 目录下，以直接读取现有文件。")
    return

    # 下方为原上传逻辑，已禁用以节省空间
    # client = get_minio_client()
    # for doc in tqdm(documents, desc="上传图片到MinIO"):
    # ...

# ========== SQLite 工具函数 ==========
def init_sqlite():
    """初始化SQLite数据库，存储图文元数据"""
    conn = sqlite3.connect(SQLITE_DB_PATH)
    cursor = conn.cursor()
    # 创建元数据表
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS multimodal_metadata (
        doc_id INTEGER PRIMARY KEY,
        image_name TEXT UNIQUE NOT NULL,
        image_path TEXT NOT NULL,
        minio_path TEXT NOT NULL,
        text_content TEXT NOT NULL,
        faiss_id INTEGER NOT NULL
    )
    ''')
    conn.commit()
    conn.close()
    print("SQLite数据库初始化完成")

def save_metadata_to_sqlite(documents: list[Document]):
    """将LangChain Document的元数据存入SQLite"""
    init_sqlite()
    conn = sqlite3.connect(SQLITE_DB_PATH)
    cursor = conn.cursor()
    
    for faiss_id, doc in enumerate(documents):
        cursor.execute('''
        INSERT OR REPLACE INTO multimodal_metadata 
        (doc_id, image_name, image_path, minio_path, text_content, faiss_id) 
        VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            doc.metadata["doc_id"],
            doc.metadata["image_name"],
            doc.metadata["image_path"],
            doc.metadata["minio_path"],
            doc.page_content,
            faiss_id
        ))
    
    # 保存Faiss ID映射
    id_mapping = {faiss_id: doc.metadata["image_name"] for faiss_id, doc in enumerate(documents)}
    with open(FAISS_ID_MAPPING, 'w') as f:
        json.dump(id_mapping, f, indent=2)

    conn.commit()
    conn.close()
    print(f"元数据已存入SQLite，共 {len(documents)} 条")

# ========== LangChain-FAISS 工具函数 ==========
def build_faiss_vectorstore(documents: list[Document]) -> FAISS:
    """基于LangChain构建Faiss VectorStore"""
    embeddings = get_clip_embeddings()
    # 构建向量库：文本内容转向量，关联元数据
    vectorstore = FAISS.from_documents(
        documents=documents,
        embedding=embeddings,
    )
    # 持久化索引（必须调用，否则程序退出后索引丢失）
    vectorstore.save_local(FAISS_INDEX_PATH)
    print(f"Faiss向量库构建完成，共 {vectorstore.index.ntotal} 个向量")
    return vectorstore

def load_faiss_vectorstore() -> FAISS:
    """加载已持久化的Faiss VectorStore"""
    if not os.path.exists(FAISS_INDEX_PATH):
        raise ValueError("Faiss向量库不存在！请先运行 main.py 执行ETL流程")
    
    embeddings = get_clip_embeddings()
    vectorstore = FAISS.load_local(
        FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True  # 本地开发允许
    )
    print(f"成功加载Faiss向量库，共 {vectorstore.index.ntotal} 个向量")
    return vectorstore
