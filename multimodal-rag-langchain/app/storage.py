import os
import json
import sqlite3
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from tqdm import tqdm
from .config import (
    FAISS_INDEX_PATH, SQLITE_DB_PATH, FAISS_ID_MAPPING, TOP_K
)
from .embeddings import get_clip_embeddings

# ========== SQLite 工具函数 ==========
def init_sqlite():
    """初始化SQLite数据库，存储图文元数据"""
    conn = sqlite3.connect(SQLITE_DB_PATH)
    cursor = conn.cursor()
    # 创建元数据表（简化版本，移除minio相关字段）
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS multimodal_metadata (
        doc_id INTEGER PRIMARY KEY,
        image_name TEXT UNIQUE NOT NULL,
        image_path TEXT NOT NULL,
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
        (doc_id, image_name, image_path, text_content, faiss_id) 
        VALUES (?, ?, ?, ?, ?)
        ''', (
            doc.metadata["doc_id"],
            doc.metadata["image_name"],
            doc.metadata["image_path"],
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

def load_metadata_by_image_names(image_names: list[str]):
    """根据图片名称批量加载元数据"""
    conn = sqlite3.connect(SQLITE_DB_PATH)
    cursor = conn.cursor()
    
    placeholders = ','.join('?' for _ in image_names)
    query = f"""
    SELECT image_name, image_path, text_content
    FROM multimodal_metadata
    WHERE image_name IN ({placeholders})
    """
    
    cursor.execute(query, image_names)
    results = cursor.fetchall()
    conn.close()
    
    # 转换为字典格式方便查找
    metadata_dict = {}
    for image_name, image_path, text_content in results:
        metadata_dict[image_name] = {
            "image_path": image_path,
            "text_content": text_content
        }
    
    return metadata_dict

# ========== LangChain-FAISS 工具函数 ==========
def build_faiss_vectorstore(documents: list[Document]) -> FAISS:
    """基于LangChain构建Faiss VectorStore"""
    embeddings = get_clip_embeddings()
    
    # 使用进度条显示构建过程
    print("正在构建Faiss向量库...")
    
    # 构建向量库：文本内容转向量，关联元数据
    vectorstore = FAISS.from_documents(
        documents=documents,
        embedding=embeddings,
    )
    
    # 持久化索引（必须调用，否则程序退出后索引丢失）
    vectorstore.save_local(FAISS_INDEX_PATH)
    print(f"✓ Faiss向量库构建完成，共 {vectorstore.index.ntotal} 个向量")
    return vectorstore

def load_faiss_vectorstore() -> FAISS:
    """加载已持久化的Faiss VectorStore"""
    if not os.path.exists(FAISS_INDEX_PATH):
        raise ValueError("Faiss向量库不存在！请先运行 main.py 执行ETL流程")
    
    embeddings = get_clip_embeddings()
    
    # 检查索引文件是否存在
    index_files = [f for f in os.listdir(FAISS_INDEX_PATH) 
                  if f.endswith('.faiss') or f.endswith('.pkl')]
    if not index_files:
        raise ValueError(f"Faiss索引文件不存在于 {FAISS_INDEX_PATH}")
    
    try:
        vectorstore = FAISS.load_local(
            FAISS_INDEX_PATH,
            embeddings,
            allow_dangerous_deserialization=True  # 本地开发允许
        )
        print(f"✓ 成功加载Faiss向量库，共 {vectorstore.index.ntotal} 个向量")
        return vectorstore
    except Exception as e:
        print(f"✗ 加载Faiss向量库失败: {e}")
        print("请尝试重新构建向量库：运行 main.py")
        raise

def check_storage_exists():
    """检查存储系统是否已初始化"""
    required_files = [
        SQLITE_DB_PATH,
        FAISS_INDEX_PATH,
        FAISS_ID_MAPPING
    ]
    
    all_exist = True
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"✓ {os.path.basename(file_path)} 存在")
        else:
            print(f"✗ {os.path.basename(file_path)} 不存在")
            all_exist = False
    
    return all_exist

def rebuild_storage_if_needed(force_rebuild=False):
    """检查存储系统，如果需要则重建"""
    if force_rebuild or not check_storage_exists():
        print("存储系统不完整或需要重建")
        print("请运行 main.py 来重新构建存储系统")
        return False
    return True

# ========== 辅助函数 ==========
def get_image_path(image_name: str) -> str:
    """根据图片名称获取完整的本地路径"""
    from .config import IMAGE_FOLDER
    return os.path.join(IMAGE_FOLDER, image_name)

def verify_image_exists(image_path: str) -> bool:
    """验证图片文件是否存在"""
    return os.path.exists(image_path)

def get_all_image_paths():
    """获取所有图片的本地路径（用于测试和验证）"""
    from .config import IMAGE_FOLDER
    if not os.path.exists(IMAGE_FOLDER):
        return []
    
    image_files = []
    for root, dirs, files in os.walk(IMAGE_FOLDER):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                image_files.append(os.path.join(root, file))
    
    return image_files

def get_database_stats():
    """获取数据库统计信息"""
    conn = sqlite3.connect(SQLITE_DB_PATH)
    cursor = conn.cursor()
    
    # 获取总记录数
    cursor.execute("SELECT COUNT(*) FROM multimodal_metadata")
    total_count = cursor.fetchone()[0]
    
    # 获取图片路径有效的记录数
    cursor.execute("""
    SELECT COUNT(*) FROM multimodal_metadata 
    WHERE image_path IS NOT NULL AND image_path != ''
    """)
    valid_path_count = cursor.fetchone()[0]
    
    # 获取不同图片名称的数量
    cursor.execute("SELECT COUNT(DISTINCT image_name) FROM multimodal_metadata")
    unique_images = cursor.fetchone()[0]
    
    conn.close()
    
    return {
        "total_records": total_count,
        "valid_paths": valid_path_count,
        "unique_images": unique_images
    }