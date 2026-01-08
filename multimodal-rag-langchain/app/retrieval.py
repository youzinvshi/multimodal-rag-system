from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
import sqlite3
import json
from typing import List
from .config import (
    FAISS_ID_MAPPING, SQLITE_DB_PATH, TOP_K, CANDIDATE_K
)
from .storage import load_faiss_vectorstore

class MultimodalRetriever(BaseRetriever):
    """多模态检索器：支持以文搜图+混合检索，兼容LangChain Retriever接口"""
    
    vectorstore: object = None
    faiss_id_to_image: dict = None
    
    def __init__(self):
        super().__init__()
        self.vectorstore = load_faiss_vectorstore()
        # 加载Faiss ID映射
        with open(FAISS_ID_MAPPING, 'r') as f:
            self.faiss_id_to_image = json.load(f)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun = None
    ) -> List[Document]:
        """基础检索：以文搜图（LangChain标准接口）"""
        # 使用带分数的检索，并将分数注入 metadata
        docs_and_scores = self.vectorstore.similarity_search_with_score(query, k=TOP_K)
        docs = []
        for doc, score in docs_and_scores:
            doc.metadata["score"] = score
            docs.append(doc)
        return docs

    def hybrid_search(self, query: str, filter_key: str, filter_value: str) -> List[dict]:
        """混合检索：向量检索+元数据过滤
        Args:
            query: 文本查询词
            filter_key: 过滤字段（如text_content）
            filter_value: 过滤值（如dog）
        Returns:
            过滤后的检索结果（含相似度、图片路径等）
        """
        # 1. 向量检索获取候选集（扩大范围）
        candidate_docs = self.vectorstore.similarity_search_with_score(query, k=CANDIDATE_K)
        
        # 2. 提取候选集的image_name，用于SQL过滤
        candidate_image_names = [doc.metadata["image_name"] for doc, score in candidate_docs]
        candidate_scores = [score for doc, score in candidate_docs]  # 相似度分数

        # 3. SQLite元数据过滤
        conn = sqlite3.connect(SQLITE_DB_PATH)
        cursor = conn.cursor()
        
        # 构建过滤SQL
        placeholders = ','.join('?' for _ in candidate_image_names)
        query_sql = f"""
        SELECT image_name, minio_path, text_content, image_path
        FROM multimodal_metadata
        WHERE image_name IN ({placeholders}) AND {filter_key} LIKE ?
        """
        
        # 执行查询
        cursor.execute(query_sql, candidate_image_names + [f"%{filter_value}%"])
        filtered_results = cursor.fetchall()
        conn.close()

        # 4. 结合相似度分数，返回Top-K结果
        result_list = []
        for image_name, minio_path, text_content, image_path in filtered_results:
            # 查找该图片的相似度分数
            for idx, name in enumerate(candidate_image_names):
                if name == image_name:
                    result_list.append({
                        "image_name": image_name,
                        "minio_path": minio_path,
                        "image_path": image_path,
                        "text_content": text_content,
                        "similarity": round(1 - candidate_scores[idx], 4)  # 转换为相似度（0-1）
                    })
                    break
        
        # 按相似度排序，取Top-K
        result_list = sorted(result_list, key=lambda x: x["similarity"], reverse=True)[:TOP_K]
        return result_list

# 全局检索器实例
def get_multimodal_retriever():
    return MultimodalRetriever()
