import pandas as pd
from langchain_core.documents import Document
from langchain_community.document_loaders.base import BaseLoader
import os
from .config import IMAGE_FOLDER, METADATA_FILE, MINIO_BUCKET, MAX_DOCS_LIMIT

class Flickr30kLoader(BaseLoader):
    """自定义LangChain加载器，加载Flickr30k图文数据"""
    def __init__(self, metadata_file: str = None, image_folder: str = None):
        self.metadata_file = metadata_file or METADATA_FILE
        self.image_folder = image_folder or IMAGE_FOLDER

    def load(self):
        # 加载并清洗元数据
        if not os.path.exists(self.metadata_file):
            print(f"元数据文件不存在: {self.metadata_file}")
            return []
            
        df = pd.read_csv(self.metadata_file, delimiter='|')
        df.columns = [col.strip() for col in df.columns]
        
        # Check if comment_number exists
        if 'comment_number' in df.columns:
             # Ensure string comparison works
             df['comment_number'] = df['comment_number'].astype(str).str.strip()
             df = df[df['comment_number'] == '0'].reset_index(drop=True)

        # 调试模式：限制加载数量
        if MAX_DOCS_LIMIT is not None:
            print(f"⚠️ 调试模式开启：仅加载前 {MAX_DOCS_LIMIT} 条数据")
            df = df.head(MAX_DOCS_LIMIT)

        documents = []
        for idx, row in df.iterrows():
            image_name = row['image_name'].strip()
            comment = str(row['comment']).strip()
            image_path = os.path.join(self.image_folder, image_name)

            # 跳过不存在的图片
            if not os.path.exists(image_path):
                continue

            # 封装为LangChain Document
            doc = Document(
                page_content=comment,  # 文本内容
                metadata={
                    "doc_id": idx,
                    "image_name": image_name,
                    "image_path": image_path,
                    "minio_path": f"{MINIO_BUCKET}/{image_name}"
                }
            )
            documents.append(doc)

        print(f"成功加载 {len(documents)} 条有效图文数据")
        return documents
