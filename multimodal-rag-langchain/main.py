from app.loader import Flickr30kLoader
from app.storage import (
    upload_images_to_minio, build_faiss_vectorstore, save_metadata_to_sqlite
)

def main():
    """多模态RAG ETL主流程：加载数据→上传图片→构建向量库→存储元数据"""
    print("="*50)
    print("  多模态RAG ETL流水线（LangChain版）")
    print("="*50)
    
    # 1. 加载多模态文档
    print("\n1. 加载Flickr30k数据集...")
    loader = Flickr30kLoader()
    documents = loader.load()
    
    if not documents:
        print("未加载到有效数据，请检查数据集路径")
        return

    # 2. 上传图片到MinIO
    print("\n2. 上传图片到MinIO...")
    upload_images_to_minio(documents)

    # 3. 构建Faiss向量库
    print("\n3. 构建LangChain-Faiss向量库...")
    build_faiss_vectorstore(documents)

    # 4. 存储元数据到SQLite
    print("\n4. 存储元数据到SQLite...")
    save_metadata_to_sqlite(documents)

    print("\n=== ETL流程全部完成！===")
    print("下一步：运行 python query.py 启动交互系统")

if __name__ == "__main__":
    main()
