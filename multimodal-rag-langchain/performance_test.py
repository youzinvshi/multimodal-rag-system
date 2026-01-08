import time
import numpy as np
from app.storage import load_faiss_vectorstore
from app.embeddings import get_clip_embeddings
from langchain_community.vectorstores import FAISS

def performance_test():
    print("="*50)
    print("  检索性能测试：LangChain-Faiss vs 全量扫描")
    print("="*50)

    # 1. 加载向量库
    try:
        print("正在加载Faiss向量库...")
        vectorstore = load_faiss_vectorstore()
    except Exception as e:
        print(f"加载向量库失败: {e}")
        print("请先运行 main.py 构建向量库")
        return

    # 获取底层索引和数据
    # LangChain的FAISS封装中，index是faiss.Index
    index = vectorstore.index
    n_total = index.ntotal
    d = index.d
    print(f"向量库包含 {n_total} 个向量，维度: {d}")

    # 模拟提取所有向量用于全量扫描对比
    # 注意：FAISS索引可能不支持直接重构所有向量（取决于索引类型）
    # 这里我们尝试重建（如果是IndexFlatL2可以直接reconstruct）
    try:
        print("正在提取所有向量用于全量扫描对比...")
        # reconstruct_n(start, count)
        all_vectors = index.reconstruct_n(0, n_total)
    except Exception as e:
        print(f"无法直接从索引提取向量: {e}")
        print("跳过全量扫描对比，仅测试Faiss检索速度")
        all_vectors = None

    # 准备测试查询
    test_query = "a dog running on the grass"
    embeddings_model = get_clip_embeddings()
    query_vector = embeddings_model.embed_query(test_query)
    query_vector_np = np.array([query_vector], dtype='float32')

    # 测试配置
    k = 5
    n_loops = 10  # 循环次数取平均值

    # 2. 测试 LangChain-Faiss 检索
    start_time = time.time()
    for _ in range(n_loops):
        vectorstore.similarity_search_by_vector(query_vector, k=k)
    faiss_time = (time.time() - start_time) / n_loops
    print(f"\n[LangChain-Faiss] 平均检索耗时: {faiss_time*1000:.4f} ms")

    # 3. 测试 Numpy 全量扫描 (Cosine Similarity)
    if all_vectors is not None:
        start_time = time.time()
        for _ in range(n_loops):
            # 计算余弦相似度 (假设向量已归一化，直接点积)
            # all_vectors shape: (n, d), query: (1, d)
            scores = np.dot(all_vectors, query_vector_np.T).flatten()
            # 获取Top-K索引
            top_k_indices = np.argsort(scores)[-k:][::-1]
        numpy_time = (time.time() - start_time) / n_loops
        print(f"[Numpy全量扫描]   平均检索耗时: {numpy_time*1000:.4f} ms")
        
        if faiss_time > 0:
            speedup = numpy_time / faiss_time
            print(f"\n>> Faiss 相比 Numpy 全量扫描加速比: {speedup:.2f}x")
    
    print("\n测试完成！")

if __name__ == "__main__":
    performance_test()
