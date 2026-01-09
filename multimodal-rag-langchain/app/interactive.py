import os
import webbrowser
from .retrieval import get_multimodal_retriever
from .config import MINIO_ENDPOINT, MINIO_BUCKET

class MultimodalRAGInteractive:
    """多模态RAG交互类：支持命令行+Web交互"""
    def __init__(self):
        self.retriever = get_multimodal_retriever()
        self.minio_image_url_prefix = f"http://{MINIO_ENDPOINT}/{MINIO_BUCKET}"

    def cli_interactive(self):
        """命令行交互模式"""
        print("="*50)
        print("  多模态RAG交互系统（命令行模式）")
        print("="*50)
        print("支持两种检索方式：")
        print("1. 基础检索：输入文本查询（如 a dog playing）")
        print("2. 混合检索：输入 query|filter_key|filter_value（如 a cute animal|text_content|dog）")
        print("输入 'exit' 退出系统\n")
        
        while True:
            user_input = input("请输入查询(exit退出)：").strip()
            if user_input.lower() == "exit":
                print("退出系统，再见！")
                break
            
            # 解析输入
            if "|" in user_input:
                # 混合检索
                try:
                    query, filter_key, filter_value = user_input.split("|", 2)
                    results = self.retriever.hybrid_search(query, filter_key, filter_value)
                    print(f"\n混合检索结果（Top-{len(results)}）：")
                    for idx, res in enumerate(results, 1):
                        image_url = f"{self.minio_image_url_prefix}/{res['image_name']}"
                        print(f"\n{idx}. 相似度：{res['similarity']}")
                        print(f"   文本描述：{res['text_content']}")
                        print(f"   图片URL：{image_url}")
                        
                        from .config import IMAGE_FOLDER
                        image_path = os.path.join(IMAGE_FOLDER, res['image_name'])
                        print(f"   本地路径：{image_path}")
                        print("-"*50)
                except ValueError:
                    print("输入格式错误！混合检索请输入：query|filter_key|filter_value")
                    continue
            else:
                # 基础检索
                query = user_input
                docs = self.retriever._get_relevant_documents(query)
                results = []
                for doc in docs:
                    score = doc.metadata.get("score")
                    similarity = "N/A"
                    if score is not None:
                         # 显示距离
                        similarity = f"{score:.4f} (Distance)"

                    results.append({
                        "image_name": doc.metadata["image_name"],
                        "minio_path": doc.metadata["minio_path"],
                        "image_path": doc.metadata.get("image_path"),
                        "text_content": doc.page_content,
                        "similarity": similarity
                    })
                
                print(f"\n基础检索结果（Top-{len(results)}）：")
                # 输出结果
                for idx, res in enumerate(results, 1):
                    image_url = f"{self.minio_image_url_prefix}/{res['image_name']}"
                    print(f"\n{idx}. 相似度：{res.get('similarity', 'N/A')}")
                    print(f"   文本描述：{res['text_content']}")
                    print(f"   图片URL：{image_url}")
                    if res.get('image_path'):
                        print(f"   本地路径：{res['image_path']}")
                    print("-"*50)

    def web_interactive(self):
        """Web交互模式（基于Streamlit）"""
        try:
            import streamlit as st
        except ImportError:
            print("请安装Streamlit：pip install streamlit")
            return
        
        st.set_page_config(page_title="多模态RAG检索系统", page_icon="🖼️")
        st.title("🖼️ 多模态RAG检索系统（LangChain版）")
        
        # 侧边栏配置
        st.sidebar.header("检索配置")
        retrieval_mode = st.sidebar.radio("检索模式", ["基础检索", "混合检索"])
        top_k = st.sidebar.slider("返回结果数", 1, 10, 5)
        
        # 主界面输入
        query = st.text_input("请输入文本查询", placeholder="如 a dog playing on the beach")
        
        # 混合检索额外输入
        filter_key = None
        filter_value = None
        if retrieval_mode == "混合检索":
            col1, col2 = st.columns(2)
            with col1:
                filter_key = st.text_input("过滤字段", value="text_content")
            with col2:
                filter_value = st.text_input("过滤值", placeholder="如 dog")
        
        # 检索按钮
        if st.button("开始检索") and query:
            with st.spinner("正在检索..."):
                if retrieval_mode == "混合检索" and filter_key and filter_value:
                    results = self.retriever.hybrid_search(query, filter_key, filter_value)
                else:
                    # Fix: use vectorstore directly or modified method to get scores
                    # Or just use the standard method and accept no scores
                    docs = self.retriever._get_relevant_documents(query)
                    results = []
                    for doc in docs:
                        score = doc.metadata.get("score")
                        similarity = "N/A"
                        if score is not None:
                            similarity = f"{score:.4f} (Distance)"
                            
                        results.append({
                            "image_name": doc.metadata["image_name"],
                            "minio_path": doc.metadata["minio_path"],
                            "text_content": doc.page_content,
                            "similarity": similarity 
                        })
                
                # 显示结果
                st.subheader(f"检索结果（共 {len(results)} 条）")
                for idx, res in enumerate(results[:top_k], 1):
                    image_url = f"{self.minio_image_url_prefix}/{res['image_name']}"
                    
                    # 优先使用本地图片路径
                    image_source = image_url
                    if res.get('image_path') and os.path.exists(res['image_path']):
                        image_source = res['image_path']

                    with st.expander(f"结果 {idx}（相似度：{res['similarity']}）"):
                        st.write(f"**文本描述**：{res['text_content']}")
                        # Streamlit image can take URL or local path
                        st.image(image_source, caption=res['image_name'], width=300)
                        st.write(f"**图片URL**：{image_url}")
