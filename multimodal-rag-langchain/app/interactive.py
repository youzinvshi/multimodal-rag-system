# 在文件开头修改导入部分
import os
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
from .retrieval import get_multimodal_retriever
from .config import IMAGE_FOLDER

# 修改 __init__ 方法，移除 MinIO 相关代码
class MultimodalRAGInteractive:
    """多模态RAG交互类：支持命令行+GUI交互"""
    def __init__(self):
        self.retriever = get_multimodal_retriever()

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
                        print(f"\n{idx}. 相似度：{res['similarity']}")
                        print(f"   文本描述：{res['text_content']}")
                        print(f"   图片名称：{res['image_name']}")
                        print(f"   图片路径：{res['image_path']}")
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
                        "image_path": doc.metadata.get("image_path"),
                        "text_content": doc.page_content,
                        "similarity": similarity
                    })
                
                print(f"\n基础检索结果（Top-{len(results)}）：")
                # 输出结果
                for idx, res in enumerate(results, 1):
                    print(f"\n{idx}. 相似度：{res.get('similarity', 'N/A')}")
                    print(f"   文本描述：{res['text_content']}")
                    print(f"   图片名称：{res['image_name']}")
                    if res.get('image_path'):
                        print(f"   图片路径：{res['image_path']}")
                    print("-"*50)

    def web_interactive(self):
        """GUI交互模式（基于Tkinter）"""
        try:
            import tkinter as tk
            from tkinter import ttk, messagebox
            from PIL import Image, ImageTk
        except ImportError as e:
            print(f"GUI依赖缺失: {e}")
            print("请安装依赖：pip install pillow")
            return
        
        # 创建主窗口
        self.root = tk.Tk()
        self.root.title("多模态RAG检索系统")
        self.root.geometry("1200x800")
        
        # 设置样式
        style = ttk.Style()
        style.configure("Title.TLabel", font=("Arial", 16, "bold"))
        style.configure("Header.TLabel", font=("Arial", 12, "bold"))
        
        # 创建主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 标题
        title_label = ttk.Label(main_frame, text="🖼️ 多模态RAG检索系统", style="Title.TLabel")
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # 左侧配置面板
        config_frame = ttk.LabelFrame(main_frame, text="检索配置", padding="10")
        config_frame.grid(row=1, column=0, sticky=tk.N, padx=(0, 10))
        
        # 检索模式选择
        ttk.Label(config_frame, text="检索模式:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.mode_var = tk.StringVar(value="基础检索")
        mode_combo = ttk.Combobox(config_frame, textvariable=self.mode_var, 
                                 values=["基础检索", "混合检索"], state="readonly", width=15)
        mode_combo.grid(row=0, column=1, pady=5)
        mode_combo.bind("<<ComboboxSelected>>", self.on_mode_change)
        
        # 返回结果数
        ttk.Label(config_frame, text="返回结果数:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.top_k_var = tk.IntVar(value=5)
        top_k_spin = ttk.Spinbox(config_frame, from_=1, to=10, textvariable=self.top_k_var, width=15)
        top_k_spin.grid(row=1, column=1, pady=5)
        
        # 查询输入
        ttk.Label(config_frame, text="查询文本:").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.query_var = tk.StringVar()
        query_entry = ttk.Entry(config_frame, textvariable=self.query_var, width=20)
        query_entry.grid(row=2, column=1, pady=5)
        query_entry.bind("<Return>", lambda e: self.start_search())
        
        # 过滤条件（初始隐藏）
        self.filter_frame = ttk.Frame(config_frame)
        ttk.Label(self.filter_frame, text="过滤字段:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.filter_key_var = tk.StringVar(value="text_content")
        filter_key_entry = ttk.Entry(self.filter_frame, textvariable=self.filter_key_var, width=15)
        filter_key_entry.grid(row=0, column=1, pady=2)
        
        ttk.Label(self.filter_frame, text="过滤值:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.filter_value_var = tk.StringVar()
        filter_value_entry = ttk.Entry(self.filter_frame, textvariable=self.filter_value_var, width=15)
        filter_value_entry.grid(row=1, column=1, pady=2)
        
        # 检索按钮
        search_button = ttk.Button(config_frame, text="开始检索", command=self.start_search)
        search_button.grid(row=4, column=0, columnspan=2, pady=20)
        
        # 右侧结果显示区域
        results_frame = ttk.LabelFrame(main_frame, text="检索结果", padding="10")
        results_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(10, 0))
        
        # 创建滚动区域
        self.canvas = tk.Canvas(results_frame)
        scrollbar = ttk.Scrollbar(results_frame, orient="vertical", command=self.canvas.yview)
        self.scrollable_frame = ttk.Frame(self.canvas)
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        
        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=scrollbar.set)
        
        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # 状态标签
        self.status_var = tk.StringVar(value="就绪")
        status_label = ttk.Label(main_frame, textvariable=self.status_var)
        status_label.grid(row=2, column=0, columnspan=2, pady=10)
        
        # 配置网格权重
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        results_frame.columnconfigure(0, weight=1)
        results_frame.rowconfigure(0, weight=1)
        
        # 启动主循环
        self.root.mainloop()
    
    def on_mode_change(self, event=None):
        """切换检索模式时显示/隐藏过滤条件"""
        if self.mode_var.get() == "混合检索":
            self.filter_frame.grid(row=3, column=0, columnspan=2, pady=10)
        else:
            self.filter_frame.grid_remove()
    
    def start_search(self):
        """开始检索（在新线程中执行）"""
        query = self.query_var.get().strip()
        if not query:
            messagebox.showwarning("输入错误", "请输入查询文本")
            return
        
        # 在新线程中执行检索，避免界面卡顿
        thread = threading.Thread(target=self.perform_search, args=(query,))
        thread.daemon = True
        thread.start()
    
    def perform_search(self, query):
        """执行检索并更新界面"""
        try:
            self.root.after(0, lambda: self.status_var.set("正在检索..."))
            
            # 获取配置
            retrieval_mode = self.mode_var.get()
            top_k = self.top_k_var.get()
            
            if retrieval_mode == "混合检索":
                filter_key = self.filter_key_var.get()
                filter_value = self.filter_value_var.get()
                if not filter_key or not filter_value:
                    self.root.after(0, lambda: messagebox.showwarning(
                        "输入错误", "混合检索需要填写过滤字段和过滤值"
                    ))
                    return
                
                results = self.retriever.hybrid_search(query, filter_key, filter_value)
            else:
                docs = self.retriever._get_relevant_documents(query)
                results = []
                for doc in docs:
                    score = doc.metadata.get("score")
                    similarity = "N/A"
                    if score is not None:
                        similarity = f"{score:.4f} (Distance)"
                        
                    results.append({
                        "image_name": doc.metadata["image_name"],
                        "image_path": doc.metadata.get("image_path"),
                        "text_content": doc.page_content,
                        "similarity": similarity
                    })
            
            # 在主线程中更新界面
            self.root.after(0, lambda: self.display_results(results[:top_k]))
            self.root.after(0, lambda: self.status_var.set(f"检索完成，找到 {len(results)} 条结果"))
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("检索错误", str(e)))
            self.root.after(0, lambda: self.status_var.set("检索出错"))
    
    def display_results(self, results):
        """显示检索结果"""
        # 清空之前的结果
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
        
        if not results:
            no_results_label = ttk.Label(self.scrollable_frame, text="未找到相关结果")
            no_results_label.pack(pady=50)
            return
        
        for idx, res in enumerate(results, 1):
            # 创建结果框架
            result_frame = ttk.Frame(self.scrollable_frame, relief="ridge", padding="10")
            result_frame.pack(fill="x", pady=5, padx=5)
            
            # 结果标题
            title_text = f"结果 {idx}（相似度：{res.get('similarity', 'N/A')}）"
            title_label = ttk.Label(result_frame, text=title_text, style="Header.TLabel")
            title_label.grid(row=0, column=0, columnspan=2, sticky=tk.W, pady=(0, 10))
            
            # 文本描述
            text_label = ttk.Label(result_frame, text=f"文本描述：{res['text_content']}", wraplength=500)
            text_label.grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=(0, 10))
            
            # 图片显示
            image_frame = ttk.Frame(result_frame)
            image_frame.grid(row=2, column=0, sticky=tk.W, padx=(0, 20))
            
            # 尝试从本地路径加载图片
            image_source = None
            if res.get('image_path') and os.path.exists(res.get('image_path')):
                try:
                    img = Image.open(res['image_path'])
                    img.thumbnail((300, 300))
                    photo = ImageTk.PhotoImage(img)
                    image_label = ttk.Label(image_frame, image=photo)
                    image_label.image = photo  # 保持引用
                    image_label.pack()
                    image_source = "本地文件"
                except Exception as e:
                    print(f"加载本地图片失败: {e}")
                    image_source = "加载失败"
            else:
                image_source = "图片文件不存在"
            
            # 如果图片加载失败，显示占位符
            if not image_source == "本地文件":
                placeholder = ttk.Label(image_frame, text=f"[{image_source}]", width=30, height=10)
                placeholder.pack()
            
            # 元数据信息
            info_frame = ttk.Frame(result_frame)
            info_frame.grid(row=2, column=1, sticky=tk.W)
            
            info_text = f"图片名称：{res['image_name']}\n"
            info_text += f"图片路径：{res.get('image_path', 'N/A')}\n"
            
            info_label = ttk.Label(info_frame, text=info_text, justify=tk.LEFT)
            info_label.pack(anchor=tk.W)
            
            # 分隔线
            separator = ttk.Separator(self.scrollable_frame, orient="horizontal")
            separator.pack(fill="x", pady=10)