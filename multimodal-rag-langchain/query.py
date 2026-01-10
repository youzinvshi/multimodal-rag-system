from app.interactive import MultimodalRAGInteractive
import argparse

def main():
    parser = argparse.ArgumentParser(description="多模态RAG交互系统")
    parser.add_argument("--mode", type=str, default="cli", choices=["cli", "web"], 
                       help="交互模式：cli（命令行）/ web（GUI界面）")
    parser.add_argument("--debug", action="store_true", help="启用调试模式")
    args = parser.parse_args()
    
    # 初始化交互系统
    rag_interactive = MultimodalRAGInteractive()
    
    # 启动对应模式
    if args.mode == "cli":
        rag_interactive.cli_interactive()
    elif args.mode == "web":
        print("启动GUI交互系统...")
        if args.debug:
            print("调试模式已启用")
        try:
            rag_interactive.web_interactive()
        except Exception as e:
            print(f"启动GUI失败: {e}")
            print("请确保已安装所有依赖：pip install pillow")
            print("或尝试使用命令行模式：python query.py --mode cli")

if __name__ == "__main__":
    main()