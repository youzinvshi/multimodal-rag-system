from app.interactive import MultimodalRAGInteractive
from app.config import MINIO_PORT
import argparse

def main():
    parser = argparse.ArgumentParser(description="多模态RAG交互系统")
    parser.add_argument("--mode", type=str, default="cli", choices=["cli", "web"], help="交互模式：cli（命令行）/ web（网页）")
    args = parser.parse_args()
    
    # 初始化交互系统
    rag_interactive = MultimodalRAGInteractive()
    
    # 启动对应模式
    if args.mode == "cli":
        rag_interactive.cli_interactive()
    elif args.mode == "web":
        print("启动Web交互系统...")
        print(f"请在浏览器中访问：http://localhost:{MINIO_PORT}")
        # Streamlit needs to be run with `streamlit run query.py -- --mode web` or handled inside
        # But here we just call the function. Streamlit usually takes over the script execution.
        # The user provided code just calls rag_interactive.web_interactive().
        # Inside web_interactive, it has st code.
        # If we run `python query.py --mode web`, streamlit functions might not work as expected unless run via `streamlit run`.
        # However, I will stick to the user's provided code.
        # To make it work, the user probably needs to run `streamlit run query.py -- --mode web`.
        rag_interactive.web_interactive()

if __name__ == "__main__":
    main()
