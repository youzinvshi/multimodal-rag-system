import os
import urllib.request
import stat
import pandas as pd
from PIL import Image, ImageDraw
import platform

# 配置
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data/flickr30k_images")
IMAGES_DIR = os.path.join(DATA_DIR, "flickr30k_images")
METADATA_FILE = os.path.join(DATA_DIR, "results.csv")
MINIO_PATH = os.path.join(PROJECT_ROOT, "minio")

def download_minio():
    """下载 MinIO 二进制文件 (MacOS ARM64)"""
    if os.path.exists(MINIO_PATH):
        print(f"✅ MinIO 已存在: {MINIO_PATH}")
        return

    system = platform.system()
    machine = platform.machine()
    
    print(f"正在检测系统: {system} {machine}")
    
    if system == "Darwin" and machine == "arm64":
        url = "https://dl.min.io/server/minio/release/darwin-arm64/minio"
    elif system == "Darwin" and machine == "x86_64":
        url = "https://dl.min.io/server/minio/release/darwin-amd64/minio"
    else:
        print("⚠️ 无法自动下载 MinIO，请手动安装: brew install minio")
        return

    print(f"⬇️ 正在下载 MinIO... ({url})")
    try:
        urllib.request.urlretrieve(url, MINIO_PATH)
        st = os.stat(MINIO_PATH)
        os.chmod(MINIO_PATH, st.st_mode | stat.S_IEXEC)
        print("✅ MinIO 下载并设置权限成功")
    except Exception as e:
        print(f"❌ 下载失败: {e}")

def generate_dummy_data():
    """生成测试用的假数据"""
    if not os.path.exists(IMAGES_DIR):
        os.makedirs(IMAGES_DIR)
    
    # 检查是否已有数据（如果图片数量大于 10，则认为是真实数据，跳过生成）
    existing_images = [f for f in os.listdir(IMAGES_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if len(existing_images) > 10:
        print(f"✅ 检测到 {len(existing_images)} 张现有图片，跳过生成测试数据")
        return

    # 模拟数据：颜色与描述
    data = [
        ("red_circle.jpg", "red", "A red circle on a white background"),
        ("blue_square.jpg", "blue", "A blue square shape"),
        ("green_triangle.jpg", "green", "A green triangle"),
        ("yellow_star.jpg", "yellow", "A shiny yellow star"),
        ("dog_sketch.jpg", "black", "A simple sketch of a dog running"),
    ]
    
    csv_data = []
    print("🎨 正在生成测试图片...")
    
    for filename, color, desc in data:
        file_path = os.path.join(IMAGES_DIR, filename)
        if not os.path.exists(file_path):
            # 创建简单的纯色图或图形
            img = Image.new('RGB', (224, 224), color='white')
            draw = ImageDraw.Draw(img)
            
            if "circle" in filename:
                draw.ellipse([50, 50, 174, 174], fill=color)
            elif "square" in filename:
                draw.rectangle([50, 50, 174, 174], fill=color)
            elif "triangle" in filename:
                draw.polygon([(112, 50), (50, 174), (174, 174)], fill=color)
            elif "dog" in filename:
                draw.text((80, 100), "DOG", fill=color)
            else:
                draw.rectangle([50, 50, 174, 174], fill=color)
                
            img.save(file_path)
            print(f"  - 创建图片: {filename}")
        
        # Flickr30k 格式: image_name| comment_number| comment
        csv_data.append({
            "image_name": filename,
            "comment_number": "0",
            "comment": desc
        })

    # 生成 CSV
    if not os.path.exists(METADATA_FILE):
        df = pd.DataFrame(csv_data)
        # 模拟 | 分隔符
        with open(METADATA_FILE, 'w') as f:
            f.write("image_name| comment_number| comment\n")
            for item in csv_data:
                f.write(f"{item['image_name']}| {item['comment_number']}| {item['comment']}\n")
        print(f"✅ 生成元数据文件: {METADATA_FILE}")
    else:
        print(f"ℹ️ 元数据文件已存在，跳过生成")

def main():
    print("="*50)
    print("  Multimodal RAG 快速启动助手")
    print("="*50)
    
    # 1. 准备 MinIO
    download_minio()
    
    # 2. 准备数据
    generate_dummy_data()
    
    print("\n✅ 环境准备完成！请按以下步骤运行：")
    print("\n1. 启动 MinIO 服务 (在单独终端运行):")
    print(f"   export MINIO_DISK_USAGE_CRAWL_DEBUG=off")
    print(f"   export MINIO_STORAGE_CLASS_STANDARD=EC:0")
    print(f"   ./minio server ./minio_data --console-address ':9001'")
    print("\n2. 执行 ETL 流程 (在当前终端):")
    print("   python main.py")
    print("\n3. 启动交互系统:")
    print("   python query.py --mode cli")

if __name__ == "__main__":
    main()
