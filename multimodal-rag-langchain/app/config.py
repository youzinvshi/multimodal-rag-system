import os
from dotenv import load_dotenv

load_dotenv()

# MinIO配置
MINIO_PORT = 9700
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", f"localhost:{MINIO_PORT}") # 端口修正为用户实际使用的 9001
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin")
# MINIO_BUCKET = os.getenv("MINIO_BUCKET", "multimodal-rag")
MINIO_BUCKET = "flickr30k_images" # 零拷贝模式：直接使用数据文件夹名作为 Bucket

# 数据路径配置
DATA_PATH = "data/flickr30k_images"
IMAGE_FOLDER = os.path.join(DATA_PATH, "flickr30k_images")
METADATA_FILE = os.path.join(DATA_PATH, "results.csv")

# 输出路径配置
OUTPUT_PATH = "output"
os.makedirs(OUTPUT_PATH, exist_ok=True)

FAISS_INDEX_PATH = os.path.join(OUTPUT_PATH, "faiss_index")
SQLITE_DB_PATH = os.path.join(OUTPUT_PATH, "metadata.db")
FAISS_ID_MAPPING = os.path.join(OUTPUT_PATH, "faiss_id_mapping.json")

# 模型配置
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
LOCAL_CLIP_PATH = "./models/clip-vit-base-patch32/clip-vit-base-patch32"  # 本地模型路径

# 检索配置
TOP_K = 5
CANDIDATE_K = TOP_K * 10  # 混合检索候选集大小

# 调试配置
MAX_DOCS_LIMIT = None  # 设置为整数（如 100）可仅加载前 100 条数据进行快速测试，设置为 None 则加载全量
