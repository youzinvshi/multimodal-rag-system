from langchain_core.embeddings import Embeddings
from transformers import CLIPProcessor, CLIPModel
import torch
import numpy as np
from .config import LOCAL_CLIP_PATH, CLIP_MODEL_ID
import os

class LocalCLIPEmbeddings(Embeddings):
    """支持本地模型的CLIP Embeddings，兼容LangChain接口"""
    def __init__(self, model_name_or_path: str = None, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # 优先加载本地模型，无本地模型则从HuggingFace下载
        self.model_path = model_name_or_path or (LOCAL_CLIP_PATH if os.path.exists(LOCAL_CLIP_PATH) else CLIP_MODEL_ID)
        
        # 加载模型和处理器
        # 强制设置 low_cpu_mem_usage=False 以避免 meta tensor 问题
        try:
            # 尝试显式指定 device_map="cpu" 以防止模型加载到 meta 设备
            self.model = CLIPModel.from_pretrained(self.model_path, low_cpu_mem_usage=False, device_map="cpu")
        except Exception:
            # 如果失败（例如未安装 accelerate），回退到仅禁用 low_cpu_mem_usage
            self.model = CLIPModel.from_pretrained(self.model_path, low_cpu_mem_usage=False)
            
        self.model = self.model.to(self.device)
        self.processor = CLIPProcessor.from_pretrained(self.model_path, use_fast=True)
        
        # super().__init__(model_name=self.model_path)  # 继承LangChain ClipEmbeddings

    def embed_query(self, text: str) -> list[float]:
        """文本转向量（LangChain标准接口）"""
        return self.embed_documents([text])[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """批量文本转向量（LangChain标准接口），增加 Batch 处理优化 CPU 性能"""
        batch_size = 32 # CPU 推荐 32，GPU 可适当调大
        all_embeddings = []
        
        # 分批处理，避免内存溢出并利用向量化加速
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            try:
                inputs = self.processor(text=batch_texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
                with torch.no_grad():
                    batch_embeddings = self.model.get_text_features(**inputs)
                
                # 归一化
                batch_embeddings = batch_embeddings.cpu().numpy()
                norms = np.linalg.norm(batch_embeddings, axis=1, keepdims=True)
                # 避免除以零
                norms[norms == 0] = 1e-10
                batch_embeddings = batch_embeddings / norms
                
                all_embeddings.extend(batch_embeddings.tolist())
            except Exception as e:
                print(f"Error embedding batch {i}: {e}")
                # 出错时填充零向量或跳过，这里选择填充零向量以保持索引对齐
                all_embeddings.extend([[0.0] * 512] * len(batch_texts))
                
        return all_embeddings

    def embed_image(self, image_path: str) -> list[float]:
        """图片转向量（扩展接口，支持以图搜图）"""
        from PIL import Image
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            embeddings = self.model.get_image_features(**inputs)
        embeddings = embeddings.cpu().numpy()[0]
        return (embeddings / np.linalg.norm(embeddings)).tolist()

# 全局Embeddings实例
def get_clip_embeddings():
    return LocalCLIPEmbeddings()
