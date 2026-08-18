import os
from dotenv import load_dotenv

# 加载项目根目录下的 .env 文件
load_dotenv()

class Settings:
    # --- 模型 API 配置 ---
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
    QWEN_API_KEY = os.getenv("QWEN_API_KEY", "")
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
    DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")

    # --- 数据库连接配置 ---
    REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    MILVUS_URI = os.getenv("MILVUS_URI", "http://localhost:19530")

    # --- MinIO (S3) 配置 ---
    MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
    MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "admin")
    MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "Password123!")
    MINIO_SECURE = os.getenv("MINIO_SECURE", "False").lower() in ('true', '1', 't')

    # --- CV 视觉模型服务地址 (补上缺失的这三个属性) ---
    CV_GENERATION_URL = os.getenv("CV_GENERATION_URL", "http://localhost:8001/api/v1/generate")
    CV_DETECTION_URL = os.getenv("CV_DETECTION_URL", "http://localhost:8002/api/v1/detect")
    CV_EVALUATION_URL = os.getenv("CV_EVALUATION_URL", "http://localhost:8003/api/v1/evaluate")

# 实例化全局单例配置
settings = Settings()