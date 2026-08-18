import boto3
from botocore.client import Config
from agent.core.config import settings

class MinioClient:
    """MinIO (S3) 连接池单例"""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(MinioClient, cls).__new__(cls)
            protocol = "https" if settings.MINIO_SECURE else "http"
            
            # 初始化 S3 客户端
            cls._instance.client = boto3.client(
                's3',
                endpoint_url=f"{protocol}://{settings.MINIO_ENDPOINT}",
                aws_access_key_id=settings.MINIO_ACCESS_KEY,
                aws_secret_access_key=settings.MINIO_SECRET_KEY,
                config=Config(signature_version='s3v4')
            )
            cls._instance._init_buckets()
            
        return cls._instance

    def _init_buckets(self):
        """项目启动时自动检查并创建必要的存储桶"""
        required_buckets = ['material-library', 'agent-workspace']
        existing_buckets = [b['Name'] for b in self.client.list_buckets().get('Buckets', [])]
        
        for bucket in required_buckets:
            if bucket not in existing_buckets:
                self.client.create_bucket(Bucket=bucket)
                print(f"[MinIO] Successfully created bucket: {bucket}")

    def get_client(self):
        return self.client

minio_manager = MinioClient()