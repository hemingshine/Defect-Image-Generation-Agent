from pymilvus import MilvusClient as PyMilvusClient
from agent.core.config import settings

class MilvusClient:
    """Milvus 向量数据库连接单例"""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(MilvusClient, cls).__new__(cls)
            # 初始化 Milvus 客户端
            cls._instance.client = PyMilvusClient(uri=settings.MILVUS_URI)
            cls._instance._check_collection()
            
        return cls._instance

    def _check_collection(self):
        """检查核心集合是否存在"""
        collection_name = "industrial_materials_v1"
        if not self.client.has_collection(collection_name):
            print(f"[Milvus] Warning: Collection '{collection_name}' does not exist yet. Please initialize data.")
        else:
            self.client.load_collection(collection_name)
            
    def get_client(self) -> PyMilvusClient:
        return self.client

milvus_manager = MilvusClient()