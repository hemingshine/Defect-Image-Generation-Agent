import redis.asyncio as redis
from agent.core.config import settings

class RedisClient:
    """Redis 异步连接池单例"""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(RedisClient, cls).__new__(cls)
            # 使用连接池管理连接，设置 decode_responses=True 直接返回字符串而不是 bytes
            cls._instance.pool = redis.ConnectionPool.from_url(
                settings.REDIS_URL, 
                decode_responses=True
            )
            cls._instance.client = redis.Redis.from_pool(cls._instance.pool)
        return cls._instance

    async def get_client(self) -> redis.Redis:
        return self.client

# 导出一个全局可用的实例
redis_manager = RedisClient()