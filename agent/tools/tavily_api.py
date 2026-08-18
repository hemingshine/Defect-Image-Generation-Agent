import aiohttp
from agent.core.config import settings

class TavilySearchTool:
    """封装 Tavily 搜索引擎 API，用于获取工业缺陷标准"""
    
    BASE_URL = "https://api.tavily.com/search"

    @classmethod
    async def search_industrial_standards(cls, query: str) -> str:
        """
        根据缺陷关键词搜索相关网页，并返回合并后的摘要文本。
        """
        if not settings.TAVILY_API_KEY:
            print("[Tavily Warning] 未配置 TAVILY_API_KEY，跳过在线搜索。")
            return "未配置搜索引擎，无外部参考标准。"
            
        # 优化搜索词，加上领域限定，让结果更偏向工业质检和视觉特征
        search_query = f"工业材质 表面缺陷 {query} 视觉特征 尺寸范围 表现形式"
        print(f"[Tavily] 正在联网搜索工业标准: '{search_query}'...")
        
        payload = {
            "api_key": settings.TAVILY_API_KEY,
            "query": search_query,
            "search_depth": "basic",
            "include_answer": True,  # 让 Tavily 直接生成总结性回答
            "max_results": 3         # 兜底用，取前3个网页
        }

        # 设置超时时间，防止搜索卡死影响整个 Agent
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session:
            try:
                async with session.post(cls.BASE_URL, json=payload) as response:
                    if response.status != 200:
                        error_text = await response.text()
                        print(f"[Tavily Error] 接口报错: {response.status} - {error_text}")
                        return "搜索失败，无法获取外部参考标准。"
                    
                    data = await response.json()
                    
                    # 1. 优先使用 Tavily 自动总结的 Answer
                    if data.get("answer"):
                        return data["answer"]
                    
                    # 2. 如果没有 Answer，手动拼接网页摘要
                    results = data.get("results", [])
                    if not results:
                        return "搜索引擎未找到相关的工业标准。"
                        
                    context = "\n".join([f"- {r.get('content')}" for r in results])
                    return context
                    
            except Exception as e:
                print(f"[Tavily Error] 搜索引擎调用异常: {e}")
                return "网络异常，搜索跳过。"
    
    @classmethod
    async def search_material_image(cls, material_name: str) -> str:
        """
        [新增] 当 Milvus 为空时，去网上搜一张材质背景图的 URL
        """
        if not settings.TAVILY_API_KEY:
            return ""
            
        search_query = f"{material_name} 材质 纹理 背景 高清 无水印"
        print(f"[Tavily] 正在联网搜图: '{search_query}'...")
        
        payload = {
            "api_key": settings.TAVILY_API_KEY,
            "query": search_query,
            "search_depth": "basic",
            "include_images": True, # 开启图片搜索
            "include_answer": False,
            "max_results": 1
        }

        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session:
            try:
                async with session.post(cls.BASE_URL, json=payload) as response:
                    response.raise_for_status()
                    data = await response.json()
                    
                    images = data.get("images", [])
                    if images and len(images) > 0:
                        print(f"[Tavily] 成功在网上找到 {material_name} 的原图!")
                        return images[0]
                    return ""
            except Exception as e:
                print(f"[Tavily Error] 搜图异常: {e}")
                return ""