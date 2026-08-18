import aiohttp
import json
from typing import Dict, List, Any
from agent.core.config import settings

class AliyunMCPRegistry:
    """阿里云 MCP 工具自动注册中心"""
    
    _tools_cache: List[Dict[str, Any]] = []
    _endpoint = "https://dashscope.aliyuncs.com/api/v1/mcps/WanImage/mcp"

    @classmethod
    async def fetch_tools(cls) -> List[Dict[str, Any]]:
        """获取所有可用的工具列表及参数 Schema"""
        if cls._tools_cache:
            return cls._tools_cache

        headers = {
            "Authorization": f"Bearer {settings.DASHSCOPE_API_KEY}",
            "Content-Type": "application/json"
        }
        payload = {
            "jsonrpc": "2.0",
            "id": "registry-init",
            "method": "tools/list"
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(cls._endpoint, headers=headers, json=payload) as response:
                response.raise_for_status()
                data = await response.json()
                
                # 提取工具列表并缓存
                cls._tools_cache = data.get("result", {}).get("tools", [])
                print(f"[MCP Registry] 成功自动加载了 {len(cls._tools_cache)} 个云端工具。")
                return cls._tools_cache

    @classmethod
    async def get_tool_schema_string(cls) -> str:
        """把工具列表转成文本，方便喂给大模型 (Node 3)"""
        tools = await cls.fetch_tools()
        # 精简一下，只保留工具名、描述和 inputSchema
        simplified_tools = [
            {
                "name": t.get("name"),
                "description": t.get("description"),
                "inputSchema": t.get("inputSchema")
            }
            for t in tools
        ]
        return json.dumps(simplified_tools, ensure_ascii=False, indent=2)

mcp_registry = AliyunMCPRegistry()