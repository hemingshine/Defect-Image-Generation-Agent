import uuid
import base64
import json
import aiohttp
from typing import Dict, Any
from agent.core.config import settings
from agent.core.minio_client import minio_manager

class VisionAPITools:
    """封装对下游视觉微服务以及外部 MCP 服务的调用"""
    
    MOCK_MODE = False

    @classmethod
    async def _download_from_minio_as_bytes(cls, uri: str) -> tuple[bytes, str]:
        """从本地 MinIO 读取图片为字节流，同时返回MIME类型"""
        import mimetypes
        bucket, key = uri.replace("s3://", "").split("/", 1)
        s3_client = minio_manager.get_client()
        response = s3_client.get_object(Bucket=bucket, Key=key)
        image_bytes = response['Body'].read()
        
        # 自动检测MIME类型
        mime_type, _ = mimetypes.guess_type(key)
        mime_type = mime_type or "image/jpeg"
        
        return image_bytes, mime_type

    @classmethod
    async def _get_minio_presigned_url(cls, uri: str, expires_in: int = 3600) -> str:
        """生成MinIO临时公网可访问的预签名URL（阿里云要求）"""
        bucket, key = uri.replace("s3://", "").split("/", 1)
        s3_client = minio_manager.get_client()
        
        presigned_url = s3_client.generate_presigned_url(
            'get_object',
            Params={'Bucket': bucket, 'Key': key},
            ExpiresIn=expires_in
        )
        
        print(f"[Tool 4] 生成MinIO临时公网URL: {presigned_url[:100]}...")
        return presigned_url

    @classmethod
    async def _upload_to_minio_from_url(cls, image_url: str) -> str:
        """将云端生成的图片 URL 下载并存回本地 MinIO"""
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
            async with session.get(image_url) as response:
                response.raise_for_status()
                image_bytes = await response.read()

        out_key = f"defect_gen_{uuid.uuid4().hex[:8]}.png"
        s3_client = minio_manager.get_client()
        s3_client.put_object(
            Bucket="agent-workspace",
            Key=out_key,
            Body=image_bytes,
            ContentType="image/png"
        )
        return f"s3://agent-workspace/{out_key}"

    @classmethod
    async def _call_aliyun_mcp(
        cls, 
        endpoint_url: str, 
        headers: dict, 
        tool_name: str, 
        tool_arguments: dict
    ) -> Dict[str, Any]:
        """
        专门适配阿里云MCP的HTTP POST调用器
        解决官方SSE SDK不兼容问题
        """
        request_id = str(uuid.uuid4())
        mcp_payload = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": tool_arguments
            }
        }
        
        print(f"[MCP Request] 调用工具: {tool_name}, 请求ID: {request_id}")
        
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:
            async with session.post(endpoint_url, headers=headers, json=mcp_payload) as response:
                # 打印详细响应信息用于调试
                response_text = await response.text()
                print(f"[MCP Response] 状态码: {response.status}")
                print(f"[MCP Response] 内容: {response_text[:1000]}...")
                
                response.raise_for_status()
                response_data = json.loads(response_text)
                
                # 检查JSON-RPC级别的错误
                if "error" in response_data:
                    raise Exception(f"MCP JSON-RPC错误: {response_data['error']}")
                
                # 标准化提取结果
                result = response_data.get("result", {})
                is_error = result.get("isError", False)
                content_list = result.get("content", [])
                
                if is_error:
                    error_msg = next((item.get("text") for item in content_list if item.get("type") == "text"), "未知MCP工具执行错误")
                    raise Exception(f"MCP工具执行错误: {error_msg}")
                
                return {"status": "success", "content": content_list}

    @classmethod
    async def generate_defect(cls, material_uri: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Tool 4: 调用阿里云通义万相MCP生成缺陷（HTTP POST版本）"""
        if cls.MOCK_MODE:
            return {"status": "success", "output_uri": f"s3://agent-workspace/mock_{uuid.uuid4().hex[:8]}.jpg"}

        print(f"[Tool 4] 开始通过HTTP POST向阿里云请求缺陷生成...")
        
        try:
            # 1. 生成MinIO临时公网URL（阿里云不支持Base64）
            print("[Tool 4] 步骤1: 生成MinIO临时公网URL")
            public_image_url = await cls._get_minio_presigned_url(material_uri)
            
            # 2. 准备阿里云工具参数
            prompt = params.get("generation_prompt", "generate a defect")
            
            mcp_endpoint = "https://dashscope.aliyuncs.com/api/v1/mcps/WanImage/mcp"
            headers = {
                "Authorization": f"Bearer {settings.DASHSCOPE_API_KEY}",
                "Content-Type": "application/json"
            }
            
            tool_name = "modelstudio_image_edit"
            tool_arguments = {
                "base_image_url": public_image_url,  # 必须是公网URL，不能用Base64
                "prompt": prompt,
                "function": "description_edit",  # 最适合缺陷生成的功能
                "watermark": False,  # 不添加水印
                "n": 1  # 生成1张图片
            }

            # 3. 发起MCP调用
            print("[Tool 4] 步骤2: 调用阿里云MCP工具")
            mcp_result = await cls._call_aliyun_mcp(mcp_endpoint, headers, tool_name, tool_arguments)
            
            # 4. 解析返回的图片URL（完全适配阿里云实际返回格式）
            aliyun_image_url = None
            for item in mcp_result.get("content", []):
                if item.get("type") == "text":
                    try:
                        parsed_text = json.loads(item["text"])
                        # 阿里云实际返回格式：{"request_id":"xxx","results":["https://xxx.png"]}
                        if "results" in parsed_text and len(parsed_text["results"]) > 0:
                            aliyun_image_url = parsed_text["results"][0]
                            break
                        # 兼容其他可能的返回格式
                        elif "url" in parsed_text:
                            aliyun_image_url = parsed_text["url"]
                            break
                        elif "result" in parsed_text and "url" in parsed_text["result"]:
                            aliyun_image_url = parsed_text["result"]["url"]
                            break
                    except json.JSONDecodeError:
                        if item["text"].startswith("http"):
                            aliyun_image_url = item["text"]
                            break

            if not aliyun_image_url:
                raise Exception(f"未能从MCP返回中解析出图片URL。原始返回: {mcp_result['content']}")

            # 5. 转存到本地MinIO
            print(f"[Tool 4] 步骤3: 转存生成的图片到本地MinIO")
            print(f"[Tool 4] 云端图片URL: {aliyun_image_url}")
            local_s3_uri = await cls._upload_to_minio_from_url(aliyun_image_url)
            
            print(f"[Tool 4] 生成成功，本地存储路径: {local_s3_uri}")
            return {
                "status": "success",
                "output_uri": local_s3_uri
            }

        except Exception as e:
            print(f"[Tool 4] MCP调用异常: {e}")
            return {"status": "error", "error": str(e)}

    # 以下方法保持不变
    @classmethod
    async def detect_mask(cls, generation_uri: str) -> Dict[str, Any]:
        payload = {"generation_uri": generation_uri}
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
            async with session.post(settings.CV_DETECTION_URL, json=payload) as response:
                response.raise_for_status()
                return await response.json()

    @classmethod
    async def evaluate_quality(cls, generation_uri: str, mask_uri: str) -> Dict[str, Any]:
        payload = {"generation_uri": generation_uri, "mask_uri": mask_uri}
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
            async with session.post(settings.CV_EVALUATION_URL, json=payload) as response:
                response.raise_for_status()
                return await response.json()