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
    async def get_image_size(cls, uri: str) -> str:
        """[新增] 量一下 MinIO 里这张图的宽和高"""
        import io
        from PIL import Image
        try:
            bucket, key = uri.replace("s3://", "").split("/", 1)
            s3_client = minio_manager.get_client()
            response = s3_client.get_object(Bucket=bucket, Key=key)
            img = Image.open(io.BytesIO(response['Body'].read()))
            return f"{img.width}x{img.height}"
        except Exception:
            return "未知"




    @classmethod
    async def _download_from_minio_as_base64(cls, uri: str, preprocess: dict = None) -> tuple[str, str]:
        """从本地 MinIO 读取，并根据大模型指令进行【缩放/裁切】，最后转 Base64"""
        import mimetypes
        import io
        from PIL import Image

        bucket, key = uri.replace("s3://", "").split("/", 1)
        s3_client = minio_manager.get_client()
        response = s3_client.get_object(Bucket=bucket, Key=key)
        image_bytes = response['Body'].read()

        mime_type, _ = mimetypes.guess_type(key)
        mime_type = mime_type or "image/jpeg"

        # === 核心新增：听从 Node 3 大脑的指令处理图像 ===
        if preprocess:
            img = Image.open(io.BytesIO(image_bytes))
            action = preprocess.get("action", "resize")
            target_size = preprocess.get("target_size", [1024, 1024])
            target_w, target_h = int(target_size[0]), int(target_size[1])

            print(f"[Tool 4] 执行大脑预处理指令: {action} 到 {target_w}x{target_h}")

            if action == "resize":
                # 强行拉伸/缩放
                img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
            elif action == "crop":
                # 中心裁切
                w, h = img.size
                left = (w - target_w) / 2
                top = (h - target_h) / 2
                right = (w + target_w) / 2
                bottom = (h + target_h) / 2
                img = img.crop((left, top, right, bottom))

            # 重新保存回字节流
            out_bytes = io.BytesIO()
            if img.mode in ('RGBA', 'P') and mime_type in ['image/jpeg', 'image/jpg']:
                img = img.convert('RGB') # 去除透明通道防报错
            img_format = img.format if img.format else ('JPEG' if mime_type == 'image/jpeg' else 'PNG')
            img.save(out_bytes, format=img_format)
            image_bytes = out_bytes.getvalue()

        return base64.b64encode(image_bytes).decode('utf-8'), mime_type

    @classmethod
    async def _upload_to_minio_from_url(cls, image_url: str) -> str:
        """将云端生成的图片 URL 下载并存回本地 MinIO"""
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as session:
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
        """专门适配阿里云 MCP 的 HTTP POST 调用器"""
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
                response_text = await response.text()
                
                if response.status != 200:
                    print(f"[MCP Error] 状态码: {response.status}, 内容: {response_text[:500]}")
                response.raise_for_status()
                
                response_data = json.loads(response_text)
                
                if "error" in response_data:
                    raise Exception(f"MCP JSON-RPC错误: {response_data['error']}")
                
                result = response_data.get("result", {})
                is_error = result.get("isError", False)
                content_list = result.get("content", [])
                
                if is_error:
                    error_msg = next((item.get("text") for item in content_list if item.get("type") == "text"), "未知MCP工具执行错误")
                    raise Exception(f"MCP工具执行错误: {error_msg}")
                
                return {"status": "success", "content": content_list}

    # =====================================================================
    # 核心改造点：真正的自动化执行逻辑
    # =====================================================================
    @classmethod
    async def generate_defect(cls, material_uri: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Tool 4: 自动化执行器。
        它不再硬编码工具名，而是完全听命于 Node 3 (Planner) 传来的参数。
        """
        if cls.MOCK_MODE:
            return {"status": "success", "output_uri": f"s3://agent-workspace/mock_{uuid.uuid4().hex[:8]}.jpg"}

        print(f"[Tool 4] 开始执行自动化 MCP 工具调用...")
        
        try:
            preprocess_cmd = params.get("preprocess")
            base64_img, mime_type = await cls._download_from_minio_as_base64(material_uri, preprocess=preprocess_cmd)
            
            data_uri = f"data:{mime_type};base64,{base64_img}"
            tool_name = params.get("selected_tool_name")
            tool_arguments = params.get("tool_arguments", {})
            
            if not tool_name:
                raise Exception("致命错误: Node 3 未指定 'selected_tool_name'")

            # 3. 动态占位符注入拦截器
            # 我们遍历大模型生成的参数字典，只要发现值是 "<INJECT_BASE_IMAGE>"，就把原图 Base64 塞进去
            for key, val in tool_arguments.items():
                if str(val) == "<INJECT_BASE_IMAGE>":
                    tool_arguments[key] = data_uri
                    print(f"  -> [Interceptor] 成功将本地基座原图注入到参数字段: '{key}'")

            # 4. 配置阿里云 MCP 端点并发起调用
            mcp_endpoint = "https://dashscope.aliyuncs.com/api/v1/mcps/WanImage/mcp"
            headers = {
                "Authorization": f"Bearer {settings.DASHSCOPE_API_KEY}",
                "Content-Type": "application/json"
            }
            
            mcp_result = await cls._call_aliyun_mcp(mcp_endpoint, headers, tool_name, tool_arguments)
            
            # 5. 万能提取器：无论返回什么恶心的结构，只要里面藏了 URL，就把它抠出来
            aliyun_image_url = None
            for item in mcp_result.get("content", []):
                # 格式 1: 标准的 image 类型
                if item.get("type") == "image":
                    aliyun_image_url = item.get("url")
                    break
                # 格式 2: text 类型的 JSON 包裹
                elif item.get("type") == "text":
                    try:
                        parsed_text = json.loads(item["text"])
                        # 情况 A: {"url": "https://..."}
                        if "url" in parsed_text:
                            aliyun_image_url = parsed_text["url"]
                            break
                        # 情况 B: {"results": ["https://..."]}  <-- 就是这里！适配当前的阿里云格式
                        elif "results" in parsed_text and isinstance(parsed_text["results"], list) and len(parsed_text["results"]) > 0:
                            aliyun_image_url = parsed_text["results"][0]
                            break
                        # 情况 C: {"output": {"results": [...]}} (部分旧版百炼接口格式)
                        elif "output" in parsed_text and "results" in parsed_text["output"]:
                            aliyun_image_url = parsed_text["output"]["results"][0].get("url", parsed_text["output"]["results"][0])
                            break
                    except json.JSONDecodeError:
                        # 情况 D: 纯文本 URL "https://..."
                        if item["text"].startswith("http"):
                            aliyun_image_url = item["text"]
                            break

            if not aliyun_image_url:
                raise Exception(f"未能从 MCP 返回中解析出图片 URL。原始返回: {mcp_result['content']}")
            # 6. 转存到本地 MinIO (闭环)
            print(f"[Tool 4] 获取到云端图片: {aliyun_image_url}，正在转存本地 MinIO...")
            local_s3_uri = await cls._upload_to_minio_from_url(aliyun_image_url)
            
            return {
                "status": "success",
                "output_uri": local_s3_uri
            }

        except Exception as e:
            print(f"[Tool 4] 自动化执行异常: {e}")
            return {"status": "error", "error": str(e)}

    # ... detect_mask 和 evaluate_quality 方法保持不变，继续走本地的 8002/8003 端口 ...
    @classmethod
    async def detect_mask(cls, generation_uri: str) -> Dict[str, Any]:
        payload = {"generation_uri": generation_uri}
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
            async with session.post(settings.CV_DETECTION_URL, json=payload) as response:
                response.raise_for_status()
                return await response.json()

    @classmethod
    async def evaluate_quality(cls, material_uri: str, generation_uri: str, expected_defect: str) -> Dict[str, Any]:
        """Tool 6: 调用本地质量评估模型 (融合 YOLO 和 SSIM)"""
        if cls.MOCK_MODE:
            return {"status": "success", "evaluation": {"is_valid": True, "reason": "Mock Pass"}}

        # 核心修改：把原图 URI 和 期望的缺陷类型 传给下游 FastAPI
        payload = {
            "material_uri": material_uri,
            "generation_uri": generation_uri,
            "expected_defect": expected_defect
        }
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as session:
            async with session.post(settings.CV_EVALUATION_URL, json=payload) as response:
                response.raise_for_status()
                return await response.json()