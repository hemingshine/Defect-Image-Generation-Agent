import asyncio
import os
from typing import Dict, Any
from openai import AsyncOpenAI  # 使用异步客户端
from agent.core.state import AgentState
from agent.tools.tavily_api import TavilySearchTool
from agent.core.milvus_client import milvus_manager
from agent.core.config import settings
from agent.core.minio_client import minio_manager
from agent.tools.vision_api import VisionAPITools
from PIL import Image
import io
import uuid
# 初始化异步的 OpenAI 客户端 (阿里云 DashScope 兼容模式)
dashscope_client = AsyncOpenAI(
    api_key=settings.DASHSCOPE_API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

async def _embed_text(text: str, model: str = "text-embedding-v4", dimensions: int = 1024) -> list[float]:
    """调用阿里云 DashScope Embedding API 生成向量 (异步版本)"""
    print(f"[Node 2: Retrieval] 正在将材质 '{text}' 向量化...")
    try:
        response = await dashscope_client.embeddings.create(
            model=model,
            input=text,
            dimensions=dimensions,
            encoding_format="float"
        )
        return response.data[0].embedding
    except Exception as e:
        print(f"[Node 2: Retrieval] 向量化失败: {e}")
        # 如果失败，返回一个与维度匹配的零向量占位，防止 Milvus 报错
        return [0.0] * dimensions

def _generate_fallback_image_to_minio() -> str:
    """终极防线：生成一张纯灰色的 1024x1024 图片塞进 MinIO，保证链路不断"""
    img = Image.new('RGB', (1024, 1024), color=(180, 180, 180)) # 纯灰背景
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG')
    img_byte_arr.seek(0)
    
    out_key = f"system_fallback_{uuid.uuid4().hex[:8]}.jpg"
    s3_client = minio_manager.get_client()
    s3_client.put_object(
        Bucket="material-library",
        Key=out_key,
        Body=img_byte_arr.getvalue(),
        ContentType="image/jpeg"
    )
    print(f"[Node 2: Retrieval] 🛡️ 触发终极防弹机制，已动态生成纯色原图: {out_key}")
    return f"s3://material-library/{out_key}"

async def search_milvus_async(material_keyword: str) -> str:
    """去 Milvus 向量库搜索最相似的材料原图，如果为空则用 Tavily 兜底，再不行就自己画一张"""
    try:
        if not material_keyword:
            return _generate_fallback_image_to_minio()

        # 【修复点】绝对要在最外层提前初始化这两个变量，防止没进 if 导致报错
        milvus_success = False 
        best_match_uri = ""

        # 1. 尝试 Milvus
        query_vector = await _embed_text(material_keyword)
        client = milvus_manager.get_client()
        collection_name = "industrial_materials_v1"

        if client.has_collection(collection_name):
            search_res = client.search(
                collection_name=collection_name,
                data=[query_vector],
                limit=1,
                output_fields=["image_uri"]
            )
            if search_res and len(search_res[0]) > 0:
                best_match_uri = search_res[0][0].entity.get("image_uri")
                milvus_success = True
                print(f"[Node 2: Retrieval] Milvus 命中图片: {best_match_uri}")

        # 2. 尝试 Tavily 搜图兜底
        if not milvus_success:
            print("[Node 2: Retrieval] ⚠️ Milvus 暂无该材质，启动 Tavily 智能兜底搜图...")
            tavily_image_url = await TavilySearchTool.search_material_image(material_keyword)
            
            if tavily_image_url:
                print(f"[Node 2: Retrieval] 正在将 Tavily 找的公网图转存入本地 MinIO...")
                best_match_uri = await VisionAPITools._upload_to_minio_from_url(tavily_image_url)
            else:
                # 如果没搜到，直接抛出异常，进入最下方的 except 终极兜底
                raise Exception("Tavily 搜索图片失败或返回为空")

        return best_match_uri
            
    except Exception as e:
        print(f"[Node 2: Retrieval] ❌ 外部图片获取全部失败 ({e})")
        # 3. 终极兜底：自己画一张！
        return _generate_fallback_image_to_minio()

async def node_retrieval(state: AgentState) -> dict:
    if state.get("uploaded_image_uri"):
        print(f"[Node 2: Retrieval] 检测到用户自定义图片，跳过基座库检索。")
        
        # 依然去 Tavily 搜一下工业标准 (缺陷词)，但原图直接用用户的
        defect_kw = state.get("transformed_query", {}).get("defect", "")
        search_context = await TavilySearchTool.search_industrial_standards(defect_kw)
        image_size_str = await VisionAPITools.get_image_size(state["uploaded_image_uri"])
        
        return {
            "material_image_uri": state["uploaded_image_uri"],
            "material_image_size": image_size_str,
            "search_context": search_context
        }
    transformed_query = state.get("transformed_query", {})
    material_kw = transformed_query.get("material", "")
    defect_kw = transformed_query.get("defect", "")

    print(f"\n[Node 2: Retrieval] 开始双路并发检索 (Material: {material_kw}, Defect: {defect_kw})...")

    # 并发执行图片召回和知识搜索，极大压缩等待时间
    milvus_task = search_milvus_async(material_kw)
    tavily_task = TavilySearchTool.search_industrial_standards(defect_kw)

    # gather 会等待两个任务都完成
    material_uri, search_context = await asyncio.gather(milvus_task, tavily_task)
    image_size_str = await VisionAPITools.get_image_size(material_uri)
    print(f"[Node 2: Retrieval] 检索完成！")
    print(f" -> 选定原图: {material_uri} (尺寸: {image_size_str})")

    return {
        "material_image_uri": material_uri,
        "material_image_size": image_size_str, # 存入状态，送给大脑
        "search_context": search_context
    }