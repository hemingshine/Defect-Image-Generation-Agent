import os
import uuid
import asyncio
from dotenv import load_dotenv
from PIL import Image
from openai import AsyncOpenAI
from pymilvus import MilvusClient, DataType

# 引入我们写好的 MinIO 单例
from agent.core.minio_client import minio_manager

load_dotenv()

# 初始化阿里云 DashScope 异步客户端
dashscope_client = AsyncOpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

# 常量配置
COLLECTION_NAME = "industrial_materials_v2"
EMBEDDING_DIM = 1024  # text-embedding-v4 的维度
DATASET_DIR = "./pictures"

async def get_embedding(text: str) -> list[float]:
    """调用阿里云 DashScope 生成文本向量"""
    print(f"  [DashScope] 正在为材质标签 '{text}' 生成向量...")
    response = await dashscope_client.embeddings.create(
        model="text-embedding-v4",
        input=text,
        dimensions=EMBEDDING_DIM,
        encoding_format="float"
    )
    return response.data[0].embedding

def upload_to_minio_and_get_info(filepath: str, filename: str) -> dict:
    """上传图片到 MinIO，并获取其分辨率和 S3 URI"""
    s3_client = minio_manager.get_client()
    bucket_name = "material-library"
    
    # 获取分辨率
    with Image.open(filepath) as img:
        resolution = f"{img.width}x{img.height}"
    
    # 为了防止重名，加上 uuid
    safe_key = f"{uuid.uuid4().hex[:8]}_{filename}"
    
    # 上传文件
    s3_client.upload_file(
        Filename=filepath,
        Bucket=bucket_name,
        Key=safe_key
    )
    
    s3_uri = f"s3://{bucket_name}/{safe_key}"
    print(f"  [MinIO] 成功上传: {s3_uri} (分辨率: {resolution})")
    return {"uri": s3_uri, "resolution": resolution}

async def init_milvus_collection(client: MilvusClient):
    """初始化 Milvus 集合与 Schema"""
    if client.has_collection(COLLECTION_NAME):
        print(f"🧹 发现旧集合 '{COLLECTION_NAME}'，正在删除重建...")
        client.drop_collection(COLLECTION_NAME)

    # 1. 定义 Schema
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=True)
    schema.add_field(field_name="material_id", datatype=DataType.VARCHAR, is_primary=True, max_length=100)
    schema.add_field(field_name="material_type", datatype=DataType.VARCHAR, max_length=100)
    schema.add_field(field_name="image_uri", datatype=DataType.VARCHAR, max_length=200)
    schema.add_field(field_name="resolution", datatype=DataType.VARCHAR, max_length=50)
    schema.add_field(field_name="embedding", datatype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM)

    # 2. 定义索引参数 (使用余弦相似度 COSINE)
    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="embedding",
        metric_type="COSINE",
        index_type="AUTOINDEX"
    )

    # 3. 创建集合
    client.create_collection(
        collection_name=COLLECTION_NAME,
        schema=schema,
        index_params=index_params
    )
    print(f"✅ Milvus 集合 '{COLLECTION_NAME}' (Dim: {EMBEDDING_DIM}) 创建并索引完毕！")

async def main():
    print("=============================================")
    print("🚀 开始初始化工业物料向量库与对象存储")
    print("=============================================")

    # 检查数据集目录
    if not os.path.exists(DATASET_DIR):
        print(f"❌ 找不到 {DATASET_DIR} 目录，请先创建并放入测试图片。")
        return

    image_files = [f for f in os.listdir(DATASET_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not image_files:
        print(f"❌ {DATASET_DIR} 目录为空，请放入测试图片。")
        return

    milvus_client = MilvusClient(uri=os.getenv("MILVUS_URI", "http://localhost:19530"))
    
    # 1. 初始化 Milvus 结构
    await init_milvus_collection(milvus_client)

    # 2. 遍历处理图片
    insert_data = []
    print(f"\n📦 开始处理 {len(image_files)} 张材质图片...")
    
    for filename in image_files:
        print(f"\n>>> 处理文件: {filename}")
        filepath = os.path.join(DATASET_DIR, filename)
        
        # 提取材质类型 (假设文件名为: 木材_01.jpg -> 提取出 "木材")
        material_type = filename.split('_')[0].split('.')[0]
        
        # A. 上传 MinIO
        file_info = upload_to_minio_and_get_info(filepath, filename)
        
        # B. 获取文本特征向量
        embedding_vector = await get_embedding(material_type)
        
        # C. 组装数据行
        material_id = str(uuid.uuid4())
        insert_data.append({
            "material_id": material_id,
            "material_type": material_type,
            "image_uri": file_info["uri"],
            "resolution": file_info["resolution"],
            "embedding": embedding_vector
        })

    # 3. 批量插入 Milvus
    if insert_data:
        print("\n💾 正在将数据批量写入 Milvus...")
        res = milvus_client.insert(
            collection_name=COLLECTION_NAME,
            data=insert_data
        )
        print(f"🎉 成功插入 {res['insert_count']} 条材质数据！")
        
        # 加载到内存使其可被检索
        milvus_client.load_collection(COLLECTION_NAME)
        print("✅ 集合已 load 进内存，可以开始实时检索了！")

if __name__ == "__main__":
    asyncio.run(main())