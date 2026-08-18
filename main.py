import uuid
import uvicorn
import json
from fastapi import FastAPI, HTTPException, BackgroundTasks, File, UploadFile, Form
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional

# 引入我们编译好的 LangGraph App 实例
from agent.graph import agent_app
from agent.core.config import settings

# 【修复点 1】引入 minio_manager，否则后面存图会报 NameError
from agent.core.minio_client import minio_manager 

# 初始化 FastAPI 应用
app = FastAPI(
    title="工业级语义缺陷样本生成 Agent 系统",
    description="基于 LangGraph + DeepSeek 反思机制 + YOLO 动态掩码验证的缺陷图智能化生成闭环系统",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# 1. 定义响应的 Pydantic 数据模型 (废弃 Request 模型)
# ==========================================
class DefectGenerateResponse(BaseModel):
    status: str = Field(..., description="任务执行状态: success 或 error")
    session_id: str = Field(..., description="当前执行的会话ID")
    final_response: str = Field(..., description="Agent 给用户的文字总结和诊断结论")
    defect_image_uri: Optional[str] = Field(None, description="最终生成的缺陷图在 MinIO 中的 S3 路径")
    retry_count: int = Field(..., description="经历的自我反思与重试修正次数")
    error_flag: bool = Field(..., description="是否触发了优雅降级（True 代表未达到检测算法的完美标准，但提供了最优解）")

# ==========================================
# 2. 核心路由 API 接口
# ==========================================
@app.post(
    "/api/v1/agent/generate", 
    summary="一键触发缺陷语义对抗生成工作流 (实时流式输出)"
    # 注意：我们去掉了 response_model，因为流式返回不再是单一的 JSON 对象
)
async def api_generate_defect(
    user_input: str = Form(..., description="用户的自然语言生成指令"),
    session_id: Optional[str] = Form(None, description="会话ID"),
    file: UploadFile = File(None, description="可选的用户自定义原图")
):
    current_session_id = session_id or f"session_{uuid.uuid4().hex[:12]}"
    uploaded_uri = None
    
    print(f"\n=====================================================")
    print(f"📥 [API Request] 收到全新流式生成请求 | Session: {current_session_id}")
    print(f"=====================================================")
    
    # --- 文件处理逻辑保持不变 ---
    if file and file.filename and file.filename != "":
        file_bytes = await file.read()
        out_key = f"user_upload_{uuid.uuid4().hex[:8]}_{file.filename}"
        s3_client = minio_manager.get_client()
        s3_client.put_object(
            Bucket="agent-workspace", 
            Key=out_key,
            Body=file_bytes,
            ContentType=file.content_type
        )
        uploaded_uri = f"s3://agent-workspace/{out_key}"
    else:
        print("💡 当前请求未携带图片，将启动自动检索。")

    initial_state = {
        "session_id": current_session_id,
        "user_input": user_input,
        "uploaded_image_uri": uploaded_uri,
        "retry_count": 0,
        "error_flag": False,
        "evaluation_result": {},
        "generation_params": {},
        "defect_generation_uri": "",
        "defect_mask_uri": "",
        "final_response": "",
        "transformed_query": {}
    }

    # --- 核心修改：定义异步生成器，逐步抛出执行状态 ---
    async def event_generator():
        try:
            # astream 会在每个 Node 运行完毕后，抛出该 Node 更新的状态
            async for output in agent_app.astream(initial_state):
                for node_name, state_update in output.items():
                    print(f"➡️ [Stream] 节点 {node_name} 执行完毕，推送至前端...")
                    
                    event_data = {
                        "type": "node",
                        "name": node_name,
                        "state": state_update
                    }
                    # 将每一步的结果序列化成 JSON 字符串，并加上换行符 (\n)
                    yield json.dumps(event_data, ensure_ascii=False) + "\n"
                    
        except Exception as e:
            print(f"\n❌ [API ERROR] 核心图工作流异常: {e}")
            yield json.dumps({"type": "error", "message": str(e)}, ensure_ascii=False) + "\n"

    # 返回流式响应，前端可以像读文件一样一行一行地读
    return StreamingResponse(event_generator(), media_type="application/x-ndjson")
@app.get("/health", summary="系统健康探针")
async def health_check():
    return {"status": "healthy", "agent_version": "1.0.0"}

if __name__ == "__main__":
    print("🔥 正在启动工业级缺陷生成 Agent 微服务主网...")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)