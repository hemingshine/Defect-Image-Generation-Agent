from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Mask Detection Service")

class DetectionRequest(BaseModel):
    generation_uri: str

@app.post("/api/v1/detect")
async def detect_mask(request: DetectionRequest):
    print(f"[Detection Service] 收到请求，正在为图片提取缺陷 Mask: {request.generation_uri}")
    try:
        # TODO: 这里未来可以接入真正的 SAM (Segment Anything) 或 YOLO-Seg 分割模型
        # 目前我们为了保证图流转不断裂，先返回一个假的 Mask URI，或者直接返回原图 URI
        # 你的 Node 6 评估模型目前也不强制依赖这个 Mask
        
        dummy_mask_uri = request.generation_uri # 暂用原图占位
        
        print(f"[Detection Service] Mask 提取完成: {dummy_mask_uri}")
        return {
            "status": "success",
            "mask_uri": dummy_mask_uri
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # 强制运行在 8002 端口，与 config.py 中的 CV_DETECTION_URL 对齐
    uvicorn.run(app, host="0.0.0.0", port=8002)