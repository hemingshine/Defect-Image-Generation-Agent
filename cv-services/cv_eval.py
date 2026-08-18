import io
import cv2
import boto3
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from skimage.metrics import structural_similarity as ssim
from ultralytics import YOLO

app = FastAPI(title="Industrial Defect Evaluation Service")

# 1. 全局加载 YOLO 模型 (只加载一次，加速推理)
print("正在加载 YOLO 模型...")
model = YOLO("./yolov8m.pt")  # 确保你本地有这个权重文件
print("YOLO 模型加载完毕！")

# 2. 初始化本地 MinIO 客户端 (用于读取 Agent 传来的前后对比图)
s3_client = boto3.client(
    's3', 
    endpoint_url="http://localhost:9000",
    aws_access_key_id="admin", 
    aws_secret_access_key="Password123!"
)

class EvaluationRequest(BaseModel):
    material_uri: str      # 生成前的原图
    generation_uri: str    # 生成后的缺陷图
    expected_defect: str   # 期望的缺陷类别

def load_image_from_s3(uri: str) -> np.ndarray:
    """从本地 MinIO 读取图片并转为 OpenCV 格式"""
    bucket, key = uri.replace("s3://", "").split("/", 1)
    img_obj = s3_client.get_object(Bucket=bucket, Key=key)
    img_arr = np.frombuffer(img_obj['Body'].read(), np.uint8)
    return cv2.imdecode(img_arr, cv2.IMREAD_COLOR)

@app.post("/api/v1/evaluate")
async def evaluate_quality(request: EvaluationRequest):
    print(f"\n[Evaluation] 收到评估请求 | 期望缺陷: {request.expected_defect}")
    try:
        # A. 加载生成前后的本地图片
        orig_img = load_image_from_s3(request.material_uri)
        gen_img = load_image_from_s3(request.generation_uri)
        
        # 尺寸对齐防爆
        if orig_img.shape != gen_img.shape:
            gen_img = cv2.resize(gen_img, (orig_img.shape[1], orig_img.shape[0]))

        # ==========================================
        # B. 瑕疵存在性检测 (YOLO)
        # ==========================================
        gen_img_rgb = cv2.cvtColor(gen_img, cv2.COLOR_BGR2RGB)
        results = model(gen_img_rgb, verbose=False)
        
        boxes = results[0].boxes.xyxy.cpu().numpy()
        detected_objects = []
        for box_data in results[0].boxes:
            cls_name = model.names[int(box_data.cls[0])]
            conf = float(box_data.conf[0])
            detected_objects.append(f"{cls_name}({conf:.2f})")
                
        # 失败拦截 1：啥也没生成出来
        if len(boxes) == 0:
            reason = f"【未检测到缺陷】YOLO 未在图像中检测到任何目标。期望生成: [{request.expected_defect}]。请在 Planner 中调整 Prompt，增加缺陷的对比度和明显程度，或略微提高重绘强度。"
            print(f"❌ 评估打回: {reason}")
            return {"status": "success", "evaluation": {"is_valid": False, "reason": reason}}
            
        yolo_report = ", ".join(detected_objects)
        print(f"  -> YOLO 成功锁定目标: {yolo_report}")

        # ==========================================
        # C. 动态掩码生成与背景剥离
        # ==========================================
        h, w = gen_img.shape[:2]
        defect_mask = np.zeros((h, w), dtype=np.uint8)
        
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(defect_mask, (x1, y1), (x2, y2), 255, -1)
            
        # 反转掩码得到纯净背景区域
        bg_mask = cv2.bitwise_not(defect_mask)

        # ==========================================
        # D. 精准背景原生度计算 (SSIM)
        # ==========================================
        orig_gray = cv2.cvtColor(orig_img, cv2.COLOR_BGR2GRAY)
        gen_gray = cv2.cvtColor(gen_img, cv2.COLOR_BGR2GRAY)

        score, diff_map = ssim(orig_gray, gen_gray, full=True)
        
        # 防止极端情况：YOLO 把整张图都框进去了
        if np.sum(bg_mask == 255) == 0:
            pure_bg_ssim = 0.0 
        else:
            pure_bg_ssim = diff_map[bg_mask == 255].mean()

        print(f"  -> 粗略全局 SSIM: {score:.4f}")
        print(f"  -> 精准背景 SSIM: {pure_bg_ssim:.4f}")

        # 失败拦截 2：背景被污染
        if pure_bg_ssim < 0.90:
             reason = f"【背景破坏】检测到了 {yolo_report}，但背景剥离后发现原生材质被篡改！当前纯净背景 SSIM 仅为 {pure_bg_ssim:.4f} (要求>0.90)。请在 Planner 中降低生成强度(strength)，或在负向提示词中加入 'distorted background'。"
             print(f"❌ 评估打回: {reason}")
             return {"status": "success", "evaluation": {"is_valid": False, "reason": reason}}

        # ==========================================
        # E. 完美通过！
        # ==========================================
        success_reason = f"生成极为完美！YOLO成功捕获 {yolo_report}，且背景原生度高达 {pure_bg_ssim:.4f}。"
        print(f"✅ {success_reason}")
        return {
            "status": "success", 
            "evaluation": {
                "is_valid": True, 
                "reason": success_reason
            }
        }

    except Exception as e:
        print(f"⚠️ 服务内部错误: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # 强制运行在 8003 端口
    uvicorn.run(app, host="0.0.0.0", port=8003)