from agent.core.state import AgentState
from agent.tools.vision_api import VisionAPITools

async def node_generate(state: AgentState) -> dict:
    """Node 4: 调用大模型生成缺陷图"""
    print(f"\n[Node 4: Generate] 正在调动 MCP / 视觉 API 生成图片...")
    res = await VisionAPITools.generate_defect(state["material_image_uri"], state["generation_params"])
    
    if res.get("status") == "success":
        return {"defect_generation_uri": res["output_uri"]}
    else:
        raise Exception(f"Tool 4 生成失败: {res.get('error')}")

async def node_detect(state: AgentState) -> dict:
    """Node 5: 目标检测提取 Mask"""
    print(f"\n[Node 5: Detect] 正在调用本地目标检测提取缺陷 Mask...")
    # 注意：如果你的检测模型还没起，这里的 Mock_Mode 会自动返回假地址
    res = await VisionAPITools.detect_mask(state["defect_generation_uri"])
    
    if res.get("status") == "success":
        return {"defect_mask_uri": res.get("mask_uri", "")}
    else:
        raise Exception(f"Tool 5 检测失败: {res.get('error')}")

async def node_evaluate(state: AgentState) -> dict:
    """Node 6: 质量评估与重试计数"""
    print(f"\n[Node 6: Evaluate] 正在使用 YOLO 进行工业质量兜底评估...")
    
    # 从状态机中提取原图和期望的缺陷类型
    material_uri = state.get("material_image_uri", "")
    expected_defect = state.get("transformed_query", {}).get("defect", "未知缺陷")
    
    res = await VisionAPITools.evaluate_quality(
        material_uri=material_uri,
        generation_uri=state["defect_generation_uri"],
        expected_defect=expected_defect
    )
    
    eval_result = res.get("evaluation", {"is_valid": False, "reason": "评估接口返回异常"})
    updates = {"evaluation_result": eval_result}
    
    if not eval_result.get("is_valid"):
        updates["retry_count"] = 1  # 触发反思累加
        print(f"[Node 6: Evaluate] ❌ 评估被打回！原因: {eval_result.get('reason')}")
    else:
        print(f"[Node 6: Evaluate] ✅ 评估完美通过！")
        
    return updates