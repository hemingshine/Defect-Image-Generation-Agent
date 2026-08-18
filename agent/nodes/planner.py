import json
from typing import Dict, Any
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from agent.core.state import AgentState
from agent.core.config import settings
from agent.tools.mcp_registry import mcp_registry

llm = ChatOpenAI(
    model="deepseek-v4-pro", 
    api_key=settings.DEEPSEEK_API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1", 
    max_tokens=2000,
    temperature=0.1, # 降低温度到 0.1，进一步减少它的发散思维和幻觉
    model_kwargs={"response_format": {"type": "json_object"}} 
)

async def node_plan(state: AgentState) -> dict:
    print(f"\n[Node 3: Planner] DeepSeek 开始进行生成参数规划 (当前重试次数: {state.get('retry_count', 0)})...")

    available_tools_schema = await mcp_registry.get_tool_schema_string()
    
    # 提取反思信息
    reflexion_context = ""
    evaluation_result = state.get("evaluation_result", {})
    if evaluation_result and not evaluation_result.get("is_valid"):
        reason = evaluation_result.get("reason", "未知原因")
        reflexion_context = f"""
        【⚠️ 上次生成失败警告】
        失败原因：{reason}
        请在本次规划中调整参数以修复此问题。
        """

    # --- 核心改造 1：动态物理资产清单 ---
    # 明确检查我们当前到底有什么图
    has_mask = bool(state.get("defect_mask_uri"))
    
    asset_inventory = f"""
    【当前可用物理资产清单】(你只能使用清单中状态为"有"的资产)
    - 基座原图 (Base Image): 有 (必须使用占位符 <INJECT_BASE_IMAGE>)
    - 掩码图 (Mask Image): {"有 (可以使用占位符 <INJECT_MASK_IMAGE>)" if has_mask else "无 (绝对禁止！)"}
    """

    # --- 核心改造 2：加入严厉的防幻觉提示词 ---
    system_prompt = f"""
    你是顶尖的工业语义缺陷样本生成规划专家。

    {asset_inventory}

    【当前可用的图像生成工具库 (JSON Schema)】:
    {available_tools_schema}

    【强制合规约束 - 违背将导致系统崩溃】:
    1. 你必须严格遵循选定工具的 inputSchema！不允许凭空捏造 Schema 中不存在的字段。
    2. 如果工具的某个功能（如 inpainting）要求必须传入 mask 图像，而上方【物理资产清单】中显示掩码图为“无”，你**绝对禁止**选择该工具或功能！
    3. 你只能为你真实拥有的图片使用占位符。如果你没有 Mask，绝不允许在参数中写任何与 mask 相关的字段。
    4. 当前基座原图尺寸为: {state.get('material_image_size', '未知')}。请务必输出 `preprocess` 字段对图片进行尺寸合规化 (宽高等于1024)。

    【输出格式】:
    必须输出纯 JSON 对象：
    {{
        "selected_tool_name": "...",
        "tool_arguments": {{ ... }},
        "preprocess": {{
            "action": "resize", 
            "target_size": [1024, 1024]
        }},
        "reasoning": "一句话说明参数设置理由，并确认你没有使用不存在的资产。"
    }}
    """

    search_context = state.get('search_context', '无额外参考标准')
    if len(search_context) > 1000:
         search_context = search_context[:1000] + "..."

    user_content = f"""
    【用户需求】: {state['user_input']}
    【工业标准】: {search_context}
    
    {reflexion_context}
    
    请严格按照合规约束，输出你的 JSON 规划。
    """

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_content)
    ]
    
    try:
        response = await llm.ainvoke(messages)
        planned_params = json.loads(response.content)
        
        # --- 核心改造 3：后端强制前置拦截 (Double Check) ---
        # 如果大模型还是犯病了，我们在发给 Tool 4 之前直接在这里把它拦截下来打回重做
        if not has_mask:
            tool_args_str = json.dumps(planned_params.get("tool_arguments", {})).lower()
            if "mask" in tool_args_str:
                print("[Node 3: Planner] ⚠️ 拦截到幻觉：大模型在没有 Mask 的情况下使用了 Mask 参数！尝试修正...")
                # 简单粗暴的自我修正：把带 mask 的字段直接删掉
                planned_params["tool_arguments"] = {k: v for k, v in planned_params.get("tool_arguments", {}).items() if "mask" not in k.lower()}
                planned_params["reasoning"] += " (系统干预：强制移除了非法的 mask 参数)"

        print(f"[Node 3: Planner] 规划完成! 选择工具: {planned_params.get('selected_tool_name')}")
        return {"generation_params": planned_params}
        
    except Exception as e:
        print(f"[Node 3: Planner] DeepSeek 规划发生异常: {e}")
        fallback_params = {
            "selected_tool_name": "未知工具",
            "tool_arguments": {},
            "reasoning": f"调用失败: {str(e)}"
        }
        return {"generation_params": fallback_params}