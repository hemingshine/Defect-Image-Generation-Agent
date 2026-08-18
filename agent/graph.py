import json
from langgraph.graph import StateGraph, END
from agent.core.state import AgentState
import json
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

from agent.core.state import AgentState
from agent.core.config import settings
from agent.core.redis_client import redis_manager
# 导入所有我们辛苦写好的节点
from agent.nodes.preprocess import node_preprocess
from agent.nodes.retrieval import node_retrieval
from agent.nodes.planner import node_plan
from agent.nodes.executor import node_generate, node_detect, node_evaluate

# --- 终点收尾节点 ---
async def node_finalize(state: AgentState) -> dict:
    print(f"\n[Node 7: Finalize] 任务圆满完成！准备组装结果并更新记忆。")
    
    material = state['transformed_query'].get('material', '未知材质')
    defect = state['transformed_query'].get('defect', '未知缺陷')
    gen_uri = state.get('defect_generation_uri', '')
    
    # 1. 组装给用户的最终回复
    response = f"✅ 生成成功！\n- 核心材质: {material}\n- 缺陷类型: {defect}\n- 最终图片路径: {gen_uri}"
    
    # 2. --- 核心升级：多模态记忆编排 ---
    try:
        redis_client = await redis_manager.get_client()
        session_id = state["session_id"]
        old_summary = state.get("history_summary", "无历史对话。")
        
        # 【关键改动 1】判断用户是否上传了图片，并将其转化为文本上下文
        user_action_text = f"User: {state['user_input']}"
        if state.get("uploaded_image_uri"):
            user_action_text += f" (⚠️注: 用户本次上传了自定义原图，路径为 {state['uploaded_image_uri']})"
            
        current_turn = f"{user_action_text}\nAgent: 成功在 [{material}] 上生成了 [{defect}] 缺陷。生成的最新结果图路径为: {gen_uri}"
        
        # 召唤 Qwen 极速浓缩记忆
        qwen_llm = ChatOpenAI(
            model="qwen-plus", 
            api_key=settings.DASHSCOPE_API_KEY, 
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            temperature=0.1
        )
        
        # 【关键改动 2】在 Prompt 中强制要求 Qwen 保留 S3 路径
        prompt = f"""
        请将旧摘要和最新一轮对话合并，写成不超过150字的精简历史摘要。
        【强制要求】：
        1. 保留用户的偏好和生成过的缺陷类型。
        2. 如果上下文中出现了用户上传的原图路径(s3://...)或最终生成的图片路径(s3://...)，请务必将其保留在摘要中！这对于系统寻找历史资产至关重要！
        
        【旧摘要】:{old_summary}
        【最新一轮】:{current_turn}
        """
        
        summary_res = await qwen_llm.ainvoke([HumanMessage(content=prompt)])
        new_summary = summary_res.content
        
        # 存入 Redis，设置 7 天过期
        await redis_client.setex(f"chat:summary:{session_id}", 604800, new_summary)
        print(f"[Node 7: Finalize] 🧠 多模态 Redis 记忆已入库: {new_summary}")
        
    except Exception as e:
        print(f"[Node 7: Finalize] ⚠️ 记忆更新失败 (但不影响主流程返回): {e}")

    return {"final_response": response, "error_flag": False}

async def node_degrade(state: AgentState) -> dict:
    print(f"\n[Node 7: Degrade] ⚠️ 触发降级策略！重试达到上限。")
    response = f"⚠️ 系统尝试了 {state.get('retry_count')} 次调整，但在指标上仍未完美达标。\n最后一次失败原因：{state['evaluation_result'].get('reason')}。\n这是目前的最优版本: {state.get('defect_generation_uri')}，是否需要人工介入调参？"
    return {"final_response": response, "error_flag": True}

# --- 核心路由逻辑 ---
def route_evaluation(state: AgentState) -> str:
    """根据评估结果和重试次数决定下一步去哪"""
    is_valid = state.get("evaluation_result", {}).get("is_valid", False)
    retry_count = state.get("retry_count", 0)
    max_retries = 3  # 最大反思重试次数
    
    if is_valid:
        return "finalize"  # 成功，走向终点
    elif retry_count >= max_retries:
        return "degrade"   # 失败且达到上限，触发降级
    else:
        return "plan"      # 失败但还有机会，打回给 Node 3 (DeepSeek) 重新反思！

# ==========================================
# 组装 LangGraph 有向无环图 (DAG)
# ==========================================
def build_agent_graph():
    workflow = StateGraph(AgentState)

    # 1. 注册所有节点
    workflow.add_node("preprocess", node_preprocess)
    workflow.add_node("retrieval", node_retrieval)
    workflow.add_node("plan", node_plan)
    workflow.add_node("generate", node_generate)
    workflow.add_node("detect", node_detect)
    workflow.add_node("evaluate", node_evaluate)
    workflow.add_node("finalize", node_finalize)
    workflow.add_node("degrade", node_degrade)

    # 2. 定义绝对流转主干 (无条件的边)
    workflow.set_entry_point("preprocess")
    workflow.add_edge("preprocess", "retrieval")
    workflow.add_edge("retrieval", "plan")
    workflow.add_edge("plan", "generate")
    workflow.add_edge("generate", "detect")
    workflow.add_edge("detect", "evaluate")

    # 3. 定义反思与条件路由 (带逻辑判断的边)
    workflow.add_conditional_edges(
        "evaluate",
        route_evaluation,
        {
            "finalize": "finalize",
            "degrade": "degrade",
            "plan": "plan"  # 形成闭环：打回给 planner 重新生成参数！
        }
    )

    # 4. 终点连接
    workflow.add_edge("finalize", END)
    workflow.add_edge("degrade", END)

    # 编译成可运行的应用
    return workflow.compile()

# 导出一个全局可用的 Graph 实例
agent_app = build_agent_graph()