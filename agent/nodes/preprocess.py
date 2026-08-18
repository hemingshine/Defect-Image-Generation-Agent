import json
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from agent.core.state import AgentState
from agent.core.config import settings
from agent.core.redis_client import redis_manager # 引入我们第一阶段写的 Redis 连接池

qwen_llm = ChatOpenAI(
    model="qwen3.6-plus", 
    api_key=settings.DASHSCOPE_API_KEY, 
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    max_tokens=512,
    temperature=0.1, 
    model_kwargs={"response_format": {"type": "json_object"}} 
)

async def node_preprocess(state: AgentState) -> dict:
    user_input = state["user_input"]
    session_id = state["session_id"]
    
    print(f"\n[Node 1: Preprocess] 接收到用户请求: '{user_input}' (Session: {session_id})")
    
    # --- 新增：从 Redis 中读取历史记忆 ---
    try:
        redis_client = await redis_manager.get_client()
        summary_key = f"chat:summary:{session_id}"
        # 读取摘要，如果不存在则返回 None
        redis_summary = await redis_client.get(summary_key)
        history_summary = redis_summary if redis_summary else "无历史对话。"
        print(f"[Node 1: Preprocess] 成功拉取 Redis 记忆: {history_summary[:50]}...")
    except Exception as e:
        print(f"[Node 1: Preprocess] Redis 读取异常，降级为空记忆: {e}")
        history_summary = "无历史对话。"

    print(f"[Node 1: Preprocess] 正在调用 Qwen 进行意图解析与检索词提取...")

    system_prompt = """
    你是工业缺陷生成系统的前置意图解析专家。
    你的任务是理解用户的自然语言输入（并结合历史对话摘要），提取出用于下游检索的精准关键词。
    
    你需要提取两个维度的信息：
    1. "material": 材料的物理材质（例如：丝绸、钢板、木材、皮革等）。尽量简练。
    2. "defect": 缺陷的类型特征（例如：油污、划痕、生锈、裂纹等）。

    请严格输出以下 JSON 格式：
    {
        "material": "提取的材质关键词",
        "defect": "提取的缺陷关键词"
    }
    """

    user_content = f"""
    【历史对话摘要】: {history_summary}
    【当前用户输入】: {user_input}
    
    请解析并输出 JSON。
    """

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_content)
    ]

    try:
        response = await qwen_llm.ainvoke(messages)
        transformed_query = json.loads(response.content)
        
        print(f"[Node 1: Preprocess] 解析完成! 材料特征: [{transformed_query.get('material')}], 缺陷特征: [{transformed_query.get('defect')}]")
        
        return {
            "transformed_query": transformed_query,
            "history_summary": history_summary 
        }
    except Exception as e:
        print(f"[Node 1: Preprocess] Qwen 解析发生异常: {e}")
        return {
            "transformed_query": {"material": user_input, "defect": user_input},
            "history_summary": history_summary
        }