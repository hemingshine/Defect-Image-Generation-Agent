import operator
from typing import TypedDict, Annotated, List, Dict, Any
from typing import Optional
class AgentState(TypedDict):
    """
    LangGraph 全局共享状态字典。
    所有节点 (Nodes) 只允许通过读取和修改这个字典来进行数据流转。
    绝不允许在节点之间传递图像二进制流，只传递 URI。
    """
    session_id: str                 # 唯一会话 ID (用于 Redis 取消记忆和锁)
    user_input: str                 # 当前用户的自然语言输入
    
    uploaded_image_uri: Optional[str]
    # --- 记忆与检索状态 (Preprocess & Retrieval 阶段) ---
    history_summary: str            # 从 Redis 拉取的近期对话与历史摘要
    transformed_query: Dict[str, str] # Qwen3.6-Flash 改写后的查询词 {"material": "...", "defect": "..."}
    material_image_size: str
    material_image_uri: str         # 检索出的原图在 MinIO 的绝对路径 (例: s3://material-library/silk_001.jpg)
    search_context: str             # Tavily 搜索返回的工业参数文本参考
    
    # --- 核心决策状态 (Planner 阶段) ---
    generation_params: Dict[str, Any] # DeepSeek 组装的结构化生成参数 (prompt, size, strength 等)
    
    # --- 物理文件流转状态 (Executor 阶段) ---
    defect_generation_uri: str      # 生成图在 MinIO 的路径 (Tool 4 输出)
    defect_mask_uri: str            # Mask图在 MinIO 的路径 (Tool 5 输出)
    
    # --- 评估与控制状态 (Evaluation & Reflexion 阶段) ---
    evaluation_result: Dict[str, Any] # 质量检测结果 {"is_valid": bool, "reason": str}
    
    # 核心：使用 Annotated 和 operator.add 告诉 LangGraph 这个字段在更新时执行累加操作
    retry_count: Annotated[int, operator.add] 
    
    final_response: str             # 最终返回给用户的文本/Markdown 报告
    error_flag: bool                # 是否触发了彻底的降级失败 (多次重试均失败)