import asyncio
import os
import json
from dotenv import load_dotenv

load_dotenv()

# 引入我们编排好的图
from agent.graph import agent_app
from agent.core.state import AgentState

async def run_full_agent():
    print("=====================================================")
    print("🔥 工业缺陷语义生成 Agent - 全链路图流转测试 🔥")
    print("=====================================================")

    # 初始化最原始的用户状态
    initial_state = {
        "session_id": "global_test_999",
        "user_input": "找一辆车，在上面生成被切开的橙子，要能看得到",
        "retry_count": 0,
        "error_flag": False
    }

    print(f"\n👨‍💻 用户输入: '{initial_state['user_input']}'\n")

    # 使用 astream 让 LangGraph 跑起来，我们可以捕捉到每一个 Node 运行完毕后的状态更新
    async for output in agent_app.astream(initial_state):
        # output 是一个字典，键是刚刚运行完的 node 名字，值是它返回的状态更新
        for node_name, state_update in output.items():
            print(f"\n🟢 --- [完成 Node: {node_name.upper()}] ---")
            
            # 打印一些关键信息的流转过程
            if node_name == "preprocess":
                print(f"👉 提取关键词: {state_update.get('transformed_query')}")
            
            elif node_name == "retrieval":
                print(f"👉 敲定基座图: {state_update.get('material_image_uri')}")
                print(f"👉 参考标准已就绪。")
            
            elif node_name == "plan":
                params = state_update.get('generation_params', {})
                print(f"👉 规划选用工具: {params.get('selected_tool_name')}")
                print(f"👉 规划理由: {params.get('reasoning')}")
            
            elif node_name == "generate":
                print(f"👉 成功生成缺陷图 (阿里云 MCP): {state_update.get('defect_generation_uri')}")

            elif node_name == "detect":
                print(f"👉 成功提取 Mask: {state_update.get('defect_mask_uri')}")

            elif node_name == "evaluate":
                res = state_update.get("evaluation_result", {})
                status = "✅通过" if res.get("is_valid") else "❌打回重试"
                print(f"👉 质量评估结果: {status} (原因: {res.get('reason')})")

            elif node_name in ["finalize", "degrade"]:
                print(f"👉 最终反馈:\n{state_update.get('final_response')}")

    print("\n=====================================================")
    print("🎉 图流转测试彻底结束！")
    print("=====================================================")

if __name__ == "__main__":
    asyncio.run(run_full_agent())