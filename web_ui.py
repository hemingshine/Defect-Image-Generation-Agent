import streamlit as st
import requests
import uuid
import boto3
import io
import json
from PIL import Image

# ==========================================
# 0. 页面配置与状态初始化
# ==========================================
st.set_page_config(page_title="工业 Agent 看板", page_icon="🏭", layout="centered")

if "session_id" not in st.session_state:
    st.session_state.session_id = f"web_{uuid.uuid4().hex[:8]}"
if "messages" not in st.session_state:
    st.session_state.messages = []

# ==========================================
# 1. 辅助函数：从 MinIO 读取图片到前端
# ==========================================
def fetch_image_from_minio(s3_uri: str):
    """将后端的 s3://... 路径转化为前端可以直接显示的图片对象"""
    try:
        bucket, key = s3_uri.replace("s3://", "").split("/", 1)
        s3 = boto3.client(
            's3', endpoint_url="http://localhost:9000",
            aws_access_key_id="admin", aws_secret_access_key="Password123!"
        )
        obj = s3.get_object(Bucket=bucket, Key=key)
        return Image.open(io.BytesIO(obj['Body'].read()))
    except Exception as e:
        st.error(f"MinIO 图片加载失败: {e}")
        return None

# ==========================================
# 2. 前端 UI 渲染
# ==========================================
st.title("🏭 工业缺陷语义生成 Agent")
st.caption(f"当前长效记忆会话 ID: `{st.session_state.session_id}`")

# 渲染历史聊天记录
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("image"):
            st.image(msg["image"], caption="生成结果", use_container_width=True)

# 上传组件
uploaded_file = st.file_uploader("🖼️ (可选) 上传您自己的自定义材质原图", type=["png", "jpg", "jpeg"])

# ==========================================
# 3. 处理用户输入与流式 API 调用
# ==========================================
if prompt := st.chat_input("请输入指令，例如：在钢板上生成一块明显的油污..."):
    # 渲染用户输入
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 机器人回复区域
    with st.chat_message("assistant"):
        with st.status("🚀 Agent 工作流已触发，正在实时流转思考...", expanded=True) as status:
            log_container = st.container()
            
            payload_data = {"user_input": prompt, "session_id": st.session_state.session_id}
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)} if uploaded_file else {"file": ("", b"")}
            
            # 【核心修复点 1】引入全局状态累加器，把所有 Node 吐出的数据拼起来！
            accumulated_state = {} 
            
            try:
                response = requests.post(
                    "http://localhost:8000/api/v1/agent/generate",
                    data=payload_data,
                    files=files,
                    stream=True,  # 开启流式监听
                    timeout=180
                )
                response.raise_for_status()

                # 逐行监听后端的实时推送
                for line in response.iter_lines():
                    if line:
                        decoded_line = line.decode('utf-8')
                        try:
                            event = json.loads(decoded_line)
                        except json.JSONDecodeError:
                            continue

                        if event.get("type") == "error":
                            st.error(f"后端大模型工作流崩溃: {event['message']}")
                            status.update(label="❌ Agent 执行中断", state="error", expanded=True)
                            break
                            
                        if event.get("type") == "node":
                            node_name = event["name"]
                            node_delta = event.get("state", {})

                            # 【核心修复点 2】将当前节点产生的增量，狠狠地合并到全局累加器中！
                            # 这样 Node 4 吐出的 defect_generation_uri 就会被永远留存下来！
                            accumulated_state.update(node_delta)

                            # 打印客观、真实的流式日志
                            if node_name == "preprocess":
                                log_container.markdown(f"🔬 **[Node 1: Preprocess]** 意图解析完成 ➡️ 提取材质: `{accumulated_state.get('transformed_query', {}).get('material')}`")
                            elif node_name == "retrieval":
                                log_container.markdown(f"💾 **[Node 2: Retrieval]** 物理底座数据召回完毕 ➡️ 基座图路径: `{accumulated_state.get('material_image_uri')}`")
                            elif node_name == "plan":
                                log_container.markdown(f"🧠 **[Node 3: Planner]** DeepSeek 决策中... 选用工具: `{accumulated_state.get('generation_params', {}).get('selected_tool_name')}` (重试轮次: {accumulated_state.get('retry_count', 0)})")
                            elif node_name == "generate":
                                log_container.markdown(f"🎨 **[Node 4: Generate]** 阿里云 MCP 生成成功！图片已转存至工作区。")
                            elif node_name == "detect":
                                log_container.markdown(f"🔍 **[Node 5: Detect]** 本地 YOLO 缺陷边界框提取完成。")
                            elif node_name == "evaluate":
                                eval_res = accumulated_state.get("evaluation_result", {})
                                is_valid = eval_res.get("is_valid")
                                icon = "🟢 [SUCCESS] 检测通过" if is_valid else "🔴 [REJECT] 质量不达标"
                                log_container.markdown(f"⚖️ **[Node 6: Evaluate]** {icon} ➡️ 原因: *{eval_res.get('reason')}*")
                            elif node_name in ["finalize", "degrade"]:
                                log_container.markdown(f"🏁 **[Node 7: End]** 工作流平稳收敛。")

                # --- 🧱 [全线收敛] 数据流读取完毕，开始渲染最终大屏 ---
                if accumulated_state:
                    retry_count = accumulated_state.get("retry_count", 0)
                    tag = f"(触发了 {retry_count} 次反思修正)" if retry_count > 0 else "(一次性完美通过)"
                    status.update(label=f"🎉 缺陷样本生产成功！ {tag}", state="complete", expanded=False)

                    # 1. 展现文字总结
                    final_text = accumulated_state.get("final_response", "任务完成。")
                    st.markdown(final_text)

                    # 2. 【核心修复点 3】由于使用了累加器，这里能百分之百拿到原图地址，直接渲染图片！
                    img_obj = None
                    final_img_uri = accumulated_state.get("defect_generation_uri")
                    
                    if final_img_uri:
                        with st.spinner("正在从 MinIO 对象存储拉取生成的工业图像..."):
                            img_obj = fetch_image_from_minio(final_img_uri)
                            if img_obj:
                                st.image(img_obj, caption="Agent 交付的合规工业缺陷数据集样本", use_container_width=True)

                    # 存入前端页面历史缓存
                    st.session_state.messages.append({"role": "assistant", "content": final_text, "image": img_obj})

            except Exception as e:
                status.update(label="❌ 遭遇了无法预料的通信中断", state="error", expanded=True)
                st.error(f"详细堆栈: {str(e)}")