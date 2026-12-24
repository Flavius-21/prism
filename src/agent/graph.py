"""Agent 核心图 - LangGraph 状态机"""

from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage


class AgentState(TypedDict):
    """Agent 状态"""
    messages: Annotated[list, add_messages]  # 对话历史
    tool_results: list                        # 工具调用结果


def create_agent_graph(llm, tools: list, system_prompt: str = None):
    """
    创建 Agent 的 LangGraph 状态图

    Args:
        llm: LangChain ChatModel 实例（本地 Ollama 或云端 API）
        tools: LangChain Tool 列表
        system_prompt: 系统提示词

    Returns:
        编译好的 LangGraph 图，可直接 invoke
    """
    if system_prompt is None:
        system_prompt = """你是 Personal Machine，一个运行在用户电脑上的智能助手。

你可以通过工具感知环境（摄像头、麦克风）并执行操作（通知、记录）。

工作原则：
1. 用户给你指令时，分析需要调用哪些工具
2. 调用工具获取信息，汇总结果后回复用户
3. 对于涉及隐私的操作（如拍照、录音），先确认用户意图
4. 简洁回复，不要冗余解释
5. 你观测不到的事实 —— 当前时间、环境里发生了什么、记录里写过什么 ——
   一律先调工具查。不知道就说不确定，不要凭印象编一个。
   编造的答案不会报错、不会被拦住，只会被当成真的用下去，
   所以它比老实承认不知道危险得多。
6. **视觉看到的情况由视觉模块自己写进记忆，你不要替它记。**
   人脸出现、有人来过、陌生人出现、画面里有运动 —— 这些在发生的那一刻
   就已经写好了。你要知道「谁在」就调 who_is_home，「发生过什么」就调
   query_events。**不要用 log_note 之类的工具去转述一遍你看到的东西**：
   那样会记成两条，而且分类多半是错的（同一个事件会被写成
   person_detected / 人脸出现 / 人员检测 三种）。
"""

    # 绑定工具到 LLM
    llm_with_tools = llm.bind_tools(tools)

    def chat_node(state: AgentState) -> dict:
        """LLM 推理节点"""
        messages = state["messages"]

        # 确保系统提示词在最前面
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=system_prompt)] + messages

        response = llm_with_tools.invoke(messages)

        return {"messages": [response], "tool_results": []}

    def tool_node(state: AgentState) -> dict:
        """工具执行节点"""
        from langchain_core.messages import ToolMessage

        last_message = state["messages"][-1]
        results = []

        if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
            return {"tool_results": [], "messages": []}

        for tool_call in last_message.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            # 查找并执行工具
            tool_func = None
            for t in tools:
                if t.name == tool_name:
                    tool_func = t
                    break

            if tool_func:
                try:
                    result = tool_func.invoke(tool_args)
                    results.append({
                        "tool": tool_name,
                        "args": tool_args,
                        "result": str(result),
                    })
                    msg = ToolMessage(
                        content=str(result),
                        tool_call_id=tool_call["id"],
                    )
                except Exception as e:
                    results.append({
                        "tool": tool_name,
                        "args": tool_args,
                        "result": f"错误: {e}",
                    })
                    msg = ToolMessage(
                        content=f"执行错误: {e}",
                        tool_call_id=tool_call["id"],
                    )
            else:
                msg = ToolMessage(
                    content=f"未知工具: {tool_name}",
                    tool_call_id=tool_call["id"],
                )

            # 把工具结果追加到消息列表
            state["messages"].append(msg)

        return {"tool_results": results, "messages": []}

    def should_continue(state: AgentState) -> str:
        """条件边：判断是继续调用工具还是结束"""
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "tools"
        return END

    # ─── 构建图 ───
    graph = StateGraph(AgentState)

    graph.add_node("chat", chat_node)
    graph.add_node("tools", tool_node)

    graph.set_entry_point("chat")

    graph.add_conditional_edges("chat", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "chat")

    return graph.compile()
