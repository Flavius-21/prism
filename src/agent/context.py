"""对话上下文管理 - 滑动窗口

为什么需要：实测往 32768 的上下文里塞 91063 字符，模型会「静默截断」——
早先埋在中段的暗号被丢掉，模型答不出来，但**不报任何错**（见
scripts/test_context_limit.py）。也就是说会话一长就会无声地丢信息，
用户和程序都察觉不到。

策略：只保留最近 N 轮完整对话。

关键点：必须按「轮」切，不能按「条」切。一次工具调用是一组消息
（AI 带 tool_calls → Tool 结果 → AI 最终回复），从中间切断会留下
找不到对应 tool_call 的 ToolMessage，模型会直接报错拒绝请求。
切点永远落在用户消息上，就不会出现这个问题。
"""

from langchain_core.messages import HumanMessage

# config 里没配时的兜底值
DEFAULT_MAX_TURNS = 20


def trim_history(messages, max_turns=DEFAULT_MAX_TURNS):
    """只保留最近 max_turns 轮对话

    一轮 = 一条用户消息，以及它引发的全部工具调用和最终回复。

    Args:
        messages: 完整对话历史
        max_turns: 保留多少轮

    Returns:
        裁剪后的新列表（不修改入参）
    """
    if not messages:
        return []

    # 每条用户消息都是某一轮的开头
    turn_starts = [
        i for i, m in enumerate(messages) if isinstance(m, HumanMessage)
    ]

    if len(turn_starts) <= max_turns:
        return list(messages)

    # 从倒数第 max_turns 条用户消息处切下去，后面整段保留
    cutoff = turn_starts[-max_turns]
    return list(messages[cutoff:])
