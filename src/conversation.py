"""对话服务 - CLI 与网页边栏共用的唯一入口

## 为什么需要这一层

用户要求「问问题时在边栏回答」，而 main.py 原本是同步 REPL：`input()` 阻塞，
不能被网页调用。如果网页自己再建一套 LLM + history，就会出现两个各自记事的
助手 —— 在网页里说的事 CLI 不知道，反之亦然，而且**不会报错**。

所以抽这一层，两个入口都通过它提问。

## 一把锁就够了，而且它同时是必要的和正确的

- **必要**：Ollama 本来就串行处理请求。不串行化的话，两个入口同时提问会让
  后到的请求在 Ollama 里排队，而我们的 history 却可能被交错写坏。
- **正确**：两个入口共享同一段对话，本来就不该各说各话。

锁的粒度是「一整轮问答」，所以网页提问时 CLI 会等一会儿 —— 这是有意的，
不是缺陷：它们共用同一个大脑。

## 回答先做成「请求 → 等待 → 返回」

模型约 3-10 秒。前端显示 thinking 态即可。逐 token 流式留到以后 ——
它需要把 LangGraph 的 invoke 换成 astream，并让 WebSocket/SSE 全程在场，
成本和收益在本期不匹配。
"""

import threading

from langchain_core.messages import HumanMessage

from src.agent.context import DEFAULT_MAX_TURNS, trim_history


class Conversation:
    """对话服务。全进程一个实例（见文件末尾的 conversation）。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._history = []
        self._agent = None
        self._llm = None
        self._config = None
        self._profile = None
        self._history_turns = DEFAULT_MAX_TURNS
        self._ask_count = 0

    # ─────────────── 构建 ───────────────

    def setup(self, config=None, profile=None):
        """构建 LLM 与 Agent。幂等，重复调用只在换模型时真正重建。

        Returns:
            (ok, 说明)
        """
        with self._lock:
            return self._setup_locked(config, profile)

    def _setup_locked(self, config=None, profile=None):
        from src.agent.graph import create_agent_graph
        from src.agent.llm_factory import create_llm, describe_profile
        from src.config import load_config
        from src.tools import load_all
        from src.tools.registry import registry

        if config is None:
            try:
                config = load_config()
            except FileNotFoundError as e:
                return False, str(e)

        # 工具在进程内只加载一次。网页入口可能是本进程唯一入口，
        # 所以这里也要能独立完成注册（幂等：import 过的模块不会重复注册）
        if not registry.all():
            load_all(verbose=False)

        target = profile or self._profile or config["llm"]["provider"]

        # 换模型才重建；否则复用（重建会丢掉图，虽然 history 还在）
        if self._agent is not None and target == self._profile and config is self._config:
            return True, "已就绪"

        try:
            llm = create_llm(config, target)
        except ValueError as e:
            return False, f"无法初始化 LLM:\n{e}"

        self._llm = llm
        self._config = config
        self._profile = target
        self._history_turns = (config.get("agent") or {}).get(
            "history_turns", DEFAULT_MAX_TURNS
        )
        self._agent = create_agent_graph(
            llm=llm, tools=registry.to_langchain_tools()
        )
        self._describe = describe_profile(config, target)
        return True, self._describe

    @property
    def ready(self):
        return self._agent is not None

    @property
    def profile(self):
        return self._profile

    @property
    def busy(self):
        """当前是否正在处理一轮问答。网页用它显示 thinking 态"""
        acquired = self._lock.acquire(blocking=False)
        if acquired:
            self._lock.release()
            return False
        return True

    # ─────────────── 提问 ───────────────

    def ask(self, text, timeout=None):
        """问一句，等回答。

        **整轮持锁** —— 见文件头说明。

        Returns:
            {"status": "ok"/"error", "reply": 回答, "error": 错误说明,
             "turns": 当前上下文轮数}
        """
        text = (text or "").strip()
        if not text:
            return {"status": "error", "error": "问题为空"}

        if not self.ready:
            ok, msg = self.setup()
            if not ok:
                return {"status": "error", "error": msg}

        acquired = self._lock.acquire(timeout=timeout) if timeout else self._lock.acquire()
        if not acquired:
            return {"status": "error",
                    "error": "助手正忙（另一个入口在提问），请稍后重试"}
        try:
            return self._ask_locked(text)
        finally:
            self._lock.release()

    def _ask_locked(self, text):
        self._history.append(HumanMessage(content=text))
        self._history = trim_history(self._history, max_turns=self._history_turns)

        try:
            # 传副本：tool_node 会就地往消息列表里追加工具结果，
            # 用副本才能在本轮失败时干净地撤回刚加的用户消息
            result = self._agent.invoke(
                {"messages": list(self._history), "tool_results": []}
            )
        except Exception as e:
            # 本轮失败就撤回这条消息，避免污染后续对话
            self._history.pop()
            return {"status": "error",
                    "error": f"{type(e).__name__}: {e}",
                    "turns": len(self._history)}

        self._history = result["messages"]
        self._ask_count += 1

        reply = getattr(result["messages"][-1], "content", "") or ""
        if not reply:
            reply = "（模型没有返回文字）"

        return {
            "status": "ok",
            "reply": reply,
            "turns": len(self._history),
        }

    # ─────────────── 上下文管理 ───────────────

    def clear(self):
        """清空对话上下文。模型不换，只忘掉聊过什么"""
        with self._lock:
            self._history = []
            return {"status": "ok", "message": "对话上下文已清空"}

    def snapshot(self, limit=20):
        """最近几条对话，给网页渲染用。

        **只保留有文字的消息。** 工具调用消息（AIMessage 带 tool_calls、
        ToolMessage）对用户没有意义，而且它们的内容是 JSON，直接渲染会
        把界面刷满。用户要看的是「我问了什么、它答了什么」。
        """
        with self._lock:
            history = list(self._history)

        out = []
        for m in history[-limit * 2:]:
            role = getattr(m, "type", None)
            content = getattr(m, "content", "")
            if role not in ("human", "ai") or not content:
                continue
            if not isinstance(content, str):
                continue
            # 有工具调用的 AI 消息内容常为空，上面已经过滤掉了
            out.append({"role": role, "content": content})
        return out[-limit:]

    def status(self):
        return {
            "ready": self.ready,
            "profile": self._profile,
            "describe": getattr(self, "_describe", None),
            "turns": len(self._history),
            "asked": self._ask_count,
            "busy": self.busy,
        }


#: 全进程唯一实例。CLI 和 Web 都用它
conversation = Conversation()
