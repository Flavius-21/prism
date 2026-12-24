"""LLM 工厂 - 根据配置创建本地或云端模型实例

设计要点：
- 配置路径相对项目根目录解析，因此从任何工作目录运行都能找到配置。
- 支持运行时按 profile 名称切换模型（本地 Ollama 与云端 API 之间自由切换）。
- 云端档缺 API Key 时给出可直接照做的操作提示，而不是抛出难懂的异常。
"""

from typing import Any

# 配置读取已搬到 src/config.py（那里不依赖 langchain，视觉/网页/传感器工具
# 都要读配置，不该为此拖进一个 LLM 框架）。这里原样再导出，
# 保持 `from src.agent.llm_factory import load_config` 可用。
from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config  # noqa: F401

# 云端档名 -> 对应的 API Key 环境变量名，用于给出准确的提示
_API_KEY_ENV_HINTS = {
    "deepseek": "DEEPSEEK_API_KEY",
    "qwen_api": "QWEN_API_KEY",
    "custom": "CUSTOM_API_KEY",
}


def list_profiles(config: dict = None) -> list:
    """列出所有可用的 LLM 配置档名称"""
    if config is None:
        config = load_config()
    return list(config["llm"]["profiles"].keys())


def describe_profile(config: dict, profile: str) -> str:
    """返回一个配置档的一句话描述，用于界面显示

    例：ollama (本地 · qwen2.5:7b)
    """
    cfg = config["llm"]["profiles"][profile]
    kind = "本地" if cfg["provider"] == "ollama" else "云端"
    return f"{profile} ({kind} · {cfg['model']})"


def create_llm(config: dict = None, profile: str = None) -> Any:
    """
    创建 LLM 实例

    Args:
        config: 配置字典，不传则自动加载
        profile: 指定配置档名称，不传则使用 config.llm.provider

    Returns:
        LangChain ChatModel 实例，可直接用于 LangGraph

    Raises:
        ValueError: 配置档不存在，或云端档缺少 API Key
    """
    if config is None:
        config = load_config()

    llm_config = config["llm"]
    profiles = llm_config["profiles"]
    profile_name = profile or llm_config["provider"]

    if profile_name not in profiles:
        available = "、".join(profiles.keys())
        raise ValueError(
            f"未知的 LLM 配置档: '{profile_name}'\n"
            f"  可用的配置档: {available}"
        )

    profile_cfg = profiles[profile_name]
    provider = profile_cfg["provider"]
    temperature = profile_cfg.get("temperature", 0.1)

    # ─── 本地 Ollama ───
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        kwargs = {
            "model": profile_cfg["model"],
            "base_url": profile_cfg.get("base_url", "http://127.0.0.1:11434"),
            "temperature": temperature,
        }

        # 上下文窗口必须显式指定：Ollama 0.34 默认 262144（256K），KV cache
        # 会把显存撑爆并溢出到内存，导致 GPU 空转、推理慢到不可用。
        if profile_cfg.get("num_ctx"):
            kwargs["num_ctx"] = profile_cfg["num_ctx"]

        return ChatOllama(**kwargs)

    # ─── 云端 OpenAI 兼容接口 ───
    if provider == "openai_compatible":
        api_key = (profile_cfg.get("api_key") or "").strip()
        if not api_key:
            env_name = _API_KEY_ENV_HINTS.get(profile_name, "对应的 API Key 环境变量")
            raise ValueError(
                f"配置档 '{profile_name}' 缺少 API Key。\n"
                f"  请先在终端执行（把 sk-xxx 换成你自己的密钥）：\n"
                f'      setx {env_name} "sk-xxx"\n'
                f"  设置后需要重开终端才生效。\n"
                f"  想先用本地模型可敲：/llm ollama"
            )

        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=profile_cfg["model"],
            base_url=profile_cfg["base_url"],
            api_key=api_key,
            temperature=temperature,
        )

    raise ValueError(f"不支持的 LLM provider: {provider}")
