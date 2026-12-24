"""配置读取 - 带缓存

为什么从 llm_factory 里搬出来：

1. **配置是所有模块都要读的** —— 视觉要知道用哪个模型、阈值多少；网页要知道
   端口；传感器工具要知道摄像头索引。而 llm_factory 会 import langchain，
   谁也不该为了读一行配置去拖进一个 LLM 框架。

2. **原来每次调用都重读一遍文件**。工具是每次请求都调用的，
   读 YAML + 正则替换环境变量虽小，但没有理由重复做。

向后兼容：`from src.agent.llm_factory import load_config` 仍然可用
（那里把这个函数原样再导出）。
"""

import os
import re

import yaml

from src.paths import CONFIG_FILE, PROJECT_ROOT

DEFAULT_CONFIG_PATH = CONFIG_FILE

_cache = {}


def load_config(config_path: str = None, use_cache: bool = True) -> dict:
    """加载配置文件，自动解析 ${ENV_VAR} 形式的环境变量占位符

    Args:
        config_path: 配置路径，相对路径按项目根目录解析；不传则用默认配置
        use_cache:    是否使用缓存。改了配置文件要立即生效时传 False
    Returns:
        解析后的配置字典
    """
    from pathlib import Path

    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = Path(path)

    key = str(path)
    if use_cache and key in _cache:
        return _cache[key]

    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()

    def _replace_env(match):
        # 环境变量未设置时替换为空串，由 create_llm 负责报出可读的错误
        return os.environ.get(match.group(1), "")

    raw = re.sub(r"\$\{(\w+)\}", _replace_env, raw)
    config = yaml.safe_load(raw)

    _cache[key] = config
    return config


def get_config(section=None, default=None):
    """读配置的一个小节，省去每处都写 .get(x) or {}

    用法:  get_config("vision")            -> dict（永不返回 None）
           get_config("vision")["model"]   -> 该小节的值
    """
    cfg = load_config()
    if section is None:
        return cfg
    value = cfg.get(section)
    if value is None:
        return default if default is not None else {}
    return value


def reload_config() -> dict:
    """丢弃缓存重新读盘。用户改了 default.yaml 后想让改动生效时用。"""
    _cache.clear()
    return load_config()
