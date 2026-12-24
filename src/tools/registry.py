"""工具注册表 - 所有工具在此注册，Agent 可调用"""

import inspect
from typing import Callable, Any
from dataclasses import dataclass, field


# 注册时声明的参数类型 -> Python 类型，用于生成工具的参数 schema
_TYPE_MAP = {
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
}


@dataclass
class ToolDef:
    """工具定义"""
    name: str
    description: str
    func: Callable
    parameters: dict = field(default_factory=dict)


def _build_args_schema(tool: ToolDef):
    """根据 parameters 声明和真实函数签名，生成 pydantic 参数模型

    - 类型与说明：取自注册时声明的 parameters
    - 必填 / 选填：以函数签名的默认值为准（有默认值即可选，无需手工维护）

    生成的模型交给 LLM 作为工具的参数定义，决定模型能否正确传参。
    """
    from pydantic import Field, create_model

    sig = inspect.signature(tool.func)
    fields = {}

    for param_name, spec in (tool.parameters or {}).items():
        param = sig.parameters.get(param_name)
        if param is None:
            continue  # 声明了函数里并不存在的参数，忽略

        py_type = _TYPE_MAP.get(str(spec.get("type", "str")).lower(), str)
        description = spec.get("description", "")

        if param.default is inspect.Parameter.empty:
            fields[param_name] = (py_type, Field(..., description=description))
        else:
            fields[param_name] = (
                py_type,
                Field(default=param.default, description=description),
            )

    return create_model(f"{tool.name}_args", **fields)


class ToolRegistry:
    """工具注册表"""

    def __init__(self):
        self._tools: dict[str, ToolDef] = {}

    def register(self, name: str, description: str, func: Callable, parameters: dict = None):
        """注册一个工具"""
        self._tools[name] = ToolDef(
            name=name,
            description=description,
            func=func,
            parameters=parameters or {},
        )
        print(f"  ✅ 工具已注册: {name}")

    def get(self, name: str) -> ToolDef:
        """获取工具定义"""
        if name not in self._tools:
            raise KeyError(f"工具未注册: {name}")
        return self._tools[name]

    def all(self) -> dict[str, ToolDef]:
        """返回所有工具"""
        return self._tools

    def execute(self, name: str, **kwargs) -> Any:
        """执行工具"""
        tool = self.get(name)
        try:
            result = tool.func(**kwargs)
            return result
        except Exception as e:
            return {"error": str(e)}

    def to_langchain_tools(self) -> list:
        """转换为 LangChain Tool 格式，供 LangGraph 使用

        每个工具直接把原函数绑进去，不在循环里定义闭包，
        因此每个工具调用的都是自己的实现。
        """
        from langchain_core.tools import StructuredTool

        return [
            StructuredTool.from_function(
                func=t.func,
                name=t.name,
                description=t.description,
                args_schema=_build_args_schema(t),
            )
            for t in self._tools.values()
        ]


# 全局注册表实例
registry = ToolRegistry()
