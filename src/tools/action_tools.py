"""行动工具 - 通知、文件保存

这类工具会对外产生可见动作，属于「行动」模块，将来会做成可开关的。
记忆相关的工具已拆分到 memory_tools.py。
"""

from src.memory.store import store
from src.tools.registry import registry


def notify(title: str, message: str, level: str = "info") -> str:
    """发送桌面通知"""
    shown = False
    try:
        from plyer import notification

        notification.notify(title=title, message=message, timeout=5)
        shown = True
    except Exception:
        pass

    if not shown:
        # 没有可用的通知后端时退化为打印，保证行为可预期
        print(f"[{level.upper()}] {title}: {message}")

    store.log_event(
        event_type="notification_sent",
        detail=f"{title}：{message}",
        level=level if level in ("info", "warning", "critical") else "info",
    )

    return f"已发出通知：{title}"


def save_file(content: str, filename: str, directory: str = "data/output") -> str:
    """保存文本内容到文件"""
    import os

    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"已保存到 {path}"


# ─── 注册 ───

registry.register(
    name="notify",
    description="向用户发送桌面通知。适合需要主动提醒用户的场合。",
    func=notify,
    parameters={
        "title": {
            "type": "str",
            "description": "通知标题，简短几个字，例如「门口有人」",
        },
        "message": {
            "type": "str",
            "description": "通知正文，一句话说清楚情况",
        },
        "level": {
            "type": "str",
            "description": "级别：info（普通）/ warning（需要留意）/ critical（紧急）。默认 info",
        },
    },
)

registry.register(
    name="save_file",
    description="把文本内容保存成文件。适合用户要求导出、记录到文件时使用。",
    func=save_file,
    parameters={
        "content": {
            "type": "str",
            "description": "要写入文件的完整内容",
        },
        "filename": {
            "type": "str",
            "description": "文件名，需要带扩展名，例如 report.txt",
        },
        "directory": {
            "type": "str",
            "description": "保存目录，默认 data/output",
        },
    },
)
