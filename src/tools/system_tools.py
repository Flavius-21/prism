"""系统工具 - 时间等本机事实

设计原则：凡模型无法自己观测到的事实，必须由工具提供。

时间是最典型的一个。模型没有时钟，问它「现在几点」它只能编 —— 实测它会
自信地答出「2024年1月15日」（真实时间是 2026-09-13，差两年八个月），
而且**不报任何错**，还会把编造的日期真的写进文件。这类错误静默发生，
事后很难发现，所以时间必须从本工具拿。

本文件后续归集其他「本机事实」类工具：磁盘余量、电源状态、运行时长等。
"""

from datetime import datetime, timedelta

from src.tools.registry import registry

_WEEKDAYS = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")


def _tz_label(moment):
    """把时区偏移格式化成 UTC+08:00 这样的写法"""
    offset = moment.utcoffset() or timedelta(0)
    minutes = int(offset.total_seconds() // 60)
    sign = "+" if minutes >= 0 else "-"
    hours, mins = divmod(abs(minutes), 60)
    return f"UTC{sign}{hours:02d}:{mins:02d}"


def get_current_time() -> str:
    """读取本机当前时间（纯本地，不消耗任何算力）"""
    now = datetime.now().astimezone()

    return "\n".join([
        f"当前时间：{now.strftime('%Y-%m-%d %H:%M:%S')}，{_WEEKDAYS[now.weekday()]}",
        f"时区：{_tz_label(now)}（{now.tzname()}）",
        f"写成 ISO 格式：{now.strftime('%Y-%m-%dT%H:%M:%S')}",
        f"Unix 时间戳：{int(now.timestamp())}",
    ])


# ─── 注册 ───

registry.register(
    name="get_current_time",
    description=(
        "获取本机当前的日期和时间。\n\n"
        "你没有内置时钟，所以凡是涉及「现在」「今天」「刚才」「最近」「还有多久」"
        "的问题，以及需要往文件或记录里写时间戳的场合，都必须先调用本工具拿到"
        "准确时间，不要凭印象回答 —— 凭印象会给出错误年份且不会报错。"
    ),
    func=get_current_time,
    parameters={},
)
