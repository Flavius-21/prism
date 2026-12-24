"""记忆工具 - 事件记录、查询、人物身份、长期规则

这是 Agent 的长期记忆。对话上下文会滚动丢失，但这里的记录不会。
参数说明全部写清楚（尤其是固定词表），模型照着选即可，不需要猜。
"""

from datetime import datetime

from src.memory.store import EVENT_TYPES, LEVELS, store
from src.tools.registry import registry

# 事件分类说明从词表自动生成，新增分类时说明会同步更新，不会不同步。
# 查询工具把它放进参数说明，让模型知道有哪些分类可筛。
_TYPE_HELP = "；".join(f"{k}（{v}）" for k, v in EVENT_TYPES.items())


def _fmt_ts(iso_str):
    """ISO 时间 -> 便于阅读的短格式"""
    if not iso_str:
        return "进行中"
    try:
        return datetime.fromisoformat(iso_str).strftime("%m-%d %H:%M")
    except (ValueError, TypeError):
        return iso_str


def _fmt_dur(seconds):
    if not seconds:
        return ""
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}秒"
    if seconds < 3600:
        return f"{seconds // 60}分钟"
    h, m = divmod(seconds // 60, 60)
    return f"{h}小时{m}分" if m else f"{h}小时"


# ─────────────── 工具实现 ───────────────


def log_note(content: str, subject: str = None) -> str:
    """记录用户要求留存的事情

    只写 user_note 一种分类。感知类事件（人物到访、异常声音、摄像头异常等）
    由对应模块自己在检测到时写入，不经由模型判断 —— 因为只有模块知道
    「有没有检测到人脸」「这个人是不是已登记」这些事实，模型只能猜。
    """
    eid = store.log_event(
        event_type="user_note",
        subject=subject,
        detail=content,
    )
    who = f"（{subject}）" if subject else ""
    return f"已记下{who}：{content}  (编号 {eid})"


def query_events(event_type: str = None, subject: str = None,
                 minutes: int = 1440, level: str = None, limit: int = 30) -> str:
    """查询历史事件"""
    events = store.query_events(
        event_type=event_type, subject=subject, minutes=minutes,
        level=level, limit=limit,
    )

    if not events:
        span = f"最近 {minutes} 分钟" if minutes else "全部记录"
        cond = []
        if event_type:
            cond.append(f"分类={event_type}")
        if subject:
            cond.append(f"人物={subject}")
        cond_str = ("，".join(cond) + "，") if cond else ""
        return f"{span}内{cond_str}没有符合条件的记录。"

    lines = [f"找到 {len(events)} 条记录（按时间倒序）："]
    for e in events:
        who = f" [{e['subject']}]" if e["subject"] else ""
        dur = f"，停留 {_fmt_dur(e['duration'])}" if e["duration"] else ""
        lines.append(
            f"- {_fmt_ts(e['timestamp'])}{who} {e['type']}{dur}：{e['detail']}"
        )
    return "\n".join(lines)


def query_timeline(hours: int = 24, limit: int = 40) -> str:
    """按时间顺序讲述一段时间内发生的事"""
    events = store.query_events(minutes=hours * 60, limit=limit)
    if not events:
        return f"最近 {hours} 小时内没有任何记录。"

    # 按时间正序讲述，更符合「讲一遍经过」的直觉
    events = list(reversed(events))
    lines = [f"最近 {hours} 小时内共 {len(events)} 条记录："]
    for e in events:
        who = f" {e['subject']}" if e["subject"] else ""
        dur = f"（停留 {_fmt_dur(e['duration'])}）" if e["duration"] else ""
        lines.append(f"- {_fmt_ts(e['timestamp'])} {e['detail']}{who}{dur}")
    return "\n".join(lines)


def find_person(name: str = None) -> str:
    """查询某个人的身份档案与来访记录；不传姓名则列出所有已登记的人"""
    if not name:
        people = store.list_people()
        if not people:
            return "还没有登记任何人物。"
        lines = [f"已登记 {len(people)} 人："]
        for p in people:
            note = f"（{p['notes']}）" if p["notes"] else ""
            lines.append(f"- {p['name']}（{p['role_desc']}）{note}")
        return "\n".join(lines)

    person = store.get_person(name)
    if not person:
        return f"没有找到「{name}」的档案。可能还没登记，或者名字不对。"

    lines = [
        f"{person['name']}：",
        f"- 角色：{person['role_desc']}",
        f"- 登记时间：{_fmt_ts(person['registered_at'])}",
        f"- 到访次数：{person['visit_count']} 次",
        f"- 最后出现：{person['last_seen_desc']}",
        f"- 累计停留：{person['total_stay']}",
    ]
    # 档案字段只报有值的。报一行「国籍：」后面空着，模型会当它是真的空值
    # 甚至编一个出来 —— 不如干脆不提这一项
    if person["nationality"]:
        lines.append(f"- 国籍：{person['nationality']}")
    if person["birthday"]:
        # 年龄是现算的，不是存的（见 store.age_from_birthday）
        age = f"（{person['age']} 岁）" if person["age"] is not None else ""
        lines.append(f"- 生日：{person['birthday']}{age}")
    if person["occupation"]:
        lines.append(f"- 身份：{person['occupation']}")
    if not person["has_face"]:
        lines.append("- 注意：这个人还没有录入人脸，视觉模块认不出他")
    if person["notes"]:
        lines.append(f"- 备注：{person['notes']}")

    recent = store.query_events(
        event_type="person_visit", subject=name, minutes=None, limit=5
    )
    if recent:
        lines.append("最近几次到访：")
        for e in recent:
            dur = f"，停留 {_fmt_dur(e['duration'])}" if e["duration"] else ""
            lines.append(f"  · {_fmt_ts(e['timestamp'])}{dur}")
    return "\n".join(lines)


def who_is_home() -> str:
    """查询当前在场的人"""
    people = store.who_is_home()
    if not people:
        return "当前画面里没有识别到人。"
    lines = [f"当前在场 {len(people)} 人："]
    for p in people:
        lines.append(
            f"- {p['name']}（{p['role_desc']}，"
            f"{p['since_desc']}进来，{_fmt_ts(p['since'])} 起）"
        )
    return "\n".join(lines)


def remember(content: str = None) -> str:
    """记住一条长期规则或偏好；不传内容则列出已有规则"""
    if not content:
        rules = store.list_rules()
        if not rules:
            return "目前没有设置任何长期规则。"
        lines = [f"已设置 {len(rules)} 条规则："]
        for r in rules:
            lines.append(f"- [{r['id']}] {r['content']}")
        return "\n".join(lines)

    rid = store.add_rule(content)
    return f"已记住这条规则（编号 {rid}）：{content}"


# ─────────────── 注册 ───────────────

registry.register(
    name="log_note",
    description=(
        "记录用户要求留存的备注。当用户说「记一下」「帮我记住」「备忘」"
        "这类明确要求写下来的话时调用，之后可以用 query_events 查回来。"
        "\n\n调用边界：用户开口要求了才记；用户只是在陈述、聊天、描述看到了什么，"
        "不要自作主张写进来 —— 相机和麦克风检测到的情况会由对应模块自己记录，"
        "你替它再记一遍只会产生重复数据。"
    ),
    func=log_note,
    parameters={
        "content": {
            "type": "str",
            "description": "要记下的内容，用一句中文说清楚，例如「下午三点有个电话会议」",
        },
        "subject": {
            "type": "str",
            "description": "涉及的人物姓名，例如「张三」。没有具体人物时可以不填",
        },
    },
)

registry.register(
    name="query_events",
    description="查询历史事件记录。可按分类、人物、时间范围、级别组合筛选。",
    func=query_events,
    parameters={
        "event_type": {
            "type": "str",
            "description": (
                "按分类筛选。可用分类：" + _TYPE_HELP +
                "。支持前缀通配：person_* 表示所有人物相关事件，"
                "sound_* 表示所有异常声音。留空则查全部分类"
            ),
        },
        "subject": {
            "type": "str",
            "description": "按人物姓名筛选，例如「张三」",
        },
        "minutes": {
            "type": "int",
            "description": "查询最近多少分钟内的事件，例如 60 表示最近一小时。默认 1440（一天）",
        },
        "level": {
            "type": "str",
            "description": "按级别筛选：info / warning / critical。留空则不限",
        },
        "limit": {
            "type": "int",
            "description": "最多返回多少条，默认 30",
        },
    },
)

registry.register(
    name="query_timeline",
    description=(
        "按时间顺序讲述一段时间内发生了什么。"
        "适合回答「今天发生了什么」「我不在的时候有情况吗」这类问题。"
    ),
    func=query_timeline,
    parameters={
        "hours": {
            "type": "int",
            "description": "回顾最近多少小时，默认 24",
        },
        "limit": {
            "type": "int",
            "description": "最多列出多少条，默认 40",
        },
    },
)

registry.register(
    name="find_person",
    description=(
        "查询某个人的身份档案和来访记录，包括登记时间、到访次数、"
        "最后出现时间、累计停留时长。不传姓名则列出所有已登记的人。"
    ),
    func=find_person,
    parameters={
        "name": {
            "type": "str",
            "description": "人物姓名。留空则列出所有已登记的人",
        },
    },
)

registry.register(
    name="who_is_home",
    description="查询当前画面里有哪些人。基于人物到访记录中尚未结束的那些。",
    func=who_is_home,
    parameters={},
)

registry.register(
    name="remember",
    description=(
        "记住一条长期规则或偏好，例如「我妈来了就通知我」。"
        "当用户表达希望以后持续遵守的规则时调用。不传内容则列出已有规则。"
    ),
    func=remember,
    parameters={
        "content": {
            "type": "str",
            "description": "要记住的规则内容，用一句中文表述。留空则列出已有规则",
        },
    },
)
