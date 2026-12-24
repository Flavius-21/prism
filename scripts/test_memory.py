"""记忆模块测试 - 存储层逻辑 + 工具定义"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.memory.store import EVENT_TYPES, MemoryStore

ok_count = 0
fail_count = 0


def check(label, cond, extra=""):
    global ok_count, fail_count
    if cond:
        ok_count += 1
        print(f"  ✓ {label}")
    else:
        fail_count += 1
        print(f"  ✗ {label}  {extra}")


def section(t):
    print(f"\n{'═' * 56}\n  {t}\n{'═' * 56}")


# 用临时库，不碰真实数据
tmp = Path(tempfile.mkdtemp()) / "test.db"
s = MemoryStore(tmp)

section("1. 词表约束")
try:
    s.log_event(event_type="随便编的类型", detail="应该被拒绝")
    check("非法分类被拒绝", False, "居然写进去了")
except ValueError as e:
    check("非法分类被拒绝", True)
    print(f"      提示: {str(e)[:70]}...")

eid = s.log_event(event_type="sound_glass", detail="厨房传来玻璃破碎声",
                  level="warning")
check("合法分类正常写入", eid is not None)

section("2. 到访会话：出现 → 在场 → 离开")
t0 = datetime.now() - timedelta(hours=3)
t1 = datetime.now() - timedelta(minutes=5)

s.start_visit("张三", when=t0.isoformat(), detail="张三 出现")
home = s.who_is_home()
check("出现后 who_is_home 显示在场", len(home) == 1 and home[0]["name"] == "张三")

# 重复 start 不应产生第二条
s.start_visit("张三", when=t0.isoformat())
check("重复出现不会重复记录",
      len(s.query_events(event_type="person_visit", subject="张三")) == 1)

s.end_visit("张三", when=t1.isoformat())
check("离开后 who_is_home 为空", len(s.who_is_home()) == 0)

ev = s.query_events(event_type="person_visit", subject="张三")[0]
expect = int((t1 - t0).total_seconds())
check(f"停留时长计算正确（{ev['duration']}秒，应为{expect}秒）",
      ev["duration"] == expect)

section("3. 路过过滤（停留过短不记录）")
s.start_visit("路人甲", when=datetime.now().isoformat())
# 停留 1 秒，阈值 3 秒
s.end_visit("路人甲", when=datetime.now().isoformat(), min_duration=3)
check("停留过短的记录被丢弃",
      len(s.query_events(event_type="person_visit", subject="路人甲")) == 0)

section("4. 异常退出的遗留会话")
s.start_visit("李四", when=datetime.now().isoformat())
check("遗留会话存在", len(s.who_is_home()) == 1)
cleaned = s.close_dangling_visits()
check(f"启动清理移除了 {cleaned} 条遗留会话", cleaned >= 1)
check("清理后 who_is_home 为空", len(s.who_is_home()) == 0)

section("5. 人物档案")
s.upsert_person("张三", notes="室友")
p = s.get_person("张三")
check("档案包含到访次数", p["visit_count"] == 1)
check("档案包含最后出现时间", p["last_seen"] is not None)
check("不存在的档案返回 None", s.get_person("查无此人") is None)

section("6. 长期规则")
s.add_rule("我妈来了就通知我")
check("规则可写入并读回", len(s.list_rules()) == 1
      and "我妈" in s.list_rules()[0]["content"])

section("7. 前缀查询")
events = s.query_events(event_type="sound_*", minutes=None)
check("sound_* 前缀匹配到玻璃破碎", len(events) == 1)

section("8. 工具定义（验证描述不再为空）")
from src.tools.registry import registry
import src.tools.memory_tools  # noqa: F401  触发注册

tools = registry.to_langchain_tools()
empty_params = []
for t in tools:
    for pname, f in t.args_schema.model_fields.items():
        if not f.description:
            empty_params.append(f"{t.name}.{pname}")

check(f"注册了 {len(tools)} 个记忆工具", len(tools) >= 6)
check("所有工具参数都有说明", not empty_params,
      f"仍为空的: {empty_params}")

# 模型侧不应再有自由选择分类的工具：感知事件由模块自己写
names = {t.name for t in tools}
check("记忆工具里没有自由分类的日志工具（log_event 已移除）",
      "log_event" not in names, f"实际工具: {sorted(names)}")
check("保留 log_note 供用户备忘", "log_note" in names)

# 查询工具仍需暴露完整词表，否则模型不知道能按什么筛
qe = next(t for t in tools if t.name == "query_events")
et_desc = qe.args_schema.model_fields["event_type"].description
check("query_events 说明中包含完整词表",
      all(k in et_desc for k in EVENT_TYPES))

section("结果")
print(f"  通过 {ok_count} 项，失败 {fail_count} 项")
sys.exit(1 if fail_count else 0)
