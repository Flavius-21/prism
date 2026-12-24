"""人物档案与角色测试 —— 角色词表、档案覆盖式更新、年龄派生、老库迁移

这一轮新增的东西有三块，各自有各自的坑：
  1. 角色（创生人/管理员/普通人/敌人）—— 决定框的颜色
  2. 档案字段（国籍/生日/身份/其它）—— 覆盖式语义，空串=清空
  3. 年龄 —— **算出来的，不是存的**

第 3 条特别值得单独盯：存生日算年龄的边界（今年生日到没到、闰年 2/29、
非法字符串、未来日期）全是「不报错但会算错」的地方，比抛异常危险得多。
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import sqlite3
import sys
import tempfile
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.memory.store import (  # noqa: E402
    CREATOR_ROLE,
    DEFAULT_ROLE,
    PERSON_ROLES,
    MemoryStore,
    age_from_birthday,
)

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


tmpdir = Path(tempfile.mkdtemp())


# ══════════════════════════════════════════════════════════
section("1. 年龄由生日派生（不是存的）")
# ══════════════════════════════════════════════════════════

# 今年生日**还没到** —— 周岁要减一。这是最容易写错的一处
check("生日没到 → 少一岁",
      age_from_birthday("2000-06-15", today=date(2026, 6, 14)) == 25)
check("生日当天 → 算长了一岁",
      age_from_birthday("2000-06-15", today=date(2026, 6, 15)) == 26)
check("生日已过 → 正常",
      age_from_birthday("2000-06-15", today=date(2026, 6, 16)) == 26)

# 闰日出生：平年没有 2/29，2/28 还没到、3/1 已过
check("闰日出生 · 平年 2/28 → 少一岁",
      age_from_birthday("2000-02-29", today=date(2026, 2, 28)) == 25)
check("闰日出生 · 平年 3/1 → 已过",
      age_from_birthday("2000-02-29", today=date(2026, 3, 1)) == 26)
check("闰日出生 · 闰年 2/29 当天 → 算到",
      age_from_birthday("2000-02-29", today=date(2028, 2, 29)) == 28)

# 算不出来就返回 None，绝不猜一个数出来
check("空生日 → None", age_from_birthday(None) is None)
check("空字符串 → None", age_from_birthday("") is None)
check("乱填的字符串 → None", age_from_birthday("不是日期") is None)
check("只有年月没有日 → None", age_from_birthday("2000-06") is None)
check("未来日期 → None（不能算出负数岁）",
      age_from_birthday("2030-01-01", today=date(2026, 9, 13)) is None)
check("离谱的年份 → None",
      age_from_birthday("1800-01-01", today=date(2026, 9, 13)) is None)
check("前后有空格也能认", age_from_birthday(" 2000-06-15 ",
                                          today=date(2026, 6, 15)) == 26)


# ══════════════════════════════════════════════════════════
section("2. 角色词表与默认值")
# ══════════════════════════════════════════════════════════

check("词表有 4 个角色", len(PERSON_ROLES) == 4)
check("词表含创生人/管理员/普通人/敌人",
      set(PERSON_ROLES) == {"creator", "admin", "known", "enemy"})
check("陌生人**不在**角色词表里（它是状态不是角色）",
      "unknown" not in PERSON_ROLES)
check("默认角色是普通人", DEFAULT_ROLE == "known")

db = tmpdir / "profile.db"
s = MemoryStore(db)

s.upsert_person("张三")
p = s.get_person("张三")
check("新登记的人默认角色 = known", p["role"] == "known")
check("角色带中文描述", p["role_desc"] == "普通人")
check("新人的档案字段都是 None",
      p["nationality"] is None and p["birthday"] is None
      and p["occupation"] is None and p["age"] is None)


# ══════════════════════════════════════════════════════════
section("3. 档案更新是覆盖式：空串 = 清空")
# ══════════════════════════════════════════════════════════

s.set_person_profile("张三", nationality="中国", birthday="1990-03-08",
                     occupation="老师", notes="楼下邻居")
p = s.get_person("张三")
check("国籍写入", p["nationality"] == "中国")
check("生日写入", p["birthday"] == "1990-03-08")
check("年龄由生日算出（不是存的）", p["age"] == age_from_birthday("1990-03-08"))
check("身份写入", p["occupation"] == "老师")
check("其它写入 notes", p["notes"] == "楼下邻居")

# 关键：不传的字段不该被清掉
s.set_person_profile("张三", occupation="医生")
p = s.get_person("张三")
check("只传身份 → 国籍原样保留", p["nationality"] == "中国")
check("只传身份 → 生日原样保留", p["birthday"] == "1990-03-08")
check("只传身份 → 身份已改", p["occupation"] == "医生")

# 关键：传空串 = 明确要求清空
s.set_person_profile("张三", nationality="", birthday="")
p = s.get_person("张三")
check("空串 → 国籍被清空（不是被忽略）", p["nationality"] is None)
check("空串 → 生日被清空", p["birthday"] is None)
check("生日清空后年龄也不再显示", p["age"] is None)
check("清空国籍不影响身份", p["occupation"] == "医生")

s.set_person_profile("张三", notes="   ")
check("纯空白也算清空", s.get_person("张三")["notes"] is None)

check("给不存在的人改档案 → False", s.set_person_profile("查无此人",
                                                          nationality="中国") is False)


# ══════════════════════════════════════════════════════════
section("4. 非法角色被拒绝（和事件分类同样的思路）")
# ══════════════════════════════════════════════════════════

try:
    s.set_person_profile("张三", role="超级管理员")
    check("非法角色被拒绝", False, "居然写进去了")
except ValueError as e:
    check("非法角色被拒绝", True)
    print(f"      提示: {str(e)[:60]}...")

check("非法角色没被写进库", s.get_person("张三")["role"] == "known")


# ══════════════════════════════════════════════════════════
section("5. 创生人唯一")
# ══════════════════════════════════════════════════════════

s.upsert_person("测试员")
s.upsert_person("李四")
s.set_person_profile("测试员", role=CREATOR_ROLE)
check("设定创生人", s.get_person("测试员")["role"] == "creator")
check("创生人中文描述正确", s.get_person("测试员")["role_desc"] == "创生人")

s.set_person_profile("李四", role=CREATOR_ROLE)
check("新创生人上任", s.get_person("李四")["role"] == "creator")
check("旧创生人被降为管理员（不会有两个创生人）",
      s.get_person("测试员")["role"] == "admin")

s.set_person_profile("李四", role="admin")
s.set_person_profile("测试员", role=CREATOR_ROLE)
check("改回创生人后唯一性仍然成立",
      s.get_person("测试员")["role"] == "creator"
      and s.get_person("李四")["role"] == "admin")


# ══════════════════════════════════════════════════════════
section("6. 敌人 / 管理员角色")
# ══════════════════════════════════════════════════════════

s.set_person_profile("张三", role="enemy")
check("可以标为敌人", s.get_person("张三")["role"] == "enemy")
check("敌人中文描述正确", s.get_person("张三")["role_desc"] == "敌人")

s.set_person_profile("张三", role="known")
check("可以从敌人改回普通人", s.get_person("张三")["role"] == "known")


# ══════════════════════════════════════════════════════════
section("7. people_index —— 视觉模块每轮取一次的那份字典")
# ══════════════════════════════════════════════════════════

pi = s.people_index()
by_name = {v["name"]: v for v in pi.values()}
check("people_index 覆盖所有已登记的人",
      set(by_name) == {"张三", "测试员", "李四"}, f"实际 {sorted(by_name)}")
check("people_index 里创生人正确", by_name["测试员"]["role"] == "creator")
check("people_index 里普通人正确", by_name["张三"]["role"] == "known")
check("people_index 只查一次就拿到全部（不是逐个 get_person）", len(pi) == 3)
# ★ 键必须是 **id**：发布路径手上只有身体轨迹上的 person_id（脸看不见时也得
#   查得到），按姓名当键的话转身之后这一份就查不出人来 —— 而表现是「名字没了」，
#   不是报错。
check("★ 键是 id（int），且 id → name 真能翻回来（转身后查名字全靠它）",
      all(isinstance(k, int) for k in pi)
      and {pi[k]["name"] for k in pi} == {"张三", "测试员", "李四"},
      f"实际 {pi}")


# ══════════════════════════════════════════════════════════
section("8. who_is_home 带角色（LEFT JOIN，不是 JOIN）")
# ══════════════════════════════════════════════════════════

s.start_visit("测试员", detail="测试员 出现")
s.start_visit("路人甲", detail="路人甲 出现")   # 故意没登记进 people

home = {h["name"]: h for h in s.who_is_home()}
check("在场的人都在", set(home) == {"测试员", "路人甲"})
check("在场的人带角色", home["测试员"]["role"] == "creator")

# 这条是 LEFT JOIN 的意义所在：名字不在 people 表里的人不能整条消失
check("没登记的人在 still 显示为在场（LEFT JOIN 的意义）",
      "路人甲" in home)
check("没登记的人落到默认角色而不是 null",
      home["路人甲"]["role"] == DEFAULT_ROLE)

# 角色改了，who_is_home 立刻反映（它是现查的，没有缓存）
s.set_person_profile("测试员", role="admin")
home = {h["name"]: h for h in s.who_is_home()}
check("改了角色 who_is_home 立刻反映", home["测试员"]["role"] == "admin")

s.end_visit("测试员")
s.end_visit("路人甲")


# ══════════════════════════════════════════════════════════
section("9. get_person 与 list_people 字段一致")
# ══════════════════════════════════════════════════════════

s.set_person_profile("测试员", role=CREATOR_ROLE, nationality="中国",
                     birthday="2001-03-15", occupation="工程师")
detail = s.get_person("测试员")
listed = [p for p in s.list_people() if p["name"] == "测试员"][0]

shared = ["id", "name", "role", "role_desc", "nationality",
          "birthday", "age", "occupation", "notes", "has_face", "face_model"]
mismatch = [k for k in shared if detail[k] != listed[k]]
check("详情页与列表页的档案字段逐项一致", not mismatch, f"不一致: {mismatch}")
check("两边都用同一份列清单（_PROFILE_COLUMNS）", mismatch == [])
check("列表里也带角色", listed["role"] == "creator")
check("列表里年龄也是算的", listed["age"] == age_from_birthday("2001-03-15"))


# ══════════════════════════════════════════════════════════
section("10. 老库迁移：旧 people 表补列 + 默认角色")
# ══════════════════════════════════════════════════════════

old_db = tmpdir / "old.db"
conn = sqlite3.connect(old_db)
conn.executescript(
    """
    CREATE TABLE people (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE NOT NULL,
        created_at TEXT NOT NULL,
        thumbnail TEXT,
        notes TEXT,
        embedding BLOB,
        embedding_dim INTEGER,
        model TEXT,
        updated_at TEXT
    );
    """
)
# 模拟「换模型前录的」那种老行：没有 role / nationality / birthday / occupation
conn.execute(
    "INSERT INTO people (name, created_at, notes) VALUES (?, ?, ?)",
    ("老张", "2026-01-01T00:00:00", "迁移前就存在的人"),
)
conn.commit()
conn.close()

old = MemoryStore(old_db)   # 打开即触发 _migrate
# 裸 sqlite3.connect 的行是元组，PRAGMA 的第 2 列（下标 1）才是列名
_cols_conn = sqlite3.connect(old_db)
cols = {r[1] for r in _cols_conn.execute("PRAGMA table_info(people)")}
_cols_conn.close()
check("迁移补上了 role", "role" in cols)
check("迁移补上了 nationality", "nationality" in cols)
check("迁移补上了 birthday", "birthday" in cols)
check("迁移补上了 occupation", "occupation" in cols)

op = old.get_person("老张")
check("老库的人还在（迁移不删数据）", op is not None)
check("老库的人默认角色是 known 而不是 NULL", op["role"] == "known")
check("老库的人备注保留", op["notes"] == "迁移前就存在的人")

# role 为 NULL 的行（万一有）也要落到默认值，不能算不出颜色
conn = sqlite3.connect(old_db)
conn.execute("UPDATE people SET role = NULL WHERE name = '老张'")
conn.commit()
conn.close()
check("role 为 NULL 时回落到默认角色",
      MemoryStore(old_db).get_person("老张")["role"] == DEFAULT_ROLE)
check("role 为 NULL 时 people_index 也回落",
      {v["name"]: v["role"]
       for v in MemoryStore(old_db).people_index().values()}["老张"] == DEFAULT_ROLE)


# ══════════════════════════════════════════════════════════
section("11. 素材变体：录了几遍 / 单遍 = 低置信度")
# ══════════════════════════════════════════════════════════

import numpy as np  # noqa: E402

from src.memory.store import low_confidence  # noqa: E402

# ── 11a. 旧库必须补上这三列 ──
#
# 这三列存在的理由只有一个：**单遍录入**（人不在场时拿一段音频/一张照片录的）
# 在库里必须是个可分辨的状态。拿 `voice_consistency IS NULL` 兼表
# 「单遍」是不行的 —— 老库里 NULL 已经表示「这一列还没有」。
check("迁移补上了 voice_takes", "voice_takes" in cols)
check("迁移补上了 face_takes", "face_takes" in cols)
check("迁移补上了 face_consistency", "face_consistency" in cols)

# 老行这三列都是 NULL：既不是"单遍"，也不是"多遍"
op2 = MemoryStore(old_db).get_person("老张")
check("老库的人 voice_takes 是 None（未知 ≠ 单遍）", op2["voice_takes"] is None)
check("老库的人**不**被当成低置信度", low_confidence(op2) is False)

# ── 11b. 幂等：重复打开同一个旧库不能炸，也不能改数据 ──
#
# 这条有真牙齿：`_migrate` 里的 ALTER 在**两个进程同时开同一个旧库**时
# 会撞上 "duplicate column name"。独立录入程序与 agent 同时开着正是
# 本项目要支持的场景，所以这条路必须走得通。
for _ in range(3):
    MemoryStore(old_db)
check("重复打开旧库不抛异常（迁移幂等）",
      MemoryStore(old_db).get_person("老张") is not None)

# ── 11c. duplicate column name 必须被吞掉，别的 OperationalError 必须抛 ──
#
# ★ 夹具必须是一个**真的老库**：全新库按最新 schema 建表，`_migrate`
#   一列都不缺，于是**一条 ALTER 都不会发** —— 钩子不响，这里三条断言
#   就全是恒真的（第一版就是这么写的，三条里两条"通过"了一个假的）。
#   同样地 `created_at` 只在 CREATE TABLE 里、不在迁移表里，老库必须有它，
#   否则后面 upsert 会报 no such column。
def _make_old_people_db(path):
    c = sqlite3.connect(path)
    c.executescript(
        """
        CREATE TABLE people (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            created_at TEXT NOT NULL,
            thumbnail TEXT,
            notes TEXT,
            embedding BLOB,
            embedding_dim INTEGER,
            model TEXT,
            updated_at TEXT
        );
        """
    )
    c.execute("INSERT INTO people (name, created_at) VALUES (?, ?)",
              ("赛跑的人", "2026-01-01T00:00:00"))
    c.commit()
    c.close()


_race = tmpdir / "race.db"
_make_old_people_db(_race)

import src.memory.store as _store_mod  # noqa: E402

_real_connect = _store_mod.MemoryStore._connect


class _SqliteHook:
    """给 `sqlite3.Connection` 套一层，好在 ALTER 那一刻插一脚。

    ★ 为什么必须套一层而不是给 Connection 挂属性：`sqlite3.Connection`
      是 C 类型，**不允许设置属性** —— 直接 `conn.execute = f` 会抛
      AttributeError。而 `_migrate` 要测的恰恰是它自己调 `conn.execute`
      时的那条 except 分支。
    """

    def __init__(self, conn, on_sql):
        self._conn = conn
        self._on_sql = on_sql

    def execute(self, sql, *a, **k):
        self._on_sql(sql)
        return self._conn.execute(sql, *a, **k)

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def __enter__(self):
        self._conn.__enter__()
        return self

    def __exit__(self, *exc):
        return self._conn.__exit__(*exc)


_race_fired = []


def _racing_connect(self):
    """假装「另一个进程」在 PRAGMA 查询之后、ALTER 之前把列加上了。

    钩子**先把 ALTER 真的执行一次再抛** —— 这才是真实的那次竞态：
    对方提交成功，我们这条失败。只抛不执行的话，库最后是缺列的，
    测试就变成"构造函数没抛异常"这种证明不了任何事的断言。
    """
    real = _real_connect(self)

    def on_sql(sql):
        if sql.startswith("ALTER TABLE") and not _race_fired:
            _race_fired.append(sql)
            real.execute(sql)                        # 对方真的加上了
            raise sqlite3.OperationalError(
                "duplicate column name: " + sql.split()[5])

    return _SqliteHook(real, on_sql)


_store_mod.MemoryStore._connect = _racing_connect
try:
    _race_store = MemoryStore(_race)
    _race_ok = _race_store.get_person("赛跑的人")
except Exception as e:                                  # noqa: BLE001
    _race_ok = None
    _race_err = repr(e)
finally:
    _store_mod.MemoryStore._connect = _real_connect

# ★ 先证明探针真的响了 —— 钩子一次都没触发的话，下面那条断言是恒真的
check("竞态探针确实触发了（否则下面那条证不了任何事）",
      len(_race_fired) == 1, f"触发 {len(_race_fired)} 次")
check("撞上 duplicate column name 时不当成错误（构造成功）",
      _race_ok is not None, locals().get("_race_err", ""))
check("竞态之后列是齐的（对方加的那一列被认了）",
      _race_ok is not None and _race_ok["role"] == DEFAULT_ROLE,
      f"{_race_ok and _race_ok.get('role')}")


def _broken_connect(self):
    real = _real_connect(self)

    def on_sql(sql):
        if sql.startswith("ALTER TABLE"):
            raise sqlite3.OperationalError("database is locked")

    return _SqliteHook(real, on_sql)


_broken = tmpdir / "broken.db"
_make_old_people_db(_broken)          # 同样必须是老库，否则一条 ALTER 都不发
_store_mod.MemoryStore._connect = _broken_connect
try:
    MemoryStore(_broken)
    check("别的 OperationalError 必须继续抛（不能静默少几列）", False, "竟然没抛")
except sqlite3.OperationalError as e:
    check("别的 OperationalError 必须继续抛（不能静默少几列）",
          "locked" in str(e), repr(e))
finally:
    _store_mod.MemoryStore._connect = _real_connect

# ── 11d. takes 往返 ──
v3 = MemoryStore(tmpdir / "takes.db")
v3.set_voice_embedding("三遍的人", np.ones(256), "m", consistency=0.81, takes=3)
v3.set_face_embedding("三遍的人", np.ones(512), "m", takes=3, consistency=0.9)
v3.set_voice_embedding("一遍的人", np.zeros(256) + 1.0, "m", takes=1)
v3.set_face_embedding("一遍的人", np.zeros(512) + 1.0, "m", takes=1)

p3 = v3.get_person("三遍的人")
p1 = v3.get_person("一遍的人")
check("voice_takes 存得进去取得出来", p3["voice_takes"] == 3, f"{p3['voice_takes']}")
check("face_takes / face_consistency 存得进去取得出来",
      p3["face_takes"] == 3 and abs(p3["face_consistency"] - 0.9) < 1e-9,
      f"{p3['face_takes']} / {p3['face_consistency']}")
check("三遍的人不是低置信度", low_confidence(p3) is False)
check("一遍的人是低置信度", low_confidence(p1) is True)
check("一遍的人的 consistency 确实是 None（和「未知」同形，靠 takes 分辨）",
      p1["voice_consistency"] is None)

# list_people 和 get_person 必须报同一份 —— `_PROFILE_COLUMNS` 是共用的一份，
# 漏加一列就会出现"列表里有、详情里没有"这类静默不一致
_lp = {r["name"]: r for r in v3.list_people()}
check("list_people 也带 voice_takes",
      _lp["一遍的人"]["voice_takes"] == 1, f"{_lp['一遍的人'].get('voice_takes')}")

# ── 11e. 清除声纹/人脸时，takes 必须一起清 ──
#
# 不清的话会留下「没有声纹、但显示录了 1 遍」这种自相矛盾的档案 ——
# 而它在界面上看着完全正常。
v3.clear_voice_embedding("一遍的人")
p1b = v3.get_person("一遍的人")
check("清声纹后 voice_takes 也清了", p1b["voice_takes"] is None)
check("清声纹后不再是低置信度（而是「没有」）", low_confidence(p1b) is False)
check("清声纹不影响人脸", p1b["has_face"] is True)

v3.clear_face_embedding("一遍的人")
check("清人脸后 face_takes / face_consistency 也清了",
      v3.get_person("一遍的人")["face_takes"] is None
      and v3.get_person("一遍的人")["face_consistency"] is None)

# ── 11f. busy_timeout 必须是显式的 15 秒 ──
#
# 以前是"靠 sqlite3.connect 的默认值"。多了一个会和 agent 同时开同一个库的
# 独立程序之后，这个数就得写在代码里 —— 它是"写失败还是等"的分界。
_z = MemoryStore(tmpdir / "bt.db")
_c = _z._connect()
_timeout_ms = _c.execute("PRAGMA busy_timeout").fetchone()[0]
_c.close()
check("busy_timeout 是显式的 15000ms（不吃默认值）",
      _timeout_ms == 15000, f"实际 {_timeout_ms}")
check("**没有**开 WAL（那是数据库的持久属性，会连带影响 agent 侧）",
      _z._connect().execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal")


# ══════════════════════════════════════════════════════════
print(f"\n{'═' * 56}")
print("  结果")
print(f"{'═' * 56}")
print(f"  通过 {ok_count} 项，失败 {fail_count} 项")
sys.exit(1 if fail_count else 0)
