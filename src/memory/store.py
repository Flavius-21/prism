"""记忆存储层 - 事件日志、人物身份、长期规则

设计要点：
- 事件分类使用固定词表（EVENT_TYPES），模型只能从中选择，避免同一件事
  被记成五花八门的分类，导致日后查不出来。
- 人物到访用「未结束的会话」表示：出现时写入 end_time 为空的记录，
  离开时补上 end_time。于是「现在谁在场」就是一次简单查询，无需另维护状态。
- 去重与合并的责任在调用方（视觉/音频模块），本层只提供原语。
"""

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


# ─── 事件分类词表（模型只能从这里选）───
EVENT_TYPES = {
    # 人物
    "person_visit": "某人出现并停留，一次完整的到访",
    # ★ 这个分类**脸和声音共用**。"有个没登记的人在"这件事，
    #   不管从脸发现还是从声音发现，语义相同 —— 而分成两个分类之后，
    #   `query_events("person_unknown")` 就只能拿到一半，要查"陌生人来过没有"
    #   得先知道当时是哪条通道发现的。那是把实现细节泄漏给了查询的人。
    #   来源记在 extra.source 里（face / voice），要区分时再看。
    "person_unknown": "检测到陌生人（未登记的人脸或声音）",
    "person_multiple": "同时出现多个人",
    # 声音
    "sound_glass": "玻璃破碎声",
    "sound_scream": "尖叫或呼救声",
    "sound_knock": "敲门声",
    "sound_alarm": "警报声",
    "sound_other": "其他异常声响",
    # 语音（听觉模块）
    # 描述里**不承诺下一步会发生什么**：本轮还没接对话，写"已执行""已处理"
    # 就是跟 `notify` 那条旧账（后端不可用却回"已发出通知"）犯同一个错。
    # 它记录的只有一件事 —— 这个人，在这个时刻，对着机器说了这句话。
    "voice_command": "用户通过语音说的话，已经过唤醒词与声纹确认",
    # 环境
    "motion_detected": "画面中有运动，但未识别到人脸",
    "camera_issue": "摄像头异常：断开、被遮挡或被移动",
    "microphone_issue": "麦克风异常：断开、被占用或读不到数据",
    # ★ 风险等级只加**这一个**键（视觉增强 Phase 5）。等级与线索全放 extra 里，
    #   不按等级拆成 risk_low/risk_mid/risk_high —— 那样每加一档都要动词表，
    #   而查询的人要查"有没有升高过"就得先知道有哪几档。
    #   措辞是描述性的（「风险等级」），不是结论性的（「威胁」）—— 硬规格。
    "risk_elevated": "行为分析判定的风险等级升高，等级与线索见 extra",
    # 系统
    "system_event": "系统事件：启动、停止、模块开关",
    # 用户
    "user_note": "用户主动记录的备注",
    # 行动
    "notification_sent": "已向用户发出通知",
}

LEVELS = ("info", "warning", "critical")

# 会话类事件（有开始和结束）的事件类型
SESSION_TYPES = ("person_visit",)


# ─── 人物角色词表 ───
# 角色决定这个人的框画成什么颜色，也决定 Agent 怎么称呼他。
#
# 注意这里**没有「陌生人」** —— 那不是一种被赋予的角色，而是
# 「没匹配上任何已登记的人」这个状态本身。把状态塞进词表，会让
# 「一个被标成陌生人的已登记者，和一个真的没登记的人，怎么区分」
# 变成一个没有答案的问题。陌生人在前端是一条独立的取色分支。
PERSON_ROLES = {
    "creator": "创生人",
    "admin": "管理员",
    "known": "普通人",
    "enemy": "敌人",
}
DEFAULT_ROLE = "known"
CREATOR_ROLE = "creator"


def age_from_birthday(birthday, today=None):
    """由生日算年龄（周岁）。算不出来就返回 None，不猜。

    生日存 `YYYY-MM-DD` 而不是存一个年龄数字，是因为**数字会过期** ——
    档案里的「25 岁」过一年就是错的，而它是给人看的，错了很刺眼。
    存生日则永远算得对。
    """
    if not birthday:
        return None
    try:
        born = datetime.strptime(str(birthday).strip(), "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None

    now = today or datetime.now().date()
    # 周岁：今年生日还没到就减一岁
    years = now.year - born.year
    if (now.month, now.day) < (born.month, born.day):
        years -= 1
    return years if 0 <= years <= 200 else None


# people 表里构成「人物档案」的列。get_person 和 list_people 都用这一份，
# 加字段时只需改这里 —— 两边各写一份的话，漏改一边就会出现
# 「列表里有、详情里没有」这类静默不一致
_PROFILE_COLUMNS = (
    "id, name, created_at, thumbnail, notes, role, nationality, "
    "birthday, occupation, embedding_dim, model, updated_at, "
    "voice_embedding_dim, voice_model, voice_consistency, voice_takes, "
    "face_takes, face_consistency"
)


def _row_to_profile(row):
    """把 people 表的一行转成档案字典（不含到访统计）"""
    role = row["role"] or DEFAULT_ROLE
    return {
        "id": row["id"],
        "name": row["name"],
        "role": role,
        "role_desc": PERSON_ROLES.get(role, role),
        "nationality": row["nationality"],
        "birthday": row["birthday"],
        # 年龄是**算出来的**，不是存的。存岁数过一年就错，存生日永远对
        "age": age_from_birthday(row["birthday"]),
        "occupation": row["occupation"],
        "notes": row["notes"],
        "has_face": row["embedding_dim"] is not None,
        "face_model": row["model"],
        # 声纹与脸**各记各的**：一个人可以只录了脸、只录了声纹、或都录了。
        # 用两个标志而不是一个 `enrolled`，是因为"他录了脸但没录声纹"
        # 和"他两个都没录"要给出不同的提示
        "has_voice": row["voice_embedding_dim"] is not None,
        "voice_model": row["voice_model"],
        "voice_consistency": row["voice_consistency"],
        # ★★ 「录了几遍」必须**单独存**，不能拿 `consistency IS NULL` 兼表。
        #    旧库里 NULL 的含义是「这个字段还没有」（迁移补的列），
        #    而「只录了 1 遍、所以没得比」是另一回事 —— 两者混在一起之后
        #    "单遍低置信度"就退化成了"信息缺失"，而那正是我们最需要
        #    在档案面板上看见的状态（低置信度声纹会在以后每次唤醒时
        #    安静地把人拒掉，日志里看不出任何异常）。
        #    「有几遍」也是**固有属性**：录完之后取多少次都不变，该存。
        "voice_takes": row["voice_takes"],
        "face_takes": row["face_takes"],
        "face_consistency": row["face_consistency"],
    }


def check_role(role):
    """校验角色名；返回归一化后的值（空 = None）。**不合法就 raise ValueError。**

    ★ 抽出来是因为**有一个调用点需要在建档之前就知道角色对不对**。
      独立录入程序先 `upsert_person` 再 `set_person_profile`，如果角色非法，
      那个人**已经被建出来了** —— 于是用户看到「报错了」，但名字已经进库，
      下次打开列表会发现一个只有名字、没有档案的人。校验必须能在建档前跑。

    （agent 的 `/api/person` 现在仍然是"先建后校验"的顺序，表现就是上面那句
      「报错了但名字进去了」。不难看，但它不是这里要改的东西 —— 改它要动
      agent 那条已经验收过的路径。）
    """
    role = (role or "").strip() or None
    if role is not None and role not in PERSON_ROLES:
        raise ValueError(
            f"未知的角色 '{role}'。只能使用: {', '.join(PERSON_ROLES)}"
        )
    return role


def low_confidence(person):
    """这个人的声纹是不是「只录了 1 遍」的**低置信度**状态。

    判定只认 `voice_takes == 1`，不看 `voice_consistency` —— 后者为 None
    还有「老库迁移上来的、根本没测过」这一种，那不该被说成"低置信度"
    （它连"录过一遍"都不确定）。**单遍才叫低置信度**，因为它有一个
    确切的安全含义：没有第二遍可比，所以没有任何东西能证明这人录得准。

    给 UI 与命令行共用，避免两处各写一份判断然后漂移。
    """
    return person.get("voice_takes") == 1


# ─── schema 迁移表：表名 → 该表在后续版本中新增过的列 ───
# 老库缺哪列就补哪列，已存在则原样跳过。加新列时在这里添一行。
_COLUMN_MIGRATIONS = {
    "events": (
        ("end_time", "TEXT"),
        ("duration", "INTEGER"),
        ("subject", "TEXT"),
    ),
    "people": (
        ("embedding", "BLOB"),
        ("embedding_dim", "INTEGER"),
        ("model", "TEXT"),
        ("updated_at", "TEXT"),
        # 人物档案（2026-09-13 新增）。「其它」复用已有的 notes 列。
        # role 给默认值是必须的：老库里已有的人补上这一列后会是 NULL，
        # 而 NULL 在颜色映射里落不到任何一条分支上
        ("role", f"TEXT DEFAULT '{DEFAULT_ROLE}'"),
        ("nationality", "TEXT"),
        ("birthday", "TEXT"),      # ISO YYYY-MM-DD，年龄由它现算
        ("occupation", "TEXT"),
        # ─── 声纹（2026-09-13 新增，听觉模块 Phase 4）───
        # ★★ **绝不能复用上面那三列（embedding / embedding_dim / model）**。
        #    那是人脸的。同理那句注释在这里一样成立、而且后果更重：
        #    声纹的 256 维和人脸的 512 维连长度都不同，混进同一列之后
        #    `best_match` 会拿人脸向量去和声纹向量算余弦 —— 那不会报错，
        #    只会给出一个毫无意义的数字，然后静默影响识别结果。
        #    **污染是静默的**，这就是为什么它必须是三列新的。
        ("voice_embedding", "BLOB"),
        ("voice_embedding_dim", "INTEGER"),
        ("voice_model", "TEXT"),
        # 录入时三遍两两余弦的**最小值**。存它不存平均：这个数唯一的作用
        # 是"这人的声纹录得稳不稳"，那就该由最差的那一遍决定
        ("voice_consistency", "REAL"),
        # ─── 素材变体（2026-09-14 新增，独立录入程序 Phase 5）───
        # ★ 做的是「人不在场也能录入」：拿手机拍的照片、录的音频。
        #   由此多出一个麦克风录入没有的状态：**只录了 1 遍**。
        #   用户明确要的是「允许，但必须标出来，不得假装和三遍等价」。
        #
        #   为什么不能拿 `consistency IS NULL` 兼表「单遍」：老库里
        #   NULL 已经表示「这一列还没有」（迁移补的），两个意思会分不开。
        #   `has_voice` 已经用 `*_dim IS NOT NULL` 兼表了存在性 ——
        #   再让第三个语义挤进同一个 NULL 上，就是又一处"看起来正常"的错。
        ("voice_takes", "INTEGER"),
        ("face_takes", "INTEGER"),
        # 人脸走与声纹**同一套**多张一致性逻辑（`pairwise_consistency`，
        # 已在 Phase 0 抽到 `src/vectors.py`，两边共用一份实现）
        ("face_consistency", "REAL"),
    ),
}


class MemoryStore:
    """记忆存储 - SQLite 实现"""

    def __init__(self, db_path=None):
        if db_path is None:
            db_path = PROJECT_ROOT / "data" / "events.db"
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        # ★ 显式设，不吃 sqlite3.connect 的默认值（5 秒）。
        #   以前这里是"靠默认值"，而默认值是**别人代码里的一个数** ——
        #   `sqlite3.connect(timeout=...)` 的默认值哪天变了，这里不会有任何
        #   迹象，只会表现为偶发的 "database is locked"。
        #
        #   为什么是 15 秒：库本身是**回滚日志模式（没有 WAL）**，同一时刻
        #   只允许一个写者。现在多了一个独立录入程序会和 agent 同时开着
        #   同一个 `data/events.db`，而本项目的写全是亚毫秒的短写 ——
        #   15 秒是四个数量级的余量。宁可等，也不要写失败：
        #   写失败的那次正是"用户点了保存，以为存上了"的那次。
        conn.execute("PRAGMA busy_timeout = 15000")
        return conn

    def _init_schema(self):
        """建表并补齐旧版本缺失的列。可安全反复调用。"""
        with self._connect() as conn:
            # 1) 建表。新库按最新结构建好；旧库已存在则原样跳过
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp  TEXT NOT NULL,
                    end_time   TEXT,
                    duration   INTEGER,
                    event_type TEXT NOT NULL,
                    subject    TEXT,
                    detail     TEXT,
                    level      TEXT DEFAULT 'info',
                    extra      TEXT
                );

                CREATE TABLE IF NOT EXISTS people (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    name          TEXT UNIQUE NOT NULL,
                    created_at    TEXT NOT NULL,
                    thumbnail     TEXT,
                    notes         TEXT,
                    -- 人脸特征向量。存 BLOB 不存 JSON：
                    -- JSON 文本 6-8KB，二进制 float32 只要 2KB，
                    -- 且比对时 np.frombuffer 零转换
                    embedding     BLOB,
                    embedding_dim INTEGER,
                    -- 产出这条向量的模型名。不同识别模型的 embedding
                    -- **完全不可比**，存下来才能在比对时发现「这是换模型前
                    -- 录的」并拒绝算出一个无意义的相似度
                    model         TEXT,
                    updated_at    TEXT,
                    -- ─── 人物档案 ───
                    -- 角色（创生人/管理员/普通人/敌人），决定框的颜色。
                    -- 词表见 PERSON_ROLES；陌生人不在词表里
                    role          TEXT DEFAULT 'known',
                    nationality   TEXT,
                    -- 生日存日期不存岁数：数字会过期，日期永远算得对
                    birthday      TEXT,
                    occupation    TEXT,
                    -- ─── 声纹（听觉模块 Phase 4）───
                    -- ★ 与人脸那三列**分开**，理由见 _COLUMN_MIGRATIONS 里那段：
                    -- 两者维度都不同，混用会算出一个不报错的、无意义的相似度
                    voice_embedding     BLOB,
                    voice_embedding_dim INTEGER,
                    voice_model         TEXT,
                    -- 录入时三遍两两余弦的最小值（稳定性指标，不是准确率）
                    voice_consistency   REAL,
                    -- ─── 素材变体（独立录入程序）───
                    -- 独立样本数。声纹：录了几遍，1 = 低置信度（没有第二遍
                    -- 可比）。人脸：几张照片，**人脸没有低置信度这一说**。
                    -- NULL = 未知（老库）。详见 _row_to_profile 里那段
                    voice_takes         INTEGER,
                    face_takes          INTEGER,
                    face_consistency    REAL
                );

                CREATE TABLE IF NOT EXISTS rules (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    content    TEXT NOT NULL,
                    active     INTEGER DEFAULT 1
                );
                """
            )

            # 2) 给旧库补列。必须在建索引之前，否则索引会因列不存在而失败
            self._migrate(conn)

            # 3) 列齐了，再建索引
            conn.executescript(
                """
                CREATE INDEX IF NOT EXISTS idx_events_time ON events(timestamp);
                CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);
                CREATE INDEX IF NOT EXISTS idx_events_subj ON events(subject);
                CREATE INDEX IF NOT EXISTS idx_events_open ON events(end_time);
                """
            )

    def _migrate(self, conn):
        """给旧版本建的表补上缺失的列，历史数据原样保留

        写成「表 → 列清单」的映射，而不是只盯着 events 表。
        加新的列时往下面的映射里添一行就行，不用再想一遍这段逻辑。

        注意：必须在建索引之前调用，否则索引会因列不存在而失败
        （比如 idx_events_open 用到 end_time，而旧库没这一列）。
        """
        for table, columns in _COLUMN_MIGRATIONS.items():
            existing = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
            for column, decl in columns:
                if column in existing:
                    continue
                try:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
                except sqlite3.OperationalError as e:
                    # ★ 「已经有人加了」不是错误。两个进程（agent + 独立录入
                    #   程序）同时开一个旧库时，两边都会走到这里：各自的
                    #   PRAGMA 查询都在对方 ALTER 之前，于是都认为该加。
                    #   加在后面的那个拿到 "duplicate column name"。
                    #   吞掉它**只在**这一种情况下是对的 —— 别的
                    #   OperationalError（比如库被锁死、磁盘满）必须继续往上抛，
                    #   否则就变成"启动时静默地少了几列"，而那正是要防的事。
                    if "duplicate column name" not in str(e).lower():
                        raise
                    existing.add(column)

    # ─────────────── 事件 ───────────────

    def log_event(
        self,
        event_type,
        subject=None,
        detail="",
        level="info",
        extra=None,
        start_time=None,
        end_time=None,
        duration=None,
    ):
        """写入一条事件

        Args:
            event_type: 必须来自 EVENT_TYPES 词表
            subject:    涉及的人（姓名），可选
            detail:     文字描述
            level:      info / warning / critical
            extra:      附加数据（dict，会存成 JSON）
            start_time / end_time / duration: 会话类事件使用

        Returns:
            新记录 id；若 event_type 不在词表中则返回 None
        """
        if event_type not in EVENT_TYPES:
            raise ValueError(
                f"未知的事件分类 '{event_type}'。"
                f"只能使用: {', '.join(EVENT_TYPES.keys())}"
            )
        if level not in LEVELS:
            level = "info"

        start = start_time or datetime.now().isoformat()

        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO events
                   (timestamp, end_time, duration, event_type, subject,
                    detail, level, extra)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    start,
                    end_time,
                    duration,
                    event_type,
                    subject,
                    detail,
                    level,
                    json.dumps(extra, ensure_ascii=False) if extra else None,
                ),
            )
            return cur.lastrowid

    def query_events(
        self,
        event_type=None,
        subject=None,
        minutes=None,
        level=None,
        limit=50,
    ):
        """按条件查询事件，按时间倒序返回"""
        sql = """SELECT id, timestamp, end_time, duration, event_type,
                        subject, detail, level, extra
                 FROM events WHERE 1=1"""
        params = []

        if event_type:
            # 支持前缀查询，例如 person 匹配 person_visit / person_unknown
            if event_type.endswith("*"):
                sql += " AND event_type LIKE ?"
                params.append(event_type[:-1] + "%")
            else:
                sql += " AND event_type = ?"
                params.append(event_type)

        if subject:
            sql += " AND subject = ?"
            params.append(subject)

        if level:
            sql += " AND level = ?"
            params.append(level)

        if minutes:
            cutoff = (datetime.now() - timedelta(minutes=minutes)).isoformat()
            sql += " AND timestamp >= ?"
            params.append(cutoff)

        sql += " ORDER BY timestamp DESC LIMIT ?"
        params.append(int(limit))

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        return [self._row_to_event(r) for r in rows]

    def _row_to_event(self, row):
        return {
            "id": row["id"],
            "timestamp": row["timestamp"],
            "end_time": row["end_time"],
            "duration": row["duration"],
            "type": row["event_type"],
            "type_desc": EVENT_TYPES.get(row["event_type"], "未知分类"),
            "subject": row["subject"],
            "detail": row["detail"],
            "level": row["level"],
            "extra": json.loads(row["extra"]) if row["extra"] else None,
        }

    # ─────────────── 人物到访（会话）───────────────

    def start_visit(self, person, when=None, detail=""):
        """开启一次到访。若该人已有未结束的到访，直接返回那一条。

        返回: (事件id, 是否新建)
        """
        open_id = self._open_visit_id(person)
        if open_id:
            return open_id, False

        eid = self.log_event(
            event_type="person_visit",
            subject=person,
            detail=detail or f"{person} 出现",
            start_time=when,
        )
        return eid, True

    def end_visit(self, person, when=None, min_duration=0):
        """结束该人最近的未结束到访

        Args:
            min_duration: 若停留时间不足这个秒数，则删除该记录（视为路过）
        """
        open_id = self._open_visit_id(person)
        if not open_id:
            return False

        with self._connect() as conn:
            row = conn.execute(
                "SELECT timestamp FROM events WHERE id = ?", (open_id,)
            ).fetchone()
            if not row:
                return False

            start = datetime.fromisoformat(row["timestamp"])
            end = datetime.fromisoformat(when) if when else datetime.now()
            duration = int((end - start).total_seconds())

            if duration < min_duration:
                # 停留太短，视为路过，直接删掉不留痕
                conn.execute("DELETE FROM events WHERE id = ?", (open_id,))
                return False

            conn.execute(
                """UPDATE events
                   SET end_time = ?, duration = ?,
                       detail = ?
                   WHERE id = ?""",
                (
                    end.isoformat(),
                    duration,
                    f"{person} 停留 {self._fmt_duration(duration)}",
                    open_id,
                ),
            )
        return True

    def _open_visit_id(self, person):
        with self._connect() as conn:
            row = conn.execute(
                """SELECT id FROM events
                   WHERE event_type = 'person_visit'
                     AND subject = ?
                     AND end_time IS NULL
                   ORDER BY timestamp DESC LIMIT 1""",
                (person,),
            ).fetchone()
        return row["id"] if row else None

    def who_is_home(self):
        """当前仍在场的人（基于未结束的到访记录）

        带上 role：界面要按角色给框和列表上色，而「在场」是从 events 表查的、
        角色在 people 表 —— 让调用方再逐个 get_person 会把一次查询变成 N 次。
        LEFT JOIN 而不是 JOIN：万一某条到访的人后来被从 people 里删了，
        这个人应该还显示为在场（只是没角色），而不是整条记录消失。
        """
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT e.id, e.subject, e.timestamp, e.detail,
                          p.role, p.id AS person_id
                   FROM events e
                   LEFT JOIN people p ON p.name = e.subject
                   WHERE e.event_type = 'person_visit' AND e.end_time IS NULL
                   ORDER BY e.timestamp"""
            ).fetchall()
        home = []
        for r in rows:
            role = r["role"] or DEFAULT_ROLE
            home.append(
                {
                    "id": r["id"],
                    "person_id": r["person_id"],
                    "name": r["subject"],
                    "role": role,
                    # 中文名由后端给，前端不再抄一份词表 —— 抄两份迟早漏改一份
                    "role_desc": PERSON_ROLES.get(role, ""),
                    "since": r["timestamp"],
                    "since_desc": _human_time(r["timestamp"]),
                }
            )
        return home

    def close_dangling_visits(self):
        """启动时清理：把上次异常退出遗留的未结束到访标记为未知结束

        否则「谁在场」会永远显示一批早就走了的人。
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, timestamp, subject FROM events WHERE end_time IS NULL"
            ).fetchall()

            for r in rows:
                conn.execute(
                    """UPDATE events
                       SET end_time = ?, duration = NULL,
                           detail = ?
                       WHERE id = ?""",
                    (
                        r["timestamp"],
                        f"{r['subject']} 的到访记录因程序重启而中断，结束时间未知",
                        r["id"],
                    ),
                )
        return len(rows)

    @staticmethod
    def _fmt_duration(seconds):
        if seconds < 60:
            return f"{seconds} 秒"
        if seconds < 3600:
            return f"{seconds // 60} 分钟"
        h, m = divmod(seconds // 60, 60)
        return f"{h} 小时 {m} 分钟" if m else f"{h} 小时"

    # ─────────────── 人物身份 ───────────────

    def upsert_person(self, name, thumbnail=None, notes=None):
        """新增或更新人物档案"""
        now = datetime.now().isoformat()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM people WHERE name = ?", (name,)
            ).fetchone()

            if existing:
                if thumbnail or notes:
                    conn.execute(
                        """UPDATE people
                           SET thumbnail = COALESCE(?, thumbnail),
                               notes     = COALESCE(?, notes)
                           WHERE id = ?""",
                        (thumbnail, notes, existing["id"]),
                    )
                return existing["id"]

            cur = conn.execute(
                "INSERT INTO people (name, created_at, thumbnail, notes) VALUES (?, ?, ?, ?)",
                (name, now, thumbnail, notes),
            )
            return cur.lastrowid

    def get_person(self, name):
        """取某个人的档案 + 到访统计"""
        with self._connect() as conn:
            row = conn.execute(
                f"""SELECT {_PROFILE_COLUMNS}
                    FROM people WHERE name = ?""",
                (name,),
            ).fetchone()
            if not row:
                return None

            stats = conn.execute(
                """SELECT COUNT(*) AS visits,
                          MAX(timestamp) AS last_seen,
                          SUM(COALESCE(duration, 0)) AS total_seconds
                   FROM events
                   WHERE event_type = 'person_visit' AND subject = ?""",
                (name,),
            ).fetchone()

        profile = _row_to_profile(row)
        profile.update(
            {
                "registered_at": row["created_at"],
                "face_updated_at": row["updated_at"],
                "visit_count": stats["visits"] or 0,
                "last_seen": stats["last_seen"],
                "last_seen_desc": _human_time(stats["last_seen"])
                if stats["last_seen"]
                else "从未",
                "total_stay": self._fmt_duration(int(stats["total_seconds"] or 0)),
            }
        )
        return profile

    def set_person_profile(
        self, name, role=None, nationality=None, birthday=None,
        occupation=None, notes=None,
    ):
        """覆盖式更新人物档案。**空字符串表示清空**，不是「不修改」。

        与 `upsert_person` 的 COALESCE 语义刻意不同：那个是采集人脸时顺带
        建档（没填的字段不该覆盖已有值），这个是用户对着表单逐格填的 ——
        他把国籍删掉再保存，意思就是「清掉」，被悄悄留着才是 bug。

        Returns: True 改动了；False 查无此人
        """
        # 空串在词表校验**之前**就归一成 None（=不改）。否则表单里一个
        # 空的角色下拉框会撞上「非法角色」的校验，报一个莫名其妙的错 ——
        # 而"没选"本来就不是"选了个非法值"。
        # ★ 归一化和校验都在 `check_role()` 里 —— 独立录入程序要在**建档之前**
        #   用同一条规矩问一遍，所以那两件事只有一处实现
        role = check_role(role)

        _UNSET = object()   # 「调用方没提这个字段」和「要把它清空」是两回事

        def _clean(v):
            """None = 不修改；空串/纯空白 = 清空（存 NULL）

            只 strip 不做格式校验 —— 生日合不合法交给 age_from_birthday，
            它算不出来返回 None，界面就不显示年龄：不崩，也不瞎猜。
            """
            if v is None:
                return _UNSET
            s = str(v).strip()
            return s or None

        fields = {
            "role": _clean(role),
            "nationality": _clean(nationality),
            "birthday": _clean(birthday),
            "occupation": _clean(occupation),
            "notes": _clean(notes),
        }

        with self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM people WHERE name = ?", (name,)
            ).fetchone()
            if not row:
                return False

            updates = {k: v for k, v in fields.items() if v is not _UNSET}
            if updates:
                updates["updated_at"] = datetime.now().isoformat()
                sets = ", ".join(f"{k} = ?" for k in updates)
                conn.execute(
                    f"UPDATE people SET {sets} WHERE id = ?",
                    (*updates.values(), row["id"]),
                )

            # 创生人只能有一个 —— 它是「这个 Agent 是为谁建的」的标记，
            # 有两个就等于没有。设新的自动把旧的降为管理员，而不是报错：
            # 用户想表达的转移意图是清楚的，拒绝它没有意义
            if fields.get("role") == CREATOR_ROLE:
                conn.execute(
                    """UPDATE people SET role = 'admin'
                       WHERE role = ? AND id != ?""",
                    (CREATOR_ROLE, row["id"]),
                )
        return True

    def people_index(self):
        """{id: {"name", "role"}} —— 给视觉模块每轮取一次，用来决定框的颜色和标签

        整表查一次比逐个 get_person 好：每轮推理都要用，查一次拿份字典，
        别在检测循环里反复开连接。

        ★ 键是 **id** 而不是姓名：发布路径手上拿到的是**身体轨迹**上的
          `person_id`（脸看不见时也得查得到，这正是「身份粘身体」），
          而颜色要按**姓名**查角色。一份投影同时伺候两条路，
          免得同一张表每帧查两遍、两遍还可能各漏各的字段。
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, role FROM people ORDER BY id").fetchall()
        return {r["id"]: {"name": r["name"], "role": r["role"] or DEFAULT_ROLE}
                for r in rows}

    def list_people(self):
        """列出所有已登记的人（含完整档案与角色）

        档案字段走 `_row_to_profile`，和 get_person 共用一份列清单。
        """
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_PROFILE_COLUMNS} FROM people ORDER BY id"
            ).fetchall()
        return [
            dict(
                _row_to_profile(r),
                registered_at=r["created_at"],
                face_updated_at=r["updated_at"],
            )
            for r in rows
        ]

    # ─────────────── 人脸特征向量 ───────────────

    @staticmethod
    def _normalize(embedding, what="特征向量"):
        """L2 归一化。返回 float32 的 numpy 数组

        numpy 在这里才 import：记忆是核心模块、开机就加载，
        不该因为没装视觉依赖（numpy 是 opencv 带来的）就连记忆一起用不了。

        `what` 只影响报错措辞。**别小看它**：声纹和人脸都走这个函数，
        报错里写死"人脸"的话，声纹录入失败时用户会去找摄像头。
        """
        import numpy as np

        vec = np.asarray(embedding, dtype="float32").ravel()
        norm = float(np.linalg.norm(vec))
        if norm <= 0:
            raise ValueError(f"{what}长度为 0，无法归一化")
        return vec / norm

    def set_face_embedding(self, name, embedding, model, thumbnail=None,
                           takes=None, consistency=None):
        """录入或更新某人的面部特征向量

        存入前做 L2 归一化。为什么统一在这里归：buffalo 系列模型的输出是
        未归一化的，如果录入时不归、比对时归，两边尺度不一致就会算出错的
        相似度 —— 而且不报错，只是识别结果悄悄变差。

        Args:
            name: 人名，尚未建档会自动建
            embedding: 一维向量，list 或 numpy 数组都行
            model: 产出该向量的模型名（如 "buffalo_s"）。**必填** ——
                   没有它，日后换了模型就无法发现新旧向量不可比
            takes: **独立样本数** —— 有几个互不相干的样本参与了这一份特征。
                   一张照片 = 1；三张照片 = 3；**摄像头连拍的那 5 帧 = 1**
                   （同一场、同一秒、同一个角度的 5 帧不是 5 个独立样本，
                   算成 5 会让"样本很多"这句话变成假的）。
                   None = 没记（老库迁移上来的，或者调用方不知道）。
                   ⚠️ 人脸**没有**"低置信度"这个说法，别拿这里的 1 去标 ——
                   低置信度只认 `voice_takes == 1`（见 `low_confidence()`）。
                   理由：声纹是**门禁**，一份单遍声纹会安静地把本人拒掉；
                   而人脸在 agent 里只是"可能是谁"的建议，录错了随时能重拍。
            consistency: 多个样本两两余弦的最小值（`pairwise_consistency`），
                   与声纹那一列**同一个函数算的**，语义完全一致。
                   只有一个样本时是 None（没得可比），不是 0
        Returns:
            (person_id, 维度)
        """
        if not model:
            raise ValueError("必须记录产出 embedding 的模型名（model），否则将来无法判断向量是否可比")

        vec = self._normalize(embedding)
        person_id = self.upsert_person(name, thumbnail=thumbnail)
        now = datetime.now().isoformat()

        with self._connect() as conn:
            conn.execute(
                """UPDATE people
                   SET embedding = ?, embedding_dim = ?, model = ?,
                       face_takes = ?, face_consistency = ?, updated_at = ?
                   WHERE id = ?""",
                (vec.tobytes(), int(vec.shape[0]), model,
                 None if takes is None else int(takes),
                 None if consistency is None else float(consistency),
                 now, person_id),
            )
        return person_id, int(vec.shape[0])

    def get_face_embeddings(self, model=None):
        """取回全部人脸向量

        Args:
            model: 只取该模型产出的向量；None 表示全部
        Returns:
            {"vectors": [...], "names": [...], "models": [...], "dims": [...]}
            形状对齐 numpy，方便调用方一次堆成矩阵
        """
        import numpy as np

        sql = "SELECT name, embedding, embedding_dim, model FROM people WHERE embedding IS NOT NULL"
        params = []
        if model:
            sql += " AND model = ?"
            params.append(model)
        sql += " ORDER BY name"

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        names, vectors, models, dims = [], [], [], []
        for r in rows:
            vec = np.frombuffer(r["embedding"], dtype="float32")
            names.append(r["name"])
            vectors.append(vec)
            models.append(r["model"])
            dims.append(r["embedding_dim"])

        return {"vectors": vectors, "names": names, "models": models, "dims": dims}

    def best_match(self, embedding, model=None, top_k=3):
        """把一张人脸的向量和库里所有人比对，返回最像的几个

        **只返回分数，不判断阈值。** 阈值是识别策略（双阈值 + 迟滞 + 模糊带），
        属于视觉模块；存储层若自己定，换个场景就得改这里。

        Args:
            embedding: 查询向量（未归一化也行，这里会归）
            model: 查询向量的模型名。与库里某人的 model 不一致时，
                   **不比对**而是把该人放进 mismatched —— 不同模型的向量
                   相似度无意义，宁可报「需要重新录入」也不能给个假分数
        Returns:
            {
              "matches":    [{"name", "score"}, ...] 按分数降序,
              "mismatched": [人名, ...]  模型对不上、被跳过的人,
              "compared":   实际参与比对的人数,
              "total":      库里有向量的人数,
            }
        """
        return self._compare(embedding, self.get_face_embeddings(), model, top_k,
                             what="人脸特征向量")

    @staticmethod
    def _compare(embedding, data, model, top_k, what):
        """向量比对。**人脸和声纹共用这一份实现。**

        抽出来不是为了省行数，是为了**只留一条比对路径**：这段逻辑里
        「模型名对不上就不比」和「维度不同就不比」是两条安全闸门，
        写两遍就是给它们一次漂移的机会 —— 而漂移掉任何一条的后果都是
        **给出一个不报错的、无意义的相似度**（本项目已经为"同一份东西写两遍"
        付过学费：审计脚本自己那份环回设备词表漂了，漏报两个真实端点）。
        """
        import numpy as np

        total = len(data["names"])
        if total == 0:
            return {"matches": [], "mismatched": [], "compared": 0, "total": 0}

        query = MemoryStore._normalize(embedding, what)

        matches, mismatched = [], []
        for name, vec, vec_model, _dim in zip(
            data["names"], data["vectors"], data["models"], data["dims"]
        ):
            if model and vec_model != model:
                mismatched.append(name)
                continue
            if vec.shape != query.shape:
                mismatched.append(name)
                continue
            # 两边都已归一化，点积即余弦相似度
            matches.append({"name": name, "score": float(np.dot(query, vec))})

        matches.sort(key=lambda m: m["score"], reverse=True)
        return {
            "matches": matches[: max(1, int(top_k))],
            "mismatched": mismatched,
            "compared": len(matches),
            "total": total,
        }

    # ─────────────── 声纹特征向量 ───────────────
    #
    # ★★ 这一节与人脸那一节**列不同、表相同**。四个方法逐一镜像
    #    `set_face_embedding` / `get_face_embeddings` / `best_match` /
    #    `clear_face_embedding`，用的却是 voice_* 那三列。
    #    一个人就是一条 people 记录，同时挂着脸和声纹 ——
    #    "测试员"这个概念不用对两份数据。
    #
    #    比对逻辑（`_compare`）是共用的；**列名一个都不共用**。

    def set_voice_embedding(self, name, embedding, model, consistency=None,
                            thumbnail=None, takes=None):
        """录入或更新某人的声纹向量

        存入前 L2 归一化，理由与 `set_face_embedding` 同：录入时不归、
        比对时归，两边尺度不一致会算出错的相似度 —— 而且不报错。

        Args:
            name: 人名，尚未建档会自动建
            embedding: 一维向量（本项目的声纹模型给 256 维）
            model: 产出该向量的模型名（onnx 文件名）。**必填**
            consistency: 录入时多遍两两余弦的最小值，None 表示没测
            takes: 一共录了几遍。**1 = 低置信度**（人不在场时用一段音频
                   录的，没有第二遍可比）。None = 没记（老库）
        Returns:
            (person_id, 维度)
        """
        if not model:
            raise ValueError(
                "必须记录产出 embedding 的模型名（model），否则将来无法判断向量是否可比")

        vec = self._normalize(embedding, "声纹特征向量")
        person_id = self.upsert_person(name, thumbnail=thumbnail)
        now = datetime.now().isoformat()

        with self._connect() as conn:
            conn.execute(
                """UPDATE people
                   SET voice_embedding = ?, voice_embedding_dim = ?,
                       voice_model = ?, voice_consistency = ?, voice_takes = ?,
                       updated_at = ?
                   WHERE id = ?""",
                (vec.tobytes(), int(vec.shape[0]), model,
                 None if consistency is None else float(consistency),
                 None if takes is None else int(takes), now, person_id),
            )
        return person_id, int(vec.shape[0])

    def get_voice_embeddings(self, model=None):
        """取回全部声纹向量。返回结构与 `get_face_embeddings` 一致"""
        import numpy as np

        sql = ("SELECT name, voice_embedding, voice_embedding_dim, voice_model "
               "FROM people WHERE voice_embedding IS NOT NULL")
        params = []
        if model:
            sql += " AND voice_model = ?"
            params.append(model)
        sql += " ORDER BY name"

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        names, vectors, models, dims = [], [], [], []
        for r in rows:
            vec = np.frombuffer(r["voice_embedding"], dtype="float32")
            names.append(r["name"])
            vectors.append(vec)
            models.append(r["voice_model"])
            dims.append(r["voice_embedding_dim"])

        return {"vectors": vectors, "names": names, "models": models, "dims": dims}

    def best_voice_match(self, embedding, model=None, top_k=3):
        """把一段语音的声纹和库里所有人比对，返回最像的几个

        **只返回分数，不判断阈值** —— 与 `best_match` 同一条分工：
        阈值是识别策略（双阈值 + 模糊带 + margin），属于听觉模块。
        判定的实现在 `src/audio/voiceprint.py::decide()`，那里是纯函数、可穷举测试。

        Args:
            embedding: 查询向量（未归一化也行）
            model: 产出该向量的模型名。**对不上的人不比对**，放进 mismatched ——
                   不同模型的向量相似度无意义，宁可报「需要重新录入」
        Returns:
            与 `best_match` 同结构
        """
        return self._compare(embedding, self.get_voice_embeddings(), model, top_k,
                             what="声纹特征向量")

    def clear_voice_embedding(self, name):
        """清除某人的声纹向量（保留人物档案与人脸）"""
        with self._connect() as conn:
            cur = conn.execute(
                """UPDATE people
                   SET voice_embedding = NULL, voice_embedding_dim = NULL,
                       voice_model = NULL, voice_consistency = NULL,
                       voice_takes = NULL, updated_at = ?
                   WHERE name = ?""",
                (datetime.now().isoformat(), name),
            )
            return cur.rowcount > 0

    def clear_face_embedding(self, name):
        """清除某人的面部向量（保留人物档案与到访历史）"""
        with self._connect() as conn:
            cur = conn.execute(
                """UPDATE people
                   SET embedding = NULL, embedding_dim = NULL,
                       model = NULL, face_takes = NULL, face_consistency = NULL,
                       updated_at = ?
                   WHERE name = ?""",
                (datetime.now().isoformat(), name),
            )
            return cur.rowcount > 0

    # ─────────────── 长期规则 ───────────────

    def add_rule(self, content):
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO rules (created_at, content) VALUES (?, ?)",
                (datetime.now().isoformat(), content),
            )
            return cur.lastrowid

    def list_rules(self, active_only=True):
        sql = "SELECT id, created_at, content, active FROM rules"
        if active_only:
            sql += " WHERE active = 1"
        sql += " ORDER BY id"
        with self._connect() as conn:
            rows = conn.execute(sql).fetchall()
        return [
            {
                "id": r["id"],
                "created_at": r["created_at"],
                "content": r["content"],
                "active": bool(r["active"]),
            }
            for r in rows
        ]


def _human_time(iso_str):
    """把 ISO 时间转成『3 分钟前』这样的说法"""
    if not iso_str:
        return "未知"
    try:
        then = datetime.fromisoformat(iso_str)
    except (ValueError, TypeError):
        return iso_str

    delta = datetime.now() - then
    secs = int(delta.total_seconds())

    if secs < 0:
        return iso_str
    if secs < 60:
        return "刚刚"
    if secs < 3600:
        return f"{secs // 60} 分钟前"
    if secs < 86400:
        return f"{secs // 3600} 小时前"
    return f"{secs // 86400} 天前"


# 全局实例
store = MemoryStore()
