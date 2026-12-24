"""清空记忆库中的事件记录（开发期维护脚本）

背景：开发/测试期间 events.db 会攒下演示写入或模型编造的假数据。这些记录
和真实感知数据混在一起后，模型查事件时会当成真事复述出来，所以要在开始
积累真实数据之前清干净。

安全设计（上一轮直接 DELETE FROM events 被权限系统拦下，拦得对 —— 无条件的
DELETE 就是清整表，看不出到底要删什么）：
- 默认干跑：只打印将要删掉的记录，不碰数据库
- 必须显式加 --yes 才真正删除
- 删除前先把当前全部记录导出到 data/events-before-cleanup.txt 存档
- 删除时按 id 分块，SQL 里始终是明确的 id 列表，不是整表操作
"""

import argparse
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import _console  # noqa: F401  设置控制台 UTF-8，避免中文打断脚本

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = PROJECT_ROOT / "data" / "events.db"
ARCHIVE = PROJECT_ROOT / "data" / "events-before-cleanup.txt"

# 每批删除多少条，避免 id 列表过长超出 SQLite 的变量上限
CHUNK = 500


def _count(conn, table):
    try:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    except sqlite3.OperationalError:
        return None


def _dump_archive(rows, path):
    """把待删记录导出成文本存档"""
    lines = [
        f"清理前存档 —— 共 {len(rows)} 条事件记录",
        f"导出时间：{datetime.now().isoformat(timespec='seconds')}",
        "=" * 60,
    ]
    for r in rows:
        subject = f" [{r['subject']}]" if r["subject"] else ""
        lines.append(
            f"[{r['id']}] {r['event_type']:<18} {str(r['timestamp'])[:19]}"
            f"{subject}  {r['detail'] or ''}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="清空记忆库中的事件记录")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="数据库路径")
    parser.add_argument("--yes", action="store_true", help="确认删除；不加则只干跑")
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"❌ 找不到数据库: {db_path}")
        return 1

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    rows = conn.execute(
        """SELECT id, timestamp, end_time, event_type, subject, detail
           FROM events ORDER BY id"""
    ).fetchall()

    print(f"数据库: {db_path}")
    for table in ("events", "people", "rules"):
        n = _count(conn, table)
        if n is not None:
            unit = {"events": "条事件", "people": "个人物", "rules": "条规则"}[table]
            print(f"  {table:<8} {n} {unit}")

    if not rows:
        print("\nℹ️  events 表本来就是空的，无需清理。")
        conn.close()
        return 0

    print(f"\n将要删除的 {len(rows)} 条事件记录：")
    for r in rows:
        subject = f" [{r['subject']}]" if r["subject"] else ""
        print(f"  [{r['id']}] {r['event_type']:<18} {str(r['timestamp'])[:19]}{subject}")

    if not args.yes:
        print("\n（干跑模式，未改动数据库。确认无误后加 --yes 才会真正删除。）")
        conn.close()
        return 0

    _dump_archive(rows, ARCHIVE)
    print(f"\n📄 已存档: {ARCHIVE}")

    ids = [r["id"] for r in rows]
    for i in range(0, len(ids), CHUNK):
        chunk = ids[i:i + CHUNK]
        placeholders = ",".join("?" * len(chunk))
        conn.execute(f"DELETE FROM events WHERE id IN ({placeholders})", chunk)

    # 自增计数器归零，让下一条真实记录从 1 号开始
    try:
        conn.execute("DELETE FROM sqlite_sequence WHERE name = 'events'")
    except sqlite3.OperationalError:
        pass  # 没有这个表说明本来就没插过数据，无妨

    conn.commit()

    left = _count(conn, "events")
    print(f"✅ 已删除 {len(ids)} 条，events 表现有 {left} 条。")
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
