"""清理 pip 遗留在系统临时目录里的解包目录（维护脚本）

背景：pip 安装 wheel 时会先把包解压到 %TEMP%\\pip-unpack-<随机串>\\，
装完自己删掉。但如果安装过程被**中途杀掉**（网络慢、Ctrl-C、超时），
这些目录就留在那儿了。实测残留过 12 个目录、约 181MB —— 全都落在 C 盘。

这个脚本是「误伤」这件事的教训写成的。之前我直接对
`%TEMP%/pip-unpack-*` 执行 `rm -rf`，被权限系统拦下，拦得对：
在共享的临时目录里按通配符清扫，很容易连带删掉**别人的**东西
（同一台机器上其他程序正在用的临时文件、正在跑的另一个 pip）。

所以本脚本的安全设计：
- **先查有没有 pip/python 正在运行**，有就不删（那些目录可能正在被用）
- **只删超过 --min-age 的目录**，刚建的默认不动
- **默认干跑**，只列出将要删什么、多大、多久没动过
- 删除时把**每个目录的完整绝对路径**逐个交给 shutil.rmtree，
  不把通配符交给 shell —— 删什么在脚本里是确定的，可审阅
- 只认预定义的前缀，不接受任意路径参数

用法：
    python scripts/clean_pip_temp.py            # 干跑，看看有什么
    python scripts/clean_pip_temp.py --yes      # 真删
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import _console  # noqa: F401  设置控制台 UTF-8

#: 只清理这些前缀的目录。白名单而非黑名单 —— 不认识的东西一律不碰
PREFIXES = ("pip-unpack-", "pip-build-", "pip-install-")

#: 默认只删超过这个时长的（秒）。刚建出来的可能是**正在跑的** pip 的
DEFAULT_MIN_AGE = 3600.0


def _dir_size(path):
    """目录总大小（字节）。算不出来就当 0，不该让统计失败阻断清理"""
    total = 0
    try:
        for root, _dirs, files in os.walk(path):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def running_pip():
    """有 pip 正在跑吗。返回 (硬拦列表, 仅提示列表)

    防误伤的第一道闸。若此刻另一个 pip 正在解包，它的目录就在候选里 ——
    删了会让那次安装以莫名其妙的方式失败。

    分两档，因为一开始做成一档时**把这个脚本自己也拦住了**：
      · 命令行里出现 pip 的进程 → 硬拦。它就是在解包，目录正在被写
      · 其余 python.exe          → 仅提示

    **必须看命令行，不能只看进程名。** 早先的版本只认 `pip.exe`，
    把裸 `python.exe` 降级成"仅提示"，理由是"裸 python 不写 pip-unpack" ——
    这个理由是错的：`python -m pip install` 就是裸 python.exe，
    而它正是在写这些目录。那样一来年龄阈值就成了唯一防线，
    一旦被 --min-age 覆盖，就可能删掉一个正在跑的安装的解包状态。

    还要排除本进程及其父进程 —— 否则脚本永远在名单里看到自己。
    """
    # 取进程名 + 命令行。tasklist 不给命令行，用 CIM。
    # 用 PowerShell 而不是 wmic：wmic 在新版 Windows 上已被移除
    ps = (
        "Get-CimInstance Win32_Process -Filter \"Name='python.exe' or "
        "Name='pythonw.exe' or Name like 'pip%'\" | "
        "Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress"
    )
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
            capture_output=True, text=True, timeout=20,
        ).stdout.strip()
    except Exception:
        out = ""

    if not out:
        # 查不到就保守处理：既然无法排除 pip 在跑，报一个"硬拦"让调用方停下。
        # 返回空列表会让脚本在"查不出来"时照常删 —— 那是错误的方向
        return ["(无法枚举进程命令行，保守起见视为有 pip 在跑)"], []

    import json
    try:
        procs = json.loads(out)
    except Exception:
        return ["(进程列表解析失败，保守起见视为有 pip 在跑)"], []
    if isinstance(procs, dict):      # 只有一个结果时 ConvertTo-Json 不返回数组
        procs = [procs]

    # 自己 + 父进程（父通常是调用它的 shell/编辑器里的 python）
    self_pids = {os.getpid(), os.getppid()}

    hard, soft = [], []
    for p in procs:
        try:
            pid = int(p.get("ProcessId") or 0)
        except (TypeError, ValueError):
            continue
        if pid in self_pids:
            continue
        name = p.get("Name") or "?"
        cmdline = (p.get("CommandLine") or "").lower()

        # -m pip / pip install / pip3 —— 全是真在解包的
        is_pip = (
            name.lower().startswith("pip")
            or " -m pip" in cmdline
            or "pip.exe" in cmdline
            or " pip install" in cmdline
            or "pip3 install" in cmdline
        )
        (hard if is_pip else soft).append(f"{name}({pid})")
    return hard, soft


def find_candidates(temp_dir, min_age):
    """列出候选目录。**只读**，不碰文件系统以外的东西"""
    found = []
    now = time.time()
    try:
        entries = list(Path(temp_dir).iterdir())
    except OSError as e:
        print(f"读不到临时目录 {temp_dir}: {e}")
        return found

    for entry in entries:
        if not entry.is_dir():
            continue
        if not any(entry.name.startswith(p) for p in PREFIXES):
            continue
        try:
            mtime = entry.stat().st_mtime
        except OSError:
            continue
        age = now - mtime
        found.append({
            "path": entry,
            "size": _dir_size(entry),
            "age": age,
            "stale": age >= min_age,
        })

    found.sort(key=lambda d: d["size"], reverse=True)
    return found


def main():
    parser = argparse.ArgumentParser(
        description="清理 pip 遗留在临时目录里的解包目录"
    )
    parser.add_argument("--temp", default=None,
                        help="临时目录，默认取系统 %TEMP%")
    parser.add_argument("--min-age", type=float, default=DEFAULT_MIN_AGE,
                        help=f"只清理超过这个秒数没动过的，默认 {DEFAULT_MIN_AGE:.0f}")
    parser.add_argument("--yes", action="store_true",
                        help="确认删除；不加则只干跑")
    parser.add_argument("--force", action="store_true",
                        help="即使检测到 pip 在运行也删（危险，自己确保没在用）")
    args = parser.parse_args()

    temp_dir = Path(args.temp or tempfile.gettempdir())
    print("pip 临时目录清理")
    print("=" * 60)
    print(f"临时目录: {temp_dir}")
    print(f"识别前缀: {'、'.join(PREFIXES)}")
    print(f"年龄阈值: {args.min_age:.0f} 秒（{args.min_age / 3600:.1f} 小时）")

    # ── 闸门 1：有没有 pip 在跑 ──
    hard, soft = running_pip()
    if hard:
        print(f"\n⚠️  检测到 pip 进程正在运行：{'、'.join(hard[:8])}")
        print("   这些目录很可能正在被写，删除会让那次安装莫名失败。")
        if not args.force:
            print("   已停止。等它跑完再执行，或加 --force 强行继续。")
            return 1
        print("   --force 已指定，继续。")
    if soft:
        print(f"\n  注：另有 {len(soft)} 个 python.exe 在运行"
              f"（{'、'.join(soft[:4])}{' 等' if len(soft) > 4 else ''}）。")
        print("  已查过命令行，它们没有在执行 pip（-m pip / pip install），"
              "因此不阻断。")
        print("  但这次检查是**此刻的快照** —— 期间若有新 pip 启动不会被发现，"
              "所以年龄阈值仍然是必要的第二道防线。")

    # ── 列出候选 ──
    candidates = find_candidates(temp_dir, args.min_age)
    if not candidates:
        print("\n没有找到任何残留目录。很干净。")
        return 0

    stale = [c for c in candidates if c["stale"]]
    fresh = [c for c in candidates if not c["stale"]]

    print(f"\n找到 {len(candidates)} 个候选目录"
          f"（合 {_human(sum(c['size'] for c in candidates))}）：\n")

    if stale:
        print(f"  将被清理（闲置超过 {args.min_age / 60:.0f} 分钟）：")
        for c in stale:
            print(f"    {_human(c['size']):>9}  {c['age'] / 60:>7.1f} 分钟  {c['path'].name}")
    if fresh:
        print(f"\n  保留（太新，可能是正在运行的 pip 建的）：")
        for c in fresh:
            print(f"    {_human(c['size']):>9}  {c['age'] / 60:>7.1f} 分钟  {c['path'].name}")

    total = sum(c["size"] for c in stale)
    print(f"\n合计可释放: {_human(total)}")

    if not stale:
        print("没有超过阈值的目录可清理。")
        return 0

    if not args.yes:
        print("\n这是干跑。确认无误后加 --yes 真删。")
        return 0

    # ── 闸门 2：逐个按完整路径删（不使用通配符）──
    print(f"\n开始清理（逐个目录，共 {len(stale)} 个）…")
    freed = 0
    failed = []
    for c in stale:
        path = c["path"]
        # 双保险：路径必须真的是我们认得的那个目录，且确实在 temp 下。
        # 万一上面的逻辑有 bug，这里也不会删到别处去
        if path.parent.resolve() != temp_dir.resolve():
            failed.append(f"{path} —— 不在临时目录下，跳过")
            continue
        if not any(path.name.startswith(p) for p in PREFIXES):
            failed.append(f"{path} —— 前缀不匹配，跳过")
            continue

        try:
            # 传完整绝对路径，不传 glob
            shutil.rmtree(str(path.resolve()))
            freed += c["size"]
            print(f"  ✓ {_human(c['size']):>9}  {path.name}")
        except Exception as e:
            failed.append(f"{path.name}: {type(e).__name__}: {e}")

    print(f"\n完成，释放 {_human(freed)}")
    if failed:
        print(f"有 {len(failed)} 个没删掉：")
        for f in failed:
            print(f"  ✗ {f}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
