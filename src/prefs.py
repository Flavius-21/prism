"""运行时偏好 —— 网页上勾一下就要**立刻**生效的那种开关

## 为什么要有这个文件

「读一项布尔偏好、写得进去、坏文件**不静默覆盖**、坏文件**只说一次**」
这一套在 `src/modules/hearing.py` 里已经写过一遍（`voice_reply`，2026-09-14）。
Phase 6b 的「头框上要不要跟着显示线索」是**第二遍** ——
而「同一份东西写两遍就会漂移」是这个项目付过最多学费的一条。
所以搬到这儿，两边都走它。

## 为什么落在 `data/` 不落在 `config/`

与 `paths.HEARING_PREFS` 那条说明是同一条分工：配置写**默认值和理由**
（那是这个项目最值钱的东西之一），`data/` 写**用户此刻选了什么**。
`modules.json` 与 `web.enabled` 已经把这条分工立好了。

## 形状：一个文件住一项偏好

`data/hearing.json` / `data/vision.json` 各住一项，各自一个键。
`save()` **只动自己那个键**，文件里别的东西原样带回去 ——
一个偏好文件里将来会住进第二项，整体重写会把邻居抹掉。
"""

import json
from pathlib import Path

#: 哪些文件已经警告过「读不出来」。这些读数是**每 2 秒被网页调一次**的，
#: 刷屏的后果是别的日志谁都看不见了。
_warned = set()


def warn_state_reset(path=None):
    """把「已经警告过」的记忆清掉。测试要用；生产路径下没有理由调它。"""
    if path is None:
        _warned.clear()
    else:
        _warned.discard(str(path))


def load(path, key, default=False):
    """现读一项偏好。

    ★ **每次现读**，不是 `start()` 时缓存 —— 网页勾一下就要立刻生效的那种
      开关不能是缓存键。（反面教材：`HearingModule._cfg`。）

    文件不在（首次运行）或读坏了 → 回落到 `default`，**不抛异常**：
    一个勾选框的读数不值得让整条流水线断掉。
    """
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if key in raw:
            return bool(raw[key])
    except FileNotFoundError:
        pass
    except Exception as e:
        if str(path) not in _warned:
            _warned.add(str(path))
            print(f"  ⚠️  {Path(path).name} 读不出来"
                  f"（{type(e).__name__}: {e}），先用默认值")
    return bool(default)


def save(path, key, value):
    """写一项偏好。返回 `(ok, 说明)`；成功时说明是空串（措辞归调用方）。

    写失败**要让调用方知道**：网页那个勾选框勾完立刻重画，如果没写成功而
    界面显示成功，用户会以为设置生效了，下次开机才发现没生效。

    文件坏了 → **不静默覆盖**。那里面可能是用户手写的东西，
    也可能只是一次崩溃留下的半截文件 —— 两种都不该由这个函数擅自决定。
    """
    path = Path(path)
    data = {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            data = {}
    except FileNotFoundError:
        pass
    except Exception as e:      # 坏文件：不覆盖，让用户来决定
        return False, (f"{path} 读不出来（{type(e).__name__}: {e}），"
                       f"没有覆盖它 —— 先看看里面写了什么")

    data[key] = bool(value)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    except Exception as e:
        return False, f"写 {path} 失败：{type(e).__name__}: {e}"
    return True, ""
