"""把 `src/vision/vocab.py` 的词表烘焙进 YOLO-World 权重

    venv/Scripts/python.exe scripts/bake_world_vocab.py            # 烘焙 + 校验
    venv/Scripts/python.exe scripts/bake_world_vocab.py --verify   # 只校验

## 为什么必须烘焙

`WorldModel.set_classes()` 会 import CLIP 把词编码成 `txt_feats` 张量。而上游
`ultralytics/nn/text_model.py` 顶层那句 `import clip` 一旦失败，它会去装

    git+https://github.com/ultralytics/CLIP.git

—— **这台机器 github 不通**（实测 `Failed to connect to github.com:443 after
21062 ms`）。烘焙把 CLIP 的输出固化成一个张量存进权重，运行时彻底不碰 CLIP。
上游 `set_classes` 的 docstring 原文就写着这件事：

    "Set classes in advance so that model could do offline-inference without clip model."

所以这不是绕路，是上游设计好的用法。

## ★ 两个必须做对、做错又不报错的点

1. **`clip_model` 必须置 None 再存。** `Model.save()` 会 `deepcopy` 整个模型对象
   然后 pickle。留着 `clip_model` 就是**把 338MB 的 CLIP 权重一起写进文件**，
   而且下次加载时反序列化它就又要 `import clip` —— 烘焙等于白做。
   置 None 之后 `needed` 里不再出现 `ultralytics.nn.text_model.CLIP`，
   上游加载器那条按需 import 的分支也就不会触发。

2. **词表喂 CLIP 的必须是英文。** 见 `src/vision/vocab.py` 顶部那段。
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _console  # noqa: F401,E402  (Windows 控制台 UTF-8)

from src.paths import PROJECT_ROOT, WORLD_BASE_WEIGHTS, WORLD_WEIGHTS  # noqa: E402
from src.vision.vocab import VOCAB, en_names  # noqa: E402


def _blocker_code() -> str:
    """子进程里那句"把 clip 挡住"的源码。

    `sys.modules["clip"] = None` 会让随后的 `import clip` 抛
    `ImportError: import of clip halted; None in sys.modules` —— 这正是我们要的：
    **不是"假设它没被用"，而是"它一被用就炸"**。
    """
    return (
        "import sys\n"
        "sys.modules['clip'] = None\n"
        "sys.modules['mobileclip'] = None\n"
    )


def verify() -> bool:
    """在**真的 import 不到 clip** 的干净子进程里加载烘焙产物。

    为什么非要起子进程：本进程刚才烘焙时已经 `import clip` 过了，
    它在 `sys.modules` 里躺着，任何"检查它有没有被用到"的说法在这个进程里
    都证明不了东西。**换一个从来没碰过 CLIP 的进程**才是判据。
    """
    names = en_names()
    probe = (
        _blocker_code()
        + f"""
import sys
# 子进程的 stdout 是管道 → 默认跟着系统区域走（本机 GBK），
# 下面那些中文与符号会抛 UnicodeEncodeError。父进程读的是 utf-8，
# 不切的话既可能崩、又会得到一堆乱码。
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

sys.path.insert(0, r"{PROJECT_ROOT}")

# ── 尺子先量一下自己：确认 clip 真的被挡住了 ──
try:
    import clip
    print("BROKEN: clip 居然还能 import，这个子进程证明不了任何事")
    sys.exit(3)
except ImportError:
    pass

import numpy as np
from ultralytics import YOLOWorld

m = YOLOWorld(r"{WORLD_WEIGHTS}")
w = m.model

print("txt_feats.shape =", tuple(w.txt_feats.shape))
print("nc              =", w.model[-1].nc)
print("names 条数      =", len(w.names))
print("clip_model      =", w.clip_model)

assert tuple(w.txt_feats.shape) == (1, {len(names)}, 512), "txt_feats 形状不对"
assert w.model[-1].nc == {len(names)}, "检测头 nc 与词表长度对不上"
assert list(w.names) == {names!r}, "names 与词表对不上（顺序即索引，必须逐位相同）"
assert w.clip_model is None, "clip_model 没被清掉，CLIP 权重被写进文件了"

# 真跑一遍前向：证明权重与 txt_feats 是**接上的**，不只是"都在"
img = np.zeros((640, 640, 3), dtype=np.uint8)
r = m.predict(img, verbose=False, conf=0.25)
print("前向 OK | 框数 =", len(r[0].boxes))
print("VERIFY_OK")
"""
    )
    p = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    out = (p.stdout or "") + (p.stderr or "")
    for line in out.strip().splitlines():
        if line.strip():
            print("   ", line.strip())
    if p.returncode != 0 or "VERIFY_OK" not in out:
        print(f"\n✗ 校验失败（退出码 {p.returncode}）")
        return False
    print("\n✅ 运行时零 CLIP 依赖，已验证")
    return True


def bake() -> int:
    names = en_names()
    print(f"词表 {len(names)} 条，来自 src/vision/vocab.py")
    for g in ("person", "weapon", "hazard", "object"):
        n = sum(1 for e in VOCAB if e["group"] == g)
        print(f"   {g:<8} {n} 条")

    for p in (WORLD_BASE_WEIGHTS, WORLD_WEIGHTS):
        if p.exists():
            print(f"   已存在：{p.name}（{p.stat().st_size:,} 字节）")

    from ultralytics import YOLOWorld

    print(f"\n加载原料 {WORLD_BASE_WEIGHTS.name} …")
    model = YOLOWorld(str(WORLD_BASE_WEIGHTS))
    print(f"   内置词表 {len(model.model.names)} 条（这一步会 import CLIP 并编码）")

    print("set_classes …")
    model.set_classes(names)
    print(f"   txt_feats = {tuple(model.model.txt_feats.shape)}")

    # ★ 见文件头第 1 条：不清掉它，CLIP 会被一起 pickle 进文件
    model.model.clip_model = None

    print(f"保存 → {WORLD_WEIGHTS.name}")
    model.save(str(WORLD_WEIGHTS))
    print(f"   落盘 {WORLD_WEIGHTS}（{WORLD_WEIGHTS.stat().st_size:,} 字节）")
    return 0


def main() -> int:
    verify_only = "--verify" in sys.argv
    if not verify_only:
        rc = bake()
        if rc:
            return rc
    print("\n── 校验（子进程，clip 被挡住）──")
    return 0 if verify() else 1


if __name__ == "__main__":
    raise SystemExit(main())
