"""行为分析环境审计 —— Phase 0 的验收物

**为什么要有这一个，而不是复用 `check_vision_env.py`：**
那个盯的是人脸那一套（buffalo_s / yolov8n / 摄像头）。本轮新增的五份资产
（姿态、YOLO-World 原料与烘焙产物、CLIP 权重、表情 ONNX）它一个都不认识，
而其中**两份是 C 盘泄漏的高危点**：

  - `ultralytics.utils.WEIGHTS_DIR` 是**相对路径**（见下面第 2 节，实测根因），
    而 `CLIP.__init__` 做的是 `clip.load(..., download_root=str(WEIGHTS_DIR / "clip"))`
    —— 落点跟着**进程工作目录**走，可能写进 C 盘。C 盘只剩约 11GB，这是硬约束。
  - `clip.load()` 不传 `download_root` 时的默认落点是 `~/.cache/clip`，即 C 盘。

两处都不报错、不影响功能，只是几个月后 C 盘满了 —— 所以每一条都必须是
机器判断的通过/失败，不能是打印出来让人看。

**与 `check_vision_env.py` 的分工：** 基线文件与「C 盘禁写目录」清单**只有一份**，
在那边。这里 `import` 它，不抄第二份 —— 抄了就会漂移，而漂移之后两边看起来都对。
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import ast
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.paths import (  # noqa: E402
    EMOTION_ONNX,
    MODELS_DIR,
    POSE_WEIGHTS,
    PROJECT_ROOT,
    SCRIPTS_DIR,
    WORLD_BASE_WEIGHTS,
    WORLD_WEIGHTS,
    _divert_caches,
)

sys.path.insert(0, str(SCRIPTS_DIR))

# 基线与禁写目录清单**刻意复用** check_vision_env 的那一份，理由见文件头
from check_vision_env import (  # noqa: E402
    BASELINE_FILE,
    FORBIDDEN_C_DIRS,
    _baseline_time,
    _newest_mtime,
)

_results = []

#: 本轮新增的 C 盘禁写点。与 FORBIDDEN_C_DIRS 合并使用。
#:
#: `~/.cache/clip` 是 `clip.load()` 不传 `download_root` 时的默认落点。
#: 它现在**不存在**是因为我们每次都显式传了 D 盘的路径 —— 也就是说，
#: 这一条断言守的是"以后有人忘了传"。
EXTRA_FORBIDDEN = [
    (
        Path.home() / ".cache" / "clip",
        "clip.load() 不传 download_root 时的默认落点。"
        "ultralytics 传的是 WEIGHTS_DIR/'clip'（见第 2 节），要靠那个钉在 D 盘",
    ),
]

#: 五个资产的完整性锚点：(路径, 字节数, sha256, 钉不钉 sha256, 这个值是哪来的)
#:
#: ★★ **关于这些 sha256 的诚实说明，不许含糊：**
#:
#:   · `emotion-ferplus-8.onnx` 的值是**上游独立核到的**（下载前就已知），
#:     它就是"这份文件对不对"的判据。
#:   · 其余四份是**本机实测记录**，不是上游公布的权威值 —— 它们只能当
#:     **防损坏 / 防截断**的完整性锚点，**不能**用来判断"是不是官方原版"。
#:     写进注释里，是因为一个被当成权威的本地观测值会用错。
#:
#:   · `WORLD_WEIGHTS`（烘焙产物）**故意不钉 sha256**：`Model.save()` 写进去的
#:     `updates` 里含 `date` 时间戳，每烘焙一次字节就变一次，sha256 每次都不同。
#:     钉它等于**禁止合法重烘焙** —— 而重烘焙正是改词表之后的正常操作。
#:     它的内容判据在别处，而且更强：`bake_world_vocab.py --verify` 直接验
#:     `txt_feats` 形状 / `nc` / `names` 逐位相同 / `clip_model is None` / 前向能跑。
#:     字节数仍然钉（同尺寸的重复保存长度不变），用来抓截断。
ASSETS = [
    (POSE_WEIGHTS, 6_832_633,
     "c6fa93dd1ee4a2c18c900a45c1d864a1c6f7aba75d84f91648a30b7fb641d212", True,
     "本机实测（防损坏，非上游权威值）"),
    (WORLD_BASE_WEIGHTS, 25_920_600,
     "7c951d3baac2de906e3deda859b2ff965350fbfa14f51b81ea52f0e3d98519c8", True,
     "本机实测（防损坏，非上游权威值）"),
    (WORLD_WEIGHTS, 25_832_337,
     "fa4e33212fbb8d4554597520094f5bceb56a615a19ae758fdb1fc37180c8486a", False,
     "本机实测；每次重烘焙都会变，只有语义判据算数（见上）"),
    (EMOTION_ONNX, 35_040_571,
     "a2a2ba6a335a3b29c21acb6272f962bd3d47f84952aaffa03b60986e04efa61c", True,
     "★ 上游独立核到的值（下载前就已知）"),
]


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def note(text):
    print(f"      {text}")


def section(title):
    print(f"\n{'─' * 56}\n{title}\n{'─' * 56}")


def _sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _on_d(path):
    """这个路径在不在 D 盘。Windows 盘符不区分大小写。"""
    return str(Path(path).resolve()).upper().startswith("D:")


def test_packages():
    section("1. 依赖")

    # clip —— YOLO-World 的 set_classes 要用它把词表编码成 txt_feats
    try:
        import clip  # noqa: F401
        check("import clip 可行", True)
    except Exception as e:
        check("import clip 可行", False,
              f"{e}\n      github 不通，要走清华 TUNA 的 clip-anytorch")
        return

    # ★ setuptools 必须 < 81 —— clip-anytorch 2.6.0 的 clip/clip.py:6 是
    #   `from pkg_resources import packaging`，而 setuptools 81+ 删掉了
    #   pkg_resources。装 81+ 的后果是 `import clip` 直接 ModuleNotFoundError，
    #   而报错信息里**一个字都不会提到 setuptools 版本**。
    try:
        import setuptools
        major = int(setuptools.__version__.split(".")[0])
        check(f"setuptools < 81（实测 {setuptools.__version__}）", major < 81,
              "81+ 删了 pkg_resources，clip-anytorch 会 import 失败")
    except Exception as e:
        check("能读到 setuptools 版本", False, str(e))

    try:
        import onnxruntime as ort
        provs = ort.get_available_providers()
        note(f"onnxruntime providers: {provs}")
        check("装了 CPU 执行后端", "CPUExecutionProvider" in provs)
        # 显存要全留给 Ollama 的 LLM，GPU 版 onnxruntime 会抢
        if "CUDAExecutionProvider" in provs:
            note("⚠️  检测到 CUDAExecutionProvider：装的是 GPU 版，"
                 "本项目要求 CPU 推理，显存全留给 LLM")
            _results.append(False)
    except Exception as e:
        check("onnxruntime 可用", False, str(e))

    try:
        import torch
        check("torch 是 CPU 版（cuda 不可用）", not torch.cuda.is_available(),
              "有 CUDA 说明装成了 GPU 版，与「显存全留给 LLM」冲突")
        from ultralytics import YOLOWorld  # noqa: F401
        import ultralytics
        note(f"ultralytics {ultralytics.__version__}")
        check("YOLOWorld 可导入", True)
    except Exception as e:
        check("ultralytics.YOLOWorld 可导入", False, str(e))


def test_weights_dir():
    """★ 地雷 2：`WEIGHTS_DIR` 是相对路径，而它决定 CLIP 权重往哪写。

    实测根因（不是猜的）：`ultralytics/utils/__init__.py` 里
    `root = GIT.root or Path()` —— 而**本项目不是 git 仓库**，于是
    `root = Path('.')`，默认的 `"weights"` 就没有被 `resolve()` 成绝对路径
    （`datasets_dir` 之所以是绝对的，正是因为它走了 `root.resolve()`）。
    后果是落点跟着进程工作目录走：从 `D:\\claudecode` 启动就写 D 盘，
    从别处启动就写别处。

    ⇒ 修法是把它显式写进 `settings.json`（D 盘那份），这一节守的就是它。
    """
    section("2. ultralytics 的权重落点（CLIP 权重跟着它走）")

    try:
        from ultralytics.utils import SETTINGS, SETTINGS_FILE, WEIGHTS_DIR
    except Exception as e:
        check("能读到 ultralytics 的设置", False, str(e))
        return

    note(f"SETTINGS_FILE = {SETTINGS_FILE}")
    note(f"weights_dir   = {SETTINGS.get('weights_dir')!r}")
    note(f"WEIGHTS_DIR   = {WEIGHTS_DIR}")
    note(f"datasets_dir  = {SETTINGS.get('datasets_dir')!r}")

    check("SETTINGS_FILE 在 D 盘", _on_d(SETTINGS_FILE),
          "落 C 盘的话每次改设置都要写 C 盘")
    check("weights_dir 是绝对路径", Path(str(SETTINGS.get("weights_dir"))).is_absolute(),
          "相对路径跟着进程工作目录走 —— CLIP 权重会落到启动时所在的那个目录")
    check("weights_dir 指向 D 盘", _on_d(SETTINGS.get("weights_dir", "")),
          "CLIP 权重 338MB，落 C 盘是硬约束问题")
    check("WEIGHTS_DIR 解析后是绝对路径且指向 D 盘",
          Path(WEIGHTS_DIR).is_absolute() and _on_d(WEIGHTS_DIR))

    # CLIP 权重的实际落点是 WEIGHTS_DIR/"clip"（见 nn/text_model.py 的 CLIP.__init__）
    clip_dir = Path(WEIGHTS_DIR) / "clip"
    check(f"CLIP 权重目录在 D 盘: {clip_dir}", _on_d(clip_dir))


def test_assets():
    section("3. 五份资产：字节数 + sha256")

    for path, size, digest, pin, origin in ASSETS:
        if not check(f"{path.name} 存在", path.is_file(), f"期望在 {path}"):
            continue
        actual = path.stat().st_size
        check(f"{path.name} 字节数 == {size:,}", actual == size,
              f"实际 {actual:,}（差 {actual - size:+,}）—— 像是截断或下到一半")
        got = _sha256(path)
        if pin:
            check(f"{path.name} sha256 相符（{origin}）", got == digest,
                  f"实际 {got}\n      期望 {digest}")
        else:
            note(f"{path.name} sha256 = {got}")
            note("      ↑ 未钉：重烘焙会改这个值，只有 --verify 的语义判据算数")

    # 词表是烘焙的输入，它变了烘焙产物就过期了 —— 在这里量一下条数
    try:
        from src.vision.vocab import VOCAB, en_names
        names = en_names()
        note(f"词表 {len(names)} 条（person/weapon/hazard/object 四组）")
        check("词表非空", len(names) > 0)
        # ★ 见 vocab.py 顶部：喂 CLIP 的必须是英文。喂中文不报错，
        #   会安静地把每个汉字切成一堆字节级 token。
        bad = [n for n in names if any(ord(c) > 127 for c in n)]
        check("词表里没有非 ASCII 字符", not bad,
              f"这些不是英文，喂 CLIP 会静默失真：{bad}")
    except Exception as e:
        check("能读到 src.vision.vocab", False, str(e))


def test_baked_model():
    """★ 本阶段最要紧的一条：**运行时真的不碰 CLIP**。

    为什么必须起子进程：本进程刚刚（第 1 节）已经 `import clip` 过了，
    它在 `sys.modules` 里躺着，任何"检查它有没有被用到"的说法在这个进程里
    都证明不了东西。换一个把 clip 挡死的进程才是判据。
    """
    section("4. 烘焙产物的语义（子进程，clip 被挡住）")

    p = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "bake_world_vocab.py"), "--verify"],
        cwd=str(PROJECT_ROOT),
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    out = (p.stdout or "") + (p.stderr or "")
    for line in out.strip().splitlines():
        if line.strip():
            print("   ", line.strip())
    check("bake_world_vocab.py --verify 通过（退出码 0 且打出 VERIFY_OK）",
          p.returncode == 0 and "VERIFY_OK" in out,
          "烘焙产物接不上、或 clip_model 没清干净（那会把 338MB CLIP 一起写进文件）")


def test_emotion_model():
    section("5. 表情 ONNX（低置信度辅助，见 paths.EMOTION_ONNX 的注释）")

    if not check("emotion ONNX 存在", EMOTION_ONNX.is_file()):
        return
    try:
        import numpy as np
        import onnxruntime as ort

        sess = ort.InferenceSession(str(EMOTION_ONNX),
                                    providers=["CPUExecutionProvider"])
        inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
        note(f"输入 {inp.name} {inp.shape} {inp.type}")
        note(f"输出 {out.name} {out.shape}")

        ishape = list(inp.shape)
        check("输入是 1x1x64x64 灰度", len(ishape) == 4 and ishape[1:] == [1, 64, 64],
              f"实际 {ishape}")

        oshape = list(out.shape)
        check("输出是 8 类（FER+ 的 8 种表情）",
              len(oshape) == 2 and oshape[1] == 8, f"实际 {oshape}")

        # 真跑一遍：证明权重与图是接上的，不只是"名字和形状都在"
        y = sess.run(None, {inp.name: np.zeros((1, 1, 64, 64), dtype=np.float32)})[0]
        note(f"零输入前向 → {np.array2string(y[0], precision=3)}")
        check("前向能跑通且输出 8 个有限值",
              y.shape == (1, 8) and bool(np.all(np.isfinite(y))))
        # 刻意**不**断言"输出是和为 1 的概率"：没有它的导出文档，
        # 猜一个判据会在真需要它的时候误导人。数值打出来给人看就够了。
    except Exception as e:
        check("onnxruntime 能加载并跑通表情模型", False, str(e))


def test_clip_offline():
    """CLIP 权重只在**重新烘焙**时才需要（烘焙已把它的输出固化进权重）。

    仍然要验：改词表之后要能重烘焙，而本机 github 不通、只认本地这一份。
    能加载成功本身就证明是本地那份 —— 下载那条路在这台机器上走不通。
    """
    section("6. CLIP 权重能离线加载（只在重烘焙时用）")

    from ultralytics.utils import WEIGHTS_DIR
    ckpt = Path(WEIGHTS_DIR) / "clip" / "ViT-B-32.pt"

    if not check(f"本地 CLIP 权重存在: {ckpt}", ckpt.is_file(),
                 "见 weights_dir 那一节 —— 它决定 clip.load 往哪找"):
        return
    note(f"{ckpt.stat().st_size:,} 字节")

    try:
        import clip
        model, _ = clip.load("ViT-B/32", device="cpu", download_root=str(ckpt.parent))
        tok = clip.tokenize(["knife", "person"])
        note(f"tokenize 形状 {tuple(tok.shape)}（应为 (2, 77)）")
        check("clip.load 从本地那份加载成功并可 tokenize",
              tuple(tok.shape) == (2, 77) and model is not None)
    except Exception as e:
        check("clip.load 离线加载成功", False, str(e))


def _find_image_writes(tree):
    """从 AST 里找出所有"把图写进文件"的调用。

    ★ **不能用文本子串扫**：本项目吃过这个亏（`check_audio_env.py` 第一版
      用子串匹配，结果匹配到了**我自己注释里的那句话**，于是"没有第二份实现"
      那条断言恒真）。AST 只认真的调用表达式，注释和字符串碰不到。

    只禁**落盘**的：`imencode` 不在列 —— 它编码到内存 buffer，
    正是"不落盘"那条路该用的写法。
    """
    bad = {"imwrite", "imsave", "save_image", "write_image", "write_png"}
    hits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else (
            f.id if isinstance(f, ast.Name) else None)
        if name in bad:
            hits.append(f"{name}() 第 {getattr(node, 'lineno', '?')} 行")
    return hits


def test_no_image_writes():
    """★ 计划点名的那条硬约束：本轮新增图片推理，确认没有任何一帧裁图落盘。

    与人脸那套的「不录像、不回放、不留历史视频」是同一条约束的延伸 ——
    以前只处理人脸框，裁下来的脸没有价值；现在要裁出整块区域喂姿态和表情，
    "顺手存一张看看"变成了一件顺手就能做的事，所以要有一条机器判据挡着。
    """
    section("7. 隐私：src/vision/ 不许把任何一帧图片写进文件")

    files = sorted((PROJECT_ROOT / "src" / "vision").rglob("*.py"))
    # ★ 「某处不存在 X」的断言必须配一条「尺子不是空的」——
    #   扫描范围为空时它是恒真的。见 test_no_image_writes 的下半段探针。
    check(f"扫到了 {len(files)} 个文件（尺子不是空的）", len(files) >= 3,
          "src/vision/ 下文件太少，这条断言证明不了什么")

    found = []
    for f in files:
        try:
            tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        except SyntaxError as e:
            check(f"{f.name} 能解析", False, str(e))
            continue
        for h in _find_image_writes(tree):
            found.append(f"{f.relative_to(PROJECT_ROOT)}: {h}")
    check("没有任何一处把图片写进文件", not found, "\n      ".join(found))

    # 探针：证明上面那个扫描器**抓得到东西**。两条不同写法各一条。
    probe = ast.parse("import cv2\ncv2.imwrite('a.jpg', img)\n")
    check("探针：扫描器抓得到 cv2.imwrite", len(_find_image_writes(probe)) == 1)
    probe2 = ast.parse("from x import save_image\nsave_image(t, 'b.png')\n")
    check("探针：扫描器抓得到裸函数名写法", len(_find_image_writes(probe2)) == 1)


def test_c_drive_leaks():
    section("8. C 盘泄漏点审计（本项不过就是系统级问题）")

    base_time = _baseline_time()
    if base_time:
        note(f"基线记录于 {base_time:%Y-%m-%d %H:%M}；晚于它的才是本次写入\n")
    else:
        note("没有基线时间，只做存在性检查\n")

    for path, why in list(FORBIDDEN_C_DIRS) + EXTRA_FORBIDDEN:
        if not path.exists():
            check(f"{path.name} 不存在", True)
            continue
        newest = _newest_mtime(path)
        if base_time and newest and newest > base_time:
            check(f"{path.name} 不存在", False,
                  f"{path}\n      目录里有基线之后的写入（{newest:%Y-%m-%d %H:%M}）。"
                  f"成因：{why}")
        else:
            note(f"⚠️  {path.name} 存在但是基线之前的（{newest:%Y-%m-%d %H:%M}），"
                 f"不是本次写入。成因：{why}")

    check("MODELS_DIR 在 D 盘", _on_d(MODELS_DIR), str(MODELS_DIR))


def test_disk_space():
    section("9. C 盘空间审计")

    free_c = shutil.disk_usage("C:/").free
    free_d = shutil.disk_usage("D:/").free
    # ★ 两个**绝对字节数**都打出来。只打"看起来没变大"是不够的 ——
    #   计划里那条验收原文就是「C 盘可用字节数与开工前一致」，要能量得出来。
    note(f"C 盘可用 {free_c:,} 字节（{free_c / 2**30:.2f}GB）")
    note(f"D 盘可用 {free_d:,} 字节（{free_d / 2**30:.2f}GB）")

    check("C 盘可用空间 > 5GB", free_c > 5 * 2**30, "已经非常紧张，需要清理")

    if BASELINE_FILE.is_file():
        data = json.loads(BASELINE_FILE.read_text(encoding="utf-8"))
        # ★ 读的是 behavior_stage，**不是**顶层那个 free_bytes。
        #   顶层那一组属于视觉阶段（它的 recorded_at 还被 check_vision_env.py
        #   当「哪些文件算本次写入」的闸门用），拿它比等于用错的参照物 ——
        #   见基线文件的 _readme 与本节的 note。
        stage = data.get("behavior_stage")
        if stage is None:
            # 悄悄跳过就成了「空扫描恒真」那类假绿，所以说出来：没测，不是通过。
            note(f"⚠️ 基线里没有 behavior_stage —— 这一次**没有检查**磁盘增长"
                 f"（不是通过，是没测）。补一段即可，见 {BASELINE_FILE} 的 _readme")
        else:
            baseline = stage["free_bytes"]
            dropped = baseline - free_c
            note(f"基线（{stage.get('measured_before', '?')}，"
                 f"{stage.get('recorded_at', '?')}）: {baseline:,} 字节")
            note(f"本期变化: {'减少' if dropped > 0 else '增加'} {abs(dropped):,} 字节"
                 f"（{abs(dropped) / 2**20:.1f}MB）")
            check("C 盘可用空间较基线下降 < 50MB", dropped < 50 * 2**20,
                  f"下降了 {dropped / 2**20:.0f}MB。重点看 %TEMP%、pip 的临时目录、"
                  f"以及上两节里那些不该出现的目录")
            if data.get("free_bytes"):
                note(f"（视觉阶段的旧基线 {data['free_bytes']:,} 字节**未被采用**："
                     f"它的参照区间是视觉阶段之前，之后又有四轮以上合法安装）")
    else:
        # 基线文件的主人只有一个：check_vision_env.py。这里**不新建** ——
        # 两处都能建的话，谁先跑谁说了算，基线就变得不可解释了。
        note(f"未找到基线文件 {BASELINE_FILE} —— 先跑一次 check_vision_env.py")


def main():
    print("行为分析环境审计（Phase 0）")
    print("=" * 56)
    print(f"模型根目录: {MODELS_DIR}")

    _divert_caches()   # 与运行时同一条导流逻辑，这里也走一遍

    test_packages()
    test_weights_dir()
    test_assets()
    test_baked_model()
    test_emotion_model()
    test_clip_offline()
    test_no_image_writes()
    test_c_drive_leaks()
    test_disk_space()

    passed = sum(_results)
    total = len(_results)
    print("\n" + "=" * 56)
    if passed == total:
        print(f"✅ 全部通过：{passed}/{total}")
        return 0
    print(f"❌ 失败 {total - passed} 项：通过 {passed}/{total}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
