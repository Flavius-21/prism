"""视觉环境审计 —— 装完依赖后跑一次

**为什么要写成自动断言而不是打印出来让人看：**
C 盘只剩约 10GB，被悄悄填满是**系统级**故障，不是「某个功能不好用」。
而 C 盘泄漏恰恰是最不容易被人发现的那类问题 —— 它不报错、不影响功能，
只是几个月后某天 C 盘满了。所以每条都得是机器判断的通过/失败。

重点审计**已知的 C 盘泄漏点**，尤其是那些跟视觉功能没有直接关系、
只躺在依赖树里的：
  - ultralytics 依赖 matplotlib，而 matplotlib 一被 import
    就往 %USERPROFILE%\\.matplotlib 写字体缓存。这条最容易漏。
  - insightface 2.0 的 FaceAnalysis(root=) 是**普通默认参数**，
    不读 INSIGHTFACE_HOME 环境变量，不显式传就落到 C 盘。
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.paths import (  # noqa: E402
    INSIGHTFACE_ROOT,
    MODELS_DIR,
    YOLO_WEIGHTS,
    _divert_caches,
)

_results = []

#: 安装前测得的 C 盘可用空间基线（GB）。用于断言安装没有吃掉 C 盘。
#: 精度受当初测量只有两位小数限制，约 ±5MB —— 阈值是 50MB，有十倍余量。
BASELINE_FILE = MODELS_DIR / "c-drive-baseline.json"

#: C 盘上不该出现的目录。每一条都是**实测确认过**的泄漏点，不是猜的。
#:
#: 判定分两种情况，必须区分开，否则会把早就存在的东西误报成这次的锅：
#:   · 目录里存在**基线时间之后**修改的文件 → 真泄漏，判失败
#:   · 只有基线之前的旧文件           → 预先存在，只警告并给出清理建议
FORBIDDEN_C_DIRS = [
    (
        Path.home() / ".insightface",
        "insightface 的 FaceAnalysis(root=) 是普通默认参数，"
        "**不读 INSIGHTFACE_HOME 环境变量**，不显式传 root= 就落这里",
    ),
    (
        Path.home() / ".matplotlib",
        "matplotlib 一被 import 就写字体缓存。它是 ultralytics 的间接依赖，"
        "跟视觉功能没直接关系，最容易被漏掉",
    ),
    (
        Path.home() / "AppData" / "Roaming" / "Ultralytics",
        "ultralytics 的 settings.json。**只有在 ultralytics 早于 src.paths "
        "被 import 时才会落到这** —— 所以入口文件必须先 import src.paths",
    ),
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


# ══════════════════════════════════════════════════════════

def test_packages():
    section("1. 依赖包是否齐备")

    found, missing = {}, []
    for mod, label in [
        ("cv2", "opencv-python"),
        ("numpy", "numpy"),
        ("onnxruntime", "onnxruntime"),
        ("insightface", "insightface"),
        ("ultralytics", "ultralytics"),
        ("fastapi", "fastapi"),
        ("uvicorn", "uvicorn"),
    ]:
        try:
            m = __import__(mod)
            found[mod] = getattr(m, "__version__", "?")
        except Exception as e:
            missing.append(f"{label} ({type(e).__name__}: {e})")

    check(f"7 个依赖全部可导入", not missing, "缺失: " + "；".join(missing))
    for mod, ver in found.items():
        note(f"{mod:16} {ver}")

    # onnxruntime 不能是 GPU 版 —— GPU 版会拉几 GB CUDA 运行时，
    # 且默认抢显存，与「显存全留给 LLM」直接冲突
    try:
        import onnxruntime as ort
        provs = ort.get_available_providers()
        note(f"onnxruntime providers: {provs}")
        check("装了有 CPU 执行后端", "CPUExecutionProvider" in provs)
        if "CUDAExecutionProvider" in provs:
            note("⚠️  检测到 CUDAExecutionProvider：说明装的是 GPU 版。"
                 "本项目要求 CPU 跑人脸，显存全留给 LLM。"
                 "建议换成 onnxruntime（非 -gpu）")
            _results.append(False)
    except Exception as e:
        check("onnxruntime 可用", False, str(e))


def test_models():
    section("2. 模型文件是否在 D 盘就位")

    buffalo_dir = INSIGHTFACE_ROOT / "models" / "buffalo_s"
    onnx_files = sorted(buffalo_dir.glob("*.onnx")) if buffalo_dir.is_dir() else []

    check(f"buffalo_s 目录存在: {buffalo_dir}", buffalo_dir.is_dir())
    check(f"buffalo_s 下有 onnx 模型文件（找到 {len(onnx_files)} 个）",
          len(onnx_files) >= 2,
          "至少要有检测模型和识别模型两个；缺了说明解压位置不对")
    for f in onnx_files:
        note(f"{f.name}  {f.stat().st_size / 2**20:.1f}MB")

    check(f"yolov8n.pt 存在: {YOLO_WEIGHTS}", YOLO_WEIGHTS.is_file(),
          "ultralytics 只给文件名的话会先去当前目录找、找不到就联网下载，两个落点都不可控")
    if YOLO_WEIGHTS.is_file():
        note(f"yolov8n.pt  {YOLO_WEIGHTS.stat().st_size / 2**20:.1f}MB")


def _baseline_time():
    """读基线时间。用来区分「这次新写进去的」和「本来就在的」"""
    if not BASELINE_FILE.is_file():
        return None
    try:
        data = json.loads(BASELINE_FILE.read_text(encoding="utf-8"))
        return datetime.fromisoformat(data["recorded_at"])
    except Exception:
        return None


def _newest_mtime(path):
    """目录自身及其中所有内容的最近修改时间

    **目录自身必须算进来。** 早先只扫文件，于是空目录返回 None，
    被判成「预先存在」而漏掉 —— 而空目录恰恰是最典型的泄漏形态：
    刚被创建、还没来得及写东西。实测就漏了一个（C 盘
    AppData/Roaming/Ultralytics 是今天新建的空目录，审计却报「不是本次写入」）。

    泄漏的判据本来就该是「这个目录是什么时候出现的」，不是
    「里面的文件是什么时候写的」。
    """
    newest = None
    try:
        newest = datetime.fromtimestamp(path.stat().st_mtime)
    except OSError:
        pass

    for f in path.rglob("*"):
        try:
            t = datetime.fromtimestamp(f.stat().st_mtime)
            if newest is None or t > newest:
                newest = t
        except OSError:
            continue
    return newest


def test_c_drive_leaks():
    section("3. C 盘泄漏点审计（本项不过就是系统级问题）")

    base_time = _baseline_time()
    if base_time:
        note(f"基线记录于 {base_time:%Y-%m-%d %H:%M}；晚于它的文件才算本次写入\n")
    else:
        note("没有基线时间，只做存在性检查\n")

    for path, why in FORBIDDEN_C_DIRS:
        if not path.exists():
            check(f"{path.name} 不存在", True)
            continue

        size = 0
        try:
            size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        except OSError:
            pass

        newest = _newest_mtime(path)
        is_new = bool(base_time and newest and newest > base_time)

        if is_new:
            check(
                f"{path.name} 没有本次新写入",
                False,
                f"最新文件时间 {newest:%Y-%m-%d %H:%M} 晚于基线 —— 这是本次造成的泄漏。\n"
                f"      成因：{why}\n"
                f"      占用 {size / 2**20:.1f}MB",
            )
        else:
            # 预先就存在，不是本次的锅，但仍然是该清的东西
            when = f"{newest:%Y-%m-%d}" if newest else "未知"
            print(f"  ⚠ {path.name} 已存在（{size / 2**20:.1f}MB，最新文件 {when}）")
            note("不是本次写入的，但同样不该留在 C 盘，建议手动删除")
            note(f"成因：{why}")

    # 这条是主动验证而非被动查看：真的 import 一次 matplotlib，
    # 看它有没有往 C 盘写。matplotlib 是 ultralytics 的间接依赖，
    # 跟视觉功能没直接关系，最容易被忽略。
    print("\n  主动验证：import matplotlib 后 C 盘是否被写入…")
    mpl_dir = Path.home() / ".matplotlib"
    existed_before = mpl_dir.exists()
    try:
        import matplotlib
        matplotlib.use("Agg")               # 不弹窗
        import matplotlib.pyplot as plt     # noqa: F401
        note(f"matplotlib {matplotlib.__version__} 已导入")
        note(f"MPLCONFIGDIR = {__import__('os').environ.get('MPLCONFIGDIR', '(未设)')}")
    except Exception as e:
        note(f"matplotlib 导入失败（不影响视觉主体功能）: {type(e).__name__}: {e}")

    if not existed_before:
        check("import matplotlib 之后 C 盘仍未出现 .matplotlib",
              not mpl_dir.exists(),
              f"{mpl_dir} 被创建了 —— MPLCONFIGDIR 没生效，"
              f"确认 src/paths.py 的 _divert_caches() 在任何 matplotlib 导入之前执行")

    # 环境变量是否都指向 D 盘
    print()
    import os
    for var in ("MPLCONFIGDIR", "YOLO_CONFIG_DIR", "TORCH_HOME", "HF_HOME", "PIP_CACHE_DIR"):
        val = os.environ.get(var)
        ok = bool(val) and not val.upper().startswith("C:")
        check(f"{var} 指向 D 盘", ok, f"当前值 = {val!r}")


def test_camera():
    section("4. 摄像头")

    try:
        import cv2
    except ImportError:
        check("cv2 可用", False, "未安装")
        return

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    opened = cap.isOpened()
    if opened:
        ret, frame = cap.read()
        if ret and frame is not None:
            h, w = frame.shape[:2]
            note(f"读到一帧 {w}x{h}")
        else:
            note("打开了但读不到帧")
            opened = False
        # 顺便看支不支持 720p
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        rw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        rh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        note(f"请求 1280x720，摄像头回报 {rw}x{rh}"
             + ("（不支持，采集会回落到 640x480）" if rw < 1280 else ""))
    cap.release()

    check("cv2.VideoCapture(0, CAP_DSHOW) 能打开并出帧", opened)


def test_disk_space():
    section("5. C 盘空间审计")

    free_c = shutil.disk_usage("C:/").free
    free_d = shutil.disk_usage("D:/").free
    note(f"C 盘可用 {free_c / 2**30:.2f}GB")
    note(f"D 盘可用 {free_d / 2**30:.2f}GB")

    check("C 盘可用空间 > 5GB", free_c > 5 * 2**30,
          "已经非常紧张，需要清理")

    if BASELINE_FILE.is_file():
        data = json.loads(BASELINE_FILE.read_text(encoding="utf-8"))
        baseline = data["free_bytes"]
        dropped = baseline - free_c
        note(f"基线（{data.get('note', '安装前')}）: {baseline / 2**30:.2f}GB")
        note(f"本次变化: {'减少' if dropped > 0 else '增加'} {abs(dropped) / 2**20:.0f}MB")
        check("C 盘可用空间较基线下降 < 50MB", dropped < 50 * 2**20,
              f"下降了 {dropped / 2**20:.0f}MB。检查是不是有缓存落到了 C 盘"
              f"（重点看 %TEMP%、pip 的临时目录）")
    else:
        note(f"未找到基线文件，本次记录为基线: {BASELINE_FILE}")
        BASELINE_FILE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE_FILE.write_text(
            json.dumps({"free_bytes": free_c, "note": "首次运行建立"}, indent=2),
            encoding="utf-8",
        )


def main():
    print("视觉环境审计")
    print("=" * 56)
    print(f"模型根目录: {MODELS_DIR}")

    _divert_caches()   # 与运行时同一条导流逻辑，这里也走一遍

    test_packages()
    test_models()
    test_c_drive_leaks()
    test_camera()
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
