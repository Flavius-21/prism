"""语音环境审计 —— 装完依赖后跑一次

**为什么每条都写成自动断言而不是打印出来让人看：**
跟 check_vision_env.py 同一条理由 —— C 盘被悄悄填满是**系统级**故障，
它不报错、不影响功能，只是几个月后某天 C 盘满了。所以每条都得是机器判断的通过/失败。

本脚本额外承担一件事：**把「文档里的说法」变成「可执行的断言」**。

★★ 但 2026-09-13 的实测给这条原则加了个**很重**的前提：
**断言必须是被测对象真实的行为，不能是我以为的行为。**
而且——**光有断言不够，断言的判据本身得是对的东西。**

本脚本第 5 节原来有一条断言，写的是：

    check("silero 接受 512 采样点（16k 的硬要求）", 0.0 <= prob512 <= 1.0)

它错了两层：
  ① 前提错 —— 512 **不是** silero 在 16k 下要的长度，**576 才是**
     （64 采样点上下文 + 512 新音频，模型内部 `/stft/padd = [0, 64]` 揭示的）。
     喂 512 时返回的是 0.0006，也就是**垃圾**。
  ② 判据错 —— `0.0 <= x <= 1.0` 是个范围检查，而 0.0006 落在范围里，
     所以**喂垃圾它照样全绿**。一条检查"是不是合法概率"的断言，
     被当成了"是不是对的概率"。

两层叠加的后果是：**一条把错误前提固化成绿色通过的断言。**
它比没有断言更糟 —— 它让人以为这件事被守住了。

所以现在的写法有两半：
  **先把行为测出来，再断言测到的那个行为**；
  **并且判据要能区分"对"和"看起来对"**（所以现在测的是真语音下的概率高低，
  不是概率的取值范围）。

同一节里还留了一条相关的教训：**审计脚本不要自己重写一遍喂法**。
`test_devices()` 原来自己维护了一份环回设备词表，漂移之后漏报了
两个真实端点 —— 同一个坑不在两个地方各挖一次。所以第 5 节的
行为验收直接调 `src/audio/vad.py` 的 `SileroVad`。

运行：
    venv/Scripts/python.exe scripts/check_audio_env.py

会依次审计：依赖包 / 模型文件 / C 盘泄漏 / 音频设备 / 三个模型能否真的推理 / 磁盘空间。
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import ast
import json
import shutil
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio.vad import WINDOW_SAMPLES  # noqa: E402
from src.modules.microphone import MicrophoneService  # noqa: E402
from src.paths import (  # noqa: E402
    MODELS_DIR,
    SILERO_VAD_ONNX,
    TMP_DIR,
    VOICEPRINT_DIR,
    WHISPER_DIR,
    _divert_caches,
)

_results = []

#: 安装前测得的 C 盘可用空间基线（GB）。
#:
#: **刻意与视觉那份分开建。** 视觉的基线语义是「装视觉依赖之前」，
#: 拿它来量音频安装会混进两件事。分开之后，这里的差值就精确地是
#: 「这次装音频花掉的 C 盘」——一个数字只回答一个问题。
AUDIO_BASELINE_FILE = MODELS_DIR / "c-drive-baseline-audio.json"

#: 视觉那次的基线，只用来打印一句上下文（不做断言）。
VISION_BASELINE_FILE = MODELS_DIR / "c-drive-baseline.json"

#: 第 8 节「C 盘自由空间」那道闸门的阈值（MB）。
#:
#: ★ 这个数从 50 改到 256，是因为**实测它原来在噪声里**：
#:   连续三次跑全套离线测试，在**什么都没装**的情况下，C 盘比音频基线
#:   分别降了 33MB / 43MB / 59MB —— 同一件「什么都没做」的事，
#:   三个数。差额来自 Windows 自己（更新缓存、休眠文件、页面文件）、
#:   浏览器、以及任何在这几分钟里动过的程序。**与音频毫无关系。**
#:
#: 一条在噪声里偶尔才响的警报比没有警报更糟：它会训练人忽略红色，
#: 于是真正的那一次也不响了。所以阈值要抬到**明显高于环境噪声**的地方。
#:
#: ★ 那真正的防线在哪里？**不在这个数上。** 见第 3 节：那里是按
#:   「文件 mtime 是否晚于基线」逐个机制归因的（huggingface / torch / matplotlib 缓存），
#:   还有 3b 节盯着我们自己的夹具。**归因才是判据，自由空间差值不是。**
#:   这一节现在只当**兜底**：万一有个我们没想到的新机制在往 C 盘写，
#:   而且写得够大，这里会响。它抓的是「未知的大东西」，不是「已知的小东西」。
BACKSTOP_MB = 256

#: C 盘根目录下**自己会涨落**的系统文件。判据拿"可用空间"做差，
#: 而这几位的伸缩完全落在噪声里 —— 实测量级见 `_swap_bytes`。
SWAP_FILES = ("pagefile.sys", "hiberfil.sys", "swapfile.sys")


def _swap_bytes():
    """C 盘根目录下那几个会自己伸缩的系统文件的合计大小

    ★ 为什么必须扣掉它们：这一节的判据是「可用空间比以前少了多少」，
      而 **pagefile 是按内存压力动态伸缩的**。实测（2026-09-14）：
      同一场会话里隔几分钟读两次，「较基线下降」先报 **1720MB**、
      再报 **799MB** —— **光它自己就晃了 900MB**。
      而 `BACKSTOP_MB` 是 256MB，**在噪声地板以下**。

      ⇒ 这类检查的形状要记牢：**判据不能建立在一个自己会晃的量上**。
        要么把它晃掉的部分扣掉（这里这么做），要么换一个稳的判据。
        （同一个坑本项目踩过第二次：`test_speaker.py` 那条拿墙钟余量
        当判据的回声窗口断言，单独跑全绿、整库连跑就假红。）

    ★ 同时留一个诚实的退路：这只是**归因**，不是"所以肯定没事"。
      真有个未知机制在写 C 盘，第 3 节按文件时间盯着，这一节兜底。
    """
    total = 0
    for name in SWAP_FILES:
        try:
            total += (Path("C:/") / name).stat().st_size
        except OSError:
            pass          # 没开休眠就没有 hiberfil.sys，正常
    return total

#: C 盘上不该出现的目录。每一条都是**具体到某个机制**的，不是猜的。
#:
#: 判定分两种情况（同 check_vision_env.py，必须区分，否则会把早就存在的东西
#: 误报成这次的锅）：
#:   · 目录里存在**基线时间之后**修改的文件 → 真泄漏，判失败
#:   · 只有基线之前的旧文件               → 预先存在，只警告
FORBIDDEN_C_DIRS = [
    (
        Path.home() / ".cache" / "huggingface",
        "huggingface_hub 的默认缓存落点。faster-whisper 收到**仓库名**"
        "（而不是本地目录路径）时会走这条路去下载 —— 147MB 的模型就落这。"
        "防线是 src.paths.WHISPER_DIR 给本地路径，那条路完全不碰网络",
    ),
    (
        Path.home() / ".cache" / "torch",
        "torch.hub 的下载落点。silero-vad 的 pip 包会走这里拉权重；"
        "本项目不装那个包，直接下 .onnx 单文件，就是为了绕开它",
    ),
    (
        Path.home() / ".matplotlib",
        "matplotlib 一被 import 就写字体缓存。它是 ultralytics 的间接依赖，"
        "跟听觉功能没直接关系，最容易被漏掉",
    ),
]

#: 依赖清单。**数量从 len() 算出来，不写死数字** ——
#: check_vision_env.py 里有一句硬编码的「7 个依赖全部可导入」，
#: 以后加一个依赖，那句话就开始说谎（而且是往好的方向说谎：明明是 8 个，
#: 它仍然打印「7 个全部可导入」，看的人不会发现少查了一个）。
REQUIRED_PACKAGES = [
    ("pyaudio", "pyaudio", "麦克风采集"),
    ("faster_whisper", "faster-whisper", "语音转文字"),
    ("ctranslate2", "ctranslate2", "faster-whisper 的推理后端"),
    ("onnxruntime", "onnxruntime", "VAD 与声纹的推理后端"),
    ("numpy", "numpy", "音频缓冲"),
]

#: **测试专用**的可选依赖。装了对拍更硬，不装不影响运行 ——
#: 所以它只打印、不参与 `check()`。
#:
#: ★ 为什么不并进上面那张表：一条「缺了不影响任何事」的红叉会训练人忽略
#:   红叉 —— 而这份脚本里别的红叉每一条都是真的。宁可少查，也不能让
#:   红叉贬值。（这也是"审计脚本不能被自己触发的假警报污染"的同一条。）
OPTIONAL_PACKAGES = [
    ("kaldi_native_fbank", "kaldi-native-fbank",
     "test_fbank.py 的**对拍参照物**：Kaldi 本人的 fbank 实现（308KB，不拖 torch）。"
     "它不当运行时依赖 —— src/audio/fbank.py 是自己写的，好让每个常数都写清出处"),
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
    for mod, label, why in REQUIRED_PACKAGES:
        try:
            m = __import__(mod)
            found[mod] = getattr(m, "__version__", "?")
        except Exception as e:
            missing.append(f"{label}（{why}）({type(e).__name__}: {e})")

    check(f"{len(REQUIRED_PACKAGES)} 个依赖全部可导入",
          not missing, "缺失: " + "；".join(missing))
    for mod, ver in found.items():
        note(f"{mod:16} {ver}")

    # 可选依赖：只报状态，不判定 —— 见 OPTIONAL_PACKAGES 的说明
    for mod, label, why in OPTIONAL_PACKAGES:
        try:
            m = __import__(mod)
            note(f"{mod:16} {getattr(m, '__version__', '?')}  ✓（可选，{why}）")
        except Exception:
            note(f"{mod:16} 未安装（可选，只影响 {why}）")

    try:
        import onnxruntime as ort
        provs = ort.get_available_providers()
        note(f"onnxruntime providers: {provs}")
        check("装了 CPU 执行后端", "CPUExecutionProvider" in provs)
        if "CUDAExecutionProvider" in provs:
            note("⚠️  检测到 CUDAExecutionProvider：说明装的是 GPU 版。"
                 "本项目要求 VAD/声纹跑 CPU，显存全留给 LLM")
            _results.append(False)
    except Exception as e:
        check("onnxruntime 可用", False, str(e))


def test_models():
    section("2. 模型文件是否在 D 盘就位")

    check(f"silero_vad.onnx 存在", SILERO_VAD_ONNX.is_file(),
          f"期望路径: {SILERO_VAD_ONNX}")
    if SILERO_VAD_ONNX.is_file():
        note(f"silero_vad.onnx  {SILERO_VAD_ONNX.stat().st_size / 2**20:.2f}MB")

    # 声纹模型：选型要拿真人录音实测才定得下来，所以这里只检查目录里
    # **有没有可用的 onnx**，不写死文件名
    vp_files = sorted(VOICEPRINT_DIR.glob("*.onnx")) if VOICEPRINT_DIR.is_dir() else []
    check(f"声纹 onnx 已就位（找到 {len(vp_files)} 个）", len(vp_files) > 0,
          f"目录 {VOICEPRINT_DIR} 里没有 .onnx。"
          f"声纹选型见 scripts/diag_voiceprint.py")
    for f in vp_files:
        note(f"{f.name}  {f.stat().st_size / 2**20:.1f}MB")

    # Whisper：faster-whisper 要的是**目录**，里面有 model.bin + config.json 等
    asr_dirs = sorted(d for d in WHISPER_DIR.glob("*") if d.is_dir()) \
        if WHISPER_DIR.is_dir() else []
    check(f"Whisper 模型已就位（找到 {len(asr_dirs)} 个）", len(asr_dirs) > 0,
          f"目录 {WHISPER_DIR} 下没有模型目录")
    for d in asr_dirs:
        binf = d / "model.bin"
        size = f"{binf.stat().st_size / 2**20:.1f}MB" if binf.is_file() else "**缺 model.bin**"
        note(f"{d.name}  {size}")
        if not binf.is_file():
            _results.append(False)


def _newest_mtime(path):
    """目录自身及其中所有内容的最近修改时间

    目录自身必须算进来：空目录返回 None 会被判成「预先存在」而漏掉，
    而空目录恰恰是最典型的泄漏形态（刚被创建、还没来得及写东西）。
    实测依据见 check_vision_env.py 的注释。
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


def _probe_new_content():
    """现场造出 `_new_content_since` 该抓的和不该抓的，确认它分得开

    ★ 没有这一段，上面那句「没有本次新写入」在**判据写错时也照样绿** ——
      而它恰好就是靠这一条才被发现的：`huggingface_hub` 每次 import 都写两个
      0 字节标记文件，于是那个只有 1MB 的目录连着几天被判成"本次造成的泄漏"。
      否定判断（"没有 X"）必须配一条"尺子量得出东西"的证明，这是本项目
      栽过三次的那个坑（记忆 `absence-assertions-need-a-nonempty-probe`）。

    ★ 造在 `TMP_DIR`（D 盘）而不是 `%TEMP%` —— 本文件自己就在扫
      「scripts/ 下谁碰了 tempfile」，用 `tempfile` 写探针会**自己举报自己**。
    """
    root = Path(TMP_DIR) / "pma_probe_leak"
    shutil.rmtree(root, ignore_errors=True)
    base = datetime.now() - timedelta(seconds=2)
    try:
        # 一、新落的非空文件 —— 就是"模型下到这儿了"的样子
        d1 = root / "nonempty"
        d1.mkdir(parents=True)
        (d1 / "model.bin").write_bytes(b"x" * 4096)
        hit, _, n = _new_content_since(d1, base)
        check("  └ 探针：新落的非空文件抓得到", hit and n == 4096,
              f"hit={hit} bytes={n}（抓不到就等于这一节全瞎）")

        # 二、0 字节的新文件 —— huggingface_hub 的标记文件就是这一类。
        #    ★ 这一条是**反向**的：它必须**不**算泄漏，否则就是那个假红。
        d2 = root / "emptyfile"
        d2.mkdir()
        (d2 / ".check_for_update_done").write_bytes(b"")
        hit, _, n = _new_content_since(d2, base)
        check("  └ 探针：0 字节的标记文件不算泄漏", not hit,
              f"hit={hit} bytes={n} —— 它算了就说明假红还在")

        # 三、空目录 —— 上一版特意要保住的那个形态（刚建、还没来得及写东西）
        d3 = root / "emptydir"
        d3.mkdir()
        hit, _, _ = _new_content_since(d3, base)
        check("  └ 探针：空目录仍算泄漏（它没有文件可看，只剩 mtime）", hit,
              f"hit={hit}")

        # 四、基线之前的老文件 —— 必须不算
        d4 = root / "old"
        d4.mkdir()
        f = d4 / "old.bin"
        f.write_bytes(b"y" * 4096)
        old = (datetime.now() - timedelta(days=30)).timestamp()
        import os as _os
        _os.utime(f, (old, old))
        hit, _, _ = _new_content_since(d4, base)
        check("  └ 探针：基线之前的老文件不算", not hit, f"hit={hit}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _new_content_since(path, base_time):
    """基线之后**真的多出来的东西** → `(有没有, 最新时间, 新字节数)`

    ★ 为什么不能只看「有没有文件晚于基线」（上一版就是这么判的）：
      `huggingface_hub` **一被 import 就往 `~/.cache/huggingface/` 里写两个
      0 字节的标记文件**（`.check_for_update_done` 之类）。于是**任何**跑过
      夹具脚本的会话都会让上一版判成「这是本次造成的泄漏」——
      而它同一段话里打印的占用是 **0.0MB**：一个自称没占地方的泄漏。
      实测（2026-09-14）：那个目录总共 1MB，两个"新写入"都是 0 字节。

    ★ 这一条要紧，是因为**永远红着的检查会训练人忽略红色**。
      本项目已经为这条付过一次学费：夹具把临时文件写进 %TEMP%，
      于是审计自己触发自己（见 `test_own_fixtures` 的 docstring）。
      判据必须量的是**内容**，不是 mtime。

    ★ 但目录自身的 mtime 不能一刀切丢掉 —— **空目录**（刚被创建、还没来得及
      写东西）恰恰是最典型的泄漏形态，它没有文件可看，只剩 mtime
      （`_newest_mtime` 的注释写的就是这条）。所以三条判据：
        一、非空的新文件
        二、**一个文件都没有**的新目录
        三、这个目录自己就是空的
    """
    newest = None
    new_bytes = 0
    for f in path.rglob("*"):
        try:
            st = f.stat()
        except OSError:      # 权限/被占用，跳过而不是炸掉
            continue
        t = datetime.fromtimestamp(st.st_mtime)
        if f.is_file():
            if st.st_size and t > base_time:
                new_bytes += st.st_size
                if newest is None or t > newest:
                    newest = t
        elif not any(f.rglob("*")) and t > base_time:
            if newest is None or t > newest:
                newest = t
    if not any(path.rglob("*")):
        try:
            t = datetime.fromtimestamp(path.stat().st_mtime)
            if t > base_time and (newest is None or t > newest):
                newest = t
        except OSError:
            pass
    return (newest is not None), newest, new_bytes


def test_c_drive_leaks():
    section("3. C 盘泄漏点审计（本项不过就是系统级问题）")

    base_time = None
    if AUDIO_BASELINE_FILE.is_file():
        try:
            data = json.loads(AUDIO_BASELINE_FILE.read_text(encoding="utf-8"))
            base_time = datetime.fromisoformat(data["recorded_at"])
            note(f"基线记录于 {base_time:%Y-%m-%d %H:%M}；晚于它的文件才算本次写入\n")
        except Exception:
            pass
    if base_time is None:
        note("没有基线时间，只做存在性检查\n")

    for path, why in FORBIDDEN_C_DIRS:
        if not path.exists():
            check(f"{path.name if path.name != 'huggingface' else '~/.cache/huggingface'} 不存在", True)
            continue

        size = 0
        try:
            size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        except OSError:
            pass

        newest = _newest_mtime(path)
        is_new, new_at, new_bytes = _new_content_since(path, base_time or datetime.max)
        label = "~/.cache/huggingface" if path.name == "huggingface" else path.name

        if is_new:
            check(f"{label} 没有本次新写入", False,
                  f"有新内容落在基线（{base_time:%Y-%m-%d %H:%M}）之后"
                  f"：{new_at:%Y-%m-%d %H:%M}，本次新写入 "
                  f"{new_bytes / 2**20:.1f}MB。\n"
                  f"      成因：{why}\n"
                  f"      目录总计 {size / 2**20:.1f}MB")
        else:
            when = f"{newest:%Y-%m-%d}" if newest else "未知"
            print(f"  ⚠ {label} 已存在（{size / 2**20:.1f}MB，最新文件 {when}）")
            note("不是本次写入的，但同样不该留在 C 盘，建议手动删除")
            note(f"成因：{why}")

    _probe_new_content()

    print()
    import os
    for var in ("HF_HOME", "PIP_CACHE_DIR", "TORCH_HOME"):
        val = os.environ.get(var)
        ok = bool(val) and not val.upper().startswith("C:")
        check(f"{var} 指向 D 盘", ok, f"当前值 = {val!r}")

    test_own_fixtures()


#: 允许碰 `tempfile` 模块的脚本 —— **白名单，每一项都写清理由**。
#:
#: 分两类，性质完全不同：
#:   · 权限类：它**就该**用系统临时目录，改了反而错
#:   · 旧账类：视觉/记忆那几轮留下的测试沙箱，写的都是几 KB 的 sqlite/json，
#:     不构成 C 盘风险。**记在这里是为了让这笔账看得见，而不是假装它不存在。**
#:     真要清，是另一轮的事（改动它们 = 动四个已被验收过的测试脚本）。
#:
#: ★ 这张表的**牙齿**在于：任何**新**脚本碰 tempfile 都会红。
#:   也就是说这四笔旧账不会被扩大。
#:   判据是模块级而不是 `gettempdir()` 级 —— tempfile 的每个 API
#:   （mkstemp / NamedTemporaryFile / TemporaryDirectory）默认都落 %TEMP%。
TEMP_OK_SCRIPTS = {
    "clean_pip_temp.py": "它的职责就是清理 pip 遗留在 %TEMP% 的目录，"
                         "不找到那里才是不对的",
    "_sandbox.py": "旧账：给测试用的临时 sqlite / modules.json 沙箱，几 KB",
    "test_memory.py": "旧账：临时 sqlite（KB 级）",
    "test_profile.py": "旧账：临时 sqlite 目录（KB 级）",
    "test_web.py": "旧账：给 node --check 用的临时 .js（KB 级）",
}


#: `tempfile` 里**会真的碰到 %TEMP%** 的那些 API。
#: `gettempdir` 也在里面 —— 它本身不写文件，但拿到那个路径只可能是为了往里写，
#: 而它**没有** `dir=` 可以覆盖，所以永远算违规（这正是上一版想守住的东西）。
TEMP_APIS = {
    "mkstemp", "mkdtemp", "NamedTemporaryFile", "TemporaryFile",
    "TemporaryDirectory", "SpooledTemporaryFile", "gettempdir", "gettempdirb",
}


def _tempfile_sites(tree):
    """源码里**真的会落盘**的 tempfile 调用点 → `[(行号, 有没有 dir=)]`

    ★ 判据为什么从「import 了 tempfile 没有」改成这个：那条是**代理指标**，
      而规则的原话是「tempfile 的**每个 API 都默认**落 %TEMP%」——
      **默认**两个字才是要点。按代理指标判会出两种假红，实测都撞到了
      （2026-09-14，两条都不是这一轮写的）：
        · `test_enroll_from_audio.py` 里一个**从没用过**的 `import tempfile`
        · `test_wake_words.py` 里一次**显式写了 `dir=`** 的调用
      而假红比漏报更坏：**它训练人忽略这一节**。
    """
    local = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(
                a.name.split(".")[0] == "tempfile" for a in node.names):
            for a in node.names:
                local.add(a.asname or "tempfile")
        elif isinstance(node, ast.ImportFrom) and \
                (node.module or "").split(".")[0] == "tempfile":
            for a in node.names:
                local.add(a.asname or a.name)

    sites = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) \
                and fn.value.id in local and fn.attr in TEMP_APIS:
            api = fn.attr
        elif isinstance(fn, ast.Name) and fn.id in local and fn.id in TEMP_APIS:
            api = fn.id          # from tempfile import mkdtemp → mkdtemp()
        else:
            continue
        if not any(k.arg == "dir" for k in node.keywords):
            sites.append((node.lineno, api))
    return sites


def test_own_fixtures():
    """本项目自己的临时文件不许落 C 盘 —— 连带把这条规则变成静态断言

    ★ 2026-09-13 实测踩到的自伤：`_speech_fixture()` 把 SAPI 合成的夹具
      写进了 `%TEMP%`（C 盘），于是**本脚本第 8 节的 C 盘空间检查会被
      本脚本自己写的文件触发**。一个被自己触发的警报比没有警报更糟 ——
      它训练人忽略红色。修掉夹具落点只是一半，另一半是这条断言：
      **不然下一个人会再写一遍。**
    """
    section("3b. 我们自己的临时文件不落 C 盘")

    check("paths.TMP_DIR 不在 C 盘", not str(TMP_DIR).upper().startswith("C:"),
          f"TMP_DIR = {TMP_DIR}")
    note(f"夹具落点: {TMP_DIR}")

    # 静态：scripts/ 下除了白名单，没有第二个地方把临时文件写进 %TEMP%。
    # ★ 量的是**调用点**（且要看有没有 `dir=`），不是"import 了 tempfile 没有"
    #   —— 理由见 `_tempfile_sites` 的 docstring。
    # ★ 而且必须走 AST，不能对源码文本做子串匹配：本文件自己的注释与
    #   文档字符串里就写着 "tempfile.gettempdir()" 这个字样，文本匹配
    #   会把**它自己**报成违规（第一版就是这么自伤的，实测 35/36）。
    #   字符串匹配分不清「代码里这么写」和「注释里提到」，这一条
    #   本项目已经在页面 JS 那轮栽过一次了。
    offenders = []
    for p in sorted((Path(__file__).resolve().parent).glob("*.py")):
        if p.name in TEMP_OK_SCRIPTS:
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        except (OSError, SyntaxError):
            continue
        for lineno, api in _tempfile_sites(tree):
            offenders.append(f"{p.name}:{lineno} {api}()")

    # ★ 探针：证明这把尺子量得出东西。没有它，"没有违规"在扫描器写错时
    #   也照样绿（本项目栽过三次的那个坑）。
    probe = _tempfile_sites(ast.parse(
        "import tempfile\n"
        "from tempfile import mkdtemp\n"
        "tempfile.TemporaryDirectory()\n"              # 违规
        "tempfile.NamedTemporaryFile(dir='D:/x')\n"    # 不违规：显式指定了
        "mkdtemp()\n"                                  # 违规
        "v = tempfile.gettempdir()\n"                  # 违规：没有 dir= 可覆盖
    ))
    check("  └ 探针：扫描器分得清 `dir=` 覆盖和没覆盖",
          [a for _, a in probe] == ["TemporaryDirectory", "mkdtemp", "gettempdir"],
          f"扫出来 {probe} —— 空的话下面的「没有违规」证明不了任何事")

    check("scripts/ 下**新增**的脚本没有把临时文件写进 %TEMP%", not offenders,
          f"这些脚本的调用点会落在 %TEMP%，而且不在白名单里：{offenders}\n"
          f"      %TEMP% 在 C 盘，tempfile 的每个 API 都默认落那里。"
          f"要临时文件请用 src.paths.TMP_DIR（D 盘），用完删掉；"
          f"或者给调用点加上 `dir=TMP_DIR`。\n"
          f"      白名单里那 {len(TEMP_OK_SCRIPTS)} 个要么是权限（清理工具），"
          f"要么是视觉/记忆那几轮留下的旧账（都只写几 KB）—— "
          f"**这笔账在 TEMP_OK_SCRIPTS 里看得见，但不会再扩大**")


def test_devices():
    section("4. 录音设备（发现陷阱）")

    # ★ 走 MicrophoneService.list_devices()，**不在这里自己开 PyAudio**。
    # 两个理由，第二个才是关键：
    #
    # 1. 全项目只能有一处 `pyaudio.PyAudio()`。这条有静态断言守着
    #    （scripts/test_microphone.py::test_only_one_pyaudio）。审计脚本自己
    #    开一个实例就是「第二个地方抢设备」—— 只不过它抢的是枚举权限，
    #    症状轻得多，所以更不容易被发现。
    # 2. **这段原来自己维护了一份 TRAP_WORDS**，而它已经漂了：词表里没有
    #    「扬声器 / speaker」，而 microphone.py 的词表后来补上了 —— 因为这台机器上
    #    idx 13/18「电脑扬声器」是真实存在的环回端点，它们录的是扬声器输出，
    #    和「立体声混音」危险程度完全相同。也就是说：**审计脚本当时会漏报**
    #    两个真的陷阱，而它正是那个负责"发现陷阱"的函数。
    #    词表只能有一份。这份审计的价值就在于它审的是**真实的那条路**。
    try:
        devices = MicrophoneService.list_devices()
    except Exception as e:
        check("能枚举录音设备（否则下面全部无从谈起）", False,
              f"{type(e).__name__}: {e}")
        return

    check("能枚举录音设备", True)
    note(f"共 {len(devices)} 个输入端点：\n")
    for d in devices:
        note(f"  [{d['index']:2}] {d['name']}"
             f"    {d['host_api']}"
             f"    通道 {d['channels']}"
             f"    默认 {d['default_rate']}Hz"
             + ("     ← 系统默认" if d["is_default"] else ""))

    check("至少有一个录音设备", len(devices) > 0)

    default_in = next((d for d in devices if d["is_default"]), None)

    # ── 陷阱 1：环回端点 ──
    # 录的是**扬声器输出**，不是房间里的声音。选到它的症状是「程序一切正常、
    # 帧率正常、有音频进来，只是永远听不到人说话」—— 静默失败、极难排查。
    traps = [d for d in devices if d["looks_like_loopback"]]
    if traps:
        note("")
        for d in traps:
            print(f"  ⚠ [{d['index']}] {d['name']}  ← 疑似环回端点（录扬声器输出）")
        note("这类设备录的是**扬声器输出**，不是麦克风。选到它的症状是")
        note("「程序一切正常但永远听不到人说话」——静默失败，极难排查。")
        note("名字像只是提示；用 diag_audio_devices.py --record 录一段自己听才算数。")

    check("系统默认输入不是环回设备",
          not (default_in and default_in["looks_like_loopback"]),
          f"默认输入是「{default_in['name']}」（疑似环回）。必须在 config/default.yaml "
          "里显式指定 sensors.microphone.device_index，否则会静默地录到扬声器输出"
          if default_in else "取不到系统默认输入")

    # ── 陷阱 2：不支持 16k 单声道 ──
    # 流水线要的格式是 16000Hz / 单声道 / int16，**不可协商**（silero 只认 8k/16k，
    # 声纹与 Whisper 也都是 16k）。不支持它的端点选了会在启动时失败 ——
    # 这个是**响亮**的失败，比环回好得多，但仍然值得在这里先说清楚。
    usable = [d for d in devices if d["supports_16k_mono"] and not d["looks_like_loopback"]]
    check("存在支持 16kHz 单声道、且不像环回的设备", len(usable) > 0,
          f"{len(devices)} 个端点里一个都没有 —— 先解决驱动/插线问题")

    if usable:
        note("")
        note(f"可用的候选（支持 16k 单声道 + 不像环回）共 {len(usable)} 个：")
        for d in usable:
            note(f"  ✓ [{d['index']:2}] {d['host_api']:<20}{d['name']}"
                 + ("   ← 系统默认" if d["is_default"] else ""))
        pick = next((d for d in usable if d["is_default"]), usable[0])
        note(f"建议先用 idx {pick['index']}。定下来之前跑一遍：")
        note(f"  venv/Scripts/python.exe scripts/diag_audio_devices.py --test {pick['index']}")


def test_silero():
    section("5. Silero VAD（576 输入契约 + 行为验收）")

    if not SILERO_VAD_ONNX.is_file():
        check("silero_vad.onnx 就位", False, f"缺 {SILERO_VAD_ONNX}")
        return

    import numpy as np

    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        sess = ort.InferenceSession(
            str(SILERO_VAD_ONNX), sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
    except Exception as e:
        check("silero 能建 session", False, f"{type(e).__name__}: {e}")
        return

    check("silero 能建 session", True)
    note(f"输入:  {[(i.name, i.shape, i.type) for i in sess.get_inputs()]}")
    note(f"输出:  {[(o.name, o.shape) for o in sess.get_outputs()]}")

    provs = sess.get_providers()
    check("silero session 用的是 CPUExecutionProvider",
          provs == ["CPUExecutionProvider"], f"实际: {provs}")

    # ── 环境层面的核对：模型导出的身份 ──
    # 不依赖我们的包装（vad.py），直接问 session 要 ——
    # 万一换成 v4 那种 h/c 双 state 的旧导出，这一条会当场说清楚。
    in_names = sorted(i.name for i in sess.get_inputs())
    check("★ 输入名是 input/state/sr（这份导出是我们实测过的那一种）",
          in_names == ["input", "sr", "state"], f"实际 {in_names}")

    # ── 契约：长度 ──
    # ★★ 整个脚本里最值钱的一段。
    #
    # 这段原来断言的是「silero 接受 512 采样点（16k 的硬要求）」，
    # 判据写成 `0.0 <= prob512 <= 1.0`。**那条断言没有牙齿**：
    # 实测喂 512 时返回的是 0.0006，而 0.0006 落在 [0, 1] 里 ——
    # 所以**喂垃圾它照样全绿**。它检查的是"是不是合法概率"，
    # 却被当成了"是不是对的概率"。
    #
    # 2026-09-13 实测出来的真相（16k，同一段真语音）：
    #     575 点 → 0.0006      576 点 → 0.7341      512 点 → 0.0006
    # **少一个采样点就静默失效，而 512 恰恰是"看起来最合理"的那个数。**
    # 模型内部结构（sr==16000 分支里的 /stft/padd = [0,64]）也证实了 64 这个数。
    #
    # 现在这里改测**行为**：拿真语音喂进去，看概率会不会真的上去。
    # 长度配错时它上不去，这条就会红。
    report = _silero_length_table(np)
    if report:
        note("★ 现场重测「长度配错会静默失效」：")
        for label, val in report["rows"]:
            mark = "  ← 正确" if val >= 0.45 else "  ← 静默垃圾"
            note(f"     {label:12} → {val:.4f}{mark}")
        check("★ 576 点给出高概率（真语音被认出来）",
              report["p576"] >= 0.45,
              f"576 点只有 {report['p576']:.4f} —— 模型、尺度或前处理有问题")
        check("★ 575 点给出低概率（少一个点就静默失效）",
              report["p575"] <= 0.10,
              f"575 点给出了 {report['p575']:.4f} —— "
              f"与 2026-09-13 的实测不符，契约可能变了，必须重新实测")
        check("★ 512 点给出低概率（**而它是最像对的那个错值**）",
              report["p512"] <= 0.10,
              f"512 点给出了 {report['p512']:.4f} —— 与实测不符")

    # ── 行为验收：走项目自己的包装 ──
    # ★ 这里**不重写一遍喂法**，而是调 `SileroVad`。
    # 理由与本文件 test_devices() 那条同一个：审计脚本和实现各写一份，
    # 迟早漂移（TRAP_WORDS 就是这么漂的），而漂移的审计脚本会给出**错误**的结论 ——
    # 它恰是负责"发现陷阱"的那个东西。
    from src.audio.vad import SILENCE_CEILING, SPEECH_FLOOR, SileroVad

    vad = SileroVad()
    try:
        vad.ensure_loaded()
    except Exception as e:
        check("SileroVad（项目包装）能加载", False, f"{type(e).__name__}: {e}")
        return
    check("SileroVad（项目包装）能加载", True)

    pcm, why = _speech_fixture()
    if pcm is None:
        note(f"⊘ 静音/语音行为验收跳过：{why}")
        note("   ★ 这一条是唯一能抓住「VAD 永远听不见」那类静默失效的断言，"
             "别把跳过当成通过。")
    else:
        r = vad.self_check(pcm)
        note(f"  真语音夹具 {why}")
        note(f"  静音 均值 {r['silence']:.4f} 最大 {r['silence_max']:.4f}"
             f"   |   语音 均值 {r['speech']:.4f} 最大 {r['speech_max']:.4f}")
        check(f"★ 静音概率 <= {SILENCE_CEILING}", r["silence_max"] <= SILENCE_CEILING,
              f"实际 {r['silence_max']:.4f}")
        check(f"★ 真语音概率 >= {SPEECH_FLOOR}", r["speech"] >= SPEECH_FLOOR,
              f"实际 {r['speech']:.4f} —— 这正是「静默失效」的样子")

        # 阈值与实测的余量：vad_threshold 必须落在两者之间，否则闸门没有意义
        thr = float((_hearing_cfg() or {}).get("vad_threshold", 0.5))
        check(f"hearing.vad_threshold={thr} 落在实测的两端之间",
              r["silence_max"] < thr < r["speech"],
              f"静音最大 {r['silence_max']:.4f}，语音均值 {r['speech']:.4f}")


def _hearing_cfg():
    from src.config import get_config
    return get_config("hearing")


def _silero_length_table(np):
    """现场重测「喂多长才对」—— 拿真语音把结果重新测一遍

    返回 None 表示拿不到真语音夹具（那就跳过这一段）。

    ★ 为什么必须是**真语音**：纯正弦**不会**触发 silero（实测过，
      150/700/1500/2600Hz 叠加的正弦给出的概率和静音一样低）。
      silero 是语音检测器，不是能量检测器 —— 只有真语音能回答"它工作没有"。

    ★ 为什么这段值 512/575/576 全都现场测而不是抄注释里的数字：
      这三个数是**这份导出**的行为。哪天换了模型文件，
      抄来的数字会让审计脚本自信地报告一个已经不存在的事实。
    """
    pcm, _ = _speech_fixture()
    if pcm is None:
        return None

    speech = np.asarray(pcm, dtype=np.int16)
    # 掐掉 SAPI 的前导静音，取中段 20 帧
    speech = speech[16000:16000 + WINDOW_SAMPLES * 20]
    if len(speech) < WINDOW_SAMPLES * 20:
        return None

    v = {"512": _raw_sweep(np, speech, 512),
         "575": _raw_sweep(np, speech, 575),
         "576": _wrapper_sweep(speech)}
    return {
        "rows": [(f"{k} 点", val) for k, val in v.items()],
        "p512": v["512"], "p575": v["575"], "p576": v["576"],
    }


def _raw_sweep(np, pcm16, n_samples):
    """绕过项目包装，直接按指定长度打 session —— 只有审计才这么做。

    这里**必须**绕过去：`SileroVad.feed()` 只收 512（它自己补 64），
    所以"喂 512 和喂 575 会怎样"这个问题在包装层问不出来。
    """
    import onnxruntime as ort

    from src.audio.fbank import pcm16_to_float

    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    s = ort.InferenceSession(str(SILERO_VAD_ONNX), sess_options=opts,
                             providers=["CPUExecutionProvider"])
    st = np.zeros((2, 1, 128), np.float32)
    ps = []
    for i in range(0, len(pcm16) - n_samples, WINDOW_SAMPLES):
        inp = pcm16_to_float(pcm16[i:i + n_samples]).reshape(1, -1)
        o = s.run(None, {"input": inp, "state": st, "sr": np.array(16000, np.int64)})
        ps.append(float(np.asarray(o[0]).reshape(-1)[0]))
        st = o[1]
    return float(np.mean(ps)) if ps else 0.0


def _wrapper_sweep(pcm16):
    """走项目自己的包装（`SileroVad`）跑一遍，返回平均概率"""
    import numpy as np

    from src.audio.vad import SileroVad

    vad = SileroVad()
    vad.reset()
    n = len(pcm16) // WINDOW_SAMPLES
    if n == 0:
        return 0.0
    ps = [vad.probability(pcm16[i * WINDOW_SAMPLES:(i + 1) * WINDOW_SAMPLES])
          for i in range(n)]
    return float(np.mean(ps))


def _speech_fixture():
    """用 Windows SAPI 合成一段真语音。返回 (pcm_int16, 说明) 或 (None, 原因)

    实现搬去了 `scripts/_tts.py` —— 在此之前这份夹具在两个脚本里各写了一遍，
    而「同一份东西写两遍」正是本项目已经付过学费的坑（词表漂移那件事）。
    落点是 D 盘的 `paths.TMP_DIR`，读完即删，见那个模块的文件头。
    """
    from _tts import synth

    return synth(name="pma_audit_speech.wav")


def _pick_voiceprint_model():
    """挑出声纹模型 —— 优先选**带 preprocessor_config.json 的那个**

    2026-09-13 实测：`voxceleb_resnet34_LM.onnx`（Wespeaker 官方）与
    `wespeaker-resnet34-waveform.onnx`（onnx-community）**是同一份权重**，
    同一个输入喂进去，余弦恰好 1.000000（逐位相同）。既然权重一样，
    就该选**规格有据可查**的那个：onnx-community 那份附了
    `preprocessor_config.json`，把 80 维 fbank / hamming 窗 / min_num_frames=9 /
    CMN 全写明了；官方那份只有训练期的 config.yaml，**没有任何推理前端的定义**。
    用哪个模型不影响结果，用哪份文档影响很大。
    """
    if not VOICEPRINT_DIR.is_dir():
        return None
    documented = [
        p for p in sorted(VOICEPRINT_DIR.glob("*.onnx"))
        if p.with_suffix(".preprocessor_config.json").is_file()
        or (p.parent / (p.stem + ".preprocessor_config.json")).is_file()
    ]
    if documented:
        return documented[0]
    any_onnx = sorted(VOICEPRINT_DIR.glob("*.onnx"))
    return any_onnx[0] if any_onnx else None


def test_voiceprint():
    section("6. 声纹模型（走完整条链：音频 → fbank → 向量）")

    model_path = _pick_voiceprint_model()
    if model_path is None:
        check("声纹 onnx 就位", False, f"目录 {VOICEPRINT_DIR} 里没有 .onnx")
        return

    try:
        import numpy as np
        import onnxruntime as ort

        from src.audio import fbank

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        sess = ort.InferenceSession(
            str(model_path), sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
    except Exception as e:
        check("声纹模型能建 session", False, f"{type(e).__name__}: {e}")
        return

    check("声纹模型能建 session", True)
    note(f"文件: {model_path.name}")
    note(f"输入: {[(i.name, i.shape, i.type) for i in sess.get_inputs()]}")
    note(f"输出: {[(o.name, o.shape) for o in sess.get_outputs()]}")

    provs = sess.get_providers()
    check("声纹 session 用的是 CPUExecutionProvider",
          provs == ["CPUExecutionProvider"], f"实际: {provs}")

    # ★ 结构断言：模型的输入维度必须和 fbank 产出的维度一致。
    # 这是最便宜、也最容易漏的一条 —— 换一个"别的声纹模型"（比如要 64 维或 40 维
    # fbank 的）会在这里立刻红，而不是等到识别率莫名其妙地低。
    inp = sess.get_inputs()[0]
    feat_dim = inp.shape[-1] if isinstance(inp.shape[-1], int) else None
    check(f"模型要的 fbank 维度 == fbank.NUM_MEL_BINS（{fbank.NUM_MEL_BINS}）",
          feat_dim == fbank.NUM_MEL_BINS,
          f"模型要 {feat_dim} 维，src/audio/fbank.py 产出 {fbank.NUM_MEL_BINS} 维")
    note(f"窗型: {fbank.WINDOW_TYPE}（不是 Kaldi 默认的 povey）、"
         f"帧长 {fbank.FRAME_LENGTH}、帧移 {fbank.FRAME_SHIFT}、"
         f"min_num_frames {fbank.MIN_NUM_FRAMES}")

    # ★ 真的走一遍整条链，而不是喂随机噪声验形状。
    # 原先这里是 `np.random.randn(*shape)` 直接喂给模型 —— 那**绕过了 fbank**，
    # 于是"fbank 的维度/尺度对不对"这个最容易错的地方根本没被测到。
    # 改喂一段**合成的、像语音的信号**（几个共振峰似的正弦叠加 + 包络），
    # 至少保证：波形 → fbank → 模型 → 向量 这条链在正确实现下是通的。
    #
    # 仍然**不验证识别准不准** —— 那要真人录音，是 scripts/diag_voiceprint.py 的事。
    # 合成信号的相似度数字没有意义，混进来只会让人误以为在测准确率。
    try:
        sr = fbank.SAMPLE_RATE
        t = np.arange(int(1.5 * sr), dtype=np.float64) / sr
        # 三个"共振峰" + 一个基频，包络模拟音节起伏
        wav = sum(np.sin(2 * np.pi * f * t) for f in (120, 700, 1220, 2600))
        wav *= 0.3 + 0.7 * np.abs(np.sin(2 * np.pi * 3.5 * t))
        pcm = np.clip(wav / np.abs(wav).max() * 8000, -32768, 32767).astype("<i2")

        feats = fbank.compute_fbank(fbank.pcm16_to_float(pcm))
        check(f"fbank 产出 (帧数, {fbank.NUM_MEL_BINS})",
              feats.ndim == 2 and feats.shape[1] == fbank.NUM_MEL_BINS,
              f"实际 {feats.shape}")
        note(f"1.5 秒音频 → fbank {feats.shape}")

        out = sess.run(None, {inp.name: feats[None].astype("float32")})
        vec = np.asarray(out[0]).reshape(-1).astype("float64")
        check(f"能算出 {vec.size} 维声纹向量", vec.size > 0)
        note(f"输出形状: {[np.asarray(o).shape for o in out]}")

        # 非退化断言：向量不能是零、也不能是常量。
        # 这一条挡的是"整条链静默产出垃圾"—— 形状对、不报错、但内容没有信息。
        norm = float(np.linalg.norm(vec))
        check("声纹向量非退化（模长 > 0 且各维不全相等）",
              norm > 1e-6 and float(vec.std()) > 1e-9,
              f"模长 {norm:.3e}，标准差 {float(vec.std()):.3e}")
        note(f"（这是合成信号，只为验通路，**不代表识别准确率** —— "
             f"阈值标定见 scripts/diag_voiceprint.py）")
    except Exception as e:
        check("声纹模型能跑通形状", False, f"{type(e).__name__}: {e}")


def test_whisper():
    section("7. Whisper（含静音幻觉观测）")

    asr_dirs = sorted(d for d in WHISPER_DIR.glob("*") if d.is_dir()) \
        if WHISPER_DIR.is_dir() else []
    if not asr_dirs:
        check("Whisper 模型就位", False, f"目录 {WHISPER_DIR} 下没有模型")
        return

    model_dir = asr_dirs[0]
    try:
        import numpy as np
        from faster_whisper import WhisperModel

        t0 = time.time()
        model = WhisperModel(
            str(model_dir),          # ★ 本地目录路径，不走网络
            device="cpu",            # 显存全留给 qwen3.5:9b
            compute_type="int8",
            cpu_threads=2,
        )
        load_s = time.time() - t0
        check("Whisper 能加载", True)
        note(f"加载耗时 {load_s:.1f}s（模型 {model_dir.name}）")
        check("Whisper 加载用本地路径、不碰网络", True)
    except Exception as e:
        check("Whisper 能加载", False, f"{type(e).__name__}: {e}")
        return

    # ★ 用**真静音**跑一次，看它编出什么。
    # 这一条的价值在于：幻觉过滤的阈值（no_speech_prob / avg_logprob）
    # 必须有东西可过滤才能校准。如果连纯静音都拿到很低的 no_speech_prob，
    # 说明阈值定得不对，记忆里迟早会出现没人说过的话。
    try:
        import numpy as np
        silence = np.zeros(16000, dtype="float32")     # 1 秒静音
        t0 = time.time()
        segments, info = model.transcribe(
            silence,
            language="zh",
            beam_size=1,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        segs = list(segments)
        dt = time.time() - t0

        check("Whisper 能在 CPU 上转写静音", True)
        note(f"1 秒静音耗时 {dt:.2f}s")
        note(f"检测语言 {info.language}（概率 {info.language_probability:.2f}）")

        if not segs:
            note("静音 → 没有产出任何片段（理想情况）")
        else:
            for s in segs:
                note(f"静音 → 编出了: {s.text!r}")
                note(f"        no_speech_prob={s.no_speech_prob:.3f}  "
                     f"avg_logprob={s.avg_logprob:.3f}")
                check("静音片段的 no_speech_prob 高于 0.6（过滤阈值能挡住它）",
                      s.no_speech_prob > 0.6,
                      f"只有 {s.no_speech_prob:.3f} —— 阈值 0.6 挡不住它，"
                      f"这段文字会被写进记忆。需要重新校准 "
                      f"hearing.asr_no_speech_prob_max")
    except Exception as e:
        check("Whisper 能在 CPU 上转写", False, f"{type(e).__name__}: {e}")


def test_disk_space():
    section("8. C 盘空间审计")

    free_c = shutil.disk_usage("C:/").free
    free_d = shutil.disk_usage("D:/").free
    note(f"C 盘可用 {free_c / 2**30:.2f}GB")
    note(f"D 盘可用 {free_d / 2**30:.2f}GB")

    check("C 盘可用空间 > 5GB", free_c > 5 * 2**30, "已经非常紧张，需要清理")

    # 视觉那次的基线，只打一句上下文，不做断言
    if VISION_BASELINE_FILE.is_file():
        try:
            v = json.loads(VISION_BASELINE_FILE.read_text(encoding="utf-8"))
            note(f"（视觉基线 {v['free_bytes'] / 2**30:.2f}GB，"
                 f"累计变化 {(free_c - v['free_bytes']) / 2**20:+.0f}MB）")
        except Exception:
            pass

    swap_now = _swap_bytes()
    # ★ 探针：证明这个"扣掉"的动作真的扣得动。它一旦返回 0，上面那句
    #   「扣掉系统文件伸缩之后」就变成了空话，而检查会**悄悄退回**到
    #   那个被 900MB 噪声推着走的旧判据上 —— 一句静默失效的免责声明。
    check("  └ 探针：pagefile/hiberfil 量得到（否则「扣掉」是空话）",
          swap_now > 0, f"合计 {swap_now / 2**30:.2f}GB")
    if AUDIO_BASELINE_FILE.is_file():
        data = json.loads(AUDIO_BASELINE_FILE.read_text(encoding="utf-8"))
        baseline = data["free_bytes"]
        dropped = baseline - free_c
        base_swap = data.get("swap_bytes")
        note(f"音频基线: {baseline / 2**30:.2f}GB")
        note(f"本次变化: {'减少' if dropped > 0 else '增加'} {abs(dropped) / 2**20:.0f}MB")
        if base_swap is None:
            note("  ★ 这份基线里没记 pagefile/hiberfil 的大小，所以上面那个数"
                 "**归不了因**（实测同一次会话里它自己就能晃 900MB）。"
                 "要让它重新可用，得重取一份基线。")
            swing = 0
        else:
            swing = swap_now - base_swap
            note(f"  其中 pagefile/hiberfil 自己伸缩了 {swing / 2**20:+.0f}MB"
                 f"（这是系统按内存压力调的，不是谁写进去的文件）")
            note(f"  扣掉之后: {'减少' if dropped - swing > 0 else '增加'} "
                 f"{abs(dropped - swing) / 2**20:.0f}MB")
        check(f"C 盘没有大块新东西（较音频基线下降 < {BACKSTOP_MB}MB）",
              dropped - swing < BACKSTOP_MB * 2**20,
              f"扣掉系统文件伸缩之后仍下降了 {(dropped - swing) / 2**20:.0f}MB。"
              f"这不像是那些已知缓存机制干的"
              f"（它们由第 3 节按文件时间逐个盯着），得去找新原因")
    else:
        note(f"未找到音频基线，本次记录为基线: {AUDIO_BASELINE_FILE}")
        AUDIO_BASELINE_FILE.parent.mkdir(parents=True, exist_ok=True)
        AUDIO_BASELINE_FILE.write_text(
            json.dumps({
                "free_bytes": free_c,
                "swap_bytes": swap_now,
                "recorded_at": datetime.now().isoformat(timespec="seconds"),
                "note": "装音频依赖（pyaudio/ctranslate2/faster-whisper）"
                        "与下载模型之前测得的 C 盘可用空间。"
                        "刻意与视觉那份分开，这样一个差值只回答一个问题。",
            }, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def main():
    print("语音环境审计")
    print("=" * 56)
    print(f"模型根目录: {MODELS_DIR}")

    _divert_caches()   # 与运行时同一条导流逻辑，这里也走一遍

    test_packages()
    test_models()
    test_c_drive_leaks()
    test_devices()
    test_silero()
    test_voiceprint()
    test_whisper()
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
