"""扬声器 —— 让 agent 出声回答。

这是**输出侧**，是 `source.py` 的镜像：那边把内存里的一段 PCM 装成麦克风，
这边把一句话装成声音。

## 为什么不是 Module

`src/modules/` 装的是**有 `start()` / `stop()` 的常驻体**，持有需要显式申请
和释放的设备。扬声器没有这样的设备要持有 —— 它按需合成、播完就完，
线程也是第一次要用时才起。

★ 也**不复用麦克风那套租约**（`src/modules/microphone.py`）。租约解决的是
「多个消费者共用同一个设备」，那是**广播** —— 每个租约一份队列，谁都能收。
扬声器是**争用**：同一时刻只能有一个在响。要的是互斥，不是引用计数。
把 `lease_count` 那套照搬过来是错的。

## 为什么播放走 winsound 而不是 pyaudio

`scripts/test_microphone.py` 有一条 AST 断言：「只有 `microphone.py` 里出现
`pyaudio.PyAudio()`」。它存在的理由是**别和常驻服务抢设备句柄**。
走 pyaudio 的输出流就得改那条白名单；而 `winsound` 是标准库，
`SND_ASYNC` 天然不阻塞、`SND_PURGE` 能打断 —— 一分钱不花就把那条断言保住了。

## 合成：Piper 优先，Windows 自带的 System.Speech 兜底

用户验收时的原话是「**声音真的很僵硬**」。查清之后有两条独立成因，
**两条都得治**：

1. **音色** —— 系统自带的六个中文音色全是 `MSTTS_V110_*`，Win10 世代，
   没有一个是自然音（本机 `AllVoices` 实测）。系统**自带的自然音**
   （讲述人那批 neural voice）对普通程序**不可见**：本机
   `MicrosoftWindows.Voice.en-US.Jenny.1` 明明装着，`AllVoices` 里没有、
   注册表 token 里也没有 —— 这正是社区那个第三方适配器存在的原因。
   ⇒ 走 **Piper**（本地神经网络 TTS，VITS + ONNX，纯 CPU，全离线）。
2. **节奏** —— 段落被压平成一个空格，见 `speech_text()`。

```
synthesize(text, ...)
  ├─ 第一层：Piper（模型在的时候）        ← 自然音色 + 段间真停顿
  └─ 第二层：`_speak.ps1`（SAPI Huihui） ← 原样保留
```

★ **第二层不能删**。`_speak.ps1` 文件头那句「**说不出话比音色难听严重得多**」
仍然成立：63MB 的模型缺失 / 损坏 / 被杀软删掉时，agent 不该变成哑巴。
实测把它改名之后仍然说话，只是音色变回去。

★ **`synth_pcm()`（测试夹具那条路）走的是第二层，不走 Piper** ——
这不是遗漏，`synth_pcm` 的 docstring 里写了原因（夹具要用「两个发音人」，
而 Piper 中文**只有一个声音**）。

★ 中间 WAV 一律落 `src.paths.TMP_DIR`（D 盘），播完立刻删。
写 C 盘会被 `check_audio_env.py` 第 8 节判红，那条规则本身是对的。

## ★★ 回音：这件事必须在这里说清楚

agent 自己的声音会被自己的麦克风听见。唤醒词是「你好」之后，
**它出现在回答里是常态** —— 于是"听见自己 → 命中唤醒词 → 再回答一次"
从理论上的可能性变成了必然。

「声纹能挡住机器声」这个想法**不可靠**：声纹门槛已经放宽，
而且 TTS 经扬声器 + 麦克风之后的信道与录制时完全不同。

⇒ 所以这里对外提供 `speaking_until`（单调时钟时间戳），
hearing 那边在它之前不因为听见声音而再回答一次。**不靠声纹兜底。**
"""

import itertools
import os
import queue
import re
import subprocess
import threading
import time
import wave
from pathlib import Path

try:
    import winsound
except ImportError:                      # 非 Windows —— 让 import 不炸，
    winsound = None                      # 真要用时 speak() 会明确返回失败


# ─────────────── 配置 ───────────────

#: 本模块消费的配置键。**YAML 里那份和这份必须同名同义。**
#:
#: ★ **故意不进 `HEARING_DEFAULTS`。** 那个表由 `test_hearing_module.py`
#:   的 AST 锁看着（表里的键必须有人读，而它只解析 `src/modules/hearing.py`）
#:   —— 把输出侧的键塞进输入侧的表，那条断言**当场红**；为了让它绿就得让
#:   输出侧的配置穿过输入侧模块，方向是错的。
#:
#: ⚠️ 于是这里**没有**那把「漏列一个键 = 那个配置项静默失效」的锁
#:   （本项目为它付过学费：`asr_prompt_pass1` 漏列 → 唤醒词静默失效）。
#:   `scripts/test_speaker.py` 第 10 节把 `test_hearing_module.py` 的三件套
#:   镜像了一份放到这里 —— 源码读的键 ⊆ 本表 / 本表的键都有人读 /
#:   本表的键 YAML 里都有。
SPEAKER_DEFAULTS = {
    "voice": "",             # 空 = 内置默认（Piper 的 huayan）。值是**模型文件名**
    "rate": 0,               # 0 是常速；正数更快（映射见 `_length_scale`）
    "paragraph_break_ms": 500,   # ★「僵硬」的另一半来源：段落之间要真的停一下
}


def _cfg():
    """本模块的配置：默认值 + YAML 里 `speaker:` 那一节。

    ★ 与 `asr.py::_cfg()` 同形，只合并**表里已有的键** —— 表外的键会被
      静默丢掉，那正是"漏列一个键 = 配置项静默失效"的机理。

    ★ `src.config` **必须延迟 import**：`src/audio/__init__.py` 的职责表里
      写着这个文件「只需要标准库」，而 `test_speaker.py` 第 8 节有 AST 断言
      钉着顶层 import 的集合。`_synth_sapi()` 里那句
      `from src.paths import TMP_DIR` 就是这么写的，照它办。
    """
    from src.config import get_config

    merged = dict(SPEAKER_DEFAULTS)
    user = get_config("speaker") or {}
    for k, v in user.items():
        if k in merged and v is not None:
            merged[k] = v
    return merged

#: 合成的超时。SAPI 起一个 PowerShell 进程 + 念完，正常 1-3 秒。
#: 60 秒是"它显然卡死了"的量级，不是正常等待。
SYNTH_TIMEOUT = 60

#: 待播队列深度。**只留 1 个**：排一堆话等着念是错的 ——
#: 用户再喊一次时上一句往往已经过时了，念出来只会让对话错位。
SPEAK_QUEUE_SIZE = 1

#: 播完之后**再多算多久**的静默期。
#: 扬声器有拖尾、房间有混响、麦克风那边还有 pre_roll(300ms) 在往回抓 ——
#: 一句"念完了"之后那些声音还在空气里。1.5 秒是给这三样留的余量。
ECHO_TAIL_SECONDS = 1.5

#: 播完之后等一下再删文件/让出线程的宽限（播放器可能比时长稍晚收尾）。
PLAY_TAIL_SECONDS = 0.15

#: 念出口的**最长字符数**。回答是给眼睛写的（带列表、带强调），
#: 全念出来要几分钟。超了就从这里截断并补一个省略号 ——
#: ★ 截断这件事**计数**（`stats["truncated"]`），不静默发生。
SPEAK_MAX_CHARS = 300

_SEQ = itertools.count(1)


# ─────────────── 把给眼睛看的文字变成给耳朵听的话 ───────────────

#: 成对出现的强调符号。**成对**是关键：单独一个 `*` 可能是乘号，
#: 单独一个 `~` 可能是"大约"，一律删会把正常内容也吃掉。
_EMPHASIS = (("**", ""), ("__", ""), ("`", ""), ("*", ""), ("~~", ""))

#: 行首的 markdown 记号和列表符号 —— 念出来是"井号""减号"，纯噪音。
_LINE_HEADS = ("#", ">", "-", "*", "+", "•", "=")

#: 列表序号 `1. ` / `2、` / `10) `。**要认多位** —— 只认一位时
#: `10. 第十条` 会把「10.」整个念成「十点」（旧实现的缺口，已补）。
#: `(?!\d)` 是给小数留的：`3.5 倍` 不是列表，去掉这个前瞻会变成「3 5 倍」。
_LIST_NUM = re.compile(r"^(\d+)[.、)）](?!\d)\s*")

#: 表情符号。念出来是「笑脸」「警告标志」这类噪音，**且合成器会为它多花时间**。
#: 分段贴着 Unicode 区块写，就是为了让下一个人一眼看出**为什么是这几段**。
_EMOJI = re.compile(
    "["
    "\U0001F000-\U0001FAFF"      # 麻将/多米诺/扑克 + 表情 + 补充符号（主体）
    "\U00002600-\U000027BF"      # 杂项符号 + 装饰符号（✅ ⚠ ★）
    "\U00002B00-\U00002BFF"      # 杂项符号与箭头（⬛ ⭐）
    "\U0000FE0F"                 # 变体选择符-16（⚠️ 的那一撇）
    "\U0000200D"                 # 零宽连接符（👨👩👧 靠它拼起来）
    "]+"
)

#: 链接：[文字](http://…) → 只留文字；裸链接整段丢。
#: ★ 两条**必须排在压空白之前** —— 排后面的话删完会剩一个尾空格，
#:   而那会让现有的那几条断言红。
_LINK = re.compile(r"\[([^\]]*)\]\((?:[^)]*)\)")
_URL = re.compile(r"https?://\S+")

#: 表格行。markdown 表格的**每一行都以竖线开头**（含 `|---|---|` 那条分隔行），
#: 所以「整块丢掉」等价于「丢掉每一行以竖线开头的行」—— 不需要状态机。
_TABLE_ROW = re.compile(r"^\|.*\|?$")


def speech_text(reply, limit=SPEAK_MAX_CHARS):
    """把 agent 的回复清理成适合朗读的一段话。

    返回 `(要念的文字, 有没有被截断)`。

    ★ 它**不改变**给眼睛看的那份 —— 网页和终端里显示的仍是原样的回复。
      这里只是一份"念出来"的投影。所以它做减法不做改写：删符号、
      压空白、丢链接、丢代码与表格、丢表情，**绝不补字或改词**。

    ## ★★ 段落边界：这一条有两个硬约束，方向还不一样

    用户说的「僵硬」有一半来自这里：旧实现是 `" ".join(lines)` ——
    Markdown 的每一项、每一段念出来时**全部连成一串**，唯一剩下的断句线索
    只有原文自带的 `。，`。

    **约束一：只有空行才是段落边界。** 连续的非空行仍然用一个空格连接
    （原文一个长段落被硬换行拆开是常态，把它当成两段会让停顿到处都是）。

    **约束二：跨两遍必须幂等 —— 这条把实现方式定死了。**
    这个函数被调**两遍**（`hearing.py` 拿它填记录、`speaker.py` 拿它念），
    而今天它幂等（因为一切都压平成空格了）。一旦引入段落边界，
    第二遍就会把边界吃掉 —— **除非边界在第二遍时仍能被认出来**。
    所以输出形必须是 `\\n\\n`：跑第二遍时它还是空行。
    `test_speaker.py` 第 1 节有一条互逆断言钉着这件事。
    """
    blocks = []          # 攒好的段落（每个元素内部已压好空白）
    pending = []         # 当前段落里攒着的行
    in_code = False      # 在代码块里

    def flush():
        if pending:
            blocks.append(" ".join(pending))
            pending.clear()

    for raw in str(reply or "").splitlines():
        line = raw.strip()

        # ① 空行 = 段落边界（**唯一**的边界）
        if not line:
            flush()
            continue

        # ② 代码块：围栏行丢掉，**块里的内容也丢掉**。
        #    旧实现只丢围栏那行，于是 `print(1)` 被原样念出来 ——
        #    念一行代码对听的人毫无意义，而且读得极慢。
        if line.startswith("```"):
            flush()
            in_code = not in_code
            continue
        if in_code:
            continue

        # ③ 表格：整块丢掉（每一行都以竖线开头，见 `_TABLE_ROW`）
        if _TABLE_ROW.match(line):
            flush()
            continue

        # ④ 行首记号：反复剥，`## 标题` 剥两次。
        #    ★ `**` 要排除 —— `**强调**` 是两个星号，剥了就少一个
        #    （`_EMPHASIS` 靠成对匹配才敢删）。
        while line and line[0] in _LINE_HEADS and not line.startswith("**"):
            line = line[1:].lstrip()

        # ⑤ 列表序号：保留数字（它有信息量）、去掉点号
        line = _LIST_NUM.sub(r"\1 ", line)

        if line:
            pending.append(line)
    flush()

    out = []
    for block in blocks:
        for a, b in _EMPHASIS:
            block = block.replace(a, b)
        block = _LINK.sub(r"\1", block)
        block = _URL.sub("", block)
        block = _EMOJI.sub("", block)
        # 逐段压空白（而不是对整段文本压）—— `\n\n` 就是靠这一步活下来的
        block = re.sub(r"\s+", " ", block).strip()
        if block:
            out.append(block)

    text = "\n\n".join(out)

    truncated = len(text) > limit
    if truncated:
        text = text[:limit].rstrip() + "…"
    return text, truncated


# ─────────────── 合成 ───────────────

def synth_script():
    """`_speak.ps1` 的路径。单独一个函数是为了让测试能一眼量到它存在。"""
    return Path(__file__).resolve().parent / "_speak.ps1"


def synth_pcm(text, voice=None, rate=0, name=None, timeout=SYNTH_TIMEOUT):
    """合成成 **int16 PCM**（16k 单声道），读完即删。

    给测试夹具用的那条路（`scripts/_tts.py` 转交给它）。
    返回 `(np.ndarray[int16] | None, 说明)`。

    ## ★ 它走 SAPI，**不走 Piper** —— 这不是遗漏

    生产侧（`speak()`）已经换成 Piper 了，夹具**仍然留在 SAPI**，
    因为夹具要的东西是 Piper 给不了的：

    `test_voiceprint.py` 的「两个发音人」是拿 **`Microsoft Huihui Desktop`
    （中文女声）+ `Microsoft David Desktop`（英文男声）** 合成的 ——
    它靠的是 SAPI 那**一整池**音色。而 **Piper 中文只有一个声音（huayan）**，
    换过去两边会变成同一个人，「异人相似度」那组断言会**整体失效**
    （不报错，只是所有分数都变成同人）。

    ⇒ 顺带得到一个更好的性质：**这 7 个夹具脚本的数字一个都不会动**，
      换引擎的回归面缩到零。`voice=` 在这里是 **SAPI 声音名**。

    ⚠️ 代价照实记下：夹具是 SAPI、生产是 Piper，**两者不再是同一个参照物**。
      这恰好加重了 `config/default.yaml` 里那条警告 —— 声纹阈值
      （`voice_match_threshold` / `voice_fuzzy_threshold`）**必须用真人录音标定**，
      拿任何一种合成音标的都不算数。
    """
    import numpy as np

    path, _seconds, why = _synth_sapi(text, voice=voice, rate=rate,
                                      name=name, timeout=timeout)
    if path is None:
        return None, why
    try:
        with wave.open(str(path)) as w:
            rate_hz = w.getframerate()
            channels = w.getnchannels()
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    finally:
        _unlink(path)

    if rate_hz != 16000 or channels != 1:
        return None, f"夹具格式不对：{rate_hz}Hz {channels}声道"
    return pcm, f"{len(pcm)} 采样点 = {len(pcm) / 16000:.2f}s"


# ── 第一层：Piper ──

#: 中文模型文件名。**只有女声** —— 这是本方案的边界，不是遗漏：
#: `zh_CN-huayan-medium` 是 Piper 上唯一的中文 medium 模型。
PIPER_MODEL_NAME = "zh_CN-huayan-medium.onnx"

_PIPER_LOCK = threading.Lock()
_PIPER_VOICE = None


def piper_dir():
    """模型落点：`paths.MODELS_DIR` / piper —— 也就是 **D 盘**。

    C 盘只剩约 11GB，63MB 的模型+espeak 数据一律不许往那儿放。
    """
    from src.paths import MODELS_DIR

    return MODELS_DIR / "piper"


def piper_model():
    """模型文件的路径。配置文件是它的名字后面直接接 `.json`（不是换后缀）。"""
    return piper_dir() / PIPER_MODEL_NAME


def piper_ready():
    """模型和它的配置都在吗。

    ★ **只查文件在不在，不加载它** —— `status()` 会被网页每 2 秒拉一次，
      而加载要 1 秒。这里必须是廉价的。
    """
    model = piper_model()
    return model.is_file() and Path(str(model) + ".json").is_file()


def _length_scale(rate):
    """SAPI 的 `-Rate`（-10..10）→ Piper 的 `length_scale`（**<1 更快**）。

    两个刻度的方向是**反的**，所以这里必须换算，不能直接传。
    0.05 一步：rate=+10 就是 0.5（快一倍），rate=-10 是 1.5（慢一半）。
    夹在 [0.5, 2.0] —— 超出这个区间出来的声音已经不是"慢"而是"坏"了。
    """
    return max(0.5, min(2.0, 1.0 - 0.05 * float(rate or 0)))


def _piper_voice():
    """加载一次，之后复用。**(模型加载实测 1.03 秒)**"""
    global _PIPER_VOICE
    with _PIPER_LOCK:
        if _PIPER_VOICE is None:
            from piper import PiperVoice

            # ★ `download_dir` **必须显式传**。它的默认值是 `Path.cwd()`
            #   （`voice.py:163`），不传的话 Piper 会把 g2pW 之类的东西下到
            #   **启动目录**去 —— 用户在哪个目录双击，东西就落在哪。
            #   `paths.py` 的文件头为同一种漂移写过警告。
            # ★ `use_cuda=False`：显存全留给 qwen3.5:9b。
            _PIPER_VOICE = PiperVoice.load(piper_model(),
                                           download_dir=piper_dir(),
                                           use_cuda=False)
        return _PIPER_VOICE


def _paragraphs(text):
    """按 **空行** 切成段落（`speech_text()` 的约定，这里是唯一的消费者）。

    连续的空行只算一个边界；全是空白时返回空表。
    """
    parts = [p.strip() for p in str(text or "").split("\n\n")]
    return [p for p in parts if p]


def _concat_wav(out, parts, rate_hz, width, channels, break_ms):
    """把若干段 int16 音频按 `break_ms` 的静音拼成一个 WAV。

    ★ **两个后端共用这一个实现**（Piper 逐段合成、SAPI 逐段合成）。
      段落这件事只有一处约定（`\\n\\n`），拼接也只有一处实现 ——
      「同一份东西写两遍就会漂移」。

    ★ 格式**从调用方传进来**，是从真实文件里读到的，不是写死的常数。
      （`44 字节头 / 32000 字节每秒` 那种假设已经踩过：WinRT 写出来的
      WAV 头实测是 46 字节。采样率也一样 —— Piper 是 22050，SAPI 是 16000。）
    """
    gap = (b"\x00" * max(0, int(rate_hz * break_ms / 1000.0))
           * width * channels)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate_hz)
        for i, data in enumerate(parts):
            if i and gap:
                w.writeframes(gap)
            w.writeframes(data)


def _read_wav(path):
    """读回 `(帧字节, 采样率, 每样本字节数, 声道数)`。"""
    with wave.open(str(path)) as w:
        return (w.readframes(w.getnframes()), w.getframerate(),
                w.getsampwidth(), w.getnchannels())


def _synth_piper(text, voice=None, rate=0, break_ms=None, name=None):
    """Piper 合成到 `TMP_DIR` 下的一个 WAV。

    ## 段落停顿是**拼**出来的

    Piper 的 Python API 不吃 SSML（它按句切分、内部自己决定句间停顿），
    所以 `speech_text()` 产出的 `\\n\\n` 在这里落地成：逐段合成 →
    段间插 `paragraph_break_ms` 的静音 → 拼成一个 WAV。

    ★ 拼接用标准库 `wave`，**格式从第一个 chunk 上问**，不写死
      `44 字节头 / 32000 字节每秒` 这种常数 —— 那种假设已经踩过
      （实测 WinRT 写出来的 WAV 头是 46 字节，不是 44）。
      采样率也一样：Piper huayan 是 **22050Hz**，SAPI 是 16000Hz。
    """
    from src.paths import TMP_DIR

    if break_ms is None:
        break_ms = _cfg()["paragraph_break_ms"]

    model = str(voice or "").strip() or PIPER_MODEL_NAME
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    out = TMP_DIR / (name or f"pma_speak_{os.getpid()}_{next(_SEQ)}.wav")

    try:
        from piper import SynthesisConfig

        engine = _piper_voice() if model == PIPER_MODEL_NAME else _load_other(model)
        syn = SynthesisConfig(length_scale=_length_scale(rate))

        # ★ 逐段合成。空段已经在 `_paragraphs()` 里滤掉了 ——
        #   连续的三个换行会切出一个空段，而空段过一遍 phonemize 是白花的钱。
        paras = _paragraphs(text)
        if not paras:
            return None, 0.0, "没有可念的内容"

        got = []
        for para in paras:
            chunks = list(engine.synthesize(para, syn_config=syn))
            if chunks:
                got.append(chunks)
        if not got:
            return None, 0.0, "Piper 没产出音频"

        head = got[0][0]
        _concat_wav(out,
                    [b"".join(c.audio_int16_bytes for c in chunks)
                     for chunks in got],
                    head.sample_rate, head.sample_width,
                    head.sample_channels, break_ms)

        # ★ 时长**读 WAV 头算**，不拿字节数除一个写死的速率 ——
        #   回声窗口的宽度直接建在这个数上，算错会让它挡不住自己的声音。
        with wave.open(str(out)) as w:
            seconds = w.getnframes() / float(w.getframerate() or 22050)
    except Exception as e:
        _unlink(out)
        return None, 0.0, f"{type(e).__name__}: {e}"

    if seconds <= 0:
        _unlink(out)
        return None, 0.0, "合成出来的音频是空的"
    return out, seconds, f"piper {seconds:.2f}s"


def _load_other(model):
    """配置里指定了别的 Piper 模型时用它。

    ★ 单独一个函数是为了让「默认模型」那条路**不经过它** ——
      默认模型走的是模块级缓存的那一个，不该因为配置里写了别的名字
      就去动缓存。
    """
    from piper import PiperVoice

    return PiperVoice.load(piper_dir() / model, download_dir=piper_dir(),
                           use_cuda=False)


# ── 第二层：Windows 自带的 System.Speech ──

def _synth_sapi(text, voice=None, rate=0, name=None, timeout=SYNTH_TIMEOUT,
                break_ms=None):
    """`_speak.ps1`（SAPI / System.Speech）合成到 `TMP_DIR` 下的一个 WAV。

    **文件留给调用方**。返回 `(Path | None, 秒数, 说明)`。失败时第一项是 None。

    ★ 保留它**不是为了兼容**，是为了「说不出话比音色难听严重得多」：
      Piper 的模型缺失 / 损坏 / 被杀软删掉时，这条路还在。
      `test_speaker.py` 里那条"失败文案里有 SAPI"的断言守的就是它。

    ★ 段落停顿**在退路上同样成立**：逐段合成、再用 `_concat_wav()` 拼起来
      —— 和 Piper 走的是**同一份拼接实现**。这样"最值钱的那项收益"
      （段落之间有呼吸）**不依赖 Piper 是否存在**，掉的是音色不是节奏。

      ⇒ 代价是退路上 N 段要起 N 个 PowerShell 进程（实测每句 1–3 秒）。
        这是**降级模式**的代价，不是常态 —— 常态走 Piper。
      ⇒ 也正因为走逐段拼接，**不需要**给 `_speak.ps1` 加 SSML：那条路要
        把一整篇 XML 塞过命令行参数（里面有引号）、还要自己做转义，
        而转义漏一个 `&` 的后果是**一句话都不念**。少一个能静默坏掉的东西。

    ⚠️ 这里 `voice=` 是 **SAPI 声音名**（`Microsoft Huihui Desktop` 之类），
      与 `synthesize()` / `_synth_piper()` 的 `voice=`（Piper 模型文件名）
      **不是一回事**。两个后端各自的名字空间不同，这是没办法的事情，
      所以 `synthesize()` **从不**把这个参数转发下来。
    """
    from src.paths import TMP_DIR

    script = synth_script()
    if not script.is_file():
        return None, 0.0, f"缺 {script.name}"

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    out = TMP_DIR / (name or f"pma_speak_{os.getpid()}_{next(_SEQ)}.wav")

    paras = _paragraphs(text) or [str(text or "").strip()]
    # ★ 只有**多段且真的要停**时才走拼接 —— 单段是夹具的常态
    #   （`synth_pcm` 的文本里没有空行），那条路上产物一个字节都不多动。
    split = len(paras) > 1 and bool(break_ms)
    pieces = [out if not split else
              out.with_name(f"{out.stem}_p{i}{out.suffix}")
              for i in range(len(paras))]

    try:
        for para, piece in zip(paras, pieces):
            cmd = ["powershell", "-NoProfile", "-File", str(script),
                   "-Out", str(piece), "-Text", para, "-Rate", str(int(rate))]
            if voice:
                cmd += ["-Voice", str(voice)]
            # ★ `encoding` / `errors` 不能省 —— 这条是踩过的：
            #   只写 `text=True` 时 Python 用**区域编码**（这台机器是 GBK）去解
            #   PowerShell 的 stdout/stderr，而它吐的是 UTF-8。一有对不上的字节就抛
            #   `UnicodeDecodeError`，被下面这个 except 接住，于是**合成明明成功了
            #   却返回失败**，看起来像 SAPI 坏了。`errors="replace"` 而不是 strict：
            #   这两个流只用在失败时那句提示里，为一段诊断文字丢掉整段真语音不划算。
            r = subprocess.run(cmd, capture_output=True, text=True,
                               encoding="utf-8", errors="replace",
                               timeout=timeout)
            if r.returncode != 0 or not piece.is_file():
                return None, 0.0, (f"SAPI 合成失败"
                                   f"（{(r.stderr or '').strip()[:80]}）")

        if split:
            head = _read_wav(pieces[0])
            _concat_wav(out, [_read_wav(p)[0] for p in pieces],
                        head[1], head[2], head[3], break_ms)

        # ★ 时长**读 WAV 头算**（采样率也从文件里问，不写死 16000）
        with wave.open(str(out)) as w:
            seconds = w.getnframes() / float(w.getframerate() or 16000)
    except Exception as e:
        _unlink(out)
        return None, 0.0, f"{type(e).__name__}: {e}"
    finally:
        # 逐段拼出来的那些中间文件**立刻删**（它们在 TMP_DIR 里，
        # 但 TMP_DIR 不是垃圾桶；而 `out` 是要留给调用方的，不能碰）
        for piece in pieces:
            if piece != out:
                _unlink(piece)

    if seconds <= 0:
        _unlink(out)
        return None, 0.0, "合成出来的音频是空的"
    return out, seconds, f"{seconds:.2f}s"


# ── 对外：分层 ──

def synthesize(text, voice=None, rate=0, name=None, timeout=SYNTH_TIMEOUT):
    """合成到 `TMP_DIR` 下的一个 WAV，**文件留给调用方**。

    返回 `(Path | None, 秒数, 说明)`。失败时第一项是 None。

    ★ 分层：Piper 优先，不行就回落 SAPI。`voice` 是 **Piper 模型文件名**
      （空 = 内置默认），**不转发给 SAPI** —— 两层的名字空间不同。
    """
    c = _cfg()
    if piper_ready():
        path, seconds, why = _synth_piper(text, voice=voice, rate=rate,
                                          break_ms=c["paragraph_break_ms"],
                                          name=name)
        if path is not None:
            return path, seconds, why
        # ★ 回落这件事**要留痕**。静默回落的表现是"音色自己变回去了"，
        #   而用户没有任何地方能看出为什么。
        print(f"  ⚠️  Piper 合成失败（{why}），改用 SAPI")
    return _synth_sapi(text, rate=rate, name=name, timeout=timeout,
                       break_ms=c["paragraph_break_ms"])


def _unlink(path):
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass


# ─────────────── 播放 ───────────────

class SpeakerService:
    """进程内的扬声器。**全进程只有这一个在碰输出设备。**

    `speak()` 立刻返回，真正的合成 + 播放跑在一条 daemon 线程上 ——
    调用方（`hearing-infer` 那条线）一毫秒都不该被占住。
    """

    def __init__(self):
        self._q = queue.Queue(maxsize=SPEAK_QUEUE_SIZE)
        self._lock = threading.Lock()
        self._thread = None
        self._speaking_until = 0.0
        # ★ `_state` 那一格是**补上去的**，它补的是一个真洞：
        #   合成一句要 1.3 秒，而那段时间里 worker 已经把活儿从队列里取走了 ——
        #   于是"队列空 + speaking_until 是 0"这两件事同时成立，
        #   从外面看它就是**什么都没干**。实测形状：diag 读到
        #   `spoken=0  queue=0  speaking_left=0.00`，然后报告"播完了"，
        #   而声音其实一秒钟之后才出来。
        #   ⇒ 光有队列长度不够，"正在合成"必须是一个**说得出名字的状态**。
        self._state = "idle"          # idle / synth / speak
        self._last_text = ""
        self._last_error = ""
        self._stats = {"spoken": 0, "failed": 0, "dropped": 0,
                       "truncated": 0, "chars": 0, "stopped": 0}

    # ── 对外 ──

    def speak(self, text):
        """把一句话排进播放队列，**立刻返回**。

        Returns: bool —— 排队成功 / 被丢弃（队列满了，上一句还在念）
        """
        if winsound is None:
            self._last_error = "这台机器上没有 winsound（非 Windows）"
            self._stats["failed"] += 1
            return False
        text = str(text or "").strip()
        if not text:
            return False
        self._ensure_thread()
        try:
            self._q.put_nowait(text)
        except queue.Full:
            # ★ 不阻塞、不堆积。队列满 = 上一句还在念，这一句**没有出口** ——
            #   这件事必须计数，不能静默丢。用户会看到"它没理我"，
            #   而那个现象要有地方可查。
            self._stats["dropped"] += 1
            return False
        return True

    def stop(self):
        """打断当前这一句，并清空还没念的。"""
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        if winsound is not None:
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass
        with self._lock:
            self._speaking_until = time.monotonic()
        self._stats["stopped"] += 1

    @property
    def speaking_until(self):
        """单调时钟时间戳：在这个时刻之前，**不要把听到的声音当回事**。

        `time.monotonic()` 比的是它。0.0 表示没在说（也没说过）。
        """
        with self._lock:
            return self._speaking_until

    @property
    def busy(self):
        """还有活没干完：队列里有、或者正在合成/正在念。

        ★ 它**不含**回声窗口那 1.5 秒 —— 那段时间它已经闭嘴了，
          只是声音还在空气里。把两者混起来会让"它在说话吗"这个问题
          多 1.5 秒的假阳性。
        """
        with self._lock:
            state = self._state
        return state != "idle" or not self._q.empty()

    def status(self):
        """给 `/api/state` 和 `/voice` 看的。**必须极廉价**（网页每 2 秒拉一次）。"""
        with self._lock:
            state = self._state
        left = max(0.0, self.speaking_until - time.monotonic())
        return {
            "available": winsound is not None,
            "state": state,                 # idle / synth / speak
            # ★ 实际会用哪个合成器。**不给出来会骗人**：换到 Piper 之后，
            #   诊断脚本照着 System.Speech 去枚举音色，就会在"用 Piper 说话"
            #   的同时报告「中文只有一个 Huihui」—— 一个指向不成立的东西的读数。
            "engine": "piper" if piper_ready() else "sapi",
            "busy": self.busy,
            "queue": self._q.qsize(),
            "speaking_left": round(left, 2),
            "last_text": self._last_text,
            "last_error": self._last_error,
            "stats": dict(self._stats),
        }

    # ── 内部 ──

    def _ensure_thread(self):
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._loop, name="speaker", daemon=True)
                self._thread.start()

    def _loop(self):
        while True:
            text = self._q.get()
            try:
                self._say_once(text)
            except Exception as e:
                # 说错话不是致命错误（用户的提问还在、记忆里也记着），
                # 所以这里**吞掉异常继续循环** —— 但留痕，不静默。
                self._stats["failed"] += 1
                self._last_error = f"{type(e).__name__}: {e}"
                print(f"  ⚠️  语音回答失败：{self._last_error}")
            finally:
                # ★ 无论走哪条路都要回到 idle —— 卡在 synth/speak 上
                #   会让 `busy` 永远为真，而那会让上层（回声防护、状态显示）
                #   一直以为它在说话。
                with self._lock:
                    self._state = "idle"

    def _set_state(self, state):
        with self._lock:
            self._state = state

    def _say_once(self, text):
        spoken, truncated = speech_text(text)
        if truncated:
            self._stats["truncated"] += 1
        if not spoken:
            return

        self._set_state("synth")
        # ★ 音色和语速从 `speaker:` 那一节读，**不写死在这里** ——
        #   写死的话"想换个音色"就得改代码，而配置项存在的意义正是这个。
        c = _cfg()
        path, seconds, why = synthesize(spoken, voice=(c["voice"] or None),
                                        rate=c["rate"])
        if path is None:
            raise RuntimeError(why)

        self._last_text = spoken
        try:
            self._set_state("speak")
            # ★ 回声窗口**在开播之前**就设好 —— 顺序在这里是有意义的，
            #   不能挪到 PlaySound 后面：
            #   · 放在后面的话，"开播那一瞬间"它是 0.0，闸门是开着的。
            #     那个窗口只有微秒宽（这里紧接着就设了），所以实际拦不住
            #     任何东西就成了一个说不出口的侥幸 —— 而这段注释会写着
            #     「在开播之前就设好」，读代码的人照着它去推理是会错的。
            #     `scripts/test_speaker.py` 第 2 节就是拿一个 observer
            #     在 PlaySound **被调用的那一刻**读这个值，把这句顺序钉住。
            with self._lock:
                self._speaking_until = (time.monotonic() + seconds
                                        + ECHO_TAIL_SECONDS)
            # SND_ASYNC：立刻返回，声音在后台播；不需要这个进程守着。
            winsound.PlaySound(str(path),
                               winsound.SND_FILENAME | winsound.SND_ASYNC)
            self._stats["spoken"] += 1
            self._stats["chars"] += len(spoken)
            print(f"  🔊 回答（{seconds:.1f}s）：{spoken[:40]}"
                  + ("…" if len(spoken) > 40 else ""))
            time.sleep(seconds + PLAY_TAIL_SECONDS)
        finally:
            # 播完了才删 —— 文件得活到播完为止。
            # ★ 这里**故意不把 `_speaking_until` 清零**：回声窗口要活到
            #   它自己过期为止（拖尾 + 混响 + 麦克风的 pre_roll 都还在后面）。
            #   清零会让"它刚说完、尾音还在空气里"的那两秒失去保护。
            _unlink(path)


#: 全进程唯一的那一个。**不要自己 new** —— 两个实例会同时抢扬声器。
speaker = SpeakerService()
