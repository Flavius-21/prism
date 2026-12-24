"""听觉模块 - 常驻麦克风：听见 → 认出 → 转写 → 判断是不是在叫我

**本文件的心脏和 `vision.py` 是同一条**：所有判断都在这里完成，绝不过 LLM。
「这一段是谁说的、有没有叫机器、要不要写进记忆」全是本地工具的活 ——
让模型从模糊的话里猜，正是项目硬原则禁止的语义归类。

## 三条线程，缺一不可

| 线程 | 职责 | 阻塞在 |
|---|---|---|
| `hearing-capture` | 出队 → silero 概率 → 切段 → 段投进推理队列 | `lease.read_chunk(0.5)` |
| `hearing-infer` | 声纹 → 转写 → 唤醒匹配 → 写记忆 → **交接** | 推理队列 / Whisper |
| `hearing-dispatch` | `conversation.ask()` → 印出来 → 念出来 | Ollama / 队列 |

**第三条是 2026-09-14 加的**（原先交接是个空存根）。为什么它必须是**单独一条**：
`ask()` 会把 Ollama 拉满几秒，而 `hearing-infer` 是**单飞**的 —— 那几秒里
你喊醒它之后再说的第二句会被 `INFER_QUEUE_SIZE=2` 丢掉。换句话说，
"接上对话"这件事如果做在推理线程上，代价是**它接上之后就不听你说话了**。

**为什么必须拆开**（这是本模块最硬的结构约束）：Whisper 转写一段 3 秒的话要
0.5–3 秒。转写若跑在采集线程上，那几秒里没人 `read_chunk()`，租约队列（3.2 秒深）
会被填满，之后读到的**全是陈年音频** —— 用户说完话 10 秒后才出文字，延迟随说话量累积。
这不是"慢"，是喂进去的是旧数据。与视觉那轮「JPEG 编码跑在读帧线程上」同一条教训。

★ 读线程**绝不能 sleep** —— `stream.read()` 自己就是节拍器。见 `microphone.py` 文件头。

## 唤醒词是闸门 —— 写事件只有三条路径

| 情况 | 写什么 |
|---|---|
| 唤醒词**未命中** | **什么都不写**（绝大多数语音走这条路） |
| 唤醒词命中 **且** 声纹 = 你 | `voice_command`（记下你说了什么） |
| 唤醒词命中 **但** 声纹 ≠ 你 | `person_unknown`，level=warning |

日常闲聊根本不进库，所以视觉那轮最凶的「刷屏」风险在这里天然被压住。

## ★ 两处我明确偏离了方案，都写在这里

### 一、pass1 被幻觉过滤清空时不跑 pass2（详见 `asr.py` 文件头）

方案字面是"pass1 未命中就跑 pass2"，而"被清空"也算未命中。**不跑。**
在"模型说这段没有人说话"的音频上再加唤醒词提示，不是补救，是**诱导它编出唤醒词**。
而误唤醒是本模块唯一危险的那一侧。

### 二、非本人的段**只跑一遍**（pass1），不跑针对唤醒词的 pass2

方案的「风险 4」一栏写着"未知说话人根本不转写（省掉最大的一块）"，
而方案的「三条路径」表要求"陌生人喊唤醒词"要能写成 `person_unknown` ——
**两条不能同时成立**：不转写就永远不知道他喊了没有。

取舍如下，两边各让一步：

- **还是要转写**（否则"有人冒充叫我"这条警告永远不会有，而它正是用户
  「别人说唤醒词无效」那个决定里"想看得见"的那一半）
- **但只跑 pass1**：pass1 单独就有 9/12 的唤醒词召回，pass2 只补 3/12；
  更要紧的是 **pass2 是"诱导解码器吐出唤醒词"的那一遍**，
  把它跑在别人的音频/电视上，正好放大"在噪声上编出唤醒词"这个失败模式

代价：陌生人喊唤醒词约有 1/4 的概率漏记一条 warning。这是**漏记一条警告**，
不是误触发（不触发这件事由声纹闸门独立保证，与转不转写无关）。
与"在电视上编出唤醒词"相比，这笔买卖划算。

## ★ 身份判不出来时，什么都不做 —— 本轮的安全底线

`decide()` 可能给不出身份，三种情形要分开：

| 情形 | 处理 | 为什么 |
|---|---|---|
| 净语音 < `min_verify_seconds` | **不做身份判定，不触发任何东西** | 判不了身份就不能当作本人（安全）；也不能记成陌生人（不知道是不是） |
| 库里一条声纹都没有（`no_enrollment`） | 转写只为让 `voice_status` 显示"听见了什么"，**不写事件** | 这不是"来了个陌生人"，是用户还没录声纹。记成陌生人等于骗人 |
| 库里的声纹是别的模型录的（`stale_model`） | 同上 | 这是"没法比"，不是"不像" |

前两种都会计数并在 `/voice status` 与网页侧栏里显出来 ——
**否则症状就是"我喊它它没反应，而日志里什么都没有"**，那是最难查的一类故障。

## 唤醒词被切段切坏时的补救：拼接

`Segmenter` 可能把「你好机器」切成两段（两个正常的短转写，日志里毫无异常）。
补救是 `wake_join_ms`：当前段没命中时，若上一段与它挨得够近、**且是同一个人说的、
且上一段自己没有命中**，就把两段转写拼起来**再判一次**（判的还是同一个严格规则，
没有放宽任何东西）。

★ 间隔按**采样位置**算（`seg.start_sample - prev.end_sample`），不是墙钟时间：
转写要花几秒，用墙钟算的话两条挨着说的短句会被算成隔了 3 秒，这条路径直接变死代码。
采样点是音频自己的时间轴，与处理快慢无关。

## 判成"模糊"也当作本人接通（2026-09-14 改）

`decide()` 的 `match` 与 `fuzzy` 现在**走同一条路**（`_process` 里 `mine` 那一行）：
都写 `voice_command`、都接通对话，靠 `extra["voice_status"]` 区分。改之前只有
`match` 算本人，于是**模糊带里的本人会被走成路径 3** —— 记一条"有人冒充机器"
的警告，然后什么也不做。用户报的「它更多的时候识别我的身份是模糊的」
+「我问它它也不会回答我」合起来就是这个形状。

代价写在 `_process` 那一行上：模糊带里的**别人**现在也会被接通。

## ★ 回音自激：唤醒词改短之后它变成必然

机器自己的声音被麦克风听见 → 转写 → 命中唤醒词 → 又回答，一圈一圈。
唤醒词是「你好」之后这不是理论风险 —— 「你好」在回答里出现是常态，
而**声纹挡不住它**（TTS 经扬声器+麦克风的信道与录制时完全不同）。

两道独立的防护，缺一不可：

- `speaker.speaking_until`：它出声期间 + 尾音 1.5 秒内不接通（`_in_self_echo`）
- `wake_cooldown_seconds`（5 秒）：只盖得住回答的前 5 秒 —— 长回答会漏，
  所以上面那道是**独立的一道**，不是它的重复

被压住的那些**照样写进记忆**（`extra["self_echo"]=True`）："它把自己叫醒了"
必须查得到，不能静默丢弃。
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections import deque

from src.config import get_config
from src.memory.store import store
from src.modules.base import Module
from src.modules.microphone import microphone

#: 推理队列深度（段数）。**满了丢最旧**，和租约队列同一条规矩：
#: 消费者（Whisper）慢不能把采集也拖慢，否则丢的是音频连续性。
#:
#: 2 而不是更大：这一层的意义是"手头这段处理完就接下一段"。
#: 堆到 5 段意味着用户说完话要等 5 段才轮到自己那句，而**旧的那句早就不重要了**。
INFER_QUEUE_SIZE = 2

#: 陌生人声纹池上限。每条 256 维 float32 ≈ 1KB，50 条约 50KB。
#: 与 vision 的 `MAX_UNKNOWN_POOL` 同理：上界该是一个写明的常数。
MAX_UNKNOWN_POOL = 50

#: 交接队列深度。1：`conversation.ask()` 一次要几秒，这期间用户又说的那句
#: 本来就没有出口（单飞），堆着只会让它**看起来**被处理过。满了就计数丢弃。
DISPATCH_QUEUE_SIZE = 1

#: `stop()` 等 `hearing-dispatch` 的上限（秒）。**必须比 `stop(timeout=5.0)`
#: 大**：那条线程可能正卡在 `conversation.ask()` 里等 Ollama 出结果（实测
#: 3–10 秒），用 5 秒去 join 它，每次关听觉模块都会报"线程未退出"。
DISPATCH_JOIN_SECONDS = 20.0

#: 界面/工具里保留的"最近听到"条数
RECENT_KEEP = 20

#: 逐帧耗时的滑动窗口。600 帧 × 32ms ≈ 19 秒，够算 p95
FRAME_WINDOW = 600

#: 本模块自己消费的配置键。**YAML 里那份和这份必须同名同义** ——
#: 切段/声纹/转写的键各自归 `segmenter.py` / `voiceprint.py` / `asr.py` 读，
#: 这里只列本模块直接用的那些。
#:
#: ★★ `_cfg()` 会把**不在这份表里的键丢掉**（`if k in merged`）。所以漏列一个键
#:   不是"少了个默认值"，是**那个配置项彻底失效**，而且不报错：
#:   `asr_prompt_pass1` 就漏过一次 —— 于是「以下是普通话的句子。」从来没被传给
#:   Whisper，输出是繁体，而「機器」匹配不上「机器」，唤醒词会**静默地**时灵时不灵。
#:   `test_hearing_module.py` 第 6 节有一条断言专门扫这个（源码里读了哪些键
#:   就必须在这份表里），以后加键漏了会立刻红。
HEARING_DEFAULTS = {
    "min_asr_segment_ms": 500,      # 净语音短于此**只做声纹、不送 Whisper**
    "wake_join_ms": 900,            # 相邻两段隔得比这近时可拼起来再匹配一次
    "unknown_match_threshold": 0.50,  # 声纹的类间分离度比人脸好，所以比人脸的 0.30 高
    "unknown_cooldown_seconds": 120,
    "wake_cooldown_seconds": 5.0,
    #: 单遍转写的提示词。**必须在这里**，见上面那段话 —— 它负责强制简体，
    #: 少了它唤醒词会在繁体输出上匹配不上（config/default.yaml 有实测数据）
    "asr_prompt_pass1": "以下是普通话的句子。",
    #: 只作兜底：正常情况下 pass2 的提示词现取 `wake.wake_words()`。
    #: 留着它是因为"一个键在 YAML 里存在、却没有任何代码读它"是个陷阱 ——
    #: 下一个人会以为改了它有用
    "asr_prompt_pass2": None,
    "save_clips": False,
    "save_clips_max": 200,
    "dispatch_to_agent": False,
    #: 回答要不要**念出来**。★ 只是**首次运行的默认值** ——
    #: 用户实际的选择存在 `data/hearing.json`（`paths.HEARING_PREFS`），
    #: 由下面 `voice_reply_enabled()` 现读。两条路都留着的理由：
    #: 用户删掉 `data/hearing.json` 之后，程序该回到一个说得出理由的默认，
    #: 而不是回到"没有这一项"。
    "voice_reply": True,
}


def _cfg():
    merged = dict(HEARING_DEFAULTS)
    user = get_config("hearing") or {}
    for k, v in user.items():
        if k in merged and v is not None:
            merged[k] = v
    return merged


# ─────────────── 语音回答开关（用户运行时偏好）───────────────
#
# ★ 读写的**实现**在 `src/prefs.py`（Phase 6b 搬过去的）。原来那一份的每一条
#   行为都留着：现读不缓存、坏文件不静默覆盖、坏文件只说一次。
#   搬家的理由：视觉那边要第二个一模一样的开关 —— 写两遍就会漂移。

def voice_reply_enabled():
    """回答要不要念出来？**每次现读** `data/hearing.json`。

    照抄 `wake.wake_words()` 那条"现读配置"的做法：网页勾一下立刻生效，
    不用重启听觉模块。反面教材就在本文件里 —— `self._cfg` 是 `start()` 时
    缓存的，所以任何走它的键都必须重启模块才改得动。
    这个开关是**用户在飞行中扳的**，不能是那种键。

    读不到文件（首次运行）或文件坏了 → 回落到 `HEARING_DEFAULTS`。
    坏文件**不抛异常**：一个勾选框的读数不值得让整条听觉流水线断掉。
    """
    from src.paths import HEARING_PREFS
    from src.prefs import load

    return load(HEARING_PREFS, "voice_reply", HEARING_DEFAULTS["voice_reply"])


def set_voice_reply(ok):
    """把语音回答写进 `data/hearing.json`。返回 `(ok, 说明)`。

    只动这一个键，文件里别的东西原样带回去 —— 这里将来会住进别的偏好，
    整体重写会把它们抹掉。写失败**要让调用方知道**：网页那个勾选框
    勾完立刻重画，如果写没成功而界面显示成功，用户会以为设置生效了。
    """
    from src.paths import HEARING_PREFS
    from src.prefs import save

    ok, why = save(HEARING_PREFS, "voice_reply", ok)
    if not ok:
        return False, why
    return True, ("回答会念出来" if ok else "只出文字，不出声")


class HearingModule(Module):
    """常驻听觉。听见、认出、转写、判断，结果直接写进记忆。"""

    name = "hearing"
    description = "麦克风听声辨人，唤醒词与声纹确认后写入记忆"
    #: 用户拍的板：核心能力默认开。**但本轮不进 `CORE_MODULES`** ——
    #: 那条判据是「没有它就没有交互界面」，而本轮 hearing 不接对话、不做 TTS，
    #: 打开它用户看不到任何新界面。等下一轮 TTS + dispatch 落地、
    #: 语音成为真正的交互入口时，改 `src/modules/__init__.py` 一行即可。
    default_enabled = True
    tools = ("voice_status", "voice_register")

    def __init__(self):
        self._cfg = _cfg()

        # 常驻线程
        self._threads = {}
        self._stop_event = threading.Event()
        self._started_at = None
        self._lease = None

        # ① 采集侧：silero + 切段器。**在 start() 里建，stop() 里收** ——
        #    关掉模块时 onnx session 要真的放掉（与 vision 的模型不同：
        #    视觉的模型加载要好几秒，留着划算；这两个都很小，但"关了还占着"
        #    会让 `check()` 的"不 import 重库"变成一句空话）
        self._vad = None
        self._segmenter = None
        self._frame_ms = deque(maxlen=FRAME_WINDOW)

        # ② 推理侧：声纹 + 转写。声纹的 session 同样是 start() 建 stop() 收
        self._embedder = None
        self._infer_q = queue.Queue(maxsize=INFER_QUEUE_SIZE)
        self._infer_thread = None

        #: 推理队列丢过段吗？丢了就说明音频时间轴有洞（见 _match_wake 的第 ④ 道门）
        self._audio_gap = False

        # 陌生人节流。池子是
        # [{"vec": 归一化向量, "at": ts, "n": 段数, "logged": 是否已记录}]
        # `logged` 这个标志是必需的，见 `_handle_unknown` 的说明 ——
        # 照抄 `vision.py` 的同一套（那套是拿"漏记一个陌生人"换来的）
        self._unknown_recent = []
        #: 上次写 `person_unknown` 的时刻。**这是时间下限，不是统计量**
        self._last_unknown_at = None
        #: 上次**被接受**的唤醒时刻。见 `_check_wake_cooldown` 的说明
        self._last_wake_at = None

        # 最近听到的若干段（给工具/网页看，也给拼接用）
        self._recent = deque(maxlen=RECENT_KEEP)
        self._recent_lock = threading.Lock()

        # ③ 交接侧：把"回答"这件事从 hearing-infer 上摘出去。见 _dispatch_to_agent。
        #    maxsize=1 **是有意的**：忙的时候多说的那句没有出口，那件事必须计数
        #    （`dispatch_dropped`）而不是排队堆起来 —— 堆到第 5 句时你早就不关心了。
        self._dispatch_q = queue.Queue(maxsize=DISPATCH_QUEUE_SIZE)
        self._dispatch_thread = None
        #: 最近几轮回答。网页轮询 `/api/state` 靠它的 `at` 判断"这条我画过没有"。
        self._replies = deque(maxlen=RECENT_KEEP)
        self._reply_lock = threading.Lock()

        # 统计
        self._stats = {
            "frames": 0, "segments": 0, "commands": 0, "unknown_events": 0,
            "wake_near_miss": 0, "skipped_short": 0, "no_identity": 0,
            "unidentified": 0, "dropped_segments": 0, "wake_suppressed": 0,
            "no_enrollment": 0, "errors": 0, "clips": 0,
            # 交接侧（2026-09-14）
            "dispatched": 0, "dispatch_dropped": 0, "dispatch_errors": 0,
            "self_echo": 0, "spoken": 0, "speak_dropped": 0,
        }
        self._near_misses = deque(maxlen=RECENT_KEEP)

    # ─────────────── 依赖检查 ───────────────

    @staticmethod
    def check():
        """检查依赖与模型是否齐备。**不 import 重库、不碰设备、不读音频。**

        ★ 这一条要求比 vision 那条更硬：`manager.list_modules()` 每 2 秒
          会把每个模块的 `check()` 和 `status()` 各调一次（网页 `/api/state`），
          所以这里必须廉价到"随便调"。一条 `PyAudio()` 都不许有 ——
          那会每 2 秒抢一次设备，正是 `microphone.py` 文件头要消灭的东西。
        """
        import importlib.util
        from pathlib import Path

        from src.paths import SILERO_VAD_ONNX, VOICEPRINT_DIR, WHISPER_DIR

        missing = []
        for mod, why in (
            ("numpy", "numpy"),
            ("onnxruntime", "onnxruntime"),
            ("pyaudio", "pyaudio"),
            ("faster_whisper", "faster-whisper"),
        ):
            if importlib.util.find_spec(mod) is None:
                missing.append(why)
        if missing:
            return False, "缺少依赖: " + "、".join(missing)

        if not Path(SILERO_VAD_ONNX).is_file():
            return False, (f"VAD 模型未就位: {SILERO_VAD_ONNX}\n"
                           f"　　请先运行 scripts/check_audio_env.py 排查")

        # ★ 声纹没选型就**拒绝启动**，绝不降级。降级的后果是"谁都能唤醒"，
        #   等于把用户"别人说唤醒词无效"那个决定静默废掉 —— 不报错的那种废掉。
        c = _cfg()
        name = str((get_config("hearing") or {}).get("voiceprint_model") or "").strip()
        if not name:
            return False, ("`voiceprint_model` 是空的 —— **没有选型就不启动**。"
                           "降级成「不校验声纹」等于让任何人都能唤醒它。"
                           "请先跑 scripts/diag_voiceprint.py 定选型")
        if not (Path(VOICEPRINT_DIR) / name).is_file():
            return False, (f"声纹模型未就位: {Path(VOICEPRINT_DIR) / name}\n"
                           f"　　请先运行 scripts/check_audio_env.py 排查")

        # Whisper 只查"目录在不在"，**不 import faster_whisper**（那是几百毫秒）
        from src.audio.asr import resolve_model_dir
        if resolve_model_dir() is None:
            return False, (f"Whisper 模型未就位：{WHISPER_DIR} 下找不到配置里那份\n"
                           f"　　请先运行 scripts/check_audio_env.py 第 6 节排查")

        return True, "依赖与模型齐备"

    # ─────────────── 生命周期 ───────────────

    def start(self):
        """启动：拿租约 → 起两个线程。返回 (ok, message)"""
        if self.running:
            return True, "听觉模块已在运行"
        if self._threads or self._infer_thread is not None \
                or self._dispatch_thread is not None:
            # 有线程对象但它们没在跑（采集线程异常退出过，比如设备被拔）。
            # 直接再起一套会留下一个永远空转的旧 `hearing-infer`
            # （它等的是 `_stop_event`，而那个旗子还是清的）—— 先收干净再说。
            self.stop()

        ok, msg = self.check()
        if not ok:
            return False, msg

        self._cfg = _cfg()

        # ① 租约。**不拥有设备** —— 第一个租约开、最后一个关（见 microphone.py）。
        #    这里绝不调 microphone.start()/stop()：那样 hearing 一关就会把
        #    未来环境音模块的麦克风一起带走。
        try:
            self._lease = microphone.lease("hearing")
        except Exception as e:
            return False, f"拿不到麦克风：{type(e).__name__}: {e}"

        # ② 模型。失败就把租约还回去，别留一个不工作的半启动状态
        from src.audio.segmenter import Segmenter
        from src.audio.vad import SileroVad
        from src.audio.voiceprint import SpeakerEmbedder

        try:
            self._vad = SileroVad()
            self._vad.ensure_loaded()
            self._embedder = SpeakerEmbedder()
            self._embedder.ensure_loaded()
        except Exception as e:
            self._teardown_models()
            self._release_lease()
            return False, (f"模型加载失败：{type(e).__name__}: {e}\n"
                           f"　　跑 scripts/check_audio_env.py 看是哪一份")

        self._segmenter = Segmenter()
        self._stop_event.clear()
        self._started_at = time.time()
        self._frame_ms.clear()

        self._threads["hearing-capture"] = threading.Thread(
            target=self._capture_loop, name="hearing-capture", daemon=True)
        self._infer_thread = threading.Thread(
            target=self._infer_loop, name="hearing-infer", daemon=True)
        self._dispatch_thread = threading.Thread(
            target=self._dispatch_loop, name="hearing-dispatch", daemon=True)
        for t in list(self._threads.values()) + [self._infer_thread,
                                                self._dispatch_thread]:
            t.start()

        # 一条都没有声纹时**明说**。否则症状是"我喊它它没反应，日志里什么都没有"
        n = self._enrolled_with_voice()
        if n == 0:
            print("  ⚠️  听觉已开，但库里一条声纹都没有 —— "
                  "谁都不能被认成主人，唤醒词不会触发任何事。先 /voice enroll <名字>")

        store.log_event("system_event", detail="听觉模块已启动", level="info")
        return True, f"听觉模块已启动（麦克风：{microphone.status()['device_name'] or '未知'}）"

    def stop(self, timeout=5.0):
        """停止并真正放掉租约与模型。

        ★ 顺序：先 set 停止标志 → **join 推理线程**（它可能正卡在 Whisper 里）
          → 再 join 采集线程 → 最后还租约。反过来的话，推理线程可能正在
          处理一段已经属于"已停止的世界"的音频，然后写出一条事件。
        """
        # 判据是"有没有线程对象"，不是 `running`。采集线程异常退出（设备被拔）
        # 之后 `running` 已经是 False，但 `hearing-infer` 还活着 ——
        # 照 `running` 提前返回会把它留到进程结束。
        if not self._threads and self._infer_thread is None \
                and self._dispatch_thread is None:
            self._release_lease()
            self._teardown_models()
            return True, "听觉模块未运行"

        self._stop_event.set()
        # 先把交接队列里还没动的那一条清掉 —— 停了之后再答一句是错的
        # （模块已经"不在了"，而回答会写进记忆与网页）。
        # ★ 已经在 `conversation.ask()` 里的那一轮**打断不了**，也不该打断：
        #   `ask()` 整轮持锁且会写进 `_history`，半途丢下会让对话上下文
        #   停在一个没有回答的问题上。所以 `hearing-dispatch` 用比别的线程
        #   更长的超时 —— 它可能正等着 Ollama。
        self._drain_dispatch()
        alive = []
        for t in [self._infer_thread] + list(self._threads.values()):
            if t is not None:
                t.join(timeout=timeout)
                if t.is_alive():
                    alive.append(t.name)
        if self._dispatch_thread is not None:
            self._dispatch_thread.join(timeout=max(timeout, DISPATCH_JOIN_SECONDS))
            if self._dispatch_thread.is_alive():
                alive.append(self._dispatch_thread.name)

        self._infer_thread = None
        self._dispatch_thread = None
        self._threads.clear()
        self._release_lease()
        # ★ 线程还在时**不收模型**：那个线程下一秒还会调 vad.probability()，
        #   而 `close()` 只是把 session 置空 —— 下一次调用会**重新加载**它
        #   （ensure_loaded 的语义就是这样）。白加载一次，还占着内存。
        #   留着让它自己用完更诚实：下次 start() 会用新实例覆盖这两个字段，
        #   旧的随后被回收。
        if not alive:
            self._teardown_models()
        self._started_at = None

        store.log_event("system_event", detail="听觉模块已停止", level="info")
        if alive:
            return False, (f"线程 {timeout}s 内未退出：{'、'.join(alive)}。"
                           f"麦克风租约已归还，下次启动会重新打开")
        return True, "听觉模块已停止"

    def _release_lease(self):
        """还租约。**要在 finally 里安全** —— 它自己幂等。"""
        lease, self._lease = self._lease, None
        if lease is None:
            return
        try:
            lease.close()
        except Exception:
            pass

    def _teardown_models(self):
        for obj in (self._vad, self._embedder):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        self._vad = None
        self._embedder = None
        self._segmenter = None

    @property
    def running(self):
        """**在听**吗 —— 判据是采集线程活着。

        不是"所有线程都活着"：采集线程死了就是没在听了（it 才是持有租约、
        真正读麦克风的那条），而 `hearing-infer` 可能还在把队列里的最后一段
        处理完 —— 那种半死状态报"运行中"会让用户对着一个聋了的 agent 说话。
        """
        cap = self._threads.get("hearing-capture")
        return cap is not None and cap.is_alive()

    # ─────────────── ① 采集线程 ───────────────

    def _capture_loop(self):
        lease = self._lease
        vad, seg_er = self._vad, self._segmenter
        while not self._stop_event.is_set():
            try:
                pcm = lease.read_chunk(timeout=0.5)
            except RuntimeError:
                # 租约被从底下收走（microphone.stop() 或设备断了重建）——
                # 沉默地 continue 会让这个循环永远空转（见 read_chunk 的说明）
                break
            if pcm is None:
                continue

            t0 = time.perf_counter()
            # ★ 概率在**本线程**算：silero 一帧约 1ms，32ms 的预算里绰绰有余，
            #   而它必须在采集线程上，否则切段就落后于音频了。
            prob = vad.probability(pcm)
            self._stats["frames"] += 1
            self._frame_ms.append((time.perf_counter() - t0) * 1000.0)

            seg = seg_er.push(prob, pcm)
            if seg is not None:
                self._enqueue(seg)

    def _enqueue(self, seg):
        """投进推理队列。满就丢最旧。"""
        try:
            self._infer_q.put_nowait(seg)
            return
        except queue.Full:
            pass
        try:
            self._infer_q.get_nowait()
            self._stats["dropped_segments"] += 1
        except queue.Empty:
            pass
        # ★ 丢过段 = 音频时间轴上有洞。这个旗子给 `_match_wake` 用：
        #   丢段之后那两段之间"隔着"的音频我们没看见，把它们拼起来
        #   可能拼出两句无关的话。与 silero 的"断流后必须 reset"同一条道理。
        self._audio_gap = True
        try:
            self._infer_q.put_nowait(seg)
        except queue.Full:
            self._stats["dropped_segments"] += 1

    # ─────────────── ② 推理线程 ───────────────

    def _infer_loop(self):
        while not self._stop_event.is_set():
            try:
                seg = self._infer_q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._process(seg)
            except Exception as e:
                self._stats["errors"] += 1
                if self._stats["errors"] <= 3:
                    print(f"  ⚠️  听觉处理出错: {type(e).__name__}: {e}")

    # ─────────────── 判定（本模块的心脏）───────────────

    def _process(self, seg):
        """一段语音 → 要不要写事件。**全部判断在这里，绝不过 LLM。**"""
        from src.audio import wake
        from src.audio.voiceprint import decide

        cfg = self._cfg
        now = time.time()
        self._stats["segments"] += 1

        # 取走旗子（读了就清）—— 它记的是"排队等我的这段时间里丢过段吗"。
        # 能取走是因为段是按顺序处理的：丢漏的那些正好落在这个段之前。
        gap_before, self._audio_gap = self._audio_gap, False

        net_ms = seg.speech_seconds * 1000.0
        entry = {
            "at": now,
            "seconds": round(seg.duration, 2),
            "speech_seconds": round(seg.speech_seconds, 2),
            "ratio": round(seg.speech_ratio, 3),
            "text": "", "speaker": None, "score": None, "status": None,
            "wake": False, "note": "", "gap_before": gap_before,
            "start_sample": int(seg.start_sample),
            "end_sample": int(seg.start_sample + seg.n_samples),
            "truncated": bool(seg.truncated),
        }

        # ── 闸门 1：净语音太短 ──
        # 按**净语音**算，不是段长 —— 段长永远 ≥ 796ms（pre_roll 300 + start_hits
        # 96 + end_silence 700 的窗口），按段长算这条闸门永远不可能触发。
        if net_ms < float(cfg["min_asr_segment_ms"]):
            self._stats["skipped_short"] += 1
            entry["note"] = f"净语音只有 {net_ms:.0f}ms，没转写"
            self._remember(entry)
            return

        # ── 闸门 2：声纹（★ 必须在唤醒词之前 —— 用户拍的板）──
        r = self._embedder.embed_segment(seg)

        if not r["ok"]:
            # 净语音不足 min_verify_seconds → **不做身份判定**。
            # 没身份就不触发任何东西：既不能当作本人（安全），
            # 也不能记成陌生人（不知道他是不是）。
            self._stats["no_identity"] += 1
            entry["note"] = (f"净语音 {r['speech_seconds']:.2f}s 不足"
                             f"（要 {r['min_seconds']:.1f}s），不做身份判定")
            self._remember(entry)
            return

        result = store.best_voice_match(r["vector"],
                                       model=self._embedder.model_name, top_k=3)
        verdict = decide(result, model=self._embedder.model_name)
        status = verdict["status"]
        entry["status"] = status
        entry["speaker"] = verdict["name"]
        entry["score"] = (round(verdict["score"], 3)
                          if verdict["score"] is not None else None)

        # ── 转写：只有确认是本人时才跑第二遍（见文件头第二处偏离）──
        #
        # ★★ 2026-09-14：这里原来是 `status == "match"`。改的是**判据的宽度**，
        #    不是哪一行 if —— `mine` 这个旗子在本函数里管三件事（跑不跑 pass2、
        #    走不走路径 3、接通不接通对话），所以改它一处，三件事一起动，
        #    这正是这里想要的。
        #
        #    为什么把 `fuzzy` 也算成"我"：用户的验收原话是「它更多的时候识别
        #    我的身份是模糊的」+「我问它问题它也不会回答我」—— 这两句合起来
        #    就是一个具体形状：**判成 fuzzy → 走路径 3（记一条"有人冒充"的
        #    警告）→ 不接通 → 没声**。也就是说，模糊带里的**本人**被当成了
        #    陌生人记进记忆。这比"不回答"更糟，它是错的。
        #
        #    代价（诚实记下）：模糊带里的**别人**现在会被当成本人接通。
        #    这是"用一段不确定的音频做身份判定"这件事本身的价格，不是实现
        #    缺陷。它被两件事压住：模糊带的**下沿**是 `voice_fuzzy_threshold`
        #    （0.45，实测异人 cos 约 0.32，离它很远），而每条命令都带着
        #    `extra["voice_status"]`，所以"它当初是凭什么认的我"在记忆里查得到。
        mine = status in ("match", "fuzzy")
        text, asr_info = self._transcribe(seg, two_pass=mine)
        entry["text"] = text
        entry["asr_seconds"] = asr_info.get("seconds")
        entry["asr_pass"] = asr_info.get("pass")

        if status in ("no_enrollment", "stale_model"):
            # 不是"来了个陌生人"，是**没法比**。写成 person_unknown 就是骗人。
            # 但要计数并留痕：否则症状是"我喊它它没反应，而日志里什么都没有"
            self._stats["unidentified"] += 1
            if status == "no_enrollment":
                self._stats["no_enrollment"] += 1
            entry["note"] = verdict["reason"]
            self._remember(entry)
            return

        # ── 唤醒词匹配（含"拼接相邻两段"的补救）──
        m, joined = self._match_wake(text, seg, verdict["name"], entry)
        entry["wake"] = bool(m["hit"])
        if joined:
            entry["note"] = (entry["note"] + " " if entry["note"] else "") + \
                            f"（与上一段拼起来才命中，隔 {joined['gap_ms']:.0f}ms）"

        if not m["hit"]:
            # ── 路径 1：绝大多数语音走这里 —— **什么都不写** ──
            # near-miss 只计数，绝不触发任何东西（见 wake.miss_hint）
            if wake.miss_hint(text):
                self._stats["wake_near_miss"] += 1
                self._near_misses.append({
                    "at": now, "text": text[:80],
                    "speaker": verdict["name"], "status": status,
                })
            self._remember(entry)
            return

        if not mine:
            # ── 路径 3：有人喊了唤醒词，但**不是本人** ──
            self._handle_unknown(seg, verdict, r["vector"], now, entry)
            self._remember(entry)
            return

        # ── 路径 2：本人且命中唤醒词 ──
        self._emit_command(seg, m, text, verdict, asr_info, now, entry,
                           joined=joined)
        self._remember(entry)

    def _transcribe(self, seg, *, two_pass):
        """段 → 文字。失败一律降级成空串（转不出来不该让整条流水线断掉）。

        用的是**全局共享的** `asr` 单例 —— 每次 `WhisperModel()` 是
        `vision_tools.py` 文件头列的第一宗罪，而 Whisper base 加载要 1–2 秒。
        """
        from src.audio import wake
        from src.audio.asr import asr

        try:
            if two_pass:
                # ★ pass2 的提示词现取**当前**唤醒词，不用配置里那份 ——
                #   那一份是同一件事的第二个副本，用户 `/voice wake` 改过之后
                #   它就过期了，而过期的表现是"一直偏置解码器去认旧词"，
                #   不报错，只是新唤醒词的第二遍召回悄悄掉回去。
                words = wake.wake_words()
                r = asr.transcribe_two_pass(
                    seg.pcm, match_fn=lambda t: wake.match(t)["hit"],
                    prompt2=(f"{words[0]}。" if words
                             else (self._cfg.get("asr_prompt_pass2") or None)))
                return r["text"], r
            r = asr.transcribe(seg.pcm, prompt=self._cfg
                               .get("asr_prompt_pass1") or None)
            return r["text"], r
        except Exception as e:
            self._stats["errors"] += 1
            if self._stats["errors"] <= 3:
                print(f"  ⚠️  转写失败: {type(e).__name__}: {e}")
            return "", {"ok": False, "reason": f"{type(e).__name__}: {e}",
                        "seconds": None, "pass": None}

    def _match_wake(self, text, seg, identity, entry):
        """唤醒词匹配，外加"拼接相邻两段再判一次"的补救。

        Args:
            identity: **本段**的说话人是谁（`decide()` 给出的名字，可能是 None）
        Returns:
            `(match 结果, 拼接信息或 None)`
        """
        from src.audio import wake

        m = wake.match(text)
        if m["hit"]:
            return m, None

        prev = self._prev_heard()
        if prev is None:
            return m, None
        # ★ 拼接的四道门，缺一不可：
        #   ① 上一段自己**没命中** —— 否则会拿一句已经触发过的命令再去拼出第二次
        #   ② 说话人一致 —— 否则"陌生人说的你好" + "我说的机器" 会拼成一个假的
        #      命中，而它会被记成**我**说的话
        #   ③ 隔得够近（按采样位置算，见文件头）
        #   ④ 音频时间轴上是连续的（中间没被丢过段）——
        #      丢过段就说明那两段之间还隔着我们没看见的话，拼起来可能是两句无关的话
        if prev.get("wake") or entry.get("gap_before"):
            return m, None
        if prev.get("speaker") != (identity or None):
            return m, None

        gap = int(seg.start_sample) - int(prev.get("end_sample") or 0)
        if gap < 0 or gap > float(self._cfg["wake_join_ms"]) * 16.0:
            return m, None

        mj = wake.match((prev.get("text") or "") + text)
        if not mj["hit"]:
            return m, None
        return mj, {"gap_ms": gap / 16.0, "text": (prev.get("text") or "") + text}

    # ─────────────── 写事件 ───────────────

    def _check_wake_cooldown(self, now):
        """这次唤醒算不算"被压住"的？返回 True 表示压住。

        ★ 冷却只在**唤醒被接受**（本人 + 命中）时推进，陌生人喊的那一下
          不消耗它 —— 否则一个外人喊一嗓子，就会让主人在接下来 5 秒内
          喊不醒自己的机器。那是拿"别人的噪声"惩罚"本人"。
        """
        cd = float(self._cfg["wake_cooldown_seconds"])
        if self._last_wake_at is not None and now - self._last_wake_at < cd:
            self._stats["wake_suppressed"] += 1
            return True
        self._last_wake_at = now
        return False

    def _emit_command(self, seg, m, text, verdict, asr_info, now, entry,
                      *, joined=None):
        """路径 2：本人说了唤醒词。写一条 `voice_command`。"""
        from src.audio import wake

        suppressed = self._check_wake_cooldown(now)

        # 存进记忆的文字保留说话人本来的标点和停顿 —— 只在头上摘掉唤醒词。
        # 摘不到就原样返回（wake.strip_wake 保证不篡改）。
        #
        # ★ 摘的必须是**拼起来的那一句**：拼接命中意味着唤醒词被切成了两半，
        #   前半截（「你好」）在上一段里。只在本段上摘的话，
        #   命令会变成「机器，几点了」—— 唤醒词的后半截当了命令的开头，
        #   看起来像用户真的这么说了。而 `raw_text` 仍是本段的原始转写。
        src_text = joined["text"] if joined else text
        command = wake.strip_wake(src_text) or src_text

        # ★ 回音防护：机器自己说话期间（含尾音 1.5 秒）听见的唤醒词，
        #   **不接通对话**。唤醒词改成「你好」之后这件事从理论变成必然 ——
        #   「你好」在回答里出现是常态，而声纹挡不住它（TTS 经扬声器 + 麦克风
        #   之后的信道与录制时完全不同，且阈值刚放宽过）。
        #
        #   ★ 这叫**回声自激**：回答 → 被自己听见 → 又回答 → 死循环。
        #     `wake_cooldown_seconds`（5 秒）只盖得住回答的前 5 秒，
        #     更长的那句会漏 —— 所以这是**独立的一道**，不是它的重复。
        #
        #   ★ 压住的是"接通"这个动作，**不是**这条记录：见下面 `extra` 里那面旗子。
        echo = self._in_self_echo()

        extra = {
            "speaker": verdict["name"],
            "score": entry["score"],
            "wake_word": m["word"],
            "wake_pass": asr_info.get("pass"),
            "raw_text": text,
            "speech_seconds": entry["speech_seconds"],
            "asr_seconds": entry["asr_seconds"],
            #: `match` = 确认本人；`fuzzy` = 像但不够像（**也接通**，见 `_process`）。
            #: 两条都写成 `voice_command`，靠这一格区分 —— 否则事后没法回答
            #: "它当初是凭什么认的我"，而这个阈值还在手调阶段。
            "voice_status": verdict["status"],
        }
        if echo:
            extra["self_echo"] = True
        if joined:
            extra["wake_joined"] = True
            extra["wake_gap_ms"] = round(joined["gap_ms"], 0)
        if suppressed:
            # ★ 压住的是"叫醒它"这个动作，**不是**这条记录。
            #   每一句都是新信息（视觉那套"会话"模型在语音里没有对应物），
            #   而这里正是"它听见了但没应答"的可查痕迹。
            extra["wake_suppressed"] = True
        if entry["truncated"]:
            extra["truncated"] = True

        store.log_event("voice_command", subject=verdict["name"],
                        detail=command, level="info", extra=extra)
        self._stats["commands"] += 1

        if self._cfg["save_clips"]:
            self._save_clip(seg)

        print(f"  🎤 醒来：{verdict['name']} — {command}"
              + ("（唤醒冷却内，未再触发）" if suppressed else "")
              + ("（这是我自己的声音，未再触发）" if echo else ""))

        # ★ 三道门都要过才接通：不在冷却里、不是自己的回音、交接开关是开的。
        #   三件事**各自计数、各自留痕**（`wake_suppressed` / `self_echo` /
        #   配置项本身），因为"它听见了但没回答"必须有一个查得到的理由。
        if not suppressed and not echo and self._cfg["dispatch_to_agent"]:
            self._dispatch_to_agent(command, verdict, extra)

    def _handle_unknown(self, seg, verdict, vec, now, entry):
        """路径 3：有人喊了唤醒词但不是本人 —— 节流后写 `person_unknown`。

        节流两层**照抄 `vision.py` 的 `_handle_unknown`**（那套是拿"漏记一个
        陌生人"换来的，理由写在那边）：聚类池挡"同一人换个角度"，
        时间下限挡"聚类失手"，`logged` 标志保证被时间下限压住的那位
        **冷却到期后能补记**，而不是被丢掉。

        ★ 诚实说明它在这里的角色比视觉那边**小得多**：视觉每帧都在判断，
          所以池子天天在用；这里只有"陌生人喊了唤醒词"才会走到这个函数，
          平时几乎不触发。结构照抄是为了**失手的类型一样**，
          不是因为频率一样。
        """
        import numpy as np

        cfg = self._cfg
        cooldown = float(cfg["unknown_cooldown_seconds"])
        match_th = float(cfg["unknown_match_threshold"])

        # 清掉过期的
        self._unknown_recent = [
            u for u in self._unknown_recent if now - u["at"] < cooldown
        ]
        if len(self._unknown_recent) > MAX_UNKNOWN_POOL:
            self._unknown_recent = self._unknown_recent[-MAX_UNKNOWN_POOL:]

        vec = np.asarray(vec, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(vec))
        if n <= 0:
            return
        vec = vec / n

        matched = None
        for u in self._unknown_recent:
            if float(np.dot(vec, u["vec"])) >= match_th:
                matched = u
                break

        if matched is not None:
            matched["at"] = now
            matched["n"] += 1
            if matched["logged"]:
                return
            # 之前被时间下限压住的那一位，现在到点了 —— 补记
            if self._cooled_down(now, cooldown):
                matched["logged"] = True
                self._emit_unknown(seg, verdict, now, entry)
            return

        entry_ = {"vec": vec, "at": now, "n": 1, "logged": False}
        self._unknown_recent.append(entry_)
        if self._cooled_down(now, cooldown):
            entry_["logged"] = True
            self._emit_unknown(seg, verdict, now, entry)

    def _cooled_down(self, now, cooldown):
        """距上次写 `person_unknown` 是否已经过了冷却时间"""
        return (self._last_unknown_at is None
                or now - self._last_unknown_at >= cooldown)

    def _emit_unknown(self, seg, verdict, now, entry):
        """写一条 `person_unknown`。**唯一**写它的地方 —— 时间下限不会漏路径。"""
        extra = {
            "source": "voice",     # ★ 这个分类**脸和声音共用**，来源记在这里
            "closest": verdict["name"],
            "closest_score": entry["score"],
            "status": verdict["status"],
            "threshold": verdict["threshold"],
            "note": "有人对着机器说了唤醒词，但声纹不是已登记的人",
        }
        # ★ 这里原来有一条 `if verdict["status"] == "fuzzy"` ——
        #   **它现在不可达，所以删掉了**（2026-09-14 接通回答那一轮）：
        #   `_process` 里 `mine = status in ("match", "fuzzy")`，模糊带已经
        #   算作本人、走的是 `_emit_command` 那条路，**根本走不到这里来**。
        #   留着它的害处是具体的：下一个读代码的人会以为"模糊带会被记成
        #   person_unknown"，并照着这个理解去查一个不存在的分支。
        #   模糊带在记忆里的可见性现在由 `_emit_command` 的
        #   `extra["voice_status"] = "fuzzy"` 承担（`test_hearing_module.py`
        #   第 4 节有一条断言钉着它）。
        #   ⇒ 要恢复这条分支，先得让 `mine` 不含 `fuzzy` —— 两处是**同一件事**。
        if entry.get("text"):
            extra["heard"] = entry["text"][:120]

        store.log_event("person_unknown", detail="有人对着机器说唤醒词但声纹不匹配",
                        level="warning", extra=extra)
        self._last_unknown_at = now
        self._stats["unknown_events"] += 1
        print(f"  ⚠️  有人说了唤醒词但不是已登记的人"
              f"（最接近 {verdict['name']} {entry['score']}）—— 未触发")

    def _save_clip(self, seg):
        """可选：把这段音频落到 `data/audio/`。

        **默认关**：一个 3 秒段 96KB，一天能写几百 MB，而且写入抢 I/O。
        上限到了就**停止写新的**（不删旧的）—— 删旧的会让"上周那段呢"
        变成一个没有答案的问题，而"满了就不再写"是看得见的。
        """
        import wave
        from pathlib import Path

        from src.paths import AUDIO_DIR

        cap = int(self._cfg["save_clips_max"])
        if self._stats["clips"] >= cap:
            return
        try:
            AUDIO_DIR.mkdir(parents=True, exist_ok=True)
            p = Path(AUDIO_DIR) / f"seg_{int(seg.start_sample)}_{int(time.time())}.wav"
            with wave.open(str(p), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(seg.pcm.astype("<i2").tobytes())
            self._stats["clips"] += 1
        except Exception as e:
            if self._stats["clips"] == 0:
                print(f"  ⚠️  存音频失败（save_clips 已开）: {type(e).__name__}: {e}")

    def _dispatch_to_agent(self, command, verdict, extra):
        """把这句话交给 `hearing-dispatch` 去问答。**立刻返回，不等回答。**

        ★★ 2026-09-14：这个函数原来是**空存根**（`return None` + 一段
          "下一轮的挂载点"）。填它的就是这一段 —— 唤醒成功那一刻就是接对话
          的位置，这句话本身是那个空的 docstring 写的。

        ★ 为什么这里**不能**直接调 `conversation.ask()`：本函数跑在
          `hearing-infer` 线程上，而 `ask()` 会把 Ollama 拉满几秒 —— 那期间
          **没有别的段能被处理**。你喊醒它之后再说的第二句会被
          `INFER_QUEUE_SIZE=2` 丢掉，而那正是"问它它不回答"。
          所以这里只 `put_nowait`，真正的调用在 `_dispatch_loop` 上。

        ★ 队列满（上一句还在回答）**不阻塞、不排队**，只计数。
        """
        cmd = {"command": command, "speaker": verdict["name"],
               "at": time.time(), "voice_status": verdict["status"],
               "extra": extra}
        try:
            self._dispatch_q.put_nowait(cmd)
        except queue.Full:
            self._stats["dispatch_dropped"] += 1
            extra["dispatch_dropped"] = True
            print("  ⚠️  上一句还在回答，这句没有交给它（队列满）")

    def _in_self_echo(self):
        """现在是不是"我自己正在出声"（含尾音 1.5 秒）？见 `_emit_command`。"""
        from src.audio.speaker import speaker

        try:
            return time.monotonic() < speaker.speaking_until
        except Exception:
            # 读不出来时**不拦** —— 宁可答错一次，也不要因为一个读数
            # 让"喊醒它"整个失灵。
            return False

    def _dispatch_loop(self):
        """`hearing-dispatch`：问答 + 出声。

        **全进程只有这一条线程处理"语音来的提问"**，所以它慢既不拖累采集
        （`hearing-capture`），也不拖累推理（`hearing-infer`）。
        """
        from src.conversation import conversation

        while not self._stop_event.is_set():
            try:
                item = self._dispatch_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:            # 收工信号（见 _drain_dispatch）
                break
            try:
                self._answer(item, conversation)
            except Exception as e:
                # 吞掉但留痕：**一条回答炸了不该让这条线程死掉** ——
                # 而死掉的表现是"从此它再也不回答了"，还不报错。
                self._stats["dispatch_errors"] += 1
                print(f"  ⚠️  回答失败: {type(e).__name__}: {e}")

    def _answer(self, item, conversation):
        """问一句 → 记下来 → 若开着就念出来。"""
        from src.audio.speaker import speaker, speech_text

        command = item["command"]
        res = conversation.ask(command)
        ok = res.get("status") == "ok"
        reply = (res.get("reply") or "") if ok else \
            f"（没能回答：{res.get('error') or '未知原因'}）"
        if not ok:
            self._stats["dispatch_errors"] += 1
        self._stats["dispatched"] += 1

        # ★ 开关**在这里现读**，不是 `start()` 时缓存 —— 用户在网页上勾一下
        #   要立刻生效（`voice_reply_enabled()` 自己会去读 `data/hearing.json`）。
        # ★ 只在**答成了**的时候念：把"（没能回答：…）"念出来，是拿机器的
        #   故障当内容播给用户听。
        speech = speech_text(reply)[0] if ok else ""
        spoken = bool(ok and speech and voice_reply_enabled())
        if spoken:
            if speaker.speak(speech):
                self._stats["spoken"] += 1
            else:
                self._stats["speak_dropped"] += 1

        with self._reply_lock:
            self._replies.append({
                "at": item["at"],
                "command": command,
                "reply": reply,
                "speaker": item["speaker"],
                "voice_status": item["voice_status"],
                "voice_reply": spoken,
                "ok": ok,
            })

        # CLI 那一路：终端里直接看得见（网页走 `/api/state`，见 `status()`）
        print(f"  🤖 Agent: {reply}" if ok else f"  ⚠️  {reply}")

    def _drain_dispatch(self):
        """清掉还没被取走的那一条。`stop()` 用。

        ★ 已经在 `conversation.ask()` 里的那一轮**打断不了，也不该打断** ——
          `ask()` 整轮持锁且会把这一问写进 `_history`，半途丢下会让对话上下文
          停在一个没有回答的问题上。所以这里清的只是**还没轮到**的那条。
        """
        while True:
            try:
                item = self._dispatch_q.get_nowait()
            except queue.Empty:
                return
            if item is not None:
                self._stats["dispatch_dropped"] += 1

    def _latest_reply(self):
        with self._reply_lock:
            return self._replies[-1] if self._replies else None

    @property
    def voice_embedder(self):
        """给"临时借来录一遍声纹"用的编码器（`voice_register` 工具）。

        ★ 这个可以共用，`SileroVad` 不行 —— 两者差别是**有没有跨调用的状态**：
          声纹编码器每算一次都是一个独立的前向（onnxruntime 的 `run` 本身
          就是线程安全的），而 silero 带着 64 点上下文与内部 state，
          两个线程交错喂帧会互相污染。所以 `enroll.py` 里的 `TakeRecorder`
          默认自己新建 vad 与 segmenter，却可以接一个共用的 embedder。
        """
        return self._embedder

    # ─────────────── 最近听到的（给工具与网页）───────────────

    def _remember(self, entry):
        """记下这一段。**每条返回路径都要走到这里** —— 拼接判断靠它找上一段，
        `/voice status` 与网页侧栏靠它回答"它到底听见了什么"。"""
        with self._recent_lock:
            self._recent.append(entry)

    def _prev_heard(self):
        """上一段（不是"最近一段"，因为本段还没进队）。"""
        with self._recent_lock:
            return self._recent[-1] if self._recent else None

    def latest_hearing(self):
        """给网页/工具用的最近听到的若干段（新的在前）"""
        with self._recent_lock:
            recent = list(self._recent)
        return {
            "running": self.running,
            "state": microphone.state,
            "recent": list(reversed(recent)),
            "near_misses": list(reversed(self._near_misses)),
            "stats": dict(self._stats),
        }

    @staticmethod
    def _enrolled_with_voice():
        try:
            return len([p for p in store.list_people() if p["has_voice"]])
        except Exception:
            return 0

    # ─────────────── 状态 ───────────────

    def status(self):
        """给 `/modules`、工具和网页看的详细状态。

        ★ 必须极廉价：网页每 2 秒拉一次。**绝不探测设备、绝不加载模型** ——
          `microphone.status()` 只读字段（它自己也是照这条写的）。
        """
        from src.audio import wake

        with self._recent_lock:
            last = self._recent[-1] if self._recent else None
        frames = list(self._frame_ms)

        words = []
        try:
            words = wake.wake_words()
        except Exception:
            pass

        return {
            "running": self.running,
            "uptime": round(time.time() - self._started_at, 1) if self._started_at else 0,
            "microphone": microphone.status(),
            "wake_words": words,
            "model_loaded": bool(self._embedder is not None
                                 and self._embedder.loaded),
            "voiceprint_model": (self._embedder.model_name
                                 if self._embedder is not None else ""),
            "registered": self._enrolled_with_voice(),
            "stats": dict(self._stats),
            "last": last,
            #: 最近一轮"语音提问 → 回答"。网页轮询靠 `at` 判断"这条我画过没有"，
            #: 所以它是**整条记录**而不是一句话：`at` 相同 = 同一轮。
            #: 走 `/api/state` 而不是 SSE，是因为这条路径**天然能补上
            #: "网页没开着时发生的那一轮"**（重新打开也看得到最后一条）。
            "last_reply": self._latest_reply(),
            "voice_reply": voice_reply_enabled(),
            "infer_queue": self._infer_q.qsize(),
            "dispatch_queue": self._dispatch_q.qsize(),
            "unknown_recent": len(self._unknown_recent),
            "frame_ms": {
                "p50": round(_pct(frames, 0.50), 2) if frames else 0.0,
                "p95": round(_pct(frames, 0.95), 2) if frames else 0.0,
                "max": round(max(frames), 2) if frames else 0.0,
            },
            "thresholds_placeholder": _threshold_placeholder_note(),
        }


def _pct(values, q):
    """分位数（最近邻法）。样本少时也稳定，且不需要 numpy。"""
    if not values:
        return 0.0
    s = sorted(values)
    i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return float(s[i])


#: 那个抄来的占位值。★ **它只是一个「没人碰过」的记号，不是阈值本身。**
#: 改阈值**不会**、也不该让下面那条警告消失 —— 见函数的 docstring。
PLACEHOLDER_THRESHOLD = 0.55


def _threshold_placeholder_note():
    """这个阈值是怎么来的？

    ★ 这条**要显示给人看**。定阈值的唯一办法是拿真人录音跑
      `scripts/diag_voiceprint.py`；在做完那一步之前，所有声纹结论都建立在
      SAPI 合成音上（比真人干净得多）—— 而"把一个没标定过的数当成定值用"
      是**静默**的错误，只能靠不停地把它说出来防。

    ★★ 2026-09-14：**显示的"人"换了一个** —— 原来它挂在网页 Hearing 面板
      顶上，现在挂在 `/voice` 的终端输出里（`main.py::_print_hearing_runtime`）。
      用户的原话是「你把阈值调成了多少多少那种对使用没帮助的（去掉）」——
      判据是"这句话说给谁听的"：**0.5 和"占位符"是说给改它的人听的**，
      而看侧栏的人拿到这两个词不知道该做什么。
      ★ 「不停地把它说出来」这个初衷没变，只是换了听众 —— 所以它**必须**
        真的挂在 `/voice` 上。撤掉网页那一份而忘了加这一份，就等于
        把这条警告整个删掉了（这正是本轮差点发生的事）。
      ★ 判据本身也留着：它认的是"**没有标定过的依据**"，不是"值等于多少"
        —— 改成 0.50 之后它照样报警，见下面那段。

    ★★ 2026-09-14 改过判据，改的是一个真洞。原来这里写的是
      `if abs(thr - 0.55) < 1e-9:` —— 也就是"**值等于 0.55 就报警**"。
      它在两个方向上都错：

        · 真拿真人标定出 0.55 → 照样一直报警（假阳性）
        · 有人手改一个数 → 报警**静默消失**（假阴性）

      第二条是硬的：`scripts/test_web.py` 验收清单第 30 条写着
      「它消失了才是问题（说明有人把它当定值定下来了）」。而这一轮
      恰恰要手改这个值 —— 不改的话，**用户会以为标定做过了**。
      判据不能是"这个数是多少"，只能是"它有没有被标定出来的依据"。
    """
    try:
        h = get_config("hearing") or {}
        thr = float(h.get("voice_match_threshold", 0))
    except Exception:
        return ""
    if abs(thr - PLACEHOLDER_THRESHOLD) < 1e-9:
        return (f"声纹阈值 {PLACEHOLDER_THRESHOLD:g} 是**占位符**，"
                f"还没用真人录音标定过。"
                f"拿真人跑 scripts/diag_voiceprint.py 之后再信它")
    return (f"声纹阈值 {thr:g} 是**手调的**，不是标定出来的 —— "
            f"它是照着「它老是认不出我」这个观感往下挪的，没有任何实测依据。"
            f"拿真人跑 scripts/diag_voiceprint.py 才知道它该是多少")


#: 全局单例
hearing = HearingModule()
