"""听觉模块**判定逻辑**验证（`src/modules/hearing.py`）

## 这个文件和 `test_hearing_events.py` 的分工

| 文件 | 验什么 | 喂什么 |
|---|---|---|
| `test_hearing_events.py` | 切段状态机、silero 契约 | 合成概率序列 / 真音频 |
| **本文件** | 「这一段该不该写记忆」 | 造出来的 `Segment` + 桩声纹 + 桩 ASR |

两边都不需要麦克风。**本文件连 onnx 都不需要** —— 声纹与转写都是桩。
要验的东西不在模型里：哪条路径写什么事件、什么时候**什么都别写**。

## 为什么这是最该补的一块

`hearing.py` 里 900 行，全是分支：净语音闸门、声纹闸门、两遍/一遍的取舍、
拼接的四道门、两层冷却。**这些分支从来没有跑过一次**（模块还没上过真机）。
而它们的失败方式全是**静默**的：

- 该写 `person_unknown` 的路径漏了 → 「有人冒充叫我」这条警告永远不会出现
- 不该写事件的路径写了 → 日常闲聊开始刷屏（视觉那轮已经踩过一回）
- 非本人也跑 pass2 → 在电视声上**诱导**解码器编出唤醒词
- 冷却算错 → 外人喊一嗓子就把主人接下来 5 秒堵死

真机验收看不到这些：真机上你只会看到"它有时候没反应"，而日志里干干净净。

## 桩的边界（哪里是假的，说清楚）

- `store.best_voice_match` —— 桩成返回一个**造出来的** matches 列表。
  `decide()` 是真的（它是纯函数，`test_voiceprint.py` 已经穷举过它），
  所以"什么分数算什么状态"这一段是真跑。
- 声纹编码器 —— 桩成一个直接回固定向量的对象。**它验不了识别准不准**
  （那是 `diag_voiceprint.py` 的事），验的是"编码器失败时模块怎么做"。
- ASR —— 桩成回固定文字。**它验不了转写准不准**（那是
  `diag_asr_quality.py` 的事），验的是"什么时候跑两遍、什么时候只跑一遍"。
- 记忆 —— 用**真的** `store`，写进临时库。所以事件分类词表、
  `extra` 的序列化、`log_event` 的合法性都是真跑的。
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import contextlib
import io
import queue
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _sandbox  # noqa: E402

_sandbox.use_temp_memory("test_hearing_module")

import numpy as np  # noqa: E402

from src.audio.segmenter import SAMPLE_RATE, Segment  # noqa: E402
from src.config import get_config  # noqa: E402
from src.memory.store import store  # noqa: E402
from src.modules.hearing import HearingModule  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def section(title):
    print(f"\n{'─' * 56}\n{title}\n{'─' * 56}")


def ev_at(h, i=0):
    """第 i 条事件（没有就给个空 dict）。

    ★ 绝不写 `h.events[0]["extra"]["source"]`：断言之间是**依赖**的，
      而构建坏掉的时候事件类型、条数、payload 全都不对 —— 直接下标取会
      **抛异常**把整个脚本打断，那时后面几十条断言一条都不跑，
      报出来的是一段 traceback 而不是"这一条红了"。
      测试崩溃会盖住真正的原因（第一版就是这么挂的）。
    """
    return h.events[i] if i < len(h.events) else {}


def call_at(h, i=0):
    """第 i 次 ASR 调用（没有就给空 dict）。同理：单遍那条没有 `prompt2`，
    两遍那条没有 `prompt` —— 直接下标取会在构建坏掉时抛异常。"""
    return h.asr.calls[i] if i < len(h.asr.calls) else {}


def ex_of(h, i=0):
    """第 i 条事件的 extra（没有就给空 dict）"""
    return ev_at(h, i).get("extra") or {}


# ─────────────── 造段 ───────────────

def make_seg(pcm_s=2.0, speech_s=1.5, start_sample=0, reason="silence"):
    """造一段语音。

    ★ `speech_s` 与 `pcm_s` **必须分开给** —— 净语音是本模块几乎所有闸门的
      判据（按段长判的话那些闸门永远不可能触发，见 segmenter.py 文件头）。
      这里能自由拉开两者，才验得了"按净语音算"这件事。
    """
    pcm = np.zeros(int(SAMPLE_RATE * pcm_s), dtype=np.int16)
    n = int(SAMPLE_RATE * speech_s)
    return Segment(pcm=pcm, speech_spans=[(0, n)], start_sample=start_sample,
                   reason=reason, n_speech_samples=n)


# ─────────────── 桩 ───────────────

class FakeEmbedder:
    """直接回一个固定结果。`calls` 用来验"这条路径压根没跑声纹"。"""

    model_name = "fake-model"

    def __init__(self, spec=None):
        self.spec = spec or {"ok": True, "vector": [1.0, 0.0, 0.0],
                             "speech_seconds": 1.5, "min_seconds": 0.6}
        self.calls = 0

    def embed_segment(self, seg):
        self.calls += 1
        return dict(self.spec)


class AsrSpy:
    """桩 ASR：记下每次调用是**一遍还是两遍**、prompt 是什么。"""

    def __init__(self, text="", two_pass_text=None, pass_no=1):
        self.text = text
        self.two_pass_text = two_pass_text if two_pass_text is not None else text
        self.pass_no = pass_no
        self.calls = []          # [{"mode": "one"|"two", "prompt"/"prompt2": ...}]

    def transcribe(self, pcm, *, prompt=None, with_timestamps=False):
        self.calls.append({"mode": "one", "prompt": prompt})
        return {"ok": True, "text": self.text, "language": "zh",
                "seconds": 0.2, "pass": 1, "segments": 1}

    def transcribe_two_pass(self, pcm, *, match_fn, prompt2=None,
                            with_timestamps=False):
        self.calls.append({"mode": "two", "prompt2": prompt2})
        return {"ok": True, "text": self.two_pass_text, "language": "zh",
                "seconds": 0.3, "pass": self.pass_no, "segments": 1}


#: 真配置里的阈值 —— 断言跟着配置走，不写死数字。
#: 阈值标定之后（`diag_voiceprint.py`）本文件不用改一个字
H = get_config("hearing") or {}
THR = float(H.get("voice_match_threshold", 0.55))
FUZZY = float(H.get("voice_fuzzy_threshold", 0.40))
MARGIN = float(H.get("voice_margin", 0.08))
#: 当前唤醒词的**规范形**（`wake.normalize` 之后）。
#: ★ 不写死「你好机器」—— 用户随时能 `/voice wake` 改掉它，
#:   而写死之后这些断言会拿一个已经不再使用的词去测，且**不会报错**。
from src.audio.wake import normalize as _normalize          # noqa: E402
from src.audio.wake import wake_words as _wake_words        # noqa: E402
WAKE = _normalize((_wake_words() or ["你好"])[0])

SCORE_MATCH = min(0.99, THR + 0.15)          # 够高，且和 runner-up 拉开
SCORE_FUZZY = round((FUZZY + THR) / 2, 3)    # 落在模糊带中间
#: 低于模糊带下沿 = **判成陌生人**。
#:
#: ★★ 2026-09-14：这个常数是补上的，它补的是一个**已经变了的事实**。
#:   在那之前本文件里所有"非本人"的桩都拿 `SCORE_FUZZY` 当分（判成 fuzzy），
#:   而 fuzzy 那时走的是路径 3（写 `person_unknown`）。现在 fuzzy 也当作本人
#:   接通对话，所以"非本人"必须落到**模糊带以下** —— 拿 fuzzy 当陌生人用，
#:   测的就不再是"陌生人被拦住了"，而是"模糊带被接通了"，恰好是反的。
#:   实测异人 cos 约 0.32（见记忆 voiceprint-needs-speech-only-audio），
#:   所以这个数离真实情形不算远，不是纯粹凑出来的边界。
SCORE_UNKNOWN = round(max(0.05, FUZZY - 0.20), 3)


def match_result(name="测试员", score=None, second=None, total=1, compared=1):
    """造一个 `store.best_voice_match()` 的返回"""
    matches = [{"name": name, "score": SCORE_MATCH if score is None else score}]
    if second:
        matches.append(second)
    return {"matches": matches, "mismatched": [], "compared": compared,
            "total": total}


class Harness:
    """一个装好桩的模块 + 一个事件记录本。

    用 `with Harness(...) as h:` —— 退出时无条件还原被改掉的 `store` 属性
    （不还原的话后面的用例会拿着上一条的桩跑，而那看起来会像"测试全过"）。
    """

    def __init__(self, *, embed=None, matches=None, asr_text="",
                 asr_two_pass_text=None, asr_pass=1):
        self.m = HearingModule()
        self.m._embedder = FakeEmbedder(embed)
        self.asr = AsrSpy(asr_text, asr_two_pass_text, asr_pass)
        self.matches = matches if matches is not None else match_result()
        self.events = []
        self.printed = ""
        self._real_log = None
        self._real_best = None
        self._real_transcribe = None
        self._real_two_pass = None

    def __enter__(self):
        from src.audio.asr import asr as _asr

        self._real_best = store.best_voice_match
        self._real_log = store.log_event
        self._real_transcribe = _asr.transcribe
        self._real_two_pass = _asr.transcribe_two_pass

        store.best_voice_match = (
            lambda *a, **k: self.matches if isinstance(self.matches, dict)
            else self.matches)
        store.log_event = self._spy_log
        _asr.transcribe = self.asr.transcribe
        _asr.transcribe_two_pass = self.asr.transcribe_two_pass
        return self

    def __exit__(self, *exc):
        from src.audio.asr import asr as _asr

        store.best_voice_match = self._real_best
        store.log_event = self._real_log
        _asr.transcribe = self._real_transcribe
        _asr.transcribe_two_pass = self._real_two_pass
        return False

    def _spy_log(self, event_type, subject=None, detail="", level="info",
                 extra=None, **kw):
        self.events.append({"type": event_type, "subject": subject,
                            "detail": detail, "level": level, "extra": extra})
        return self._real_log(event_type, subject=subject, detail=detail,
                              level=level, extra=extra, **kw)

    # 便利方法
    def run(self, seg):
        """跑一段。模块自己会 print（`🎤 醒来…` / `⚠️ 有人说了唤醒词…`）——
        那是给用户在终端看的，这里收进 `self.printed` 再看一眼，
        否则测试日志会被几十行「醒来」淹掉，真失败的那条就看不见了。"""
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.m._process(seg)
        self.printed = buf.getvalue()
        return self

    @property
    def types(self):
        return [e["type"] for e in self.events]

    def stat(self, key):
        return self.m._stats[key]


# ══════════════════════════════════════════════════════════
# 1. 判定矩阵 —— 哪条路径写什么
# ══════════════════════════════════════════════════════════

def test_matrix():
    section("1. 判定矩阵（八条路径，各自写什么）")

    # ── ① 净语音太短：不跑声纹、不跑 ASR、不写事件 ──
    min_ms = float((get_config("hearing") or {}).get("min_asr_segment_ms", 500))
    short_s = (min_ms - 100) / 1000.0
    with Harness() as h:
        h.run(make_seg(pcm_s=3.0, speech_s=short_s))
        check("净语音不足时：不写任何事件", not h.events, str(h.types))
        check("净语音不足时：**压根不跑声纹**（省掉最贵的一步）",
              h.m._embedder.calls == 0, f"跑了 {h.m._embedder.calls} 次")
        check("净语音不足时：不跑 ASR", not h.asr.calls, str(h.asr.calls))
        check("净语音不足：计数进 skipped_short", h.stat("skipped_short") == 1)
        check("净语音不足：仍然记进「最近听到」（否则界面上什么都不显示）",
              h.m.latest_hearing()["recent"], "recent 是空的")
        check("净语音不足的那条带可读原因",
              "净语音" in (h.m.latest_hearing()["recent"][0].get("note") or ""))

    # ★ 按段长判的话，这条闸门**永远不可能触发**（段长含 pre_roll 与拖尾，
    #   任何段都 ≥ 796ms）。所以专门造一个"段很长但净语音很短"的段
    with Harness() as h:
        h.run(make_seg(pcm_s=8.0, speech_s=short_s))
        check("★ 段长 8 秒但净语音不足 → 仍然被拦（判据是净语音不是段长）",
              h.stat("skipped_short") == 1 and not h.events,
              f"skipped_short={h.stat('skipped_short')}")

    # ── ② 声纹判不了（净语音不足 min_verify_seconds）：不写事件 ──
    fail = {"ok": False, "speech_seconds": 0.4, "min_seconds": 0.6,
            "reason": "净语音太短"}
    with Harness(embed=fail, matches=match_result()) as h:
        h.run(make_seg())
        check("声纹判不了时：不写任何事件（既不当本人也不当陌生人）",
              not h.events, str(h.types))
        check("声纹判不了：计数进 no_identity", h.stat("no_identity") == 1)
        check("声纹判不了：也不跑 ASR（没有身份就没有转写的必要）",
              not h.asr.calls, str(h.asr.calls))
        check("声纹判不了：原因写进「最近听到」",
              "身份判定" in (h.m.latest_hearing()["recent"][0].get("note") or ""))

    # ── ③ 本人 + 命中 → voice_command ──
    with Harness(matches=match_result(), asr_two_pass_text="你好，几点了") as h:
        h.run(make_seg())
        check("本人说唤醒词 → 写一条 voice_command", h.types == ["voice_command"],
              str(h.types))
        ev, ex = ev_at(h), ex_of(h)
        check("voice_command 的 subject 是说话人", ev.get("subject") == "测试员",
              str(ev.get("subject")))
        check("voice_command 的 detail 是**摘掉唤醒词**的命令",
              ev.get("detail") == "几点了", repr(ev.get("detail")))
        check("extra 里留了原始转写（摘词摘错了才查得出来）",
              ex.get("raw_text") == "你好，几点了", str(ex))
        check("extra 里留了唤醒词与置信度",
              ex.get("wake_word") == WAKE and ex.get("score") is not None,
              str(ex))
        check("★ extra 里留了**凭什么认成本人**（match 还是 fuzzy）",
              ex.get("voice_status") == "match", str(ex.get("voice_status")))
        check("计数进 commands", h.stat("commands") == 1)
        match_keys = set(ex)

    # ★★ 模糊带里的**本人** → 一样写 voice_command、一样接通对话。
    #    这条是 2026-09-14 改的核心：改之前 fuzzy 走路径 3，
    #    于是「它认不出我」的同时还会记一条"有人冒充机器"的警告 ——
    #    那比"不回答"更糟，它是错的。
    with Harness(matches=match_result(score=SCORE_FUZZY),
                 asr_two_pass_text="你好，几点了") as h:
        h.run(make_seg())
        check("★ 判成模糊（但那是本人）→ 写的是 voice_command，不是 person_unknown",
              h.types == ["voice_command"], str(h.types))
        check("★ 而且标着 voice_status = fuzzy（事后查得出来它当初没把握）",
              ex_of(h).get("voice_status") == "fuzzy", str(ex_of(h)))
        check("模糊带与确认本人**写的是同一套键**（两边的 extra 没有分叉）",
              set(ex_of(h)) == match_keys,
              f"只在一边的键：{sorted(set(ex_of(h)) ^ match_keys)}")
        check("★ 模糊带**照样跑两遍转写**（短唤醒词只靠 pass1 召不回）",
              [c["mode"] for c in h.asr.calls] == ["two"], str(h.asr.calls))
        check("★ 模糊带的命令照样摘干净了唤醒词",
              ev_at(h).get("detail") == "几点了", repr(ev_at(h).get("detail")))

    # ── ④ 本人 + 没命中 → **什么都不写**（绝大多数语音走这条路）──
    with Harness(matches=match_result(), asr_text="今天天气不错",
                 asr_two_pass_text="今天天气不错") as h:
        h.run(make_seg())
        check("本人闲聊（没叫它）→ 不写任何事件", not h.events, str(h.types))
        check("闲聊也不计入 commands", h.stat("commands") == 0)

    # ── ⑤ 本人 + 像在叫我但没叫对 → 只计数，绝不写事件 ──
    #
    # ★★ 2026-09-14：这条的素材换过，换的是一件**已经变了的事实**。
    #    原来用的是「你好吗」—— 唤醒词是「你好机器」时它确实不命中（子串
    #    包含规则下 "你好吗" 里没有 "你好"）。唤醒词改成「你好」之后
    #    「你好吗」**就是命中**了。所以 near-miss 的判据里"含『你好』"那
    #    一半现在**永远不会成立**（含它就命中了），只剩"含『机器』"那一半。
    #    这不是 bug，是唤醒词变短的必然代价 —— 记在配置注释里，这里断言下来。
    with Harness(matches=match_result(), asr_two_pass_text="机器猫") as h:
        h.run(make_seg())
        check("near-miss（「机器猫」）→ 不写事件", not h.events, str(h.types))
        check("near-miss → wake_near_miss +1", h.stat("wake_near_miss") == 1,
              str(h.m.latest_hearing()["near_misses"]))
        check("near-miss 留痕（界面上看得到「它在听，只是没听对」）",
              len(h.m.latest_hearing()["near_misses"]) == 1)

    # ★ near-miss 的判据有两半，唤醒词变短之后只剩一半 —— 断言下来，
    #   否则下一个人会以为"这个计数器怎么不涨"是坏了
    with Harness(matches=match_result(), asr_two_pass_text="你好吗") as h:
        h.run(make_seg())
        check("★ 唤醒词是「你好」时，「你好吗」**就是命中**（子串包含）",
              h.types == ["voice_command"], str(h.types))

    # ── ⑥ 陌生人 + 命中 → person_unknown（用户的"别人喊无效"要看得见）──
    # ★ 判成陌生人的分必须**低于模糊带下沿** —— 模糊带里现在算本人（见 ③）
    with Harness(matches=match_result(score=SCORE_UNKNOWN, second=None),
                 asr_text="你好") as h:
        h.run(make_seg())
        check("非本人说唤醒词 → 写一条 person_unknown",
              h.types == ["person_unknown"], str(h.types))
        ev, ex = ev_at(h), ex_of(h)
        check("person_unknown 是 warning 级", ev.get("level") == "warning",
              str(ev.get("level")))
        check("★ extra.source = voice（这个分类脸和声音共用）",
              ex.get("source") == "voice", str(ex))
        check("extra 里留了最接近的人与分数",
              ex.get("closest") == "测试员" and ex.get("closest_score") is not None,
              str(ex))
        check("extra 里留了听到的那句话（否则查不出他说了什么）",
              ex.get("heard") == "你好", str(ex))
        check("计数进 unknown_events", h.stat("unknown_events") == 1)

    # ── ⑦ 陌生人 + 没命中 → 什么都不写（电视里说话走这条路）──
    with Harness(matches=match_result(score=SCORE_UNKNOWN),
                 asr_text="天气预报说明天有雨") as h:
        h.run(make_seg())
        check("陌生人说别的 → 不写任何事件", not h.events, str(h.types))

    # 分数低到模糊带以下 = 陌生人；模糊带内 = 本人。**分界线上还要各测一次**
    with Harness(matches=match_result(score=FUZZY),
                 asr_text="你好") as h:
        h.run(make_seg())
        check(f"★ 正好落在模糊带下沿（{FUZZY}）算**本人**（那是清单里的门槛，"
              f"差一点就该接通）", h.types == ["voice_command"], str(h.types))
    with Harness(matches=match_result(score=round(FUZZY - 0.001, 3)),
                 asr_text="你好") as h:
        h.run(make_seg())
        check(f"从下沿再低 0.001 就是**陌生人**（person_unknown）",
              h.types == ["person_unknown"], str(h.types))

    # ── ⑧ 库里没有声纹 / 模型换过 → 不写事件，但要计数 ──
    with Harness(matches={"matches": [], "mismatched": [], "compared": 0,
                          "total": 0}, asr_text="你好") as h:
        h.run(make_seg())
        check("库里一条声纹都没有 → 不写 person_unknown（那不是陌生人）",
              not h.events, str(h.types))
        check("但计数进 no_enrollment（否则症状是「喊它没反应且日志干净」）",
              h.stat("no_enrollment") == 1)

    with Harness(matches={"matches": [], "mismatched": ["测试员"],
                          "compared": 0, "total": 1},
                 asr_text="你好") as h:
        h.run(make_seg())
        check("库里的声纹是别的模型录的 → 不写 person_unknown",
              not h.events, str(h.types))
        check("但计数进 unidentified", h.stat("unidentified") == 1)

    # ── 上面八条路径的共同底线 ──
    with Harness() as h:
        h.run(make_seg())
        check("每条返回路径都会记进「最近听到」（网页/工具靠它显示）",
              len(h.m.latest_hearing()["recent"]) == 1)


# ══════════════════════════════════════════════════════════
# 2. 转写：两遍 vs 一遍
# ══════════════════════════════════════════════════════════

def test_asr_passes():
    section("2. 转写：**只有本人**才跑第二遍（本模块的第二处偏离）")

    with Harness(matches=match_result(), asr_two_pass_text="你好，几点了") as h:
        h.run(make_seg())
        modes = [c["mode"] for c in h.asr.calls]
        check("本人 → 跑两遍", modes == ["two"], str(h.asr.calls))

    with Harness(matches=match_result(score=SCORE_UNKNOWN),
                 asr_text="你好") as h:
        h.run(make_seg())
        modes = [c["mode"] for c in h.asr.calls]
        check("★ 非本人 → 只跑一遍（pass2 是「诱导解码器吐出唤醒词」的那一遍，"
              "跑在别人/电视的音频上会放大误唤醒）",
              modes == ["one"], str(modes))

    # ★ 模糊带里的**本人**走的是"本人"那条：跑两遍。这条同时钉住了
    #   "fuzzy 不被当成陌生人"—— 只看 `modes` 就能分辨，见 ③ 那组。
    with Harness(matches=match_result(score=SCORE_FUZZY),
                 asr_text="你好") as h:
        h.run(make_seg())
        check("★ 模糊带里的人跑**两遍**（它算本人，不算陌生人）",
              [c["mode"] for c in h.asr.calls] == ["two"], str(h.asr.calls))

    with Harness(matches={"matches": [], "mismatched": [], "compared": 0,
                          "total": 0}, asr_text="你好") as h:
        h.run(make_seg())
        check("没录过声纹 → 只跑一遍",
              [c["mode"] for c in h.asr.calls] == ["one"], str(h.asr.calls))

    # 单遍时用的提示词是 pass1 那条（强制简体）
    with Harness(matches=match_result(score=SCORE_UNKNOWN),
                 asr_text="你好") as h:
        h.run(make_seg())
        p1 = (get_config("hearing") or {}).get("asr_prompt_pass1")
        check("单遍用的是配置里的 pass1 提示词（强制简体，防繁体匹配不上）",
              call_at(h).get("prompt") == p1, str(call_at(h)))

    # 转写失败不能把整条流水线打断
    with Harness(matches=match_result()) as h:
        def boom(*a, **k):
            raise RuntimeError("模型炸了")
        h.asr.transcribe_two_pass = boom
        from src.audio.asr import asr as _asr
        _asr.transcribe_two_pass = boom
        h.run(make_seg())
        check("转写抛异常时：不写事件、不崩、计入 errors",
              not h.events and h.stat("errors") == 1,
              f"events={h.types} errors={h.stat('errors')}")
        check("转写失败时「最近听到」里那条仍在（能看到它听见了）",
              len(h.m.latest_hearing()["recent"]) == 1)


# ══════════════════════════════════════════════════════════
# 3. pass2 的提示词现取**当前**唤醒词
# ══════════════════════════════════════════════════════════

def test_pass2_prompt_is_live():
    section("3. pass2 提示词现取当前唤醒词（配置里那份只是兜底）")
    print("      ★ 配置里的 asr_prompt_pass2 是唤醒词的**第二个副本**。")
    print("        用户 /voice wake 改过之后它就过期了，而过期的表现是")
    print("        「一直偏置解码器去认旧词」—— 不报错，只是召回悄悄掉回去。")

    from src.audio import wake

    real = wake.wake_words
    try:
        wake.wake_words = lambda *a, **k: ["你好电脑"]
        with Harness(matches=match_result(),
                     asr_two_pass_text="你好电脑，几点了") as h:
            h.run(make_seg())
            p2 = call_at(h).get("prompt2")
            # ★ 先确认它**确实传了**提示词。少了这一条的话，`p2` 是 None 时
            #   下面两条（"包含新词" / "不含旧词"）里有一条会**空过** ——
            #   一个恒为真的断言比没有断言更坏，它让后面每个人以为验过了
            check("确实是以两遍模式跑的，且传了提示词",
                  call_at(h).get("mode") == "two" and isinstance(p2, str) and p2,
                  f"mode={call_at(h).get('mode')} p2={p2!r}")
            check("唤醒词改成「你好电脑」之后，pass2 提示词跟着变",
                  "你好电脑" in p2, repr(p2))
            # ★ 判据是"配置里那份兜底**有没有被用上**"，不是写死一个字符串 ——
            #   写死的话，唤醒词改一次这条断言就会去测一个已经没人用的词，
            #   而且**不会报错**（本文件已经栽过这个形状两次了）。
            fallback = (get_config("hearing") or {}).get("asr_prompt_pass2") or ""
            check("pass2 提示词**不是**配置里那份兜底（现取的把兜底顶掉了）",
                  p2 != fallback, f"p2={p2!r} 兜底={fallback!r}")
            check("提示词带句号（Whisper 的提示词惯例）",
                  p2.endswith("。"), repr(p2))
            check("用新的唤醒词照样命中",
                  h.types == ["voice_command"], str(h.types))
    finally:
        wake.wake_words = real

    # 配置里那份是兜底：没有唤醒词时传给 asr，让它自己回落到配置值
    with Harness(matches=match_result(), asr_two_pass_text="你好") as h:
        h.run(make_seg())
        p2 = call_at(h).get("prompt2")
        check("正常配置下 pass2 提示词就是当前唤醒词 + 句号", p2 == WAKE + "。",
              repr(p2))
        check("这条路径走的是两遍（不是碰巧单遍）",
              call_at(h).get("mode") == "two", repr(call_at(h)))

    src = (ROOT / "src" / "modules" / "hearing.py").read_text(encoding="utf-8")
    check("源码里确实是「现取 wake.wake_words()」而不是读配置",
          "words = wake.wake_words()" in src and "prompt2=" in src,
          "读配置那份的话，改唤醒词之后 pass2 会静默偏旧词")


# ══════════════════════════════════════════════════════════
# 4. 拼接：唤醒词被切段切坏时的补救（四道门）
# ══════════════════════════════════════════════════════════

def test_join():
    section("4. 拼接相邻两段再判一次（四道门，缺一不可）")

    join_ms = float((get_config("hearing") or {}).get("wake_join_ms", 900))
    spb = SAMPLE_RATE / 1000.0     # 每毫秒多少采样点

    def two_segs(gap_ms, first_text="你", second_text="好，几点了",
                 first_wake=False, gap_flag=False, first_speaker=None):
        """跑两段：第一段造进 recent 当"上一段"，第二段真跑。
        第二段的 start_sample 按 gap_ms 排在第一段之后。"""
        seg1 = make_seg(pcm_s=1.0, speech_s=0.8, start_sample=0)
        end1 = seg1.start_sample + seg1.n_samples
        seg2 = make_seg(pcm_s=1.0, speech_s=0.8,
                        start_sample=int(end1 + gap_ms * spb))
        with Harness(matches=match_result(),
                     asr_two_pass_text=second_text) as h:
            # 上一段：直接塞进 recent（模拟"它已经被处理过了"）
            h.m._recent.append({
                "at": time.time(), "text": first_text, "speaker": "测试员",
                "wake": first_wake, "end_sample": int(end1),
                "gap_before": False, "status": "match", "note": "",
            })
            if gap_flag:
                h.m._audio_gap = True        # 模拟队列满丢过段
            if first_speaker is not None:
                h.m._recent[-1]["speaker"] = first_speaker
            h.run(seg2)
            return h

    h = two_segs(300)
    ex = ex_of(h)
    check("两块各含一半、隔 300ms、同一人 → 拼起来命中",
          h.types == ["voice_command"], str(h.types))
    check("命中的那条标了 wake_joined 与间隔", ex.get("wake_joined") is True,
          str(ex))
    check("间隔按**采样位置**算，不是墙钟（转写要几秒，墙钟会把挨着的两句算成隔了 3 秒）",
          abs((ex.get("wake_gap_ms") if ex.get("wake_gap_ms") is not None else -1)
              - 300) <= 2, str(ex))
    # ★ 摘唤醒词必须在**拼起来的那一句**上做。只在本段（「好，几点了」）上摘
    #   的话，摘不到（那一句里没有完整的唤醒词），于是「好」当了命令的开头 ——
    #   看起来像用户真的说了「好，几点了」
    check("★ 命令是在拼起来的那句上摘的（不会剩下半个唤醒词当命令开头）",
          not (ev_at(h).get("detail") or "").startswith("好"),
          repr(ev_at(h).get("detail")))
    check("命令是「几点了」", ev_at(h).get("detail") == "几点了",
          repr(ev_at(h).get("detail")))
    check("raw_text 仍是**本段**的原始转写（没被拼接污染）",
          ex.get("raw_text") == "好，几点了", repr(ex.get("raw_text")))
    check("拼接命中也照样会在终端上说一声（用户看得见它醒了）",
          "醒来" in h.printed, repr(h.printed))

    # 门 ③：隔太远不拼
    h = two_segs(join_ms + 600)
    check(f"隔 {join_ms + 600:.0f}ms（超过 wake_join_ms）→ 不拼",
          not h.events, str(h.types))
    h = two_segs(join_ms - 100)
    check(f"隔 {join_ms - 100:.0f}ms（还没超）→ 仍然拼", h.types == ["voice_command"],
          str(h.types))

    # 门 ①：上一段自己命中过 → 不拼（否则一句命令会被触发两次）
    h = two_segs(300, first_wake=True)
    check("上一段自己已经命中 → 不再拿它拼第二次", not h.events, str(h.types))

    # 门 ②：说话人不同 → 不拼
    h = two_segs(300, first_speaker="别人")
    check("★ 上一段是**别人**说的 → 不拼（否则「陌生人说的你好」+"
          "「我说的机器」会拼成一个假命中，还记成我说的）",
          not h.events, str(h.types))

    # 门 ④：中间丢过段 → 不拼
    h = two_segs(300, gap_flag=True)
    check("中间丢过段（音频时间轴有洞）→ 不拼",
          not h.events, str(h.types))

    # 拼起来之后仍然没命中 → 什么都不写
    h = two_segs(300, first_text="今天", second_text="天气")
    check("拼起来也不是唤醒词 → 不写事件", not h.events, str(h.types))

    # 第一段不存在时不能崩
    with Harness(matches=match_result(), asr_two_pass_text="机器") as h:
        h.run(make_seg())
        check("没有任何上一段时不崩（第一次说话就是这种情况）",
              not h.events, str(h.types))


# ══════════════════════════════════════════════════════════
# 5. 冷却：唤醒冷却 + 陌生人冷却
# ══════════════════════════════════════════════════════════

def test_cooldowns():
    section("5. 两层冷却（时间下限是硬的，聚类是启发式）")

    cd = float((get_config("hearing") or {}).get("wake_cooldown_seconds", 5.0))
    m = HearingModule()

    check("第一次唤醒不被压住", not m._check_wake_cooldown(1000.0))
    check("冷却内再唤一次 → 被压住",
          m._check_wake_cooldown(1000.0 + cd / 2))
    check("冷却内被压住的次数有计数", m._stats["wake_suppressed"] == 1)
    check("过了冷却 → 又能唤醒", not m._check_wake_cooldown(1000.0 + cd + 0.1))

    # ★ 冷却只在**唤醒被接受**时推进：外人喊一嗓子不该堵住主人
    m2 = HearingModule()
    before = m2._last_wake_at
    with Harness(matches=match_result(score=SCORE_UNKNOWN),
                 asr_text="你好") as h:
        h.run(make_seg())
        check("陌生人喊的那一下写了 person_unknown",
              h.types == ["person_unknown"], str(h.types))
        check("★ 但**不**推进唤醒冷却（否则外人喊一嗓子，主人接下来 5 秒喊不醒它）",
              h.m._last_wake_at is None, str(h.m._last_wake_at))
    check("（对照：模块初始的 _last_wake_at 也是 None）", before is None)

    # 冷却内的第二次本人唤醒：**写事件**，但标记被压住
    with Harness(matches=match_result(),
                 asr_two_pass_text="你好，第一句") as h:
        h.run(make_seg())
        h.asr.two_pass_text = "你好机器，第二句"
        h.run(make_seg())
        check("冷却内第二次唤醒仍然**写事件**（每一句都是新信息）",
              h.types == ["voice_command", "voice_command"], str(h.types))
        check("但第二条标了 wake_suppressed",
              ex_of(h, 1).get("wake_suppressed") is True, str(ex_of(h, 1)))
        check("第一条**没有**标（它不是被压住的那条）",
              "wake_suppressed" not in ex_of(h, 0), str(ex_of(h, 0)))
        d0, d1 = ev_at(h, 0).get("detail"), ev_at(h, 1).get("detail")
        check("两句的 detail 各不相同（没有串味）", d0 != d1, f"{d0!r} vs {d1!r}")
        check("commands 计数是 2（压住的是动作，不是记录）",
              h.stat("commands") == 2)

    # ── 陌生人那两层：同一人只写一条 ──
    ucd = float((get_config("hearing") or {}).get("unknown_cooldown_seconds", 120))
    same = match_result(score=SCORE_UNKNOWN)
    with Harness(matches=same, asr_text="你好") as h:
        h.run(make_seg())
        h.run(make_seg())
        h.run(make_seg())
        check("同一个人连续喊三段 → 只写一条 person_unknown",
              h.types == ["person_unknown"], str(h.types))
        check("计数也是 1（不是 3）", h.stat("unknown_events") == 1)

    # 冷却内来了**第二个**陌生人：进池但不写；冷却到期后补记
    other = {"matches": [{"name": "另一个人", "score": SCORE_UNKNOWN}],
             "mismatched": [], "compared": 1, "total": 2}

    def vec_result(v):
        return v

    with Harness(matches=same, asr_text="你好") as h:
        # 第一段：陌生人甲，写一条
        h.m._embedder.spec = {"ok": True, "vector": [1.0, 0.0, 0.0],
                              "speech_seconds": 1.5, "min_seconds": 0.6}
        h.run(make_seg())
        check("第一个陌生人写了事件", h.types == ["person_unknown"], str(h.types))

        # 第二段：**另一个方向**的向量 → 池子里新的一条，但冷却未过 → 不写
        h.m._embedder.spec = {"ok": True, "vector": [0.0, 1.0, 0.0],
                              "speech_seconds": 1.5, "min_seconds": 0.6}
        h.run(make_seg(start_sample=100000))
        check("冷却内来的第二个陌生人**不写**（时间下限是硬的）",
              h.types == ["person_unknown"], str(h.types))
        check("但它进了池子（不是被丢掉）",
              len(h.m._unknown_recent) == 2, str(len(h.m._unknown_recent)))
        check("池子里那条标着 logged=False（等着冷却到期补记）",
              any(not u["logged"] for u in h.m._unknown_recent))

        # 把上次写入时间往前拨过冷却 —— 模拟"120 秒过去了"
        h.m._last_unknown_at = time.time() - ucd - 1
        h.m._embedder.spec = {"ok": True, "vector": [0.0, 1.0, 0.0],
                              "speech_seconds": 1.5, "min_seconds": 0.6}
        h.run(make_seg(start_sample=200000))
        check("★ 冷却到期后，之前被压住的那位**补记**上来（不是被丢掉）",
              h.types == ["person_unknown", "person_unknown"], str(h.types))
        check("补记的是同一条池子记录（不是新建的）",
              len(h.m._unknown_recent) == 2, str(len(h.m._unknown_recent)))


# ══════════════════════════════════════════════════════════
# 6. 静态检查 + 唯一性
# ══════════════════════════════════════════════════════════

def test_static():
    section("6. 静态检查（唯一写事件的路径 / 不拖重库）")

    import ast

    src = ROOT / "src" / "modules" / "hearing.py"
    text = src.read_text(encoding="utf-8")
    tree = ast.parse(text)

    # 每个节点属于哪个函数 —— 只数"有几处"是不够的，还要问"在哪"：
    # 写事件的那一行如果长在了 `_process` 里，条数照样是 1，
    # 但"所有写入都收敛在一个函数里"这个保证就没了。
    owner = {}
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        for sub in ast.walk(fn):
            owner[id(sub)] = fn.name

    def call_sites(event_type):
        """返回写这个事件类型的**所在函数名**列表"""
        where = []
        for node in ast.walk(tree):
            f = node.func if isinstance(node, ast.Call) else None
            if not (isinstance(f, ast.Attribute) and f.attr == "log_event"):
                continue
            if node.args and isinstance(node.args[0], ast.Constant) \
                    and node.args[0].value == event_type:
                where.append(owner.get(id(node), "?"))
        return where

    check("★ `person_unknown` 只有**一处**写它", call_sites("person_unknown") == ["_emit_unknown"],
          str(call_sites("person_unknown")))
    check("★ `voice_command` 只有一处写它",
          call_sites("voice_command") == ["_emit_command"],
          str(call_sites("voice_command")))
    check("本模块不会写别的事件类型（听觉的写入面就这两个）",
          sorted({w for t in ("person_unknown", "voice_command") for w in call_sites(t)})
          == ["_emit_command", "_emit_unknown"])

    # `_last_unknown_at` 是**时间下限**（不是统计量）。它只在 _emit_unknown
    # 里被赋成 now —— 别处任何一次赋值都会让冷却闸门出现一条绕过去的路。
    advances = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for tgt in node.targets:
            if (isinstance(tgt, ast.Attribute) and tgt.attr == "_last_unknown_at"
                    and not (isinstance(node.value, ast.Constant)
                             and node.value.value is None)):
                advances.append(owner.get(id(node), "?"))
    check("★ `_last_unknown_at` 只在 `_emit_unknown` 里推进（冷却没有旁路）",
          advances == ["_emit_unknown"], str(advances))

    # 同一条对 `_last_wake_at`：它只在 `_check_wake_cooldown` 里推进
    wake_adv = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for tgt in node.targets:
            if (isinstance(tgt, ast.Attribute) and tgt.attr == "_last_wake_at"
                    and not (isinstance(node.value, ast.Constant)
                             and node.value.value is None)):
                wake_adv.append(owner.get(id(node), "?"))
    check("★ `_last_wake_at` 只在 `_check_wake_cooldown` 里推进",
          wake_adv == ["_check_wake_cooldown"], str(wake_adv))

    # ── ★★ 这一条是本次测试**唯一**发现的那个真 bug 的守卫 ──
    # `_cfg()` 只保留 `HEARING_DEFAULTS` 里列过的键，**不报错、不警告**。
    # 所以"源码里读了 X 键、但表里没有 X"的后果是 **X 彻底失效**，
    # 而且代码看起来完全正常。`asr_prompt_pass1` 就是这么丢的 ——
    # 它负责强制简体，丢了之后 Whisper 输出繁体，「機器」匹配不上「机器」。
    from src.modules.hearing import HEARING_DEFAULTS

    # `_process` 里有一句 `cfg = self._cfg`（少打几个字），所以匹配不能只看
    # `self._cfg[...]` —— 那样会把 `cfg["min_asr_segment_ms"]` 当成"没人读"。
    # 先把所有指向 `self._cfg` 的局部名收集起来，再一起匹配。
    cfg_names = {"_cfg"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Attribute) \
                and node.value.attr == "_cfg":
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    cfg_names.add(tgt.id)

    def is_cfg(node):
        # ★ 2026-09-14：`HEARING_DEFAULTS[...]` 也算"被读了"。`voice_reply`
        #   就是这种形状 —— 它**不该**经由 `_cfg()` 读（那个值在 `start()`
        #   时被缓存住，而这个开关要能在飞行中扳），而 `_cfg()` 是它唯一的
        #   另一个入口。`voice_reply_enabled()` 现读 `data/hearing.json`，
        #   读不到才回落到这张表 —— 所以直接读表**就是**在用它。
        #   不加这一条的话，下面"没人读的键是个陷阱"会把一个确实在用的键
        #   报成陷阱，而那条断言的用处正在于它从不误报。
        return ((isinstance(node, ast.Attribute) and node.attr == "_cfg")
                or (isinstance(node, ast.Name) and node.id in cfg_names)
                or (isinstance(node, ast.Name)
                    and node.id == "HEARING_DEFAULTS"))

    read_keys = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and is_cfg(node.value) \
                and isinstance(node.slice, ast.Constant):
            read_keys.add(node.slice.value)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "get" and is_cfg(node.func.value) \
                and node.args and isinstance(node.args[0], ast.Constant):
            read_keys.add(node.args[0].value)

    missing = sorted(k for k in read_keys if k not in HEARING_DEFAULTS)
    check(f"★ 源码里读的每个配置键都在 HEARING_DEFAULTS 里（读了 "
          f"{len(read_keys)} 个）", not missing,
          f"漏了 {missing} —— _cfg() 会把它们**静默丢掉**，"
          f"配置项从此形同不存在")

    # 反向：表里每个键也得真的被读（否则是个没人用的陷阱，下一个人改它没用）
    dead = sorted(k for k in HEARING_DEFAULTS if k not in read_keys)
    check("HEARING_DEFAULTS 里没有「没人读」的键（那种键是个陷阱）",
          not dead, f"没人读：{dead}")

    # YAML 与表同名同义 —— 表里有、YAML 里没有的话，用户改不了它
    import yaml

    yaml_keys = set(((yaml.safe_load(
        (ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
        or {}).get("hearing") or {}).keys())
    absent = sorted(k for k in HEARING_DEFAULTS if k not in yaml_keys)
    check("HEARING_DEFAULTS 的每个键在 default.yaml 里都有（用户改得到）",
          not absent, f"YAML 里没有：{absent}")

    # 提示词必须真的到了 Whisper 手里 —— 上面那条是"表里有"，
    # 这条是"用上了"。两者都必要：加进表里但没人传，一样是失效。
    from src.audio.asr import AsrEngine
    import inspect

    sig = inspect.signature(AsrEngine.transcribe)
    check("asr.transcribe 收 prompt 参数（且它直通 initial_prompt）",
          "prompt" in sig.parameters)
    asr_src = (ROOT / "src" / "audio" / "asr.py").read_text(encoding="utf-8")
    check("asr.transcribe 把 prompt 传给了 initial_prompt",
          "initial_prompt=prompt" in asr_src,
          "不传的话 prompt 参数是个摆设，繁体问题会照旧")

    # 顶层 import 纪律：这个模块的 check()/status() 每 2 秒被调一次
    top = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top += [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            top.append(node.module.split(".")[0])
    check("hearing.py 顶层不 import numpy/onnxruntime/faster_whisper/pyaudio",
          not ({"numpy", "onnxruntime", "faster_whisper", "pyaudio", "cv2"}
               & set(top)), f"顶层 import: {sorted(set(top))}")

    # check() 不许碰设备：这是"每 2 秒调一次"的前提。
    # ★ 必须看 AST 而不是子串 —— `check()` 里有一行
    #   `("pyaudio", "pyaudio")`（依赖名 + 报错文案），子串匹配会把它当成
    #   "check() 里出现了 pyaudio"。第一版就是这么误报的。
    check_fn = [n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == "check"]
    check("找到了 check()（下面几条要往里看）", len(check_fn) == 1)
    inner = list(ast.walk(check_fn[0])) if check_fn else []

    def calls_in(nodes, names):
        """这些节点里有没有调用名为 `names` 之一的函数"""
        hit = []
        for node in nodes:
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            if isinstance(f, ast.Name) and f.id in names:
                hit.append(f.id)
            elif isinstance(f, ast.Attribute) and f.attr in names:
                hit.append(f.attr)
        return hit

    check("★ check() 里一条 PyAudio() 都没有（它每 2 秒被调一次，"
          "一碰设备就是每 2 秒抢一次麦克风）",
          not calls_in(inner, {"PyAudio", "open", "WhisperModel"}),
          str(calls_in(inner, {"PyAudio", "open", "WhisperModel"})))

    def imports_of(path):
        t = ast.parse(path.read_text(encoding="utf-8"))
        got = []
        for node in t.body:
            if isinstance(node, ast.Import):
                got += [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                got.append(node.module.split(".")[0])
        return got

    check("microphone.py 顶层不 import pyaudio（下沉到 start() 里）",
          "pyaudio" not in imports_of(ROOT / "src" / "modules" / "microphone.py"),
          str(imports_of(ROOT / "src" / "modules" / "microphone.py")))

    # ★ 单一设备所有者。多一个 new PyAudio 的地方就多一个"抢设备"的路径，
    #   而那个 bug 的表现是**间歇性的读到全零**（摄像头那轮已经栽过一次）。
    #   同样用 AST：注释里写「不许 PyAudio()」不该算违规，
    #   而真的调用必须被抓住。
    offenders = []
    for p in (ROOT / "src").rglob("*.py"):
        if p.name == "microphone.py":
            continue
        try:
            t = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        if calls_in(list(ast.walk(t)), {"PyAudio"}):
            offenders.append(str(p.relative_to(ROOT)))
    check("★ src/ 里只有 microphone.py 会 new PyAudio（单一设备所有者）",
          not offenders, f"还有：{offenders}")

    check("dispatch_to_agent 这个挂载点还在（上一轮的空存根填上了）",
          "def _dispatch_to_agent" in text)

    # ── ★★ 交接的**结构**约束：ask() 只许被 `_answer` 调，而 `_answer`
    #    只许被 `_dispatch_loop` 调 ──
    #
    # 这条是本轮最贵的一处顺序错误：`ask()` 会把 Ollama 拉满几秒，而
    # `hearing-infer` 是单飞的 —— 它一旦跑在那条线程上，你喊醒它之后再说的
    # 第二句就会被 `INFER_QUEUE_SIZE=2` 丢掉。表现是"它接上对话之后就不听
    # 我说话了"，而日志里干干净净。
    #
    # 用 AST 不用字符串匹配：字符串匹配分不清"调用它"和"注释里提到它"。
    def calls_to(tree_, fname):
        """哪些函数体里**真的调用了** `fname`（名字或属性两种写法都抓）"""
        out = []
        for fn in ast.walk(tree_):
            if not isinstance(fn, ast.FunctionDef):
                continue
            for node in ast.walk(fn):
                if isinstance(node, ast.Call):
                    f = node.func
                    if (isinstance(f, ast.Name) and f.id == fname) \
                            or (isinstance(f, ast.Attribute) and f.attr == fname):
                        out.append(fn.name)
                        break
        return sorted(out)

    ask_callers = calls_to(tree, "ask")
    check("★ 全模块只有 `_answer` 调 `conversation.ask()`"
          "（跑在 hearing-infer 上就会丢你紧接着说的第二句）",
          ask_callers == ["_answer"], f"实际：{ask_callers}")

    answer_callers = calls_to(tree, "_answer")
    check("★ 而 `_answer` 只被 `_dispatch_loop` 调（线程链是闭合的）",
          answer_callers == ["_dispatch_loop"], f"实际：{answer_callers}")

    # ★ 这里得看**引用**不是**调用**：`start()` 里写的是
    #   `target=self._dispatch_loop` —— 它是个参数，不是一次 Call。
    #   只看 Call 的话这条会报"没人起它"，而那是个假红。
    def refs_to(tree_, name):
        out = []
        for fn in ast.walk(tree_):
            if not isinstance(fn, ast.FunctionDef):
                continue
            for node in ast.walk(fn):
                if isinstance(node, ast.Attribute) and node.attr == name:
                    out.append(fn.name)
                    break
                if isinstance(node, ast.Name) and node.id == name:
                    out.append(fn.name)
                    break
        return sorted(out)

    loop_refs = refs_to(tree, "_dispatch_loop")
    check("`_dispatch_loop` 被 `start()` 起成线程",
          loop_refs == ["start"], f"实际：{loop_refs}")

    check("★ 第三条线程有个说得出口的名字（`/modules` 里报线程名时用）",
          '"hearing-dispatch"' in text, "找不到 hearing-dispatch 这个名字")

    # `_emit_command` 里那道回音闸门必须在**接通之前**
    check("★ 回音闸门接在接通那一步之前（不是接完再判断）",
          "not suppressed and not echo and self._cfg" in text,
          "找不到「三道门都要过才接通」那一行")


def test_status_reply_contract():
    section("7b. status() 把「最后一轮回答」和开关下发出去")

    m = HearingModule()
    st = m.status()
    for key in ("last_reply", "voice_reply", "dispatch_queue"):
        check(f"status() 含 {key}", key in st, f"实际键: {sorted(st.keys())}")
    check("没回答过时 last_reply 是 None（不是空 dict —— "
          "网页靠 `at` 判断这条画过没有）", st["last_reply"] is None,
          str(st["last_reply"]))
    check("voice_reply 是个真布尔（网页勾选框直接画它）",
          isinstance(st["voice_reply"], bool), str(st["voice_reply"]))
    check("status() 里读开关**不抛异常**（它每 2 秒被调一次）",
          isinstance(m.status()["voice_reply"], bool))


# ══════════════════════════════════════════════════════════
# 7. 状态与检查的契约（网页靠它渲染）
# ══════════════════════════════════════════════════════════

def test_status_contract():
    section("7. status() / check() 契约")

    m = HearingModule()
    st = m.status()

    for key in ("running", "microphone", "wake_words", "registered", "stats",
                "last", "frame_ms", "thresholds_placeholder", "model_loaded",
                "voiceprint_model", "infer_queue", "unknown_recent"):
        check(f"status() 含 {key}", key in st, f"实际键: {sorted(st.keys())}")

    check("没跑起来时 running 是 False", st["running"] is False)
    check("没跑起来时不给假的「最近听到」", st["last"] is None)

    # ★ 极廉价：网页每 2 秒拉一次。不是性能测试，是**结构性**的 ——
    #   它一旦开始做实事（探设备 / 建 onnx 会话），症状是"整个网页慢慢变卡"
    m.status()
    n = 20
    t0 = time.time()
    for _ in range(n):
        m.status()
    dt = (time.time() - t0) / n * 1000
    check(f"status() 稳定后每次 {dt:.1f}ms（<50ms）", dt < 50,
          "它开始做实事了 —— 应该只读内存里的计数")

    # check() 是 staticmethod，必须能在**没跑起来**时调（网页每 2 秒调一次）
    ok, msg = HearingModule.check()
    check("check() 能返回 (bool, 可读的说明)", isinstance(ok, bool) and bool(msg),
          f"{(ok, msg)}")
    if not ok:
        print(f"      （本机依赖未齐备：{msg[:100]}）")

    # 状态里的阈值占位警告：它是**字符串**，标定完就该变空
    check("thresholds_placeholder 是字符串（标定后可以是空串）",
          isinstance(st["thresholds_placeholder"], str),
          repr(st["thresholds_placeholder"]))


# ══════════════════════════════════════════════════════════
# 6. 交接：问答与出声（第三条线程）
# ══════════════════════════════════════════════════════════

class FakeSpeaker:
    """扬声器桩。**只记不响** —— 测试机上不该真的出声。

    ★ 打桩的位置是 `src.audio.speaker.speaker` **这一个单例名**，
      不是 `SpeakerService` 的某个方法：`hearing.py` 里是
      `from src.audio.speaker import speaker` 现取的，所以换掉这个名字
      就等于换掉了它看到的那台扬声器。
    """

    def __init__(self, accept=True, speaking_until=0.0):
        self.spoken = []
        self.accept = accept            # False = 模拟"队列满，没念出去"
        self.speaking_until = speaking_until

    def speak(self, text):
        self.spoken.append(text)
        return self.accept

    def stop(self):
        pass


class FakeConversation:
    """问答桩：记下被问过什么，回一句能认出来的话。"""

    def __init__(self, reply="好的，我记住了", ok=True, delay=0.0):
        self.asked = []
        self.reply = reply
        self.ok = ok
        self.delay = delay

    def ask(self, text, timeout=None):
        if self.delay:
            time.sleep(self.delay)
        self.asked.append(text)
        if not self.ok:
            return {"status": "error", "error": "Ollama 没起来"}
        return {"status": "ok", "reply": self.reply, "turns": 1}


def test_dispatch():
    section("6. 交接：第三条线程问答 / 出声 / 回音防护")

    import src.audio.speaker as sp_mod
    import src.modules.hearing as h_mod

    m = HearingModule()

    # ── ① 交接**立刻返回**：绝不在这条线程上等 Ollama ──
    conv = FakeConversation(delay=1.0)
    _patch(sp_mod, "speaker", FakeSpeaker())
    try:
        t0 = time.time()
        m._dispatch_to_agent("几点了", {"name": "测试员", "status": "match"}, {})
        dt = time.time() - t0
        check(f"★ `_dispatch_to_agent` 立刻返回（{dt * 1000:.0f}ms，问一次要 1 秒）",
              dt < 0.2, f"{dt:.3f}s —— 它在 hearing-infer 线程上，等不起")
        check("它只是把活儿放进队列", m._dispatch_q.qsize() == 1,
              str(m._dispatch_q.qsize()))
        check("★ 这一条**没有**直接问（`ask` 是另一条线程的事）",
              conv.asked == [], str(conv.asked))
    finally:
        m._drain_dispatch()

    # ── ② 队列满（上一句还在回答）→ 计数、不阻塞、不排队 ──
    m2 = HearingModule()
    _patch(sp_mod, "speaker", FakeSpeaker())
    try:
        extra = {}
        m2._dispatch_to_agent("第一句", {"name": "测试员", "status": "match"}, {})
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            m2._dispatch_to_agent("第二句", {"name": "测试员", "status": "match"},
                                  extra)
        dt = time.time() - t0
        check("队列满时**不阻塞**（多说的那句没有出口，不该把推理线程卡住）",
              dt < 0.1, f"{dt:.3f}s")
        check("★ 而且终端上说得出「为什么没理我」"
              "（静默丢弃会让它变成玄学）",
              "还在回答" in buf.getvalue(), repr(buf.getvalue()))
        check("队列满 → dispatch_dropped +1",
              m2._stats["dispatch_dropped"] == 1,
              str(m2._stats["dispatch_dropped"]))
        check("★ 而且那条 voice_command 上标了 dispatch_dropped"
              "（否则「它不理我」变成玄学）",
              extra.get("dispatch_dropped") is True, str(extra))
        check("队列深度没变（**不排队**：堆到第 5 句时你早不关心了）",
              m2._dispatch_q.qsize() == 1, str(m2._dispatch_q.qsize()))
    finally:
        m2._drain_dispatch()

    # ── ③ 回答：写 `_replies` + 印到终端 + 念出来 ──
    m3 = HearingModule()
    fake_spk = FakeSpeaker()
    _patch(sp_mod, "speaker", fake_spk)
    real_on = h_mod.voice_reply_enabled
    h_mod.voice_reply_enabled = lambda: True
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            m3._answer({"command": "几点了", "speaker": "测试员",
                        "at": 1234.5, "voice_status": "fuzzy", "extra": {}},
                       FakeConversation(reply="现在是下午三点"))
        out = buf.getvalue()
        last = m3._latest_reply()
        check("回答进了 `_replies`（网页靠它显示）", last is not None, str(last))
        check("`at` 沿用**提问那一刻**的时刻（不是回答完的时刻）",
              last.get("at") == 1234.5, str(last))
        check("记下了原始问题与回答",
              last.get("command") == "几点了" and last.get("reply") == "现在是下午三点",
              str(last))
        check("★ 记下了 `voice_status`（事后查得出它凭什么认的人）",
              last.get("voice_status") == "fuzzy", str(last))
        check("CLI 那一路：终端里印出「🤖 Agent: …」",
              "🤖 Agent: 现在是下午三点" in out, repr(out))
        check("开关开着 → 念出来了", fake_spk.spoken == ["现在是下午三点"],
              str(fake_spk.spoken))
        check("`_replies` 里那条标着 voice_reply=True（界面读它）",
              last.get("voice_reply") is True, str(last))
        check("计数：dispatched / spoken 各 +1",
              m3._stats["dispatched"] == 1 and m3._stats["spoken"] == 1,
              f"dispatched={m3._stats['dispatched']} spoken={m3._stats['spoken']}")

        # 开关关掉 → 只出文字
        fake_spk.spoken.clear()
        h_mod.voice_reply_enabled = lambda: False
        with contextlib.redirect_stdout(io.StringIO()):
            m3._answer({"command": "再说一句", "speaker": "测试员", "at": 2.0,
                        "voice_status": "match", "extra": {}},
                       FakeConversation(reply="只有文字"))
        check("★ 开关关掉 → **不出声**，但文字照出",
              fake_spk.spoken == [] and m3._latest_reply().get("reply") == "只有文字",
              f"spoken={fake_spk.spoken}")
        check("而且那条标着 voice_reply=False（界面据此把勾选框画对）",
              m3._latest_reply().get("voice_reply") is False,
              str(m3._latest_reply()))
        check("没念出去这件事有计数（speak_dropped 不涨 —— 是**开关**关的）",
              m3._stats["speak_dropped"] == 0, str(m3._stats["speak_dropped"]))

        # 问答失败 → 不念
        fake_spk.spoken.clear()
        h_mod.voice_reply_enabled = lambda: True
        with contextlib.redirect_stdout(io.StringIO()):
            m3._answer({"command": "失败那种", "speaker": "测试员", "at": 3.0,
                        "voice_status": "match", "extra": {}},
                       FakeConversation(ok=False))
        check("★ 问答失败时**不念**（把「（没能回答：…）」念出来是拿故障当内容播）",
              fake_spk.spoken == [], str(fake_spk.spoken))
        check("但失败也写进 `_replies`（界面上看得见它没答上来）",
              "没能回答" in (m3._latest_reply().get("reply") or ""),
              str(m3._latest_reply()))
        check("失败计数进 dispatch_errors", m3._stats["dispatch_errors"] == 1,
              str(m3._stats["dispatch_errors"]))
    finally:
        h_mod.voice_reply_enabled = real_on
        _patch_restore(sp_mod, "speaker")

    # ── ④ 回音防护：它自己出声期间听见的唤醒词**不接通** ──
    with Harness(matches=match_result(), asr_two_pass_text="你好，几点了") as h:
        _patch(sp_mod, "speaker", FakeSpeaker(speaking_until=time.monotonic() + 5))
        try:
            h.run(make_seg())
            check("★ 它正在出声 → 唤醒词**照样写 voice_command**（不是静默丢弃）",
                  h.types == ["voice_command"], str(h.types))
            check("★ 但**不接通**对话（队列里没有东西）",
                  h.m._dispatch_q.qsize() == 0, str(h.m._dispatch_q.qsize()))
            check("★ 而且那条命令上标着 self_echo=True"
                  "（记忆里查得到「它把自己叫醒了」）",
                  ex_of(h).get("self_echo") is True, str(ex_of(h)))
            check("它也不会再念一遍（speak 一次都没调）",
                  sp_mod.speaker.spoken == [], str(sp_mod.speaker.spoken))
            check("终端上说得明明白白（用户看得见它为什么没应）",
                  "未再触发" in h.printed, repr(h.printed))
            check("★ 它不是靠冷却挡的 —— wake_suppressed 没涨"
                  "（两道防护是**独立**的，不是同一道的两个名字）",
                  h.stat("wake_suppressed") == 0, str(h.stat("wake_suppressed")))
        finally:
            _patch_restore(sp_mod, "speaker")

    # 尾音结束之后（`speaking_until` 已过）→ 正常接通
    with Harness(matches=match_result(), asr_two_pass_text="你好，几点了") as h:
        _patch(sp_mod, "speaker", FakeSpeaker(speaking_until=time.monotonic() - 1))
        try:
            h.run(make_seg())
            check("出声结束之后 → 正常接通（防护**不会**把人也一起挡在外头）",
                  h.m._dispatch_q.qsize() == 1, str(h.m._dispatch_q.qsize()))
            check("这一条没有 self_echo", "self_echo" not in ex_of(h), str(ex_of(h)))
        finally:
            _patch_restore(sp_mod, "speaker")

    # 扬声器状态**读不出来**时不能把唤醒整个堵死
    class BrokenSpeaker:
        """`speaking_until` 一读就炸 —— 模拟扬声器状态拿不到。

        ★ 故意**不**继承 `FakeSpeaker`：它的 `__init__` 会给
          `speaking_until` 赋值，而这个桩把它定义成了只读属性，
          继承过来会在构造时就炸（第一版就是这么挂的）。
        """

        spoken = ()

        @property
        def speaking_until(self):
            raise RuntimeError("扬声器没了")

        def speak(self, text):
            return False

    with Harness(matches=match_result(), asr_two_pass_text="你好，几点了") as h:
        _patch(sp_mod, "speaker", BrokenSpeaker())
        try:
            h.run(make_seg())
            check("★ 扬声器状态读不出来时不拦（宁可答错一次，"
                  "也不要因为一个读数让喊醒它整个失灵）",
                  h.m._dispatch_q.qsize() == 1, str(h.m._dispatch_q.qsize()))
        finally:
            _patch_restore(sp_mod, "speaker")

    # ── ⑤ 开关：现读、写得进去、坏文件不覆盖 ──
    from src.paths import HEARING_PREFS

    real_file = HEARING_PREFS.read_text(encoding="utf-8") \
        if HEARING_PREFS.is_file() else None
    try:
        ok, _ = h_mod.set_voice_reply(False)
        check("写开关成功", ok)
        check("★ 写完**立刻**读得到（不是 start() 时缓存的那种键）",
              h_mod.voice_reply_enabled() is False,
              str(h_mod.voice_reply_enabled()))
        h_mod.set_voice_reply(True)
        check("再扳回来也立刻生效（勾选框来回点是常态）",
              h_mod.voice_reply_enabled() is True)
        HEARING_PREFS.write_text("{这不是 json", encoding="utf-8")
        ok, why = h_mod.set_voice_reply(False)
        check("★ 文件坏了 → **拒绝覆盖**并说明原因（不静默盖掉用户的内容）",
              not ok and "读不出来" in why, why)
        # 读数那条会自己打一行警告（**只打一次**，它每 2 秒被调一次）——
        # 那是给用户在终端看的，收进缓冲区，别混进断言输出里。
        # ★ 2026-09-14：这份记忆搬去了 `src/prefs.py`（视觉那边有第二个同款
        #   开关，写两遍就会漂移），所以复位要按**文件**来，不再是函数属性。
        from src.prefs import warn_state_reset
        warn_state_reset(HEARING_PREFS)
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            got = h_mod.voice_reply_enabled()
            h_mod.voice_reply_enabled()
        check("坏文件时读到的是**配置里的默认值**，不抛异常",
              got is True, "(默认值应当还是 True)")
        check("坏文件会**说一声**（否则用户勾了没反应而日志里干净）",
              "读不出来" in buf.getvalue(), repr(buf.getvalue()))
        check("★ 而且**只说一次**（它每 2 秒被调一次，不能刷屏）",
              buf.getvalue().count("⚠️") == 1, repr(buf.getvalue()))
    finally:
        if real_file is not None:
            HEARING_PREFS.write_text(real_file, encoding="utf-8")


#: `_patch` / `_patch_restore` —— 换掉模块里的某个名字，用完还回去。
#: 写成一对而不是 `with` 上下文，是因为这里要换的东西散在好几个
#: `try/finally` 里，而"忘了还"的后果是**后面所有用例拿着桩跑**
#: （看起来会像"全过"）。所以还的动作也在 `finally` 里，和换的动作配对。
_SAVED = {}


def _patch(mod, name, value):
    _SAVED[(mod.__name__, name)] = getattr(mod, name)
    setattr(mod, name, value)


def _patch_restore(mod, name):
    key = (mod.__name__, name)
    if key in _SAVED:
        setattr(mod, name, _SAVED.pop(key))


def main():
    print("听觉模块判定逻辑验证（src/modules/hearing.py）")
    print("=" * 56)
    print("★ 声纹与 ASR 都是**桩**：这里验的是「哪条路径写什么事件」，")
    print("  不是「认不认得你」「转写得准不准」—— 那两件事要真麦克风，")
    print("  见 diag_voiceprint.py / diag_asr_quality.py")

    test_matrix()
    test_asr_passes()
    test_pass2_prompt_is_live()
    test_join()
    test_cooldowns()
    test_dispatch()
    test_static()
    test_status_contract()
    test_status_reply_contract()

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
