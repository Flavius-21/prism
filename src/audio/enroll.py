"""录入与试音 —— `/voice enroll` 和 `/voice test` 的厚逻辑

## 为什么在 src/ 而不是 main.py

`main.py` 的 `handle_modules_command()` 只做打印与转发，判断都在 manager 里 ——
这样网页那边的开关走的是同一套逻辑。声纹这两条命令照同一条规矩：
**`main.py` 只负责把这里返回的每一行打给用户**，判定与阈值全在这一个文件里。
将来网页侧栏加「录声纹」按钮时，调的是同一个 `enroll()`。

## 为什么录入天生是交互式的

`face_register` 可以是纯工具调用，因为**对着镜头站着不动不需要提示**。
声纹不行：用户不说话就什么也采不到，而且"这一遍太短""这一遍跟前面不像"
都必须**当场**告诉他 —— 三遍录完才说"重来"，用户得从头再念三遍。

所以这里的接口是 `log` + `prompt` 两个回调，而不是一个静默跑完的函数。

## 三道质量闸门（每遍）

| 闸门 | 默认 | 为什么 |
|---|---|---|
| 净语音 >= `enroll_min_seconds` | 1.5s | 太短 → 帧少 → 向量更靠近均值 → 余弦虚高，录进去的是个"谁都不像"的点 |
| 语音占比 >= 0.6 | 0.6 | **这是风险 3b 的正面用法**：静音占比高的素材会把所有人的嵌入拉向同一个点 |
| 与前面各遍均值 cosine >= `enroll_consistency` | 0.60 | 抓"中途换了个人"或"这一遍念岔了" |

★ 注意第三条是**滚动**的：第 2 遍只能和第 1 遍比，样本少所以更抖。
  最终存库时记的是**三遍两两余弦的最小值**（`pairwise_consistency`），
  那才是给人看的那个数 —— 取最小值不取平均，理由见 `voiceprint.py`。

## 两个入口，从「怎么拿到音频」处分岔

| 入口 | 素材 | 一遍 = | 允许单遍 |
|---|---|---|---|
| `enroll()` | 麦克风（人**在场**） | 念一次 | ✗（人就在跟前，重录几乎不费事） |
| `enroll_from_audio()` | 上传的音频文件（人**可能不在场**） | **一个文件** | ✓（没得重录，标低置信度） |

两条路在「手上有了 K 个合格向量」之后汇进同一个 `_store_takes`，规则一模一样；
差别只有 `allow_single` 一个参数。这正是用户拍板的
「单遍允许，但必须明确标记低置信度，不得假装等同于录制 3 次」。
"""

import time

from src.audio import voiceprint as vp
from src.audio.capture import capture_segment, segment_all
from src.audio.segmenter import Segmenter
from src.audio.source import decode_to_pcm16
from src.audio.vad import SileroVad
from src.config import get_config

#: 录入时念的句子。**用长句，不用唤醒词** ——
#: 唤醒词只有 0.8–1.0 秒，拿它录入等于把最差的素材存进库。
#: 唤醒词那一段的余量归 `scripts/diag_voiceprint.py` 验。
ENROLL_SENTENCE = "今天天气不错，我准备出门走走"

#: 网页路径上，「念这一句」出现之后、录音真正开始之前，留多久给人反应。
#:
#: ★ 这个数字不是拍脑袋的，它补的是**网页比 CLI 少掉的那一步**：
#:   CLI 的 `prompt` 接的是 `input()`，用户读完再敲回车，天然就在等；
#:   网页没有这一步 —— 不睡的话，录音在提示出现的**同一瞬间**就开始了，
#:   用户会丢掉前半句。而丢掉前半句的后果不是"少一点"，是
#:   「净语音 ≥ 1.5 秒」那条闸门把整遍判成失败，用户只看到"没采到"，
#:   完全不知道是自己慢了一步。
WEB_PROMPT_LEAD = 2.0

ENROLL_DEFAULTS = {
    "enroll_takes": 3,            # 必须 >1：单遍受嗓子/距离/姿态影响极大
    "enroll_min_seconds": 1.5,    # 每遍的净语音下限
    "enroll_min_ratio": 0.6,      # 每遍的语音占比下限
    "enroll_consistency": 0.60,   # 三遍两两相似度下限
    "enroll_max_retry": 3,        # 同一遍最多重试几次就放弃整组
}

#: 「一遍都没采到」时该去查什么。**数据来源不同，要查的东西不同** ——
#: 麦克风那一路是在问"设备到底有没有在给数据"（silero 的锅还是设备的锅）；
#: 文件那一路设备没问题，问题在文件内容里（纯音乐、只有环境音、音量太小、
#: 采样率不对都会这样）。原来这里写死了麦克风那句话，直接搬到文件那一路
#: 就是**一句正确的废话指向一个查不出问题的脚本**。
_MIC_ABORT_HINT = ("先跑 scripts/diag_vad_segments.py 看看"
                   "麦克风到底有没有在给数据")
_FILE_ABORT_HINT = ("逐个看单行日志里报出来的原因 —— 常见的两种是："
                    "文件里根本没有人声（纯音乐、只有环境音、音量太小）、"
                    "或者文件解不开（格式不对、没下完）。"
                    "**不要**指望「文件里明明有人在说话」这件事，先看日志说了什么")

#: 「这段音频里没切出人声」的那句话。**两处要用同一条**（自动挑段那条路
#: 和预览那条路），所以提出来。两句话若各写一遍，用户在两个入口看到的
#: 是两种说法，「是不是同一件事」就变成了要去读代码才能回答的问题。
_NO_SPEECH_REASON = "这段音频里没切出人声（全是静音、环境音、或者音量太小）"


def _cfg():
    merged = dict(ENROLL_DEFAULTS)
    user = get_config("hearing") or {}
    for k, v in user.items():
        if k in merged and v is not None:
            merged[k] = v
    return merged


def plan():
    """本次录入会怎么录 —— 给 CLI 在开始前先说清楚（"3 遍，约 20 秒"）。

    公开出来是为了让 `main.py` 不必去碰 `_cfg()`：命令层伸手进别人的私有函数，
    下次这里的合并规则一改，那边就会静默用到过期的数。
    """
    c = _cfg()
    return {
        "takes": int(c["enroll_takes"]),
        "min_seconds": float(c["enroll_min_seconds"]),
        "min_ratio": float(c["enroll_min_ratio"]),
        "consistency": float(c["enroll_consistency"]),
        "max_retry": int(c["enroll_max_retry"]),
        "sentence": ENROLL_SENTENCE,
    }


class TakeRecorder:
    """把「录一遍 + 三道闸门」包起来，给录入和试音共用。

    ★ 不拥有设备：只收一个已经拿到的租约。设备生命周期归 `microphone.py`
      的租约机制（第一个租约开、最后一个关），这里多插一手就会让
      「hearing 关掉时把 enroll 的麦克风也带走」这类事发生。

    两个取素材的入口，**共用同一份闸门**（`_gate`）：

    - `record()`     —— 实时，从租约里听一句（`capture_segment`）
    - `record_pcm()` —— 从内存里的一段 PCM 切（`segment_all`）

    `record_pcm` 不需要设备，所以文件录入那条路传 `lease=None` 就行 ——
    **不是为了省一个参数**，是为了让"这条路根本不碰麦克风"在类型上
    就是显然的（拿到 None 还想读帧会立刻炸，而不是安静地抢设备）。
    """

    def __init__(self, lease, embedder=None, vad=None, segmenter=None):
        self.lease = lease
        self.embedder = embedder or vp.SpeakerEmbedder()
        self.vad = vad or SileroVad()
        self.segmenter = segmenter or Segmenter()
        self.frame_ms = []

    def _gate(self, seg, *, floor, ratio_floor):
        """一个 `Segment` → 是否合格 + 向量。返回 dict（结构见 `record`）。

        ★ 抽出来是为了让「对着麦克风说」和「上传一个音频文件」走**同一份**
          质量判据。判据全都挂在 `Segment` 上，而 `Segment` 不知道自己的 PCM
          是从声卡来的还是从 mp3 解出来的 —— 那边界到这里就没有了，所以
          两份判据没有任何理由不一样，而写两遍必然会漂移
          （本项目为"同一份东西写两遍"付过多次学费）。

        只有「怎么拿到这个 `Segment`」留在各自的 `record` / `record_pcm` 里。
        """
        r = self.embedder.embed_segment(seg, min_seconds=floor)
        if not r["ok"]:
            return {"ok": False, "segment": seg, "vector": None,
                    "speech_seconds": r["speech_seconds"],
                    "speech_ratio": seg.speech_ratio,
                    "quality": vp.speech_quality(seg),
                    "reason": f"净语音只有 {r['speech_seconds']:.2f} 秒"
                              f"（要 {floor:.1f} 秒）—— 请把整句念完"}

        if seg.speech_ratio < ratio_floor:
            return {"ok": False, "segment": seg, "vector": None,
                    "speech_seconds": seg.speech_seconds,
                    "speech_ratio": seg.speech_ratio,
                    "quality": vp.speech_quality(seg),
                    "reason": f"静音太多：语音只占 {seg.speech_ratio*100:.0f}%"
                              f"（要 {ratio_floor*100:.0f}%）—— 念的时候别停太久"}

        return {"ok": True, "reason": "", "segment": seg, "vector": r["vector"],
                "speech_seconds": seg.speech_seconds,
                "speech_ratio": seg.speech_ratio,
                "quality": vp.speech_quality(seg)}

    def record(self, *, timeout=20.0, min_seconds=None, min_ratio=None,
               on_frame=None):
        """录一遍并过闸门。返回 dict：

            {ok, reason, vector, speech_seconds, speech_ratio, quality,
             segment}
        `reason` 是**给用户看的一句话**（`main.py` 直接打印），不是错误码 ——
        它是用户唯一能据以改正的信息。
        """
        c = _cfg()
        floor = float(c["enroll_min_seconds"] if min_seconds is None else min_seconds)
        ratio_floor = float(c["enroll_min_ratio"] if min_ratio is None else min_ratio)

        seg = capture_segment(self.lease, self.vad, self.segmenter,
                              timeout=timeout, frame_ms=self.frame_ms,
                              on_frame=on_frame)
        if seg is None:
            return {"ok": False, "segment": None, "vector": None,
                    "speech_seconds": 0.0, "speech_ratio": 0.0, "quality": 0.0,
                    "reason": f"{timeout:.0f} 秒里没听到人说话。"
                              f"确认麦克风没被静音，然后重来一遍"}

        return self._gate(seg, floor=floor, ratio_floor=ratio_floor)

    def record_pcm(self, pcm, *, min_seconds=None, min_ratio=None,
                   max_seconds=None, on_frame=None):
        """从**内存里的一整段 PCM**采一遍（上传的音频文件走这里）。

        返回结构在 `record` 的基础上多两个键：

            n_segments: 这段音频里切出了几段人声
            segments:   `[Segment.to_dict(), ...]`（给界面列出来给用户看）

        ★★ 一个文件 = 一遍（用户拍板的决策）。文件里切出多段时，
        **只取净语音最长的那一段**作为这一遍的素材，**不跨段拼接**：

        - 拼接会把两段之间的静音也算进"这一遍"，而"静音把所有人拉向同一个点"
          是本项目实测过的硬约束（`voiceprint.py` 文件头：异人余弦 0.319 → 0.878）。
        - 更重要的是，把同一个文件里的段"互相印证"当成多遍，会让一致性闸门
          **自证** —— 拿自己证明自己对，而那是用户明确拒绝的选项。
        - 段数**原样报给用户**（`n_segments`），让他自己看得见，而不是替他决定。

        ★ 为什么这里没有"滚动一致性"（`enroll()` 里对第 N 遍的那个检查）：
          那个检查存在的意义是**当场**告诉用户"这一遍跟前面不像，重念一句"，
          因为麦克风录入时人就在跟前、重录几乎不费事。文件录入没有这个交互
          回路（人不在场），而最终那个 `pairwise_consistency` **取的是两两最小
          值**，所以一个"混进来的别人"必然把整组拉下去 —— 同一个失败用它兜。
        """
        c = _cfg()
        floor = float(c["enroll_min_seconds"] if min_seconds is None else min_seconds)
        ratio_floor = float(c["enroll_min_ratio"] if min_ratio is None else min_ratio)

        segs = segment_all(pcm, self.vad, self.segmenter,
                           max_seconds=max_seconds, on_frame=on_frame,
                           frame_ms=self.frame_ms)
        if not segs:
            return {"ok": False, "segment": None, "vector": None,
                    "speech_seconds": 0.0, "speech_ratio": 0.0, "quality": 0.0,
                    "n_segments": 0, "segments": [], "picked": None,
                    "reason": _NO_SPEECH_REASON}

        # ★ 用 enumerate 取下标，**不要** `segs.index(best)`：
        #   `Segment` 是 dataclass，`__eq__` 是逐字段生成的，而字段里有
        #   numpy 数组 —— 一旦真的走到比较，`bool(array)` 会抛
        #   "truth value of an array is ambiguous"。`list.index` 之所以
        #   现在能跑通，靠的是 CPython 在 `PyObject_RichCompareBool` 里的
        #   同一性短路（best 就是 segs 里那个对象）。那条路太细了，不靠它。
        #
        #   并列时取**靠前**的那一段（max 在相等时返回第一个最大值）——
        #   确定性比"哪一段更好"重要，用户看到的是同一份结果。
        picked, best = max(enumerate(segs), key=lambda p: p[1].speech_seconds)

        r = self._gate(best, floor=floor, ratio_floor=ratio_floor)
        r["n_segments"] = len(segs)
        r["segments"] = [s.to_dict() for s in segs]
        # 选中的是哪一段，界面要说清楚 —— 只报"共 N 段"而不说选了哪一段，
        # 用户没法判断挑对人了没有
        r["picked"] = picked
        return r


def _store_takes(vecs, rows, name, model, *, need_consistency, allow_single,
                 nothing_reason, source):
    """把「已经过了逐遍闸门的那几遍」合成一条声纹存下去。**两条路共用这一个**。

    麦克风录入（`enroll`）与文件录入（`enroll_from_audio`）在这里汇合。从
    "手上有了 K 个合格向量"这一刻起，两边的规则**必须一模一样** —— 否则会出现
    "麦克风录的算合格、上传的算不合格"这种没人能解释、也没人会发现的差别。

    两条路只差一个参数 `allow_single`：

    - 麦克风（False）：**不允许单遍**。用户就在现场，重录一遍的成本几乎为零；
      而一份单遍声纹的后果是"以后每次唤醒都安静地把人拒掉"，日志里看不出异常。
    - 文件（True）：**允许单遍**。人不在场，没得重录 —— 这正是用户拍板的
      「允许，但必须标记低置信度，不得假装和三遍等价」。

    Args:
        vecs: 合格的向量（**长度就是最终记进库的 `voice_takes`**）
        rows: 与 vecs 一一对应的给人看的记录
        nothing_reason: 一遍都没采到时，补在 `source` 后面的那句话
        source: "麦克风" / "这些音频文件" —— 只出现在给人看的句子里
    """
    from src.memory.store import store

    if not vecs:
        return {"ok": False, "name": name, "takes": rows, "vector": None,
                "consistency": None, "model": model, "low_confidence": False,
                "reason": f"{source}一遍都没采到。{nothing_reason}"}

    if len(vecs) == 1:
        if not allow_single:
            return {"ok": False, "name": name, "takes": rows, "vector": None,
                    "consistency": None, "model": model, "low_confidence": False,
                    "reason": f"只采到 1 遍。**至少要 2 遍** —— "
                              f"单遍没有可比对的东西，存进去也不知道录得准不准"}
        # ★ 单遍：照存，但**把这件事记下来**。
        #   `voice_takes = 1` 是持久属性（不是从 consistency 推断的），
        #   档案面板据此显示「1 遍 · 低置信度」。见 store._row_to_profile。
        #   一致性**如实记 None**，不编一个数 —— 没有第二遍可比就是没有。
        low, consistency, vector = True, None, vecs[0]
    else:
        consistency = vp.pairwise_consistency(vecs)
        if consistency < need_consistency:
            # ★ 不存。存一份"自己跟自己对不上"的声纹，等于存了个谁都不像的点 ——
            #   而它不会报错，只会在以后每次唤醒时安静地把用户拒掉。
            return {"ok": False, "name": name, "takes": rows, "vector": None,
                    "consistency": consistency, "model": model,
                    "low_confidence": False,
                    "reason": f"这几遍互相只有 {consistency:.2f} 像"
                              f"（要 {need_consistency:.2f}）。**没有入库。**"
                              f"换安静一点的地方、离麦克风近一点，重录一次。"
                              f"（感冒、刚睡醒、边走动边念都会这样）"}
        low, vector = False, vp.mean_vector(vecs)

    # ★ **只有这一处存库**。写成两处（单遍一处、多遍一处）看着更直白，
    #   但那样 `model=` / `name=` 这些参数就有了两份，第二次改动漏掉一边
    #   就是"同一件事两种行为"——本项目为这个付过多次学费。
    #   `test_enroll_from_audio.py` 第 7 节用 AST 数着这件事。
    store.set_voice_embedding(name, vector, model=model,
                              consistency=consistency, takes=len(vecs))
    return {"ok": True, "name": name, "takes": rows, "vector": vector,
            "consistency": consistency, "model": model, "low_confidence": low,
            "reason": ""}


def web_prompt(log, lead=WEB_PROMPT_LEAD):
    """网页路径的 `prompt`：**把提示写进进度，并留出反应时间**。

    两个网页调用点（agent 的 `src/web/app.py` 与独立录入程序的
    `src/web/enroll_app.py`）都用它，不各写一份 —— 这里是"同一份东西
    写两遍就会漂移"最便宜的一处防线。

    为什么必须有 `lead` 那一下睡眠：见 `WEB_PROMPT_LEAD` 的注释。
    睡在**录音开始之前**，所以它不会混进任何一遍的素材里。
    """
    def _prompt(text):
        log(text)
        time.sleep(lead)
    return _prompt


def enroll(lease, name, *, log=print, prompt=None, embedder=None, takes=None,
           abort_hint=_MIC_ABORT_HINT, **kwargs):
    """录 N 遍并入库。返回 dict（ok / reason / consistency / vector / takes）

    Args:
        log: `log(文本)` —— 给人看的每一行。`main.py` 传 `print`
        prompt: `prompt(文本)` —— 每一遍开始前的那句提示。
                **它自己决定要不要等**：CLI 传的是 `input()`（等到敲回车），
                网页传 `web_prompt(log)`（打印 + 睡固定秒数）。
                **不传就是既不提示也不等**（测试用）—— 而"不提示"这件事
                在网页上曾经意味着用户根本不知道要念什么，见 `web_prompt`。
        abort_hint: 某一遍连续失败到底时，告诉用户该去查什么。
                    **默认是麦克风那句**；数据来源换了就要换（见
                    `_MIC_ABORT_HINT` / `_FILE_ABORT_HINT`）
    """
    c = _cfg()
    n_takes = int(c["enroll_takes"] if takes is None else takes)
    need_consistency = float(c["enroll_consistency"])
    max_retry = int(c["enroll_max_retry"])

    rec = TakeRecorder(lease, embedder=embedder)
    model = rec.embedder.model_name
    vecs, rows = [], []

    for i in range(1, n_takes + 1):
        attempt = 0
        while True:
            attempt += 1
            if prompt:
                prompt(f"      请用平常的语速念：「{ENROLL_SENTENCE}」"
                       + (f"（第 {attempt} 次尝试）" if attempt > 1 else ""))
            log(f"  🎙️  第 {i}/{n_takes} 遍 …")
            r = rec.record(**kwargs)

            # ★ 滚动一致性：和**已有各遍的均值**比。
            #   第 2 遍只能和第 1 遍比，样本少、更抖 —— 这是知道的，
            #   所以它只用来抓"明显换了个人/念岔了"，最终判定看三遍的最小值。
            if r["ok"] and vecs:
                c_now = vp.cosine(r["vector"], vp.mean_vector(vecs))
                if c_now < need_consistency:
                    r = {"ok": False, "vector": None,
                         "speech_seconds": r["speech_seconds"],
                         "speech_ratio": r["speech_ratio"], "quality": r["quality"],
                         "segment": r["segment"],
                         "reason": f"这一遍和前面几遍只有 {c_now:.2f} 像"
                                   f"（要 {need_consistency:.2f}）—— 是同一个人念的吗？"}
            if r["ok"]:
                vecs.append(r["vector"])
                rows.append({"index": i,
                             "speech_seconds": round(r["speech_seconds"], 2),
                             "speech_ratio": round(r["speech_ratio"], 3),
                             "quality": r["quality"]})
                log(f"      ✓ 净语音 {r['speech_seconds']:.2f}s，"
                    f"占比 {r['speech_ratio']*100:.0f}%，质量 {r['quality']}")
                break

            log(f"      ✗ {r['reason']}")
            if attempt >= max_retry:
                return {"ok": False, "name": name, "takes": rows, "vector": None,
                        "consistency": None, "model": model,
                        "low_confidence": False,
                        "reason": f"第 {i} 遍连续 {max_retry} 次没采到，整组作废。"
                                  f"{abort_hint}"}

    return _store_takes(vecs, rows, name, model,
                        need_consistency=need_consistency, allow_single=False,
                        source="麦克风", nothing_reason="")


def summarize(result, name=None):
    """`enroll()` 的返回值 → 给用户看的**那一句话**。两个网页共用这一条。

    ★ 为什么值得单独有这么个函数：这句话原来在**两个网页各写了一份**
      （agent 侧栏的 `app.py:_voice_job_main`、独立录入程序的 `enroll_app.py`），
      两份都硬编码「三遍」、都对可能为 `None` 的 `consistency` 做 `:.2f`。
      两个后果，都不会报错：

      1. `enroll_takes` 改成 2 或 4，**两处一起说假话** —— 用户被告知录了
         「三遍」，而真实遍数只有库里那一列知道。
      2. `allow_single` 那条路一旦在网页上放开（`consistency` 就是 `None`），
         `None:.2f` 直接 `TypeError`。现在被 `allow_single=False` 挡着，
         是个**哑雷**。

      ⇒ 遍数从结果里**数**，一致性没测就如实说"没测"。
        这正是本项目那条老规矩：同一份东西写两遍一定会漂移。
    """
    if not result.get("ok"):
        return f"没录上：{result.get('reason')}"
    who = (name or result.get("name") or "").strip()
    n = len(result.get("takes") or [])
    c = result.get("consistency")
    # ★ 本轮把 `{c:.2f}` 那个**小数**砍了：用户拿它做不了任何决定，
    #   而且这句话已经是「N 遍，N 遍之间最低相似度 …」—— 遍数说了两遍。
    #   留下的是"一致性**根本没测出来**"这件事，它是"这条声纹为什么
    #   不可信"的一半答案，而且**旧库里的老记录就是这种形状**
    #   （2 遍以上而 consistency 是 null）。
    tail = "" if c is not None else "，一致性没测出来"
    return (f"已记住 {who} 的声音：{n} 遍{tail}" if who
            else f"已记住这个声音：{n} 遍{tail}")


def enroll_from_audio(files, name, *, log=print, embedder=None, allow_single=True,
                      **kwargs):
    """从**音频文件**录入声纹 —— 人不在场时用。

    用户拍板的两条规格，与 `enroll()` 的差别都在这里：

    1. **一遍 = 一个音频文件**，不是文件里的一个段。
       一个文件里切出多段时取**净语音最长的那一段**（`TakeRecorder.record_pcm`），
       **不跨段拼接**，take 数 = 合格文件数。
       ⚠️ 曾经的提案是"按合格段数分遍"，那等于把同一段录音自动切成三份当三遍 ——
       一致性闸门随即变成**自证**（拿自己证明自己对），正是用户明确拒绝的。
    2. **允许只传一个文件**（`allow_single`），结果是 `consistency = None`、
       `voice_takes = 1`、`low_confidence = True`。档案面板会显示出来 ——
       低置信度声纹是"以后每次唤醒都安静地把人拒掉、日志里看不出异常"的东西，
       它必须看得见。

    ★ 坏文件不静默跳过：每个文件的结果都在 `rejected` 里，带一句给用户看的原因。

    Args:
        files: `[(文件名, 字节), ...]`。**只读进内存，不落盘** ——
               `decode_to_pcm16` 用 `io.BytesIO`，所以原件的唯一副本
               在这几秒里活着，程序从来没写过它
        allow_single: 是否允许只成一个 take。默认 True（这是文件那条路的意义）
    Returns:
        dict，含 ok / name / takes / rejected / vector / consistency /
        low_confidence / model / reason
    """
    c = _cfg()
    need_consistency = float(c["enroll_consistency"])

    rec = TakeRecorder(None, embedder=embedder)      # **不租设备**：数据来自内存
    model = rec.embedder.model_name
    vecs, rows, rejected = [], [], []

    for fname, data in files:
        try:
            pcm = decode_to_pcm16(data)
        except ValueError as e:
            rejected.append({"file": fname, "reason": str(e)})
            log(f"  ✗ {fname}：{e}")
            continue

        log(f"  🎧 {fname} …")
        r = rec.record_pcm(pcm, **kwargs)
        if not r["ok"]:
            rejected.append({"file": fname, "reason": r["reason"]})
            log(f"      ✗ {r['reason']}")
            continue

        vecs.append(r["vector"])
        rows.append({"index": len(vecs), "file": fname,
                     "speech_seconds": round(r["speech_seconds"], 2),
                     "speech_ratio": round(r["speech_ratio"], 3),
                     "quality": r["quality"],
                     # 共切出几段 / 用了第几段 —— 用户要看得出"程序挑了哪一段"，
                     # 否则"录错了人"这件事在界面上是完全不可见的
                     "n_segments": r["n_segments"], "picked": r["picked"]})
        log(f"      ✓ 净语音 {r['speech_seconds']:.2f}s，"
            f"占比 {r['speech_ratio']*100:.0f}%（共切出 {r['n_segments']} 段，"
            f"用了第 {r['picked'] + 1} 段）")

    out = _store_takes(vecs, rows, name, model,
                       need_consistency=need_consistency,
                       allow_single=allow_single,
                       source="这些音频文件", nothing_reason=_FILE_ABORT_HINT)
    out["rejected"] = rejected

    # ★ 一遍都没成的时候，`_FILE_ABORT_HINT` 那句（"看每一段报出来的净语音
    #   时长"）是**指错方向**的 —— 文件要是压根没解码成功，就根本没报过段。
    #   所以把那几个文件名直接写进结论里：用户手上是一堆文件，
    #   只说"没采到"等于让他自己一个个试。
    if rejected and not out["ok"]:
        names = "、".join(x["file"] for x in rejected[:3])
        more = f" 等 {len(rejected)} 个" if len(rejected) > 3 else ""
        out["reason"] += f"　用不了的文件：{names}{more}"
    return out


#: 一次预览里**每个文件**最多列出几段。
#:
#: 不是性能问题（每段嵌入约 10ms），是**可读性**问题：一段 10 分钟的录音能切出
#: 上百段，把上百行文字摆给用户挑，他不会挑，只会随便点一个 —— 那就比自动挑
#: 最长段还糟（自动挑至少是一贯的）。截断了会**说出来**（`truncated`），
#: 让他自己决定要不要换一段更短的素材。
PREVIEW_MAX_SEGMENTS = 20


def preview_audio(files, *, embedder=None, asr=None, log=print,
                  max_segments=PREVIEW_MAX_SEGMENTS):
    """上传的音频 → **一段一行**（转写文字 + 净语音时长 + 嵌入）。**不写库。**

    ## 为什么要有这条路

    `enroll_from_audio` 那条路是「一个文件算一遍，自动挑净语音最长的那一段」。
    那在"用户手上就是一个人的一段话"时没问题，但一个文件里**两个人说话**时，
    自动挑段会**静默录错人** —— 而这是用户明确要求要避免的场景（他说的原话是
    「先转写出来让用户挑段」）。

    所以这条路把每一段都摆出来：文字、净语音秒数、能不能选。**由用户点。**

    ## 只留特征，不留音频

    每行带 `embedding`（声纹向量），**不带 PCM**。原件在 `decode_to_pcm16`
    之后就没有第二个副本了，函数返回时连 PCM 也出了作用域。
    与照片那条路（`face_flow.inspect_photo`）同一个规矩，理由也一样：
    反过来做（先把素材缓存起来、等用户点完再算特征）会让几 MB 的录音
    在内存里躺着等一个可能永远不来的点击 —— 而那正是"只留特征"这条规矩
    最容易被绕开的地方。

    ## ★ 转写只发生在**选得动的那几段**上

    没过闸门的段（净语音不够长、静音太多）**不送 Whisper**：`text` 是空串，
    并且它在界面上是点不动的。这条不只是省时间，更是防幻觉 —— Whisper 在
    0.3 秒的素材上会凭空编出一句话（见 `asr.py` 文件头），而那句话会**原样
    显示在用户眼前**，就挂在一段"太短"的行上，用户会以为那就是录音里说的。
    不产生，就没有被误读的可能。

    顺带，这条正好实现了 `hearing.min_asr_segment_ms` 那条规矩（净语音短于此
    只做声纹、不送 Whisper），而且是**结构性**实现的 —— 不需要去读那个配置键：
    "选得动"的门槛（`enroll_min_seconds`，1.5 秒）本来就在它（0.5 秒）之上。

    Args:
        files: `[(文件名, 字节), ...]`，与 `enroll_from_audio` 同一形状。
               **只读进内存，不落盘**
        asr: 转写引擎。不传就用全局共享的那一个（`src.audio.asr.asr`）——
             它加载一次要一两秒，每次预览都新建一个是不可接受的。
             注入的桩引擎要有 `transcribe(pcm, prompt=)` 与 `default_prompt()`
        max_segments: 每个文件最多列出几段，见 `PREVIEW_MAX_SEGMENTS`
    Returns:
        {
          ok,              # 至少有**一个文件**切出了段
          model,           # 产出这些嵌入的声纹模型名（入库时要用）
          files: [{file, ok, reason, n_segments, truncated, segments}],
          reason,          # 整体失败时给用户看的一句话
        }
        每段：
          {index, text, note, speech_seconds, speech_ratio, quality,
           ok, reason, vector}
        **每一行都可以原样喂给 `enroll_from_picked`**（键名是 `vector`，
        与那条路读的是同一个名字）。`vector` 是**不能出进程**的东西，
        给浏览器看之前要过 `preview_for_ui()`。
    """
    if asr is None:
        # ★ 下沉到函数里 import：`src.audio.asr` 顶层就 import numpy 和
        #   faster-whisper 那一串，而 `enroll.py` 是 `/voice enroll` 也在用的
        #   文件 —— 不该为了"可能有一次预览"把代价摊到每一次 CLI 录入上。
        from src.audio.asr import asr as asr_singleton

        asr = asr_singleton

    c = _cfg()
    floor = float(c["enroll_min_seconds"])
    ratio_floor = float(c["enroll_min_ratio"])
    prompt = asr.default_prompt()

    rec = TakeRecorder(None, embedder=embedder)      # **不租设备**：数据来自内存
    model = rec.embedder.model_name

    out = []
    for fname, data in files:
        try:
            pcm = decode_to_pcm16(data)
        except ValueError as e:
            out.append({"file": fname, "ok": False, "reason": str(e),
                        "n_segments": 0, "truncated": False, "segments": []})
            log(f"  ✗ {fname}：{e}")
            continue

        segs = segment_all(pcm, rec.vad, rec.segmenter, frame_ms=rec.frame_ms)
        if not segs:
            out.append({"file": fname, "ok": False, "reason": _NO_SPEECH_REASON,
                        "n_segments": 0, "truncated": False, "segments": []})
            log(f"  ✗ {fname}：{_NO_SPEECH_REASON}")
            continue

        n_all = len(segs)
        truncated = n_all > max_segments
        rows = []
        for i, seg in enumerate(segs[:max_segments]):
            # ★ 闸门与自动挑段那条路是**同一个** `_gate`（同一个 `TakeRecorder`
            #   实例调的），所以"什么算合格"在两处不可能不一样。差别只在于
            #   这里把不合格的段**也列出来**（带原因），而不是默默跳过：
            #   用户看得见"这里还有一段，但它太短"。
            g = rec._gate(seg, floor=floor, ratio_floor=ratio_floor)
            text, note = "", ""
            if g["ok"]:
                r = asr.transcribe(seg.pcm, prompt=prompt)
                text = (r.get("text") or "").strip()
                if not text:
                    # 模型没吐字 / 全被幻觉过滤挡下。**那一段仍然可选**
                    #   —— 声纹不需要文字，文字只是给用户认人的线索。
                    note = "没转写出文字（" + str(r.get("reason") or "空") + "）"
            rows.append({
                "index": i,
                "text": text,
                "note": note,
                "speech_seconds": round(g["speech_seconds"], 2),
                "speech_ratio": round(g["speech_ratio"], 3),
                "quality": g["quality"],
                "ok": g["ok"],
                "reason": g["reason"],
                # ★ 键名就叫 `vector`，不叫 `embedding` —— 因为**这一行会被
                #   原样喂给 `enroll_from_picked`**，而那边读的是这个流水线上
                #   一贯的名字（`embed_segment` 出 `vector`、`_gate` 出
                #   `vector`、`_store_takes` 收 `vecs`）。
                #   两个名字岔开过一次：预览叫 `embedding`、入库读 `vector`，
                #   于是"用户点了一段，程序说「这一段没有被算出声纹」" ——
                #   而每一行明明都带着嵌入。是 `test_enroll_from_audio.py`
                #   第 9e 节（真预览 → 真入库）把它逼出来的。
                "vector": g["vector"],
            })

        pickable = sum(1 for r in rows if r["ok"])
        out.append({"file": fname, "ok": True, "reason": "",
                    "n_segments": n_all, "truncated": truncated,
                    "segments": rows})
        log(f"  🎧 {fname}：切出 {n_all} 段，其中 {pickable} 段可以选"
            + (f"（只列了前 {max_segments} 段）" if truncated else ""))

    if not any(f["segments"] for f in out):
        return {"ok": False, "model": model, "files": out,
                "reason": "这些音频文件里一段人声都没切出来。" + _FILE_ABORT_HINT}
    return {"ok": True, "model": model, "files": out, "reason": ""}


def preview_for_ui(result):
    """`preview_audio` 的结果 → **能给浏览器看**的版本（把 `vector` 去掉）

    ★ 为什么是一个函数，而不是在 `enroll_app.py` 里对每一行
      `del row["vector"]`：那样会**就地改掉缓存里那一份**（字典是同一个
      对象），于是用户点选时拿到的是 None —— 一个"只有真的去点了才会发生"
      的 bug，而且它长得像"用户没选对"。

    ★ 用"排除某几个键"而不是"只留某几个键"：新加的展示字段默认是**可见**的，
      而危险的方向是反过来（新加一个敏感的键，忘了加进白名单，于是它悄悄
      出现在页面上）。这里真正要挡住的那个键是 `vector`，它就在隔壁
      那个函数里，改的时候看得见。
    """
    return {
        "ok": result.get("ok"),
        "model": result.get("model"),
        "reason": result.get("reason", ""),
        "files": [
            {**{k: v for k, v in f.items() if k != "segments"},
             "segments": [{k: v for k, v in s.items() if k != "vector"}
                          for s in f.get("segments") or []]}
            for f in result.get("files") or []
        ],
    }


def enroll_from_picked(picked, name, *, model, log=print, allow_single=True):
    """用户在预览里**点选**的那几段 → 声纹入库

    ## ★★ 一遍 = 一个文件，点选这条路**也**守这条规矩

    （用户拍板的决策 1，原文见 `enroll_from_audio` 的文档与计划。）

    用户在一个文件里点了 3 段时，看上去像"3 遍"。但它不是：同一场录音里的
    3 段共用同一支麦克风、同一个距离、同一个时刻的嗓子和情绪 —— 它们之间的
    一致性**天生就高**，拿它当"三遍互相印证"算出来的高置信度是**自证**
    （拿自己证明自己对），正是用户明确拒绝的那一支。

    所以这里按**文件**分组：同一个文件里被点中的多段，先用 `mean_vector`
    合成**一个**向量（声纹出来的向量本来就已 L2 归一，`mean_vector` 就是
    正确的那个合并方式），take 数 = **去重后的文件数**。
    一个文件里点 3 段的结果因此是：1 遍 → `consistency = None` →
    **低置信度**，和只点 1 段完全一样。这是如实的。

    平均**向量**与"不跨段拼接音频"不冲突：每个向量各自由那一段的
    `speech_pcm()` 算出来（净语音），没有把段间的静音混进去 ——
    见 `segmenter.py` 文件头那条硬约束。

    Args:
        picked: `preview_audio` 给出的那些行。至少要 `file` / `index` /
                `vector` / `speech_seconds` / `speech_ratio` / `quality`。
                **向量必须来自 `preview_audio`** —— 别的来源意味着可能
                拿 A 模型算的向量当 B 模型的入库，两边的相似度是无意义的数，
                而且不报错
        model: 产出这些向量的声纹模型名。**必填**，理由同 `set_voice_embedding`
        allow_single: 见 `_store_takes`。默认 True —— 用户点了一段也算数，
                      只是会被标成低置信度
    Returns:
        `_store_takes` 的返回，外加 `rejected`（点了但用不了的那几段及原因）
    """
    c = _cfg()
    need_consistency = float(c["enroll_consistency"])

    #: file → {"vecs": [...], "idx": [...], "secs": [...], "ratios": [...],
    #:          "quals": [...], "texts": [...]}
    by_file = {}
    order = []                 # 保持用户点选的先后，让 take 编号可预测
    rejected = []
    seen = set()

    for p in picked or []:
        key = (p.get("file"), p.get("index"))
        if key in seen:
            # 同一段点两次只算一次。**不是**为了让数字好看：两遍一模一样的
            # 素材算出来的余弦必然是 1.0，一并入就把一致性拉高。
            # （照片那条路有同样的去重，理由同。）
            continue
        seen.add(key)

        if not p.get("ok", True) or p.get("vector") is None:
            rejected.append({"file": p.get("file"), "index": p.get("index"),
                             "reason": p.get("reason") or "这一段没有被算出声纹"})
            continue

        fname = p.get("file")
        if fname not in by_file:
            by_file[fname] = {"vecs": [], "idx": [], "secs": [], "ratios": [],
                              "quals": [], "texts": []}
            order.append(fname)
        g = by_file[fname]
        g["vecs"].append(p["vector"])
        g["idx"].append(p.get("index"))
        g["secs"].append(float(p.get("speech_seconds") or 0.0))
        g["ratios"].append(float(p.get("speech_ratio") or 0.0))
        g["quals"].append(float(p.get("quality") or 0.0))
        g["texts"].append((p.get("text") or "").strip())

    vecs, rows = [], []
    for fname in order:
        g = by_file[fname]
        vecs.append(vp.mean_vector(g["vecs"]))
        rows.append({
            "index": len(vecs),
            "file": fname,
            "segments": g["idx"],
            # 净语音秒数**相加**：这是这一段素材实际有多少语音
            "speech_seconds": round(sum(g["secs"]), 2),
            # ★ 占比取**最差**的那一段，不取平均。平均会把"其中一段静音很多"
            #   这件事抹掉，而静音占比高正是本项目实测过的那个硬风险
            #   （voiceprint.py 文件头：异人余弦 0.319 → 0.878）。
            "speech_ratio": round(min(g["ratios"]), 3),
            "quality": round(sum(g["quals"]) / len(g["quals"]), 3),
            "n_segments": len(g["idx"]),
            "text": " / ".join(t for t in g["texts"] if t),
        })
        log(f"  ✓ {fname}：用 {len(g['idx'])} 段合成 1 遍，"
            f"净语音 {rows[-1]['speech_seconds']}s")

    # 「一段都没选」和「选的都用不了」是**两个不同的原因**，给用户的话
    #   必须不一样 —— 前者要他去点一下，后者要他换素材。
    if rejected:
        nothing = (f"你点的 {len(rejected)} 段全都用不了"
                   f"（每一段的原因在 rejected 里）")
    else:
        nothing = "你一段都没选 —— 在上面的列表里点一下要用来录音的那几段"

    out = _store_takes(vecs, rows, name, model,
                       need_consistency=need_consistency,
                       allow_single=allow_single,
                       source="这些片段", nothing_reason=nothing)
    out["rejected"] = rejected
    return out


def verify(lease, *, log=print, prompt=None, embedder=None, top_k=3, **kwargs):
    """`/voice test` —— 说一句，看看它认为你是谁。**不写记忆、不改库。**

    这是**用户端验收声纹可不可用的唯一工具**，比看阈值有用得多：
    阈值是个抽象的坐标，而"我说一句，它说是我，0.71"是能直接判断的。
    """
    from src.memory.store import store
    from src.audio.voiceprint import decide

    rec = TakeRecorder(lease, embedder=embedder)
    model = rec.embedder.model_name

    if prompt:
        prompt("      随便说一句话（两三秒）")
    log("  🎙️  在听 …")
    r = rec.record(**kwargs)
    if not r["ok"]:
        return {"ok": False, "reason": r["reason"],
                "spoken": {"seconds": round(r["speech_seconds"], 2),
                           "ratio": round(r["speech_ratio"], 3)}}

    result = store.best_voice_match(r["vector"], model=model, top_k=top_k)
    verdict = decide(result, model=model)
    return {"ok": True, "reason": "", "verdict": verdict, "raw": result,
            "spoken": {"seconds": round(r["speech_seconds"], 2),
                       "ratio": round(r["speech_ratio"], 3)}}
