"""Whisper 转写 —— 常驻引擎、两遍提示、幻觉过滤

## 为什么必须有这一层，而不是每次 `WhisperModel(...)`

`vision_tools.py` 的文件头把「每次调用重新加载模型」列为第一宗罪。
Whisper base 加载要 1–2 秒，而 `hearing` 是**常驻**在听的 —— 它每个段
都要转写一次。每次重建模型的话，第一条语音命令要等 2 秒才开始转写，
而且那 2 秒里模型加载会跟 Ollama 抢 CPU。

## ★★ 两遍转写 —— 实测出来的，方案原先漏了

原设计是「拿 Whisper 转写文本匹配唤醒词」。**实测证明这一条单独用会静默失效**：
Whisper base 在**孤立的 1.5–2.5 秒短句**上把「你好机器」转成「你好,七七」
「你好,激氣」「你好,亲戚」—— 音听对了，字全填错（都是音近字）。
**12 条正样本里只中 5 条。** 而把同一句嵌进 5 秒的长句里就认对了。

于是变成两遍：

| 遍 | 提示 | 作用 | 正样本 | 负样本 |
|---|---|---|---|---|
| pass1 | 「以下是普通话的句子。」 | **强制简体** | 9/12 | 0/10 |
| pass2 | 「你好机器。」 | 偏置解码器认那个短词 | 3/12 | 0/10 |
| **并集** | | | **12/12** | **0/10** |

两条提示各有一条不可替代的作用，缺一不可：

- **pass1 的「普通话」提示是为了强制简体。** 不加任何提示时 Whisper **输出繁体**
  （「今天天氣不錯」「現在積點了」）—— 而「机器」的繁体是「機器」，
  **唤醒词会匹配不上**，写进记忆的转写也会是繁体。
- **pass2 的唤醒词提示是为了偏置解码器。** 但它有反作用：**长句里加了它，
  模型会把唤醒词当成"已说过的上文"整个丢掉**
  （「你好机器，帮我看看今天天气」→「帮我看看今天天气。」）。
  所以它**只能当第二遍、只在 pass1 未命中时跑。**

## ★ 这里有一处我故意偏离了方案，方向是"更严"

方案写的是「pass2 仅 pass1 未命中时跑」。照字面，pass1 **被幻觉过滤清空**
也算"未命中"，于是 pass2 会跑。**不跑。** 理由：

pass1 被清空 = 模型自己判断"这段没有人说话"。在「没有人说话」的音频上
再加一句唤醒词提示去偏置解码器，那不是"补救"，那是**在噪声上诱导它编出
唤醒词** —— 而误唤醒正是本模块唯一危险的那一侧（下一轮接上对话后，
误唤醒 = agent 对电视机应答）。

pass2 真正要治的病是"**有人说了、音也对、字填错了**"。那种情况 pass1
给出的是一串**非空**的错字，不是空串。所以清空时跳过 pass2 完全不影响
它的疗效。代价：真的在极短促的一声「你好机器」上 pass1 报"无语音"时，
我们漏掉它 —— 与误唤醒相比，这笔买卖划算。

## ★ 幻觉过滤挡的是什么、挡不住什么

`no_speech_prob > 0.6` 丢弃、`avg_logprob < -1.0` 丢弃、
`condition_on_previous_text=false`（开着会让它在批处理里自我循环、
重复上一段的话）。**这三个都挡不住"唤醒词被认成音近字"** —— 实测认错的
那几条 `no_speech_prob` 只有 0.03–0.08（"非常确信"），`avg_logprob`
比认对的还高。它们挡的是**在纯噪声/音乐上凭空编出整句话**。

**残留风险要写明白**：过滤会把"真的轻声说话"也丢掉（漏记）。
这是有意的取舍 —— 漏记一段真话的代价是少一条记录；
写进一句没人说过的话的代价是**记忆被污染且不可逆**。

## ★★ int16 关卡：喂 float 给 Whisper 是静默失效

`faster_whisper.WhisperModel.transcribe(audio)` 在收到 `np.ndarray` 时
**直接拿去做特征，不做任何 dtype 转换**（只有收到路径/文件对象时才走
`decode_audio`，而那条路会把 s16 转成 float32）。

⇒ 所以一个 int16 的 ndarray 喂进去，模型看到的是 ±32768 量级的值 ——
**不报错**，只是转写结果变成一段毫无关系的文字。这与
`voiceprint._embed_pcm16` 那条 int16 关卡是同一个坑的两次出现。

所以这个模块的公开入口只收 **int16**（整条流水线的线上格式），
转换在内部用 `fbank.pcm16_to_float` 做一次。想传 float 进来是做不到的。
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from src.config import get_config
from src.paths import WHISPER_DIR

#: 本模块消费的配置键。**YAML 里那份和这份必须同名同义。**
ASR_DEFAULTS = {
    "asr_model": "base",
    "asr_device": "cpu",            # 显存全留给 qwen3.5:9b。改 cuda 会**静默**抢显存
    "asr_compute_type": "int8",     # 实测 int8 全面快于 float32（3.7s 语音 0.52s vs 1.43s）
    "asr_threads": 2,               # 别把 CPU 吃满、拖垮 Ollama 出字。4 线程只快约 20%
    "asr_language": "zh",           # 显式指定，不做语言检测（省一整遍）
    "asr_beam_size": 1,             # 贪心解码。唤醒词匹配靠"有没有那几个音"，不是字面精确
    "asr_condition_on_previous": False,
    "asr_prompt_pass1": "以下是普通话的句子。",
    "asr_prompt_pass2": "你好机器。",
    "asr_no_speech_prob_max": 0.6,
    "asr_avg_logprob_min": -1.0,
}


def _cfg():
    merged = dict(ASR_DEFAULTS)
    user = get_config("hearing") or {}
    for k, v in user.items():
        if k in merged and v is not None:
            merged[k] = v
    return merged


def default_prompt():
    """转写的默认提示词（`asr_prompt_pass1`）

    ★ 公开出来是为了让**别处不必再写一遍那句话**。独立录入程序预览音频时
      也要转写成简体，而提示词一旦在那边另写一份，就又是一份会和这里漂移的
      真相 —— 这句话在本项目已经栽过一次（`asr_prompt_pass1` 漏出
      `HEARING_DEFAULTS` → Whisper 输出繁体 → 唤醒词静默失效）。

    ⚠️ 注意 `AsrEngine.transcribe(prompt=None)` 的语义是「**不加提示**」，
      不是「用默认提示」。要默认那句得显式传 `default_prompt()`。
      （`transcribe_file` 是另一个约定：它的 `prompt=None` 表示用默认值。
      两个不同约定是历史遗留，别照着推。）
    """
    return str(_cfg()["asr_prompt_pass1"])


def split_segments(raw, *, max_ns, min_lp):
    """faster-whisper 的段 → `(kept, dropped)`。**幻觉过滤只有这一份实现。**

    ★ 为什么必须抽出来：它原来在 `transcribe()` 和 `transcribe_file()` 里
      各写了一遍，而两遍**已经不一样了** —— 一份带 `drop`/`start`/`end`、
      另一份没有；一份计入 `filtered_segments` 统计、另一份没计。
      这种漂移不会报错，只会让"同一个判断在两条路上给出不同结果"，
      而 `speech_to_text` 工具走的正是第二条路。

    判据（两个都是**严格**不等式，边界落在"保留"那一侧 ——
    宁可多留一段可疑的，也不要悄悄丢掉用户真的说过的话）：
      · `no_speech_prob > max_ns` → 丢（模型自己说这段没人说话）
      · `avg_logprob < min_lp`   → 丢（模型自己说它没把握）

    ★ 这两条**挡不住"唤醒词被认成音近字"**（实测那种失败的两个指标都很正常），
      它们挡的是"在纯噪声/音乐上凭空编出整句话"。别指望它们解决召回问题。
    """
    kept, dropped = [], []
    for s in raw:
        ns = float(getattr(s, "no_speech_prob", 0.0) or 0.0)
        lp = float(getattr(s, "avg_logprob", 0.0) or 0.0)
        item = {
            "text": (getattr(s, "text", "") or "").strip(),
            "start": round(float(getattr(s, "start", 0.0) or 0.0), 2),
            "end": round(float(getattr(s, "end", 0.0) or 0.0), 2),
            "no_speech_prob": round(ns, 3),
            "avg_logprob": round(lp, 3),
        }
        if ns > max_ns or lp < min_lp:
            item["drop"] = "no_speech_prob" if ns > max_ns else "avg_logprob"
            dropped.append(item)
        elif item["text"]:
            kept.append(item)
    return kept, dropped


def resolve_model_dir(name=None):
    """模型名 → 本地目录。**找不到就返回 None，绝不回落到仓库名。**

    ★ 这一条是硬性的：`WhisperModel("base")` 这种**仓库名**写法会让
      faster-whisper 转交 huggingface_hub 去下载。落点由 `HF_HOME` 决定，
      而 `HF_HOME` 只在真的 import 过 `src.paths` 的进程里才设得住 ——
      C 盘上那个 `%USERPROFILE%\\.cache\\huggingface` 就是这条路的默认落点。
      给本地目录路径则完全不碰网络，「模型在哪」没有第二种可能。

    目录名的约定来自落盘方式：`faster-whisper-base`（`src/paths.WHISPER_DIR` 下）。
    也认直接给路径的写法（`asr_model: D:/somewhere/model`）。
    """
    name = str(name if name is not None else _cfg()["asr_model"]).strip()
    if not name:
        return None

    p = Path(name)
    if p.is_dir():                       # 直接给的就是目录
        return p

    if not WHISPER_DIR.is_dir():
        return None
    for cand in (WHISPER_DIR / f"faster-whisper-{name}", WHISPER_DIR / name):
        if cand.is_dir() and (cand / "model.bin").is_file():
            return cand
    return None


class AsrEngine:
    """faster-whisper 的包装：一段 PCM → 文字（带幻觉过滤）

    用法：

        asr = AsrEngine()
        r = asr.transcribe(pcm_int16, prompt=...)      # 单遍
        r = asr.transcribe_two_pass(pcm, match_fn=...) # 两遍（唤醒词用）

    ## 线程模型：**单飞**

    同一时刻只跑一次转写（一把锁）。两个理由：
      · ctranslate2 的模型不是为并发调用设计的，交错调用会争内部缓冲
      · 更重要的是**不该并发**：Whisper 和 Ollama 已经在抢 CPU 了
        （`asr_threads=2` 就是为了给 Ollama 留出余量），再让它自己并行
        等于把那个数字悄悄翻倍

    锁是**阻塞**的，不是 try-acquire —— 调用方（`hearing-infer` 线程）
    在队列里等本来就等价于排队，返回"忙"反而要调用方自己处理重试。
    但争用会被计数（`contended`），因为"它为什么变慢了"需要有东西可查。
    """

    def __init__(self, model_dir=None, *, device=None, compute_type=None,
                 threads=None):
        self._model_dir = model_dir
        c = _cfg()
        self._device = str(device or c["asr_device"])
        self._compute_type = str(compute_type or c["asr_compute_type"])
        self._threads = int(threads if threads is not None else c["asr_threads"])
        self._model = None
        self._load_error = None
        self._lock = threading.Lock()          # 加载锁
        self._run_lock = threading.Lock()      # 单飞：同一时刻只跑一次转写
        self._stats = {"calls": 0, "seconds": 0.0, "audio_seconds": 0.0,
                       "contended": 0, "filtered_segments": 0, "pass2": 0}

    # ── 生命周期 ──────────────────────────────────────────────

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def model_name(self) -> str:
        p = self._model_dir or resolve_model_dir()
        return Path(p).name if p else ""

    @property
    def model_path(self):
        return self._model_dir or resolve_model_dir()

    def ensure_loaded(self):
        if self._model is None:
            self._load()

    def _load(self):
        """建 WhisperModel。**只走本地目录，绝不联网。**

        ★ 故意**不做暖机**。常见的暖机是"拿 1 秒静音先跑一次"，而在这台机器上
          实测 1 秒纯静音要 **2.54 秒**（RTF 2.5，真语音只有 0.05）——
          静音是 Whisper 的**最坏情况**，拿它暖机等于白烧 2.5 秒启动时间。
          （机理：有语音时解码器很快吐出结束符就停；静音上它不吐，
            一直采样到长度上限。所以"静音 → 快"的直觉是反的。）
          第一次真实转写会多付一次加载（1–2 秒），而它跑在 `hearing-infer`
          线程上 —— 用户的第一句话慢 1 秒，比每次启动都慢 2.5 秒划算。
        """
        with self._lock:
            if self._model is not None:
                return self._model
            if self._load_error:
                raise RuntimeError(self._load_error)

            path = self._model_dir or resolve_model_dir()
            if path is None:
                self._load_error = (
                    f"Whisper 模型没就位：配置里的 asr_model="
                    f"{_cfg()['asr_model']!r}，在 {WHISPER_DIR} 下找不到对应的"
                    f" `faster-whisper-*` 目录。\n"
                    f"**这里拒绝回落到仓库名**：那样会让 huggingface_hub 联网下载，"
                    f"落点由 HF_HOME 决定，而 C 盘上正躺着一个默认缓存目录。\n"
                    f"先跑 venv/Scripts/python.exe scripts/check_audio_env.py 看第 6 节"
                )
                raise RuntimeError(self._load_error)

            try:
                from faster_whisper import WhisperModel

                # 显式 device="cpu" + compute_type="int8"：见 ASR_DEFAULTS 的说明。
                # 尤其 device —— 默认会去抓 CUDA，而那是**静默**抢显存。
                self._model = WhisperModel(
                    str(path),
                    device=self._device,
                    compute_type=self._compute_type,
                    cpu_threads=self._threads,
                )
            except Exception as e:
                self._load_error = f"{type(e).__name__}: {e}"
                raise
            return self._model

    def close(self):
        self._model = None

    # ── 转写 ──────────────────────────────────────────────────

    @staticmethod
    def _check_pcm(pcm):
        """★ int16 关卡。见文件头「int16 关卡」那一节。

        返回 [-1,1] 的 float32 —— 这个转换必须在这里做，不能指望库里做：
        `transcribe()` 收到 ndarray 时是**原样使用**的。
        """
        arr = np.asarray(pcm)
        if arr.dtype != np.int16:
            raise TypeError(
                f"转写只收 int16 PCM，收到 {arr.dtype}。"
                "整条流水线的音频线上格式是 int16 —— "
                "而 Whisper 收到 ndarray 时**原样使用、不转 dtype**，"
                "所以一个 int16 的数组会被当成 ±32768 量级的浮点，"
                "不报错，只是转出一段毫不相干的文字。"
                "float 传进来同样无法从值上分辨它是 [-1,1] 还是 int16 尺度。")
        if arr.size == 0:
            raise ValueError("空音频转不出文字")
        return arr

    def transcribe(self, pcm, *, prompt=None, with_timestamps=False):
        """转写一段 PCM。**单遍**。

        Args:
            pcm: int16 numpy 数组（整条流水线的线上格式）
            prompt: 提示词。`None` = 不加提示（**会输出繁体**，见文件头）
            with_timestamps: 默认 False。关掉能省一点解码开销，
                而且我们从不看时间戳 —— 段的起止是 `Segmenter` 给的，
                那才是权威（它按采样点算，Whisper 的时间戳是它的估计）
        Returns:
            {
              ok, text, reason, seconds, rtf,
              kept, dropped, segments: [{text, start, end, no_speech_prob,
                                         avg_logprob}],
            }
            `reason`：ok / filtered（全被幻觉过滤挡下）/ empty（模型没吐字）
        """
        import numpy as np  # noqa: F401  （保底：本模块顶层就用 numpy）

        arr = self._check_pcm(pcm)
        c = _cfg()
        model = self._load()

        # float32 in [-1,1] —— 与 fbank 的约定同源（那边是 /32768 之后乘回去）。
        # 不自己写 `/ 32768.0`：这两处必须是同一个换算，写两遍就会漂移。
        from src.audio.fbank import pcm16_to_float
        audio = pcm16_to_float(arr)

        if self._run_lock.locked():
            self._stats["contended"] += 1

        t0 = time.perf_counter()
        with self._run_lock:
            segments, info = model.transcribe(
                audio,
                language=c["asr_language"],
                beam_size=int(c["asr_beam_size"]),
                initial_prompt=prompt,
                # ★ 必须 False：开着会让它在批处理里自我循环、重复上一段的话
                condition_on_previous_text=bool(c["asr_condition_on_previous"]),
                # ★ False 是我们**自己**已经做过 VAD 了。开着的话 faster-whisper
                #   会再加载一个 silero（多 2MB 内存 + 一次前处理），而我们的
                #   speech_spans 比它的判据更贴合这条流水线。
                vad_filter=False,
                without_timestamps=not with_timestamps,
            )
            raw = list(segments)          # 生成器：必须在锁内消费掉
        elapsed = time.perf_counter() - t0

        kept, dropped = split_segments(
            raw,
            max_ns=float(c["asr_no_speech_prob_max"]),
            min_lp=float(c["asr_avg_logprob_min"]))

        self._stats["calls"] += 1
        self._stats["seconds"] += elapsed
        self._stats["audio_seconds"] += arr.size / 16000.0
        self._stats["filtered_segments"] += len(dropped)

        text = "".join(s["text"] for s in kept).strip()
        return {
            "ok": bool(text),
            "text": text,
            "reason": "ok" if text else ("filtered" if dropped else "empty"),
            "seconds": round(elapsed, 3),
            "rtf": round(elapsed / max(1e-6, arr.size / 16000.0), 3),
            "kept": kept,
            "dropped": dropped,
            "language": getattr(info, "language", None),
        }

    def transcribe_two_pass(self, pcm, *, match_fn, prompt2=None,
                            with_timestamps=False):
        """两遍转写：pass1（强制简体）→ 未命中才跑 pass2（唤醒词偏置）

        Args:
            match_fn: `match_fn(text) -> bool`，判断这段转写是否命中唤醒词。
                      **由调用方注入**，因为这个模块不该 import `wake.py` ——
                      ASR 是"音频→文字"，"文字里有没有叫我的词"是另一件事。
            prompt2: 第二遍的提示词。**不传就用配置**，但 `hearing` 会把它
                     换成"**当前**唤醒词 + 句号" —— 配置里那份是同一件事的
                     第二个副本，用户 `/voice wake 你好电脑` 之后它就过期了，
                     而过期的表现为"pass2 一直在偏置解码器去认**旧词**"，
                     不报错、只是新唤醒词的第二遍召回悄悄掉回 3/12。
                     所以可以传的这一个入口必须存在。
            with_timestamps: 同上
        Returns:
            `transcribe()` 的返回，另加：
              pass（1 或 2，命中的是第几遍）、pass1、pass2（各自的原始返回）、
              text（**命中那一遍**的文本）
        """
        c = _cfg()
        r1 = self.transcribe(pcm, prompt=c["asr_prompt_pass1"],
                             with_timestamps=with_timestamps)
        if r1["ok"] and match_fn(r1["text"]):
            # ★ `pass1` 显式置 None 而不是省掉这个键：命中时**结果本身就是 pass1**
            #   （顶层字段就是它的），调用方 `r.get("pass1")` 拿到 None 是"没有
            #   第二遍可比"，不是"没跑第一遍"。省掉键的话两种含义分不开。
            r1["pass"] = 1
            r1["pass1"] = None
            r1["pass2"] = None
            return r1

        # ★ 见文件头：pass1 被幻觉过滤清空时**不跑 pass2**。
        #   那不是"未命中"，那是"模型说这段没人说话"——
        #   在它上面再加唤醒词提示，是在噪声上诱导它编出唤醒词。
        if not r1["ok"]:
            r1["pass"] = None
            r1["pass2"] = None
            return r1

        r2 = self.transcribe(pcm, prompt=prompt2 or c["asr_prompt_pass2"],
                             with_timestamps=with_timestamps)
        self._stats["pass2"] += 1

        hit2 = r2["ok"] and match_fn(r2["text"])
        out = dict(r2 if hit2 else r1)
        # 命中就用那一遍的文本；**两遍都没命中时保留 pass1 的** ——
        # pass1 是不带唤醒词偏置的那个，它的文本更接近用户真说了什么，
        # 更适合拿去写 near-miss 的日志与"它听见了什么"的显示。
        out["pass"] = 2 if hit2 else None
        out["pass1"] = r1
        out["pass2"] = r2
        return out

    def transcribe_file(self, path, *, prompt=None):
        """转写一个音频文件（`speech_to_text` 工具用）。

        与 `transcribe()` 的区别：这里让 faster-whisper 自己解码文件
        （走 PyAV，认 mp3/wav/m4a 等），所以**不经过 int16 关卡** ——
        这条路上库会自己做 s16 → float32。
        """
        c = _cfg()
        model = self._load()
        t0 = time.perf_counter()
        with self._run_lock:
            segments, info = model.transcribe(
                str(path),
                language=c["asr_language"],
                beam_size=int(c["asr_beam_size"]),
                initial_prompt=(c["asr_prompt_pass1"] if prompt is None
                                  else prompt),
                condition_on_previous_text=bool(c["asr_condition_on_previous"]),
                vad_filter=False,
            )
            raw = list(segments)
        elapsed = time.perf_counter() - t0

        kept, dropped = split_segments(
            raw,
            max_ns=float(c["asr_no_speech_prob_max"]),
            min_lp=float(c["asr_avg_logprob_min"]))

        self._stats["calls"] += 1
        self._stats["seconds"] += elapsed
        # ★ 下面这两行原来是漏的：同一段过滤逻辑在两处各写一遍时，只有
        #   `transcribe()` 那一份记了数，于是"过滤掉了多少段"在
        #   `speech_to_text`（网页附件、录音文件）这条路上**永远是 0** ——
        #   一个看起来完全正常的数字，只是从来不涨。
        #   时长取自解码器（`info.duration`），不是拿 elapsed 反推 ——
        #   反推出来的 rtf 会恒等于 1，那种数字看不出来是假的。
        audio_s = float(getattr(info, "duration", 0.0) or 0.0)
        self._stats["audio_seconds"] += audio_s
        self._stats["filtered_segments"] += len(dropped)

        text = "".join(s["text"] for s in kept).strip()
        return {"ok": bool(text), "text": text,
                "language": getattr(info, "language", None),
                "seconds": round(elapsed, 3),
                "rtf": round(elapsed / max(1e-6, audio_s), 3),
                "kept": kept, "dropped": dropped,
                "reason": "ok" if text else ("filtered" if dropped else "empty")}

    # ── 状态 ──────────────────────────────────────────────────

    def status(self):
        s = dict(self._stats)
        s["loaded"] = self.loaded
        s["model"] = self.model_name
        s["avg_seconds"] = round(s["seconds"] / s["calls"], 3) if s["calls"] else 0.0
        s["avg_rtf"] = (round(s["seconds"] / s["audio_seconds"], 3)
                        if s["audio_seconds"] else 0.0)
        return s


#: 全局单例。`speech_to_text` 工具与 `hearing` 模块**共用**它 ——
#: 两个各自 `WhisperModel()` 就是"每次调用重新加载模型"那宗罪的变体，
#: 而且会白占两份内存。
asr = AsrEngine()
