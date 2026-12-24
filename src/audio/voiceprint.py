"""声纹（说话人识别）—— 一段语音 → 「这是不是同一个人」

## 这一层在哪

流水线是 `VAD → 声纹确认 → Whisper 转写 → 唤醒词匹配`。声纹排在唤醒词**之前**，
是用户拍板的：**别人说唤醒词无效**。所以这个模块的输出是一个**门禁**，
不是一个"参考信息" —— 它判错的方向性后果不对称：

| 判错的方向 | 后果 |
|---|---|
| **误接受**（把陌生人认成你） | agent 对着外人/电视应答。**这是危险的那一侧** |
| 误拒绝（把你认成陌生人） | 你喊不醒它。烦，但看得见、可恢复 |

⇒ 所以 `decide()` 里凡是拿不准的一律往**拒绝**那一侧倒（模糊带、分不清、
模型对不上，全都不是 match）。

## ★★ 硬约束：只喂净语音 —— 这不是优化，是实测出来的

**2026-09-13 实测（WeSpeaker resnet34 + 本项目的 fbank，两个真实发音人）**：

| 喂给声纹的 | 语音占比 | 同人 cos | **异人 cos** |
|---|---|---|---|
| 整段（300ms 前置 + 语音 + 700ms 拖尾） | 28% | 0.966 | **0.878** |
| 只保留 300ms 前置 | 87% | 0.867 | 0.554 |
| **只喂净语音** | 100% | 0.862 | **0.319** |

**天真实现（喂整段）下异人 cos 高达 0.878 —— 高过任何合理阈值，
声纹闸门直接放行陌生人**，不报错、不崩溃、日志里什么都看不出来。

机理有两条，第二条是这次才看清的：
1. 静音的 log-mel 经 CMN 后**恒等于 0**（`test_fbank.py` 第 6 节把这条断言下来了），
   也就是一个**与说话人无关的固定点**。时间平均里静音帧越多，
   所有人的嵌入越被拉向同一个点。纯静音两次嵌入的余弦**恰好是 1.000000**。
2. 那个固定点还**盖过**了说话人的差异 —— 因为它是"精确的 0"，而语音的方差有限。

**⇒ 结构性对策：这个模块没有"传整段"这个入口。**
公开的只有 `embed_segment()`，它收 `Segment` 对象、内部只取 `speech_pcm()`
（= `speech_spans` 拼出来的样本）。真正算向量的 `_embed_pcm16()` 是**私有的** ——
不是靠调用方自觉，是**没有别的路可走**。

## 阈值是占位符

`voice_match_threshold` 现在配的 0.55 **是抄来的占位符**，不是实测值。
说话人余弦分数随麦克风/距离/嗓门漂移很大，论文里的 0.4/0.6 抄过来大概率是错的。
**定阈值的唯一办法是 `scripts/diag_voiceprint.py` 拿真人录音标定。**
那一步做完之前，`/voice enroll` 能录、能存、能算分数，
但**不能把"认得准"当成已经成立的事**。

`voice_margin`（top1 要比 top2 高出多少）是唯一一个**不需要先测阈值就能用**的判据：
**声纹的绝对值会漂，相对差距不会。**
"""

from pathlib import Path

import numpy as np

from src.config import get_config
from src.paths import VOICEPRINT_DIR
# 纯向量数学现在住在 src/vectors.py（人脸侧要用同一套一致性逻辑，
# 而从 src.audio 里 import 会把"音频"带进 src.vision 的依赖里）。
# ★ 这里是**再导出**，不是重新实现 —— 所以 `vp.cosine is vectors.cosine`。
#   改这里的任何一条判据之前，先去看那边。
from src.vectors import cosine, mean_vector, pairwise_consistency

#: 本模块消费的配置键及其默认值。**YAML 里那份和这份必须同名同义** ——
#: 分两套键迟早漂移（本项目已经吃过一次：审计脚本自己维护的环回设备词表）。
VOICEPRINT_DEFAULTS = {
    # onnx 文件名（不是路径）。**空 = 未选型**，此时拒绝加载 ——
    # 绝不降级成"谁都能唤醒"（那正是风险 3 里最危险的那一支）
    "voiceprint_model": "",
    "voiceprint_threads": 1,
    # 相似度 >= 此值算认识。⚠️ 占位符，见文件头
    "voice_match_threshold": 0.55,
    # 模糊带下沿。低于它 = 明确不认识；两者之间 = 按未知处理但留 closest 供排查
    "voice_fuzzy_threshold": 0.40,
    # top1 必须比 top2 高出这么多，否则算「分不清」
    "voice_margin": 0.08,
    # 声纹所需最短**净语音**（秒）。★ 按净语音算，不是段长
    "min_verify_seconds": 0.6,
}


def _cfg():
    merged = dict(VOICEPRINT_DEFAULTS)
    user = get_config("hearing") or {}
    for k, v in user.items():
        if k in merged and v is not None:
            merged[k] = v
    return merged


def resolve_model_path(name=None):
    """onnx 文件名 → 绝对路径。未选型时返回 None（调用方决定怎么报错）"""
    name = name if name is not None else _cfg()["voiceprint_model"]
    if not name:
        return None
    p = VOICEPRINT_DIR / name
    return p if p.is_file() else None


class SpeakerEmbedder:
    """WeSpeaker resnet34 的 onnx 包装：一段净语音 → 一个 L2 归一化的向量

    用法只有一条路：

        emb = SpeakerEmbedder()
        r = emb.embed_segment(segment)      # ← segment 是 Segmenter 产出的 Segment
        if r["ok"]:
            ...  r["vector"]

    想绕过 `Segment` 直接喂一段 PCM？**做不到，这是有意的**，见文件头。
    """

    def __init__(self, model_path=None, threads=None):
        self._model_path = model_path
        self._threads = int(threads if threads is not None else _cfg()["voiceprint_threads"])
        self._sess = None
        self._input_name = None
        self._dim = None

    # ── 生命周期 ──────────────────────────────────────────────

    @property
    def loaded(self):
        return self._sess is not None

    @property
    def model_name(self):
        """产出向量的模型名 —— **要连同向量一起存库**。

        不同模型的 embedding 完全不可比（与 `people.model` 那条注释同一个理由）。
        存下来才能在比对时发现「这是换模型前录的」并拒绝算出一个无意义的相似度。
        """
        p = self._model_path or resolve_model_path()
        return p.name if p else ""

    @property
    def session(self):
        """给审计脚本做结构断言用。**不要拿它去跑推理** ——
        那会绕过 fbank，而"喂法"只能有一份。"""
        return self._sess

    def ensure_loaded(self):
        if self._sess is None:
            self._load()

    def _load(self):
        """建 session + **结构自检**

        自检为什么必须有：喂错形状不会报错，只会静默算出垃圾向量
        （`vad.py` 那 576 点契约是同一个教训，只是那次我是被它咬的那个）。
        """
        import onnxruntime as ort

        path = self._model_path or resolve_model_path()
        # 两种"没有模型"都必须在**进 onnxruntime 之前**挡住，并且报同一句话。
        # 不挡的话，显式传一个不存在的路径会得到 onnxruntime 的
        # `NO_SUCHFILE: Load model from ... failed` —— 那句报错只说了
        # "文件不在"，没说"**这是有意的拒绝**"，读的人会以为是自己路径写错了，
        # 而不是碰到了一条安全闸门。实测踩到过（test_voiceprint.py 第 4 节）。
        if path is None or not Path(path).is_file():
            raise RuntimeError(
                f"声纹模型不可用：{path if path else '（未选型）'}\n"
                f"hearing.voiceprint_model 现在是 {_cfg()['voiceprint_model']!r}，"
                f"模型目录是 {VOICEPRINT_DIR}。\n"
                "**这里拒绝加载是有意的**：降级成「没有声纹也能唤醒」，"
                "等于把「别人说唤醒词无效」这条用户决定静默废掉。\n"
                "选型要拿真人录音实测，见 scripts/diag_voiceprint.py。")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self._threads
        self._sess = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"])

        ins = {i.name: i for i in self._sess.get_inputs()}
        if "input_features" not in ins:
            raise RuntimeError(
                f"这份声纹导出的输入不叫 input_features，而是 {sorted(ins)}。"
                "本文件只对 2026-09-13 实测过的那份导出负责"
                "（onnx-community/wespeaker-voxceleb-resnet34-LM，256 维输出）。"
                "换了模型必须重新实测 —— 喂错形状不会报错，只会静默算出垃圾向量。")

        from src.audio import fbank

        shape = ins["input_features"].shape
        feat_dim = shape[-1] if isinstance(shape[-1], int) else None
        if feat_dim != fbank.NUM_MEL_BINS:
            raise RuntimeError(
                f"声纹模型要 {feat_dim} 维特征，而 src/audio/fbank.py 产出 "
                f"{fbank.NUM_MEL_BINS} 维。这两个数必须相等 —— "
                f"不等时模型照样跑、照样吐向量，只是那些向量没有意义。")

        self._input_name = "input_features"
        self._dim = int(np.asarray(
            self._sess.get_outputs()[0].shape).reshape(-1)[-1])
        return self

    def close(self):
        self._sess = None
        self._input_name = None
        self._dim = None

    # ── 算向量 ────────────────────────────────────────────────

    def _embed_pcm16(self, pcm):
        """★ **私有**：只收 int16，**调用方必须已经保证这是净语音**

        公开入口只有 `embed_segment()` —— 见文件头那条硬约束。
        这里不做"长度够不够"的判断，因为"够不够"是按 `speech_spans` 算的，
        而那是 `Segment` 才知道的事。
        """
        from src.audio import fbank

        arr = np.asarray(pcm)
        if arr.dtype != np.int16:
            raise TypeError(
                f"_embed_pcm16 只收 int16，收到 {arr.dtype}。"
                "整条流水线的音频线上格式是 int16 —— "
                "float 传进来的话，它到底是 [-1,1] 还是 int16 尺度无法从值上分辨，"
                "而两者算出的向量不同且都不报错。")
        if arr.size == 0:
            raise ValueError("空音频算不出声纹向量")

        self.ensure_loaded()
        feats = fbank.compute_fbank(fbank.pcm16_to_float(arr))
        out = self._sess.run(None, {self._input_name: feats[None].astype("float32")})

        vec = np.asarray(out[0], dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm <= 0:
            raise ValueError("声纹模型给出了零向量")
        return vec / norm

    def embed_segment(self, segment, min_seconds=None):
        """`Segment` → 声纹向量。**这是唯一的公开入口**

        Args:
            segment: `Segmenter` 产出的 `Segment`。只取它的 `speech_pcm()`
            min_seconds: 覆盖配置里的 `min_verify_seconds`
        Returns:
            dict：
              ok / reason / vector / speech_seconds / min_seconds
            `ok=False` 时 `vector` 是 None，`reason` 说明为什么。
            **`reason` 不是装饰** —— `/voice enroll` 要拿它告诉用户
            "这遍太短，请把整句念完"，而那句话是用户唯一能据以改正的信息。
        """
        need = float(_cfg()["min_verify_seconds"] if min_seconds is None else min_seconds)

        # ★ 只碰 speech_spans 拼出来的那一份。段里那 300ms 前置 + 700ms 拖尾
        #   是给 Whisper 的（它喜欢上下文），**绝不能进声纹** —— 见文件头。
        speech = segment.speech_pcm()
        secs = len(speech) / 16000.0

        if secs < need:
            return {"ok": False, "reason": "too_short", "vector": None,
                    "speech_seconds": secs, "min_seconds": need}

        return {"ok": True, "reason": "", "vector": self._embed_pcm16(speech),
                "speech_seconds": secs, "min_seconds": need}

    # ── 判定（不碰模型，纯函数，见模块级的 decide）─────────────


def decide(result, *, match_threshold=None, fuzzy_threshold=None, margin=None,
           model=None):
    """把 `MemoryStore.best_voice_match()` 的结果判成一句话

    **纯函数，不碰模型也不碰库** —— 所以它能在没有麦克风、没有 onnx 的环境里
    被穷举测试。声纹判错的代价是不对称的（见文件头），这里每一条分支都值得验。

    Args:
        result: `store.best_voice_match()` 的返回
                （matches / mismatched / compared / total）
        match_threshold, fuzzy_threshold, margin: 不传就取配置
        model: 查询向量来自哪个模型；用来解释"为什么全被跳过"
    Returns:
        {
          status: match | ambiguous | fuzzy | unknown | no_enrollment | stale_model
          name, score, runner_up, gap,       # 命中了/最像的是谁、差多少
          threshold, margin, reason,         # 给人看的一句话
        }

    ★ 只有 `status == "match"` 才算「是你」。其余一律按陌生人处理。
    """
    cfg = _cfg()
    thr = float(cfg["voice_match_threshold"] if match_threshold is None else match_threshold)
    fz = float(cfg["voice_fuzzy_threshold"] if fuzzy_threshold is None else fuzzy_threshold)
    mg = float(cfg["voice_margin"] if margin is None else margin)

    out = {"status": "unknown", "name": None, "score": None, "runner_up": None,
           "gap": None, "threshold": thr, "margin": mg, "reason": ""}

    total = int(result.get("total", 0))
    if total == 0:
        out["status"] = "no_enrollment"
        out["reason"] = "库里没有任何声纹 —— 先 /voice enroll <名字>"
        return out
    if int(result.get("compared", 0)) == 0:
        # 库里有声纹，但全被"模型对不上"跳过了。**这不是"不像"，是"没法比"**，
        # 两者必须分开报：前者换个真人来就能解决，后者要重新录入。
        out["status"] = "stale_model"
        out["reason"] = (f"库里的声纹是别的模型录的（{result.get('mismatched')}），"
                         f"当前模型是 {model!r} —— 需要重新录入，"
                         f"而不是「这个人不像」")
        return out

    matches = result.get("matches") or []
    if not matches:
        out["reason"] = "没有可比的声纹"
        return out

    top = matches[0]
    second = matches[1] if len(matches) > 1 else None
    out["name"] = top.get("name")
    out["score"] = float(top.get("score", 0.0))
    if second:
        out["runner_up"] = second.get("name")
        out["gap"] = out["score"] - float(second.get("score", 0.0))

    if out["score"] < fz:
        out["status"] = "unknown"
        out["reason"] = f"最像 {out['name']} 也只有 {out['score']:.3f}（低于 {fz}）"
        return out

    if out["score"] < thr:
        out["status"] = "fuzzy"
        out["reason"] = (f"在模糊带里：最像 {out['name']} {out['score']:.3f}，"
                         f"阈值是 {thr}。按陌生人处理，但把候选记下来")
        return out

    # ★ 过了绝对阈值，还要过相对那道：**绝对值会漂，相对差距不会**。
    #   两个人都像的时候（比如一家人嗓音接近），分数可能都过阈值，
    #   这时 top1 是谁很大程度上是噪声决定的 —— 认错了比不认更糟。
    #
    # ★ 边界（gap 恰好等于 margin）落在**拒绝**那一侧，这是有意的：
    #   `0.70 - 0.62` 在浮点里是 0.07999999999999996，于是它判 ambiguous。
    #   想让"恰好等于"也放行的话，就得引入一个容差，而那个容差只会
    #   把判定往**误接受**（危险的那一侧）推。边界该倒向哪边不是一个
    #   关于精度的问题，是一个关于后果的问题。
    #   另有测试扫过整个 (score, gap) 空间，确认没有缝能绕过去。
    if out["gap"] is not None and out["gap"] < mg:
        out["status"] = "ambiguous"
        out["reason"] = (f"分不清：{out['name']} {out['score']:.3f} 与 "
                         f"{out['runner_up']} {out['score'] - out['gap']:.3f} "
                         f"只差 {out['gap']:.3f}（要 {mg}）")
        return out

    out["status"] = "match"
    out["reason"] = f"{out['name']} {out['score']:.3f}"
    return out


# `cosine` / `pairwise_consistency` / `mean_vector` 搬去了 `src/vectors.py`，
# 在文件顶上再导出。**它们曾经就长在这里** —— 如果看到别处引用
# "voiceprint.py 里的 pairwise_consistency"，那说的是同一个函数对象。


def speech_quality(segment):
    """一遍录音的质量分（0~1），给 `/voice enroll` 打印用

    **这不是准确率**，是"这段素材有多适合用来录声纹"。两件事都算进去：
    净语音够不够长、语音占比高不高。占比低说明静音多 —— 而那正是
    把所有人拉向同一个点的东西（见文件头）。

    ★ 故意**不**把它做成闸门的一部分：闸门是 `min_verify_seconds`
      和 `enroll_consistency` 那两条硬的。这个是给人看的数字，
      把它接进判定会让"为什么这遍没过"变得难以解释。
    """
    total = segment.n_samples / 16000.0
    if total <= 0:
        return 0.0
    ratio = segment.speech_ratio
    length_score = min(1.0, segment.speech_seconds / 3.0)   # 3 秒就满分
    return round(float(0.5 * length_score + 0.5 * min(1.0, ratio / 0.9)), 3)
