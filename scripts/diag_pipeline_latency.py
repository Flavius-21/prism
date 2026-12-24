"""流水线延迟 —— 量「你说完最后一个字，到它醒过来」要多久

## 为什么必须走**真实的**那条路

`measure-from-the-users-end` 那条教训是拿真金白银换的：视觉那轮我测
`camera.get_jpeg()` 的紧循环报了「端到端 29.7fps」，而用户打开网页一帧都不会变快
（真实值 14.9fps）——**那个数字漂亮、也真实，只是测的不是用户看到的那条路**。

同一个坑在这里长这样：单独给 `asr.transcribe()` 掐表，会得到一个
「Whisper 转一句 0.4 秒」的数字，而用户感觉到的是**整条链** ——
声纹编码 → 库比对 → 转写（可能两遍）→ 唤醒词匹配 → 写记忆。
所以这个脚本喂的是**真的 `Segment`**，调的是**真的 `HearingModule._process()`**，
用的是真的声纹模型、真库、真转写。

## 它量三段

| 段 | 干什么 | 为什么它会慢 |
|---|---|---|
| 声纹 | onnx 前向 | 固定开销，与段长弱相关 |
| 库比对 | SQLite 里比余弦 | 人多时会涨（每人一条向量） |
| 转写 | Whisper | **只在净语音 ≥ min_asr_segment_ms 时跑**；本人说话还要跑两遍 |

## 它算两件事，而且分得很清

- **实测**：`_process()` 从进到出的时间，以及上面三段各占多少。
- **推算**：用户感觉到的还多一段**排队等待**（`INFER_QUEUE_SIZE = 2`：
  你前面最多还压着 2 段）。这一段**这个脚本量不到** —— 它要常驻模块正在跑，
  所以这里只给一个由实测值乘出来的上界，并**明确标成推算**。
  真的排队延迟去读运行中的模块（`scripts/diag_live_state.py`）。

## 用法

    # 真机（推荐）：录 N 句，每句量一次
    venv/Scripts/python.exe scripts/diag_pipeline_latency.py

    # 用现成 wav 冒烟（★ 不能拿这个数当结论，合成音不是真人语速）
    venv/Scripts/python.exe scripts/diag_pipeline_latency.py --wav data/tmp/x.wav

本脚本**不写记忆**：跑之前把 `store.log_event` 换成记录器（`_emit_*` 照样
计数、照样打印），跑完还原。所以它不会污染 `data/events.db`。
"""

import argparse
import contextlib
import io
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _console  # noqa: F401  Windows 控制台 UTF-8

import numpy as np  # noqa: E402

from src.audio.segmenter import SAMPLE_RATE, Segment  # noqa: E402
from src.config import get_config  # noqa: E402
from src.memory.store import store  # noqa: E402
from src.modules.hearing import INFER_QUEUE_SIZE, HearingModule  # noqa: E402

BAR = "─" * 68


def read_wav(path):
    import wave

    with wave.open(str(path), "rb") as w:
        if w.getframerate() != SAMPLE_RATE or w.getnchannels() != 1 \
                or w.getsampwidth() != 2:
            raise ValueError(
                f"{path}: 需要 16kHz/单声道/16bit，实际 "
                f"{w.getframerate()}Hz/{w.getnchannels()}ch/"
                f"{w.getsampwidth() * 8}bit")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").copy()


#: 这些名字记的**就是合计本身**，不能和分段加在一起（否则合计变成两倍，
#: 而那个数字看起来完全正常 —— 只是永远是错的）
_TOTAL_NAMES = {"整段(进→出)"}


class Stage:
    """一个计时器集合：`with t("转写"): ...` + `t.report()`"""

    def __init__(self):
        self.sums = {}
        self.order = []

    @contextlib.contextmanager
    def __call__(self, name):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            if name not in self.sums:
                self.order.append(name)
                self.sums[name] = []
            self.sums[name].append(dt)

    def report(self, total):
        if not self.sums:
            return None
        print(f"\n  {'分段':<16}{'中位':>9}{'最大':>9}{'占合计':>9}")
        known = 0.0
        for name in self.order:
            v = self.sums[name]
            med = statistics.median(v)
            if name not in _TOTAL_NAMES:
                known += med
            share = f"{med / total * 100:5.1f}%" if total else "    -"
            print(f"  {name:<16}{med:>8.3f}s{max(v):>8.3f}s{share:>9}")
        print(f"  {'─' * 44}")
        print(f"  {'分段之和':<16}{known:>8.3f}s"
              f"   （与合计的差 = 判定/匹配/计数的开销）")
        return known


def wrap_timed(obj, attr, stage, name):
    """把 `obj.attr` 换成一个带计时的包装。返回还原用的 (obj, attr, 原函数)"""
    real = getattr(obj, attr)

    def timed(*a, **kw):
        with stage(name):
            return real(*a, **kw)

    setattr(obj, attr, timed)
    return obj, attr, real


def main():
    ap = argparse.ArgumentParser(description="听觉流水线延迟")
    ap.add_argument("--wav", action="append", default=[],
                    help="用这些 wav 当素材（可多次）。★ 冒烟用，数字别当结论")
    ap.add_argument("--takes", type=int, default=3, help="真机录几句（默认 3）")
    ap.add_argument("--repeat", type=int, default=3,
                    help="每段重复量几次（默认 3；模型保持热态，取中位）")
    ap.add_argument("--device", type=int, default=None)
    args = ap.parse_args()

    h = get_config("hearing") or {}
    print("听觉流水线延迟")
    print("=" * 68)
    print(f"  声纹模型：{h.get('voiceprint_model')}"
          f"   转写：{h.get('asr_model')} / {h.get('asr_device')}")
    print(f"  运行时常量：INFER_QUEUE_SIZE={INFER_QUEUE_SIZE}"
          f"  min_asr_segment_ms={h.get('min_asr_segment_ms')}"
          f"  wake_join_ms={h.get('wake_join_ms')}")

    # ── 素材：真 Segment（pcm + speech_spans 都要有）──
    material = []
    if args.wav:
        print("\n  ⚠️ --wav 模式：素材是文件，**不是真人语速**，数字仅供参考。")
        for p in args.wav:
            try:
                pcm = read_wav(p)
            except Exception as e:
                print(f"     跳过 {p}：{e}")
                continue
            # 整段当成语音（不做 VAD）—— 这里量的是**推理**延迟，
            # 切段是另一个脚本的事（diag_vad_segments.py）
            material.append((Path(p).name, Segment(
                pcm=pcm, speech_spans=[(0, len(pcm))], start_sample=0,
                reason="silence", n_speech_samples=len(pcm))))
        if not material:
            print("\n✗ 一个 wav 都没读进来")
            return 1
    else:
        from _mic import Recorder

        print(f"\n即将录 {args.takes} 句。建议念**不同长度**的句子 ——")
        print("  短：「你好机器，几点了」（约 1 秒）")
        print("  中：「你好机器，帮我看看今天天气怎么样」（约 3 秒）")
        print("  长：「那个机器好像坏了，你帮我看看是不是要找人修一下」")
        print("  长度不同，下面的数字会明显不同，这本身就是要看的东西。")
        print("按回车开始（Ctrl+C 退出）…", end="")
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            print("\n已取消")
            return 1
        try:
            with Recorder(device_index=args.device, owner="diag_latency") as rec:
                for i in range(1, args.takes + 1):
                    print(f"\n  第 {i}/{args.takes} 句：请念（念完停一下）")
                    seg = rec.record(timeout=20.0)
                    if seg is None or seg.speech_seconds < 0.4:
                        print("    （没听到或太短 —— 跳过）")
                        continue
                    material.append((f"第{i}句", seg))
        except KeyboardInterrupt:
            print("\n\n中断 —— 已有的照样出结果：")
        except RuntimeError as e:
            print(f"\n✗ {e}")
            return 1
        if not material:
            print("\n✗ 一句都没录到")
            return 1

    # ── 装模块：真声纹 + 真 ASR + 真库，但**不写记忆** ──
    from src.audio.asr import asr
    from src.audio.voiceprint import SpeakerEmbedder

    m = HearingModule()
    try:
        emb = SpeakerEmbedder()
        emb.ensure_loaded()
    except Exception as e:
        print(f"\n✗ 声纹模型加载失败：{type(e).__name__}: {e}")
        return 1
    m._embedder = emb
    print(f"\n  声纹已加载：{emb.model_name}")
    t0 = time.perf_counter()
    asr.ensure_loaded()
    print(f"  转写已加载：{asr.model_name}（{time.perf_counter() - t0:.2f}s，"
          f"**不计入下面的数字** —— 运行时常驻，只加载一次）")

    # 写记忆的地方换成记录器：延迟要量，但**不能污染 events.db**
    written = []
    real_log = store.log_event
    real_best = store.best_voice_match
    store.log_event = lambda et, **kw: written.append(et)
    stage = Stage()
    wrapped = []
    try:
        wrapped.append(wrap_timed(emb, "embed_segment", stage, "声纹编码"))
        wrapped.append(wrap_timed(store, "best_voice_match", stage, "库比对"))
        wrapped.append(wrap_timed(asr, "transcribe", stage, "转写 pass1"))
        # ★ transcribe_two_pass 内部会再调一次 self.transcribe，所以 pass1
        #   会被计到两次（一次是它自己的 tranche，一次是包在 two_pass 里的）。
        #   这不是 bug 而是**真实结构**：两遍就是两次单遍。为了避免上面那条
        #   把两遍也记成 pass1，这里给 two_pass 单独记名并在报告里合并。
        real_two = asr.transcribe_two_pass

        def timed_two(pcm, **kw):
            with stage("转写 两遍(合计)"):
                return real_two(pcm, **kw)

        asr.transcribe_two_pass = timed_two

        print("\n" + BAR)
        print(f"逐句实测（每句重复 {args.repeat} 次，取中位）")
        print(BAR)
        totals = []
        for what, seg in material:
            net = seg.speech_seconds
            rows = []
            for _ in range(args.repeat):
                before = list(written)
                with stage("整段(进→出)"):
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        m._process(seg)
                rows.append((stage.sums["整段(进→出)"][-1],
                             len(written) - len(before),
                             m.latest_hearing()["recent"][0]))
            tot = statistics.median([r[0] for r in rows])
            totals.append(tot)
            print(f"\n  ▸ 「{what}」  段长 {seg.duration:.2f}s / "
                  f"净语音 {net:.2f}s  →  {tot:.3f}s")
            # ★ 报**实际结局**，不猜。这里的数据库里通常一条声纹都没有，
            #   于是它会走 no_enrollment —— 那时"0 条事件"的原因和"没命中
            #   唤醒词"是两个完全不同的原因，而修法毫无关系。
            last = rows[-1][2]
            n_ev = rows[-1][1]
            print(f"     结局：status={last.get('status')}"
                  f"  唤醒={'是' if last.get('wake') else '否'}"
                  f"  写了 {n_ev} 条事件")
            if last.get("note"):
                print(f"           note: {last['note']}")
            if last.get("text"):
                p = last.get("asr_pass")
                print(f"           转写：「{last['text']}」"
                      f"（{'单遍' if p is None else f'pass{p}'}，"
                      f"{last.get('asr_seconds')}s）")
            if last.get("status") == "no_enrollment":
                # ★ 这条很重要：库里没声纹时**永远走不到第二遍**，
                #   于是下面的数字偏低 —— 而偏低的方向正好是"看起来挺快"
                print(f"           ⚠️ 库里没有声纹，这一句**没走到两遍转写**：")
                print(f"              下面的数字偏低（少了 pass2 那一遍）。")
                print(f"              真延迟要先把你自己录进去（/voice enroll）。")
    finally:
        store.log_event = real_log
        store.best_voice_match = real_best
        for obj, attr, fn in wrapped:
            setattr(obj, attr, fn)
        asr.transcribe_two_pass = real_two

    total = statistics.median(totals) if totals else 0.0
    known = stage.report(total)

    # ── 排队：**推算**，而且说清楚它是推算 ──
    print(f"\n{'=' * 68}\n用户感觉到的那个数\n{'=' * 68}")
    print(f"  实测：说完最后一个字 → 事件写进记忆  中位 {total:.3f}s")
    if total:
        worst = total * INFER_QUEUE_SIZE
        print(f"\n  推算：还要加上**排队等待**。队列深度是 {INFER_QUEUE_SIZE}，")
        print(f"        所以最坏情况下你前面压着 {INFER_QUEUE_SIZE} 段：")
        print(f"        最多再等 {INFER_QUEUE_SIZE} × {total:.3f} ≈ {worst:.2f}s"
              f"  ⇒ 最坏约 {total + worst:.2f}s")
        print(f"        ★ 这一段是**推算不是实测**（实测排队要常驻模块正在跑，")
        print(f"          这个脚本量不到）。真排队延迟读运行中的 hearing 状态。")
        print(f"        ★ 队列满了会**丢最旧的段**（不是排队无限等）：")
        print(f"          连续快说时你丢的是「前一句」，不是「这一句」。")
    print(f"\n  怎么算慢：RTF 大于 1 就是转写比说话还慢（会持续落后）；")
    print(f"  真语音实测 RTF 约 0.05–0.2，而**纯静音是 2.5** —— 所以")
    print(f"  「净语音闸门」不只是省时间，它挡掉的是最坏情况。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
