"""真机唤醒词验收 —— **唯一**能回答「它到底认不认得出我叫它」的脚本

## 为什么非要有它

`scripts/test_wake_words.py` 那 111 条断言全绿，只说明**匹配规则**是对的
（归一化、变体、错字容忍、摘词不篡改）。它对这个问题的回答是**零**：
一段真人的「你好机器」经真麦克风、真 silero、真 Whisper 之后，
输出的到底是什么字，那里一个字都没验，因为它一个模型都没加载。

而这件事失败的方式全是**静默**的：
- 转成「你好鸡气」→ 不命中，日志干净，用户只觉得"它有时候听不见我"
- 转成「你好機器」→ 繁体，匹配不上（所以有 pass1 那条强制简体的提示）
- 在噪声上编出「你好机器」→ **误唤醒**（危险的那一侧：它开始听别人的话）

三种都不会报错。只有把真音频喂进真模型数一遍，才知道各占多少。

## 两件事必须分开看（比例完全不同）

1. **召回**（该叫醒时叫醒了吗）—— 念 N 遍唤醒词，数命中几遍。
   失败只让你多喊一遍，烦但安全。
2. **误唤醒**（不该叫醒时叫醒了吗）—— 念 N 句**不含**唤醒词的普通话，
   数有几段被判成命中。★ 这一侧才是危险的：误唤醒意味着它开始响应
   不该响应的话，而声纹闸门此时是**唯一**的防线。
   这一条不达标时，正确做法是收紧唤醒词或改用它，**不是**调声纹阈值。

## 它顺带复核的两条结论

- **两遍转写的并集才行**：分别报 pass1 / pass2 的命中数。
  如果 pass2 一次都没多救回来，说明那个偏置没起作用（或者 pass1 已经够了）。
- **near-miss 能不能被看见**：没命中的那些里，有多少被 `miss_hint` 认出来
  （即"像在叫我"）。这个数如果远低于失败数，说明失败是"转成了一串无关的字"，
  那种情况连 near-miss 都留不下痕迹。

## 用法

    # 真人念：会让你念 N 遍唤醒词，再念 N 句普通句子
    venv/Scripts/python.exe scripts/diag_wake_word.py

    # 冒烟（不测准确率）：拿现成的 wav 走一遍，确认整条链路能跑通
    venv/Scripts/python.exe scripts/diag_wake_word.py --wav some.wav --wav other.wav

★ `--wav` 模式**不能**用来判定唤不唤醒得了：素材是合成的，比真人干净得多。
  它只回答"代码这条路通不通"。真结论必须念。

本脚本不写记忆、不改库、不改配置。
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _console  # noqa: F401  Windows 控制台 UTF-8

import numpy as np  # noqa: E402

from src.audio import wake  # noqa: E402
from src.audio.asr import asr  # noqa: E402
from src.audio.segmenter import SAMPLE_RATE  # noqa: E402
from src.config import get_config  # noqa: E402
from src.paths import WHISPER_DIR  # noqa: E402

BAR = "─" * 64


def bar(title):
    print(f"\n{BAR}\n{title}\n{BAR}")


def read_wav(path):
    """读一个 wav → int16 单声道 16k。**只支持流水线的线上格式。**

    ★ 采样率不对时**拒绝**，不重采样：重采样会改变频谱，而声纹与 Whisper
      都对频谱敏感 —— 悄悄重采样等于拿一份和真机不同的音频去做诊断，
      得到的数字漂亮但无关（`mic_record` 拒绝非 16k 是同一条理由）。
    """
    import wave

    with wave.open(str(path), "rb") as w:
        if w.getframerate() != SAMPLE_RATE or w.getnchannels() != 1 \
                or w.getsampwidth() != 2:
            raise ValueError(
                f"{path}: 需要 16kHz/单声道/16bit，实际 "
                f"{w.getframerate()}Hz/{w.getnchannels()}ch/"
                f"{w.getsampwidth() * 8}bit")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").copy()


def transcribe_both(pcm, prompt2):
    """跑一次两遍转写，返回 `(结果, pass1文本, pass2文本或None)`"""
    words = wake.wake_words()
    r = asr.transcribe_two_pass(
        pcm, match_fn=lambda t: wake.match(t)["hit"],
        prompt2=prompt2 or (f"{words[0]}。" if words else None))
    p1 = r.get("pass1")
    p2 = r.get("pass2")
    return r, (p1 or {}).get("text", ""), (p2 or {}).get("text")


def report_one(idx, pcm, label, prompt2, quiet=False):
    """转写一段，返回一条结果 dict（不打分，只记录事实）"""
    seconds = len(pcm) / SAMPLE_RATE
    t0 = time.perf_counter()
    r, t1, t2 = transcribe_both(pcm, prompt2)
    dt = time.perf_counter() - t0

    m = wake.match(r.get("text") or "")
    out = {
        "what": label, "seconds": seconds, "took": dt,
        "ok": bool(r.get("ok")), "pass": r.get("pass"),
        "text": r.get("text") or "", "t1": t1, "t2": t2,
        "hit": bool(m["hit"]), "word": m["word"],
        "near": wake.miss_hint(r.get("text") or ""),
        "strip": wake.strip_wake(r.get("text") or ""),
        "reason": r.get("reason"),
    }
    if not quiet:
        flag = "命中" if out["hit"] else ("near-miss" if out["near"] else "未命中")
        which = f"pass{out['pass']}" if out["pass"] else "两遍都没中"
        print(f"  [{idx:2}] {seconds:4.2f}s  {dt:5.2f}s  {flag:9} {which:8}"
              f"  「{out['text']}」")
        # 没命中时把两遍分别是什么打出来 —— 这才是"为什么没中"的答案
        if not out["hit"] and (t1 or t2):
            if t2 is not None:
                print(f"       pass1「{t1}」/ pass2「{t2}」")
            else:
                print(f"       pass1「{t1}」（pass1 未命中，但没跑 pass2 "
                      f"—— 比如被幻觉过滤清空了）")
    return out


def summarize(rows, what):
    """把一批结果打成一个表 + 一句结论"""
    n = len(rows)
    if not n:
        return
    hit = [r for r in rows if r["hit"]]
    hit1 = [r for r in hit if r["pass"] == 1]
    hit2 = [r for r in hit if r["pass"] == 2]
    toks = np.array([r["took"] for r in rows])
    print(f"\n  {what}：{len(hit)}/{n} 命中"
          f"（pass1 直接中 {len(hit1)}，靠 pass2 才中 {len(hit2)}）"
          f"  转写中位 {np.median(toks):.2f}s  最大 {toks.max():.2f}s")
    bad = [r for r in rows if not r["hit"]]
    if bad and what.startswith("召回"):
        print(f"  没命中的 {len(bad)} 条：")
        for r in bad:
            print(f"    · 念的「{r['what']}」→ 转成「{r['text']}」"
                  f"（{'像在叫我' if r['near'] else '连 near-miss 都不是'}）")
    return {"n": n, "hit": len(hit), "pass1": len(hit1), "pass2": len(hit2)}


def verdict(recall, false_wake):
    """给人看的两句话 —— 不给数值建议，因为该怎么改取决于**失败的样子**"""
    bar("结论")
    if recall:
        r = recall["hit"] / recall["n"]
        print(f"  召回：{recall['hit']}/{recall['n']} = {r*100:.0f}%")
        print("   ★ 这是「喊它它答不答」的比例。低于 80% 就不要往下走 ——")
        print("     用户拍板的流水线是「声纹在唤醒词之前」，召回不够时")
        print("     每一种补救（加长 end_silence_ms / 换唤醒词 / 换麦克风位置）")
        print("     都比你想象的便宜，而「它有时候听不见我」是最难查的那种 bug。")
        if recall["pass2"]:
            print(f"   ★ pass2 多救回了 {recall['pass2']} 遍 —— 两遍的并集确实有用")
        else:
            print("   ⚠️ pass2 一遍都没多救回来。可能 pass1 已经够了，")
            print("      也可能那条偏置没起作用（比如提示词没传对）")
    if false_wake:
        n = false_wake["n"]
        f = false_wake["n_false"]
        print(f"\n  误唤醒：{f}/{n}"
              + ("   ✓ 没有把普通句子认成唤醒词" if f == 0 else ""))
        if f:
            print("   ✗ 这一侧才是危险的：它开始响应不该响应的话。")
            print("     声纹闸门此时是**唯一**的防线 —— 请确认它真的挡得住，")
            print("     而不是去调声纹阈值让它更容易放行。")


def main():
    ap = argparse.ArgumentParser(description="真机唤醒词验收")
    ap.add_argument("--takes", type=int, default=6,
                    help="每种素材录几遍（默认 6：唤醒词 6 遍 + 普通句 6 句）")
    ap.add_argument("--wav", action="append", default=[],
                    help="跳过麦克风，直接转写这些 wav（可多次）。"
                         "★ 只用来冒烟，不能用来判定准确率")
    ap.add_argument("--device", type=int, default=None)
    ap.add_argument("--no-false-wake", action="store_true",
                    help="跳过误唤醒那一组（只测召回）")
    args = ap.parse_args()

    h = get_config("hearing") or {}
    words = wake.wake_words()
    print("唤醒词真机验收")
    print("=" * 64)
    print(f"  配置里的唤醒词：{words}")
    print(f"  归一化之后（这才是匹配时用的形）："
          f"{[wake.normalize(w) for w in words]}")
    print(f"  转写模型：{h.get('asr_model')} / {h.get('asr_device')} / "
          f"{h.get('asr_compute_type')}   模型目录：{WHISPER_DIR}")
    print(f"  pass1 提示词：「{h.get('asr_prompt_pass1')}」"
          f"   pass2 现取唤醒词（配置里那份只是兜底）")

    if not words:
        print("\n✗ 配置里没有唤醒词 —— 什么都测不了。先 /voice wake <词>")
        return 2

    # ── 素材一：唤醒词本身 ──
    if args.wav:
        bar("冒烟：转写现成的 wav（不能用来判定准确率）")
        print("  ⚠️ 这些素材不是真人念的，比真人干净得多。")
        print("     它只回答「这条路通不通」，不回答「认不认得出我」。\n")
        rows = []
        for i, p in enumerate(args.wav, 1):
            try:
                pcm = read_wav(p)
            except Exception as e:
                print(f"  [{i:2}] 跳过 {p}：{e}")
                continue
            rows.append(report_one(i, pcm, Path(p).name, None))
        if not rows:
            print("\n✗ 一个都没读进来")
            return 1
        n_ok = sum(1 for r in rows if r["ok"])
        n_hit = sum(1 for r in rows if r["hit"])
        print(f"\n  转写成功 {n_ok}/{len(rows)}，命中唤醒词 {n_hit}/{len(rows)}")
        for r in rows:
            print(f"    · 「{r['what']}」→「{r['text']}」摘词后「{r['strip']}」"
                  f" {'命中' if r['hit'] else '未命中'}")
        print("\n  冒烟到此为止 —— 准确率请不带 --wav 重新跑一遍，真人念。")
        return 0

    from _mic import Recorder, dropped_line, frame_timing_line

    print(f"\n即将录 {args.takes} 遍**唤醒词**（念「{'、'.join(words)}」），"
          f"每遍之间停一下。")
    print("按回车开始（Ctrl+C 退出）…", end="")
    try:
        input()
    except (EOFError, KeyboardInterrupt):
        print("\n已取消")
        return 1

    recall_rows = []
    false_rows = []
    try:
        with Recorder(device_index=args.device, owner="diag_wake") as rec:
            bar(f"第一组：唤醒词 × {args.takes}（每遍只念唤醒词，念完停一下）")
            for i in range(1, args.takes + 1):
                print(f"\n  第 {i} 遍：请念「{'、'.join(words)}」")
                seg = rec.record(timeout=15.0)
                if seg is None:
                    print("    （没听到 —— 跳过这一遍，重录请重跑本脚本）")
                    continue
                if seg.speech_seconds < 0.4:
                    print(f"    （净语音只有 {seg.speech_seconds:.2f}s，太短，跳过）")
                    continue
                recall_rows.append(report_one(
                    i, seg.pcm, f"第{i}遍", None))
            print(f"\n  音频：{frame_timing_line(rec.last_stats.get('frame_ms'))}"
                  f"  {dropped_line(rec.last_stats.get('dropped'))}")

            if not args.no_false_wake:
                bar(f"第二组：普通句子 × {args.takes}"
                    f"（**故意说些像但不含**唤醒词的话）")
                print("  建议念这类：今天天气不错 / 你好吗 / 那个机器坏了没")
                print("  ★ 这一组测的是误唤醒 —— 它比召回更重要。")
                for i in range(1, args.takes + 1):
                    print(f"\n  第 {i} 句：随便说一句普通话（别含唤醒词）")
                    seg = rec.record(timeout=15.0)
                    if seg is None:
                        print("    （没听到 —— 跳过）")
                        continue
                    if seg.speech_seconds < 0.4:
                        print(f"    （净语音只有 {seg.speech_seconds:.2f}s，太短，跳过）")
                        continue
                    r = report_one(i, seg.pcm, f"普通第{i}句", None)
                    false_rows.append(r)
    except KeyboardInterrupt:
        print("\n\n中断 —— 已有的这些照样出结论：")
    except RuntimeError as e:
        print(f"\n✗ {e}")
        return 1

    if not recall_rows and not false_rows:
        print("\n✗ 一遍都没录到，没法出结论")
        return 1

    bar("逐条结果")
    rec = summarize(recall_rows, "召回")
    n_false = sum(1 for r in false_rows if r["hit"])
    fw = summarize(false_rows, "误唤醒")
    if fw:
        fw["n_false"] = n_false
    verdict(rec, fw)

    print("\n" + "=" * 64)
    print("★ 没命中的那些请**照着它的转写看**：如果错得集中（总是「鸡气」），")
    print("  那是麦克风/房间的固定问题，换位置或换唤醒词能解决；")
    print("  如果错得随机，那是模型太小 —— `asr_model` 从 base 换 small")
    print("  （显存与时间都会涨，见 config/default.yaml 的 asr_model 注释）。")
    print("★ 结论请写进 CLAUDE.md 的听觉交付说明 —— 这个数字没有别的地方会记。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
