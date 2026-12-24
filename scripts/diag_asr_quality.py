"""真机转写质量诊断 —— 定 `asr_model`、以及**复核 pass1 提示词到底有没有用**

## 它回答两个问题

1. **`asr_model` 该选哪个**（tiny / base / small）。配置里现在写的是 `base`，
   而它是在没有真机数据的情况下选的。模型越大越准也越慢越占内存，
   这个权衡**没有离线答案** —— 需要你的嗓子、你的麦克风、你的句式。

2. **pass1 那条提示词（「以下是普通话的句子。」）真的在起作用吗**
   配置注释里的实测是「12/12 → 9/12」，也就是说**不加提示时 Whisper 输出繁体**，
   而「機器」匹配不上「机器」。这件事有一个静默失效的历史：
   `hearing.py` 的 `_cfg()` 会把不在 `HEARING_DEFAULTS` 里的键丢掉，
   而 `asr_prompt_pass1` 曾经不在那份表里 —— 于是那条提示词**从来没被传出去**，
   代码看起来完全正常。本脚本把三种策略并排打出来，一眼能看出差别。

## 三种策略（同一段音频，同一个模型）

| 策略 | 提示词 | 它是干什么的 |
|---|---|---|
| 无提示 | 无 | 基线。**繁体问题就在这一栏暴露** |
| pass1 | 普通话提示 | 强制简体。这是唤醒词能匹配上的前提 |
| 两遍 | pass1 → 唤醒词偏置 | 实际的运行路径（只有本人说话时才走两遍） |

## 用法

    # 真机：会让你念 N 句（这才是能下结论的用法）
    venv/Scripts/python.exe scripts/diag_asr_quality.py

    # 冒烟：转写现成的 wav（★ 不能用来定 asr_model，合成音太干净）
    venv/Scripts/python.exe scripts/diag_asr_quality.py --wav data/tmp/x.wav

    # 比较多个模型（缺的会告诉你缺哪个，不会自己去下）
    venv/Scripts/python.exe scripts/diag_asr_quality.py --models tiny,base,small --fetch

本脚本不写记忆、不改库、**不改配置** —— 它只报数字，采纳是另一件事。
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _console  # noqa: F401  Windows 控制台 UTF-8

import numpy as np  # noqa: E402

from src.audio import wake  # noqa: E402
from src.audio.asr import AsrEngine, resolve_model_dir  # noqa: E402
from src.audio.segmenter import SAMPLE_RATE  # noqa: E402
from src.config import get_config  # noqa: E402
from src.paths import WHISPER_DIR  # noqa: E402

BAR = "─" * 68

#: 繁→简 对照。**只列 Whisper 不加提示时真的会吐的那些常见字。**
#: ★ 这是一个**下界**：数不出来的是漏报，不是误报 ——
#:   所以"繁体字数 0"不等于"全是简体"，而"繁体字数 >0"一定有问题。
_TRAD = [
    ("機", "机"), ("說", "说"), ("這", "这"), ("裡", "里"), ("為", "为"),
    ("對", "对"), ("開", "开"), ("關", "关"), ("還", "还"), ("沒", "没"),
    ("聽", "听"), ("見", "见"), ("時", "时"), ("間", "间"), ("問", "问"),
    ("題", "题"), ("經", "经"), ("過", "过"), ("現", "现"), ("準", "准"),
    ("備", "备"), ("麼", "么"), ("們", "们"), ("個", "个"), ("會", "会"),
    ("來", "来"), ("後", "后"), ("語", "语"), ("話", "话"), ("幫", "帮"),
    ("氣", "气"), ("車", "车"), ("電", "电"), ("腦", "脑"), ("樣", "样"),
    ("覺", "觉"), ("應", "应"), ("該", "该"), ("當", "当"), ("買", "买"),
    ("賣", "卖"), ("錢", "钱"), ("長", "长"), ("門", "门"), ("幾", "几"),
    ("點", "点"), ("鐘", "钟"), ("師", "师"), ("學", "学"), ("醫", "医"),
    ("體", "体"), ("頭", "头"), ("臉", "脸"), ("聲", "声"), ("響", "响"),
    ("樂", "乐"), ("熱", "热"), ("溫", "温"), ("風", "风"), ("雲", "云"),
    ("陽", "阳"), ("陰", "阴"), ("綠", "绿"), ("紅", "红"), ("藍", "蓝"),
    ("黃", "黄"), ("線", "线"), ("網", "网"), ("頁", "页"), ("檔", "档"),
    ("資", "资"), ("訊", "讯"), ("計", "计"), ("數", "数"), ("據", "据"),
    ("庫", "库"), ("錯", "错"), ("誤", "误"), ("檢", "检"), ("測", "测"),
    ("試", "试"), ("驗", "验"), ("證", "证"), ("錄", "录"), ("製", "制"),
    ("傳", "传"), ("輸", "输"), ("轉", "转"), ("換", "换"), ("讀", "读"),
    ("寫", "写"), ("刪", "删"), ("複", "复"), ("簡", "简"), ("單", "单"),
    ("雙", "双"), ("選", "选"), ("擇", "择"), ("種", "种"), ("類", "类"),
    ("級", "级"), ("組", "组"), ("統", "统"), ("畫", "画"), ("圖", "图"),
    ("標", "标"), ("記", "记"), ("憶", "忆"), ("習", "习"), ("慣", "惯"),
]
_TRAD_MAP = dict(_TRAD)


def trad_chars(text):
    """返回文本里出现过的繁体字（去重、排序，便于打印）"""
    return sorted({c for c in str(text) if c in _TRAD_MAP})


def read_wav(path):
    """读 wav → int16 单声道 16k。**只支持流水线的线上格式**（见 diag_wake_word）"""
    import wave

    with wave.open(str(path), "rb") as w:
        if w.getframerate() != SAMPLE_RATE or w.getnchannels() != 1 \
                or w.getsampwidth() != 2:
            raise ValueError(
                f"{path}: 需要 16kHz/单声道/16bit，实际 "
                f"{w.getframerate()}Hz/{w.getnchannels()}ch/"
                f"{w.getsampwidth() * 8}bit")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").copy()


# ─────────────── 策略 ───────────────

def strategies(engine, p1_prompt, prompt2):
    """返回 `[(名字, 一行说明, 调用函数)]`。三种策略，同一段音频。"""
    def no_prompt(pcm):
        return engine.transcribe(pcm, prompt=None)

    def with_p1(pcm):
        return engine.transcribe(pcm, prompt=p1_prompt)

    def two_pass(pcm):
        return engine.transcribe_two_pass(
            pcm, match_fn=lambda t: wake.match(t)["hit"], prompt2=prompt2)

    return [
        ("无提示", "基线。繁体问题在这里暴露", no_prompt),
        ("pass1", f"强制简体：「{p1_prompt}」", with_p1),
        ("两遍", "实际运行路径：pass1 → 唤醒词偏置", two_pass),
    ]


def run_one(engine, pcm, name, fn):
    seconds = len(pcm) / SAMPLE_RATE
    t0 = time.perf_counter()
    r = fn(pcm)
    dt = time.perf_counter() - t0
    text = r.get("text") or ""
    m = wake.match(text)
    return {
        "what": name, "audio": seconds, "took": dt,
        "text": text, "ok": bool(r.get("ok")),
        "reason": r.get("reason"), "pass": r.get("pass"),
        "trad": trad_chars(text), "hit": bool(m["hit"]),
        "rtf": dt / seconds if seconds else 0.0,
        "dropped": r.get("dropped", 0),
    }


def table(rows, title):
    """一策略一张小表"""
    if not rows:
        return
    print(f"\n  ── {title} ──")
    for r in rows:
        mark = "✓命中" if r["hit"] else ("·未中" if r["ok"] else "✗失败")
        tag = f" 繁體{''.join(r['trad'])}" if r["trad"] else ""
        print(f"    {mark}  {r['audio']:4.2f}s → {r['took']:5.2f}s "
              f"(RTF {r['rtf']:4.2f})  「{r['text']}」{tag}")
        if not r["ok"]:
            print(f"           （ok=False，reason={r['reason']}，"
                  f"被幻觉过滤丢 {r['dropped']} 段）")


def summarize(rows):
    """一批结果 → 一行汇总"""
    n = len(rows)
    if not n:
        return None
    took = np.array([r["took"] for r in rows])
    return {
        "n": n,
        "hit": sum(1 for r in rows if r["hit"]),
        "trad": sum(len(r["trad"]) for r in rows),
        "p50": float(np.median(took)),
        "max": float(took.max()),
        "rtf": float(np.median([r["rtf"] for r in rows])),
        "failed": sum(1 for r in rows if not r["ok"]),
    }


def main():
    ap = argparse.ArgumentParser(description="真机转写质量诊断")
    ap.add_argument("--models", default=None,
                    help="逗号分隔，默认只用配置里的那一个。例：tiny,base,small")
    ap.add_argument("--wav", action="append", default=[],
                    help="转写这些 wav（可多次）。★ 冒烟用，不能用来定模型")
    ap.add_argument("--takes", type=int, default=5, help="真机录几句（默认 5）")
    ap.add_argument("--device", type=int, default=None)
    ap.add_argument("--fetch", action="store_true",
                    help="缺少的模型**问过之后**才下载（走 hf-mirror，落 D 盘）")
    args = ap.parse_args()

    h = get_config("hearing") or {}
    p1 = h.get("asr_prompt_pass1")
    words = wake.wake_words()
    prompt2 = f"{words[0]}。" if words else (h.get("asr_prompt_pass2") or None)
    names = ([x.strip() for x in args.models.split(",") if x.strip()]
             if args.models else [str(h.get("asr_model"))])

    print("转写质量诊断（定 asr_model / 复核 pass1 提示词）")
    print("=" * 68)
    print(f"  候选模型：{names}")
    print(f"  设备/精度/线程：{h.get('asr_device')} / {h.get('asr_compute_type')}"
          f" / {h.get('asr_threads')}")
    print(f"  pass1 提示词：「{p1}」")
    print(f"  pass2 提示词：「{prompt2}」（现取当前唤醒词）")
    print(f"  唤醒词：{words}")
    print(f"  模型目录：{WHISPER_DIR}")

    # ── 缺哪些模型（**不自己下**，除非 --fetch）──
    found, missing = {}, []
    for n in names:
        d = resolve_model_dir(n)
        if d:
            found[n] = d
        else:
            missing.append(n)
    if missing:
        print(f"\n  本地没有：{missing}")
        have = [p.name for p in WHISPER_DIR.iterdir()] if WHISPER_DIR.is_dir() \
            else ["（目录不存在）"]
        print(f"  目录里现成的：{have}")
        for n in missing:
            print(f"    hf download Systran/faster-whisper-{n} "
                  f"--local-dir \"{WHISPER_DIR / f'faster-whisper-{n}'}\"")
            print(f"      （先设 HF_ENDPOINT=https://hf-mirror.com 走国内镜像；"
                  f"落点必须是 D 盘）")
        if not found:
            print("\n✗ 一个候选模型都没有，跑不了")
            return 2
        if args.fetch:
            print(f"\n  --fetch 已给：下载需要联网，且会占 C 盘缓存。")
            print(f"  ★ 本脚本**不代跑下载命令** —— 上面那几行请你手动执行，")
            print(f"    失败的校验/落点问题需要你自己看见。")
        print()

    # ── 素材 ──
    material = []          # [(名字, pcm)]
    if args.wav:
        print("  ⚠️ --wav 模式：素材是现成的音频文件，**不能用来定 asr_model**。")
        print("     它只回答「这三种策略有没有差别」和「整条链路通不通」。")
        for p in args.wav:
            try:
                material.append((Path(p).name, read_wav(p)))
            except Exception as e:
                print(f"     跳过 {p}：{e}")
        if not material:
            print("\n✗ 一个 wav 都没读进来")
            return 1
    else:
        from _mic import Recorder

        print(f"\n即将录 {args.takes} 句。建议照着念下列句子"
              f"（**含唤醒词的和不含的都要有**）：")
        print("  1) 你好机器")
        print("  2) 你好机器，帮我看看今天天气怎么样")
        print("  3) 今天天气不错，我准备出门走走")
        print("  4) 那个机器好像坏了，要找人修一下")
        print("  5) 我下午三点钟有个会，得提前出门")
        print("按回车开始（Ctrl+C 退出）…", end="")
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            print("\n已取消")
            return 1
        try:
            with Recorder(device_index=args.device, owner="diag_asr") as rec:
                for i in range(1, args.takes + 1):
                    print(f"\n  第 {i}/{args.takes} 句：请念（念完停一下）")
                    seg = rec.record(timeout=20.0)
                    if seg is None or seg.speech_seconds < 0.4:
                        print("    （没听到或太短 —— 跳过）")
                        continue
                    material.append((f"第{i}句", seg.pcm.copy()))
        except KeyboardInterrupt:
            print("\n\n中断 —— 已有的照样出结果：")
        except RuntimeError as e:
            print(f"\n✗ {e}")
            return 1
        if not material:
            print("\n✗ 一句都没录到")
            return 1

    # ── 逐个模型、逐个策略 ──
    all_summary = {}
    for name in [n for n in names if n in found]:
        print(f"\n{BAR}\n模型 {name}    {found[name]}\n{'─' * 68}")
        t_load = time.perf_counter()
        eng = AsrEngine(model_dir=found[name])
        try:
            eng.ensure_loaded()
        except Exception as e:
            print(f"  ✗ 加载失败：{type(e).__name__}: {e}")
            continue
        print(f"  加载耗时 {time.perf_counter() - t_load:.2f}s"
              f"（**不计入下面的数字** —— 运行时常驻，只加载一次）")
        for sname, sdesc, fn in strategies(
                eng, p1, prompt2):
            rows = []
            for what, pcm in material:
                try:
                    rows.append(run_one(eng, pcm, what, fn))
                except Exception as e:
                    print(f"    ✗ {what}: {type(e).__name__}: {e}")
            table(rows, f"{sname}（{sdesc}）")
            all_summary[(name, sname)] = summarize(rows)

    # ── 汇总 ──
    print(f"\n{'=' * 68}\n汇总\n{'=' * 68}")
    print(f"  {'模型':<10}{'策略':<10}{'唤醒词命中':<12}{'繁体字':<9}"
          f"{'中位耗时':<10}{'中位RTF':<9}{'失败段'}")
    for (name, sname), s in all_summary.items():
        if not s:
            continue
        print(f"  {name:<10}{sname:<10}{s['hit']}/{s['n']:<10}"
              f"{s['trad']:<9}{s['p50']:<10.2f}{s['rtf']:<9.2f}{s['failed']}")

    print(f"\n{'─' * 68}")
    print("怎么读这张表：")
    # 按**模型**分别看：繁体是不是真的出现了、提示词有没有把命中率抬上去。
    # 不写成一堆 if/elif 猜，而是把两个数直接比出来 —— 结论必须是这批数据的
    # 结论，不是脚本作者先想好的那一个。
    for name in [n for n in names if n in found]:
        plain = all_summary.get((name, "无提示"))
        p1s = all_summary.get((name, "pass1"))
        if not plain:
            continue
        if plain["trad"]:
            print(f"  ★ [{name}] 「无提示」出现了 {plain['trad']} 个繁体字，"
                  f"pass1 之后是 {p1s['trad'] if p1s else '?'} 个 ——")
            print(f"     **不需要那条提示词**这个想法在这台机器上被证伪了一次。")
        else:
            print(f"  · [{name}] 这批素材没吐繁体。**这不代表不需要那条提示词**：")
            print(f"    繁体与话题/句式相关（实测过 12/12 → 9/12），")
            print(f"    样本少的时候它会碰巧不出现。")
        if p1s and plain["hit"] != p1s["hit"]:
            print(f"    命中：「无提示」{plain['hit']}/{plain['n']} → "
                  f"「pass1」{p1s['hit']}/{p1s['n']} —— 提示词确实改变了结果")
        elif p1s:
            print(f"    命中三栏相同（{plain['hit']}/{plain['n']}）—— "
                  f"这批素材**区分不出**策略，结论留白")
    print(f"  · 选模型：命中率相同时**选最小**的那个（更省内存、更快）。")
    print(f"    命中率不同时，差距能不能接受只有你知道 —— 本脚本不给建议值。")
    if args.wav:
        print(f"\n  ⚠️ 这批素材是文件形式的（多半是合成的），**不要据此改 "
              f"asr_model**。")
        print(f"     真结论要真人念：去掉 --wav 再跑一遍。")
    print(f"\n  结论请写进 CLAUDE.md 的听觉交付说明，并同步 "
          f"config/default.yaml 的 asr_model 注释。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
