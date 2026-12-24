"""真机声纹标定 —— **定阈值的唯一办法**

`config/default.yaml` 里 `voice_match_threshold: 0.55` 是**抄来的占位符**。
说话人余弦分数随麦克风、距离、嗓门、房间混响漂移极大，论文里的 0.4/0.6
抄过来大概率是错的（可能太松 → 放行陌生人，也可能太紧 → 你自己喊不醒）。
**没有任何离线测试能替代这个脚本** —— 它要的是你的嗓子、你的麦克风、你的房间。

## 它做什么

两个发音人，每人念 N 遍**两种素材**：

| 素材 | 时长 | 为什么必须测它 |
|---|---|---|
| 长句（`_tts.DEFAULT_TEXT`） | 约 3 秒 | 声纹的舒适区。这一组是**上界**——实际使用时根本拿不到这么好的素材 |
| **唤醒词本身** | 0.8–1.0 秒 | ★★ **实际使用时唯一要判的素材**。用户拍板的流水线是"声纹在唤醒词之前"，所以真实场景每次要判的就是这 1 秒 |

第二组是**这个脚本存在的理由**。如果长句分得开、唤醒词分不开，
那么"声纹放在唤醒词之前"这个设计就不成立 —— 而这件事只有真人念一遍才知道。

## 它怎么算（两个口径，别只看一个）

1. **原始 N×N 余弦矩阵** —— 给人看的。对角线恒为 1.000（向量和它自己比），
   所以**统计量一律排除对角线**。
2. **留一法试验**（真正定阈值的依据）—— 每遍当查询，同一人的**其余各遍取均值**
   当库里的那条记录。这与运行时的情形一致：库里存的是平均向量，来的是一遍新录音。
   ★ 直接拿两两相似度定阈值是错的：运行时比的是"新录音 vs 均值"，
   而均值比任何单遍都更稳，两两相似度会**系统性低估**同人分数。

## 它输出什么

同人最小 / 异人最大 / 间隔，以及一个建议阈值。**间隔 <= 0 时它不会给建议值** ——
那意味着两群分数叠在一起，**没有任何阈值能同时做到"放行你"和"挡住别人"**，
那时该做的是换麦克风位置或加长素材，不是硬调一个数。

阈值给出来之后，你自己决定要不要写进 `config/default.yaml`。
本脚本**不改任何配置、不写记忆、不写库** —— 标定和采纳是两件事。

用法：
    venv/Scripts/python.exe scripts/diag_voiceprint.py
    venv/Scripts/python.exe scripts/diag_voiceprint.py --takes 5 --material short
    venv/Scripts/python.exe scripts/diag_voiceprint.py --speaker-a 我 --speaker-b 同事
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _console  # noqa: F401  Windows 控制台 UTF-8

import numpy as np  # noqa: E402

from _tts import DEFAULT_TEXT  # noqa: E402
from src.audio import voiceprint  # noqa: E402
from src.audio.voiceprint import SpeakerEmbedder, cosine, mean_vector  # noqa: E402

#: 两种素材。`short` 用配置里的唤醒词 —— 不写死"你好机器"，
#: 因为用户随时能 `/voice wake` 改掉，而这个脚本要永远跟着当前值走。
MATERIALS = ("long", "short")


def material_text(kind):
    if kind == "long":
        return DEFAULT_TEXT
    from src.config import get_config

    words = (get_config("hearing") or {}).get("wake_words") or ["你好机器"]
    return words[0]


def material_hint(kind):
    if kind == "long":
        return "用平常的语速念完，念完稍等一下"
    return ("**就念那四个字**（唤醒词）。这是实际使用时唯一要判的素材长度 —— "
            "别为了录清楚而拖长音，那会录出一个真实场景里不存在的样本")


def record_takes(rec, embedder, label, text, n_takes, *, min_speech=1.5, max_retry=3):
    """录 n_takes 遍，返回 [(vector, 说明), ...]。达到 max_retry 次仍失败就放弃。"""
    vectors = []
    for i in range(1, n_takes + 1):
        attempt = 0
        while True:
            attempt += 1
            print(f"\n  {label} 第 {i}/{n_takes} 遍"
                  + (f"（第 {attempt} 次尝试）" if attempt > 1 else ""))
            print(f"      请念：「{text}」")
            input("      ⏎ 回车开始…")

            seg = rec.record(timeout=15.0)
            if seg is None:
                print("      ✗ 没听到人说话（15 秒内没切出完整的段）")
            else:
                r = embedder.embed_segment(seg)
                if not r["ok"]:
                    print(f"      ✗ 净语音只有 {r['speech_seconds']:.2f}s，"
                          f"不到 {r['min_seconds']}s —— 请把整句念完")
                elif seg.speech_seconds < min_speech:
                    # 唤醒词那组天然短，`min_speech` 由调用方按素材给
                    print(f"      ✗ 净语音 {seg.speech_seconds:.2f}s 偏短"
                          f"（这一组要求 {min_speech}s 以上）")
                else:
                    vectors.append((r["vector"],
                                    f"{seg.speech_seconds:.2f}s/"
                                    f"{seg.speech_ratio*100:.0f}%"))
                    print(f"      ✓ 采到 {seg.speech_seconds:.2f}s 净语音"
                          f"（语音占比 {seg.speech_ratio*100:.0f}%）")
                    break

            if attempt >= max_retry:
                print(f"      ⚠ 连续 {max_retry} 次没采到，这一组作废")
                return vectors

        # 遍与遍之间停一下。**不是为了让用户休息** —— 是让录到的每一遍
        # 都落在不同的发声状态上（嗓门/距离/气息），这样测出来的同人分数
        # 才是真实分布，而不是"同一秒内的四次拷贝"（那会虚高）。
        if i < n_takes:
            input("      ⏎ 好，稍停一下再录下一遍…")
    return vectors


def analyse(kind, names, vectors_by_speaker):
    """打印矩阵 + 统计 + 建议阈值。返回建议值或 None。

    纯计算，不碰设备也不碰模型 —— 所以它能拿合成向量单独跑（见
    `scripts/test_voiceprint.py` 最后一节），不必等真人念 20 遍才发现算错了。
    """
    tags, vecs = [], []
    for name in names:
        for j, (v, info) in enumerate(vectors_by_speaker[name], 1):
            tags.append(f"{name[:4]}{j}")
            vecs.append(v)

    n = len(vecs)
    if n < 3:
        print(f"\n✗ 只采到 {n} 遍，算不出任何东西（至少要 2+1 遍）")
        return None
    if len(vectors_by_speaker[names[0]]) < 2 or len(vectors_by_speaker[names[1]]) < 2:
        print("\n✗ 有一个人采到的遍数不足 2 遍，无法做留一法")
        return None

    M = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            M[i, j] = cosine(vecs[i], vecs[j])

    print("\n" + "─" * 72)
    print(f"原始余弦矩阵（{kind}，{n} 遍）—— 对角线恒为 1.000，统计一律不看它")
    print("─" * 72)
    print("      " + " ".join(f"{t:>6}" for t in tags))
    for i in range(n):
        print(f"{tags[i]:>5} " + " ".join(f"{M[i,j]:6.3f}" for j in range(n)))

    # ── 留一法：真正定阈值的依据 ────────────────────────────
    # 运行时库里存的是**平均向量**，来的是**一遍新录音**。
    # 拿两两相似度定阈值是错的：均值比任何单遍都稳，
    # 两两相似度会**系统性低估**同人分数 → 阈值定得偏松 → 放行陌生人。
    trials = []      # (是不是本人, 对本人分数, 对别人最高分, 标签)
    for name in names:
        mine = [v for v, _ in vectors_by_speaker[name]]
        others = []
        for other in names:
            if other != name:
                others.extend(v for v, _ in vectors_by_speaker[other])
        if len(mine) < 2 or not others:
            continue
        other_mean = mean_vector(others)
        for i, v in enumerate(mine):
            # ★★ 留一：自己的均值里**必须排除自己**。不排除的话
            #    `cosine(v, own_mean)` 里含着 v 自己，分数会虚高，
            #    整组同人分数被抬到接近 1.000 —— 而那是标定脚本自己造出来的
            #    假象，运行时的库里根本没有"这一遍"。（本条是踩过的坑。）
            own_mean = mean_vector([x for j, x in enumerate(mine) if j != i])
            trials.append((name, cosine(v, own_mean), cosine(v, other_mean)))

    own_scores = [t[1] for t in trials]
    imp_scores = [t[2] for t in trials]
    same_min, same_mean = min(own_scores), float(np.mean(own_scores))
    imp_max, imp_mean = max(imp_scores), float(np.mean(imp_scores))
    sep = same_min - imp_max

    print("\n" + "─" * 72)
    print(f"留一法试验（每遍当查询；本人那侧用**其余各遍的均值**——与运行时一致）")
    print("─" * 72)
    print(f"  同人 {len(own_scores)} 次：最小 {same_min:.3f}  均值 {same_mean:.3f}")
    print(f"  异人 {len(imp_scores)} 次：最大 {imp_max:.3f}  均值 {imp_mean:.3f}")
    print(f"  间隔（同人最小 − 异人最大）= **{sep:+.3f}**")

    if sep <= 0:
        print("\n" + "!" * 72)
        print("✗ 两群分数**叠在一起了** —— 没有任何阈值能同时做到")
        print("  「放行你」和「挡住别人」。**这里不给建议值**，因为给任何一个数")
        print("  都是在两者之间二选一，而那个选择不该由一个脚本替你悄悄做掉。")
        print("\n  先试这三件事（按性价比排序）：")
        print("    1. 换麦克风位置/离嘴近一点 —— 混响和距离是这里的头号杀手")
        print("    2. 看上面矩阵里同人的那几遍是不是有一遍明显偏低（录砸了），重录那遍")
        print("    3. 加长素材（长句那组如果分得开、唤醒词分不开，那就是素材长度的问题）")
        print("!" * 72)
        return {"sep": sep, "same_min": same_min, "imp_max": imp_max,
                "threshold": None, "margin": None}

    # ★ 建议阈值取在间隔的 **0.7** 处（贴着同人那一端），不是中点。
    #
    #   分数高 = 像本人。阈值越高 → 越难通过 → 越挡得住冒名的人、
    #   也越容易把你自己拒掉。所以：
    #     往 imp_max 偏 = 更松 = 误接受（外人唤醒 agent）那一侧 ← **危险侧**
    #     往 same_min 偏 = 更严 = 误拒绝（你得多喊一遍）那一侧 ← 可见可恢复
    #   本项目明写了这两侧代价不对等（`voiceprint.py` 文件头那张表），
    #   所以这里必须往**严**的一侧倒。
    #
    #   两端都不取极值，各有各的理由：
    #     - 不取 imp_max：它是**5 个样本**的最大值，下一个陌生人能超过它
    #     - 不取 same_min：同上，它是**样本**的最小值，你自己下次可能更低
    #   0.7 是这两条之间的一处折中 —— 它不是从数据里推出来的，
    #   是"代价不对称"这个判断的取值。**改它就是在改你愿意被误拒多少。**
    thr = imp_max + 0.7 * sep
    print(f"\n  建议 voice_match_threshold: **{thr:.2f}**")
    print(f"    （可调范围 [{imp_max:.2f}, {same_min:.2f}]，往上是更严）")
    print(f"    （取 0.7 而不是中点 {imp_max + sep/2:.2f}：往**拒绝**侧偏 ——"
          f"误接受（外人喊醒 agent）比误拒绝（你多喊一遍）危险得多）")
    print(f"    （不取 {imp_max:.2f}：那是 **{len(imp_scores)} 个样本**的最大值，"
          f"下一个陌生人能超过它）")
    print(f"    ⇒ 如果实际用起来你觉得**自己被拒得太频繁**，往下调，"
          f"但别低于 {imp_max:.2f}")

    # ── voice_margin ────────────────────────────────────────
    # margin 是"top1 要比 top2 高出多少"。这个两人实验里 top2 只能是对方，
    # 而库里多一个人时 top2 可能**比对方更像你** → 实际间隙会更小。
    # 所以这里算出的是**乐观值**，不能贴着取。
    gaps = [t[1] - t[2] for t in trials]
    gap_min = min(gaps)
    print(f"\n  留一法下最小的 top1−top2 间隙：{gap_min:.3f}")
    if gap_min <= 0:
        print("    ⚠ 有试验里对方比本人还像 —— 这一组素材不足以定 margin，"
              "保持配置文件里的默认值，先别动它")
        margin = None
    else:
        margin = round(gap_min * 0.6, 2)
        print(f"    建议 voice_margin: **{margin}**（间隙的 6 折）")
        print(f"    ★ 这是**乐观值**：两人实验里 top2 只能是对方，库里多一个人时"
              f" top2 可能更像你 → 实际间隙更小。别贴着 {gap_min:.3f} 取。")

    return {"sep": sep, "same_min": same_min, "imp_max": imp_max,
            "threshold": round(thr, 2), "margin": margin}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--takes", type=int, default=5, help="每人每种素材念几遍（默认 5）")
    ap.add_argument("--material", choices=("long", "short", "both"), default="both")
    ap.add_argument("--speaker-a", default="A", help="第一个发音人的名字")
    ap.add_argument("--speaker-b", default="B", help="第二个发音人的名字")
    ap.add_argument("--device", type=int, default=None, help="设备索引，默认自动挑")
    ap.add_argument("--save", default=None,
                    help="把采到的向量存成 .npz（默认不存）—— 重录 20 遍很贵，"
                         "分析口径要改时用得上。★ 这是生物特征数据，自己决定存哪")
    args = ap.parse_args()

    if args.speaker_a == args.speaker_b:
        print("✗ 两个发音人的名字不能一样")
        return 1
    names = (args.speaker_a, args.speaker_b)
    kinds = MATERIALS if args.material == "both" else (args.material,)

    embedder = SpeakerEmbedder()
    try:
        embedder.ensure_loaded()
    except RuntimeError as e:
        print(f"✗ {e}")
        return 1
    print(f"\n声纹模型：{embedder.model_name}")

    from _mic import Recorder, frame_timing_line

    rec = Recorder(device_index=args.device, owner="diag_voiceprint")
    if not rec.start():
        return 1

    saved = {}
    suggested = {}
    try:
        for kind in kinds:
            text = material_text(kind)
            print("\n" + "═" * 72)
            print(f"素材：{'长句' if kind == 'long' else '唤醒词'}（{text}）")
            print(f"  {material_hint(kind)}")
            print(f"  两个发音人各念 {args.takes} 遍。**第二个人请换个人来念** ——"
                  f"自己捏着嗓子装另一个人是测不出来的。")
            print("═" * 72)

            by_speaker = {}
            for name in names:
                print(f"\n▶ 现在轮到「{name}」。其他人先别说话。")
                input("  ⏎ 就位后回车…")
                # ★ 唤醒词那组的净语音天然只有 0.8–1.0 秒，
                #   用长句的 1.5s 下限会把每一遍都判成"太短"。
                floor = 1.5 if kind == "long" else 0.5
                by_speaker[name] = record_takes(
                    rec, embedder, name, text, args.takes, min_speech=floor)

            saved[kind] = by_speaker
            r = analyse(kind, names, by_speaker)
            if r:
                suggested[kind] = r

            fm = rec.last_stats.get("frame_ms") or []
            print(f"\n  逐帧耗时 {frame_timing_line(fm)}"
                  f"   丢帧 {rec.last_stats.get('dropped', 0)}")
    except KeyboardInterrupt:
        print("\n（手动中断）")
    finally:
        rec.close()

    # ── 收尾：两种素材的对照才是重点 ──────────────────────────
    print("\n\n" + "═" * 72)
    print("结论")
    print("═" * 72)
    for kind in kinds:
        r = suggested.get(kind)
        label = "长句（约 3s）" if kind == "long" else "唤醒词（0.8–1.0s）"
        if not r:
            print(f"  {label}：数据不足，没算出结论")
            continue
        if r["threshold"] is None:
            print(f"  {label}：✗ **分不开**（间隔 {r['sep']:+.3f}）")
        else:
            print(f"  {label}：✓ 同人最小 {r['same_min']:.3f} / "
                  f"异人最大 {r['imp_max']:.3f} / 间隔 {r['sep']:+.3f}"
                  f"  → 阈值 {r['threshold']}")

    if len(kinds) == 2:
        long_r, short_r = suggested.get("long"), suggested.get("short")
        print()
        if long_r and long_r["threshold"] is not None and (
                not short_r or short_r["threshold"] is None):
            print("  ★★ 长句分得开、**唤醒词分不开** —— 这正是本脚本要回答的那个问题：")
            print("     用户拍板的流水线是「声纹在唤醒词之前」，而真实场景每次要判的")
            print("     就是那 1 秒。这一组分不开，等于那个设计在你这套设备上不成立。")
            print("     ⇒ 不要用长句那组的阈值：它在运行时面对的是唤醒词，会偏松。")
        elif short_r and short_r["threshold"] is not None:
            print("  ★ 唤醒词那组分得开 —— 「声纹放在唤醒词之前」在这套设备上成立。")
            print("    写进 config/default.yaml 时**用短素材那一组的值**，"
                  "不是长句那组。")

    if args.save:
        np.savez(args.save, **{
            f"{kind}__{name}__{i}": v
            for kind, by in saved.items()
            for name, takes in by.items()
            for i, (v, _info) in enumerate(takes)})
        print(f"\n  向量已存到 {args.save}（生物特征，自己保管）")

    print("\n" + "─" * 72)
    print("下一步：把上面那个**短素材**的阈值写进 config/default.yaml 的")
    print("        hearing.voice_match_threshold，然后跑 /voice enroll 正式录入。")
    print("        ★ 这个脚本不改配置 —— 标定和采纳是两件事。")
    print("─" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
