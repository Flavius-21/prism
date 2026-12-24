"""声纹：门禁判定 + 硬约束 + 存储分层

三节各验一件事，而且**它们的"要不要真模型"是不同的**：

1. **`decide()` 的门禁** —— 不需要模型、不需要麦克风、不需要库。
   它是个纯函数，所以能穷举。声纹判错的代价不对称（误接受 = 外人唤醒 agent），
   每一条分支都值一条断言。
2. **静态结构** —— 靠 AST 与 introspect，验的是"有没有一条绕过约束的路"。
   本项目已经在"字符串匹配对运行行为结构性失明"上栽过一次，
   所以这里验的是**接口形状**，不是注释里写了什么。
3. **★ 只喂净语音** —— 这一节**要真模型 + 真音频**，是本文件里唯一
   能抓住风险 3b 的东西。它验的是：

       喂带静音的整段 → 异人余弦虚高 → 闸门静默放行陌生人

   实测过的原始数字（2026-09-13，WeSpeaker resnet34，两个真实发音人）：
   整段（28% 语音）异人 0.878 / 净语音异人 0.319。
   **本节用两个 SAPI 合成音重新测一遍这个方向性** —— 合成音比真人干净，
   所以它给出的是**下界**，不是标定值。真人余量归 `diag_voiceprint.py`。

运行：
    venv/Scripts/python.exe scripts/test_voiceprint.py
"""

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _console  # noqa: F401  (Windows 控制台 UTF-8)

import numpy as np  # noqa: E402

from src.audio.segmenter import SAMPLE_RATE, Segment  # noqa: E402
from src.audio.voiceprint import (  # noqa: E402
    SpeakerEmbedder,
    cosine,
    decide,
    mean_vector,
    pairwise_consistency,
    resolve_model_path,
    speech_quality,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def section(title):
    print(f"\n{'─' * 56}\n{title}\n{'─' * 56}")


def skip(name, why):
    print(f"  ⊘ {name} —— 跳过：{why}")


def note(msg):
    print(f"    {msg}")


# ── 1. decide()：门禁 ───────────────────────────────────────────

def _result(pairs, total=None, mismatched=()):
    """造一个 `best_voice_match()` 形状的返回值"""
    matches = [{"name": n, "score": s} for n, s in pairs]
    return {
        "matches": matches,
        "mismatched": list(mismatched),
        "compared": len(matches),
        "total": len(matches) if total is None else total,
    }


def test_decide_gate():
    section("1. 门禁判定（只有 match 才算「是你」）")

    # 阈值显式传，不取配置 —— 否则改 default.yaml 会让这些断言换含义
    K = dict(match_threshold=0.55, fuzzy_threshold=0.40, margin=0.08)

    cases = [
        # (名字, 结果, 期望 status, 说明)
        ("很像你", _result([("我", 0.78), ("同事", 0.31)]), "match",
         "0.78 过阈值，且比 top2 高 0.47"),
        ("低于模糊带", _result([("我", 0.22), ("同事", 0.20)]), "unknown", ""),
        ("模糊带里", _result([("我", 0.47), ("同事", 0.10)]), "fuzzy",
         "0.40~0.55 之间：按陌生人处理但留候选"),
        ("恰好等于阈值", _result([("我", 0.55), ("同事", 0.10)]), "match",
         "边界含等号，宁可接受"),
        ("恰好等于模糊下沿", _result([("我", 0.40), ("同事", 0.10)]), "fuzzy", ""),
        ("过了阈值但分不清", _result([("我", 0.70), ("双胞胎", 0.66)]), "ambiguous",
         "差 0.04 < margin 0.08 —— 认错比不认更糟"),
        # ★ 边界落在**拒绝**那一侧，这是有意的（见 decide 的文档）：
        #   0.70 - 0.62 在浮点里是 0.07999999999999996，
        #   于是这一格判 ambiguous。误接受是危险的那一侧，
        #   边界不该由浮点噪声决定该不该放行。
        ("过了阈值但差距只是恰好等于 margin", _result([("我", 0.70), ("双胞胎", 0.62)]),
         "ambiguous", "0.08 的边界倒向拒绝 —— 那一侧更安全"),
        ("过了阈值且差距明显够", _result([("我", 0.70), ("双胞胎", 0.60)]), "match",
         "差 0.10 > margin 0.08"),
        ("库里一个人都没有", _result([]), "no_enrollment", "total=0"),
        ("库里有人但都没声纹",
         {"matches": [], "mismatched": [], "compared": 0, "total": 0},
         "no_enrollment", ""),
        ("声纹是别的模型录的",
         {"matches": [], "mismatched": ["我"], "compared": 0, "total": 1},
         "stale_model", "**这不是「不像」，是「没法比」** —— 要重新录入"),
        ("只有一个人，没有 top2",
         _result([("我", 0.80)]), "match", "没有第二名就没有 margin 问题"),
    ]

    for name, res, want, why in cases:
        got = decide(res, **K)
        check(f"{name} → {want}", got["status"] == want,
              f"实际 {got['status']}；{got.get('reason', '')}")
        if want not in ("match",):
            # ★ 这条是**门禁的本体**：不是 match 就必须落在这几个里，
            #   绝不能悄悄变成可通过的状态
            check(f"  └ 且不是 match（闸门必须往拒绝那一侧倒）",
                  got["status"] in ("ambiguous", "fuzzy", "unknown",
                                    "no_enrollment", "stale_model"))

    # reason 必须是人能读懂的一句话 —— `/voice test` 要打给用户看
    r = decide(_result([("我", 0.47), ("同事", 0.10)]), **K)
    check("reason 里有名字和分数（用户要能据此判断）",
          "我" in r["reason"] and "0.47" in r["reason"], f"实际：{r['reason']}")

    # 全称：**只要不是 match，就一定不会被当成你**
    # 扫一遍分数空间，确认没有一条缝能漏过去
    leaks = []
    for top in np.arange(0.0, 1.001, 0.01):
        for gap in (None, 0.0, 0.05, 0.1, 0.5):
            pairs = [("我", float(top))]
            if gap is not None:
                pairs.append(("别人", float(top - gap)))
            got = decide(_result(pairs), **K)
            if got["status"] == "match" and (top < 0.55 or
                                             (gap is not None and gap < 0.08)):
                leaks.append((round(float(top), 2), gap, got["status"]))
    check("扫过整个分数空间：没有一条缝能绕开阈值或 margin", not leaks,
          f"漏了 {leaks[:5]}")


# ── 2. 向量工具 ─────────────────────────────────────────────────

def test_vector_helpers():
    section("2. 向量工具（余弦 / 一致性 / 平均 / 质量分）")

    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0])
    check("正交向量余弦 = 0", abs(cosine(a, b)) < 1e-9)
    check("同向向量余弦 = 1", abs(cosine(a, a * 7.0) - 1.0) < 1e-9,
          "未归一化的输入也要对（录入质量要靠它算）")
    check("反向向量余弦 = -1", abs(cosine(a, -a) + 1.0) < 1e-9)

    try:
        cosine(a, np.zeros(3))
        check("零向量会报错而不是给个 NaN", False, "它没报错 —— NaN 会静默污染比较")
    except ValueError:
        check("零向量会报错而不是给个 NaN", True)

    # 三遍一致性取**最小值**，不取平均
    v = [np.array([1.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    c = pairwise_consistency(v)
    check("三遍一致性取最小值（不取平均）", abs(c - 0.0) < 1e-9,
          f"实际 {c} —— 三遍里有一遍录砸了，平均会把它稀释掉")
    check("只有一遍时一致性为 None（不是 1.0）",
          pairwise_consistency([v[0]]) is None,
          "返回 1.0 会假装「单遍就是稳定的」，那是假的")

    m = mean_vector(v[:2])
    check("多遍平均后再 L2 归一化",
          abs(float(np.linalg.norm(m)) - 1.0) < 1e-6, f"模长 {np.linalg.norm(m)}")


def test_speech_quality():
    section("3. 录入质量分（给人看的，不是准确率）")

    def seg(speech_sec, total_sec):
        n_speech = int(speech_sec * SAMPLE_RATE)
        n_total = int(total_sec * SAMPLE_RATE)
        return Segment(pcm=np.zeros(n_total, dtype=np.int16),
                       speech_spans=[(0, n_speech)],
                       n_speech_samples=n_speech)

    good = speech_quality(seg(3.0, 3.2))
    short = speech_quality(seg(0.8, 1.0))
    noisy = speech_quality(seg(3.0, 9.0))
    check("3 秒净语音、占比高 → 接近满分", good > 0.9, f"实际 {good}")
    check("净语音太短 → 明显更低", short < good, f"{short} vs {good}")
    check("净语音够长但占比低 → 也低", noisy < good, f"{noisy} vs {good}")
    note("★ 占比那一半是必须的：静音正是把所有人拉向同一个点的东西，"
         "所以「这段素材里静音多不多」必须进质量分")


# ── 4. 静态结构 ─────────────────────────────────────────────────

def test_no_bypass_entry():
    section("4. 静态：没有一条绕过「只喂净语音」的路")

    import inspect

    from src.audio import voiceprint as vp

    # 公开方法里不许有直接收 PCM 的 —— 唯一的入口必须是 embed_segment
    public = {n for n, _ in inspect.getmembers(SpeakerEmbedder, callable)
              if not n.startswith("_")}
    pcm_takers = sorted(n for n in public
                        if any(k in n.lower() for k in ("pcm", "audio", "wave")))
    check("SpeakerEmbedder 的公开方法里没有直接收 PCM 的", not pcm_takers,
          f"这几个是公开的：{pcm_takers} —— 有了它们，调用方就能把整段喂进来，"
          f"而那条路正是风险 3b")
    check("唯一的公开入口叫 embed_segment", "embed_segment" in public,
          f"公开方法：{sorted(public)}")
    note(f"公开方法：{sorted(public)}")

    # 顶层不 import onnxruntime —— 与 segmenter.py 同一条要求：
    # src/audio/ 下的模块要能被没有重库的环境 import
    tree = ast.parse((PROJECT_ROOT / "src" / "audio" / "voiceprint.py")
                     .read_text(encoding="utf-8"))
    tops = set()
    for node in tree.body:                       # 只看顶层，函数内的懒加载不算
        if isinstance(node, ast.Import):
            tops.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            tops.add((node.module or "").split(".")[0])
    check("voiceprint.py 顶层不 import onnxruntime",
          "onnxruntime" not in tops, f"顶层 import：{sorted(tops)}")
    check("voiceprint.py 顶层不 import fbank（它也要 onnx 那条链）",
          "fbank" not in tops, "fbank 是 numpy-only，但它只该在算向量时进来")

    # 模型未选型时必须拒绝，不能静默降级
    emb = SpeakerEmbedder(model_path=Path("D:/不存在的模型.onnx"))
    try:
        emb.ensure_loaded()
        check("模型路径不存在时拒绝加载", False,
              "它居然没报错 —— 降级成「谁都能唤醒」正是最危险的那一支")
    except RuntimeError as e:
        check("模型路径不存在时拒绝加载", True)
        check("  └ 报错说清了这是有意的（不是缺文件的意外）",
              "拒绝" in str(e) or "未选型" in str(e))
    except Exception as e:                       # noqa: BLE001
        check("模型路径不存在时拒绝加载", False,
              f"抛的是 {type(e).__name__} 而不是 RuntimeError：{e}")


def test_store_layering():
    section("5. 存储：声纹列与人脸列互不污染")

    from src.memory.store import MemoryStore
    from src.paths import TMP_DIR

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    db = TMP_DIR / "pma_vp_layering.db"
    if db.exists():
        db.unlink()

    store = MemoryStore(db)
    try:
        rng = np.random.default_rng(0)
        face = rng.normal(size=512).astype(np.float32)
        voice = rng.normal(size=256).astype(np.float32)

        store.set_face_embedding("甲", face, "buffalo_s")
        p = store.get_person("甲")
        check("只录了脸：has_face=True 且 has_voice=False",
              p["has_face"] and not p["has_voice"],
              f"has_face={p['has_face']} has_voice={p['has_voice']}")

        store.set_voice_embedding("甲", voice, "wespeaker", consistency=0.77)
        p = store.get_person("甲")
        check("再录声纹：两个标志都为 True", p["has_face"] and p["has_voice"])
        check("人脸那三列**原封不动**", store.get_face_embeddings()["names"] == ["甲"],
              "录声纹把人脸挤掉了 —— 这正是「复用那三列」会造成的污染")
        check("声纹模型名与一致性都存下来了",
              p["voice_model"] == "wespeaker" and abs(p["voice_consistency"] - 0.77) < 1e-6,
              f"voice_model={p['voice_model']} consistency={p['voice_consistency']}")

        # ★ 两条比对路径必须各看各的列。若谁复用错了列，这里会红
        f = store.best_match(face, model="buffalo_s")
        v = store.best_voice_match(voice, model="wespeaker")
        check("人脸比对只看到人脸向量", f["compared"] == 1 and f["matches"][0]["name"] == "甲")
        check("声纹比对只看到声纹向量", v["compared"] == 1 and v["matches"][0]["name"] == "甲")
        check("同一条记录上两个分数都是 1.0（都和自己比）",
              abs(f["matches"][0]["score"] - 1.0) < 1e-5
              and abs(v["matches"][0]["score"] - 1.0) < 1e-5)

        # 维度不同时必须被挡住，不能算出一个无意义的相似度
        bad = store.best_voice_match(face, model="wespeaker")
        check("拿 512 维的人脸向量去和 256 维声纹比 → 被挡在 mismatched",
              bad["compared"] == 0 and bad["mismatched"] == ["甲"],
              f"它给出了分数：{bad['matches']}")

        store.clear_voice_embedding("甲")
        p = store.get_person("甲")
        check("清声纹不动人脸", p["has_face"] and not p["has_voice"])
        check("清声纹后一致性也清了", p["voice_consistency"] is None)
    finally:
        store = None
        try:
            db.unlink()
        except OSError:
            pass          # Windows 上 sqlite 句柄可能还没释放，不影响结论


# ── 6. ★ 硬约束：只喂净语音 ─────────────────────────────────────

def _pcm_with_silence(pcm, pre_ms=300, post_ms=700):
    """给一段语音套上切段器会给的那种前置与拖尾静音"""
    pre = np.zeros(int(pre_ms * SAMPLE_RATE / 1000), dtype=np.int16)
    post = np.zeros(int(post_ms * SAMPLE_RATE / 1000), dtype=np.int16)
    return np.concatenate([pre, pcm, post]), len(pre)


def _pad_to(pcm, total_seconds):
    """把一段语音居中放进一个 `total_seconds` 长的静音段里

    用来**扫描语音占比**：静音越多，风险 3b 应该越严重。
    """
    total = int(total_seconds * SAMPLE_RATE)
    if total <= len(pcm):
        return pcm, 0
    pre = (total - len(pcm)) // 2
    out = np.zeros(total, dtype=np.int16)
    out[pre:pre + len(pcm)] = pcm
    return out, pre


def test_speech_only_constraint():
    section("6. ★ 只喂净语音 —— 整段会让异人相似度虚高（风险 3b）")

    if resolve_model_path() is None:
        skip("声纹硬约束", "声纹模型未就位")
        return

    from _tts import synth

    # ★ 同一个人**要录两遍不同的话**。第一版这里拿向量和它自己比，
    #   得到的"同人 1.000"是**空的** —— 那个数无论实现对不对都是 1.000，
    #   它证明不了任何事。夹具的信息量决定了断言的上限，这一条又踩了一次。
    a0, why = synth(text="今天天气不错，我准备出门走走，顺便去趟超市买点东西。",
                    voice="Microsoft Huihui Desktop", name="pma_vp_a0.wav")
    if a0 is None:
        skip("声纹硬约束", f"合成发音人 A 失败：{why}")
        return
    a1, why = synth(text="明天早上八点叫我起床，然后告诉我今天的日程安排。",
                    voice="Microsoft Huihui Desktop", name="pma_vp_a1.wav")
    # 第二个发音人故意用**另一个语言、另一个性别**的声音：这样"分得开"
    # 这件事才是可信的 —— 连他们都分不开的话，问题一定在代码不在数据
    b0, why_b = synth(text="The quick brown fox jumps over the lazy dog. "
                           "I am going to the market this afternoon.",
                      voice="Microsoft David Desktop", name="pma_vp_b.wav")
    if a1 is None or b0 is None:
        skip("声纹硬约束", f"合成失败：{why or why_b}")
        return
    note(f"发音人 A（Huihui 中文）两遍不同的话：{len(a0)/SAMPLE_RATE:.2f}s / "
         f"{len(a1)/SAMPLE_RATE:.2f}s")
    note(f"发音人 B（David 英文）：{len(b0)/SAMPLE_RATE:.2f}s")

    emb = SpeakerEmbedder()

    def _seg(pcm, total_seconds=None):
        """造一个和切段器产出的东西同形状的 Segment"""
        full, pre = (_pcm_with_silence(pcm) if total_seconds is None
                     else _pad_to(pcm, total_seconds))
        return Segment(pcm=full, speech_spans=[(pre, pre + len(pcm))],
                       start_sample=0, n_speech_samples=len(pcm),
                       reason="silence")

    # 先把三条净语音向量取出来（这一份**与静音完全无关**，下面要验这件事）
    v_a0 = emb.embed_segment(_seg(a0))
    v_a1 = emb.embed_segment(_seg(a1))
    v_b0 = emb.embed_segment(_seg(b0))
    if not (v_a0["ok"] and v_a1["ok"] and v_b0["ok"]):
        skip("声纹硬约束", "净语音不足")
        return

    same = cosine(v_a0["vector"], v_a1["vector"])          # 同人：A 的两遍
    diff = cosine(v_a0["vector"], v_b0["vector"])          # 异人
    note(f"净语音路径：同人（A 两遍）{same:.3f}  |  异人（A vs B）{diff:.3f}  "
         f"|  间隔 {same - diff:.3f}")
    check("★ 净语音下，同人比异人明显更像", same - diff > 0.15,
          f"同人 {same:.3f} / 异人 {diff:.3f} —— 分不开的话下面几条也没意义")
    check("★ 净语音下异人余弦低于模糊带下沿 0.40（闸门挡得住）", diff < 0.40,
          f"异人 {diff:.3f}")

    # ── 扫描语音占比：静音越多，整段路径应该越糟 ──
    note("")
    note("  语音占比   整段-异人   整段-同人   净语音-异人（应与占比无关）")
    rows = []
    for secs in (7.0, 11.0, 20.0, 40.0):
        sa, sb = _seg(a0, secs), _seg(b0, secs)
        wa, wb = emb._embed_pcm16(sa.pcm), emb._embed_pcm16(sb.pcm)
        w_a1 = emb._embed_pcm16(_seg(a1, secs).pcm)
        d_w = cosine(wa, wb)
        s_w = cosine(wa, w_a1)
        # 净语音路径：换多长的段，取出来的净语音都是同一段
        d_s = cosine(emb.embed_segment(sa)["vector"], emb.embed_segment(sb)["vector"])
        rows.append((sa.speech_ratio, d_w, s_w, d_s))
        note(f"  {sa.speech_ratio * 100:6.0f}%   {d_w:9.3f}   {s_w:9.3f}   {d_s:11.3f}")

    worst = max(rows, key=lambda r: r[1])
    check("★ 静音占比越高，整段路径的**异人**相似度越高（风险 3b 的机理）",
          rows[-1][1] > rows[0][1],
          f"占比从 {rows[0][0]:.0%} 降到 {rows[-1][0]:.0%}，异人余弦 "
          f"{rows[0][1]:.3f} → {rows[-1][1]:.3f} —— 方向反了说明前提要重测")
    check("★ 且它能高过模糊带下沿 0.40（那时闸门就静默失守了）",
          worst[1] > 0.40,
          f"最坏的一格只有 {worst[1]:.3f}（占比 {worst[0]:.0%}）—— "
          f"没超过 0.40 说明这组合成音还没能把失效演示出来，"
          f"**不是**说这条风险不存在（原始实测用真人做到过 0.878）")
    check("★★ 净语音路径的异人余弦**不受**语音占比影响（这正是它的意义）",
          max(r[3] for r in rows) - min(r[3] for r in rows) < 0.02,
          f"它在 {min(r[3] for r in rows):.3f} ~ {max(r[3] for r in rows):.3f} 之间动了 —— "
          f"净语音取的是 speech_spans，段多长都该取出同一段样本")

    # 公开接口必须走净语音：同一个 Segment，embed_segment 的结果必须
    # **不等于**整段的结果。相等就说明它偷偷用了 self.pcm
    check("embed_segment 确实没有用整段 pcm",
          abs(cosine(v_a0["vector"], emb._embed_pcm16(_seg(a0).pcm)) - 1.0) > 1e-6,
          "它和「喂整段」给出了一模一样的向量 —— 说明 speech_spans 没被用上")

    emb.close()


def test_min_verify_gate():
    section("7. 净语音不足时不做身份判定")

    if resolve_model_path() is None:
        skip("最短净语音闸门", "声纹模型未就位")
        return

    emb = SpeakerEmbedder()
    # 0.2 秒净语音，门槛是 0.6
    short = Segment(pcm=np.zeros(int(1.2 * SAMPLE_RATE), dtype=np.int16),
                    speech_spans=[(0, int(0.2 * SAMPLE_RATE))],
                    n_speech_samples=int(0.2 * SAMPLE_RATE))
    r = emb.embed_segment(short)
    check("净语音 0.2s < 0.6s → 拒绝并说明原因",
          (not r["ok"]) and r["reason"] == "too_short",
          f"实际 ok={r['ok']} reason={r['reason']!r}")
    check("  └ 报的是**净语音**时长，不是段长",
          abs(r["speech_seconds"] - 0.2) < 0.01,
          f"报的是 {r['speech_seconds']:.3f}s，段长是 1.2s —— "
          f"按段长算的话这个段会被放行，而它只有 0.2 秒是人声")

    # 阈值可覆盖（录入用得上）
    r2 = emb.embed_segment(short, min_seconds=0.1)
    check("门槛可以覆盖（录入流程要按 enroll 的参数走）", r2["ok"])
    emb.close()


def test_calibration_math():
    """标定脚本里那段**算术**，拿合成向量单独跑

    ★ 为什么必须单独测：`diag_voiceprint.py` 要真人念 20 遍才有输出，
      所以它里面的算术**在真跑之前一次都没被执行过**。而它错起来是静默的 ——
      给一个偏松的阈值，表现是"识别率有点低"，没人会怀疑到标定脚本头上。
      这一节把那段算术从"要真人配合"里拆出来，用**已知答案的合成向量**验证。

    ★ 最要紧的一条是**留一不泄露**：如果 `own_mean` 把自己的那一遍也算进去，
      同人分数会虚高（下面这组能虚高到 0.92），阈值就被推松 —— 而那是
      标定脚本**自己造出来的假象**，运行时的库里根本没有"这一遍"。
      （同一个坑在 test_voiceprint 第 6 节踩过一次：拿向量和它自己比。）
    """
    section("8. 标定脚本的算术（合成向量，不需要真人也不需要麦克风）")

    import contextlib
    import io

    import _tts
    import diag_voiceprint as dv

    def unit(angle):
        v = np.zeros(4, dtype=np.float32)
        v[0], v[1] = np.cos(angle), np.sin(angle)
        return v

    def takes(angles):
        # analyse 要的是 [(vector, 说明), ...]
        return [(unit(a), "合成") for a in angles]

    def run(names, by_speaker):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r = dv.analyse("long", names, by_speaker)
        return r, buf.getvalue()

    # 两遍之间的夹角，使得 cosine = 0.70（cos(2t) = 0.7 → t ≈ 0.3977）
    t = float(np.arccos(0.70)) / 2.0
    names = ("甲", "乙")

    # ── 8.1 留一不泄露 ──────────────────────────────────────
    sep_group = {
        "甲": takes([-t, +t]),                    # 同人 cosine 恰好 0.70
        "乙": takes([np.pi / 2 - t, np.pi / 2 + t]),
    }
    r, _ = run(names, sep_group)
    # 泄露的话 own_mean 含自己，(v ± t) 与均值的夹角只有 t/… 实测 0.922
    leak_value = float(np.cos(t))
    check("★ 留一法：同人分数是真实的 0.70，不是泄露后的 0.92",
          abs(r["same_min"] - 0.70) < 0.005,
          f"实际 {r['same_min']:.3f}；把查询自己算进 own_mean 会得到 "
          f"{leak_value:.3f} —— 那会把阈值推松，而运行时库里并没有这一遍")
    check("  └ 而且不等于 1.000（拿向量和它自己比的那个老坑）",
          r["same_min"] < 0.99, f"实际 {r['same_min']:.3f}")

    # ── 8.2 阈值落在两群之间，且往**严**的一侧偏 ────────────
    mid = r["imp_max"] + r["sep"] / 2
    check("★ 建议阈值落在 [异人最大, 同人最小] 之内",
          r["imp_max"] < r["threshold"] < r["same_min"],
          f"异人最大 {r['imp_max']:.3f} / 阈值 {r['threshold']} / "
          f"同人最小 {r['same_min']:.3f}")
    check("★★ 阈值在**中点之上**（往拒绝侧偏，不是往接受侧）",
          r["threshold"] > mid,
          f"阈值 {r['threshold']} 中点 {mid:.3f} —— 低于中点意味着更容易放行，"
          f"而「外人喊醒 agent」是危险的那一侧")
    check("  └ 且没贴到异人最大值上（那是样本极值，下一个陌生人能超过它）",
          r["threshold"] > r["imp_max"] + 0.1 * r["sep"],
          f"阈值 {r['threshold']} vs 异人最大 {r['imp_max']:.3f}")
    check("margin 是正的，且小于间隙（否则运行时每一句都判分不清）",
          r["margin"] is not None and 0 < r["margin"] < r["sep"],
          f"margin {r['margin']} 间隙 {r['sep']:.3f}")

    # ── 8.3 叠在一起时必须**拒绝给建议值** ──────────────────
    overlap = {
        "甲": takes([-0.6, +0.6]),
        "乙": takes([-0.4, +0.4]),
    }
    r2, text2 = run(names, overlap)
    check("★★ 两群叠在一起时不给建议阈值", r2["threshold"] is None,
          f"它给了 {r2['threshold']} —— 而两群重叠时任何阈值都是在替用户"
          f"二选一，那个选择不该由脚本悄悄做掉")
    check("  └ 并且明确说了「分不开」和下一步该试什么",
          "分不开" in text2 or "叠在一起" in text2,
          "没告诉用户怎么办的话，他只会换个脚本再跑一遍")

    # ── 8.4 数据不足时不崩，且如实说不足 ────────────────────
    r3, _ = run(names, {"甲": takes([-t, +t]), "乙": takes([0.0])})
    check("有一人只有 1 遍 → 返回 None（不崩、也不假装算出来了）",
          r3 is None, f"实际返回了 {r3}")

    # ── 8.5 素材文本跟着配置走，不写死 ──────────────────────
    from src.config import get_config

    words = (get_config("hearing") or {}).get("wake_words") or []
    if words:
        check("短素材取的是配置里的唤醒词（不写死「你好机器」）",
              dv.material_text("short") == words[0],
              f"脚本给 {dv.material_text('short')!r}，配置是 {words[0]!r} —— "
              f"用户 /voice wake 改了词之后，标定脚本必须跟着走")
    check("长素材就是 TTS 夹具那句话（同一句，方便对照）",
          dv.material_text("long") == _tts.DEFAULT_TEXT)


def test_enroll_gates():
    """录入的三道闸门 —— 拿假租约 + 假 embedder 跑，不需要麦克风也不需要模型

    ★ 这一节守的是一个**安全属性**：录砸的声纹**绝不能入库**。
      入库的后果不是报错，是这个人以后每次唤醒都被安静地拒掉 ——
      而"安静"是关键词：没有任何东西会告诉你原因。

    做法是把 `enroll_mod.capture_segment` 换成脚本化的假函数，
    直接喂"这一段净语音 X 秒、占比 Y%"的 `Segment`。
    **不模拟逐帧流** —— 那条链（麦克风 → silero → 切段器）已经由
    `test_hearing_events.py` 的 64 条断言管了，在这里再铺一遍只会让
    这一节测的东西变模糊。
    """
    section("9. 录入闸门（假租约 + 假 embedder）")

    import contextlib
    import io

    import src.audio.enroll as enroll_mod

    def seg(speech_sec, total_sec=3.0):
        """造一个"净语音 speech_sec 秒、总长 total_sec 秒"的段"""
        ns = int(speech_sec * SAMPLE_RATE)
        return Segment(pcm=np.zeros(int(total_sec * SAMPLE_RATE), dtype=np.int16),
                       speech_spans=[(0, ns)], n_speech_samples=ns)

    def unit(angle):
        v = np.zeros(3, dtype=np.float32)
        v[0], v[1] = np.cos(angle), np.sin(angle)
        return v

    class FakeEmbedder:
        """按脚本依次吐向量；并**照着真 embedder 的样子**做净语音闸门 ——
        不照做的话，"净语音太短"那条路径在这里根本走不到。"""

        model_name = "fake-voiceprint.onnx"

        def __init__(self, angles):
            self._v = [unit(a) for a in angles]
            self._i = 0

        def embed_segment(self, segment, min_seconds=None):
            need = 0.6 if min_seconds is None else float(min_seconds)
            secs = segment.speech_seconds
            if secs < need:
                return {"ok": False, "reason": "too_short", "vector": None,
                        "speech_seconds": secs, "min_seconds": need}
            v = self._v[self._i % len(self._v)]
            self._i += 1
            return {"ok": True, "reason": "", "vector": v,
                    "speech_seconds": secs, "min_seconds": need}

    class Scripted:
        """把 capture_segment 换掉：按脚本依次返回段，脚本用完返回 None"""

        def __init__(self, segments):
            self._s = list(segments)
            self.calls = 0

        def __call__(self, lease, vad, segmenter, **kw):
            self.calls += 1
            return self._s.pop(0) if self._s else None

    from src.memory.store import store as real_store
    written = []
    original = real_store.set_voice_embedding
    real_store.set_voice_embedding = lambda *a, **k: written.append((a, k))
    saved_capture = enroll_mod.capture_segment

    def run(segments, angles, **kw):
        enroll_mod.capture_segment = Scripted(segments)
        logs, prompts = [], []
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                r = enroll_mod.enroll(None, "测试对象",
                                      embedder=FakeEmbedder(angles),
                                      log=logs.append, prompt=prompts.append,
                                      takes=3, **kw)
        finally:
            enroll_mod.capture_segment = saved_capture
        return r, logs, prompts

    try:
        # ── 9.1 三遍一致 → 入库，且一致性是**两两最小值** ──────
        # 夹角取 +0.3 / 0 / −0.2 —— **故意不对称**：对称的话平均向量会正好
        # 落在中间那一遍上，于是"存的是平均"和"存的是第 2 遍"分不出来
        # （夹具的信息量决定断言的上限，这个坑踩过一次）。
        angles = [0.3, 0.0, -0.2]
        r, logs, prompts = run([seg(1.5)] * 3, angles,
                               min_seconds=1.0, min_ratio=0.0)
        check("三遍一致 → 入库", r["ok"] and len(written) == 1, f"实际 {r['ok']}，"
              f"写入 {len(written)} 次{'：' + r['reason'] if not r['ok'] else ''}")
        pairs = [np.cos(0.3), np.cos(0.5), np.cos(0.2)]
        check("  └ 存下去的一致性 = **两两余弦的最小值**（不是平均）",
              abs(r["consistency"] - float(np.cos(0.5))) < 0.01,
              f"实际 {r['consistency']:.3f}，期望最小 {np.cos(0.5):.3f}；"
              f"取平均会稀释成 {np.mean(pairs):.3f} —— 而它的唯一作用是"
              f"触发重录，那就该由最差的那一遍决定")
        if written:
            stored = np.asarray(written[0][0][1], dtype=np.float64)
            expect = mean_vector([unit(a) for a in angles])
            check("  └ 存的是**平均向量**，不是其中任何一遍",
                  cosine(stored, expect) > 0.9999
                  and max(cosine(stored, unit(a)) for a in angles) < 0.9999,
                  f"与平均向量 cos={cosine(stored, expect):.6f}，"
                  f"与各遍最大 cos={max(cosine(stored, unit(a)) for a in angles):.6f}"
                  f"（后者接近 1 就说明存的是某一遍而不是平均）")
        check("  └ 存库时带上了模型名（换模型后要靠它认出'这是旧的'）",
              written and written[0][1].get("model") == "fake-voiceprint.onnx",
              f"实际 kwargs：{written[0][1] if written else None}")
        check("log 里每一遍都有一行（用户在录的时候不能只看见光标闪）",
              sum("第 " in l and "遍" in l for l in logs) == 3,
              f"实际 {len(logs)} 行：{logs[:4]}")
        check("prompt 被调用了 3 次（每遍前都要等用户就位）",
              len(prompts) == 3, f"实际 {len(prompts)} 次")

        # ── 9.2 ★★ 录砸的声纹不能入库 ────────────────────────
        written.clear()
        # 夹角 0 / +0.5 / −0.5：滚动闸门过得去（cos0.5=0.878、对均值 cos0.75=0.732），
        # 但**两两最小** cos(1.0)=0.540 < 0.6 —— 正是最终那道闸门存在的理由
        r2, logs2, _ = run([seg(1.5)] * 3, [0.0, 0.5, -0.5],
                           min_seconds=1.0, min_ratio=0.0)
        check("★★ 三遍两两一致性不足 → **不入库**", (not r2["ok"]) and not written,
              f"ok={r2['ok']}，写入 {len(written)} 次")
        check("  └ 而且把真实的一致性数报出来（用户要据此判断是不是自己念岔了）",
              r2["consistency"] is not None and "0.54" in r2["reason"],
              f"实际 {r2['consistency']}，reason：{r2['reason']}")
        check("  └ 且明说「没有入库」（不说的话用户以为录上了）",
              "没有入库" in r2["reason"], r2["reason"])

        # ── 9.3 滚动闸门：第 2 遍就明显不像 ──────────────────
        written.clear()
        r3, logs3, _ = run([seg(1.5)] * 4, [0.0, 1.2, 1.2, 1.2],
                           min_seconds=1.0, min_ratio=0.0)
        check("★ 中途换了个人（第 2 遍和前面只有 0.36 像）→ 拒掉并重试",
              (not r3["ok"]) and not written, f"ok={r3['ok']}")
        # ★ 这条走 `reason` 而不是 `log` 是有意的：整组作废是**结论**，
        #   由调用方（main.py）在录完之后打印一次。走 log 的话它会夹在
        #   一堆逐遍输出中间，用户反而看不见。
        check("  └ 重试是有上限的（不会无限让用户重念）",
              "作废" in r3["reason"] and "第 2 遍" in r3["reason"],
              f"实际 reason：{r3['reason']!r}")

        # ── 9.4 净语音不足 ──────────────────────────────────
        written.clear()
        r4, logs4, _ = run([seg(1.0)] * 4, [0.0, 0.0, 0.0, 0.0],
                           min_seconds=2.0, min_ratio=0.0)
        check("净语音 1.0s < 2.0s → 拒掉，不入库",
              (not r4["ok"]) and not written, f"ok={r4['ok']}")
        check("  └ 报的是净语音时长（用户才知道该念长一点）",
              any("净语音" in l for l in logs4), logs4[:3])

        # ── 9.5 语音占比过低 ────────────────────────────────
        written.clear()
        r5, logs5, _ = run([seg(1.2, total_sec=3.0)] * 4, [0.0] * 4,
                           min_seconds=1.0, min_ratio=0.6)
        check("★ 语音占比 40% < 60% → 拒掉（静音占比高正是风险 3b 的成因）",
              (not r5["ok"]) and not written, f"ok={r5['ok']}")
        check("  └ 并且告诉用户是「静音太多」而不是别的原因",
              any("静音" in l for l in logs5), logs5[:3])

        # ── 9.6 录入用的是长句，不是唤醒词 ──────────────────
        from src.config import get_config

        words = (get_config("hearing") or {}).get("wake_words") or []
        check("录入念的是长句，不是唤醒词",
              bool(words) and enroll_mod.ENROLL_SENTENCE != words[0],
              f"录入句 {enroll_mod.ENROLL_SENTENCE!r} —— 唤醒词只有 0.8~1.0 秒，"
              f"拿它录入等于把最差的素材存进库")
    finally:
        real_store.set_voice_embedding = original
        enroll_mod.capture_segment = saved_capture


def test_capture_location():
    """静态：录一段这件事只能有一份实现，而且它不能拥有设备"""
    section("10. 位置与分层（静态检查）")

    import src.audio.capture as cap
    import src.audio.enroll as enroll_mod

    def top_level_imports(mod_path):
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        names = set()
        for node in tree.body:                     # 只看顶层，不看函数内
            if isinstance(node, ast.Import):
                names.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                names.add((node.module or "").split(".")[0])
        return names

    HEAVY = {"onnxruntime", "pyaudio", "faster_whisper", "ctranslate2"}
    for name, mod_path in (("capture.py", PROJECT_ROOT / "src/audio/capture.py"),
                           ("enroll.py", PROJECT_ROOT / "src/audio/enroll.py")):
        hit = top_level_imports(mod_path) & HEAVY
        check(f"{name} 顶层不 import 重库", not hit, f"实际 import 了 {hit}")

    # ★ 「录一段」只能有一份实现 —— 与「全项目只有 microphone.py 开设备」同源。
    #   两份实现必然是其中一份忘了 reset，而症状是"第二遍开始分数虚高"。
    #
    # ★ 用 AST 数**函数定义**，不用子串数。这条断言要的是"没有第二份实现"，
    #   而**提及不等于实现** —— 子串口径会被注释和文档字符串命中，实测栽过：
    #   `capture.py` 的模块文档里引用了一次 `def capture_segment(`，
    #   子串口径当场数成 2，报了一个并不存在的重复实现。
    #   （同一个坑本项目在别处也踩过：检查 TTS 落盘的子串匹配
    #     "匹配到了我自己注释里的那句话"。）
    #   换成 AST 之后口径更严：注释不算，真定义照抓。
    n_def = 0
    for path in (PROJECT_ROOT / "src").rglob("*.py"):
        n_def += sum(
            1 for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, ast.FunctionDef) and node.name == "capture_segment")
    check("全 src/ 只有一份 capture_segment 的定义", n_def == 1,
          f"找到了 {n_def} 份 —— 两份实现里必然有一份忘了 reset")

    # capture_segment 只收租约，不自己开设备
    src = (PROJECT_ROOT / "src/audio/capture.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    calls = {n.func.attr for n in ast.walk(tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    check("capture.py 不调 start()/stop()（设备生命周期归 microphone 的租约）",
          not ({"start", "stop"} & calls), f"实际调了 {calls & {'start', 'stop'}}")

    # 诊断脚本不许再写第二条采集循环
    mic_txt = (PROJECT_ROOT / "scripts/_mic.py").read_text(encoding="utf-8")
    check("scripts/_mic.py 复用 capture_segment，不另写一条采集循环",
          "capture_segment" in mic_txt and "vad.probability" not in mic_txt,
          "它自己又写了一遍逐帧循环 —— 那份必然会和 src 里的漂移")

    # 公开入口的**完整**清单（不是"至少这些存在"）——
    # 只检查"存在"的话，新加的入口永远不会被这条断言看见，
    # 而它存在的意义正是"这个模块的对外面是这几条，别的都是内部实现"。
    #   ★ 这份名单**随功能长**：录入音频那条路进来时加了
    #     `enroll_from_audio`，独立录入程序的"先转写、让用户挑段"进来时
    #     加了 `preview_audio` / `preview_for_ui` / `enroll_from_picked`
    #     （那三个是**一件事的三步**：摆出来 → 摘掉向量给浏览器看 →
    #     按用户点选入库；拆开是因为中间隔着"用户点"这个人工步骤）。
    #     加一个入口时这里必须跟着改 —— 那正是这条断言想要的：
    #     对外面变宽必须是有意识的一次决定。
    #   ★ 2026-09-14 一次加了两个，都是"网页上看不见要念什么"那件事的产物：
    #     - `web_prompt`：`enroll()` 的 `prompt` 缺省即静默（不提示、不等），
    #       而 CLI 那边接的是 `input()`、天然在等。网页没有这一步，于是
    #       录音在提示出现的同一瞬间就开始，用户丢掉前半句 —— 而
    #       「净语音 ≥ 1.5 秒」那条闸门会把它判成失败。
    #       它返回一个"打印 + 睡 2 秒"的回调，两个网页调用点各传一次。
    #     - `summarize`：两个网页原本各自拼收尾那句话，于是同一件事有了
    #       两份文案（而且两份都写死"3 遍"、都对可能为 None 的
    #       consistency 做 :.2f）。抽成一条由两个调用点共用。
    #     两条都是**为了不再多一份**才加宽对外面的 —— 正是这条断言要的那种理由。
    want = {"enroll", "enroll_from_audio", "enroll_from_picked", "preview_audio",
            "preview_for_ui", "summarize", "web_prompt", "verify", "plan",
            "TakeRecorder"}
    have = {n for n, v in vars(enroll_mod).items()
            if not n.startswith("_") and callable(v)
            and getattr(v, "__module__", "") == enroll_mod.__name__}
    check("enroll.py 的公开入口恰好是这几条（多一条都要在这里说得出理由）",
          have == want, f"实际 {sorted(have)}")
    check("  └ plan() 报的遍数与配置一致（CLI 要拿它先说「3 遍」）",
          enroll_mod.plan()["takes"] == enroll_mod._cfg()["enroll_takes"])


def main():
    for fn in (test_decide_gate, test_vector_helpers, test_speech_quality,
               test_no_bypass_entry, test_store_layering,
               test_speech_only_constraint, test_min_verify_gate,
               test_calibration_math, test_enroll_gates, test_capture_location):
        fn()

    total = len(_results)
    passed = sum(_results)
    print(f"\n{'═' * 56}")
    print(f"声纹：{passed}/{total} 通过")
    if passed != total:
        print(f"★ {total - passed} 条失败")
    print(f"{'═' * 56}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
