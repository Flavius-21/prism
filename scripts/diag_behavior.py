"""行为分析 + 风险等级 真机诊断 —— 接线之后「它到底看到了什么」

自动化的那半（`scripts/test_behavior.py`）验的是**翻译规则**：给一个手造的
body 列表，线索该不该出。它验不了的是这三件事：

  1. **姿态 / 识物两个模型在这台机器上真的起得来吗**（各约 1–2 秒，且失败会粘住）
  2. **一个 tick 到底多少毫秒** —— 它落在常驻循环里，慢了会拖垮人脸那条线
  3. ★ **阈值合不合理**。`SPEED_RUSH = 1.2 身位/秒`、`CLOSE_RATIO = 1.5`
     这些数是**手定先验，不是标定出来的** —— 这份输出给的是**观测分布**
     （人挥手时到底是多少身位/秒），让你判断那个数离谱不离谱。
     **它给不出阈值。** 谁从这份输出里读出一个"最佳阈值"，谁就是在编。

用法：
    venv/Scripts/python.exe scripts/diag_behavior.py --seconds 20

跑之前建议按提示做几个动作（站着不动 / 从镜头前快步走过 / 举起手 / 弯腰），
否则观测分布里只有"站着"，而那一段本来就该什么都不触发。

★ 隐私硬约束：**一帧图都不落盘**。画面只在内存里过一遍。
★ 记忆库指向临时文件（`_sandbox`）—— 诊断写出的 `risk_elevated`
  不进用户的真实记忆。
"""

import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _console  # noqa: F401  Windows 控制台 UTF-8
import _sandbox  # noqa: E402

_sandbox.use_temp_memory("diag-behavior")   # 必须在 import store 之前

from src.modules.camera import camera  # noqa: E402
from src.modules.vision import VisionModule  # noqa: E402
from src.vision.behavior import MIN_INTERVAL, BehaviorAnalyzer, body_speed  # noqa: E402
from src.vision.bodies import BodyTracker  # noqa: E402
from src.vision.objects import ObjectDetector  # noqa: E402
from src.vision.pose import PoseEstimator  # noqa: E402
from src.vision.risk import LEVEL_ZH, RiskEngine  # noqa: E402
from src.memory.store import store  # noqa: E402

SECONDS = 20.0
#: ★ **引过来，不重写一遍**。原来是 `TICK_S = 0.5  # 与 MIN_INTERVAL 一致` ——
#: 同一个数写在两个地方，正是这个项目付过最多学费的那条（词表、阈值、收尾文案
#: 都栽过）。诊断一旦和生产的节流对不上，「真机 tick 耗时」这份数字就不代表
#: 生产路径，而那正是它唯一的用途。
TICK_S = MIN_INTERVAL


def section(title):
    print(f"\n{'─' * 66}\n{title}\n{'─' * 66}")


def percentile(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[i]


def main():
    seconds = SECONDS
    if "--seconds" in sys.argv:
        try:
            seconds = float(sys.argv[sys.argv.index("--seconds") + 1])
        except (IndexError, ValueError):
            print("--seconds 后面要跟一个秒数")
            return 2

    print("=" * 66)
    print("行为分析 + 风险等级 真机诊断")
    print("=" * 66)
    print(f"  跑 {seconds:.0f} 秒，每 {TICK_S:.1f} 秒一个 tick")
    print("  建议做的动作：站着不动 → 从镜头前快步走过 → 举起手 → 弯腰")
    print("  ★ 全程不落盘任何一帧图；诊断写出的事件进临时记忆库")
    print()

    vm = VisionModule()
    pose_est, obj_det = PoseEstimator(), ObjectDetector()
    bodies_tr = BodyTracker()
    behavior = BehaviorAnalyzer(min_interval=0.0)   # 诊断里每帧都跑，不节流
    risk = RiskEngine()

    ok, msg = camera.start()
    if not ok:
        print(f"  ✗ 摄像头起不来：{msg}")
        return 1

    section("A. 模型能不能起来")
    t0 = time.monotonic()
    try:
        pose_est.model()
        t_pose = time.monotonic() - t0
        print(f"  ✓ 姿态模型就位（{t_pose:.1f}s）")
    except Exception as e:                                   # noqa: BLE001
        print(f"  ✗ 姿态模型起不来：{type(e).__name__}: {e}")
        print("  ★ 姿态起不来就没有 motion 那一路线索，但物品/听觉/记忆那几路照常 ——")
        print("    先看 src.paths.POSE_WEIGHTS 在不在。")
    t0 = time.monotonic()
    try:
        obj_det.model()
        t_obj = time.monotonic() - t0
        print(f"  ✓ 识物模型就位（{t_obj:.1f}s，词表 {len(obj_det.model().names)} 条）")
    except Exception as e:                                   # noqa: BLE001
        print(f"  ✗ 识物模型起不来：{type(e).__name__}: {e}")
    t0 = time.monotonic()
    vm._load_model()
    print(f"  ✓ 人脸模型就位（{time.monotonic() - t0:.1f}s）")
    # ★ 表情（用户 2026-09-14 拍板接上）：**提前把它捂热**，否则第一个 tick 会把
    #   几秒的加载时间算进 `tick_ms`，量出来的成本是加载不是推理。
    t0 = time.monotonic()
    try:
        vm._emotion_classifier().session()
        print(f"  ✓ 表情模型就位（{time.monotonic() - t0:.1f}s）")
    except Exception as e:                                   # noqa: BLE001
        print(f"  ✗ 表情模型起不来：{type(e).__name__}: {e}")
        print("  ★ 起不来只是头框上少一行字，风险那条主线照常 —— 这是设计成这样的。")

    section(f"B. 连续 {seconds:.0f} 秒 —— 每个 tick 看到了什么")
    speeds, heights, kinds, groups, tick_ms = [], [], Counter(), Counter(), []
    emo_ms, emo_err = [], []
    writes, ticks = [], 0
    deadline = time.monotonic() + seconds

    while time.monotonic() < deadline:
        t0 = time.monotonic()
        seq, frame = camera.get_frame()
        if frame is None:
            print("  ⚠️ 取不到帧，等一会儿")
            time.sleep(0.5)
            continue

        faces = vm.analyze(frame)
        poses = pose_est.detect(frame)
        bs = bodies_tr.update(poses, faces)
        for b, p in zip(bs, poses):
            b["posture"], b["hands_up"] = p["posture"], p["hands_up"]
        # ★ **调生产那一份**（`VisionModule._attach_emotions`），不在这里照抄一遍 ——
        #   「同一份东西写两遍就会漂移」。这里量到的才是真机会跑的成本。
        #   计个时单独攒一份，是为了把「表情占了多少」从 tick 总耗时里分出来：
        #   站定时人脸那一路几乎不花钱，混在一起看不出表情的代价。
        t_emo = time.monotonic()
        try:
            vm._attach_emotions(bs, poses, faces, frame)
        except Exception as e:                               # noqa: BLE001
            emo_err.append(f"{type(e).__name__}: {e}")
        emo_ms.append((time.monotonic() - t_emo) * 1000)
        objs = obj_det.detect(frame)
        try:
            home = store.who_is_home()
        except Exception:                                    # noqa: BLE001
            home = None
        events = store.query_events(minutes=1, limit=200)

        out = behavior.tick(bs, objs, home, events,
                            hour=time.localtime().tm_hour)
        r = risk.update(out["clues"])
        if r["should_write"]:
            r["risk_id"] = store.log_event(
                "risk_elevated",
                detail=f"风险等级「{LEVEL_ZH[r['level']]}」：{r['describe']}",
                level="warning", extra={"level": r["level"], "score": r["score"]})
            writes.append(r)

        for b in bs:
            heights.append(float(b.get("h") or 0.0))
            s = body_speed(b)
            if s is not None:
                speeds.append(s)
        for c in out["clues"]:
            kinds[c["kind"]] += 1
        for o in objs:
            groups[o["group"]] += 1

        ticks += 1
        ms = (time.monotonic() - t0) * 1000
        tick_ms.append(ms)
        clue_txt = "、".join(f"{c['zh']}({c['detail']})" if c["detail"] else c["zh"]
                            for c in out["clues"]) or "没有线索"
        # 表情那几行：拿不到就是没有这个键（用户 2026-09-14：「信息框那里若有
        # 数据采集不到就不显示对应信息」），所以这里也不写「不可判」占位 ——
        # 打了几个就是这一 tick 头框上会多几行字。
        emo_txt = "、".join(b["emo"] for b in bs if b.get("emo"))
        print(f"  #{ticks:02d} {ms:5.0f}ms  人脸 {len(faces)}  身位 {len(bs)}  "
              f"物品 {len(objs)}  表情 [{emo_txt or '—'}]  |  "
              f"{LEVEL_ZH[r['level']]}({r['score']:.2f})  {clue_txt}")
        # ★ 2026-09-14 人工验收：一个人站在镜头前举起手，风险却说「不止一个人」。
        #   身位**只可能**等于姿态框数（`Tracker.update()` 一个检测出一个条目、
        #   丢掉的轨迹不回传），所以那必然是**同一 tick 两个姿态框**。
        #   但"为什么会有第二个框"原来这份输出答不了 —— 它只打数量不打框。
        #   于是把框原样打出来，看第二个框是被包住的小框（去重能治）、挨着的
        #   大框（得看是不是真人），还是画面别处的实体（那是把别的东西认成人，
        #   去重治不了，得另想办法）。
        if len(poses) >= 2:
            for k, p in enumerate(poses):
                bx = p["bbox"]
                print(f"        ↳ 框{k + 1} x={bx[0]:.0f} y={bx[1]:.0f} "
                      f"w={bx[2]:.0f} h={bx[3]:.0f} score={p['score']:.2f} "
                      f"手={p.get('hands_up')}")
        if r["write_reason"]:
            print(f"        不落库：{r['write_reason']}")

        rest = TICK_S - (time.monotonic() - t0)
        if rest > 0:
            time.sleep(rest)

    camera.stop()

    section("C. 这一轮看到了什么")
    print(f"  tick 数 {ticks}")
    if tick_ms:
        print(f"  单 tick 耗时：中位 {percentile(tick_ms, 0.5):.0f}ms  "
              f"最大 {max(tick_ms):.0f}ms  ★ 它落在常驻循环里，超过 200ms 要警惕")
    if emo_ms:
        # ★ 用户 2026-09-14 拍板的接口那句「信息框那里若有数据采集不到就不显示
        #   对应信息」的成本在这条线上：脸小 / 侧脸 / 背对时**不推理**，所以
        #   站一个人在那里时这一格接近 0，只有正脸够大才付这份钱。
        print(f"  ↳ 其中表情推理：中位 {percentile(emo_ms, 0.5):.0f}ms  "
              f"最大 {max(emo_ms):.0f}ms（脸小 / 侧脸 / 背对时不做，所以常态是 0）")
    if emo_err:
        print(f"  ⚠️ 表情推理出错 {len(emo_err)} 次：{emo_err[0]}")
    print(f"  线索出现次数：{dict(kinds) or '一条都没有'}")
    print(f"  识物分组：{dict(groups) or '什么都没有'}")
    if heights:
        print(f"  身体框高（px）：中位 {percentile(heights, 0.5):.0f}  "
              f"最大 {max(heights):.0f}")
    if speeds:
        print(f"  身位/秒：中位 {percentile(speeds, 0.5):.2f}  "
              f"p90 {percentile(speeds, 0.9):.2f}  最大 {max(speeds):.2f}")
        print("    ★ 走 / 跑 / 挥手各是多少，看这一段 —— 上界决定阈值松不松")
    else:
        print("  身位/秒：一个都没量到（画面里没人，或者轨迹还没连成两条）")
    print(f"  落库的 risk_elevated：{len(writes)} 条"
          + (f"（id {[w['risk_id'] for w in writes]}）" if writes else ""))

    print("\n" + "=" * 66)
    print("怎么读这份输出：")
    print("  1. A 段有 ✗ 就先去修环境，那份红叉与阈值无关")
    print("  2. B 段：等级升上去时，`describe` 说的那几条线索**你认不认** ——")
    print("     不认的那条就是判据写错了，那是翻译层的事（test_behavior.py）")
    print("  3. C 段的身位/秒分布：★ SPEED_RUSH / SPEED_ASSAULT 是**手定先验**，")
    print("     这份输出只能让你看出那个数离不离谱，**给不出阈值**")
    print("  4. ★ 一个 tick 里落库与否由冷却（300s）管，『30 秒持续高风险只写一条』")
    print("     是设计，不是漏写")
    print("  5. 这份诊断**不做人脸识别之外的任何判断** —— 屏幕上不该出现轨迹、")
    print("     骨架、箭头（那些是硬规格里禁止上屏的东西，这里只是打印数字）")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    sys.exit(main())
