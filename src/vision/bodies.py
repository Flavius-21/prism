"""身体轨迹 + 脸↔身绑定 —— 让身份**粘在身体上**，不粘在脸上

纯算法层：不碰库、不碰配置、不碰设备、不碰线程、不写事件。

## 为什么需要这一层

人脸引擎只在**看得见正脸**时才有输出。人一转过身去，脸框就没了 ——
如果身份挂在那张脸上，屏幕上的人会**当场变成陌生人**，而他其实还是同一个人。
用户要的正是「当拍到一个人的脸之后，应该是能一直追踪其身体的吧，哪怕后续背过去了」。

所以身份挂在**身体轨迹**上：脸出现时用脸认人，认出来之后把身份**绑到那条身体
轨迹上**；脸消失了，身体还在，身份就还在。

## 三条硬规格（用户 2026-09-14 拍板，各有一条断言钉着）

1. **绑上之后脸消失不解绑。** 见上。
2. **旧主体还活着时不许悄悄改绑。** 身体框里又冒出一张**别人**的脸时，
   不动那条绑定 —— 那正是「把 A 的身份挪给 B」。只记一笔冲突（`stats()` 里
   看得见），不改。可能是同一身体框里挤进了第二个人，也可能是人脸认错了；
   两种都不该由这一层擅自决定。
3. **只有旧 track 真的被算死了才允许重绑。** 释放绑定只有**一个**出口：
   `Tracker` 把那条 track reap 掉（连续 `max_missed` 帧没匹配上）。
   连"暂时 lost"都不算 —— 那时 track 还在，身份就还在。

## 绑定要多帧确认

一帧就绑，等于把某一帧的错认**粘死在身体上**，而绑上之后又不许改 ——
错了就再也回不来。所以要求**连续 `CONFIRM_FRAMES` 帧**看到同一对
「这条轨迹 + 这个身份」才落定，中间断一帧就重新数。

同一帧里一个身体框内出现了**两个不同身份**的脸时不确认任何一方（歧义），
只等着看下一帧是谁。
"""

from time import monotonic

from src.vision.tracker import Tracker

#: 连续多少帧看到同一对（轨迹 + 身份）才落定。一帧就绑会把错认粘死。
CONFIRM_FRAMES = 3

#: 判「脸中心在身体框里」时把身体框向外放宽的比例（按框高算）。
#: pose 出来的框在坐着 / 半身的人身上会**贴着下巴切**，严格包含会把
#: 明明属于这个人的脸判成"不在任何身体框里"。
CONTAIN_MARGIN = 0.05


def _box_of(b):
    """`[x, y, w, h]` 或 `{"bbox": [...]}` 都收 —— 上层两种写法都有。"""
    raw = b["bbox"] if isinstance(b, dict) else b
    return [float(v) for v in raw]


def _contains(box, pt, margin=CONTAIN_MARGIN):
    """点是否落在框内（向外放宽 `margin` × 框高）。"""
    x, y, w, h = box
    pad = h * margin
    return (x - pad) <= pt[0] <= (x + w + pad) and (y - pad) <= pt[1] <= (y + h + pad)


def body_for_face(face_box, bodies, margin=CONTAIN_MARGIN):
    """这张脸是谁的？→ **面积最小的那个包含它的身体框**的下标；没有就是 None。

    一张脸可能落在**多个**身体框里（两个人前后重叠）。取面积最小的那个
    —— 重叠时小框几乎总是离镜头近、真正对应的那个人；取最大框会把
    后面那个人的脸绑到前面那个人身上。

    ★ **唯一一份实现**，两处共用：
      1. `BodyTracker._match()` —— 身份绑定时
      2. `src/modules/vision.py` 的发布路径 —— Phase 6b 要把「这个头框属于
         哪条身体轨迹」再算一次（风险每 250ms 才算一次，而框是 10Hz 发的），
         好在每个头框上标出**那个人自己**的风险等级。
    两处各写一份的话，哪天改了一边，表现是**风险等级挂到旁边那个人头上** ——
    一个看起来不像 bug 的 bug（数字都在合理范围内，只是属于别人）。

    ★ 调用方在发布路径上要接受**最多 250ms 的滞后**：身体框来自上一次行为
      tick，而脸框是这一帧的。站着的人不受影响；走得快的人可能有一两帧
      匹配不上，那一两帧里标签上少一行字，下一个 tick 自己会回来。
    """
    fb = _box_of(face_box)
    cx, cy = fb[0] + fb[2] / 2.0, fb[1] + fb[3] / 2.0
    best = None
    for i, b in enumerate(bodies or ()):
        box = _box_of(b)
        if not _contains(box, (cx, cy), margin):
            continue
        area = box[2] * box[3]
        if best is None or area < best[0]:
            best = (area, i)
    return None if best is None else best[1]


class BodyTracker:
    """一帧身体框 + 一帧脸框 → 带身份的稳定轨迹。

    Args:
        confirm_frames: 连续多少帧才落定一条绑定。
        tracker: 注入 `Tracker`（测试要确定的时间戳与更小的 `max_missed`）。
        contain_margin: 同 `CONTAIN_MARGIN`。
    """

    def __init__(self, confirm_frames=CONFIRM_FRAMES, tracker=None,
                 contain_margin=CONTAIN_MARGIN):
        self.confirm_frames = int(confirm_frames)
        self.contain_margin = float(contain_margin)
        self._tracker = tracker if tracker is not None else Tracker()

        self._bindings = {}     # track_id -> 身份
        self._pending = {}      # (track_id, 身份) -> 已连续看到几帧
        self._conflicts = 0     # 已绑定的轨迹上出现**别人**的脸的次数
        self._released = 0      # 因 track 被算死而释放的绑定数

    # ─────────────── 主入口 ───────────────

    def update(self, bodies, faces, t=None):
        """推进一帧。

        Args:
            bodies: 身体框，`[x, y, w, h]` 或 `{"bbox": [...]}`，像素、左上角 + 宽高。
            faces: 脸框，`{"bbox": [x, y, w, h], "person_id": str 或 None}`。
                `person_id` 为空的脸**不参与绑定**，但会让它所在的那条轨迹
                在输出里标成 `face=True` —— 「有脸但没认出来」是陌生人判据，
                它必须能传到风险引擎，不能在这一层被丢掉。
            t: 时间戳，默认 `time.monotonic()`；测试显式传以便确定。

        Returns:
            [{"track_id", "bbox", "center", "h", "age", "speed", "direction",
              "person_id", "face"}, ...] —— 与 `bodies` 一一对齐。
        """
        t = monotonic() if t is None else float(t)
        boxes = [_box_of(b) for b in bodies]
        snaps = self._tracker.update([{"bbox": b} for b in boxes], t=t)

        face_boxes = [_box_of(f) for f in faces]
        face_pids = [self._pid_of(f) for f in faces]
        hits = self._match(boxes, snaps, face_boxes)

        self._rebind(hits, face_pids)

        out = []
        for snap, box in zip(snaps, boxes):
            tid = snap["track_id"]
            out.append({
                "track_id": tid,
                "bbox": list(box),
                "center": snap["center"],
                "h": snap["h"],
                "age": snap["age"],
                "speed": snap["speed"],
                "direction": snap["direction"],
                "person_id": self._bindings.get(tid),
                "face": any(h[0] == tid for h in hits),
            })
        # 放在最后：tracker 这一帧的 reap 已经发生，`update()` 一返回状态就是干净的
        self._release_dead()
        return out

    # ─────────────── 匹配 ───────────────

    @staticmethod
    def _pid_of(face):
        """身份，取不到算空。空身份不参与绑定（但脸本身还算数）。"""
        if isinstance(face, dict):
            pid = face.get("person_id")
        else:
            pid = getattr(face, "person_id", None)
        return pid or None

    def _match(self, boxes, snaps, face_boxes):
        """脸 → 轨迹。返回 [(track_id, 脸的下标), ...]。

        配对规则在 `body_for_face()` 里（**唯一一份实现**，发布路径也走它）——
        这里只负责把下标翻成这一帧的 `track_id`。
        """
        hits = []
        for i, fbox in enumerate(face_boxes):
            j = body_for_face(fbox, boxes, self.contain_margin)
            hits.append((snaps[j]["track_id"] if j is not None else None, i))
        return hits

    # ─────────────── 绑定 ───────────────

    def _rebind(self, hits, face_pids):
        """按这一帧的观察推进绑定。**新绑定只有这一个出口。**

        规则（顺序不能改）：
          1. 同一个轨迹上这一帧出现了两个不同身份 → 歧义，这一帧**谁都不数**
          2. 已绑定的轨迹上出现**别人** → 记一笔冲突，**不动绑定**
          3. 未绑定的轨迹 → 连续数够 `confirm_frames` 帧才绑
        """
        by_track = {}
        for tid, i in hits:
            if tid is None:
                continue
            by_track.setdefault(tid, set()).add(face_pids[i])

        counts = {}
        for tid, pids in by_track.items():
            real = {p for p in pids if p is not None}
            if len(real) > 1:
                continue                       # 1. 歧义
            if not real:
                continue                       # 只有没认出来的脸，不绑
            pid = next(iter(real))
            bound = self._bindings.get(tid)
            if bound is not None:
                if bound != pid:
                    self._conflicts += 1       # 2. 冲突：记下，不改
                continue
            counts[(tid, pid)] = self._pending.get((tid, pid), 0) + 1

        # 没在这**一帧**里看到的配对直接丢掉 —— 必须连续，断一帧重新数
        self._pending = counts

        for (tid, pid), n in counts.items():
            if n >= self.confirm_frames:
                self._bindings[tid] = pid      # 3. 落定

    def _release_dead(self):
        """★ 释放绑定的**唯一**出口：那条 track 已经被 `Tracker` 算死了。

        `snapshot()` 里含"暂时 lost 但还没删"的 track，所以短暂遮挡**不会**
        走到这里 —— 身份必须扛得住遮挡。「旧主体还活着时不许改绑」这条
        硬规格靠的就是"只有这里能删"。
        """
        alive = {s["track_id"] for s in self._tracker.snapshot()}
        for tid in [t for t in self._bindings if t not in alive]:
            del self._bindings[tid]
            self._released += 1

    # ─────────────── 读数 ───────────────

    def binding(self, track_id):
        """这条轨迹当前绑的身份（没有就是 None）。"""
        return self._bindings.get(track_id)

    def bindings(self):
        """{track_id: 身份} 的快照。"""
        return dict(self._bindings)

    def snapshot(self):
        """所有存活轨迹的原始快照（`Tracker.snapshot()` 直通）。"""
        return self._tracker.snapshot()

    def stats(self):
        """给界面 / 诊断看的计数。**冲突数是给人看的** —— 它一直涨说明
        画面里总有第二张脸挤进同一条轨迹，那是需要被发现的，不是被吞掉的。"""
        return {
            "tracks": len(self._tracker.snapshot()),
            "bound": len(self._bindings),
            "pending": len(self._pending),
            "conflicts": self._conflicts,
            "released": self._released,
        }

    def reset(self):
        """清空轨迹与绑定（模块 stop 时调用，避免重启后拿旧身份串号）。"""
        self._tracker.reset()
        self._bindings.clear()
        self._pending.clear()
        self._conflicts = 0
        self._released = 0
