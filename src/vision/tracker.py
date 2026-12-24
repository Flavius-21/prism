"""追踪器 —— 把逐帧检测框串成稳定轨迹，累计画面相对速度与方向

纯算法层：不碰库、不碰配置、不碰设备、不碰线程。只做一件事 —— 给一连串
逐帧的人脸框（可能乱序、可能短暂消失）分配**稳定的 trackId**，并在每条
轨迹上累计运动量（画面相对速度、方向）。

## ★ 单目前提（必须诚实标注，不许含糊）

摄像头是单目，测不出真实物理速度。这里输出的「速度」只是**画面相对量**
（像素/秒）—— 人朝镜头走近时 bbox 天然变大，同一动作换台相机、换个
分辨率，数字就变。所有下游判据（行为分析 / 风险引擎）只能把它当
「画面里的快慢」，不是「m/s」。

## 本文件只为数据收集服务

轨迹 / 速度 / 方向喂给后面的行为分析（风险引擎），**不画在实时画面上**。
用户拍板：实时画面只在信息栏写「暴力行为风险等级 + 人物正在做什么」，
轨迹、方向箭头、trackId 都不上屏。
"""

import time
from collections import deque
from math import atan2, degrees


def iou(a, b):
    """两个 [x, y, w, h] 框的交并比，不相交返回 0。

    ★ 公开的（原 `_iou`）：`objects.py` 的同物去重要用同一把尺子。
      两处各写一份 IoU 就是「同一份东西写两遍就会漂移」。
    """
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = min(ax + aw, bx + bw) - max(ax, bx)
    ih = min(ay + ah, by + bh) - max(ay, by)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def contained(a, b):
    """`b` 有多少**落在 `a` 里面**（交集 ÷ 两者中较小那个的面积）。0~1。

    ★ 为什么不能拿 `iou()` 顶替：一个又高又窄的框套在一个又矮又宽的框里时，
      交集其实很大，但 IoU 的分母把"没套住的那一大块"也算进去了 —— 真机
      实测那两个框 IoU 只有 0.28（`iou=0.5` 的 NMS 因此压不掉它），
      **可小框有 69%~91% 的面积在人家肚子里**。
      ⇒ 两个函数答的是两个问题：`iou` 答「像不像同一个东西」，
        `contained` 答「是不是被吞进另一个框里了」。别互相替代。
    """
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = min(ax + aw, bx + bw) - max(ax, bx)
    ih = min(ay + ah, by + bh) - max(ay, by)
    if iw <= 0 or ih <= 0:
        return 0.0
    smaller = min(aw * ah, bw * bh)
    return (iw * ih) / smaller if smaller > 0 else 0.0


class Tracker:
    """IoU + 质心匹配的轻量多目标追踪器

    每一帧给一串框，它负责回答「这一帧的第 i 个框和上一帧的谁同一个人」。
    匹配策略是**由强到弱**的三层：IoU（框重叠）→ 质心距离（框快速移动、
    IoU 归零时的兜底）→ 都不行就开新 track。被遮挡时 track 不立刻删，
    而是挂起最多 ``max_missed`` 帧等它回来。

    Args:
        history: 每条 track 保留的历史点数（deque 的 maxlen）。点数 × 帧间隔
            就是能回看的时间窗口，够算速度即可，太大只是白占内存。
        max_missed: 连续多少帧没匹配上才真正删除（扛遮挡，至少 1）。
        iou_min: IoU 高于它算「强匹配」，优先于质心匹配。
        centroid_max: 质心匹配的兜底距离（像素）。IoU 为 0（快速移动、
            帧间位移超过一个身位）时靠它把框接上；太大容易串号。
        speed_window: 算速度时往前看多少秒。太短抖，太长把变向抹平。
    """

    def __init__(self, history=30, max_missed=10, iou_min=0.25,
                 centroid_max=120.0, speed_window=0.5):
        self.history = int(history)
        self.max_missed = int(max_missed)
        self.iou_min = float(iou_min)
        self.centroid_max = float(centroid_max)
        self.speed_window = float(speed_window)

        self._tracks = {}   # track_id -> dict
        self._next_id = 1

    # ─────────────── 主入口 ───────────────

    def update(self, detections, t=None):
        """推进一帧，返回与 detections 一一对齐的结果列表。

        Args:
            detections: [{"bbox": [x, y, w, h], ...}, ...]，像素坐标、
                左上角 + 宽高（与 face_engine.detect() 一致）。
            t: 时间戳，默认 time.monotonic()；测试时显式传以便确定。

        Returns:
            [{"track_id", "age", "center", "h", "speed", "direction"}, ...]
            第 i 项对应第 i 个检测框。``speed`` 是画面相对速度（px/s，
            单目）；``direction`` 是角度（0=右、90=下、-90=上、±180=左）。
            历史不足时两者为 None。
        """
        t = time.monotonic() if t is None else t
        boxes = [tuple(d["bbox"]) for d in detections]
        centers = [(x + w / 2.0, y + h / 2.0) for x, y, w, h in boxes]

        # 存活 = 还没被遮挡判死的。匹配从最「强」的信号开始，逐层兜底
        active = [tid for tid, tr in self._tracks.items()
                  if tr["missed"] < self.max_missed]

        matched = {}   # track_id -> 检测框下标
        taken = set()  # 已被占用的检测框下标
        self._match_iou(active, boxes, matched, taken)
        self._match_centroid(active, centers, t, matched, taken)

        results = [None] * len(detections)
        for tid, di in matched.items():
            self._advance(tid, t, centers[di], boxes[di])
            results[di] = self._snapshot(tid, t)

        for di, box in enumerate(boxes):
            if di in taken:
                continue
            tid = self._new_track(t, centers[di], box)
            results[di] = self._snapshot(tid, t)

        for tid in active:
            if tid not in matched:
                self._tracks[tid]["missed"] += 1

        self._reap()
        return results

    # ─────────────── 匹配 ───────────────

    def _match_iou(self, active, boxes, matched, taken):
        """IoU 强匹配。贪心取全局最高、先到先得 —— 避免「交叉后串号」。"""
        pairs = []
        for tid in active:
            last = self._tracks[tid]["box"]
            for di, box in enumerate(boxes):
                if di in taken:
                    continue
                v = iou(last, box)
                if v >= self.iou_min:
                    pairs.append((v, tid, di))
        pairs.sort(key=lambda p: -p[0])
        for _, tid, di in pairs:
            if tid in matched or di in taken:
                continue
            matched[tid] = di
            taken.add(di)

    def _match_centroid(self, active, centers, t, matched, taken):
        """质心兜底：IoU 归零（快速移动）时按预测位置接上。"""
        pairs = []
        for tid in active:
            if tid in matched:
                continue
            px, py = self._predict(tid, t)
            for di, (cx, cy) in enumerate(centers):
                if di in taken:
                    continue
                d = ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5
                if d <= self.centroid_max:
                    pairs.append((d, tid, di))
        pairs.sort(key=lambda p: p[0])
        for _, tid, di in pairs:
            if tid in matched or di in taken:
                continue
            matched[tid] = di
            taken.add(di)

    def _predict(self, tid, t):
        """用最近两点的速度外推 track 现在该在的位置；没速度就停原地。"""
        tr = self._tracks[tid]
        hist = tr["history"]
        if len(hist) < 2:
            return hist[-1][1], hist[-1][2]
        t1, x1, y1, _ = hist[-1]
        t0, x0, y0, _ = hist[-2]
        dt = t1 - t0
        if dt <= 0:
            return x1, y1
        return x1 + (x1 - x0) / dt * (t - t1), y1 + (y1 - y0) / dt * (t - t1)

    # ─────────────── track 生命周期 ───────────────

    def _new_track(self, t, center, box):
        tid = self._next_id
        self._next_id += 1
        cx, cy = center
        tr = {
            "track_id": tid,
            "born": t,
            "history": deque(maxlen=self.history),   # (t, cx, cy, h)
            "box": box,                              # 最近完整框，给 IoU 用
            "missed": 0,
        }
        tr["history"].append((t, cx, cy, box[3]))
        self._tracks[tid] = tr
        return tid

    def _advance(self, tid, t, center, box):
        tr = self._tracks[tid]
        cx, cy = center
        tr["history"].append((t, cx, cy, box[3]))
        tr["box"] = box
        tr["missed"] = 0

    def _reap(self):
        for tid in list(self._tracks):
            if self._tracks[tid]["missed"] >= self.max_missed:
                del self._tracks[tid]

    # ─────────────── 读数 ───────────────

    def _snapshot(self, tid, t):
        tr = self._tracks[tid]
        speed, direction = self._motion(tr)
        _, cx, cy, h = tr["history"][-1]
        return {
            "track_id": tid,
            "age": round(t - tr["born"], 3),
            "center": (round(cx, 1), round(cy, 1)),
            "h": round(h, 1),
            "speed": None if speed is None else round(speed, 1),
            "direction": None if direction is None else round(direction, 1),
        }

    def _motion(self, tr):
        """从历史算画面相对速度与方向；历史不足就返回 (None, None)。"""
        hist = tr["history"]
        if len(hist) < 2:
            return None, None
        t_last, x_last, y_last, _ = hist[-1]
        t0 = t_last - self.speed_window
        # deque 从旧到新迭代：取仍在窗口内的最老一点当锚，窗口用满、少抖
        anchor = hist[0]
        for p in hist:
            if p[0] >= t0:
                anchor = p
                break
        ta, xa, ya, _ = anchor
        dt = t_last - ta
        if dt <= 0:
            return None, None
        dx, dy = x_last - xa, y_last - ya
        return (dx * dx + dy * dy) ** 0.5 / dt, degrees(atan2(dy, dx))

    def snapshot(self, t=None):
        """所有存活 track 的快照（含暂时 lost 但还没删的）。"""
        t = time.monotonic() if t is None else t
        return [self._snapshot(tid, t) for tid in self._tracks]

    def trajectories(self):
        """{track_id: [(t, cx, cy, h), ...]} —— 给行为分析用。"""
        return {tid: list(tr["history"]) for tid, tr in self._tracks.items()}

    def reset(self):
        """清空所有 track。模块 stop 时调用，避免重启后拿旧轨迹串号。"""
        self._tracks.clear()
        self._next_id = 1
