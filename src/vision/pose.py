"""姿态 —— 全身骨架 17 点 → 朝向 / 姿态 / 手抬高

两层，**故意分开**：

1. **纯几何**（模块级函数）：`facing()` / `posture()` / `head_down()` /
   `hands_up()` / `analyze()`。输入是 `[(x, y, conf), ...]` 共 17 点，
   输出是判据。不碰模型、不碰 io、不碰 numpy。
2. **推理**：`PoseEstimator`。懒加载 `yolov8n-pose.pt`，失败后粘住。

## 为什么几何必须是纯函数

喂一张真图进来，验不了"判决对不对" —— 没有 ground truth，也没有两个人
摆好姿势的素材。唯一验得动的形状是：**手造一副骨架点，问它该判成什么**。
所以判决逻辑一行都不许藏在模型那条路上。

## ★ 骨架不上屏（用户 2026-09-14 拍板）

用户原话：「身体可以不用标框，一样在头处标注头框即可」。屏幕上仍然只有头框，
17 点只喂给后面的行为分析 / 风险引擎。与「轨迹不上屏」同一条理由。

## 为什么不是 insightface 那 5 个关键点（原计划的写法，已作废）

那 5 个点（左右眼 / 鼻 / 左右嘴角）**全在脸上** —— 人一转过身去就全没了，
而用户要的恰恰是「哪怕后续背过去了」。全身骨架的肩、髋、膝在背面照样可见，
所以"背对"本身才判得出来，而且身体框可以接着往下传（见 `bodies.py`）。
"""

from math import atan2, degrees, hypot

# COCO 17 点顺序 —— 照抄模型自己的 kpt_shape，不许改
KP_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)
KP_INDEX = {n: i for i, n in enumerate(KP_NAMES)}

# 判据阈值（都是**比例**或**角度**，与分辨率无关 —— 这是骨架相对轨迹的优势）
CONF_MIN = 0.30          # 关键点自身的置信度下限，低于它当"这个点不存在"
MIN_SHOULDER_RATIO = 0.02  # 肩宽不足画面宽的 2% → 太小，什么都别判
BOW_RATIO = 0.30         # (肩中点y - 鼻y) / 肩宽 ≤ 它 → 低头
FRONT_EAR_RATIO = 0.45   # 两耳间距 / 肩宽 ≥ 它 → 正脸（侧脸时耳朵在投影上重叠）
BENT_DEG = 45.0          # 躯干偏离竖直 ≥ 它 → 弯腰
CROUCH_DEG = 110.0       # 膝关节角 ≤ 它 → 下蹲
LYING_RATIO = 1.15       # 框宽 > 框高 × 它 → 躺着

#: 脸上的五个点。★ **全取不到 = 完全背对** —— 它既是 `facing()` 判 `"back"`
#: 的唯一来源，也是头框那条三级瀑布必须存在的理由（背对时没有头关键点，
#: 可用户要的是「框不管什么情况下都框住头」）。
HEAD_KPS = ("nose", "left_eye", "right_eye", "left_ear", "right_ear")

# 头框（`head_box()`）的尺寸**只从肩宽推**，三个都是**手定先验**：
# 头宽约半个肩宽、头高约 1.3 倍头宽（成人 23cm / 16cm）、颅顶在肩中点上方
# 约 0.75 个肩宽。★ 与 `head_down()` 同一个口径：**归一化用肩宽**，
# 所以人走近走远都不影响。★ `diag_behavior.py` 只给观测、给不出这三个数 ——
# 真机上觉得框偏大偏小就改这里，**别在调用点乘系数**（乘了就有两份）。
HEAD_W_RATIO = 0.50      # 头框宽 / 肩宽
HEAD_H_RATIO = 0.65      # 头框高 / 肩宽
HEAD_TOP_RATIO = 0.75    # 颅顶在肩中点上方多少（/ 肩宽），只给"没有头关键点"那一级用


# ─────────────── 纯几何 ───────────────

def _pt(kps, name, conf_min=CONF_MIN):
    """取一个关键点；不存在或置信度不够就返回 None（**绝不猜**）。"""
    i = KP_INDEX[name]
    if i >= len(kps):
        return None
    x, y, c = kps[i][0], kps[i][1], kps[i][2]
    return (float(x), float(y)) if c >= conf_min else None


def _mid(a, b):
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def _shoulders(kps, conf_min=CONF_MIN):
    return _pt(kps, "left_shoulder", conf_min), _pt(kps, "right_shoulder", conf_min)


def _angle_at(a, b, c):
    """∠ABC 的度数（b 是顶点）。三点共线且 B 在中间 → 180。

    ★ 用 hypot 手算，不引 numpy —— 这个模块的几何部分要保持零依赖，
      否则测试也得跟着装 numpy 才能造一副骨架点。
    """
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n1, n2 = hypot(*v1), hypot(*v2)
    if n1 == 0 or n2 == 0:
        return None
    cos = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    cos = max(-1.0, min(1.0, cos))          # 浮点误差会让它越界，acos 会炸
    import math
    return degrees(math.acos(cos))


def torso_angle(kps, conf_min=CONF_MIN):
    """躯干偏离竖直的度数。0 = 笔直站立；≥90 = 已经横过来了。

    方向：肩中点 → 髋中点。屏幕坐标 y 向下，所以髋在肩下方时 dy > 0。
    """
    ls, rs = _shoulders(kps, conf_min)
    lh = _pt(kps, "left_hip", conf_min)
    rh = _pt(kps, "right_hip", conf_min)
    if ls is None or rs is None or lh is None or rh is None:
        return None
    smid, hmid = _mid(ls, rs), _mid(lh, rh)
    dx, dy = hmid[0] - smid[0], hmid[1] - smid[1]
    if dx == 0 and dy == 0:
        return None
    return abs(degrees(atan2(dx, dy)))


def knee_angle(kps, conf_min=CONF_MIN):
    """膝关节角，取两侧里更"弯"的那个。180 = 直腿，越小越蹲。"""
    best = None
    for hip, knee, ankle in (("left_hip", "left_knee", "left_ankle"),
                             ("right_hip", "right_knee", "right_ankle")):
        a = _pt(kps, hip, conf_min)
        b = _pt(kps, knee, conf_min)
        c = _pt(kps, ankle, conf_min)
        if a is None or b is None or c is None:
            continue
        ang = _angle_at(a, b, c)
        if ang is not None and (best is None or ang < best):
            best = ang
    return best


def facing(kps, frame_w=None, conf_min=CONF_MIN):
    """朝向：`"front"` / `"side"` / `"back"`；判不了返回 None。

    判据按优先级，**每一级都要求"看得见的东西"够多**：

    1. 肩膀都取不到 → None（连人都没框住，别硬判）
    2. 脸上五个点一个都取不到、肩膀却在 → `"back"`（背对时脸被自己挡住）
    3. 两耳都可见且 耳间距/肩宽 ≥ 0.45 → `"front"`
    4. 其余 → `"side"`

    ★ 第 2 条是**背面**的唯一来源，也是这个模块换掉 insightface 5 点的原因。
    """
    ls, rs = _shoulders(kps, conf_min)
    if ls is None or rs is None:
        return None
    sw = hypot(ls[0] - rs[0], ls[1] - rs[1])
    if sw <= 0:
        return None
    if frame_w and sw < frame_w * MIN_SHOULDER_RATIO:
        return None                          # 人太小，肩宽量不准，别判

    face = [_pt(kps, n, conf_min) for n in HEAD_KPS]
    if all(p is None for p in face):
        return "back"

    le = _pt(kps, "left_ear", conf_min)
    re = _pt(kps, "right_ear", conf_min)
    if le is not None and re is not None:
        return "front" if hypot(le[0] - re[0], le[1] - re[1]) / sw >= FRONT_EAR_RATIO else "side"
    return "side"


def head_down(kps, conf_min=CONF_MIN):
    """低头：鼻子凑到肩膀附近。判不了返回 None。

    判据是 (肩中点y − 鼻y) / 肩宽 —— 正常直立时鼻子的高度约等于 0.6–0.9 个肩宽，
    低头时这个比值塌到 0.3 以下（下巴抵着胸口时甚至是负的）。
    **归一化用肩宽**，所以远近不影响判据。
    """
    n = _pt(kps, "nose", conf_min)
    ls, rs = _shoulders(kps, conf_min)
    if n is None or ls is None or rs is None:
        return None
    sw = hypot(ls[0] - rs[0], ls[1] - rs[1])
    if sw <= 0:
        return None
    smid = _mid(ls, rs)
    return (smid[1] - n[1]) / sw <= BOW_RATIO


def head_box(kps, frame_w=None, conf_min=CONF_MIN):
    """这一副骨架的**头框** `[x, y, w, h]`（像素，左上角 + 宽高）；给不出返回 None。

    ★ 用户 2026-09-14 拍板：「**框不管什么情况下都应该框住的是头部**」，
      而且「只要检到人就画」—— 所以背对时也得有框，这就是这个函数存在的理由。

    **尺寸只有一条规则**：`w = 肩宽 × HEAD_W_RATIO`、`h = 肩宽 × HEAD_H_RATIO`。
    ★ 不按身体框的比例截：「身体高的七分之一」那种是拍脑袋的 —— 身体框高低
      随姿态（弯腰 / 下蹲 / 躺下）大幅变化，而**肩宽是量出来的**，随人和远近
      自己缩放。用户明确否掉了按比例截那条路。
    ★ 也只有一条规则才不会漂移：位置分两级，尺寸共用一份。

    位置分两级，由强到弱：
    1. **头关键点**（`HEAD_KPS` 里取到的那些）→ 包围盒中心。这五个点全在
       眼-鼻那一条带上，而那条带正好落在头的中间高度，所以直接当中心用。
       侧脸时它比肩中点准（肩中点会随身体转过去而偏）。
    2. 一个都没有（**完全背对**）→ 肩中点，再往上抬 `HEAD_TOP_RATIO` 个肩宽
       （颅顶的位置）。肩在背面照样可见。
    3. **肩也取不到 → None**：「这一项不发框，前端自然不画」，但不编一个位置出来。

    ★ 第 3 级是**已知的洞，没藏着**：理论上"看得见鼻子、看不见肩"也会落到
      None。可尺寸必须从某个量得出来的东西推，没有肩就只剩猜；而这个洞在
      真机上被**人脸框**堵着（有脸就有脸框，`vision.py` 优先用它）。
    """
    ls, rs = _shoulders(kps, conf_min)
    if ls is None or rs is None:
        return None
    sw = hypot(ls[0] - rs[0], ls[1] - rs[1])
    if sw <= 0:
        return None
    if frame_w and sw < frame_w * MIN_SHOULDER_RATIO:
        return None                    # 人太小，肩宽量不准，推出来的头框没意义

    bw, bh = sw * HEAD_W_RATIO, sw * HEAD_H_RATIO
    pts = [p for p in (_pt(kps, n, conf_min) for n in HEAD_KPS) if p is not None]
    if pts:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        cy = (min(ys) + max(ys)) / 2.0
        cx = (min(xs) + max(xs)) / 2.0
    else:
        smid = _mid(ls, rs)
        cx, cy = smid[0], smid[1] - sw * HEAD_TOP_RATIO + bh / 2.0
    return [cx - bw / 2.0, cy - bh / 2.0, bw, bh]


def posture(kps, bbox=None, conf_min=CONF_MIN):
    """姿态：`"lying"` / `"bent"` / `"crouch"` / `"standing"`；全判不了返回 None。

    顺序有讲究：**躺**先判（框横过来是最强的信号，且它会让躯干角同时变大，
    不先判就会被误报成"弯腰"）；再判弯腰（腿直、上身折）；再判下蹲
    （腿弯、上身基本直）；都不满足才是站立。
    """
    if bbox is not None and len(bbox) >= 4:
        w, h = float(bbox[2]), float(bbox[3])
        if h > 0 and w > h * LYING_RATIO:
            return "lying"
    ta = torso_angle(kps, conf_min)
    ka = knee_angle(kps, conf_min)
    if ta is None and ka is None:
        return None
    if ta is not None and ta >= BENT_DEG:
        return "bent"
    if ka is not None and ka <= CROUCH_DEG:
        return "crouch"
    return "standing"


def hands_up(kps, conf_min=CONF_MIN):
    """举起来的手有几只（手腕高过同侧肩膀）。肩膀取不到返回 None。"""
    ls, rs = _shoulders(kps, conf_min)
    if ls is None and rs is None:
        return None
    up = 0
    for sh, wr in (("left_shoulder", "left_wrist"), ("right_shoulder", "right_wrist")):
        s = _pt(kps, sh, conf_min)
        w = _pt(kps, wr, conf_min)
        if s is not None and w is not None and w[1] < s[1]:
            up += 1
    return up


def hands_above_head(kps, conf_min=CONF_MIN):
    """手高过头顶的手数（手腕高过鼻子）。判不了返回 None。

    "举起来"和"高过头"是两件事：挥手 / 指东西都过肩，但**过头**才是
    攻击性动作里更值钱的那个信号。
    """
    n = _pt(kps, "nose", conf_min)
    ls, rs = _shoulders(kps, conf_min)
    if n is None:
        if ls is None or rs is None:
            return None
        smid = _mid(ls, rs)
        # 没鼻子就退而求其次：肩线再往上一个头高，当头顶的近似
        n = (smid[0], smid[1] - hypot(ls[0] - rs[0], ls[1] - rs[1]) * 0.5)
    above = 0
    for wr in ("left_wrist", "right_wrist"):
        w = _pt(kps, wr, conf_min)
        if w is not None and w[1] < n[1]:
            above += 1
    return above


def analyze(kps, bbox=None, frame_w=None, conf_min=CONF_MIN):
    """一副骨架 → 全部判据。**纯函数**，模型那条路上不许再算一遍。"""
    return {
        "facing": facing(kps, frame_w=frame_w, conf_min=conf_min),
        "posture": posture(kps, bbox=bbox, conf_min=conf_min),
        "head_down": head_down(kps, conf_min=conf_min),
        "hands_up": hands_up(kps, conf_min=conf_min),
        "hands_above_head": hands_above_head(kps, conf_min=conf_min),
        # 上屏的头框（像素）。★ 放在这里而不是让调用方各自算一遍：
        #   `detect()` 走的就是 `analyze()`，多一处调用就多一份可能漂移的实现。
        "head": head_box(kps, frame_w=frame_w, conf_min=conf_min),
        "torso_angle": None if (ta := torso_angle(kps, conf_min)) is None else round(ta, 1),
        "knee_angle": None if (ka := knee_angle(kps, conf_min)) is None else round(ka, 1),
    }


# ─────────────── 去重 ───────────────

#: 小框有多少落在另一个框里，就当**同一个人被框了两次**。
#:
#: ★ 2026-09-14 人工验收 + 真机实测（`scripts/diag_behavior.py`，一个人举起
#:   双手）：姿态模型会**多吐一个框** —— 从画面顶贯到底、贴在左边、宽约
#:   画面 30%，`score` 0.37~0.58（真人是 0.87~0.92）。后果是「身位」从
#:   1 变 2，风险跟着说「画面里不止一个人」，而用户在**画面上一个多余的框
#:   都看不到** —— 因为上屏那条路画的是**人脸**框（`vision.py` 的
#:   `_publish()` 遍历的是人脸检测结果），幽灵框没有脸。两份名单本来是
#:   两回事，所以这个假阳性在屏幕上完全隐形，只能从数字上抓到。
#:   ★ 它**躲得过模型自己的 NMS**：`iou=0.5` 压不掉，因为两个框的 IoU
#:   只有 0.28~0.38 —— 一个又高又窄的框套在一个又矮又宽的框里，IoU 的
#:   分母把"没套住的那一大块"也算进去了。可它**有 69%~91% 的面积在真人
#:   框的肚子里**。⇒ 判据用「被吞掉多少」，不是 IoU，见 `tracker.contained()`。
#: ★ 0.60 取的是 `objects.DEDUPE_IOU` **同一个数**，理由也同源（同一件实物
#:   被两个标签框住时重叠极高）—— 同一件事的两个入口用两个数，下次改一个
#:   就会漏掉另一个。实测最松的一 tick 是 0.69，离阈值还有余量。
SAME_PERSON_RATIO = 0.60


def dedupe(bodies, ratio=SAME_PERSON_RATIO):
    """姿态框去重：被另一个**分更高的**框吞掉的那个，丢掉。

    **谁留谁走**照抄 `objects.dedupe()`（分数降序贪心，先来的留下）—— 两个框
    互相包含时也是它把分高的那个挑出来；但**输出顺序**不照抄，见文末那条。

    ★ 为什么修在这一层而不是回 `crowd` 那句判据上：这个多出来的框危害不止
      「多算一个人」——
        · `behavior.identity_clues()` 的 `len(bodies) >= 2` → 假「不止一个人」
        · `behavior._assault_pair()` 是**两两配对**的（`assault` 权重 0.50，
          全表最重），凭空多一个身位就多一整轮配对
        · `bodies.body_for_face()` 取**面积最小**的包含框 —— 幽灵框比真人框
          小，所以它能把真人的脸**抢过去**绑定，连按人的风险归因都会被带到
          另一条轨迹上
      修在源头，上面四条一起好；修在 `crowd` 那句就只治第一条。

    ★ **已知的代价**（没有免费的判据）：两个真人前后严重重叠时，后面那个人的
      框会有很大一部分落在前面那个人的框里，可能被并掉。留着这个缺口是**有意**
      的取舍：当前形态下它命中的是"一个东西被框了两次"，而真·前后重叠那一类
      本来就被 `body_for_face()`（取最小包含框）压成一条了 —— 也就是说这里
      并没有丢掉一个本来能用的能力。要动这个取舍，先跑
      `scripts/diag_behavior.py` 看真实的 `↳ 框N` 几何，别照猜改 `ratio`。

    ★ **留下的顺序 = 传进来的顺序**，只丢不换序。`objects.dedupe()` 是按分数
      重排的，这里**不能照抄**：姿态框的下游全靠**位置对齐** —— `vision.py`
      的 `zip(bs, poses)`、`body_for_face()` 返回的下标、`tracks[i]`。换了序
      不会报错，只会让判据挂到隔壁那个框上（"数字都合理，只是属于别人"）。
      这点是 `test_pose.py` 第 9 节那条顺序断言抓出来的。
      分数只用来决定**谁留谁走**，不用来定顺序。
    """
    from src.vision.tracker import contained   # 顶层只许 import math，见 test_pose 第 7a 条

    order = sorted(range(len(bodies)),
                   key=lambda i: (-float(bodies[i].get("score") or 0.0), i))
    kept = []
    for i in order:
        b = bodies[i]["bbox"]
        if any(contained(bodies[j]["bbox"], b) >= ratio for j in kept):
            continue
        kept.append(i)
    return [bodies[i] for i in sorted(kept)]


# ─────────────── 推理 ───────────────

class PoseEstimator:
    """一帧图 → 每个人一个身体框 + 17 点 + 判据。**懒加载、只加载一次、失败后粘住**

    Args:
        weights: 权重路径，默认取项目的 D 盘目录（`paths.POSE_WEIGHTS`）
        conf: 人体检测框的置信度下限
        imgsz: 推理输入边长
        device: `"cpu"` —— 显存全留给 LLM，与 `face_engine` 同一条理由
        warmup: 是否用纯黑图先跑一次。★ 见 `_warmup()`
    """

    def __init__(self, weights=None, conf=0.35, iou=0.5, imgsz=640,
                 device="cpu", warmup=True):
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.device = str(device)
        self.warmup = bool(warmup)
        if weights is None:
            from src import paths
            weights = paths.POSE_WEIGHTS
        self.weights = str(weights)

        self._model = None
        self._error = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def error(self):
        """上次加载失败的原因（没失败过就是 None）。"模型起不来"和
        "这一帧里没人"必须能分辨 —— 界面要显示的正是前者。"""
        return self._error

    def model(self):
        """底层的 ultralytics 模型，按需加载。

        ★ `ultralytics` 在**函数里** import：它顶层拖 torch，而本项目已经
          栽过一次"顶层 import 重库把别的工具拖垮"。`import src.vision.pose`
          本身必须是轻的（几何部分零依赖）。
        """
        if self._model is not None:
            return self._model
        if self._error:
            raise RuntimeError(self._error)
        try:
            from ultralytics import YOLO
            self._model = YOLO(self.weights)
        except Exception as e:                      # noqa: BLE001 —— 要的就是粘住
            self._error = f"姿态模型加载失败：{type(e).__name__}: {e}"
            raise RuntimeError(self._error) from e
        if self.warmup:
            self._warmup(self._model)
        return self._model

    def _warmup(self, model):
        """拿纯黑图先跑一次。

        第一次 `predict()` 里含模型初始化，实测比稳定态慢一个量级；
        不预热的话，那一次会**老老实实发生在真人走进画面的那一帧**，
        表现为"它有时候要愣一下"。预热失败不重要（模型大概率还是好的），
        所以吞掉异常。
        """
        try:
            import numpy as np
            model.predict(np.zeros((480, 640, 3), dtype=np.uint8),
                          verbose=False, device=self.device)
        except Exception:                           # noqa: BLE001
            pass

    def detect_raw(self, frame):
        """一帧 → `[{"bbox": [x, y, w, h], "score", "keypoints": [(x,y,c)×17]}]`

        **纯的**：不判朝向、不查库、不写事件。框是像素坐标、左上角 + 宽高
        （与 `face_engine.detect()` 同一个约定，这样身体框能直接喂 `Tracker`）。

        ★ 「raw」指的是不判朝向、不查库，**不是**"模型吐什么就是什么" ——
          出口处过一道 `dedupe()`（见那一节）。放在这里而不是让调用方各自
          调一次：`detect()` / `bodies()` 都是它的调用方，谁漏调谁就重新
          拿到幽灵框，而症状是"风险多数一个人" —— 一个从调用点上看不出来
          的后果。
        """
        model = self.model()
        res = model.predict(frame, conf=self.conf, iou=self.iou,
                            imgsz=self.imgsz, verbose=False, device=self.device)
        out = []
        for r in res:
            boxes = getattr(r, "boxes", None)
            kpts = getattr(r, "keypoints", None)
            if boxes is None or len(boxes) == 0:
                continue
            xyxy = boxes.xyxy.tolist()
            scores = boxes.conf.tolist()
            data = kpts.data.tolist() if kpts is not None else [None] * len(xyxy)
            for (x1, y1, x2, y2), sc, kp in zip(xyxy, scores, data):
                pts = [] if kp is None else [(float(p[0]), float(p[1]), float(p[2]))
                                             for p in kp]
                out.append({
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(sc),
                    "keypoints": pts,
                })
        return dedupe(out)

    def detect(self, frame):
        """一帧 → 身体框 + 判据（`detect_raw` + `analyze`）。

        ★ `frame_w` 取自这一帧的真实宽度，不是配置里的数 —— 肩宽那条
          "人太小就别判"的闸门必须按**这一帧**的尺度算。
        """
        h, w = (frame.shape[0], frame.shape[1]) if hasattr(frame, "shape") else (None, None)
        out = []
        for d in self.detect_raw(frame):
            item = dict(d)
            item.update(analyze(d["keypoints"], bbox=d["bbox"], frame_w=w))
            out.append(item)
        return out          # ★ 不去重：detect_raw() 的出口已经去过一次了

    def bodies(self, frame):
        """只取身体框，直接能喂 `Tracker` —— `bodies.py` 用的就是这个入口。"""
        return [d["bbox"] for d in self.detect_raw(frame)]
