"""表情 —— FER+ ONNX，64×64 灰度 → 8 类

两层，**故意分开**（与 `pose.py` 同一个形状）：

1. **纯函数**（模块级）：`preprocess()` / `softmax()` / `pick()` / `can_judge()`。
   输入是 numpy 数组或一串数，输出是概率或一句"判不了"。不碰模型、不碰设备。
2. **推理**：`EmotionClassifier`。懒加载 ONNX，失败后粘住。

## ★★ 接不接：**已经接了**（用户 2026-09-14 拍板）

原计划是「先评估、后接入 —— 没评估通过就不接。**不为了交付而接一个会乱说的
东西。**」。用户后来的原话把这个前提**翻掉了**：

> 「**情绪你不用管准不准了，直接加上去**」

所以 `EmotionClassifier` 现在真的接进 `modules/vision.py` 的态势 tick，标签
跟着头框上屏。★ **但评估结论照样留着** —— 它从"接不接的判据"变成了
"读这一行时该知道的事"（见下面第 4 条）：那一行是**描述性的提示**，不是判据。

配套的一条是用户同一次说的：「**信息框那里若有数据采集不到就不显示对应信息**」
⇒ `can_judge()` 判不了（没有脸 / 脸太小 / 侧脸背对）时**不发这个值**，
界面上那一行**根本不出现**。`confident=False` **照样显示** —— 那是"判得虚"，
不是"没判"，两者混起来才是真的在编数据。

FER+ 是 2016 年的数据集、2018 年的模型，真实场景（摄像头角度、光照、远景）
的准确率远低于论文数字。**界面措辞只能描述性**（「表情：中性」），
不许出现「愤怒」「有攻击性」这类下结论的词。

## 三条实测出来的契约（都不是从文档抄的）

1. **输入是 raw 0–255，不是 0–1。** 实测：把同一张灰图按 1/255 缩放之后，
   均匀灰 / 噪声 / 渐变**三种完全不同的输入塌成几乎同一个向量**
   （`[...4.34 0.95 -0.04 3.07...]`），也就是网络对输入内容失明；
   按 0–255 喂进去三种输入的输出才有差异。所以 `preprocess()` **不除 255**。
2. **输出是 logits，不是概率。** 实测 sum ≈ 0.37–0.43，且有负值。
   ⇒ 必须 `softmax()`，直接当概率用会得到"每类 5%"这种废数。
3. **8 类的顺序读不出来。** `custom_metadata_map` 是空的，description 也是空的
   —— 模型文件里**没有任何地方**说明第 0 个是谁。下面的 `LABELS` 是按 FER+
   数据集（Barsoum et al. 2016 / ONNX Model Zoo）的顺序写的，
   **只能用真人实测确认**（`diag_emotion.py` 第 C 段）。
   真错了的话，表现是"我笑它说难过"，而不是任何报错。
4. ★ **`confident` 区分不开"真判出来了"和"胡说"**（`diag_emotion.py` B 段实测）：
   六张**非人脸**输入（纯黑 / 纯白 / 均匀灰 / 噪声 / 渐变 / 画的脸）**全部**
   被判成 `neutral` 且 `confident=True`，其中**噪声图的 0.953 比画的脸的
   0.904 还高**。⇒ 单帧 top-1 概率**不能**当作"这个结论可信"的凭据，
   `MIN_TOP_PROB` 这道闸门在真实场景里基本不会触发。
   唯一有区分力的代理是**时序一致性**（相邻帧抖不抖），而那件事属于风险引擎，
   不属于这一层。`confident` 仍然标出来，但它的含义只是"这一帧的分布有没有
   尖峰"，**不是**"这一帧的结论对不对"。

## 这一层只回答「判不判得了」

`can_judge()` 是**纯函数**，判据只有两条（脸够大、不是侧脸/背对）。判不了就
返回一个理由，调用方据此**不显示那一行** —— 那两条说的都是"数据本身拿不到"
（没有脸可裁 / 裁出来是一团糊 / 人背过去了），不是"模型水平不够"。
模型水平不够那件事（判得虚）**不拦**：照样显示，理由见上面。
"""

from math import exp

#: FER+ 的 8 类。★ 顺序**无法从模型文件读出**，见文件头第 3 条。
LABELS = (
    "neutral", "happiness", "surprise", "sadness",
    "anger", "disgust", "fear", "contempt",
)

#: 上面 8 类的中文说法。**由后端给前端**，前端不自己抄一份 ——
#: 这是这个项目里中文措辞的一贯分工（`risk.CLUES` / `behavior.BENT_POSTURES`
#: / `store.PERSON_ROLES` 都是这样），抄两份的那一份迟早会漏。
#: ★ 措辞只用**描述性的词**（硬规格）：说的是"脸上是什么样"，不是"这是个
#:   什么样的人"。「轻蔑」「厌恶」是 FER+ 的类名，不是对那个人的判断。
LABELS_ZH = {
    "neutral": "中性",
    "happiness": "高兴",
    "surprise": "惊讶",
    "sadness": "难过",
    "anger": "生气",
    "disgust": "厌恶",
    "fear": "害怕",
    "contempt": "轻蔑",
}

#: 模型输入边长（方形）。
INPUT_SIZE = (64, 64)

#: 脸宽不足画面宽的这个比例 → 不判。64×64 的输入下，一张 30px 宽的脸
#: 放大之后就是一团糊，任何结论都是噪声。
MIN_FACE_RATIO = 0.06

#: 裁脸时向外扩的比例（按脸框宽/高算）。insightface 的框是紧贴皮肤边缘的，
#: 一点余量能让下巴和额头进得来。
FACE_MARGIN = 0.10

#: top-1 概率低于它 → 标 `confident=False`。**不是**"不可判"，
#: 调用方可以照样显示标签，但要能看出这个结论是虚的。
#:
#: ★ 实测（见文件头第 4 条）：**这道闸门挡不住胡说** —— 纯噪声都能拿到 0.95。
#: 它挡的是另一件事：一张脸**真的**处在两三种表情之间时分布是平的，
#: 那时候确实不该给一个斩钉截铁的标签。
MIN_TOP_PROB = 0.45


# ─────────────── 纯函数 ───────────────

def can_judge(face_box, frame_w=None, facing=None, min_ratio=MIN_FACE_RATIO):
    """这个人的表情判不判得了。返回 `(能不能判, 判不了的理由)`。

    **不猜**是这个函数的全部意义：判不了时调用方那一行就写「不可判」。

    Args:
        face_box: 脸框 `[x, y, w, h]`，像素。
        frame_w: 这一帧的真实宽度（不是配置里的数）。None = 不按大小拦。
        facing: `pose.facing()` 的结果（`"front"` / `"side"` / `"back"` / None）。
    """
    if not face_box or len(face_box) < 4:
        return False, "没有脸"
    w = float(face_box[2])
    if w <= 0:
        return False, "没有脸"
    if frame_w and w < float(frame_w) * min_ratio:
        return False, "脸太小"
    if facing in ("side", "back"):
        return False, "不是正脸"
    return True, None


def crop_face(frame, face_box, margin=FACE_MARGIN):
    """按脸框从整帧里裁脸，向外扩 `margin`，越界部分**不补边**（直接截）。

    Returns:
        灰度 `H×W` 数组；框完全在画面外时返回 None。
    """
    if frame is None or not face_box or len(face_box) < 4:
        return None
    x, y, w, h = (float(v) for v in face_box[:4])
    if w <= 0 or h <= 0:
        return None
    pad_x, pad_y = w * margin, h * margin
    x0 = max(0, int(x - pad_x))
    y0 = max(0, int(y - pad_y))
    x1 = min(frame.shape[1], int(x + w + pad_x))
    y1 = min(frame.shape[0], int(y + h + pad_y))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    patch = frame[y0:y1, x0:x1]
    return to_gray(patch)


def to_gray(patch):
    """BGR / 已是灰度 → 灰度。**不除 255**（见文件头第 1 条）。"""
    if patch is None:
        return None
    if patch.ndim == 2:
        return patch
    import cv2
    return cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)


def preprocess(patch, size=INPUT_SIZE):
    """灰度图 → `[1, 1, 64, 64]` float32 NCHW。**raw 0–255**。

    ★ 缩放用 `cv2.INTER_AREA`（缩小）—— 默认的 INTER_LINEAR 在缩小时
      会**丢采样**，一张大脸缩到 64×64 后细节抖得厉害。
    """
    import cv2
    import numpy as np

    if patch is None:
        return None
    g = to_gray(patch)
    if g is None or g.size == 0:
        return None
    # 64×64 的输入下，缩小时 INTER_AREA 是唯一不出摩尔纹的选择
    interp = cv2.INTER_AREA if (g.shape[0] > size[1] or g.shape[1] > size[0]) else cv2.INTER_LINEAR
    g = cv2.resize(g, size, interpolation=interp)
    return g.astype(np.float32).reshape(1, 1, size[1], size[0])


def softmax(logits):
    """logits → 概率（和恒为 1）。★ 这个模型吐的是 logits，必须过这一步。"""
    vals = [float(v) for v in logits]
    if not vals:
        return []
    m = max(vals)
    es = [exp(v - m) for v in vals]
    s = sum(es)
    return [e / s for e in es]


def pick(probs, labels=LABELS, min_top=MIN_TOP_PROB):
    """概率 → `{"label", "prob", "confident"}`；空输入返回 None。"""
    if not probs:
        return None
    i = max(range(len(probs)), key=lambda k: probs[k])
    return {
        "label": labels[i] if i < len(labels) else str(i),
        "prob": float(probs[i]),
        "confident": float(probs[i]) >= min_top,
    }


# ─────────────── 推理 ───────────────

class EmotionClassifier:
    """一帧图（或一张裁好的脸）→ 8 类概率。**懒加载、只加载一次、失败后粘住**

    Args:
        model_path: ONNX 路径，默认取项目的 D 盘目录（`paths.EMOTION_ONNX`）
        threads: onnxruntime 的 intra-op 线程数。默认 1 —— 它和 LLM 抢同一个 CPU，
            而这个模型小到多线程的调度开销比算本身还大
    """

    def __init__(self, model_path=None, threads=1, warmup=True):
        self.threads = int(threads)
        self.warmup = bool(warmup)
        if model_path is None:
            from src import paths
            model_path = paths.EMOTION_ONNX
        self.model_path = str(model_path)

        self._sess = None
        self._error = None

    @property
    def loaded(self) -> bool:
        return self._sess is not None

    @property
    def error(self):
        """上次加载失败的原因（没失败过就是 None）。"""
        return self._error

    def session(self):
        """底层的 onnxruntime session，按需加载。

        ★ `onnxruntime` 在**函数里** import —— 它拖 numpy 与一堆本地库，
          而这个模块的纯函数部分（`can_judge` / `softmax`）必须能零依赖地
          被测试和 diag 调用。
        """
        if self._sess is not None:
            return self._sess
        if self._error:
            raise RuntimeError(self._error)
        try:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = self.threads
            so.inter_op_num_threads = 1
            self._sess = ort.InferenceSession(
                self.model_path, sess_options=so,
                providers=["CPUExecutionProvider"],   # 显存全留给 LLM
            )
        except Exception as e:                         # noqa: BLE001 —— 要的就是粘住
            self._error = f"表情模型加载失败：{type(e).__name__}: {e}"
            raise RuntimeError(self._error) from e
        if self.warmup:
            self._warmup()
        return self._sess

    def _warmup(self):
        """拿一张纯灰图先跑一次（第一次跑含 session 初始化，慢一个量级）。

        失败不重要（模型大概率还是好的），所以吞掉。
        """
        try:
            import numpy as np
            self._sess.run(None, {self._input_name: np.zeros((1, 1, 64, 64), np.float32)})
        except Exception:                              # noqa: BLE001
            pass

    @property
    def _input_name(self):
        return self._sess.get_inputs()[0].name

    def probs(self, patch):
        """灰度图（或 BGR 裁脸）→ 8 个概率。**不做 `can_judge` 那层闸门**
        —— 闸门是调用方的事，这里只管算。"""
        x = preprocess(patch)
        if x is None:
            return None
        sess = self.session()
        out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        return softmax(list(out.reshape(-1)))

    def predict(self, patch, labels=LABELS, min_top=MIN_TOP_PROB):
        """同上，但直接给 `{"label", "prob", "confident"}`。"""
        return pick(self.probs(patch), labels=labels, min_top=min_top)

    def classify(self, frame, face_box, frame_w=None, facing=None):
        """整帧 + 脸框 → 结论。**闸门在里面**：判不了就是 None。

        Returns:
            `{"label", "prob", "confident"}` 或 None（判不了 / 模型起不来）。
        """
        ok, _ = can_judge(face_box, frame_w=frame_w, facing=facing)
        if not ok:
            return None
        return self.predict(crop_face(frame, face_box))
