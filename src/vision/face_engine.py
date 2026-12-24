"""人脸引擎 —— 一帧图 → 检测框 + 嵌入。**纯粹的感知，不认识"谁"**

## 为什么要从 `src/modules/vision.py` 里分出来

`src/modules/vision.py` 是**一个常驻模块**：它有配置、有摄像头、有常驻循环、
有事件判定、还直接写记忆库。要从一个照片文件里取人脸特征，只需要它最里面
那一小块 —— 而 `import src.modules.vision` 会顺带**打开并迁移真实数据库、
建两个用不上的单例、改 5 个环境变量**（模块顶层的副作用，见 `vision.py` 的文件头）。

⇒ 这个文件只做三件事，都是**纯的**：
    `detect(frame)`    → 框与嵌入       （不碰库、不碰配置、不碰设备）
    `inspect_bytes(b)` → 尺寸 + 归一化框（照片录入那条路要的东西）
    `app()`            → 底层 FaceAnalysis（给 `test_face.py` 验 providers 用）

★ **这里没有"缓存"、没有"选哪张脸"、没有"要不要入库"** —— 那些是
  `src/face_flow.py` 的事。这个文件的边界是"给一张图，说出图上有什么"。

**它不认识"谁"** —— 拿嵌入去查库、去比对、去判模糊带，全在调用方。
理由和 `vision.py` 把 `analyze()` 拆成纯函数是同一条：判定逻辑与识别逻辑分开，
测试时可以直接喂图，不用起摄像头、不用起线程、不用起库。

## 三个参数必须显式写死，每一个都会静默出错

· `root=` —— insightface 2.0 的 root 是**普通默认参数**，不读
  `INSIGHTFACE_HOME` 环境变量。不传就落 `C:\\Users\\<用户>\\.insightface`
  （C 盘只剩 12GB，这条是硬约束）。
· `providers=["CPUExecutionProvider"]` —— 装了 onnxruntime-gpu 的话它默认抓
  CUDA；本项目要把显存全留给 qwen3.5:9b。
· `ctx_id=-1` —— 默认是 0（GPU 设备 0）。**这个不会报错**，只会悄悄占显存，
  表现是 LLM 变慢而没人知道为什么。

## ★ 顺手修掉的一个真 bug：`sess_options` 从来没被传进去

搬迁前 `vision.py` 里是这么写的：

    so = ort.SessionOptions()
    so.intra_op_num_threads = int(self._cfg["threads"])
    so.inter_op_num_threads = 1
    app = FaceAnalysis(name=..., root=..., providers=[...])   # ← so 没传！

`so` 建完就扔了，**`vision.threads` 这个配置项从来没生效过**。
而 insightface 是收这个参数的（`insightface/app/face_analysis.py` 里
`sess_options=kwargs.get("sess_options")` 一路传给每个子模型），
所以这不是"库不支持"，是纯粹的漏传。后果：onnxruntime 按默认线程数跑满 CPU，
把同机的 Ollama 拖慢 —— 正是那条注释想避免的事。
"""

import threading

from src.paths import INSIGHTFACE_ROOT

#: 检测框的默认输入尺寸。320 是速度与召回的折中（1200 帧率会掉一半）
DEFAULT_DET_SIZE = (320, 320)


class FaceEngine:
    """人脸检测 + 嵌入。**懒加载、只加载一次、失败后粘住**

    Args:
        model: insightface 的模型包名（`buffalo_s`）
        root: 模型根目录。**必须显式给**，默认取项目的 D 盘目录
        det_size: 检测输入尺寸
        threads: onnxruntime 的 intra-op 线程数（**现在真的生效了**）
        providers: 执行后端。默认 CPU —— 见文件头
        ctx_id: -1 = CPU。**不要改成 0**
        warmup: 是否用纯黑图先跑一次。见 `_warmup()`
    """

    def __init__(self, model="buffalo_s", root=None, det_size=DEFAULT_DET_SIZE,
                 threads=2, providers=("CPUExecutionProvider",), ctx_id=-1,
                 warmup=True):
        self.model = str(model)
        self.root = str(root if root is not None else INSIGHTFACE_ROOT)
        self.det_size = tuple(det_size)
        self.threads = int(threads)
        self.providers = list(providers)
        self.ctx_id = int(ctx_id)
        self.warmup = bool(warmup)

        self._app = None
        self._error = None
        self._lock = threading.Lock()

    # ─────────────── 加载 ───────────────

    @property
    def loaded(self) -> bool:
        return self._app is not None

    @property
    def error(self):
        """上次加载失败的原因（没失败过就是 None）。给界面显示用 ——
        "模型起不来"和"这张图里没有人脸"必须能分辨。"""
        return self._error

    def app(self):
        """返回底层的 `FaceAnalysis`，按需加载。

        ★ 仍然公开它，是因为 `scripts/test_face.py` 要拿
          `app.models` 逐个查 `session.get_providers()` —— 那条断言
          （"所有子模型都跑在 CPU"）是"显存全留给 LLM"的守卫，
          比这个类的封装边界重要。
        """
        with self._lock:
            if self._app is not None:
                return self._app
            if self._error:
                raise RuntimeError(self._error)

            try:
                import onnxruntime as ort
                from insightface.app import FaceAnalysis

                # ★ 这个 so 一定要传下去 —— 它以前就是漏在这一步
                so = ort.SessionOptions()
                so.intra_op_num_threads = self.threads
                so.inter_op_num_threads = 1

                app = FaceAnalysis(
                    name=self.model,
                    root=self.root,
                    providers=self.providers,
                    sess_options=so,
                )
                app.prepare(ctx_id=self.ctx_id, det_size=self.det_size)

                if self.warmup:
                    self._warmup(app)

                self._app = app
                return app

            except Exception as e:                      # noqa: BLE001
                # 粘住：失败过一次就不再重试。反复重试会让界面卡住，
                # 而且缺模型/缺依赖这类原因重试一万次也还是那个原因。
                #
                # ★ 这里**统一包一层**再抛，而不是把原异常直接抛出去。
                #   原代码（vision.py 里）是 `self._error = ...` 然后
                #   `raise` —— 于是第一次抛的是 insightface 的原异常，
                #   第二次抛的是 `RuntimeError(self._error)`，而
                #   `self._error` 里**已经带了类型前缀**，用户看到的就成了
                #   「RuntimeError: RuntimeError: Failed downloading...」。
                #   统一之后，两次的 str() 逐字符相同，界面也不会重复。
                self._error = f"{type(e).__name__}: {e}"
                raise RuntimeError(self._error) from e

    def _warmup(self, app):
        """拿纯黑图先跑一次。

        不做的话**第一次真实检测**会慢到像卡死（要建 session、分配内存），
        而用户正好在那一刻盯着屏幕。这也是"冷启动重"这个已知问题的对策：
        在后台线程里先把它跑掉。
        """
        import numpy as np
        app.get(np.zeros((480, 640, 3), dtype="uint8"))

    # ─────────────── 检测 ───────────────

    def detect(self, frame):
        """一帧 → 检测结果列表。**纯的**：不查库、不比对、不写事件。

        Returns:
            [{"bbox": [x, y, w, h],        # 左上角 + 宽高
              "score": 检测分数,
              "embedding": np.ndarray 或 None}, ...]

        ★ `embedding` 是 insightface 的**原始输出，没有归一化**
          （`arcface_onnx.get_feat` 直接返回网络输出，是 `compute_sim`
          在比较时才除范数）。要比余弦无所谓 —— 余弦自带归一化。
          但**要取多张的平均就得先各自归一化**，否则是按范数加权，
          见 `src.vectors.mean_unit_vectors`。
        """
        app = self.app()
        out = []
        for f in app.get(frame):
            x1, y1, x2, y2 = (float(v) for v in f.bbox)
            out.append({
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": float(getattr(f, "det_score", 0.0)),
                "embedding": getattr(f, "embedding", None),
            })
        return out

    def _imdecode(self, data):
        """字节 → BGR 图。**全项目唯一一处 `cv2.imdecode`**（有断言钉着）。

        ★ **字节直接进内存，不落盘** —— 从内存缓冲解码，全程没有临时文件。
          照片的原件只在内存里活几秒，用户要的"处理完即删"在这里是
          "从来没写过"。（曾经考虑过用 `UploadFile`，那条路会 spool 到
          C 盘 TEMP。）

        ★ 单独抽出来是因为**尺寸和框必须来自同一次解码**。照片上的
          归一化坐标是 `x / width`，而 `width` 只有解码的人才知道；
          如果让浏览器去读 `img.naturalWidth` 来算分母，两边一旦不一致
          （EXIF 方向：`cv2.imdecode` 会按它转正，而不同浏览器对
          `naturalWidth` 给的是转正前还是转正后的值并不一致），
          **框会整体错位，而图看上去完全正常** —— 这正是最难发现的那种。

        Raises:
            ValueError: 不是能解码的图片（空字节、截断、非图片格式）
        """
        import cv2
        import numpy as np

        buf = np.frombuffer(data, dtype=np.uint8)
        if buf.size == 0:
            raise ValueError("这是个空文件，里面没有图片数据")
        try:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        except cv2.error as e:
            # ★ cv2 对"根本不是图片"的输入是**抛 `cv2.error`**，不是返回 None
            #   —— 实测过：空缓冲、随机字节、截断的 PNG 都会走这一支。
            #   只写 `if img is None` 是兜不住的（那一条只覆盖"能识别出
            #   容器但解不出内容"的少数情形）。
            #   统一成 ValueError：对调用方来说 cv2.error 是实现细节，
            #   而"这是图片的问题"才是它能据以行动的信息。
            raise ValueError(f"这不是一张能解码的图片：{e}") from e
        if img is None:
            raise ValueError("这不是一张能解码的图片（格式不支持，或文件损坏了）")
        return img

    def detect_bytes(self, data):
        """一张图片的字节 → 检测结果列表（框是**像素**坐标）。

        Raises:
            ValueError: 不是能解码的图片
        """
        return self.detect(self._imdecode(data))

    def inspect_bytes(self, data):
        """一张图片的字节 → 原图尺寸 + 每张脸的**归一化**框与嵌入。

        这是「照片录入」那条路的入口：前端要拿到能直接按比例画到
        `<img>` 上的框，而判定"用户点的是第几张脸"要有一个**稳定的序号**。

        Returns:
            {"width": W, "height": H,
             "faces": [{"index": 0,                 # 从 0 数，就是列表位置
                        "bbox": [x, y, w, h],       # **已除以 W/H**，0..1
                        "score": 检测分数,
                        "embedding": np.ndarray 或 None}, ...]}

        ★ 归一化在这里做、用同一个 `img` 的尺寸做 —— 理由见 `_imdecode()`。
        ★ `embedding` 仍然是**未归一化**的原始输出（与 `detect()` 一致）；
          缓存与合并的规矩见 `src/vectors.mean_unit_vectors`。
        """
        img = self._imdecode(data)
        h, w = img.shape[:2]
        faces = []
        for i, f in enumerate(self.detect(img)):
            x, y, bw, bh = f["bbox"]
            faces.append({
                "index": i,
                "bbox": [x / w, y / h, bw / w, bh / h],
                "score": f["score"],
                "embedding": f["embedding"],
            })
        return {"width": int(w), "height": int(h), "faces": faces}
