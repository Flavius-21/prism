"""视觉的厚逻辑 —— 与 `src/audio/` 对称的那一半

切法与 `src/audio/`（听觉）、`src/web/`（web_ui）同理：`src/modules/` 里只放
**有 start()/stop() 的常驻体**（这条规矩写在 `base.py` 里），而"把一帧图变成
框和嵌入"不该混进去。

| 文件 | 职责 | 能不能独立 import |
|---|---|---|
| `face_engine.py` | FaceEngine —— insightface 包装，一张图 → 框 + 嵌入 | 需要 onnxruntime + insightface |
| `face_flow.py` | 照片录入那条路 —— 上传→缓存→点选→入库（**独立录入程序用**） | 会 import 记忆库（要写人） |

★★ **`src/vision/`（这个包）与 `src/modules/vision.py`（那个模块）是两个东西**，
名字撞了是历史原因（听觉那边叫 `hearing`，就没撞）。记住这条分界：

    src/modules/vision.py   —— 常驻体。有自己的配置、摄像头、常驻循环、
                               事件判定，**并直接写记忆库**。
    src/vision/face_engine.py —— 算法。**不碰库、不碰配置、不碰设备、不碰线程**。

要做的只是"从一张照片里取人脸特征"时，用这个包 —— 因为
`import src.modules.vision` 会顺带打开并迁移真实数据库、建两个用不上的单例、
改 5 个环境变量。反过来，常驻循环要用这个包 **是应该的**：
`vision.py` 的 `_load_model()` 现在就委托给 `FaceEngine.app()`，
于是"`sess_options` 漏传导致 `vision.threads` 从未生效"那个 bug 只修一处。
"""
