"""视觉工具 - 给 LLM 的门面（薄层）

## 工具薄，模块厚

这里**只做三件事**：转参数、调 `src/modules/vision.py` 的单例、把结果
整理成中文。**不加载模型、不开摄像头。**

初版这个文件不是这样：它自己 `cv2.VideoCapture()`、自己
`FaceAnalysis(name="buffalo_l", ctx_id=0)`、自己往
`data/faces/known_faces.pkl` 里 pickle 人脸。三个问题都是致命的：

  1. **每次调用重新加载模型** —— buffalo_l 加载要 1-2 秒，而它每次
     `face_identify` 都新建一个 FaceAnalysis
  2. **`ctx_id=0` 静默抢显存** —— 显存是留给 qwen3.5:9b 的，而它不报错
  3. **和常驻循环抢摄像头句柄** —— 同一进程里两个 VideoCapture 争同一个
     设备，表现是间歇性的「摄像头读取失败」，极难复现

现在这些活全在模块里干一次，工具只负责转达。

## 为什么砍掉了 face_detect / face_identify / motion_detect

常驻巡检之后，这三个问题的答案**已经持续写进记忆了**：

  · 「画面里有几张脸」→ `who_is_home` / 到访记录
  · 「这个人是谁」    → `who_is_home` / `find_person`
  · 「现在有动静吗」  → `query_events` 里的 `motion_detected`

留着它们不是"多一个能力"，而是**多一次选错的机会** —— 用户问「谁在家」，
模型可能去调 `face_detect` 拿到"检测到 1 张人脸"，然后回答"家里有 1 个人"。
这个答案是错的（有脸 ≠ 是家里的人），但它看起来很像对的，不会报错。

这是用户最高准则的直接应用：**不要让模型在几个语义重叠的工具之间做选择。**

## 为什么 face_register 要求模块开着，object_detect 不要求

不是随手定的，是能力来源不同：

  · 人脸识别要的是**人脸编码器**（insightface），它由模块在 `start()` 时
    加载并常驻。模块关着就没有编码器，现加载一个等于把上面那个坑重踩一遍
  · 物体检测要的是 **YOLO**，它本来就在第一次调用时懒加载（模块里也是这么做的），
    和模块开不开没有关系，只需要一帧画面 —— 而帧可以临时借（`camera.borrow()`）

所以「视觉模块关着，用户说拍张照 / 看看桌上有什么」仍然能工作，这符合
摄像头服务的设计（见 `modules/camera.py` 的 borrow）。
"""

from src.memory.store import store
from src.modules.camera import camera
from src.modules.manager import manager
from src.modules.vision import vision
from src.tools.registry import registry

#: YOLO 只认 COCO 80 类，这里给常见的配上中文。
#: 不配的话模型看到 "cup" 会自己翻译，翻得对不对全看运气；
#: 而配了之后，「桌上有什么」这种问题才能被正确回答。
_CN_NAMES = {
    "person": "人", "bicycle": "自行车", "car": "汽车", "motorcycle": "摩托车",
    "bus": "公交车", "truck": "卡车", "traffic light": "红绿灯",
    "bench": "长凳", "bird": "鸟", "cat": "猫", "dog": "狗", "horse": "马",
    "backpack": "背包", "umbrella": "雨伞", "handbag": "手提包", "suitcase": "行李箱",
    "bottle": "瓶子", "wine glass": "酒杯", "cup": "杯子", "fork": "叉子",
    "knife": "刀", "spoon": "勺子", "bowl": "碗", "banana": "香蕉",
    "apple": "苹果", "sandwich": "三明治", "orange": "橙子", "broccoli": "西兰花",
    "carrot": "胡萝卜", "pizza": "披萨", "cake": "蛋糕", "chair": "椅子",
    "couch": "沙发", "potted plant": "盆栽", "bed": "床", "dining table": "餐桌",
    "toilet": "马桶", "tv": "电视", "laptop": "笔记本电脑", "mouse": "鼠标",
    "remote": "遥控器", "keyboard": "键盘", "cell phone": "手机",
    "microwave": "微波炉", "oven": "烤箱", "toaster": "烤面包机",
    "sink": "水槽", "refrigerator": "冰箱", "book": "书", "clock": "钟",
    "vase": "花瓶", "scissors": "剪刀", "teddy bear": "玩偶",
    "hair drier": "吹风机", "toothbrush": "牙刷",
}

_MODULE_OFF = (
    "视觉模块当前没有开启，我此刻看不到任何画面，不能凭空回答。"
    "需要用命令行执行 /modules on vision，或在网页侧边栏把 vision 打开。"
)


def camera_status() -> dict:
    """视觉能力自检：现在能不能看到画面、看到的是谁

    存在的理由不是"多一个信息"，而是**堵住模型编造的漏洞**。
    用户问「你能看到我吗」，若模块关着，模型没有工具可查就只能照 system
    prompt 里的设定硬答"我能看到你" —— 用户会以为摄像头开着。
    有了这个工具，模型查得到"没开"，才能诚实地说"没开"。

    它很便宜：纯读状态，不碰摄像头、不加载模型。所以模块关着也照样能调。
    """
    enabled = manager.is_enabled("vision")
    running = vision.running
    cam = camera.status()

    people = store.list_people()
    with_face = [p for p in people if p.get("has_face")]

    present = list(vision.status().get("present") or []) if running else []

    if not running:
        note = ("视觉模块没有开启，我现在看不到画面，也不知道有谁在。"
                "这需要用户打开 vision 模块。")
    elif cam["state"] == "live":
        note = (f"正在看。画面里此刻有 {len(present)} 个人"
                + (f"：{'、'.join(present)}" if present else "（是空的）"))
    elif cam["state"] == "lost":
        note = ("视觉模块在跑，但摄像头读不到画面（可能被别的程序占用或没插好），"
                "此刻看不到任何东西。")
    else:
        note = "视觉模块在跑，但摄像头还没出帧，暂时看不到。"

    return {
        "vision_module": "running" if running else "stopped",
        "vision_enabled": enabled,
        "camera": cam["state"],
        "resolution": cam["resolution"],
        "fps": cam["fps"],
        "registered_people": len(people),
        "registered_with_face": len(with_face),
        "people_in_frame": present,
        "note": note,
    }


def face_register(name: str) -> dict:
    """录入一张人脸。连拍多张取平均，画面里多人时取最大的那张。

    Args:
        name: 这个人叫什么。用用户平时叫他的称呼（"妈妈"比"张某"好），
              因为这个称呼会出现在之后所有的到访记录里。

    Returns:
        {"status": "ok"/"error", "message": ...}
    """
    if not vision.running:
        return {"status": "error", "message": _MODULE_OFF}
    return vision.register_face(name)


def object_detect(confidence: float = 0.5) -> dict:
    """识别画面里的常见物体

    Args:
        confidence: 置信度阈值 0-1。默认 0.5。调低会多认但容易认错，
                    用户抱怨"没认出来"时可以调到 0.3。

    Returns:
        {"objects": [{"class": 中文名, "class_en": 英文名,
                      "confidence": 分数, "bbox": [x,y,w,h]}], "count": 个数}
    """
    # 有常驻服务就用它的帧（零额外开销）；没有就临时借一次
    # （模块关着时也要能用，否则「拍张照看看桌上有什么」就废了）
    if camera.running:
        _, frame = camera.get_frame()
    else:
        with camera.borrow() as borrowed:
            frame = borrowed

    if frame is None:
        return {"error": "拿不到摄像头画面。可能是摄像头没插好、被别的程序占用，"
                         "或者视觉模块没开且临时借用也失败了。"}

    try:
        raw = vision.detect_objects(frame, confidence=confidence)
    except FileNotFoundError as e:
        return {"error": f"物体检测模型缺失：{e}"}
    except ImportError:
        return {"error": "需要安装 ultralytics：pip install ultralytics"}

    objects = [
        {
            "class": _CN_NAMES.get(o["class_en"], o["class_en"]),
            "class_en": o["class_en"],
            "confidence": o["confidence"],
            "bbox": [round(v) for v in o["bbox"]],
        }
        for o in raw
    ]
    return {"objects": objects, "count": len(objects)}


# ─── 注册工具 ───

registry.register(
    name="camera_status",
    description=(
        "查视觉模块现在是什么状态：摄像头开没开、能不能看到画面、"
        "画面里有几个人、已登记几人。"
        "**当用户问「你能看到我吗」「现在谁在」「摄像头开着吗」时，先调这个。**"
        "如果返回 vision_module 是 stopped，就如实告诉用户你看不到，"
        "不要凭想象回答 —— 那时候确实什么都不知道。"
    ),
    func=camera_status,
    parameters={},
)

registry.register(
    name="face_register",
    description=(
        "给一个人登记人脸，之后就能认出他。"
        "**调用前要先提醒对方正对镜头、光线充足**，然后立刻调用。"
        "它会连拍 5 张取平均（约 2 秒），所以调用后请说「请保持 2 秒不动」。"
        "画面里有多人时它会自动取离镜头最近的那张脸。"
        "模块没开时会返回失败，这时应该说「视觉模块没开」，"
        "并提示用户执行 /modules on vision。"
    ),
    func=face_register,
    parameters={
        "name": {
            "type": "str",
            "description": "这个人叫什么。用用户平时对他的称呼（如「妈妈」「小王」），"
                           "这个称呼会出现在之后所有到访记录里，所以别写成「用户家人」这种泛称。",
        },
    },
)

registry.register(
    name="object_detect",
    description=(
        "识别画面里的常见物体，返回中文类别名和位置。"
        "能认的是 COCO 那 80 类，常见的例如："
        "人、杯子、瓶子、笔记本电脑、手机、键盘、鼠标、书、椅子、"
        "沙发、床、电视、遥控器、背包、雨伞、盆栽、时钟、剪刀、"
        "碗、叉子、勺子、香蕉、苹果、蛋糕、冰箱、微波炉、猫、狗。"
        "**它只认这 80 类**：问「我的钥匙在哪」「桌上有没有充电线」"
        "这类问题它答不了（钥匙和充电线不在 COCO 里），"
        "这时候要如实说「这个我认不出来」，不要拿别的类别硬凑。"
    ),
    func=object_detect,
    parameters={
        "confidence": {
            "type": "float",
            "description": "置信度阈值 0-1，默认 0.5。"
                           "用户说「没认出来」时可以调到 0.3 让它更敏感（但更容易认错）。",
        },
    },
)
