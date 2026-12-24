"""路径与外部模型位置 - 集中定义，禁止其他文件再写裸相对路径

为什么要单独一个模块：

1. **PROJECT_ROOT 曾在 4 个文件里各自定义一遍**。任何一处算错层数，数据就落到
   别的地方去了，而且是静默的。集中一处才可能对。

2. **相对路径依赖「当前工作目录」**，而 CWD 随启动方式变化 ——
   `python main.py` 和 `python scripts/test_face.py` 的 CWD 不同，
   同一个 `data/snapshots` 会指向两个目录。所以模型、快照一律走绝对路径。

3. **C 盘只剩约 10GB**，这是系统级风险。下面这笔 `_divert_caches()` 是真正的
   防线，理由见它的注释 —— 它比 setx 更重要。
"""

import os
from pathlib import Path

# ─────────────── 项目内路径（跟着代码走）───────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CONFIG_DIR = PROJECT_ROOT / "config"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

SNAPSHOT_DIR = DATA_DIR / "snapshots"
AUDIO_DIR = DATA_DIR / "audio"
MODULES_STATE = DATA_DIR / "modules.json"

#: 听觉模块的**用户运行时偏好**（目前只有一项：回答要不要念出来）。
#:
#: ★ 为什么不放 `config/default.yaml`：那个文件里每个键都带着「为什么是这个值」
#:   的注释，那是这个项目最值钱的东西之一；而"用户此刻选了语音还是纯文字"
#:   是**运行时偏好**，不是设计常量。`modules.json` 与 `web.enabled` 已经把
#:   这条分工立好了 —— 配置写默认值和理由，`data/` 写用户当前选了什么。
#:   往配置里塞它还会逼出一个通用的"行级手术写配置"工具，
#:   而 `wake.rewrite_config_line` 那套被 `test_wake_words.py` 111 条断言钉着，
#:   为一个开关去动它不划算。
HEARING_PREFS = DATA_DIR / "hearing.json"

#: 视觉模块的用户运行时偏好（目前只有一项：头框上要不要跟着显示线索）。
#:
#: ★ 与 `HEARING_PREFS` **同一个理由、不同一个文件** —— 一模块一个文件，
#:   谁也不去动别人的键。读写都在 `src/prefs.py`（那里只有一份实现）。
VISION_PREFS = DATA_DIR / "vision.json"

#: 我们自己产生的临时文件（诊断夹具、合成的测试音频）的落点。
#:
#: **为什么不用 tempfile.gettempdir()：** 那是 C 盘的
#: `C:\Users\<用户>\AppData\Local\Temp`，而本项目的硬规则是「不许往 C 盘写东西」。
#: 2026-09-13 实测踩到：`scripts/check_audio_env.py` 与
#: `scripts/test_hearing_events.py` 用 SAPI 合成的两个 wav 夹具就落在那里，
#: 各 224KB —— 量很小，但它违反的是项目自己那条规则，而且更糟：
#: **审计脚本的「C 盘泄漏」那一节会被审计脚本自己写的文件触发**。
#: 一个被自己触发的警报比没有警报更糟 —— 它会训练人忽略红色。
#:
#: 注意这里**只影响我们自己的文件**，不去改进程的 TEMP/TMP 环境变量：
#: 那是全局的，改掉会连累这台机器上别的程序（与 _divert_caches 只管
#: 我们自己这几个库的缓存是两回事）。
TMP_DIR = DATA_DIR / "tmp"

#: 启动器（launch.py）的崩溃日志。双击启动时控制台窗口会随进程一起消失，
#: 报错一闪而过，所以必须有落盘的地方 —— 见 launch.py 文件头第 3 条
LOG_DIR = DATA_DIR / "logs"

CONFIG_FILE = CONFIG_DIR / "default.yaml"


# ─────────────── 外部模型路径（在 D 盘，绝不能落 C 盘）───────────────

#: 所有 AI 权重的根目录。可用环境变量覆盖，便于换机器。
MODELS_DIR = Path(os.environ.get("PMA_MODELS_DIR", "D:/ai-models"))

#: insightface 的 root。FaceAnalysis 会在它下面找 models/<name>/
#: 注意：insightface 2.0 **不读 INSIGHTFACE_HOME**，那个变量是无效的，
#: 必须显式把这个值传给 FaceAnalysis(root=...)。别指望环境变量。
INSIGHTFACE_ROOT = MODELS_DIR / "insightface"

#: YOLO 权重文件的绝对路径。ultralytics 的 YOLO("yolov8n.pt") 若只给文件名，
#: 它会先在 CWD 找、找不到再下载，两个落点都不可控。
YOLO_WEIGHTS = MODELS_DIR / "ultralytics" / "weights" / "yolov8n.pt"

#: 人体姿态权重（yolov8n-pose，6.8MB）。用在行为分析的第二条线程上。
#:
#: ★ 为什么不是「用 insightface 那 5 个关键点就够了」：那 5 个点是**脸部**的
#:   （双眼/鼻/双嘴角），只能回答"头朝哪边"。判断"蹲下""举手""整个人倒地"
#:   需要**全身**关键点，那是另一个模型。两者互补，不是替代。
POSE_WEIGHTS = MODELS_DIR / "ultralytics" / "weights" / "yolov8n-pose.pt"

#: YOLO-World 开放词表检测权重，**已烘焙好自定义词表的那一份**（运行时用这个）。
#:
#: ★ 为什么是"烘焙"而不是运行时 set_classes：
#:   `WorldModel.set_classes()` 会 import CLIP 把词编码成 `txt_feats` 张量，
#:   而上游 `ultralytics/nn/text_model.py` 顶层那句 `import clip` 失败时会
#:   去 `git+https://github.com/ultralytics/CLIP.git` 装 —— **这台机器 github 不通**。
#:   烘焙把 CLIP 的输出固化成权重里的一个张量，运行时**彻底不碰 CLIP**
#:   （上游 set_classes 的 docstring 原文就写着 "so that model could do
#:   offline-inference without clip model"）。词表见 `src/vision/vocab.py`。
WORLD_WEIGHTS = MODELS_DIR / "ultralytics" / "weights" / "yolov8s-worldv2-pma.pt"

#: 上面那份的**原料**（上游原版，内置 COCO 80 词表），只在重新烘焙时读。
#:
#: ★ 两个常量分开而不是"烘焙时覆盖原文件"：原版是可以从 hf-mirror 再下的，
#:   而烘焙产物**不能**——它依赖当时那份词表和那个 CLIP 权重。覆盖掉原版
#:   等于把"这个词表是怎么来的"这件事的唯一物证删了。
WORLD_BASE_WEIGHTS = MODELS_DIR / "ultralytics" / "weights" / "yolov8s-worldv2.pt"

#: FER+ 表情分类 ONNX（35,040,571 字节，sha256 a2a2ba6a…）。
#:
#: ★ 它只是**低置信度辅助**：FER+ 是 2016 年的数据集、2018 年的模型，
#:   真实场景准确率远低于论文数字。界面上它必须与姿态线索**分两行、分开标注来源**，
#:   且绝不能单独驱动任何风险等级。
EMOTION_ONNX = MODELS_DIR / "emotion" / "emotion-ferplus-8.onnx"

#: Silero VAD 的 onnx 模型。**只下这一个 .onnx 文件，不装 pip 的 silero-vad 包** ——
#: 那个包硬依赖 torchaudio，而本机是 CPU-only torch，装了纯属白占几百 MB。
#: 模型本身只有 2.2MB，onnxruntime 早就装好了，直接喂给它就行。
SILERO_VAD_ONNX = MODELS_DIR / "silero" / "silero_vad.onnx"

#: 声纹（说话人识别）模型的存放目录。具体选哪个模型由 config 的
#: hearing.voiceprint_model 指定 —— 选型要拿真人录音实测才定得下来。
VOICEPRINT_DIR = MODELS_DIR / "voiceprint"

#: faster-whisper 模型的存放根目录。
#:
#: **必须是本地目录路径，绝不能给 "Systran/faster-whisper-base" 这种仓库名。**
#: faster-whisper 收到仓库名会转交 huggingface_hub 去下载，落点由 HF_HOME 决定
#: （见 _divert_caches）—— 而 HF_HOME 只在真的 import 过 src.paths 的进程里才设得住。
#: C 盘上那个 %USERPROFILE%\.cache\huggingface 就是这条路的默认落点，它现在虽然
#: 是空的，却是个上了膛的雷。给本地路径则完全不碰网络，「模型在哪」没有第二种可能。
WHISPER_DIR = MODELS_DIR / "whisper"


def _divert_caches() -> None:
    """把第三方库的缓存目录导流到 D 盘

    必须在任何 cv2 / matplotlib / ultralytics / torch 被 import **之前**调用。

    为什么不能只靠 setx：
        实测发现 setx 设的用户级变量，**已运行的进程读不到**（只对新进程生效）。
        如果用户从一个旧终端启动 agent，matplotlib 照样会往
        C:\\Users\\<用户>\\.matplotlib 写字体缓存 —— 它跟视觉功能没直接关系，
        只是躺在 ultralytics 的依赖树里，一被 import 就写。
        所以这里用 setdefault 在进程内兜底，setx 降级为第二道保险。

    用 setdefault 而不是直接赋值：用户显式设过的值优先，不覆盖。
    """
    for var, subdir in (
        ("MPLCONFIGDIR", "matplotlib"),    # matplotlib 字体缓存，最易漏的一条
        ("YOLO_CONFIG_DIR", "ultralytics"),  # ultralytics 设置与权重下载落点
        ("TORCH_HOME", "torch"),           # torch hub 预训练权重
        ("HF_HOME", "huggingface"),        # faster-whisper 的模型下载落点
        ("PIP_CACHE_DIR", "pip-cache"),
    ):
        if not os.environ.get(var):
            os.environ[var] = str(MODELS_DIR / subdir)


_divert_caches()


def ensure_dirs() -> None:
    """建好运行期要用的目录。可安全反复调用。"""
    for d in (DATA_DIR, SNAPSHOT_DIR, AUDIO_DIR, LOG_DIR, TMP_DIR):
        d.mkdir(parents=True, exist_ok=True)
