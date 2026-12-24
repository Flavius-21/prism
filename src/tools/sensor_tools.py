"""传感器工具 - 摄像头、麦克风等硬件采集

三条约定，都是踩过才写下的：

1. **顶层不 import cv2。**
   原来第一行就是 `import cv2`，于是没装视觉栈时整个模块 import 失败 ——
   连带把只需要 pyaudio 的 mic_record / speech_to_text 一起拖垮，
   那两个工具根本注册不上。现在 cv2 只在真正用到的函数里惰性 import。

2. **摄像头一律走 src.modules.camera 的单例。**
   注意理由**不是**「USB 摄像头是独占设备」—— 那条实测是错的（Windows
   的 DirectShow 默认不强制独占，两个进程能同时打开同一个摄像头）。
   真正的冲突在**进程内部**：视觉模块常驻开着时，这里若再自己
   `cv2.VideoCapture()`，两边抢的是同一进程里的同一个设备句柄 ——
   表现是间歇性的「摄像头读取失败」，时序一变就复现不了。所以：
     - 服务在跑 → 直接用它的帧（更快，且不冲突）
     - 服务没跑 → 一次性借用，惰性打开、用完就关
       （视觉模块关着时，用户说「拍张照」仍然要能用）

3. **没有 motion_detect 工具了（已删除）。**
   它的答案持续写进 `motion_detected` 事件里，留着是**多一条答错的路**：
   用户问「妈妈回来了吗」，模型调它拿到「有运动」，然后回答「可能回来了」——
   这个答案看起来很像对的，不会报错，但它是错的（有运动 ≠ 是人 ≠ 是妈妈）。
   运动判断现在只作为视觉模块内部的信号存在（"有运动但没脸"才记一条事件）。
"""

import wave
from datetime import datetime

from src.config import get_config
from src.modules.camera import camera
from src.modules.microphone import CHUNK
from src.paths import AUDIO_DIR, SNAPSHOT_DIR
from src.tools.registry import registry

#: 给 mic_record 的每次调用发一个不重名的租约 owner。见那个函数里的说明。
_MIC_RECORD_SEQ = 0


def _unique_audio_path(timestamp: str):
    """给录音挑一个不会撞的文件名。

    ★ 时间戳只到秒，同一秒内录两次会**静默覆盖**前一个文件 ——
    实测撞到过（连录两段 0.5 秒，目录里只多出一个文件）。覆盖是无声的：
    第二个调用照样返回 status=ok，第一个文件就这样没了。

    单独抽成函数是为了**能确定性地测**。原来它内联在 mic_record 里，
    只能靠"连录两次看路径是否相同"来验 —— 而两次调用一旦跨过整秒边界，
    即使 bug 还在也会通过。那条断言于是变成偶尔才响的警报，
    比没有更糟（它会训练人忽略红色）。
    """
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    path = AUDIO_DIR / f"{timestamp}.wav"
    if path.exists():
        for n in range(2, 100):
            cand = AUDIO_DIR / f"{timestamp}_{n}.wav"
            if not cand.exists():
                return cand
    return path


def _grab_frame(source, timeout=5.0):
    """取一帧。返回 (seq, frame, 来源)

    seq 为 None 表示这一帧来自一次性借用（不是常驻服务的批次号）。
    来源字符串进返回值，方便排查「这张照片是哪条路径拍的」。
    """
    if camera.running:
        seq, frame = camera.get_frame()
        if frame is None:
            # 刚启动、还没出帧，等一会儿。这里不能去 borrow ——
            # 服务正占着设备，借用必然失败
            seq, frame = camera.wait_for_frame(None, timeout=timeout)
        return seq, frame, "service"

    with camera.borrow(source) as frame:
        return None, frame, "borrow"


def camera_snapshot(source: int = 0, save: bool = True) -> dict:
    """拍一张照片

    Args:
        source: 摄像头索引，默认 0
        save: 是否保存到磁盘

    Returns:
        {"shape": 尺寸, "path": 保存路径, "timestamp": 时间, "status": "ok"}
    """
    seq, frame, origin = _grab_frame(source)

    if frame is None:
        return {"error": f"无法从摄像头 {source} 取到画面"
                         + ("（视觉模块已启用但尚未出帧）" if camera.running else "")}

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = None
    if save:
        import cv2

        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        path = str(SNAPSHOT_DIR / f"{timestamp}.jpg")
        cv2.imwrite(path, frame)

    return {
        "shape": list(frame.shape),
        "path": path,
        "timestamp": timestamp,
        "seq": seq,          # 服务模式下的帧序号；借用模式为 None
        "origin": origin,    # service / borrow
        "status": "ok",
    }


def mic_record(duration: float = 5.0, sample_rate: int = 16000) -> dict:
    """录一段音频存成 wav

    Args:
        duration: 录音时长(秒)，上限 60
        sample_rate: 采样率。**只支持 16000** —— 见下

    Returns:
        {"path": 保存路径, "duration": 实际时长, "sample_rate": 采样率, "status": "ok"}
    """
    # ★ 这里原来自己 `pyaudio.PyAudio()` + `open()` + `read()`。
    # 那不是"代码风格不统一"，是**同一个伤口第二次出现**：听觉模块常驻开着时，
    # 两边抢的是同一进程里的同一个设备句柄，表现是间歇性的「读到全零」，
    # 时序一变就复现不了。摄像头那轮已经栽过一次。
    # 现在走 microphone.lease() —— 临时录一段就是一个很快就关的租约，
    # **常驻路径与借用路径在代码里是同一条**，所以不存在"只有借用模式才有的 bug"。
    from src.modules.microphone import SAMPLE_RATE, microphone

    if int(sample_rate) != SAMPLE_RATE:
        # 不静默照做。设备层锁死在 16k（silero 只认 8k/16k、声纹与 Whisper 也都是
        # 16k），按 44100 录只会得到被系统重采样的音频，却把 wav 头写成 44100 ——
        # 一个**听起来正常、时间轴全错**的文件。宁可明确拒绝。
        return {"error": f"采样率只支持 {SAMPLE_RATE}Hz（听觉流水线的硬要求），"
                         f"收到 {sample_rate}。需要别的采样率请用音频编辑工具转换。"}

    duration = max(0.1, min(float(duration), 60.0))

    # 每次调用一个**独立的** owner —— 不能共用同一个名字：
    # `lease()` 对同一个 owner 是幂等的（返回同一份租约），那是为了防
    # "模块被 start 两次"，用在录音上会让两次调用抢同一个队列。
    global _MIC_RECORD_SEQ
    _MIC_RECORD_SEQ += 1
    owner = f"mic_record#{_MIC_RECORD_SEQ}"

    try:
        lease = microphone.lease(owner)
    except RuntimeError as e:
        return {"error": f"麦克风不可用：{e}"}

    need = int(duration * SAMPLE_RATE / CHUNK)
    frames = []
    short = 0
    try:
        for _ in range(need):
            pcm = lease.read_chunk(timeout=1.0)
            if pcm is None:
                short += 1
                if short >= 5:      # 连续 5 次超时（≈5 秒）就不再干等
                    break
                continue
            short = 0
            frames.append(pcm.tobytes())
    except RuntimeError as e:
        return {"error": f"录音中断：{e}"}
    finally:
        lease.close()

    if not frames:
        return {"error": "一帧都没录到 —— 检查麦克风是否被占用/静音"}

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = str(_unique_audio_path(timestamp))

    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)          # int16
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(b"".join(frames))

    actual = round(len(frames) * CHUNK / SAMPLE_RATE, 2)
    result = {
        "path": path,
        "duration": actual,          # **实测时长**，不是请求时长
        "requested_duration": duration,
        "sample_rate": SAMPLE_RATE,
        "status": "ok",
    }
    if actual < duration * 0.9:
        result["note"] = f"只录到 {actual} 秒（请求 {duration} 秒），可能有丢帧"
    return result


def speech_to_text(audio_path: str = None) -> dict:
    """语音转文字（转写一个**音频文件**）

    Args:
        audio_path: 音频文件路径，不传则实时录 5 秒再转

    Returns:
        {"text": 转写文本, "language": 语种, "status": "ok"}
        静音/音乐上什么都没转出来时返回 `status="empty"` 且 text 为空 ——
        **这是正常结果**，不是故障（见下）

    ## 为什么没有 `model_size` 参数了

    原来它每次调用 `WhisperModel(size, ...)` —— 正是 `vision_tools.py`
    文件头列的第 1 宗罪「每次调用重新加载模型」，而加载一次要 1–2 秒。
    现在改用全局共享的 `src.audio.asr.asr`（`hearing` 模块用的是同一个）。

    ⇒ 于是 `model_size` 这个参数**没有意义了**：换模型意味着再建一个引擎，
      而那正是要消灭的东西。模型由配置里的 `asr_model` 决定，
      由 `scripts/diag_asr_quality.py` 用实测数据选定 —— 那不是
      "让模型在几个选项里挑一个"该管的事。

    ## 「转不出来」≠「出错了」

    这条路上有两道**故意**的过滤：`no_speech_prob > 0.6` 丢弃、
    `avg_logprob < -1.0` 丢弃（详见 `src/audio/asr.py` 文件头）。
    它们挡的是"在纯噪声/音乐上凭空编出整句话"—— 所以要如实报"没听出内容"，
    **绝不能因为"返回空"就自己编一句**,那正是这两道过滤要防的事。
    """
    if audio_path is None:
        result = mic_record()
        if "error" in result:
            return result
        audio_path = result["path"]

    from src.audio.asr import asr as _asr

    try:
        r = _asr.transcribe_file(audio_path)
    except FileNotFoundError:
        return {"error": f"找不到音频文件：{audio_path}"}
    except Exception as e:
        return {"error": f"转写失败：{type(e).__name__}: {e}"}

    if not r["ok"]:
        # 分开报，因为两者的处理完全不同：empty 是"这段里没人说话"（正常），
        # filtered 是"转出来又全被判成幻觉"（通常是音乐/噪声/设备问题）
        why = ("这段音频里没有听到人说话" if r["reason"] == "empty"
               else "转出来的内容全被判为幻听，已丢弃（通常是音乐、噪声或离麦克风太远）")
        return {"status": r["reason"], "text": "", "note": why}

    return {"status": "ok", "text": r["text"], "language": r["language"],
            "seconds": r["seconds"]}


# ─── 注册工具 ───

registry.register(
    name="camera_snapshot",
    description=(
        "拍一张照片存到磁盘，返回图片尺寸、保存路径和时间。"
        "适合用户明确要求「拍张照」「留个影」时使用。"
        "注意它只负责拍照存档，不会告诉你画面里有什么 —— "
        "要问画面内容应该用 object_detect 或 who_is_home。"
    ),
    func=camera_snapshot,
    parameters={
        "source": {"type": "int", "description": "摄像头索引。本机通常只有 0"},
        "save": {"type": "bool", "description": "是否保存到磁盘，默认 True"},
    },
)

registry.register(
    name="mic_record",
    description=(
        "用麦克风录一段音频存成 wav 文件，返回保存路径和实际录到的时长。"
        "适合用户明确说「录一段」「录下来」时使用。"
        "注意它会独占麦克风若干秒（时长由 duration 决定），"
        "而且只输出 16000Hz 单声道 —— 这是听觉流水线的固定格式，不是可选参数。"
        "如果你只是想知道用户说了什么，应该用 speech_to_text。"
    ),
    func=mic_record,
    parameters={
        "duration": {"type": "float", "description": "录音秒数，默认 5.0，上限 60"},
        "sample_rate": {"type": "int", "description": "采样率，只接受 16000，传别的会明确拒绝"},
    },
)

registry.register(
    name="speech_to_text",
    description=(
        "把一段**已有音频文件**转成文字（不传路径就先录 5 秒再转）。"
        "只认中文普通话，且会丢掉它判定为幻听的片段，"
        "所以静音或纯音乐上返回空文本是**正常结果** —— "
        "那时候要如实说「这段里没听出人说话」，"
        "不要拿别的信息凑一句出来。"
        "★ 想让它听你说话不用调这个：听觉模块一直在听，"
        "说唤醒词它就自己处理了。"
    ),
    func=speech_to_text,
    parameters={
        "audio_path": {"type": "str", "description": "音频文件路径。不传则现场录音 5 秒"},
    },
)
