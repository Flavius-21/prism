"""共享的 TTS 夹具 —— 用 Windows SAPI 合成一段真语音

## 为什么单独抽一个文件

这段「调 powershell 合成 wav 再读回 int16」的代码，在写这个文件之前
**已经在两个脚本里各写了一遍**（`check_audio_env.py`、`test_hearing_events.py`）。
第三遍就是第三次机会让它们漂移 —— 而本项目已经为**同一件事**付过学费：
`check_audio_env.py::test_devices()` 自己维护过一份环回设备词表，
漂了之后漏报两个真实端点（`电脑扬声器`），而它正是那个负责"发现陷阱"的函数。

**夹具只能有一份。** 它们要的东西还都一样：一段 16k 单声道、
时长够跑满几帧 silero、内容是**真语音**（不是正弦 —— 实测正弦触发不了 silero）。

## ★ 2026-09-14：实现搬去了生产侧

接通语音回答要一个合成器，而这个文件里已经有一个了。**再造一个就是第二份
「格式定义」**（16k / 单声道 / 16bit），两份一旦不一致，症状是声纹分数
莫名其妙地低，**不会有任何东西报错**。

所以合成器（`.ps1` 和调它的那段 Python）搬去了 `src/audio/speaker.py` +
`src/audio/_speak.ps1` —— 那边是**生产**要用的地方，测试夹具反过来依赖生产，
方向才对。原先那份 `scripts/_tts_fixture.ps1` 已删除。

本文件只剩下一层：把 `speaker.synth_pcm()` 包成夹具要的那个签名，
并保管两个默认值（**测试素材的内容是这个文件的事，不是 speaker 的事**）。

## 落点

`src.paths.TMP_DIR`（D 盘），**读完即删**。见 `paths.TMP_DIR` 上那段记录：
原先落在 `%TEMP%`（C 盘），代价是**审计脚本自己的 C 盘泄漏检查会被它自己写的
文件触发**。一个被自己触发的警报比没有警报更糟。

## 用法

    from _tts import synth
    pcm, why = synth()                 # 默认那句中文
    if pcm is None:
        skip("……", why)                # 合成不出来就跳过，不是失败

返回 `(pcm_int16, 说明)`；失败时 `(None, 原因)`。**调用方自己决定
"合成失败"算跳过还是算失败** —— 本模块不替它决定。
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

#: 默认念的那句。**要够长**：太短的话 silero 还没攒够 start_hits 就结束了。
DEFAULT_TEXT = "今天天气不错，我准备出门走走，顺便去趟超市买点东西。"

#: 本机实测存在的 SAPI 中文女声。缺失时 SAPI 会自己回落，不必当作错误。
DEFAULT_VOICE = "Microsoft Huihui Desktop"


def synth(text=DEFAULT_TEXT, voice=DEFAULT_VOICE, name="pma_tts_fixture.wav",
          timeout=60):
    """合成一段 16k 单声道 int16 语音

    Args:
        text: 要念的话
        voice: SAPI 声音名
        name: 临时 wav 的文件名（落在 TMP_DIR）
        timeout: 合成超时（秒）
    Returns:
        `(np.ndarray[int16], 说明)`；失败时 `(None, 原因)`
    """
    from src.audio.speaker import synth_pcm

    return synth_pcm(text, voice=voice, name=name, timeout=timeout)
