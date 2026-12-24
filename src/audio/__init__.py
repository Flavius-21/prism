"""听觉模块的厚逻辑。

切法与 `src/web/`（web_ui 的厚逻辑）、`src/memory/`（vision 的存储层）同理：
`src/modules/` 里只放**有 start()/stop() 的常驻体**（这条规矩写在 base.py 里），
而"把一段 PCM 变成判断"的算法不该混进去。

| 文件 | 职责 | 能不能独立 import |
|---|---|---|
| `vad.py` | SileroVad —— onnx session 包装，512 点 PCM → 人声概率 | 需要 onnxruntime |
| `segmenter.py` | Segmenter —— **纯状态机**，概率序列 → 语音段 | **不需要任何重库** |
| `fbank.py` | Kaldi 80 维 fbank（声纹的前端） | 只需要 numpy |
| `voiceprint.py` | SpeakerEmbedder —— 声纹（Phase 4） | 需要 onnxruntime |
| `asr.py` | AsrEngine —— faster-whisper 包装（Phase 5） | 需要 faster_whisper |
| `wake.py` | 唤醒词归一化与匹配（Phase 5） | **不需要任何重库** |
| `speaker.py` | SpeakerService —— 合成 + 播放（**输出侧**，2026-09-14） | **只需要标准库** |

★ `speaker.py` 是这里唯一**产出**声音的文件（其余全在把声音变成判断）。
它与 `source.py` 互为镜像：那边把内存里的 PCM 装成麦克风，这边把一句话
装成声音。合成器（`_speak.ps1`）也只有这一份 —— 测试夹具
（`scripts/_tts.py`）反过来调它，不是各写一份。

★ `segmenter.py` / `wake.py` / `speaker.py` 必须能在不 import onnxruntime /
pyaudio 的前提下被 import。前两个是整条流水线里**唯一能用合成数据测**的部件
（喂概率序列、喂字符串，而不是真音频）—— 要验的东西不在模型里，
喂真音频只会把逻辑埋进模型精度的噪声里。`speaker.py` 进这一组是另一种理由：
**`hearing.py` 要 import 它**，而 hearing 的 import 不该把推理栈拖进来。
"""
