# 把一句文字合成成 WAV —— 这是**全项目唯一**的语音合成调用点。
#
# 两个用途共用它
# --------------
#   1. 生产：`src/audio/speaker.py` —— 让 agent 出声回答（写完由 winsound 播）
#   2. 测试夹具：`scripts/_tts.py` —— 给声纹 / fbank / silero 的测试造素材
#
# ★ 它原先叫 `scripts/_tts_fixture.ps1`，2026-09-14 搬到 `src/audio/` 下。
#   理由和本项目那条老教训一字不差：**同一份东西写两遍就会漂移**。
#   接通语音回答要一个合成器，而测试夹具已经有一个了 —— 再造一个就是
#   第二份「格式定义」（16k / 单声道 / 16bit）。两份格式一旦不一致，
#   症状是声纹分数莫名其妙地低，**不会有任何东西报错**。
#
# 为什么用 SAPI 而不是装一个 TTS 包
# --------------------------------
# 本机实测：pywin32 / pyttsx3 / comtypes / sounddevice / edge-tts **全没装**，
# 而 C 盘只剩约 12GB。System.Speech 是 Windows 自带的 —— 零下载、零新依赖。
# 中文只有**一个**发音人：Microsoft Huihui Desktop（女声，2010 年代桌面音色）。
#
# ★ 「它替代不了真人录音」这条界线仍然成立（尤其是对测试）：合成音比真人干净，
#   所以声纹实验里它给出的是**下界**。真阈值只能靠 `scripts/diag_voiceprint.py`。
#
# 用法
# ----
#   powershell -NoProfile -File src/audio/_speak.ps1 -Out x.wav -Text "你好"
#   powershell -File ... -Rate 3            # 念快一点
#   powershell -File ... -Voice "Microsoft Zira Desktop"
#
# Rate 取值 -10..10（0 是常速）。**改 Rate 是控制时长的唯一手段** ——
# 想造出「0.8 秒的这句短语」，就调 Rate 让合成结果落在那附近。

param(
    [Parameter(Mandatory=$true)][string]$Out,
    [Parameter(Mandatory=$true)][string]$Text,
    [string]$Voice = "Microsoft Huihui Desktop",
    [int]$Rate = 0,
    [int]$Volume = 100
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Speech

$outDir = Split-Path -Parent $Out
if ($outDir -and -not (Test-Path $outDir)) {
    New-Item -ItemType Directory -Force -Path $outDir | Out-Null
}

$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    # ★ 发音人找不到时**不中止**：SAPI 会自己回落到系统默认音。
    #   对测试夹具来说「有声音」比「声音是谁」重要得多（要的是共振峰 / 基频 /
    #   韵律，不是音色）；而中止会让整条音频测试链在没装中文语音的机器上
    #   全红，红的原因却和被测的东西毫无关系。
    #   生产侧（speaker.py）也不该因为音色不对就彻底哑掉 —— 说不出话比
    #   音色难听严重得多。
    try {
        $synth.SelectVoice($Voice)
    }
    catch {
        Write-Warning "发音人 $Voice 不可用，回落到系统默认音"
    }
    $synth.Rate = $Rate
    $synth.Volume = $Volume

    # 16kHz / 单声道 / 16bit —— 与流水线全程一致。
    # SAPI 默认是 22.05kHz 立体声，拿那个喂 fbank 会算错（帧长帧移都按 16k 定义）。
    # ★ 这也是 speaker.py 直接拿它当播放源的原因：全项目只有这一个音频格式，
    #   于是「测试夹具的格式」和「它说话的声音」不可能不一致。
    $fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(
        16000,
        [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
        [System.Speech.AudioFormat.AudioChannel]::Mono)

    $synth.SetOutputToWaveFile($Out, $fmt)
    $synth.Speak($Text)
}
finally {
    $synth.Dispose()
}

if (-not (Test-Path $Out)) { throw "SAPI 没有生成 $Out" }
Write-Output $Out
