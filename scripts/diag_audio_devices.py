"""麦克风设备诊断 —— 定 config 里的 `sensors.microphone.device_index`

**为什么需要这个脚本：** 这台机器向 pyaudio 暴露了 11 个输入端点，其中
「麦克风阵列 (Realtek(R) Audio)」一个物理设备出现了**五次**（MME / DirectSound /
WASAPI / WDM-KS 各一份，标称采样率还不一样），另外还有三个**环回端点**
（「立体声混音」和两个「电脑扬声器」）混在里面 —— 它们录的是扬声器放出来的声音，
选到它们的症状是「程序一切正常但永远听不到人说话」。静默、极难排查。

所以光列出设备名是不够的，得让人**对着它说句话、看着电平动**才算定下来。

用法
----
    # 1. 列出全部输入设备（含环回标记、16k 支持情况）
    venv/Scripts/python.exe scripts/diag_audio_devices.py

    # 2. 试某个设备：打 8 秒实时电平表，此时说话
    venv/Scripts/python.exe scripts/diag_audio_devices.py --test 1

    # 3. 录 5 秒存成 wav，自己听一遍（最可靠的判据）
    venv/Scripts/python.exe scripts/diag_audio_devices.py --record 1 5 out.wav

判据（**按可靠性从低到高**）
    1. 电平表在你说话时会动           —— 说明设备活着
    2. 你不说话时底噪很低、说话时明显跳 —— 说明不是环回（环回会一直有声音）
    3. **把自己说的话听回来**          —— 唯一能确认「录到的确实是你」的办法
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import argparse
import math
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.modules import microphone as mic   # noqa: E402
from src.modules.microphone import MicrophoneService, SAMPLE_RATE, CHUNK  # noqa: E402


def cmd_list():
    print("=" * 78)
    print("输入设备列表")
    print("=" * 78)
    devices = MicrophoneService.list_devices()
    if not devices:
        print("  ✗ 一个输入设备都没有 —— 检查麦克风是否插好、驱动是否装了")
        return 1

    print(f"{'idx':>4} {'默认':<5}{'环回':<5}{'16k':<5}{'通道':>5}{'标称率':>8}  {'API':<14}名称")
    print("-" * 78)
    for d in devices:
        flags = (
            "★" if d["is_default"] else "",
            "⚠" if d["looks_like_loopback"] else "",
            "✓" if d["supports_16k_mono"] else "✗",
        )
        print(f"{d['index']:>4} {flags[0]:<5}{flags[1]:<5}{flags[2]:<5}"
              f"{d['channels']:>5}{d['default_rate']:>8}  {d['host_api']:<14}{d['name']}")

    print()
    print("怎么读这张表：")
    default = next((d for d in devices if d["is_default"]), None)
    if default:
        print(f"  ★ = 系统默认输入，当前是：idx {default['index']}  {default['name']}")
    print("  ⚠ = 疑似**环回端点**（录的是扬声器输出，不是房间里的声音）。")
    print("      选到它的症状是「程序一切正常但永远听不到人说话」。")
    print("      **这一列是提示不是判决** —— 名字像不代表一定是，务必用 --test 确认。")
    print("  ✓ = 支持 16kHz 单声道整型（流水线要的格式）。✗ 的选了会在启动时报错。")

    dupes = {}
    for d in devices:
        dupes.setdefault(d["name"], []).append(d["index"])
    repeated = {k: v for k, v in dupes.items() if len(v) > 1}
    if repeated:
        print()
        print("  同一个名字出现多次是**正常的**，不是重复设备：")
        for name, idxs in repeated.items():
            apis = [d["host_api"] for d in devices if d["index"] in idxs]
            print(f"    {name}")
            print(f"      → idx {idxs}（{' / '.join(apis)}）")
        print("    同一个物理设备被多套音频 API 各暴露了一遍，**能力并不一样** ——")
        print("    看上面的「16k」列，通常只有其中一两份能开 16kHz 单声道。")

    # ★ 从表里推出建议，而不是写死一句话。
    # 我先前这里印的是「优先选 WASAPI」—— 实测这台机器的 WASAPI 那份
    # （idx 9）根本不支持 16kHz 单声道（16k 列是 ✗），照那句建议选必然启动失败。
    # 建议必须由数据推出来，否则它和表打架，而用户会相信印出来的那句话。
    usable = [d for d in devices if d["supports_16k_mono"] and not d["looks_like_loopback"]]
    print()
    print("  ── 建议 ──")
    if not usable:
        print("  ✗ 没有既支持 16kHz 单声道、又不像环回端点的设备。")
        print("    先解决驱动/插线问题，再回来。")
    else:
        default_ok = next((d for d in usable if d["is_default"]), None)
        pick = default_ok or usable[0]
        print(f"  ✓ 可用的候选（支持 16k 且不像环回）共 {len(usable)} 个：")
        for d in usable:
            mark = " ← 系统默认" if d["is_default"] else ""
            print(f"      idx {d['index']:<3} {d['host_api']:<22}{d['name']}{mark}")
        print()
        print(f"  推荐先用 idx {pick['index']}（{'系统默认' if default_ok else '第一个可用'}）。")
        pick_name = pick["name"]
        same = [d for d in usable if d["name"] == pick_name and d["index"] != pick["index"]]
        if same:
            print(f"  同名的还有 idx {[d['index'] for d in same]} —— 换着试，")
            print("  不同 API 路径的实际延迟和稳定性可能不同。")

    print()
    print("下一步（**必须做**，光看表定不下来）：")
    if usable:
        hint = pick["index"]        # 用推荐的那个，不是列表第一个
        print(f"  venv/Scripts/python.exe scripts/diag_audio_devices.py --test {hint}")
        print(f"  venv/Scripts/python.exe scripts/diag_audio_devices.py --record {hint} 5")
    return 0


def _level_bar(rms, peak, width=40):
    """把 RMS 画成条。用对数标度 —— 说话和底噪差几个数量级，线性看不出来。"""
    # int16 满量程 32768，取 -60dB 到 0dB
    db = 20 * math.log10(max(rms, 1.0) / 32768.0)
    frac = max(0.0, min(1.0, (db + 60.0) / 60.0))
    filled = int(frac * width)
    peak_mark = "" if peak < 30000 else "  ⚠削顶"
    return "[" + "#" * filled + "." * (width - filled) + f"] {db:6.1f}dB{peak_mark}"


def cmd_test(index, seconds):
    print(f"=== 试麦克风 idx {index}，{seconds} 秒 ===")
    print("★ 现在对着麦克风**正常说话**。说话时电平条应该明显变长；")
    print("  安静时它应该很短。如果安静时也很长，那多半是环回端点（在录扬声器）。")
    print()

    service = MicrophoneService()
    ok, msg = service.start(device_index=index)
    if not ok:
        print(f"  ✗ {msg}")
        return 1
    print(f"  ✓ {msg}")
    print()

    lease = service.lease("diag")
    try:
        start = time.time()
        quiet_rms = []
        loud_rms = []
        last_print = 0.0
        while time.time() - start < seconds:
            pcm = lease.read_chunk(timeout=0.5)
            if pcm is None:
                continue
            rms = float((pcm.astype("float64") ** 2).mean()) ** 0.5
            peak = int(abs(pcm).max())
            quiet_rms.append(rms)
            if rms > 300:
                loud_rms.append(rms)

            now = time.time() - start
            if now - last_print >= 0.1:
                last_print = now
                print(f"  {now:5.1f}s {_level_bar(rms, peak)}")
    finally:
        lease.close()

    ok, msg = service.stop()
    print()
    print(f"  {msg}")

    if quiet_rms:
        all_rms = sorted(quiet_rms)
        med = all_rms[len(all_rms) // 2]
        print()
        print(f"  统计：中位 RMS {med:.0f}   最大 RMS {max(quiet_rms):.0f}   "
              f"有声音的帧 {len(loud_rms)}/{len(quiet_rms)}")
        if med > 800:
            print("  ⚠ 安静时底噪就很高 —— 要么环境很吵，要么这是环回端点。")
            print("    用 --record 录一段自己听：如果听到的是电脑在放的声音，就是环回。")
        elif not loud_rms:
            print("  ⚠ 全程没检测到声音。确认你说话了、麦克风没静音、")
            print("    以及 Windows 设置里该设备的输入音量不是 0。")
        else:
            print("  ✓ 电平有起伏，设备在工作。再用 --record 听一遍确认录到的是你。")
    return 0


def cmd_record(index, seconds, out_path):
    print(f"=== 从 idx {index} 录 {seconds} 秒 → {out_path} ===")
    service = MicrophoneService()
    ok, msg = service.start(device_index=index)
    if not ok:
        print(f"  ✗ {msg}")
        return 1
    print(f"  ✓ {msg}")

    lease = service.lease("diag")
    frames = []
    try:
        need = int(seconds * SAMPLE_RATE / CHUNK)
        for _ in range(need):
            pcm = lease.read_chunk(timeout=1.0)
            if pcm is not None:
                frames.append(pcm.tobytes())
    finally:
        lease.close()
        service.stop()

    if not frames:
        print("  ✗ 一帧都没录到")
        return 1

    out = Path(out_path)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(b"".join(frames))

    size_kb = out.stat().st_size / 1024
    print(f"  ✓ 已写入 {out}（{len(frames)} 帧，{size_kb:.0f}KB）")
    print()
    print("★ **现在自己听一遍**（双击那个文件）。里面是你刚才说的话，才说明选对了。")
    print("  如果听到的是电脑在放的音乐/视频声 —— 那是环回端点，换一个 idx。")
    return 0


def main():
    ap = argparse.ArgumentParser(description="麦克风设备诊断")
    ap.add_argument("--test", type=int, metavar="IDX", help="打实时电平表，此时说话")
    ap.add_argument("--record", nargs=2, metavar=("IDX", "SECONDS"),
                    help="录音到 wav，自己听一遍")
    ap.add_argument("--out", default="data/audio/diag_mic.wav", help="--record 的输出路径")
    args = ap.parse_args()

    if args.test is not None:
        return cmd_test(args.test, 8)
    if args.record is not None:
        idx, secs = int(args.record[0]), float(args.record[1])
        return cmd_record(idx, secs, args.out)
    return cmd_list()


if __name__ == "__main__":
    sys.exit(main())
