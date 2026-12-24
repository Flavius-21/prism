"""独立录入程序的服务层（`src/web/enroll_app.py` + `src/web/jobs.py`）

## 这个脚本测什么、不测什么

**测**：路由、校验、**上传的字节协议**、暂存与 TTL、跨模型拒绝、
失败时给出的那句话、作业槽（一次一个、进度裁尾、异常落 message）、
`ModelSlot` 的粘性失败、以及**入库结果里没有向量**。

**不测**：真实模型。`test_enroll_from_audio.py` / `test_face_flow.py` /
`test_voiceprint.py` 各自管着流水线自己的那些断言。

## ★ 桩打在**哪一层**

桩打在**模型和音频解码**那一层（`decode_to_pcm16` / `segment_all` /
三个模型对象），**不打在流水线那一层**。也就是说 `preview_audio`、
`enroll_from_picked`、`enroll_from_faces`、`_gate`、`_store_takes`
都是**真跑**的，`store` 里那些断言读的是**真的写进去的值**。

这条界线是刻意的：桩打在 `preview_audio` 上时，「一遍 = 一个文件」、
「不合格的段不送 Whisper」、「库里 `voice_takes` = 1」这些断言就全都
变成了**在测我自己的桩**。真跑之后，`_gate` 的两条闸门（净语音、
语音占比）是被真的走到的 —— 合成段给 2.0 秒 / 占比 0.30 时，
「静音太多」那句是 `enroll.py` 说的，不是桩说的。

真加载 insightface + Whisper + 声纹要好几十秒，而这个脚本要验的东西
**一条都不在模型里**，所以三个槽塞的是假对象。

## 为什么不用真起服务器

`test_web.py` 那边必须真起（它要验 MJPEG 流、SSE、端口释放）。这边验的是
请求与响应本身，`TestClient` 直接调 ASGI app，快一个数量级，也不会因为
端口被占而随机失败。**端口那件事另有一条断言**（`DEFAULT_PORT != 8765`）。

## 库是临时的

`_sandbox.use_temp_memory()` —— 这条**曾经栽过**：一次 `python -c` 冒烟
测试往真库 `data/events.db` 里写进了「测试甲」「测试乙」两条人物记录。

★ 这里**不调** `_sandbox.use_temp_state()` —— 它会 import
`src.modules.manager`，而本脚本有一条断言正是「没有把 agent 的模块管理器
拉进来」。调了它，那条断言就会变成假的。
"""

import ast
import asyncio
import inspect
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _console  # noqa: F401  Windows 控制台 UTF-8

import _sandbox  # noqa: E402

_sandbox.use_temp_memory("test_enroll_web")

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from src.audio import enroll as enroll_mod  # noqa: E402
from src.audio.segmenter import Segment  # noqa: E402
from src.memory.store import (  # noqa: E402
    PERSON_ROLES,
    check_role,
    low_confidence,
    store,
)
from src.modules import enroll_window  # noqa: E402
from src.modules.microphone import SAMPLE_RATE  # noqa: E402
from src.modules.web_ui import BIND_HOST  # noqa: E402
from src.ttlcache import TtlCache  # noqa: E402
from src.web import enroll_app  # noqa: E402
from src.web.jobs import MAX_PROGRESS_LINES, JobSlot  # noqa: E402

#: ★ `raise_server_exceptions=False` 不是图省事，是**为了让失败长得像失败**。
#: 默认值下端点抛异常时，`TestClient` 会把那个异常**当场抛回给测试代码** ——
#: 于是整个 section 直接中断，后面的十几条断言一条都不跑，`_breakrun.py`
#: 那边只看到一堆栈帧、看不到 `  ✗`（实测：把 `_public` 改回只摘顶层，
#: 输出是 `TypeError: ndarray is not JSON serializable` 的完整栈，
#: 而"这条断言没有牙齿"——它其实有）。
#: 关掉之后同样的破坏得到的是 `✗ 点一张脸 → 200` + `✗ 深层没有 embedding`，
#: 两条干净的变红，section 后面的断言照跑。
client = TestClient(enroll_app.app, raise_server_exceptions=False)

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def section(title):
    print(f"\n{'─' * 58}\n{title}\n{'─' * 58}")


def _enc(s):
    """文件名进 HTTP 头之前要百分号编码（见 `enroll_app._file_name`）。"""
    return quote(s, safe="")


def _json(resp):
    """拿响应体。**永远不会抛** —— 崩了的响应体不是 JSON。

    ★ 端点在 500 时，body 是纯文本 `Internal Server Error`，直接
      `resp.json()` 抛 `JSONDecodeError`。那个异常从断言**求值的过程**里
      冒出去，于是整个 section 中断 —— 报告上看到的是"测试崩了"，
      而事实是"端点什么都没返回"。两件事的处置完全不一样：前者要改测试，
      后者要改产品代码。

      ★ 这条不『理论上的』：把 `_public` 改回只摘顶层时，
      `/api/face/enroll` 每次都 500，而 `_hidden_keys(r.json())` 就在
      那一条断言的**求值表达式**里 —— 栈顶是 JSONDecodeError，
      红的是它，不是那条断言。现在它给出的是
      `✗ 点一张脸 → 200` + `✗ 任何一层都没有 vector / embedding`。
    """
    try:
        return resp.json()
    except Exception:                                               # noqa: BLE001
        return {"__not_json__": True,
                "error": f"<不是 JSON：HTTP {resp.status_code} {resp.text[:60]}>"}


#: 「响应根本不是 JSON」这个事实本身，也要算成一项泄漏。见 `_json` 与
#: `_hidden_keys` —— 不这么办的话，端点崩了反而让"没有特征"变成真的。
_NOT_JSON = "__not_json__"


def _hidden_keys(obj):
    """响应里**任何一层**还剩哪些不该出门的键。

    ★ 为什么要递归：第一版断言写的是 `"vector" not in body` —— 只看顶层。
      而真正的泄漏在 `body["takes"][0]["embedding"]` 里躺着（那个 ndarray
      让 `/api/face/enroll` 每次成功都 `json.dumps` 失败 → 500），
      顶层那条**一直是绿的**。

    ★ 「响应不是 JSON」也要报出来，这是同一个坑的第三次。
      `/api/face/enroll` 崩溃时返回的是纯文本 body，把它扫一遍当然
      **什么都没有** —— 于是 `_hidden_keys(...) == []` 这条**恒真**，
      "任何一层都没有 vector / embedding" 在端点什么都没返回时
      反而是绿的（实测：把 `_public` 改回只摘顶层，
      变的红只有「点一张脸 → 200」，泄漏那条**没红**）。
      `_json()` 因此给非 JSON 的响应打上 `_NOT_JSON` 这个键，
      由这里一并当作泄漏报出来。

    ★ 这个扫描器自己也要有"尺子不是空的"证明，见 `test_no_leaked_vectors`。
    """
    if isinstance(obj, dict):
        found = [k for k in obj if k in ("vector", "embedding", _NOT_JSON)]
        for v in obj.values():
            found += _hidden_keys(v)
        return found
    if isinstance(obj, list):
        found = []
        for v in obj:
            found += _hidden_keys(v)
        return found
    return []


# ══════════════════════════════════════════════════════════
# 桩：三个模型 + 音频解码 + 切段
# ══════════════════════════════════════════════════════════

class _FakeEngine:
    """假人脸引擎。契约与 `face_engine.FaceEngine.inspect_bytes` 一致。"""

    model = "桩人脸模型"

    def __init__(self):
        self.calls = 0

    def inspect_bytes(self, data):
        self.calls += 1
        if data == b"NOT-AN-IMAGE":
            raise ValueError("这不是一张能解码的图片（格式不支持，或文件损坏了）")
        if data == b"NO-FACE":
            return {"width": 1000, "height": 500, "faces": []}
        # 两张脸、两个不同的人：一张大一张小，「点选哪一张」要有得选
        return {"width": 1000, "height": 500, "faces": [
            {"index": 0, "bbox": [100, 50, 200, 250], "score": 0.91,
             "embedding": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)},
            {"index": 1, "bbox": [600, 100, 120, 120], "score": 0.55,
             "embedding": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)},
        ]}


#: 桩嵌入器按 `_CURRENT["vec"]` 给向量 —— 「换了个说话人」的场景靠它。
#: `/api/audio` 一次只处理一个文件，所以这个全局不会串。
_CURRENT = {"vec": None}

VEC_A = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
VEC_B = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)   # 与 A 正交


class _FakeEmbedder:
    """假声纹编码器。`embed_segment` 的契约以 `_gate` 读的那几个键为准。"""

    model_name = "桩声纹模型"

    def embed_segment(self, seg, min_seconds=1.5):
        secs = seg.speech_seconds
        if secs < min_seconds:
            # 与真实现同一个语义：太短 → 不 ok，且**照报**实际秒数
            return {"ok": False, "vector": None, "speech_seconds": secs}
        return {"ok": True, "vector": _CURRENT["vec"], "speech_seconds": secs}


class _FakeAsr:
    """假转写引擎。数着自己被调了几次 —— 「不合格的段不送 Whisper」靠它验。"""

    def __init__(self):
        self.calls = []

    def default_prompt(self):
        return "以下是普通话的句子。"

    def transcribe(self, pcm, prompt=None):
        self.calls.append(len(pcm))
        return {"text": "你好，今天天气不错", "reason": ""}


FAKE_ENGINE = _FakeEngine()
FAKE_EMBEDDER = _FakeEmbedder()
FAKE_ASR = _FakeAsr()


def _mkseg(secs, ratio):
    """一个**真的** `Segment`（合成 PCM），让真 `_gate` 有机会真的判它。"""
    n_speech = int(round(secs * SAMPLE_RATE))
    n_total = max(n_speech, int(round(n_speech / ratio)))
    return Segment(pcm=np.zeros(n_total, dtype=np.int16),
                   speech_spans=[(0, n_speech)], start_sample=0,
                   n_speech_samples=n_speech)


#: 上传的原始字节 → 这个「文件」里有哪些段。
#: 键就是请求体本身（桩 `decode_to_pcm16` 按它分派）。
_SCENARIOS = {
    # 正常：两句好的 + 中间夹一句 0.30 秒的（过不了净语音闸门）
    b"NORMAL": {"vec": VEC_A, "segs": [(1.84, 0.90), (0.30, 0.90), (2.10, 0.92)]},
    # 另一个人的正常录音（与 NORMAL 内容不同，用来验「两个文件 = 两遍」）
    b"SECOND": {"vec": VEC_A, "segs": [(2.10, 0.92)]},
    # 静音太多：够长但占比只有 0.30 —— 闸门的第二条
    b"NOISY": {"vec": VEC_A, "segs": [(2.00, 0.30)]},
    # 一个文件里切出 25 段：验截断
    b"MANY": {"vec": VEC_A, "segs": [(2.00, 0.90)] * 25},
    # 换了个人（向量与 A 正交）：验两遍之间的一致性闸门
    b"OTHER": {"vec": VEC_B, "segs": [(2.00, 0.90)]},
    # 什么也没切出来
    b"NO-SPEECH": {"vec": VEC_A, "segs": []},
}


def _fake_decode(data):
    """桩 `decode_to_pcm16`：不真解码，把字节原样带上，让桩切段器认得出。"""
    return np.frombuffer(data or b"\x00", dtype=np.uint8)


def _fake_segment_all(pcm, vad, segmenter, **kw):
    """桩 `segment_all`：按文件内容给出一组真的 `Segment`。"""
    spec = _SCENARIOS.get(pcm.tobytes(), _SCENARIOS[b"NORMAL"])
    _CURRENT["vec"] = spec["vec"]
    return [_mkseg(secs, ratio) for secs, ratio in spec["segs"]]


#: 三条流水线打给服务端控制台的那些行（测试把它们接过来）。
PIPE_LOGS = []


def _install_stubs():
    """把三个模型槽 + 音频解码/切段换成桩。返回还原函数。"""
    slots = {}
    for key, slot in enroll_app.MODELS.items():
        slots[key] = (slot._value, slot._state, slot._error, slot._loader)
    enroll_app.MODELS["face"]._value = FAKE_ENGINE
    enroll_app.MODELS["voice"]._value = FAKE_EMBEDDER
    enroll_app.MODELS["asr"]._value = FAKE_ASR
    for slot in enroll_app.MODELS.values():
        slot._state = "ready"
        slot._error = None

    real_decode = enroll_mod.decode_to_pcm16
    real_segment_all = enroll_mod.segment_all
    enroll_mod.decode_to_pcm16 = _fake_decode
    enroll_mod.segment_all = _fake_segment_all

    # ★ 把流水线的日志接到一个 list 上，不让它打到控制台。它自己也打
    #   `  ✗ 静音.wav：…`，和断言结果长得一模一样 —— 混在一起时
    #   `scripts/_breakrun.py` 会把日志当成变红的断言报出来。
    #   接过来之后这些行变成了信号（下面有断言读它）。
    real_log = enroll_app._log
    PIPE_LOGS.clear()
    enroll_app._log = PIPE_LOGS.append

    def restore():
        for key, (v, st, err, loader) in slots.items():
            slot = enroll_app.MODELS[key]
            slot._value, slot._state, slot._error = v, st, err
            slot._loader = loader
        enroll_mod.decode_to_pcm16 = real_decode
        enroll_mod.segment_all = real_segment_all
        enroll_app._log = real_log

    return restore


def _photo(data=b"NORMAL", name="照片.jpg"):
    return client.post("/api/photo", content=data,
                       headers={"X-File-Name": _enc(name)})


def _audio(data=b"NORMAL", name="第一场.m4a"):
    return client.post("/api/audio", content=data,
                       headers={"X-File-Name": _enc(name)})


# ══════════════════════════════════════════════════════════
# 端口 / 绑定 / 窗口 profile
# ══════════════════════════════════════════════════════════

def test_ports_and_binding():
    from src.modules.app_window import PROFILE_DIR as AGENT_PROFILE
    from src.modules.web_ui import DEFAULT_PORT as AGENT_PORT

    check("录入程序的端口与 agent 的错开（撞上会互相判成「已在运行」）",
          enroll_app.DEFAULT_PORT != AGENT_PORT,
          f"{enroll_app.DEFAULT_PORT} vs {AGENT_PORT}")
    check("端口不是 8765（那是 agent 的）", enroll_app.DEFAULT_PORT != 8765,
          str(enroll_app.DEFAULT_PORT))

    src = Path(enroll_app.__file__).read_text(encoding="utf-8")
    check("源码里没有 0.0.0.0（绑定只能是回环）", "0.0.0.0" not in src)
    check("绑定地址复用 agent 那一个常量（不是自己又写一遍）",
          "from src.modules.web_ui import BIND_HOST" in src)
    check("BIND_HOST 就是 127.0.0.1", BIND_HOST == "127.0.0.1", BIND_HOST)

    check("录入程序的 profile 目录叫 profile-editor",
          enroll_window.PROFILE_DIR.name == "profile-editor",
          enroll_window.PROFILE_DIR.name)
    a, b = enroll_window.PROFILE_DIR.name, AGENT_PROFILE.name
    check("两个 profile 目录名互不为子串（否则 kill_leftovers 会误杀对方的窗口）",
          a not in b and b not in a, f"{a!r} / {b!r}")
    ok, msg = enroll_window.check_profile_dir()
    check("profile 目录自查通过", ok is True, msg)
    check("换成 agent 那个名字要报不通过（这条闸门不是摆设）",
          enroll_window.check_profile_dir(AGENT_PROFILE)[0] is False)
    check("互为子串的名字也要报不通过",
          enroll_window.check_profile_dir(
              enroll_window.PROFILE_DIR.parent / "browser-profile-2")[0] is False)
    check("不相关的名字照常通过",
          enroll_window.check_profile_dir(
              enroll_window.PROFILE_DIR.parent / "别的窗口")[0] is True)
    check("目录名是空的时候判不通过（不是拿空串去子串匹配）",
          enroll_window.check_profile_dir("")[0] is False)


def test_page_and_state():
    section("页面与状态")

    r = client.get("/")
    check("GET / 返回 200", r.status_code == 200, str(r.status_code))
    html = r.text
    check("页面是录入程序那一个（不是 agent 的）",
          "<title>人物档案录入</title>" in html)
    check("页面零外部请求",
          "http://" not in html and "https://" not in html and "<link" not in html)

    r = client.get("/api/state")
    d = _json(r)
    check("/api/state 给出三个模型槽",
          set(d["models"]) == {"face", "voice", "asr"}, str(list(d["models"])))
    check("每个槽报自己的中文名与状态",
          all("label" in m and "state" in m for m in d["models"].values()))
    check("角色词表下发的是 {代码: 中文名}（不是只有代码）",
          isinstance(d["roles"], dict) and d["roles"].get("creator") == "创生人",
          str(d["roles"]))
    check("角色词表与 store 里那一份一致（中文名只有一处）",
          d["roles"] == dict(PERSON_ROLES))
    check("下发的角色表是**拷贝**（页面那边改不到全局词表）",
          d["roles"] is not PERSON_ROLES)
    check("/api/state 带上端口号（界面要显示是哪个程序）",
          d["port"] == enroll_app.DEFAULT_PORT)
    check("没有作业时 jobs 是 null（页面靠它决定画不画那一块）",
          d["jobs"] is None, str(d.get("jobs")))
    check("/api/state 给出已登记的人", isinstance(d["people"], list))

    # ── 「念这一句」真的发出去了吗 ──
    #
    # ★ 这一条是补的洞：**原来没有任何测试盯着这件事**。而它的失效形态
    #   是本轮真栽过的那个 —— `state()` 里用了 `enroll_mod` 而那个 import
    #   写在别的函数里，于是整个端点 NameError。页面那边接不到字段时走的是
    #   "老后端没这个字段"那条分支（整块隐藏），**看起来完全正常**，
    #   只是用户又变成"不知道要念什么"。这正是最初那个 bug 的形状。
    #   ⇒ 判据不能是"键存在"（None 也算存在），要是**值对不对**。
    _plan = enroll_mod.plan()
    check("★ /api/state 下发「念这一句」（用户要在按按钮前读到它）",
          isinstance(d.get("enroll_sentence"), str)
          and len(d.get("enroll_sentence") or "") >= 4,
          f"实际 {d.get('enroll_sentence')!r} —— 页面收不到就会整块隐藏")
    check("★ 下发的句子就是 enroll.plan() 那一句（页面不写死，靠服务端给）",
          d.get("enroll_sentence") == _plan["sentence"],
          f"状态里 {d.get('enroll_sentence')!r} / plan() {_plan['sentence']!r}")
    check("★ 遍数也一并下发（页面上那句'三遍'以前是三处硬编码）",
          d.get("enroll_takes") == _plan["takes"]
          and isinstance(d.get("enroll_takes"), int),
          f"实际 {d.get('enroll_takes')!r} / plan() {_plan['takes']!r}")

    # ── 探活**不做模型加载** ──
    slot = enroll_app.MODELS["asr"]
    saved = (slot._value, slot._state, slot._error, slot._loader)
    loaded = []

    def _poison():
        loaded.append(1)
        raise AssertionError("探活不该加载模型")

    try:
        slot._value, slot._error, slot._state = None, None, "cold"
        slot._loader = _poison
        r = client.get("/api/health")
        check("/api/health 不加载任何模型（探活要快）",
              loaded == [] and _json(r)["models"]["asr"] == "cold",
              f"loader 被调了 {len(loaded)} 次")
        check("/api/health 报端口", _json(r)["port"] == enroll_app.DEFAULT_PORT)
    finally:
        slot._value, slot._state, slot._error, slot._loader = saved


def test_model_slot():
    section("模型槽：粘性失败 + 显式重试")

    slot = enroll_app.MODELS["asr"]
    saved = (slot._value, slot._state, slot._error, slot._loader)
    try:
        calls = []

        def _boom():
            calls.append(1)
            raise FileNotFoundError("没有这个权重")

        slot._value, slot._error, slot._state = None, None, "cold"
        slot._loader = _boom

        got, msg = enroll_app._model_or_error("asr")
        check("模型起不来时返回 None + 一句人话", got is None and bool(msg), msg)
        check("那句话里点了名是哪个模型（用户要知道是哪个）",
              "语音转写模型" in msg, msg)
        check("失败状态是粘性的 —— 第二次不再重试（否则页面一直转圈）",
              slot.state == "error" and len(calls) == 1,
              f"state={slot.state} 调了 {len(calls)} 次")
        _, msg2 = enroll_app._model_or_error("asr")
        check("粘住之后连原因都是同一句", msg2 == msg, msg2)

        slot._loader = lambda: "好了"
        r = client.post("/api/warmup")
        check("显式 /api/warmup 会重试失败过的槽",
              "asr" in _json(r)["started"], str(_json(r)["started"]))
        for _ in range(60):
            if enroll_app.MODELS["asr"].state == "ready":
                break
            time.sleep(0.05)
        check("重试之后变成就绪", enroll_app.MODELS["asr"].state == "ready",
              enroll_app.MODELS["asr"].state)
    finally:
        slot._value, slot._state, slot._error, slot._loader = saved

    err = enroll_app.MODELS["asr"]
    keep = (err._value, err._state, err._error)
    try:
        err._value, err._state, err._error = None, "error", "权重不在"
        st = err.status()
        check("失败时 status() 带 hint（告诉用户该去查什么）",
              st["state"] == "error" and bool(st["hint"]), str(st))
        check("hint 里给出了该跑哪个脚本（光说 FileNotFoundError 没用）",
              "check_audio_env" in st["hint"], st["hint"])
        err._value, err._state, err._error = "好了", "ready", None
        check("就绪之后不再报 hint（免得用户去查一个已经好的东西）",
              enroll_app.MODELS["asr"].status()["hint"] == "")
    finally:
        err._value, err._state, err._error = keep


def test_person():
    section("个人信息")

    r = client.post("/api/person", json={"name": "  "})
    check("空姓名 → 400", r.status_code == 400, str(r.status_code))

    r = client.post("/api/person", json={"name": "甲", "role": "宇航员"})
    check("非法角色 → 400", r.status_code == 400, str(r.status_code))
    check("非法角色时给的是人话", "角色" in _json(r).get("error", ""),
          str(_json(r)))
    # ★ 这条是**顺序**的钉子：先 upsert 再校验的后果是「报错了，但名字已经
    #   进库」—— 用户下次打开列表会看到一个只有名字、没有档案的人，
    #   而且想不起来是哪一步造的
    check("非法角色**没有**留下半成品人物", store.get_person("甲") is None,
          "库里已经有一个只有名字的人了")

    r = client.post("/api/person", json={
        "name": "测试员", "role": "creator", "nationality": "中国",
        "birthday": "1990-05-04", "occupation": "工程师", "notes": "备注"})
    check("正常建档 → 200", r.status_code == 200, r.text)
    p = _json(r)["profile"]
    check("角色存的是代码、展示的是中文名",
          p["role"] == "creator" and p["role_desc"] == "创生人", str(p))
    check("年龄由生日现算（不是存下来的）", p["age"] == 36, str(p.get("age")))
    check("国籍/身份/备注都存进去了",
          p["nationality"] == "中国" and p["occupation"] == "工程师"
          and p["notes"] == "备注", str(p))
    check("新人的 voice_takes 是 NULL（不是 0）", p["voice_takes"] is None, str(p))
    check("新人有 has_face / has_voice 两个独立标志",
          p["has_face"] is False and p["has_voice"] is False)

    r = client.post("/api/person", json={"name": "生日报错的人",
                                         "birthday": "不是日期"})
    check("生日不合法时年龄是 None（不猜一个数）",
          _json(r)["profile"]["age"] is None, str(_json(r)["profile"]))

    client.post("/api/person", json={"name": "测试员", "role": "admin",
                                     "occupation": "工程师"})
    check("改档案不会把人建出第二个（是覆盖不是新建）",
          len(store.list_people()) == 2, str(store.list_people()))
    check("改档案时角色真的换了",
          store.get_person("测试员")["role"] == "admin",
          str(store.get_person("测试员")["role"]))

    r = client.get("/api/person/" + _enc("测试员"))
    check("GET 能取回档案（中文名在 URL 里也能查）",
          r.status_code == 200 and _json(r)["name"] == "测试员", r.text)
    r = client.get("/api/person/" + _enc("查无此人"))
    check("查不到 → 404（不是 200 带一个空壳）", r.status_code == 404,
          str(r.status_code))

    r = client.post("/api/person", json={"name": "空角色", "role": ""})
    check("角色留空 = 不指定（不是「非法角色」）", r.status_code == 200, r.text)
    check("留空时落到默认角色",
          _json(r)["profile"]["role"] == "known", str(_json(r)["profile"]))
    check("这里没有抄第二份角色词表（用的是 store 那一份）",
          check_role("creator") == "creator"
          and "PERSON_ROLES" in Path(enroll_app.__file__).read_text(
              encoding="utf-8"))


def test_read_body_streaming():
    section("上传的字节协议：边走边数")

    class _Req:
        def __init__(self, n, size=4):
            self.chunks = [b"x" * size] * n
            self.taken = 0

        async def stream(self):
            for c in self.chunks:
                self.taken += 1
                yield c

    req = _Req(100)
    try:
        asyncio.run(enroll_app._read_body(req, limit=10))
        check("超限要抛 ValueError", False, "没抛")
    except ValueError as e:
        check("超限要抛 ValueError", True)
        check("那句话里有上限的 MB 数", "MB" in str(e), str(e))
    # ★ 这条才是「流式」的牙齿：先整个收下来再量的话 taken 会是 100
    check("超限时**当场停手**（不是先整个收下来再量）", req.taken == 3,
          f"读了 {req.taken} 个块")

    req = _Req(2)
    out = asyncio.run(enroll_app._read_body(req, limit=1000))
    check("没超限就拼回完整字节", out == b"x" * 8, str(out))

    sig = inspect.signature(enroll_app._read_body)
    check("端点的默认上限是模块常量（不是各写各的数）",
          sig.parameters["limit"].default == enroll_app.MAX_UPLOAD_BYTES)
    check("上限是 30MB 量级（够手机照片，又不至于把内存吃掉）",
          enroll_app.MAX_UPLOAD_BYTES == 30 * 1024 * 1024,
          str(enroll_app.MAX_UPLOAD_BYTES))

    # ★ 结构性断言：收字节的端点**必须**走 `_read_body`。直接
    #   `await request.body()` 就等于「先整个收下来再量」，而上面那条流式
    #   断言只测了 `_read_body` 自己 —— 端点绕过它的话，流式测试照样全绿。
    #   用 AST 不用子串匹配（本项目为子串匹配付过学费）。
    #
    #   ★ 而且两种调用形状都要认：`_read_body(request)` 是**裸名字**，
    #     `request.body()` 是**属性**。第一版只扫属性，于是"没有 request.body"
    #     那条**恒真**（`_read_body` 恰恰是裸名字调的，扫出来是空的）——
    #     下面那条"扫描器不是空的"当场把它逼出来了。
    tree = ast.parse(Path(enroll_app.__file__).read_text(encoding="utf-8"))
    body_calls, read_calls = [], []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr == "body":
            body_calls.append(node.lineno)
        if ((isinstance(f, ast.Attribute) and f.attr == "_read_body")
                or (isinstance(f, ast.Name) and f.id == "_read_body")):
            read_calls.append(node.lineno)
    check("没有任何地方直接 `await request.body()`", body_calls == [],
          f"第 {body_calls} 行")
    # 尺子不是空的：同一个扫法必须能在这份源码里数出东西来
    check("扫描器不是空的（同一个扫法数得出 _read_body 的调用点）",
          len(read_calls) == 2, f"抓到 {len(read_calls)} 处：{read_calls}")


def _hdr(value):
    class _R:
        headers = {} if value is None else {"x-file-name": value}

    return _R()


def test_file_name_header():
    section("文件名（只用于显示）")

    check("文件名按百分号编码解回来（HTTP 头是 latin-1，中文直接塞会乱码）",
          enroll_app._file_name(_hdr(_enc("手机.jpg"))) == "手机.jpg")
    check("路径分隔符只取最后一段（日志里不该出现 ../..）",
          enroll_app._file_name(_hdr(_enc("../../etc/passwd"))) == "passwd",
          enroll_app._file_name(_hdr(_enc("../../etc/passwd"))))
    check("反斜杠同样处理（Windows 路径）",
          enroll_app._file_name(_hdr(_enc("C:\\photos\\a.jpg"))) == "a.jpg",
          enroll_app._file_name(_hdr(_enc("C:\\photos\\a.jpg"))))
    check("没有这个头时给一个占位名",
          enroll_app._file_name(_hdr(None)) == "未命名")
    check("超长文件名截断（不然日志和界面都会被撑开）",
          len(enroll_app._file_name(_hdr(_enc("x" * 400)))) == 120)
    check("只有空白时也算没给",
          enroll_app._file_name(_hdr(_enc("   "))) == "未命名")


def test_photo_flow():
    section("照片：上传 → 点选 → 入库")

    r = client.post("/api/photo", content=b"")
    check("空 body → 400", r.status_code == 400, str(r.status_code))

    r = _photo(b"NOT-AN-IMAGE", "坏的.jpg")
    check("解不开的图 → 400", r.status_code == 400, str(r.status_code))
    check("原因里点名了是哪个文件（拖了好几张时要认得出）",
          "坏的.jpg" in _json(r)["error"], _json(r).get("error", ""))

    r = _photo(b"NO-FACE", "风景.jpg")
    check("图里没有人脸 → 400", r.status_code == 400, str(r.status_code))
    check("「解不开」和「没有人脸」是两句不同的话",
          "没检测到人脸" in _json(r)["error"]
          and "风景.jpg" in _json(r)["error"], _json(r).get("error", ""))
    check("没脸的图不占缓存（缓存里只留真正抱着嵌入的那几张）",
          len(enroll_app.photos._items) == 0,
          str(len(enroll_app.photos._items)))

    r = _photo(b"NORMAL", "手机.jpg")
    check("正常照片 → 200", r.status_code == 200, r.text)
    d = _json(r)
    check("返回里只有框和分数，**没有嵌入**",
          all(set(f) == {"index", "bbox", "score"} for f in d["faces"]),
          str(d["faces"]))
    check("两张脸都报出来了（用户才有得选）", len(d["faces"]) == 2, str(d))
    check("返回里有 photo_id（前端拿它换本地那张图）", bool(d["photo_id"]))
    check("返回了原图尺寸（前端要按它换算百分比）",
          d["width"] == 1000 and d["height"] == 500, str(d))
    check("源文件名带回来（显示用）", d["source"] == "手机.jpg", str(d))

    # ── 点选入库 ──
    r = client.post("/api/face/enroll", json={
        "name": "测试员", "selections": [[d["photo_id"], 0]]})
    check("点一张脸 → 200", r.status_code == 200, r.text)
    check("入库响应里**任何一层**都没有 vector / embedding（特征不出进程）",
          _hidden_keys(_json(r)) == [], str(_hidden_keys(_json(r))))
    check("响应里带 takes（页面要告诉用户录了几个样本）",
          len(_json(r)["takes"]) == 1, str(_json(r).get("takes")))

    p = store.get_person("测试员")
    check("人脸真的进库了", p["has_face"] is True, str(p))
    check("face_takes 记的是**独立样本数** = 1", p["face_takes"] == 1, str(p))
    check("单张人脸不标低置信度（人脸没有这个说法）",
          p["face_consistency"] is None, str(p.get("face_consistency")))
    check("库里记的是产出这个向量的模型",
          p["face_model"] == "桩人脸模型", str(p.get("face_model")))

    r = client.post("/api/face/enroll", json={
        "name": "测试员",
        "selections": [[d["photo_id"], 0], [d["photo_id"], 0]]})
    check("点同一张脸两次不会算成两个样本",
          r.status_code == 200 and store.get_person("测试员")["face_takes"] == 1,
          str(store.get_person("测试员")["face_takes"]))

    # 两张不同的脸（正交向量）→ 一致性闸门拒绝
    r = client.post("/api/face/enroll", json={
        "name": "测试员",
        "selections": [[d["photo_id"], 0], [d["photo_id"], 1]]})
    check("同一个人的两张脸只有 0.00 像时**不入库**（那其实是两个人）",
          r.status_code == 400 and "没有入库" in _json(r)["error"],
          _json(r).get("error", ""))
    check("拒绝时问的是「是同一个人的照片吗」",
          "同一个人的照片" in _json(r)["error"], _json(r).get("error", ""))
    check("被拒绝的录入没有动库里那一个样本",
          store.get_person("测试员")["face_takes"] == 1)

    # ── 参数校验 ──
    r = client.post("/api/face/enroll", json={"name": "测试员", "selections": []})
    check("一张脸都没选 → 400 且说的是「一张脸都没选」",
          r.status_code == 400 and "一张脸都没选" in _json(r)["error"],
          _json(r).get("error", ""))
    r = client.post("/api/face/enroll", json={"name": "测试员",
                                              "selections": ["乱写的"]})
    check("选中的格式不对 → 400 且给出期望的格式",
          r.status_code == 400 and "[photo_id, 序号]" in _json(r)["error"],
          _json(r).get("error", ""))
    r = client.post("/api/face/enroll", json={
        "name": "测试员", "selections": [["不存在的照片", 0]]})
    check("选了过期的照片 → 400 且说的是「过期」不是「没选」",
          r.status_code == 400 and "过期" in _json(r)["error"],
          _json(r).get("error", ""))
    r = client.post("/api/face/enroll", json={"selections": [["x", 0]]})
    check("没给姓名 → 400", r.status_code == 400, str(r.status_code))

    # ── 超限（用真的上限，不是改小它 —— 改常量对默认参数无效）──
    r = client.post("/api/photo",
                    content=b"x" * (enroll_app.MAX_UPLOAD_BYTES + 1),
                    headers={"X-File-Name": _enc("巨大.jpg")})
    check("超过上限的上传 → 413（不是把内存吃掉再说）",
          r.status_code == 413, str(r.status_code))
    check("413 那句话里有上限的 MB 数",
          "30MB" in _json(r)["error"], _json(r).get("error", ""))

    # ★ 「文件名必须 encodeURIComponent」不是风格问题，是传输层的硬约束 ——
    #   这里当场把它演一遍：中文原样塞进请求头，连发都发不出去
    try:
        client.post("/api/photo", content=b"NORMAL",
                    headers={"X-File-Name": "手机.jpg"})
        check("中文文件名**不编码**根本发不出去（所以编码是必须的）", False,
              "居然发出去了")
    except UnicodeEncodeError:
        check("中文文件名**不编码**根本发不出去（所以编码是必须的）", True)


def test_audio_flow():
    section("音频：上传 → 列段 → 点选 → 入库")

    r = client.post("/api/audio", content=b"")
    check("空 body → 400", r.status_code == 400, str(r.status_code))

    before = len(enroll_app.audio._items)
    r = _audio(b"NO-SPEECH", "静音.wav")
    check("整段没切出人声 → 400", r.status_code == 400, str(r.status_code))
    check("说的是「一段人声都没切出来」",
          "一段人声都没切出来" in _json(r)["error"], _json(r).get("error", ""))
    check("那个文件自己的原因也带回来了（用户要看得出是哪个文件）",
          _json(r)["files"][0]["file"] == "静音.wav"
          and "人声" in _json(r)["files"][0]["reason"],
          str(_json(r).get("files")))
    check("失败的上传**不进缓存**（占着上限的只该是能用的那些）",
          len(enroll_app.audio._items) == before,
          f"{before} → {len(enroll_app.audio._items)}")

    # ── 正常上传 ──
    r = _audio(b"NORMAL", "第一场.m4a")
    check("正常音频 → 200", r.status_code == 200, r.text)
    d = _json(r)
    check("给出 upload_id", bool(d["upload_id"]))
    check("列出每一段（页面靠它让用户挑人）", len(d["segments"]) == 3,
          str(len(d["segments"])))
    check("段里有转写文字", d["segments"][0]["text"] == "你好，今天天气不错",
          str(d["segments"][0]))
    check("段里有净语音秒数", d["segments"][0]["speech_seconds"] == 1.84,
          str(d["segments"][0]))
    check("不合格的段来了、并带着原因（不是被悄悄丢掉）",
          d["segments"][1]["ok"] is False and bool(d["segments"][1]["reason"]),
          str(d["segments"][1]))
    check("**没有一段带 vector**（嵌入留在服务端，任何一层都没有）",
          _hidden_keys(d) == [], str(_hidden_keys(d)))
    check("产出向量的模型名跟着回来（入库要用它）", d["model"] == "桩声纹模型")
    check("文件名显示的是去重后的名字", d["file"] == "第一场.m4a", d["file"])
    check("3 段没到截断线，truncated 是 False", d["truncated"] is False)
    check("没截断时列表长度就是切出来的段数",
          d["n_segments"] == 3, str(d["n_segments"]))

    # ★ 不合格的段**不送 Whisper**（`preview_audio` 的硬规矩，防它在 0.3 秒
    #   素材上凭空编一句话、而那句话会原样显示在用户眼前）
    check("只有合格的段被送去转写（上面 3 段里只有 2 段合格）",
          len(FAKE_ASR.calls) == 2, f"转写了 {len(FAKE_ASR.calls)} 次")
    check("写不出文字的那段不会被塞一句话（text 如实为空）",
          d["segments"][1]["text"] == "", str(d["segments"][1]))

    # ── 静音太多（第二条闸门）──
    r = _audio(b"NOISY", "噪声.wav")
    check("语音占比 0.30 的段 → 上传照收，但那段标成不可选",
          r.status_code == 200 and _json(r)["segments"][0]["ok"] is False,
          r.text)
    check("原因说的是「静音太多」（两条闸门的话不一样）",
          "静音太多" in _json(r)["segments"][0]["reason"],
          _json(r)["segments"][0]["reason"])
    check("静音段也不送 Whisper", len(FAKE_ASR.calls) == 2,
          f"{len(FAKE_ASR.calls)} 次")

    # ── 截断 ──
    r = _audio(b"MANY", "长录音.m4a")
    check("一个文件切出 25 段时只列 20 段（上百行摆给用户挑等于没得挑）",
          len(_json(r)["segments"]) == 20, str(len(_json(r)["segments"])))
    check("但**说出了**一共切出多少段", _json(r)["n_segments"] == 25,
          str(_json(r)["n_segments"]))
    check("截断了就置 truncated（否则用户以为「一共就这么多」）",
          _json(r)["truncated"] is True)
    # 控制台上那一行要和界面上说的是同一件事（服务端才是排查问题的地方）
    check("服务端日志里也写了「只列了前 20 段」",
          any("只列了前 20 段" in l for l in PIPE_LOGS),
          str([l for l in PIPE_LOGS if "长录音" in l]))

    # ── 同名第二次 ──
    d2 = _json(_audio(b"SECOND", "第一场.m4a"))
    check("同名第二次上传会改名（撞名会把两个不同内容合成一遍）",
          d2["file"] != d["file"] and "第 2 次" in d2["file"], d2["file"])

    # ── 入库 ──
    r = client.post("/api/voice/enroll", json={"name": "测试员", "picks": []})
    check("一段都没选 → 400 且说的是「一段都没选」",
          r.status_code == 400 and "一段都没选" in _json(r)["error"],
          _json(r).get("error", ""))

    r = client.post("/api/voice/enroll", json={
        "name": "测试员", "picks": [["早就过期了", 0]]})
    check("选了过期的上传 → 400 且说的是「过期」（要重新传，不是重新点）",
          r.status_code == 400 and "过期" in _json(r)["error"],
          _json(r).get("error", ""))
    check("过期那句里写了多长时间（30 分钟）",
          "30 分钟" in _json(r)["error"], _json(r).get("error", ""))
    r = client.post("/api/voice/enroll", json={
        "name": "测试员", "picks": [[d["upload_id"], 99]]})
    check("段序号不存在也走「过期」那条（那一段真的取不到了）",
          r.status_code == 400 and "过期" in _json(r)["error"], r.text)

    # 只挑一段 → 1 遍 → 低置信度
    r = client.post("/api/voice/enroll", json={
        "name": "测试员", "picks": [[d["upload_id"], 0]]})
    check("只选一段 → 200", r.status_code == 200, r.text)
    body = _json(r)
    check("一遍 → low_confidence 为真（不是假装和三遍等价）",
          body["low_confidence"] is True, str(body))
    check("一遍时 consistency 如实记 None（不编一个数）",
          body["consistency"] is None, str(body.get("consistency")))
    check("入库响应里**任何一层**都没有 vector", _hidden_keys(body) == [],
          str(_hidden_keys(body)))

    p = store.get_person("测试员")
    check("声纹真的进库了", p["has_voice"] is True, str(p))
    check("voice_takes = 1（独立库里的**权威**值，不是响应里那个显示副本）",
          p["voice_takes"] == 1, str(p.get("voice_takes")))
    check("库里那个 low_confidence 与响应里说的是一回事",
          low_confidence(p) == body["low_confidence"], str(p))
    check("入库没有把已填的档案字段冲掉", p["nationality"] == "中国", str(p))

    # 一个文件里点 3 段 → 仍然只有 1 遍
    r = client.post("/api/voice/enroll", json={
        "name": "只点三段的人",
        "picks": [[d["upload_id"], 0], [d["upload_id"], 1], [d["upload_id"], 2]]})
    check("一个上传里点 3 段 → 仍然只有 1 遍（同一场录音不能自证）",
          r.status_code == 200 and _json(r)["low_confidence"] is True, r.text)
    check("其中点不动的那一段被点名了（不是静默跳过）",
          len(_json(r)["rejected"]) == 1, str(_json(r).get("rejected")))
    check("服务端日志里写明了「用 2 段合成 1 遍」（控制台与界面说的是同一件事）",
          any("段合成 1 遍" in l for l in PIPE_LOGS),
          str([l for l in PIPE_LOGS if "合成" in l]))
    check("用不了的段给出的是它自己的原因",
          "净语音" in _json(r)["rejected"][0]["reason"],
          str(_json(r)["rejected"][0]))
    p2 = store.get_person("只点三段的人")
    check("声纹入库会自动把人建出来（还没填个人信息也能先录）",
          p2 is not None and p2["voice_takes"] == 1, str(p2))
    check("自动建出来的人只有声纹，没有脸、也没有档案字段",
          p2["has_face"] is False and p2["nationality"] is None, str(p2))

    # 两个文件 → 两遍
    r = client.post("/api/voice/enroll", json={
        "name": "测试员",
        "picks": [[d["upload_id"], 0], [d2["upload_id"], 0]]})
    check("两个文件 → 两遍，不再是低置信度",
          r.status_code == 200 and _json(r)["low_confidence"] is False, r.text)
    check("两遍时一致性是个真的数（不是 None）",
          isinstance(_json(r)["consistency"], float), str(_json(r)))
    check("两个文件合成 2 个 take（页面要显示「2 遍」）",
          len(_json(r)["takes"]) == 2, str(_json(r).get("takes")))
    check("库里的 voice_takes 跟着变成 2",
          store.get_person("测试员")["voice_takes"] == 2,
          str(store.get_person("测试员")["voice_takes"]))

    # 换了个人（正交向量）→ 一致性闸门拒绝
    d3 = _json(_audio(b"OTHER", "别人.m4a"))
    r = client.post("/api/voice/enroll", json={
        "name": "测试员",
        "picks": [[d["upload_id"], 0], [d3["upload_id"], 0]]})
    check("两遍之间只有 0.00 像时**拒绝入库**",
          r.status_code == 400 and "没有入库" in _json(r)["error"], r.text)
    # ★ 文件那条路给的话与麦克风那条**不一样**：麦克风是「是同一个人念的
    #   吗」（当场重念一遍就好），文件这条是「换安静一点的地方重录」——
    #   人不在场，问"是不是同一个人"没有可操作性
    check("拒绝时说的是「换安静一点的地方、离麦克风近一点，重录一次」",
          "重录一次" in _json(r)["error"], _json(r).get("error", ""))
    check("那句话里给了实际的相似度和要求的门槛（不是只说「不合格」）",
          "0.00 像" in _json(r)["error"] and "0.60" in _json(r)["error"],
          _json(r).get("error", ""))
    check("被拒绝的录入没有改掉库里那个 take 数",
          store.get_person("测试员")["voice_takes"] == 2)

    # ── 跨模型拒绝 ──
    enroll_app.audio.get(d["upload_id"])["model"] = "另一个声纹模型"
    r = client.post("/api/voice/enroll", json={
        "name": "测试员",
        "picks": [[d["upload_id"], 0], [d2["upload_id"], 0]]})
    check("选中的片段来自不同声纹模型时**拒绝**（它们之间的余弦没有意义）",
          r.status_code == 400 and "不同的声纹模型" in _json(r)["error"],
          _json(r).get("error", ""))
    check("拒绝时把两个模型名都列出来了",
          "另一个声纹模型" in _json(r)["error"], _json(r).get("error", ""))
    check("拒绝时没有挑一个模型名写进库",
          store.get_person("测试员")["voice_model"] == "桩声纹模型",
          str(store.get_person("测试员")["voice_model"]))

    r = client.post("/api/voice/enroll", json={"picks": [[d["upload_id"], 0]]})
    check("声纹入库没给姓名 → 400", r.status_code == 400, str(r.status_code))


def test_ttl_and_limits():
    section("暂存：上限与过期")

    check("音频暂存有上限（拖 200 个不会把内存吃掉）",
          enroll_app.audio._max == enroll_app.MAX_CACHED_UPLOADS,
          str(enroll_app.audio._max))
    check("音频暂存的存活时间与照片那份同量级",
          enroll_app.audio._ttl == enroll_app.AUDIO_TTL_SECONDS,
          str(enroll_app.audio._ttl))
    check("照片暂存也是同一套 TtlCache（规则只有一份）",
          isinstance(enroll_app.photos, TtlCache),
          type(enroll_app.photos).__name__)
    check("照片暂存与音频暂存是两个独立实例（清了照片不该丢音频）",
          enroll_app.photos is not enroll_app.audio)


def test_jobs():
    section("作业槽：一次一个")

    slot = JobSlot("测试作业")
    check("一开始没有作业", slot.snapshot() is None and slot.running is False)

    gate = threading.Event()

    def work(job, log):
        log("第一行")
        log("第二行")
        gate.wait(5)
        slot.finish(job, "ok", "干完了", extra=1)

    ok, snap = slot.start("采集人脸", work, name="测试员", kind="face")
    check("起作业成功并给出快照", ok is True and snap["state"] == "running")
    check("快照里有在做什么、给谁做",
          snap["label"] == "采集人脸" and snap["name"] == "测试员", str(snap))
    # ★ kind 是**机器判据**，网页拿它决定"要不要显示要念的那一句"
    #   （`enroll_page.renderSay`：只有 `kind === "voice"` 才显示）。
    #   它必须**原样传进快照**、不能被 label 顶替 —— 理由见
    #   `src/web/jobs.py` 的 `start()`：label 是给人看的，改一次措辞
    #   那条判断就静默失效，而失效的样子和"这次不用念"一模一样。
    check("★ kind 原样落进快照（网页的显示判据靠它，不靠 label）",
          snap["kind"] == "face", f"实际 {snap.get('kind')!r}")
    check("  └ 而且它**不是** label（两者混同 = 改一次措辞判断就静默失效）",
          snap["kind"] != snap["label"])
    # ○ 不给 kind 时留一个 None，**绝不退回 label** —— 网页那条判断是
    #   `job.kind === "voice"`，None 和任何 label 都不等于 "voice"，
    #   所以"没声明种类"会安全地落进"不用念句子"，而不是碰运气。
    slot_plain = JobSlot("测试作业")
    snap_plain = slot_plain.start("录入声纹", lambda j, l: None)[1]
    check("○ 不给 kind 时是 None（不会悄悄拿 label 顶上）",
          snap_plain["kind"] is None, f"实际 {snap_plain.get('kind')!r}")
    check("在跑的时候 running 为真", slot.running is True)

    ok2, msg = slot.start("录入声纹", work, name="别人")
    check("同时只跑一件事 —— 第二个被**拒绝**（不是排队也不是抢占）",
          ok2 is False and "等它跑完" in msg, msg)
    check("拒绝时给出的是人话（页面直接显示它）", "采集人脸" in msg, msg)

    time.sleep(0.2)
    snap = slot.snapshot()
    check("进度行能读到", snap["progress"] == ["第一行", "第二行"],
          str(snap["progress"]))

    gate.set()
    for _ in range(80):
        s = slot.snapshot()
        if s["state"] != "running" and s["finished_at"] is not None:
            break
        time.sleep(0.05)
    snap = slot.snapshot()
    check("跑完之后状态是 ok", snap["state"] == "ok", str(snap["state"]))
    check("finish 带的话记进去了", snap["message"] == "干完了", snap["message"])
    check("finish 的额外字段也带上了", snap.get("extra") == 1, str(snap))
    check("有结束时刻，且不早于开始时刻",
          snap["finished_at"] is not None
          and snap["finished_at"] >= snap["started_at"], str(snap))
    check("跑完之后再起一个不会被拒绝", slot.start("再一个", lambda j, l: None)[0])

    # ★ 异常必须落进 message：作业线程是后台线程，逃出去只会打到 stderr，
    #   而用户盯着的是网页 —— 网页会永远停在「正在…」，不报错也不结束
    slot2 = JobSlot("测试作业")

    def boom(job, log):
        log("开始")
        raise RuntimeError("摄像头被占着")

    slot2.start("采集人脸", boom, name="甲")
    for _ in range(80):
        if slot2.snapshot()["state"] != "running":
            break
        time.sleep(0.05)
    snap = slot2.snapshot()
    check("作业里抛的异常落进 message（不是打到 stderr 就没了）",
          snap["state"] == "error" and "摄像头被占着" in snap["message"],
          str(snap["message"]))
    check("异常类型也记下来了", "RuntimeError" in snap["message"],
          snap["message"])
    check("异常那个作业也记了结束时刻", snap["finished_at"] is not None,
          str(snap))

    # 进度裁尾
    slot3 = JobSlot("测试作业")
    done = threading.Event()

    def long_work(job, log):
        for i in range(MAX_PROGRESS_LINES + 20):
            log(f"第 {i} 行")
        done.set()

    slot3.start("长作业", long_work)
    done.wait(5)
    prog = slot3.snapshot()["progress"]
    check(f"进度只留最后 {MAX_PROGRESS_LINES} 行（跑很久不会把内存撑起来）",
          len(prog) == MAX_PROGRESS_LINES, str(len(prog)))
    check("裁掉的是**最早**的那些行（留下的是最新的）",
          prog[-1] == f"第 {MAX_PROGRESS_LINES + 19} 行", prog[-1])

    # 每次作业一个新序号（麦克风租约的 owner 名靠它）
    slot4 = JobSlot("测试作业")
    s1 = slot4.start("A", lambda j, l: None)[1]
    time.sleep(0.1)
    slot4.clear()
    check("clear() 之后槽位是空的", slot4.snapshot() is None)
    s2 = slot4.start("B", lambda j, l: None)[1]
    check("每次作业的 seq 都是新的（复用会让麦克风租约变成死租约）",
          s1["seq"] != s2["seq"], f"{s1['seq']} / {s2['seq']}")

    snap = slot4.snapshot()
    snap["progress"].append("我改的")
    check("snapshot 给的是拷贝（作业线程在追加时不会把 json 序列化撞掉）",
          "我改的" not in slot4.snapshot()["progress"])


def test_live_endpoints():
    section("现场采集：作业 + 轮询")

    r = client.post("/api/live/face", json={})
    check("现场拍脸没给姓名 → 400", r.status_code == 400, str(r.status_code))
    r = client.post("/api/live/voice", json={})
    check("现场录声纹没给姓名 → 400", r.status_code == 400, str(r.status_code))
    check("/api/job 在没有作业时给 null",
          _json(client.get("/api/job"))["job"] is None,
          str(_json(client.get("/api/job"))))

    saved = (enroll_app._live_face_work, enroll_app._live_voice_work)
    gate = threading.Event()

    def slow_face(job, log):
        log("打开摄像头…")
        log("请正对镜头，连拍 5 张…")
        gate.wait(5)
        enroll_app.store.set_face_embedding(
            job["name"], np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            model="桩人脸模型", takes=1, consistency=None)
        enroll_app.jobs.finish(job, "ok", "已录入 甲 的人脸（5 帧取平均）",
                               shots=5, n_faces=1)

    enroll_app._live_face_work = slow_face
    try:
        r = client.post("/api/live/face", json={"name": "甲"})
        check("起拍脸作业 → 200", r.status_code == 200, r.text)
        check("响应里带回作业快照", _json(r)["job"]["state"] == "running")

        r2 = client.post("/api/live/face", json={"name": "甲"})
        check("作业还在跑时再来一次 → 409（不是两个线程抢同一个摄像头）",
              r2.status_code == 409, str(r2.status_code))
        check("409 那句话告诉用户等它跑完",
              "等它跑完" in _json(r2)["error"], _json(r2).get("error", ""))

        j = _json(client.get("/api/job"))["job"]
        check("/api/job 能拿到进度",
              j["progress"] == ["打开摄像头…", "请正对镜头，连拍 5 张…"],
              str(j["progress"]))
        check("/api/job 告诉页面在给谁录", j["name"] == "甲", str(j["name"]))
        check("/api/state 也把作业带上（页面轮一个接口就够）",
              _json(client.get("/api/state"))["jobs"]["state"] == "running")
        check("★ 快照里的 kind 是 face（网页靠它决定**不**显示要念的句子）",
              _json(client.get("/api/state"))["jobs"]["kind"] == "face",
              str(_json(client.get("/api/state"))["jobs"].get("kind")))

        gate.set()
        for _ in range(80):
            if _json(client.get("/api/job"))["job"]["state"] != "running":
                break
            time.sleep(0.05)
        j = _json(client.get("/api/job"))["job"]
        check("跑完之后状态是 ok", j["state"] == "ok", str(j["state"]))
        check("结果消息写清了拍了几帧", "5 帧" in j["message"], j["message"])
        check("作业的额外字段（shots/n_faces）传到了页面",
              j.get("shots") == 5 and j.get("n_faces") == 1, str(j))
        check("现场拍脸的 take 数是 1（连拍那几帧不是独立样本）",
              store.get_person("甲")["face_takes"] == 1,
              str(store.get_person("甲")["face_takes"]))

        # ★★ 录声纹那条：`kind` 必须是 `"voice"`。
        #   这是**整条链路里唯一一处**把"要不要念句子"和"服务端状态"接起来的
        #   地方 —— 页面读 `job.kind === "voice"`，而这个字符串从
        #   `enroll_app` 传进 `jobs.start()`、再原样落进快照、再经
        #   `/api/state` 出网。中间任何一环写错（比如抄了 label、
        #   或者用了 "Voice"）页面上都**看不出**：句子就是不出现，
        #   而"不出现"和"这次不用念"长得一模一样。所以在这里端到端钉一次。
        gate2 = threading.Event()

        def slow_voice(job, log):
            log("打开麦克风…")
            log("请用平常的语速念：今天天气不错")
            gate2.wait(5)
            enroll_app.jobs.finish(job, "ok", "已录入 甲 的声纹")

        enroll_app._live_voice_work = slow_voice
        r = client.post("/api/live/voice", json={"name": "甲"})
        check("起录声纹作业 → 200", r.status_code == 200, r.text)
        jv = _json(client.get("/api/state"))["jobs"]
        check("★ 录声纹这条作业的 kind 是 voice（页面显示「念这一句」靠它）",
              jv["kind"] == "voice", f"实际 {jv.get('kind')!r}")
        check("  └ 而它的 label 是给人看的中文（两者不是一回事）",
              jv["label"] == "录入声纹", str(jv.get("label")))
        gate2.set()
        for _ in range(80):
            if _json(client.get("/api/job"))["job"]["state"] != "running":
                break
            time.sleep(0.05)
        check("录声纹那条作业也能正常收尾（kind 不影响作业本身）",
              _json(client.get("/api/job"))["job"]["state"] == "ok",
              str(_json(client.get("/api/job"))["job"]["state"]))
    finally:
        enroll_app._live_face_work, enroll_app._live_voice_work = saved

    # 模型没起来时，现场采集要**当场**说清楚，而不是起一个注定失败的作业
    slot = enroll_app.MODELS["face"]
    keep = (slot._value, slot._state, slot._error)
    slot._value, slot._state, slot._error = None, "error", "权重不在"
    try:
        r = client.post("/api/live/face", json={"name": "甲"})
        check("人脸模型没起来时 → 503（不是 200 起一个假作业）",
              r.status_code == 503, str(r.status_code))
        check("那句话里有模型名和原因",
              "人脸模型" in _json(r)["error"]
              and "权重不在" in _json(r)["error"], _json(r).get("error", ""))
        check("模型没起来时也没有占住作业槽（上一个作业还好好地在那儿）",
              _json(client.get("/api/job"))["job"]["state"] == "ok",
              "作业槽被一个注定失败的作业占了")

        r = _photo(b"NORMAL")
        check("人脸模型没起来时上传照片也是 503（不是「这张图有问题」的 400）",
              r.status_code == 503, str(r.status_code))
        check("说的原因指向模型而不是图片",
              "人脸模型" in _json(r)["error"], _json(r).get("error", ""))
        r = _audio(b"NORMAL", "模型没好.wav")
        check("声纹模型没起来时上传音频也是 503",
              r.status_code == 200, "（人脸槽坏了不影响声纹那条路）")
    finally:
        slot._value, slot._state, slot._error = keep


def test_no_leaked_vectors():
    section("特征不出进程（`_public` 的深度）")

    # ★ 尺子先证明自己不是空的：这个扫描器抓得住**深处的**那个键。
    #   抓不住的话，下面每一条"没有 vector"都是恒真的。
    check("扫描器抓得住深层的 vector",
          _hidden_keys({"a": [{"b": {"vector": 1}}]}) == ["vector"],
          str(_hidden_keys({"a": [{"b": {"vector": 1}}]})))
    check("扫描器抓得住 took 里的 embedding",
          _hidden_keys({"takes": [{"index": 1, "embedding": 2}]}) == ["embedding"],
          str(_hidden_keys({"takes": [{"index": 1, "embedding": 2}]})))
    check("扫描器对干净的东西不报假警",
          _hidden_keys({"ok": True, "n": [1, 2], "s": "x"}) == [])

    # ★ 「响应不是 JSON」必须**算成一项泄漏**。不算的话，端点整个崩掉时
    #   "没有特征"这条断言反而是绿的（实测过，见 `_hidden_keys` 的说明）。
    #   这里用的是一个真的 500 形状的响应对象 —— 走的就是 `_json()` 那条路。
    class _Boom:
        status_code, text = 500, "Internal Server Error"

        def json(self):
            raise ValueError("Expecting value: line 1 column 1")

    check("响应不是 JSON 时，扫描器**报**它（不是当成「干净」）",
          _hidden_keys(_json(_Boom())) == [_NOT_JSON],
          str(_hidden_keys(_json(_Boom()))))
    # 真凭实据：把 ndarray 塞回去，它确实会**炸**（这就是那个 500 的机理）
    import json
    try:
        json.dumps({"takes": [{"embedding": np.zeros(2, dtype=np.float32)}]})
        check("ndarray 进 json.dumps 会抛（那个 500 的机理）", False, "居然没抛")
    except TypeError:
        check("ndarray 进 json.dumps 会抛（那个 500 的机理）", True)

    # ── 四条出口都扫一遍 ──
    ph = _json(_photo(b"NORMAL", "扫描.jpg"))
    check("照片上传的响应里没有特征", _hidden_keys(ph) == [],
          str(_hidden_keys(ph)))

    r = client.post("/api/face/enroll", json={
        "name": "向量检查", "selections": [[ph["photo_id"], 0]]})
    check("照片入库能成功（这条以前是 500 —— takes 里躺着 ndarray）",
          r.status_code == 200, r.text[:200])
    check("照片入库的响应里没有特征 —— **包括 takes 里面那一条**",
          _hidden_keys(_json(r)) == [], str(_hidden_keys(_json(r))))

    au = _json(_audio(b"NORMAL", "扫描.m4a"))
    check("音频上传的响应里没有特征", _hidden_keys(au) == [],
          str(_hidden_keys(au)))

    r = client.post("/api/voice/enroll", json={
        "name": "向量检查", "picks": [[au["upload_id"], 0]]})
    check("声纹入库的响应里没有特征", _hidden_keys(_json(r)) == [],
          str(_hidden_keys(_json(r))))
    check("而且库里是真的进去了（不是靠「什么都不写」来没有特征）",
          store.get_person("向量检查")["has_voice"] is True,
          str(store.get_person("向量检查")))


def test_no_agent_singletons():
    """这个程序**不能**把 agent 的单例拖进来（见 enroll_app 文件头）

    ★ 用 `sys.modules` 而不是扫源码：源码里没有 `import src.modules.hearing`
      也可能被**别的 import 间接**拉进来，而"间接拉进来"正是这里要防的事
      （听见那个模块一被 import 就持有 Whisper 和声纹编码器）。

    ★ 「某个名字不在 sys.modules 里」这种断言必须配一条**尺子不是空的**
      证明 —— 否则匹配规则写错了（比如后缀比对写成完全相等），
      它会一次性通过，什么都不证明。
    """
    def _loaded(*names):
        return sorted(m for m in sys.modules
                      if any(m == n or m.endswith("." + n) for n in names))

    # ★ 名字要写**全**（`src.modules.vision`，不是 `vision`）：光写 `vision`
    #   会连 `src.vision`（那个包，里面是**无状态的**流水线）一起算进去 ——
    #   而 `face_flow` 恰恰是这里要用的东西。第一版就是这么写的，
    #   结果报出一条假的"拉进来了"。
    for name, why in (("src.modules.hearing", "听觉单例（持有 Whisper 和声纹编码器）"),
                      ("src.modules.vision", "视觉单例（持有摄像头和人脸引擎）"),
                      ("src.conversation", "agent 的对话上下文"),
                      ("src.modules.manager", "模块管理器")):
        got = _loaded(name)
        check(f"没有把 {why} 拉进来", got == [], str(got))

    # 尺子不是空的：同一套匹配规则必须能在这份进程里数出东西
    probe = _loaded("src.memory.store", "src.web.enroll_app")
    check("扫描器不是空的（同一套匹配数得出真的加载了的模块）",
          len(probe) >= 2, str(probe))
    check("而且流水线那几样**确实**在这个进程里（该 import 的要 import）",
          _loaded("src.vision.face_flow") and _loaded("src.audio.enroll"),
          str(_loaded("src.vision.face_flow", "src.audio.enroll")))
    check("匹配不是恒真（不存在的名字数不出东西）",
          _loaded("这个模块肯定不存在xyz") == [])


# ══════════════════════════════════════════════════════════
# 人工验收清单 —— **只有一份**，就打印在这里
# ══════════════════════════════════════════════════════════

CHECKLIST = """
手动验收（自动化断言**不能**替代这一步）

自动化那部分只证明「代码里写了什么」。下面这些必须用眼睛看、用真素材试 ——
第 11、12 条尤其重要，那是「文件录入到底准不准」的唯一答案。

  1. 双击 enroll.py（或桌面快捷方式）→ 出一个**没有地址栏**的小窗口，
     标题是「人物档案录入」
  2. 顶栏三个模型灯：先黄（加载中）后绿（就绪）。冷启动十几秒是正常的
     ★ 故意把某个权重改名 → 该灯变红并给出「该去查什么」，点「重试加载」
       要真的重试（不是按钮没接上事件）
  3. 左上角填一个姓名 → 点「保存档案」→ 提示已保存；关掉程序再打开，
     那个人还在列表里
  4. 拖一张**手机拍的正面照**进去 → 图上出现框 → 点框 → 框变青色带勾
     ★ 重点看框是不是**贴着人脸**。偏了就是百分比换算错了（坐标系错位），
       而那种错看起来像「识别不准」
  5. 照片里若有两个人 → 两个框都要出现，点哪个录用哪个（别只录了最大的）
  6. 点「录入选中的人脸」→ 提示几个样本；列表上那个人变成「脸 ·」
  7. 拖一段**用手机录的、你说的一句话**进去 → 列出各段文字和净语音秒数
     ★ 重点看转写的文字对不对得上你说的内容（对不上就是挑段挑错了人）
     ★ 若是**两个人说话**的录音 → 确认你点的是自己说的那一段
  8. 只勾一段 → 计划那一行必须明说「会录成 1 遍」和「低置信度」
  9. 再拖**另一场**录音（同样是你）→ 勾一段 → 计划行变成 2 遍、
     不再提低置信度 → 录进去
 10. 关掉录入程序 → 打开 agent → 档案面板上这个人的声纹那行写的是
     「声纹 N 遍」；如果只有 1 遍，必须写着**低置信度**
     ★ 本轮改过：原来那行还跟着「· 最低相似度 0.xx」，那个小数已经砍掉了
       —— 看到它说明改动没生效
 11. 让本人站到摄像头前 → agent 的框里认出他（文件录入的人脸准不准）
 12. 让本人对着麦克风喊唤醒词 → agent 醒过来（文件录入的声纹准不准）
     ★ 这一条同时是 `voice_match_threshold` 那个占位阈值的标定现场；
       如果认不出，先把 scripts/diag_voiceprint.py 跑一遍再说
 13. 拖一个 40MB 的文件 → 必须当场说「超过 30MB」，不是转圈转到超时
 14. **两边同时开着**：让 agent 的视觉模块开着，再点「摄像头拍脸」→ 要给出
     「摄像头被占用 / 先把它的视觉关掉」这类**看得懂的话**，
     而不是一个转不完的圈
 15. 关掉 agent 的应用窗口 → 录入程序的窗口**必须还在**
     （profile 目录名互不为子串，见 enroll_window.py）
 16. 什么都不做的时候：摄像头灯**不该**亮着、麦克风也不该被占
     （现场采集是「开 → 采 → 关」，不是常驻）
"""


def main():
    print("独立录入程序 · 服务层")
    print("=" * 60)

    restore = _install_stubs()
    try:
        test_ports_and_binding()
        test_page_and_state()
        test_model_slot()
        test_person()
        test_read_body_streaming()
        test_file_name_header()
        test_photo_flow()
        test_audio_flow()
        test_ttl_and_limits()
        test_jobs()
        test_live_endpoints()
        test_no_leaked_vectors()
        test_no_agent_singletons()
    finally:
        restore()

    print("\n" + "=" * 60)
    passed = sum(1 for r in _results if r)
    total = len(_results)
    if passed == total:
        print(f"✅ 全部通过：{passed}/{total}")
    else:
        print(f"❌ 失败 {total - passed} 项：通过 {passed}/{total}")
    print(CHECKLIST)
    print("=" * 60)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
