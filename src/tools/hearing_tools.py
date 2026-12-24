"""听觉工具 - 给 LLM 的门面（薄层）

## 工具薄，模块厚

这里只做三件事：转参数、调 `src/modules/hearing.py` 的单例、把结果整理成中文。
**不加载模型、不开麦克风**（除了 `voice_register` —— 它借一次租约，理由见下）。

## 为什么只有两个，而砍掉的更多

| 砍掉的 | 理由 |
|---|---|
| `identify_speaker()` | **这是 `face_identify` 被砍的音频双胞胎**。答案已经持续写进记忆（`voice_command.subject`），留着是"多一条答错的路" |
| `listen_now()` | 模块**一直在听**。"现在开始听"会给用户一个错误的心智模型：以为它平时不听 |
| `set_wake_word(text)` | 唤醒词是**配置**不是动作。而且"从模糊的话里判断用户想改成什么"正是项目硬原则禁止的语义归类。改成 `/voice wake <词>` |
| `query_transcripts()` | `query_events(event_type="voice*", subject=...)` 已经覆盖 |

留下两个，各有一个不可替代的理由：

  · **`voice_status`** 堵的是"模型编造"。用户问「你能听见我吗」，模块关着时
    模型没有工具可查，只能硬答"我能听见你"。它纯读状态、不碰设备，
    所以**模块关着也能调** —— 这一点必须保住，否则它堵不住那个漏洞。
  · **`voice_register`** 是 `face_register` 的同位体。不造它，"记住我的声音"
    就永远做不到。

★ 两个工具在模块关闭时都**不摘除**（见 `src/modules/base.py` 文件头规则 1），
  而是返回可读的中文拒绝语。
"""

import time

from src.modules.hearing import hearing
from src.modules.manager import manager
from src.modules.microphone import microphone
from src.tools.registry import registry

_MODULE_OFF = (
    "听觉模块当前没有开启，我此刻听不到任何声音，不能凭空回答。"
    "需要用命令行执行 /modules on hearing，或在网页侧边栏把 hearing 打开。"
)

#: 借租约时用的 owner 名。**必须和 hearing 的不一样** ——
#: 见 `voice_register` 里的说明。
_LEASE_OWNER = "voice_tool"


def _ago(ts):
    """人话版的时间差。模型看到"3 分钟前"比看到一串 epoch 数字有用得多。"""
    if not ts:
        return None
    d = max(0.0, time.time() - float(ts))
    if d < 60:
        return f"{d:.0f} 秒前"
    if d < 3600:
        return f"{d / 60:.0f} 分钟前"
    if d < 86400:
        return f"{d / 3600:.1f} 小时前"
    return f"{d / 86400:.1f} 天前"


def voice_status() -> dict:
    """听觉能力自检：现在能不能听见、认不认得出你、最近听到了什么

    存在的理由不是"多一个信息"，而是**堵住模型编造的漏洞**。
    用户问「你能听见我吗」「我的声纹录进去了吗」，若模块关着，
    模型没有工具可查就只能照 system prompt 硬答"我能听见你"。

    ★ 它**纯读状态，不碰麦克风、不加载模型**，所以模块关着也能调。
      返回里的 `last_heard` 是**最近一次听到的语音**（时间/说话人/文字/
      有没有命中唤醒词）—— 用户喊了没反应时会问"你听见了吗"，
      这个字段能给出诚实答案（"听见了，但声纹没匹配上，最像 0.41"）。
    """
    running = hearing.running
    enabled = manager.is_enabled("hearing")
    st = hearing.status()
    mic = microphone.status()

    people = st.get("registered") or 0

    last = st.get("last")
    last_heard = None
    if last:
        last_heard = {
            "when": _ago(last.get("at")),
            "seconds": last.get("seconds"),
            "speech_seconds": last.get("speech_seconds"),
            "speaker": last.get("speaker"),
            "score": last.get("score"),
            "identity": last.get("status"),
            "text": last.get("text") or "",
            "wake_word_hit": bool(last.get("wake")),
            "note": last.get("note") or "",
        }

    notes = []
    if not running:
        notes.append("听觉模块没开，我现在听不到任何声音，也不知道刚才有谁说了什么。")
    elif mic["state"] == "lost":
        notes.append("听觉模块在跑，但麦克风读不到数据（可能被拔了或被别的程序占用），"
                     "此刻其实听不见。")
    elif people == 0:
        notes.append("库里一条声纹都没有 —— 谁都不能被认成主人，"
                     "唤醒词不会触发任何事。需要先录入声纹。")
    if st.get("thresholds_placeholder"):
        notes.append(st["thresholds_placeholder"])

    return {
        "hearing_module": "running" if running else "stopped",
        "hearing_enabled": enabled,
        "microphone": {
            "state": mic["state"],
            "device": mic["device_name"] or None,
            "sample_rate": mic["sample_rate"],
            "chunk_ms": mic["chunk_ms"],
            "dropped_frames": mic["dropped_total"],
        },
        "wake_words": st.get("wake_words") or [],
        "registered_with_voice": people,
        "last_heard": last_heard,
        "counters": {
            "segments": st["stats"].get("segments"),
            "voice_commands": st["stats"].get("commands"),
            "wake_near_miss": st["stats"].get("wake_near_miss"),
            "rejected_wake_words": st["stats"].get("unknown_events"),
        },
        "note": " ".join(notes) or "听觉正常，正在听。",
    }


def voice_register(name: str) -> dict:
    """让一个人念几句话，把他的**声音**记下来，之后就能听声音认出他。

    Args:
        name: 这个人叫什么。用用户平时叫他的称呼（"我"就填用户自己的名字）。
              会和已有人脸记录合并到同一个人身上。

    Returns:
        {"status": "ok"/"error", "message": ...}
    """
    if not hearing.running:
        return {"status": "error", "message": _MODULE_OFF}

    # ★ 借一份**新的**租约（owner 与 hearing 不同），不蹭 hearing 那份。
    #   租约的队列是**一条音频流一个消费者**：两个消费者抢同一个队列，
    #   每一帧只会被其中一方拿到 —— hearing 那边会看到一段段断裂的音频，
    #   silero 在每个断点上都会报一个假的语音边界。
    #   新租约 = 同一条设备、各自的队列，两边都能拿到全部帧
    #   （这正是 `test_microphone.py` 里"两个租约都能拿到全部帧"断言的那件事）。
    try:
        lease = microphone.lease(_LEASE_OWNER)
    except Exception as e:
        return {"status": "error",
                "message": f"拿不到麦克风：{type(e).__name__}: {e}"}

    from src.audio.enroll import enroll, plan, summarize

    p = plan()
    lines = []

    def log(text):
        lines.append(str(text))

    try:
        r = enroll(lease, name, log=log, embedder=hearing.voice_embedder)
    except Exception as e:
        return {"status": "error",
                "message": f"录入失败：{type(e).__name__}: {e}"}
    finally:
        lease.close()

    if not r["ok"]:
        return {"status": "error",
                "message": f"没能录上 {name} 的声纹：{r['reason']}",
                "log": lines}

    return {
        "status": "ok",
        # ★ 这句话原来是**第三份**副本（另外两份在 app.py 和 enroll_app.py），
        #   而且它**写死了「三遍」** —— 紧挨着的 `len(r['takes'])` 明明是真读数，
        #   改一次 `enroll_takes` 它就开始说假话，而没有任何东西会报红。
        #   那个 `:.2f` 同样是哑雷：单遍录入（`allow_single`）时 consistency 是
        #   None，直接 TypeError。走 summarize 一处实现，两个毛病一起没有。
        "message": summarize(r, name),
        "takes": r["takes"],
        "consistency": r["consistency"],
        "log": lines,
    }


# ─── 注册工具 ───

registry.register(
    name="voice_status",
    description=(
        "查听觉模块现在是什么状态：麦克风开没开、能不能听见、"
        "当前唤醒词是什么、有没有已经登记过声纹的人、"
        "以及**最近一次听到的语音**（时间、说话人、说了什么、有没有叫醒它）。"
        "**当用户问「你能听见我吗」「你听见我说的了吗」「我的声纹录好了吗」"
        "「唤醒词是什么」时，先调这个。**"
        "如果返回 hearing_module 是 stopped，就如实告诉用户你听不见，"
        "不要凭想象回答 —— 那时候你确实什么都不知道。"
        "用户抱怨「喊了没反应」时，看 last_heard：它可能听见了，"
        "只是声纹没匹配上（identity 和 score 会写明）。"
    ),
    func=voice_status,
    parameters={},
)

registry.register(
    name="voice_register",
    description=(
        "给一个人登记声纹，之后就能靠声音认出他。"
        "**它必须和用户配合，调用顺序不能错**：先对用户说"
        "「请用平常的语速念三遍：今天天气不错，我准备出门走走」，"
        "等用户答应之后就**立刻**调用本工具 —— 它会等大约 10 秒，"
        "期间不要做别的事。"
        "录完之后才能回答用户。"
        "如果用户当时不方便说话（在开会、旁边很吵），就别调用，"
        "先问一句什么时候方便。"
        "模块没开时会返回失败，这时应该说「听觉模块没开」，"
        "并提示用户执行 /modules on hearing。"
    ),
    func=voice_register,
    parameters={
        "name": {
            "type": "str",
            "description": "这个人叫什么。用用户平时对他的称呼（如「妈妈」「小王」）；"
                           "如果用户说「记住我的声音」，就填用户本人的名字。",
        },
    },
)
