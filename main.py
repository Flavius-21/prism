"""Personal Machine Agent - 主入口

双击启动请用 `launch.py`（它负责单实例、工作目录、崩溃日志、应用窗口），
这个文件是纯命令行入口。
"""

import argparse
import os
import sys
from pathlib import Path

# 确保项目根目录在 Python 路径中
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.context import DEFAULT_MAX_TURNS
from src.agent.llm_factory import (
    create_llm,
    describe_profile,
    list_profiles,
    load_config,
)
from src.conversation import conversation
from src.tools import load_all


HELP_TEXT = """可用命令：
  /llm              查看当前模型，以及所有可切换的配置档
  /llm <名称>       切换模型（例如 /llm deepseek），无需重启
  /modules          查看常驻模块的状态与依赖
  /modules on <名>  打开模块（例如 /modules on vision）
  /modules off <名> 关闭模块，真正释放摄像头 / 端口
  /modules check <名> 只做依赖检查，不启停
  /voice            查看声纹状态与当前唤醒词
  /voice enroll <名> 录声纹（念三遍，约 20 秒）
  /voice test       说一句，看它认为你是谁（不写记忆）
  /voice list       列出已录声纹的人
  /voice drop <名>  删除某人的声纹（不影响人脸）
  /voice wake [词]  查看或修改唤醒词（立即生效，只动配置里那一行）
  /voice reply [on|off] 回答要不要念出来（不带参数 = 看当前值）
  /clear            清空对话上下文，重新开始
  /help             显示本帮助
  /quit             退出（也可直接输入 quit / exit / q）
                    关掉 POI 应用窗口 / 终端窗口 = 同样退出整个 agent
其余输入都会作为指令交给 Agent。"""


def setup_tools() -> None:
    """加载所有工具模块，触发注册

    清单在 `src.tools.TOOL_MODULES` 里 —— 网页入口也要用同一份，
    复制到这里迟早会漂移（表现是「网页里能用的工具 CLI 里没有」）。
    """
    names, failed = load_all(verbose=False)

    print(f"\n📦 已注册 {len(names)} 个工具:")
    for name in names:
        print(f"   • {name}")

    if failed:
        print(f"\n⚠️  {len(failed)} 个模块未能加载（对应工具本轮不可用）:")
        for label, e in failed:
            print(f"   ✗ {label}: {type(e).__name__}: {e}")
        print("   装好依赖后重启即可启用。")


def bootstrap_modules(ui: bool = False) -> None:
    """注册常驻模块，按用户意图启动，并装上退出兜底

    与 setup_tools 的区别：工具是「给 LLM 的门面」，加载即完成；
    模块是「真正干活的常驻体」，注册之后还要按状态逐个启动。

    ## 核心模块与开关模块是两条路

    `CORE_MODULES`（见 src/modules/__init__.py）**无条件启动**；其余模块
    一律尊重 data/modules.json 里的用户意图。

    这两条路必须分开。把 web 也做成纯开关的话，用户上一次随手
    `/modules off web`，下次双击启动器就得到一个没有任何界面的 agent ——
    而且不会报错，只会「看起来没反应」。

    启动失败的模块只记账，不影响其他模块 —— 保住「缺一个依赖不影响全局」
    这条性质（它已经在工具层成立，模块层也要成立）。
    """
    from src.modules import CORE_MODULES, UI_MODULE, register_builtin
    from src.modules.manager import manager

    register_builtin()
    manager.install_atexit()

    # 依赖报告：先让用户看到哪些能跑、哪些不能，以及为什么
    #
    # 这里问的是「模块自己在这台机器上能不能跑」（module.check()），**不是**
    # manager.check() —— 后者把「依赖的模块还没启动」也算成不可用，而这份报告
    # 是在启动之前打的，那时依赖当然都还没起来。用它的话每个有依赖的模块都会
    # 被打上 ✗「依赖的模块未运行」，和同一屏里那个 ✓ 的核心模块互相矛盾。
    # 依赖到底满不满足，交给下面的启动结果说，那时才是真的知道。
    print("\n🧩 常驻模块:")
    for row in manager.list_modules():
        module = manager.get(row["name"])
        try:
            ok, why = module.check()
        except Exception as e:
            ok, why = False, f"依赖检查出错: {type(e).__name__}: {e}"

        if row["name"] in CORE_MODULES:
            want = "核心"          # 不受开关影响，每次启动都开
        elif ui and row["name"] == UI_MODULE:
            want = "窗口"          # 这一次启动会把它打开
        else:
            want = "启用" if row["enabled"] else "关闭"

        deps = f"  ← 依赖 {'、'.join(module.depends_on)}" if module.depends_on else ""
        print(f"   {'✓' if ok else '✗'} {row['name']:<10} [{want}] "
              f"{row['description']}{deps}")
        if not ok:
            print(f"      └─ {why}")

    results = {}
    for name in CORE_MODULES:
        if name in manager:
            results[name] = manager.start(name)

    for name in manager.names():
        if name in CORE_MODULES or not manager.is_enabled(name):
            continue
        results[name] = manager.start(name)

    started = [n for n, (ok, _) in results.items() if ok]
    failed = [(n, m) for n, (ok, m) in results.items() if not ok]

    if started:
        print(f"\n   ▶ 已启动: {'、'.join(started)}")
    for name, msg in failed:
        print(f"   ✗ {name} 启动失败: {msg}")

    web = manager.get("web")
    if web is not None and web.running:
        print(f"   🌐 网页界面: {web.status()['url']}")

    # 应用窗口：启动器（--ui）保证它这次一定开着。它 depends_on=("web",)，
    # 但 web 在上面那轮核心启动里已经独立保证了，不靠依赖机制兜着
    #
    # 它可能已经被上面那轮开关启动过了（上次启动器把 enabled 记成了真），
    # 那时它已经出现在「已启动」里，不重复报第二次
    if ui:
        window = manager.get(UI_MODULE)
        if window is None or not window.running:
            ok, msg = manager.start(UI_MODULE)
            print(f"   {'🪟' if ok else '✗'} {msg}")

    print("   输入 /modules 查看与开关模块")


def stop_everything() -> dict:
    """显式停一遍所有模块（包括应用窗口）。返回 {name: (ok, msg)}

    atexit 是兜底，不是唯一路径：不做的话摄像头句柄和 web 端口会留在系统里，
    下次启动表现为「摄像头被占用」，而且看不出是上次留下的。

    停的顺序由 manager 管（注册的逆序）—— 应用窗口注册得最晚，所以先被关掉，
    不会出现「窗口还开着但底下的服务已经没了」的空壳。
    """
    from src.modules.manager import manager

    stopped = manager.stop_all()
    if stopped:
        print(f"🧹 已停止模块: {'、'.join(stopped)}")
    return stopped


def install_window_close_hook() -> None:
    """把「用户关掉应用窗口」接到干净退出上

    没有注册窗口模块时是空操作，所以可以无条件调用。

    回调跑在应用窗口的看护线程里，而主线程正阻塞在 `input()` 上 ——
    所以这里必须 `os._exit()`：模块已经在上面显式停干净了，
    正常返回那条路（等 REPL 走到循环外）走不到。

    atexit 在这一刻也不会跑（_exit 就是绕过它），这正是 stop_everything()
    要在前面显式调一次的原因。
    """
    from src.modules import UI_MODULE
    from src.modules.manager import manager

    window = manager.get(UI_MODULE)
    if window is None:
        return

    def _on_user_close():
        print("\n\n🪟 应用窗口已关闭，正在停止模块并退出…", flush=True)
        stop_everything()
        sys.stdout.flush()
        os._exit(0)

    window.on_user_close = _on_user_close


# ══════════════════════════════════════════════════════════
# 关掉终端窗口 = 也要干净退出
# ══════════════════════════════════════════════════════════


def _console_close_cleanup() -> None:
    """终端窗口被关掉时要做的收尾

    和关应用窗口那条路的区别只有一句 `os._exit()`：那条路的主线程永远卡在
    `input()` 上，不 _exit 就没人结束进程；而这条路**系统随后会自己结束进程**
    （控制台事件处理函数返回后即终止），所以这里只要把模块停干净就行，
    不需要（也不该）抢着调 _exit —— 打印还得刷出去。
    """
    print("\n\n🖥️ 终端窗口已关闭，正在停止模块并退出…", flush=True)
    stop_everything()
    sys.stdout.flush()


#: 控制台事件的接线在 `src/console.py` —— 它**没有任何 agent 依赖**，
#: 而独立录入程序 `enroll.py` 也要用同一份。放在这里的话，那边就得
#: `import main`，也就是把整个 agent（`src.conversation` / `src.tools`）
#: 拉进录入程序的进程里，与 `enroll_app.py` 文件头那段理由直接冲突。
#:
#: ★ 名字**原样再导出**，所以 `agent_main.make_close_handler` /
#:   `agent_main._console_handlers` 这些现成的调用点和断言一行都不用改。
from src.console import (  # noqa: E402
    CTRL_CLOSE_EVENT as _CTRL_CLOSE_EVENT,
    HANDLERS as _console_handlers,
    install_console_close_handler,
    make_close_handler,
)


def build_parser() -> argparse.ArgumentParser:
    """命令行参数。单独一个函数，测试可以只验参数而不启动整个 Agent"""
    parser = argparse.ArgumentParser(description="Personal Machine Agent")
    parser.add_argument(
        "--llm",
        metavar="配置档",
        help="启动时使用的 LLM 配置档，如 ollama / deepseek；默认读取配置文件",
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="打开 POI 应用窗口，并让「关掉窗口」= 退出整个 agent（launch.py 走这条）",
    )
    return parser


def print_profile_list(config: dict, current: str) -> None:
    """打印所有配置档，并标注当前档与可用性"""
    print(f"\n🧠 当前模型: {describe_profile(config, current)}")
    print("   可切换的配置档:")

    for name in list_profiles(config):
        mark = "  ← 当前" if name == current else ""
        try:
            create_llm(config, name)
            ready = ""
        except ValueError as e:
            # 只取第一行说明，避免刷屏
            ready = f"  ({str(e).splitlines()[0]})"

        print(f"     • {describe_profile(config, name)}{mark}{ready}")

    print("\n   用法: /llm <名称>   例如 /llm deepseek\n")


def handle_modules_command(rest: str) -> None:
    """处理 /modules 及其子命令

    只做输出与转发，判断都在 manager 里 —— 这样网页那边的开关
    走的是同一套逻辑，不会出现「CLI 能开、网页开不了」这类不一致。
    """
    from src.modules.manager import manager

    parts = rest.split()
    if not parts:
        print("\n🧩 常驻模块:")
        print(manager.render_list())
        print("\n   用法: /modules on|off|check <名称>\n")
        return

    action, names = parts[0].lower(), parts[1:]
    if not names:
        print(f"\n❌ /modules {action} 需要模块名，例如 /modules {action} vision\n")
        return

    if action == "check":
        for name in names:
            ok, msg = manager.check(name)
            print(f"\n   {'✓' if ok else '✗'} {name}: {msg}")
        print()
        return

    if action not in ("on", "off"):
        print(f"\n❌ 未知操作 {action}，只支持 on / off / check\n")
        return

    for name in names:
        if name not in manager:
            print(f"\n❌ 没有名为 {name} 的模块。可用: {'、'.join(manager.names())}\n")
            continue

        if action == "on":
            ok, msg = manager.start(name)
            print(f"\n   {'▶' if ok else '✗'} {msg}")
            # 起不来时把可以自己动手排查的信息一并给出
            if not ok:
                module = manager.get(name)
                for dep in getattr(module, "depends_on", ()):
                    if dep not in manager or not manager.get(dep).running:
                        print(f"      依赖 {dep} 未运行，先 /modules on {dep}")
        else:
            ok, msg = manager.stop(name)
            print(f"\n   {'■' if ok else '✗'} {msg}")
    print()


VOICE_HELP = """声纹子命令：
  /voice enroll <名字>   录三遍（约 20 秒），入库
  /voice test            说一句，打印 top3 相似度与判定。**不写记忆**
  /voice list            列出已录声纹的人
  /voice drop <名字>     删除声纹（人脸那三列不动）
  /voice wake [词]       查看或修改唤醒词（自动归一化，只动配置里那一行）
  /voice reply [on|off]  回答要不要**念出来**（不带参数 = 只看当前值）"""


def _print_hearing_runtime():
    """听觉模块此刻的运行时状态。**这一段的每一行都是"看不出来就会误判"的东西。**

    `/voice` 原来只打印配置（唤醒词、阈值、模型在不在），而"它现在到底在不在听"
    是另一组事实：模块关着、麦克风断了、叫不醒 —— 这三种情况下配置看起来
    完全一样。用户问"我喊它它没反应"时，先要看的就是这几行。
    """
    from src.modules.hearing import hearing

    st = hearing.status()
    mic = st["microphone"]
    # ★ 「这个阈值是怎么来的」**不跟运行状态走** —— 模块关着的时候，
    #   用户看 `/voice` 最可能就是在琢磨"为什么它认不出我"，那正是要看它的时候。
    #   它从网页上撤掉了（用户说「你把阈值调成了多少多少那种对使用没帮助的」），
    #   但**没有消失**：读者从"看侧栏的人"换成了"要改它的人"，也就是这里。
    #   ⇒ 撤 UI 上的东西时，一定要确认它在**新家**真的出现过，否则就是删掉了。
    note = st.get("thresholds_placeholder")
    if note:
        print(f"   ⚠️ {note}")
    if not hearing.running:
        print(f"   模块: ○ 已停止（/modules on hearing 打开）")
        return

    print(f"   模块: ● 运行中（{st['uptime']:.0f} 秒）"
          f"  麦克风: {mic['device_name'] or '未知'}"
          f"（{mic['state']}，丢帧 {mic['dropped_total']}）")

    s = st["stats"]
    print(f"   听到: {s['segments']} 段（跳过太短的 {s['skipped_short']}、"
          f"身份判不出的 {s['no_identity']}）"
          f"  唤醒: {s['commands']} 次"
          f"  near-miss: {s['wake_near_miss']}")

    # 回答这一路。★ **没回答过和"队列堵着"是两件事**，都要看得见 ——
    #   用户问"它怎么不回答我"时，第一个要排除的就是这两条。
    print(f"   回答: {s['dispatched']} 次（丢弃 {s['dispatch_dropped']}）"
          f"  语音回答: {'● 开' if st['voice_reply'] else '○ 关（只出文字）'}"
          + (f"  队列: {st['dispatch_queue']} 待答" if st["dispatch_queue"] else ""))
    if s["dispatch_errors"]:
        print(f"   ⚠️ 有 {s['dispatch_errors']} 次回答失败（看 ⚠️ 那几行的原因）")
    if s["self_echo"]:
        print(f"   🔁 {s['self_echo']} 次是**它自己的声音**被听见（回音防护拦下了，"
              f"记忆里那几条带 self_echo）")
    last_reply = st.get("last_reply")
    if last_reply:
        import time as _t
        print(f"   最近一次回答: {_t.time() - last_reply['at']:.0f} 秒前"
              f"（{last_reply['voice_status']}"
              + ("，念出来了" if last_reply["voice_reply"] else "，没念")
              + f"）「{(last_reply['reply'] or '')[:60]}」")
    if st["registered"] == 0:
        print(f"   ⚠️ **库里一条声纹都没有 —— 唤醒词不会触发任何事**"
              f"（先 /voice enroll <名字>）")
    if s["wake_near_miss"]:
        print(f"   ⚠️ near-miss 是「像在叫我但没叫对」的次数"
              f"（含被切段切坏的）—— 它不为 0 就说明唤不醒有具体原因")

    last = st.get("last")
    if last:
        import time as _t
        ago = _t.time() - last["at"]
        print(f"   最近一段: {ago:.0f} 秒前 {last['speech_seconds']}s 净语音"
              + (f"  「{last['text']}」" if last.get("text") else "（没转出文字）"))
        if last.get("speaker"):
            print(f"     说话人: {last['speaker']}（{last['status']} "
                  f"{last.get('score')}）" + ("  ★命中了唤醒词" if last["wake"] else ""))


def _voice_lease():
    """拿一份麦克风租约。**用完必须关** —— 不关的话设备一直开着。

    ★ 走 `microphone.lease()` 而不是自己 `start()`：租约的语义是
      "第一个租约打开设备，最后一个关掉时释放"。听觉模块正在跑的时候，
      这里加的是一份新租约，关掉它**不会**把 hearing 的麦克风也带走。
    """
    from src.modules.microphone import microphone

    return microphone.lease("voice_cli")


def handle_voice_command(rest: str) -> None:
    """处理 /voice 及其子命令

    **只做打印与转发** —— 判定、阈值、质量闸门全在 `src/audio/enroll.py`，
    与 `handle_modules_command` 委托给 manager 是同一条规矩。
    """
    from src.audio import enroll as enroll_mod
    from src.audio.voiceprint import resolve_model_path
    from src.config import get_config
    from src.memory.store import store

    parts = rest.split(maxsplit=1)
    action = parts[0].lower() if parts and parts[0] else ""
    arg = parts[1].strip() if len(parts) > 1 else ""
    hearing = get_config("hearing") or {}

    # ── 状态 ─────────────────────────────────────────────────
    if not action:
        words = hearing.get("wake_words") or []
        model = resolve_model_path()
        people = [p for p in store.list_people() if p.get("has_voice")]
        print(f"\n🎙️  听觉")
        print(f"   唤醒词: {'、'.join(words) if words else '（没配）'}")
        print(f"   声纹模型: {model.name if model else '✗ 未就位 —— 录不了也认不出'}")
        print(f"   阈值: {hearing.get('voice_match_threshold')}"
              f"（⚠️ 若是 0.55 说明还是**占位符**，先跑"
              f" scripts/diag_voiceprint.py 标定）")
        print(f"   已录声纹: {len(people)} 人"
              + ("（" + "、".join(p["name"] for p in people) + "）" if people else ""))
        _print_hearing_runtime()
        print(f"\n{VOICE_HELP}\n")
        return

    # ── 唤醒词：查看 / 修改 ──────────────────────────────────
    if action == "wake":
        from src.audio import wake

        words = wake.wake_words()
        if not arg:
            print(f"\n唤醒词: {'、'.join(words) if words else '（没配）'}")
            print(f"  匹配用的是**规范形**（无标点无空格）—— 你嘴上说"
                  f"「你好，机器」，标点由 normalize() 去掉。")
            print(f"  改了之后**立即生效，不用重启听觉模块** —— "
                  f"wake.wake_words() 每次现读配置，pass2 的提示词也是"
                  f"现取当前那个唤醒词的。\n")
            return

        # ★ 能自己改了（Phase 4 时是只读的，理由写在下面这段注释里，
        #   现在那些理由已经被 `wake.rewrite_config_line()` 逐条解决）：
        #   · 它做的是**行级手术**而不是 yaml.safe_dump —— 配置里每个键都带着
        #     「为什么是这个值」的注释，dump 一次会把注释全抹掉，而注释是
        #     这个项目最值钱的东西之一。行级手术连行尾注释都原样保留
        #   · 存进去的必须是**归一化后**的形，否则配置里写着带逗号的词、
        #     匹配用的是不带逗号的串，两边永远对不上。所以先有 normalize()
        #     才有这个功能（`wake.py` 的文件头写着这句话）
        #   · 改之前/之后的配置会被逐节比对（除 hearing.wake_words 外必须
        #     逐字节等价），任何别的差异都中止并报出是哪一节变了
        ok, msg = wake.rewrite_config_line([arg])
        if ok:
            print(f"\n   ✓ {msg}")
            print(f"   匹配用「{wake.normalize(arg)}」—— 标点/空格由 normalize() 去掉")
            # 生效不需要重启模块：`wake.wake_words()` 每次现读配置，
            # 而 rewrite_config_line 结束时已经 reload_config() 过；
            # pass2 的提示词也是现取当前唤醒词的（见 hearing._transcribe）。
            print(f"   ✓ 立即生效（不用重启听觉模块）\n")
        else:
            print(f"\n   ✗ 没改成：{msg}\n")
        return

    # ── 回答要不要念出来 ─────────────────────────────────────
    # ★ 这条**放在"需要模型"之前**：它既不碰声纹模型也不碰麦克风，
    #   模型没就位时它照样该能改（那时用户往往正想问"它怎么不回答"）。
    # ★ 它写的是 `data/hearing.json`，不是 `config/default.yaml` ——
    #   配置里那份是**首次运行的默认值**，这里改的是"你现在选了什么"。
    #   这条分工和 `data/modules.json` 是同一条（配置写默认值和理由，
    #   data/ 写用户当前的选择）。
    if action == "reply":
        from src.modules.hearing import set_voice_reply, voice_reply_enabled

        want = arg.strip().lower()
        if not want:
            on = voice_reply_enabled()
            print(f"\n语音回答: {'● 开 —— 回答会念出来' if on else '○ 关 —— 只出文字'}")
            print(f"  改它: /voice reply on 或 /voice reply off"
                  f"（改完**立即生效**，不用重启听觉模块）")
            print(f"  网页侧栏「语音回答」那个勾是同一个开关\n")
            return
        if want not in ("on", "off"):
            print(f"\n❌ /voice reply 只认 on / off（给的是 {arg!r}）\n")
            return
        ok, why = set_voice_reply(want == "on")
        if not ok:
            print(f"\n   ✗ 没改成：{why}\n")
            return
        on = voice_reply_enabled()
        print(f"\n   {'🔊 语音回答已打开' if on else '🔇 语音回答已关闭'}"
              f" —— {'回答会念出来' if on else '只出文字，不发声'}"
              f"（立即生效）\n")
        return

    # ── 需要模型的三条 ───────────────────────────────────────
    if resolve_model_path() is None:
        print(f"\n❌ 声纹模型没就位，{action} 做不了。")
        print(f"   跑 venv/Scripts/python.exe scripts/check_audio_env.py 看哪一节红了\n")
        return

    if action == "list":
        people = store.list_people()
        voiced = [p for p in people if p.get("has_voice")]
        print(f"\n🎙️  已录声纹 {len(voiced)} 人（共 {len(people)} 人已建档）")
        if not voiced:
            print("   （还没有人录过 —— /voice enroll <名字>）")
        for p in voiced:
            c = p.get("voice_consistency")
            c_txt = f"三遍一致性 {c:.2f}" if c is not None else "一致性未记录"
            print(f"   • {p['name']}  {p.get('voice_model')}  {c_txt}"
                  + ("  （也有脸）" if p.get("has_face") else ""))
        print()
        return

    if action == "drop":
        if not arg:
            print("\n❌ /voice drop 需要名字，例如 /voice drop 我\n")
            return
        ok = store.clear_voice_embedding(arg)
        print(f"\n   {'🗑️  已删除「' + arg + '」的声纹' if ok else '（「' + arg + '」本来就没录过声纹）'}")
        if ok:
            print("   人脸那三列没动 —— /voice 和 face 各管各的向量，互不覆盖")
        print()
        return

    if action in ("enroll", "test"):
        if not arg and action == "enroll":
            print("\n❌ /voice enroll 需要名字，例如 /voice enroll 我\n")
            return
        try:
            lease = _voice_lease()
        except Exception as e:
            print(f"\n❌ 麦克风打不开：{type(e).__name__}: {e}")
            print("   跑 venv/Scripts/python.exe scripts/check_audio_env.py 看第 4 节\n")
            return
        try:
            if action == "enroll":
                _voice_enroll(lease, arg, enroll_mod)
            else:
                _voice_test(lease, enroll_mod)
        finally:
            # ★ 必须关。不关的话租约表里留着一条，设备永远不释放 ——
            #   而它的表现是「麦克风指示器一直亮着」，别处看不出来。
            lease.close()
        return

    print(f"\n❌ 未知的 /voice 子命令 {action!r}\n{VOICE_HELP}\n")


def _voice_enroll(lease, name, enroll_mod):
    p = enroll_mod.plan()
    print(f"\n🎙️  录声纹：{name}（{p['takes']} 遍，每遍约 3 秒）")
    print(f"   念的时候**离麦克风正常距离**，别凑近也别喊 ——")
    print(f"   录进去的是你平时的声音，凑近录出来的声纹会让你正常说话时认不出。")

    result = enroll_mod.enroll(lease, name, log=print,
                               prompt=lambda text: input(f"{text}\n      ⏎ 回车开始…"))
    if not result["ok"]:
        print(f"\n   ✗ {result['reason']}\n")
        return

    print(f"\n   ✓ 已录入「{name}」的声纹"
          f"（{len(result['takes'])} 遍取平均，{len(result['vector'])} 维，"
          f"三遍一致性 {result['consistency']:.2f}）")
    print(f"     模型 {result['model']}")
    print(f"   **下一步用 /voice test {name} 验一下** —— 那才是"
          f"「认不认得出你」的直接答案，")
    print(f"   而不是看上面这个一致性数字。\n")


def _voice_test(lease, enroll_mod):
    from src.audio.voiceprint import decide

    result = enroll_mod.verify(lease, log=print,
                               prompt=lambda text: input(f"{text}\n      ⏎ 回车开始…"))
    if not result["ok"]:
        print(f"\n   ✗ {result['reason']}\n")
        return

    spoken, verdict, raw = result["spoken"], result["verdict"], result["raw"]
    print(f"\n   听到 {spoken['seconds']:.2f} 秒净语音"
          f"（语音占比 {spoken['ratio']*100:.0f}%）")

    matches = raw.get("matches") or []
    if matches:
        print(f"   最像的几个：")
        for m in matches:
            print(f"     • {m['name']}  {m['score']:.3f}")
    else:
        print(f"   没有可比的（库里 {raw.get('total', 0)} 条声纹）")

    icon = {"match": "✓", "ambiguous": "?", "fuzzy": "?", "unknown": "✗"}.get(
        verdict["status"], "✗")
    print(f"\n   {icon} 判定：{verdict['status']} —— {verdict['reason']}")
    if verdict["status"] == "match":
        print(f"   **这次会唤醒。**（本轮不接对话，所以只会写一条记忆）")
    elif verdict["status"] == "stale_model":
        print(f"   这不是「不像你」，是**没法比** —— 库里的声纹是别的模型录的")
    elif verdict["status"] == "no_enrollment":
        print(f"   库里一条声纹都没有 —— 先 /voice enroll <名字>")
    print(f"\n   （这一遍**没有写记忆**，只是试音）\n")


def main(argv=None) -> int:
    """argv=None 时读 sys.argv（原来就是这样），传列表则用它

    launch.py 需要以编程方式拼参数（--ui），所以这里不能只认 sys.argv。
    """
    args = build_parser().parse_args(argv)

    print("═" * 50)
    print("  Personal Machine Agent")
    print("  个人环境感知智能体")
    print("═" * 50)

    # 1. 加载配置
    try:
        config = load_config()
    except FileNotFoundError as e:
        print(f"\n❌ {e}")
        return 1

    # 对话上下文滑动窗口大小
    history_turns = (config.get("agent") or {}).get("history_turns", DEFAULT_MAX_TURNS)

    # 2. 注册工具
    print("\n🔧 加载工具...")
    setup_tools()

    # 清理上次异常退出遗留的未结束到访，否则「谁在场」会显示早就走了的人
    from src.memory.store import store

    dangling = store.close_dangling_visits()
    if dangling:
        print(f"\n🧹 已清理 {dangling} 条上次中断遗留的到访记录")

    # 3. 构建 Agent —— 走 Conversation，不再是 main.py 自己藏着的那一份
    #
    # 这是「边栏提问」的架构含义：网页和 CLI 必须是**同一个**助手。
    # 各建一套的话，在网页里说的事 CLI 不知道，反之亦然，而且不会报错 ——
    # 用户只会觉得「它怎么忘了」。
    profile = args.llm or config["llm"]["provider"]
    ok, msg = conversation.setup(config, profile)
    if not ok:
        print(f"\n❌ 无法初始化 LLM:\n{msg}")
        return 1

    print(f"\n✅ Agent 已就绪 | LLM: {describe_profile(config, profile)}")
    print(f"   上下文窗口: 最近 {history_turns} 轮对话")

    # 4. 常驻模块（摄像头 / 网页界面 / 应用窗口）
    bootstrap_modules(ui=args.ui)

    # 关窗 = 退出整个 agent。**无条件挂**，不只在 --ui 下挂。
    #
    # 理由不是对称好看，是诚实：窗口启动成功时打印的那句
    # 「关掉它 = 退出整个 agent」是一个承诺。挂在 --ui 上的话，通过
    # /modules on app_window 开出来的窗口关了不会退出 —— 承诺就成了假的，
    # 而且用户只会在「关掉窗口但 agent 还在跑」的那一刻才发现。
    install_window_close_hook()

    # 关掉终端窗口 = 也要干净退出。同样**无条件挂**。
    #
    # 不挂的话，点终端那个 ✕ 是硬杀：atexit 不跑，应用窗口留在屏幕上变成
    # 孤儿（系统会回收端口和摄像头句柄，但不会替你关窗口）。用户点的是
    # 「那个窗口的 ✕」，两条路都得算数。
    install_console_close_handler(_console_close_cleanup)

    print("   输入 /help 查看命令，/quit 退出\n")

    # 5. 交互循环
    while True:
        try:
            user_input = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 再见")
            break

        if not user_input:
            continue

        # ─── 命令：退出 ───
        if user_input.lower() in ("quit", "exit", "q", "/quit", "/exit"):
            print("👋 再见")
            break

        # ─── 命令：帮助 ───
        if user_input.lower() in ("help", "/help", "/h"):
            print(f"\n{HELP_TEXT}\n")
            continue

        # ─── 命令：清空上下文 ───
        if user_input == "/clear":
            conversation.clear()
            print("\n🧹 对话上下文已清空\n")
            continue

        # ─── 命令：模块开关 ───
        if user_input == "/modules" or user_input.startswith("/modules "):
            handle_modules_command(user_input[len("/modules"):].strip())
            continue

        # ─── 命令：声纹 / 唤醒词 ───
        if user_input == "/voice" or user_input.startswith("/voice "):
            handle_voice_command(user_input[len("/voice"):].strip())
            continue

        # ─── 命令：查看 / 切换模型 ───
        if user_input == "/llm" or user_input.startswith("/llm "):
            parts = user_input.split(maxsplit=1)

            if len(parts) == 1:
                print_profile_list(config, profile)
                continue

            target = parts[1].strip()
            if target == profile:
                print(f"\nℹ️  当前已经是 {profile}\n")
                continue

            ok, msg = conversation.setup(config, target)
            if not ok:
                print(f"\n❌ 切换失败:\n{msg}\n")
                continue

            profile = target
            print(f"\n🔄 已切换到: {describe_profile(config, profile)}")
            print("   对话上下文已保留，输入 /clear 可清空\n")
            continue

        # ─── 普通输入：交给共用的对话服务 ───
        # 网页那边可能正在提问，而它们共用一把锁（共用同一个大脑）。
        # 不说一声就干等，看起来就像是卡死了。
        if conversation.busy:
            print("\n⏳ 助手正忙（网页边栏在提问），等它回答完…")

        result = conversation.ask(user_input)
        if result["status"] != "ok":
            print(f"\n❌ 执行出错: {result.get('error')}\n")
            continue

        print(f"\n🤖 Agent: {result['reply']}\n")

    # 6. 收尾：显式停一遍（含关掉应用窗口）
    stop_everything()

    return 0


if __name__ == "__main__":
    sys.exit(main())
