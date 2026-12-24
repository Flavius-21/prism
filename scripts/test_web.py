"""POI 网页界面验证（Phase 5）

## 两类断言，强度不同，不许混为一谈

**动态的**（真起服务器、真发请求）：页面能打开、影像流真的在推字节、
SSE 真的收到了 bbox、状态接口真的给出了在场的人、提问真的拿到了回答、
停掉之后端口真的能重新 bind。

**静态的**（读 `page.py` 的文本）：版面分配、零外部请求、颜色映射方式。
这些**不是**浏览器实测 —— 没有 headless 浏览器可用（装一个要下几百 MB
的浏览器内核，与「别往 C 盘塞东西」冲突）。它们断言的是「CSS 写的是
不是我们想要的那套规则」，能挡住"不小心把侧边栏改成 50%"这类回归，
但挡不住"浏览器把它渲染成了别的样子"。真正的版面验收在文件末尾的手工
清单里，那部分**必须用眼睛看**，本脚本不假装它能替代。

## 为什么用 urllib 而不是 requests

少一个依赖。这些请求都是 GET/POST 加一段 JSON，标准库够用。
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import json
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _sandbox  # noqa: E402

_sandbox.use_temp_memory("test_web")
_sandbox.use_temp_state("test_web")     # 不碰用户真实的模块开关设置

from src.modules import register_builtin  # noqa: E402
from src.modules.manager import manager  # noqa: E402
from src.modules.web_ui import BIND_HOST, port_in_use  # noqa: E402

PORT = 8765
BASE = f"http://{BIND_HOST}:{PORT}"

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def skip(name, why):
    print(f"  ⊘ 跳过 {name}：{why}")


def section(title):
    print(f"\n{'─' * 56}\n{title}\n{'─' * 56}")


# ─────────────── HTTP 小工具 ───────────────

def http(path, method="GET", payload=None, timeout=15):
    """返回 (status, headers, body_bytes)。连不上时 status 为 None"""
    url = BASE + path
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()
    except Exception:
        return None, {}, b""


def read_sse(path, timeout=8.0, want=1):
    """读 SSE，返回前 want 个事件的已解析 JSON"""
    req = urllib.request.Request(BASE + path)
    out = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            buf = b""
            deadline = time.time() + timeout
            while len(out) < want and time.time() < deadline:
                chunk = r.read(1)
                if not chunk:
                    break
                buf += chunk
                while b"\n\n" in buf:
                    raw, buf = buf.split(b"\n\n", 1)
                    for line in raw.split(b"\n"):
                        if line.startswith(b"data: "):
                            out.append(json.loads(line[6:].decode("utf-8")))
                    if len(out) >= want:
                        break
    except Exception:
        pass
    return out


def read_stream_prefix(nbytes=4096, timeout=10.0):
    """读影像流的前 nbytes 字节。读满或超时就返回已有的部分"""
    req = urllib.request.Request(BASE + "/stream")
    buf = b""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            deadline = time.time() + timeout
            while len(buf) < nbytes and time.time() < deadline:
                chunk = r.read(nbytes - len(buf))
                if not chunk:
                    break
                buf += chunk
    except Exception:
        pass
    return buf


def ollama_up():
    s = socket.socket()
    s.settimeout(1.0)
    try:
        s.connect(("127.0.0.1", 11434))
        return True
    except Exception:
        return False
    finally:
        s.close()


# ══════════════════════════════════════════════════════════
# 1. 静态：页面内容与「零外部请求」
# ══════════════════════════════════════════════════════════

def test_page_static():
    section("1. 页面内容（静态检查，不起服务器）")

    from src.web.page import render_page

    page = render_page()

    # 面板标题大小写不敏感地比：源码里写的是 "Ask"，靠 CSS 的
    # text-transform 显示成 ASK。按源码逐字比会误报（本脚本第一版就栽在这）
    upper = page.upper()
    for kw in ("PERSONAL MACHINE", "STATUS", "ASK", "SUBJECTS", "MODULES"):
        check(f"页面含 {kw} 面板", kw in upper)

    # POI 配色
    for color in ("#05070a", "#00ffc8", "#ffb000", "#ff2d55", "#00a3ff"):
        check(f"配色含 {color}", color in page)

    # ── 零外部请求：这是隐私项目的硬约束，必须可自动守卫 ──
    # 任何 http(s) 外链都是一次泄漏，哪怕只是字体
    import re

    ext = re.findall(r"https?://[^\s\"'<>)]+", page)
    check("页面里没有任何外部 URL（不引 CDN / 字体 / 图片）",
          not ext, f"发现: {ext}")

    check("没有 <link rel=stylesheet>（样式全内联）",
          "<link" not in page.lower())
    check("没有 <script src=（脚本全内联）",
          "<script src" not in page.lower())
    check("扫描线用 CSS 渐变而不是图片",
          "repeating-linear-gradient" in page)

    # ── 颜色映射按**角色**（2026-09-13 改版）──
    #
    # 旧契约是「按 person_id 取模选色」，已废弃：现在颜色是身份信号
    # （黄=管理员/创生人、青绿=普通人、红=敌人、白=陌生人），
    # 不再按人区分。这里断言的是**新契约**。
    #
    # ★ 改版时踩到的一个坑，值得记住：旧断言 `"UNKNOWN_COLOR" in page
    #   and "#ffb000" in page` 在改版后**依然通过**，因为 #ffb000 作为
    #   --amber CSS 变量还留在样式里 —— 断言在空过，却一直是绿的。
    #   所以下面断言的是**绑定关系本身**（"known 映射到 #00ffc8"），
    #   不是"两个字符串都出现过"：#00ffc8 同时也是 --cyan 的值，
    #   单独匹配色值，在角色表被整个删掉的情况下照样会绿。
    tight = page.replace(" ", "")
    for value, color in (("creator", "#ffd166"), ("admin", "#ffd166"),
                         ("known", "#00ffc8"), ("enemy", "#ff3b30")):
        check(f"角色 {value} → {color}",
              f'{value}:"{color}"' in tight,
              "角色色表是框和侧边栏的唯一颜色来源")

    check("陌生人（无角色）用白色", 'UNKNOWN_COLOR="#ffffff"' in tight,
          "白色 = 没匹配上任何已登记的人")

    # 一致性靠结构保证：取色只有一个函数，框和 SUBJECTS 都调它。
    # 若哪天有人给框单独写一套取色，颜色就会和列表对不上 —— 这条挡住它
    check("取色收敛到 roleColor() 一个函数",
          page.count("roleColor(") >= 3 and "ROLE_COLORS[role]" in page,
          "框与 SUBJECTS 必须共用同一次取色")
    # ★ 变量名从 `d` 换成了 `p`（C 段：框的入参是 `people` 里的一条，
    #   不再是 `detections` 里的一条）。断言跟着改 —— 它本来就该盯变量名：
    #   页面里同时还画着 SUBJECTS 那一列，`roleColor(p.role)` 单独出现
    #   证明不了是**框**在用，所以这条连赋值目标一起钉住。
    check("影像上的框走 roleColor(p.role)",
          "el.style.color=roleColor(p.role)" in tight,
          "框的颜色只能来自角色那一份取色，不能自己另挑一套")
    check("SUBJECTS 走 roleColor(p.role)",
          "roleColor(p.role)" in page)
    check("旧的按人取色已清除（PALETTE 不给颜色了）",
          "% PALETTE.length" not in page and "PALETTE[" not in page,
          "按人取色是上一版的做法，留一半会让两套色系打架")
    # ★ C 段（2026-09-14）把这一条**反过来**了：编号不再由前端自己匹配。
    #   旧版前端拿 IoU 把前后帧的框对上，只为让编号别乱跳；现在后端发的
    #   就是身体轨迹编号（`body_id`）—— 前端再养一套是"同一份东西写两遍"，
    #   而两套对不上时的表现是**名字/风险挂到隔壁那个人头上**：数字都在
    #   合理范围内，只是属于别人。
    #   ★ 判据盯的是**定义**（`function 名字(`）不是名字本身：解释这件事的
    #     注释里就写着 assignTrackId 那几个字，盯名字的话这段注释会**把它
    #     自己**判红 —— 而注释恰恰是这个项目最不该被删的东西。
    check("★ 前端不再自己跟踪编号（那套 IoU 已删，编号来自后端的 body_id）",
          "functionassignTrackId(" not in tight
          and "functioniou(" not in tight,
          "留着就是两套编号系统，迟早对不上")
    check("  └ 探针：框确实挂到 body_id 上（否则上面那条量的是空串）",
          '"p"+p.body_id' in tight,
          "页面里连 body_id 都没用上，上面那条就是空扫")

    # ── 头部标签的基础信息 ──
    # 用户原话：「框是在实时画面上标注，然后头部附近标注一些基础信息，
    # 像 POI 里的一样」。而当时的实情是：后端每帧**已经**发了 role_desc，
    # 前端一次都没用过 —— 于是「创生人」这个标记在画面上根本没出现，
    # 头部旁边只有一个名字。下面这几条就是挡这个的。
    check("头部标签带第二行（角色 + 基础信息）",
          "profileLine(p.name)" in page,
          "后端发了 role_desc 前端不用，标记就等于没做")
    check("role_desc 真的画到了标签上", "p.role_desc" in page)
    check("档案来自 /api/people，不塞进每帧 SSE",
          '"/api/people"' in page and "let PROFILES" in page,
          "档案几小时变一次、检测 10Hz 变一次，塞 SSE 是拿高频带宽搬静态数据")

    # ── 前后端的字段契约（C 段，2026-09-14）──
    # ★ 这是"同一份东西写两遍"最典型的一处：`people` 条目的键在
    #   `vision._publish()` 里拼、前端在 `drawDetections()` 里读，两边
    #   **没有共同的真相**。后端把 `head` 改个名，前端测试照样全绿
    #   （test_page_overlay 喂的是**手写**的一帧，它验渲染、验不了名字
    #   对不对），而真机上框会**全部消失**。所以在这里把两边钉在一起。
    #   ★ 只管"前端读的键后端发不发"，不管值的形状 —— 那是
    #   test_vision_events.py 的 test_publish_people 在管。
    vsrc = (Path(__file__).resolve().parent.parent
            / "src" / "modules" / "vision.py").read_text(encoding="utf-8")
    # ★ 抽之前先把范围切到 `_publish` 体内：文件里还有**另一处** `item = {`
    #   （另一条路径上的一份字典），不切的话正则从那处开始量，
    #   得到的是一份"看起来很像"的键集合 —— 而上面那条会**红在一个
    #   和病因毫无关系的地方**（我第一次就是这么写的，报出来缺
    #   body_id / head / role / act 四个键）。
    pub = vsrc[vsrc.index("def _publish("):vsrc.index("def latest_people(")]
    m_item = re.search(r"item = \{(.*?)\n            \}", pub, re.S)
    sent = (set(re.findall(r'"(\w+)":', m_item.group(1))) | {"risk"}
            if m_item else set())
    frag = page[page.index("function drawDetections"):]
    read = set(re.findall(r"\bp\.(\w+)", frag[:frag.index("function connectDetections")]))
    check("★ 前后端字段契约：前端读的每个键后端都发（漂移了框就静默消失）",
          bool(read) and read <= sent,
          f"前端读了、后端不发的：{sorted(read - sent)}")
    check("  └ 探针：两边都真的抽到了东西（否则上面那条量的是两个空集）",
          len(read) >= 5 and len(sent) >= 5,
          f"前端 {sorted(read)} / 后端 {sorted(sent)}")
    for field in ("role_desc", "nationality", "age", "occupation"):
        check(f"空 {field} 不拼进标签（有值才 push）",
              f"if(p.{field})" in tight or f"if(p.{field}!=null)" in tight,
              "拼出「国籍：」后面空着，看的人会当成真的空值")
    check("一个字段都没有时整行不出现", 'if(!bits.length)return"";' in tight)
    # ★ 这一条原来是数 `profileLine(` 的出现次数（== 2）。那是**代理**：
    #   评论里提一句函数名就会把它弄红（卡片那一段就顺手提了两次），
    #   而它真正要防的那件事 —— 把人家的档案摆到**没认准**的人脸上 ——
    #   一个字都没验。改成直接查"候选名字有没有进档案查找"。
    pidx = re.findall(r"PROFILES\[([^\]]+)\]", page)
    pcalls = re.findall(r"profileLine\(([^)]*)\)", page)
    check("模糊候选**不**显示候选人的档案（候选名字不许进档案查找）",
          pidx and pcalls
          and all("candidate" not in i for i in pidx)
          and all("candidate" not in c for c in pcalls),
          f"下标 {pidx} / 调用 {pcalls} —— 还没认准就把人家的国籍年龄摆到脸上，"
          "会被当成确定的")
    check("  └ 非空探针：确实有按下标取档案的地方（否则上面那条量的是空集）",
          len(pidx) >= 2 and len(pcalls) >= 2, f"下标 {pidx} / 调用 {pcalls}")
    check("框贴画面顶端时标签翻到下方",
          'classList.toggle("tag-below"' in page and ".box.tag-below .tag" in page,
          "不翻的话人一站起来名字就被裁掉，而这恰恰是最常见的情况")

    # ── 听觉面板（Phase 6）──
    check("页面含 HEARING 面板", "HEARING" in upper)
    for el in ("hearing", "vroster", "vwho", "vrec", "vtest", "vjob"):
        check(f"听觉面板有 #{el}", f'id="{el}"' in page)

    # ★ 听觉**不许**自己开一条状态通道。两条通道各有一个计时器，会慢慢跑偏，
    #   最后一边显示"正在听"、一边显示"已停止" —— 而那时没有任何东西是错的。
    #   这条断言的就是"它读的是 renderState 收到的那一份 st"
    check("听觉从 /api/state 那一份状态里渲染（不另开一条通道）",
          "renderHearing(st)" in page and "st.hearing" in page
          and page.count("setInterval(pollState") == 1,
          "另开一条通道 = 两个计时器慢慢跑偏")
    check("声纹作业进度也从同一份状态里渲染",
          "renderVoiceJob(st.voice_job)" in page)
    check("录声纹 / 试音打到 /api/voice 上",
          '"/api/voice/enroll"' in page and '"/api/voice/test"' in page)

    # ★★ 判据本轮**反转**（原来是「阈值占位符的警告在网页上也显示」）。
    #   用户原话：「你把阈值调成了多少多少那种对使用没帮助的」——
    #   那条警告（「声纹阈值 0.5 是占位符，跑 diag_voiceprint.py 标定」）
    #   是写给**改这个值的人**的，而看侧栏的是**用它的人**。
    #   ⇒ 从界面撤掉；**没有消失**，搬去了 `main.py::_print_hearing_runtime()`
    #     （`/voice` 的输出，那儿的读者才是要标定它的人）。
    #
    # ★ 判据不能写成 `"thresholds_placeholder" not in page`：那段说明
    #   **自己就写着这个字段名**（注释里），会假红。所以剥掉注释再量 ——
    #   量的是"代码里还有没有读它"，不是"这几个字在不在文件里"。
    #   （同一形状的坑本项目栽过：把 UNKNOWN_COLOR 改成白色之后，
    #    `"#ffb000" in page` 因为 CSS 变量 --amber 仍然是绿的。）
    import re as _re
    page_nc = _re.sub(r"/\*.*?\*/", "", page, flags=_re.S)
    page_nc = _re.sub(r"<!--.*?-->", "", page_nc, flags=_re.S)
    check("阈值占位符那条**内部数字**不在网页上了（读者换人了）",
          "thresholds_placeholder" not in page_nc,
          "面板上还挂着 0.5 这种数的话，用户不知道拿它干什么")
    # ★ 配两半探针，缺一半这条就证明不了任何事：
    #   ① 剥注释的尺子不是空的（同一份标记里量得出别的东西）
    #   ② 那句警告在**新家**真的出现了 —— "从这儿撤掉、在那边加回来"
    #      是**两步**，只验第一步就等于删掉了它
    check("  └ 探针：剥注释之后尺子量得出东西（不是把整页剥空了）",
          "renderHearing" in page_nc and len(page_nc) > 20000,
          f"剥后 {len(page_nc)} 字符")
    from main import _print_hearing_runtime as _phr
    import inspect as _inspect
    src = _inspect.getsource(_phr)
    check("  └ 而它在**新家**（/voice 的输出）真的出现了 —— 撤掉 + 加回来是两步",
          "thresholds_placeholder" in src,
          "只撤不加就等于把这条警告整个删了（本轮差点就这么干）")

    # 「三遍」要事先说：用户以为录一遍就完了，第二遍开始会以为程序卡住
    # ★ 本轮改的是**来源**：从写死改成服务端下发的真读数（enroll_takes），
    #   所以判据从"页面上有「三遍」两个字"改成"它读的是那个字段"——
    #   写死的话把 enroll_takes 改成别的值，这句提示就开始说假话。
    check("录音前先说明要念几遍，而且遍数来自服务端（不是写死的三遍）",
          "LAST_TAKES" in page and "共 " in page
          and "${takesTxt}" in page,
          "写死「三遍」的话，enroll_takes 一改它就跟着说假话")
    check("试音会说明「这一遍不写记忆」", "不会写进记忆" in page,
          "不说的话用户会以为刚才那句已经被记下来了")
    # 这是一个**纯网页**的坑，专门在这里挡：addMsg / warns 走 esc()+innerHTML，
    # 没有 markdown。文案里写 **加粗** 的话，用户会连星号一起看到
    starry = [ln.strip() for ln in page.splitlines()
              if ("addMsg(" in ln or "warns.push(" in ln) and "**" in ln]
    check("给人看的文案里没有 markdown 星号（esc+innerHTML 不解析它）",
          not starry, f"这些行会连星号一起显示：{starry}")

    # ── 态势面板 + 风险横幅（视觉增强 Phase 6）──
    import re as _re
    import os as _os

    # ★★ 这一条是**node 桩量不到的那一半**，所以只能在这儿量。
    #   `#riskbar` 的规矩里有 `display:flex` —— 而 flex 会盖过浏览器给
    #   `[hidden]` 的 `display:none`。少了下面那条覆盖规矩，
    #   `bar.hidden = true` 编码上完全正确、跑起来**什么也不做**：
    #   横幅永远挂在画面上，而桩里 `hidden === true` 一量就对，全绿。
    #   （同形状的坑本项目栽过：`.tag .sub` 的 text-transform 对中文是空转。）
    bar_css = page[page.index("#riskbar"):page.index("#riskbar") + 400]
    check("★★ #riskbar 用 flex 时必须有 `[hidden]{display:none}` 覆盖",
          "display:flex" not in bar_css.replace(" ", "")
          or "#riskbar[hidden]{display:none}" in page.replace(" ", ""),
          "flex 盖过 [hidden]：横幅会永远挂着，而 hidden 属性看起来是对的")

    # 横幅的显隐全挂在这一句上，所以先把「它真的这么说」钉住
    check("   └ 覆盖规矩逐字在（不是别的选择器）",
          "#riskbar[hidden]{display:none}" in page.replace(" ", ""))

    # ── 界面措辞：只用描述性的词 ──
    # 用户拍板的硬规格。判据取的是**真会画到屏幕上的那两段**（画横幅和画面板
    # 的函数体），不是整个文件 —— 那两段的注释里就写着"不许出现「威胁」"，
    # 拿整文件量会假红（同形状的坑：`thresholds_placeholder` 那条）。
    block = page[page.index("function riskKey"):page.index("function renderState")]
    code = _re.sub(r"/\*.*?\*/", "", block, flags=_re.S)
    code = _re.sub(r"//[^\n]*", "", code)
    bad = [w for w in ("威胁", "攻击性", "愤怒", "敌意", "暴力") if w in code]
    check("风险那两段**代码里**没有下结论的词（威胁 / 攻击性 / 愤怒…）",
          not bad, f"这些词会显示给用户：{bad}")
    # 探针：剥注释的尺子不是空的 —— 同一段里必须量得出该有的东西。
    # 不配这条，正则写错把整段剥成空串时，上面那条会**因为没词可查**而更绿。
    check("○ 探针：剥完注释那一段还在，且量得出「风险等级」「线索」",
          "风险等级" in code and "线索" in code and len(code) > 400,
          f"剥后 {len(code)} 字符 —— 尺子空了的话上面那条证明不了任何事")

    # ── 接线：后端发了、前端不用，等于功能没做 ──
    check("renderState 里真的调了 renderRisk（不另开一条状态通道）",
          "renderRisk(vis.risk" in page.replace(" ", ""),
          "图形和列表必须读同一份 st，两条通道各有一个计时器会慢慢跑偏")
    check("SSE 那条路也画（快路径，不用等 2 秒一次的状态轮询）",
          "renderRisk(m.risk" in page.replace(" ", ""))

    # SSE 只**变了才带** risk。判据是"赋值在签名比较的分支里"——
    # 每帧都带也能让横幅亮，但那是每帧一次无用 JSON，而且是**另一套**语义：
    # 前端就再也分不出"没带 = 和上次一样"和"没带 = 没有风险"。
    appsrc = open(_os.path.join(_os.path.dirname(__file__), "..", "src", "web",
                                "app.py"), encoding="utf-8").read()
    m = _re.search(r"if sig != risk_sig:\s*\n\s*risk_sig = sig\s*\n"
                   r"\s*payload\[\"risk\"\] = risk", appsrc)
    check("★ SSE 里 risk 只在签名变了时才带（缺席＝和上次一样）",
          m is not None,
          "每帧都带的话前端分不出「没变」和「没风险」，横幅会在两次评估之间闪掉")
    # 探针：上面那条是"某段代码不存在"式断言，正则写错时它恒真。
    # 先证明同一段里量得出该有的东西，再用它量"没有 score"。
    # ★ 必须剥掉 docstring 再量：那个 docstring **自己就解释着"score 不在里面"**，
    #   不剥的话这条会因为注释而假红 —— 而第一版写成 `.*?\n\n`（空行即止），
    #   只切到了 `def ...` 加半行 docstring，于是"没有 score"**空过**成绿。
    #   两条一起看正是本项目那句：尺子空了，量什么都绿。
    sigfn = _re.search(r"\ndef risk_signature.*?\n\n\n", appsrc, _re.S)
    sigcode = _re.sub(r'""".*?"""', "", sigfn.group(0), flags=_re.S) if sigfn else ""
    check("○ 探针：risk_signature 的函数体切出来了，且量得出 level / risk_id",
          sigfn is not None and "level" in sigcode and "risk_id" in sigcode,
          f"切出 {len(sigcode)} 字符 —— 切不出来或切太短的话下一条永远绿")
    check("   └ 签名不含 score（面板压根不显示它，带上去只会白翻页）",
          "score" not in sigcode,
          "签名里塞一个每秒都动的数 = 每帧都判定为「变了」")


def test_page_js_syntax():
    """内联 JS 的语法检查（用 node --check，只解析不执行）

    为什么必须有这一条：页面脚本是**一整段内联 JS**，一个语法错误
    就会让整段都不执行 —— 症状是**页面全白**，而且浏览器控制台之外
    没有任何信号。Python 那侧 100 多条断言全都照常绿，因为它们检查的
    是「页面里有没有这段文字」，不是「这段文字能不能跑」。
    这是最隐蔽的故障模式，值得单独一个守卫。
    """
    section("2. 内联脚本语法（node --check）")

    import os
    import re
    import shutil
    import subprocess
    import tempfile

    node = shutil.which("node") or r"D:\nodejs\node.exe"
    if not (shutil.which("node") or os.path.isfile(node)):
        skip("内联 JS 语法检查", "这台机器上没找到 node")
        return

    from src.web.page import render_page

    page = render_page()
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", page, re.S)
    check("页面至少有一段内联脚本", len(scripts) >= 1, f"实际 {len(scripts)}")

    for i, js in enumerate(scripts):
        fd, path = tempfile.mkstemp(suffix=".js")
        os.close(fd)
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(js)
            r = subprocess.run(
                [node, "--check", path],
                capture_output=True, text=True,
                encoding="utf-8", errors="replace",
            )
            check(f"第 {i + 1} 段内联脚本（{len(js)} 字符）语法正确",
                  r.returncode == 0,
                  "语法错误会让整页脚本不执行 = 白屏：" + (r.stderr or "")[:300])
        finally:
            os.unlink(path)


def test_layout_static():
    """版面规则。**断言的是 CSS 文本，不是浏览器渲染结果** —— 见文件头。"""
    section("3. 版面分配（静态，读 CSS 文本）")

    from src.web.page import render_page

    page = render_page().replace(" ", "")

    check("侧边栏是固定 400px（不是百分比）",
          "grid-template-columns:minmax(0,1fr)400px" in page,
          "用百分比会让拉宽窗口时影像只拿到部分收益")
    check("影像格用 minmax(0,1fr) 吃掉全部剩余空间",
          "minmax(0,1fr)400px" in page)
    check("<1100px 降级为上下堆叠",
          "@media(max-width:1100px)" in page
          and "grid-template-columns:1fr" in page)
    check("堆叠时影像仍占主导高度（56vh）", "height:56vh" in page)

    # ★ 2026-09-14 人工验收发现：Ask 是侧栏里**唯一** flex-shrink 不为 0 的面板
    #   （其余 `.panel` 都是 `flex:none`），而它原来的 `min-height:0` 连地板都
    #   拆了 —— 于是展开任何一块面板，被拿走的都是 Ask 的空间，`#log` 塌到 0。
    #   这条钉住地板本身：它变回 0 或换成一个更小的值，那个症状会原样回来，
    #   而**静态测试之外没有任何东西会红**（这是浏览器渲染的事，桩测不出来）。
    check("Ask 面板有高度地板（否则展开别的面板会把它压没）",
          "min-height:min(150px,24vh)" in page,
          "min-height:0 = 可以被压到零；侧栏里只有 Ask 会收缩")

    # 不变形：img 必须受 max-width/max-height 约束，不能被拉成固定尺寸
    check("影像保持比例（max-width/max-height，不硬设宽高）",
          "max-width:100%;max-height:100%" in page,
          "硬设 width/height 会把人脸拉扁")
    check("覆盖层按实际显示矩形对齐（object-fit 会留黑边）",
          "alignOverlay" in page and "naturalWidth" in page,
          "不按实际矩形算，窗口比例一变框就整体偏移")

    # 框由前端 CSS 画，不由服务端画进 JPEG
    check("L 形角标用 ::before/::after", ".box::before" in page and ".box::after" in page)
    check("框位置变化有过渡（插值跟随，不跳帧）",
          "transition:left" in page)


# ══════════════════════════════════════════════════════════
# 3. 动态：起服务
# ══════════════════════════════════════════════════════════

def test_server_up():
    section("4. 服务启动与页面接口")

    register_builtin()

    ok, msg = manager.start("web")
    check("启动 web 模块", ok, msg)
    print(f"      {msg}")
    if not ok:
        return False

    status, headers, body = http("/")
    check("/ 返回 200", status == 200, f"实际 {status}")
    if status == 200:
        text = body.decode("utf-8", "replace")
        check("/ 返回的是 POI 页面", "PERSONAL MACHINE" in text)
        check("Content-Type 是 HTML",
              "text/html" in headers.get("content-type", ""))

    status, _, body = http("/api/health")
    check("/api/health 返回 200", status == 200, f"实际 {status}")
    if status == 200:
        j = json.loads(body)
        check("health 里有 vision 状态", "vision" in j, str(j))

    # ── 文档页必须关掉（docs_url=None）──
    status, _, _ = http("/docs")
    check("/docs 已关闭（不暴露接口文档）", status == 404, f"实际 {status}")

    return True


def test_stream():
    section("5. 影像流（MJPEG）")

    prefix = read_stream_prefix(4096)
    check("能读到字节", len(prefix) > 0, "一个字节都没读到，前端会白屏")
    check("以 MJPEG 边界 --frame 开头",
          prefix.startswith(b"--frame"),
          f"实际开头: {prefix[:40]!r}")
    check("含 Content-Type: image/jpeg",
          b"Content-Type: image/jpeg" in prefix)
    check("含 Content-Length",
          b"Content-Length:" in prefix)

    # 关键回归：摄像头**关着**时也必须推占位图
    # （原来的写法把占位图的 token 写成和初值一样的 -1，一帧都推不出去）
    check("摄像头未运行时仍推送占位图，不是永远空流",
          b"--frame" in prefix,
          "占位图成了死代码 —— 前端会一直白屏")


def test_detections_sse():
    section("6. 画面中的人（SSE）")

    events = read_sse("/api/detections", timeout=8.0, want=1)
    check("收到至少 1 个 SSE 事件", len(events) >= 1,
          "收不到说明框永远画不出来")

    if not events:
        return
    ev = events[0]
    check("事件里带 seq", "seq" in ev, str(ev)[:120])
    # ★ payload 的键是 **people**（原来是 detections）：它按**身体轨迹**发布，
    #   人转过身去也还在 —— 「脸是入口，不是载体」。
    check("事件里带 people 列表（按身体轨迹发布，不是人脸检测）",
          isinstance(ev.get("people"), list), str(ev)[:120])
    check("★ 老键 detections 真的没了（两个都在 = 同一份东西写两遍）",
          "detections" not in ev, str(sorted(ev))[:120])
    check("事件里带 stats", isinstance(ev.get("stats"), dict), str(ev)[:120])
    check("事件里带 vision_running 标志", "vision_running" in ev)

    # 坐标必须是归一化的 0-1：给像素坐标的话前端还得按当前显示尺寸换算，
    # 窗口一改就错位。★ 坐标现在在 `head` 里（**头框**），可以是 None ——
    # 那是"这一帧给不出头框"，前端自然不画，而不是编一个位置出来。
    bad = [
        d for d in ev["people"]
        if d.get("head") is not None and not (
            isinstance(d["head"], list) and len(d["head"]) == 4
            and all(isinstance(v, (int, float)) and 0 <= v <= 1
                    for v in d["head"]))
    ]
    check("所有头框坐标都在 0-1 之间（已归一化）；给不出就是 null",
          not bad, str(bad)[:200])
    check("★ 每个人一项都带 body_id / name / act / face（少一个前端就少一行）",
          all(all(k in d for k in ("body_id", "name", "act", "face"))
              for d in ev["people"]), str(ev["people"])[:200])
    # ★ 低/中/高三档都发（Phase 6b 的「只发 mid/high」是 2026-09-14 有意翻掉的），
    #   但**没有这一档时不许编** —— 那时整个键不出现，不是 {"level": "low"}。
    lv = [d.get("risk") for d in ev["people"] if "risk" in d]
    check("带了 risk 的每一项都是三档之一（没有第四种、也没有 null）",
          all(isinstance(r, dict) and r.get("level") in ("low", "mid", "high")
              for r in lv), str(lv)[:200])


def _push_one_reply(hear):
    """往 `hearing._replies` 里塞一条回答，量它有没有流到 `/api/state`。

    ★ 为什么不真喊一句：那要麦克风、要 Ollama、要几秒 —— 而这里要验的
      **只是那根线通不通**（`status()` → `/api/state` → 页面）。上游
      "回答是怎么产生的"由 `test_hearing_module.py` 那一整套盯着。
    ★ 兜底用 try/finally：塞进去的那条是**进程级的单例状态**，
      不还回去的话后面每一条读 `last_reply` 的断言都在看它。
    """
    from src.modules.hearing import hearing

    record = {"at": 1234567890.0, "command": "你好，现在几点",
              "reply": "状态接口验证用的回答", "speaker": "测试员",
              "voice_status": "fuzzy", "voice_reply": False, "ok": True}
    hearing._replies.append(record)
    try:
        status, _, body = http("/api/state")
        j = (json.loads(body).get("hearing") or {}).get("last_reply")
        check("★ 有回答时 last_reply 真的下发了（写死成 None 的话这里就红）",
              isinstance(j, dict) and j.get("reply") == record["reply"],
              f"实际 {j!r}")
        if isinstance(j, dict):
            # 这几个键各有各的用处：`at` 是页面判断"这条我画过没有"的**唯一**
            # 判据（缺了就是每 2 秒刷屏一次），`voice_status` 决定 Ask 里
            # 那行标不标「模糊带」，`ok` 区分回答和"没能回答：…"
            want = ("at", "command", "reply", "speaker", "voice_status",
                    "voice_reply", "ok")
            missing = [k for k in want if k not in j]
            check("   └ 该带的七个字段一个不少", not missing,
                  f"缺 {missing}；实际 {sorted(j.keys())}")
            check("   └ 模糊带的回答把状态一并带出来（Ask 里要标出来）",
                  j.get("voice_status") == "fuzzy", str(j.get("voice_status")))
    finally:
        hearing._replies.pop()


def test_state():
    section("7. 状态接口")

    # 先塞一条事件：后面要验的地方（分类字段非 null、中文分类描述）
    # 得有东西可验。空列表会让断言静默地"通过"，等于没验
    from src.memory.store import store as _s
    _s.log_event("system_event", detail="状态接口验证用事件", level="info")

    status, _, body = http("/api/state")
    check("/api/state 返回 200", status == 200, f"实际 {status}")
    if status != 200:
        return

    st = json.loads(body)
    for key in ("camera", "vision", "conversation", "home", "events", "modules",
                "hearing", "voice_job"):
        check(f"状态含 {key}", key in st, f"实际键: {sorted(st.keys())}")

    # ── 「念这一句」真的发出去了吗 ──
    #
    # ★ 这一条是补的洞：**原来没有任何测试盯着这件事**。而它的失效形态
    #   是本轮真栽过的那个 —— `state()` 里用了 `enroll_mod` 而那个 import
    #   写在别的函数里，于是整个端点 NameError。页面那边接不到字段时
    #   走的是"老后端没这个字段"那条分支（整块隐藏），**看起来完全正常**，
    #   只是用户又变成"不知道要念什么"。这正是最初那个 bug 的形状。
    #   ⇒ 判据不能是"键存在"（None 也算存在），要是**值对不对**。
    from src.audio import enroll as _enroll

    _plan = _enroll.plan()
    check("★ /api/state 下发「念这一句」（用户要在按按钮前读到它）",
          isinstance(st.get("enroll_sentence"), str)
          and len(st.get("enroll_sentence") or "") >= 4,
          f"实际 {st.get('enroll_sentence')!r} —— 页面收不到就会整块隐藏")
    check("★ 下发的句子就是 enroll.plan() 那一句（页面不写死，靠服务端给）",
          st.get("enroll_sentence") == _plan["sentence"],
          f"状态里 {st.get('enroll_sentence')!r} / plan() {_plan['sentence']!r}")
    check("★ 遍数也一并下发（页面上那句'三遍'以前是三处硬编码）",
          st.get("enroll_takes") == _plan["takes"]
          and isinstance(st.get("enroll_takes"), int),
          f"实际 {st.get('enroll_takes')!r} / plan() {_plan['takes']!r}")

    # ── 听觉：状态必须**便宜**（这个接口每 2 秒被拉一次）──
    hear = st.get("hearing") or {}
    for key in ("running", "microphone", "wake_words", "stats",
                "thresholds_placeholder", "frame_ms"):
        check(f"hearing 状态含 {key}", key in hear, f"实际键: {sorted(hear.keys())}")
    check("hearing 状态不给设备做探测（麦克风那部分来自内存里的字段）",
          isinstance(hear.get("microphone"), dict)
          and "state" in (hear.get("microphone") or {}),
          "探测设备会每 2 秒抢一次麦克风")

    # ── 回答这一路（2026-09-14 接通回答）──
    #
    # ★ 这三样缺一个，页面上的失效形态都是**静默**的：
    #   · `voice_reply` 缺了 → 复选框按默认值画，`/voice reply off` 之后
    #     网页上那个勾**还是勾着的**（用户以为开着，其实没声）
    #   · `last_reply` 缺了 → 语音问出来的那一轮永远不会出现在 Ask 里，
    #     而"它不回答我"正是用户这次报的第二个问题
    #   · `dispatch_queue` 缺了 → 队列堵着时界面上一片正常
    for key in ("last_reply", "voice_reply", "dispatch_queue"):
        check(f"hearing 状态含 {key}", key in hear, f"实际键: {sorted(hear.keys())}")
    check("voice_reply 是布尔（不是 None —— 那会让页面的 `!== false` 判据恒真）",
          isinstance(hear.get("voice_reply"), bool),
          f"实际 {hear.get('voice_reply')!r}")
    # 没人回答过时它必须是 None。★ 空 dict 会让页面画出一行**空白回答**，
    # 而 `!r` 会把两者都打成"像空的"，所以判据写成 `is None`
    check("没人问过时 last_reply 是 None（不是空 dict）",
          "last_reply" in hear and hear["last_reply"] is None,
          f"实际 {hear.get('last_reply')!r}")

    # ★★ 但上面那条**自己一个人是没牙齿的**：把 `last_reply` 写死成 None
    #    它照样绿（`scripts/_breakrun.py` 的 `reply_not_pushed` 就是这么报的）。
    #    真正要验的是"回答真的从 hearing 流到 /api/state"—— 那就得
    #    先**有**一条回答。这里直接往 `hearing._replies` 里塞一条，
    #    走 `status()` 读回来；塞的是 hearing 记录回答用的那份结构，
    #    所以将来字段改名了这里会跟着红。
    _push_one_reply(hear)

    # 时间预算：这条不是性能测试，是**结构性**的 ——
    # 一个每 2 秒调用的接口一旦开始做实事（探设备 / 建 onnx 会话），
    # 症状是"整个网页慢慢变卡"，而那时没人会想到是状态接口干的
    t0 = time.time()
    for _ in range(3):
        http("/api/state")
    dt = (time.time() - t0) / 3 * 1000
    check(f"/api/state 稳定后每次 {dt:.0f}ms（<1500ms）", dt < 1500,
          "状态接口做实事了 —— 它应该只读内存里的计数")

    # home 必须来自 store.who_is_home()，不是前端自己算的 ——
    # 否则屏幕上的人和 Agent 说的人会不一致，而这种不一致不会报错，
    # 只会让人怀疑「它到底看没看见我」
    from src.memory.store import store

    live = store.who_is_home()
    check("home 与 store.who_is_home() 是同一份事实（屏幕和 Agent 不各说各话）",
          len(st.get("home", [])) == len(live),
          f"接口给了 {len(st.get('home', []))} 人，store 说有 {len(live)} 人")

    mods = {m["name"] for m in st.get("modules", [])}
    check("modules 里列出了 vision 和 web",
          {"vision", "web"} <= mods, str(mods))

    cam = st.get("camera") or {}
    check("camera 里有 state 字段", "state" in cam, str(cam))
    check("camera 报告的绑定信息正确",
          cam.get("resolution") is not None, str(cam))

    # ── 事件的分类字段不能是 null ──
    # store 返回的键是 "type"，不是 "event_type"。写错了不会报错，
    # 只会让每个事件的分类都变成 null —— 而前端拿 detail 兜了底，
    # 界面上看着完全正常，只有分类悄悄没了。这个 bug 真发生过
    evs = st.get("events") or []
    if evs:
        nulls = [e for e in evs if e.get("type") is None]
        check(f"{len(evs)} 条事件都带分类（不是 null）", not nulls,
              f"{len(nulls)} 条没有分类 —— 键名很可能写错了："
              f"store 给的是 'type' 不是 'event_type'")
        check("事件带 type_desc（给人看的中文分类）",
              all(e.get("type_desc") for e in evs),
              str(evs[0])[:160])
    else:
        print("      （当前没有事件，跳过分类字段检查）")


def test_person_api():
    """人物档案接口。数据落在临时库里（见文件头的 _sandbox），不碰真实记忆"""
    section("8. 人物档案接口（新建 / 查看 / 编辑 / 角色）")

    NAME = "测试人物甲"

    # ── 基础：列表接口在 ──
    status, _, body = http("/api/people")
    check("/api/people 返回 200", status == 200, f"实际 {status}")
    if status == 200:
        check("列表接口带 people 键", "people" in json.loads(body))

    # 名字走 URL 路径，中文必须百分号编码 —— 前端的 encodeURIComponent
    # 就是干这个的。不编码的话 urllib 连请求都发不出去（本脚本第一版
    # 就栽在这，表现为 status=None，看起来像"服务器挂了"）
    def person_url(name):
        return "/api/person/" + urllib.parse.quote(name)

    # ── 查不存在的人 → 404，不是 500 ──
    status, _, body = http(person_url("查无此人"))
    check("查不存在的人返回 404", status == 404, f"实际 {status}")

    # ── 建档：不勾采脸也要能建（允许先记下一个还没见过面的人）──
    status, _, body = http("/api/person", method="POST", payload={"name": NAME})
    check("没有采脸也能建档", status == 200, f"实际 {status} {body[:120]}")
    if status == 200:
        j = json.loads(body)
        check("建档成功返回 ok", j.get("status") == "ok", str(j)[:160])
        check("新人默认角色是普通人",
              (j.get("profile") or {}).get("role") == "known",
              str(j.get("profile"))[:160])
        check("没采脸时 face 字段为 null（不假装拍了）",
              j.get("face") is None)

    # ── 写完整档案 ──
    status, _, body = http(
        "/api/person", method="POST",
        payload={"name": NAME, "role": "enemy", "nationality": "中国",
                 "birthday": "1990-03-08", "occupation": "测试用",
                 "notes": "这是测试人物"},
    )
    check("保存完整档案返回 200", status == 200, f"实际 {status} {body[:120]}")

    status, _, body = http(person_url(NAME))
    check("查询已建档的人返回 200", status == 200, f"实际 {status}")
    p = json.loads(body)
    check("角色已保存（敌人）", p.get("role") == "enemy", str(p.get("role")))
    check("角色带中文描述", p.get("role_desc") == "敌人", str(p.get("role_desc")))
    check("国籍已保存", p.get("nationality") == "中国")
    check("生日已保存", p.get("birthday") == "1990-03-08")
    check("身份已保存", p.get("occupation") == "测试用")
    check("「其它」存进 notes", p.get("notes") == "这是测试人物")

    # ── 年龄是算出来的，不是存的 ──
    from src.memory.store import age_from_birthday
    check("接口返回的年龄与现算的一致（年龄没被存成死数）",
          p.get("age") == age_from_birthday("1990-03-08"),
          f"接口 {p.get('age')} vs 现算 {age_from_birthday('1990-03-08')}")

    # ── 空串 = 清空（表单里删掉国籍再保存，就该真的没了）──
    status, _, body = http(
        "/api/person", method="POST",
        payload={"name": NAME, "nationality": ""},
    )
    check("空串清空返回 200", status == 200, f"实际 {status}")
    _, _, body = http(person_url(NAME))
    p2 = json.loads(body)
    check("国籍被清空", p2.get("nationality") is None, str(p2.get("nationality")))
    check("清空国籍不影响角色", p2.get("role") == "enemy")
    check("清空国籍不影响生日", p2.get("birthday") == "1990-03-08")

    # ── 非法角色被拒，且是 400 不是 500 ──
    status, _, body = http(
        "/api/person", method="POST",
        payload={"name": NAME, "role": "超级管理员"},
    )
    check("非法角色返回 400", status == 400, f"实际 {status}")
    check("非法角色有可读的错误信息",
          "只能使用" in json.loads(body).get("error", ""), body[:160])

    # ── 缺姓名 → 400 ──
    status, _, _ = http("/api/person", method="POST", payload={"nationality": "中国"})
    check("缺姓名返回 400", status == 400, f"实际 {status}")

    # ── 角色词表由后端下发，前端不写死 ──
    _, _, body = http("/api/state")
    st = json.loads(body)
    roles = {r["value"]: r["label"] for r in st.get("roles", [])}
    check("/api/state 下发角色词表", len(roles) == 4, str(roles))
    check("词表内容正确",
          roles.get("creator") == "创生人" and roles.get("enemy") == "敌人",
          str(roles))

    # ── 在场的人要带角色，否则侧边栏上不了色 ──
    from src.memory.store import store as _store
    _store.start_visit(NAME, detail="测试上门")
    try:
        _, _, body = http("/api/state")
        home = json.loads(body).get("home", [])
        mine = [h for h in home if h["name"] == NAME]
        check("在场的人出现在 home 里", len(mine) == 1, str(home)[:160])
        if mine:
            check("在场的人带 role（侧边栏靠它上色）",
                  mine[0].get("role") == "enemy", str(mine[0]))
            check("在场的人带 role_desc（中文由后端给）",
                  mine[0].get("role_desc") == "敌人", str(mine[0]))
    finally:
        _store.end_visit(NAME)

    # ── 视觉没开时不许假装采到了脸 ──
    from src.modules.vision import vision
    if not vision.running:
        status, _, body = http(
            "/api/person", method="POST",
            payload={"name": "测试人物乙", "capture_face": True},
        )
        check("视觉未启用时采脸被拒（400 而不是假装成功）",
              status == 400, f"实际 {status}")
        check("拒绝理由可读",
              "视觉模块未启用" in json.loads(body).get("error", ""), body[:160])
        # 采脸失败**不该**留下半个人物记录：用户说的是「拍下这个人并记档」，
        # 悄悄存一条没有人脸的记录，他会以为录进去了
        ghost, _, _ = http(person_url("测试人物乙"))
        check("采脸失败时不会留下半个人物记录（查无此人）",
              ghost == 404, f"实际 {ghost} —— 记录被建出来了")
    else:
        print("      （视觉正在运行，跳过「未启用时拒绝采脸」检查）")


def test_module_toggle():
    section("9. 网页端模块开关（CLI 之外的第二入口）")

    status, _, body = http("/api/modules/nope/toggle", method="POST")
    check("未知模块返回 404", status == 404, f"实际 {status}")
    if status == 404:
        j = json.loads(body)
        check("错误信息可读", "没有名为" in j.get("error", ""), str(j))

    # 真的开一次 vision —— 这正是「网页能当开关用」的证据
    from src.modules.vision import vision

    ok, why = _camera_ok()
    if not ok:
        skip("真实开关 vision", why)
        return

    status, _, body = http("/api/modules/vision/toggle", method="POST")
    check("toggle 返回 200", status == 200, f"实际 {status}")
    if status == 200:
        j = json.loads(body)
        check("toggle 成功打开 vision", j.get("status") == "ok", str(j))
        check("返回体里带 running=True", j.get("running") is True, str(j))
        check("模块真的在跑（不只看返回体）", vision.running)

    # 再点一次关掉
    status, _, body = http("/api/modules/vision/toggle", method="POST")
    if status == 200:
        j = json.loads(body)
        check("再点一次关掉", j.get("running") is False, str(j))
        check("模块真的停了", not vision.running)


def _camera_ok():
    try:
        import cv2
    except ImportError:
        return False, "cv2 未安装"
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    ok = cap.isOpened()
    if ok:
        ret, _ = cap.read()
        ok = bool(ret)
    cap.release()
    return ok, "" if ok else "摄像头打不开"


def test_ask():
    section("11. 边栏提问")

    if not ollama_up():
        skip("/api/ask", "Ollama 没在跑（127.0.0.1:11434 连不上）")
        return

    t0 = time.time()
    status, _, body = http("/api/ask", method="POST",
                           payload={"text": "现在几点了？"}, timeout=90)
    dt = time.time() - t0
    check("/api/ask 返回 200", status == 200, f"实际 {status}")
    if status != 200:
        return

    j = json.loads(body)
    check("回答状态是 ok", j.get("status") == "ok", str(j)[:200])
    check("拿到了非空回答", bool((j.get("reply") or "").strip()), str(j)[:200])
    check(f"回答耗时 {dt:.1f}s（模型本身要 3-10s，这里只看是否返回）", dt < 90)
    print(f"      回答: {str(j.get('reply'))[:80]}")

    # 历史接口应当能看到刚才那轮
    status, _, body = http("/api/history")
    if status == 200:
        msgs = json.loads(body).get("messages", [])
        check("历史里能看到刚才的提问", any(m["role"] == "human" for m in msgs),
              str(msgs)[:200])
        check("历史里只有有文字的消息（工具调用不渲染）",
              all(m["role"] in ("human", "ai") and isinstance(m["content"], str)
                  for m in msgs),
              str(msgs)[:200])

    # 空问题
    status, _, body = http("/api/ask", method="POST", payload={"text": "  "})
    if status == 200:
        check("空问题被拒绝", json.loads(body).get("status") == "error",
              body.decode("utf-8", "replace")[:120])


# ══════════════════════════════════════════════════════════
# 10-12：声纹作业 / 提问 / 停止恢复
# ══════════════════════════════════════════════════════════

def test_voice_api():
    """声纹作业接口 + 进度快照的线程安全

    作业本身（真的录音）没法在这里跑 —— 它要一个真人对着麦克风说三遍话。
    这里验的是它**周围**的那圈东西：拒绝路径、空态、快照是不是拷贝、
    以及"不许两个作业同时跑"。这几条恰恰是出问题时最难查的部分：
    拒绝路径写错的表现是"点了没反应"，而快照不拷贝的表现是
    `RuntimeError: dictionary changed size` —— 一个只在真正有人录声纹时
    才会出现的崩溃。
    """
    section("10. 声纹作业接口（录声纹 / 试音 / 进度）")

    from src.modules.hearing import hearing
    from src.web import app as web_app

    # ── 空态 ──
    status, _, body = http("/api/voice/job")
    check("/api/voice/job 返回 200", status == 200, f"实际 {status}")
    j = json.loads(body) if status == 200 else {}
    check("没有作业时 job 是 null（不是空对象 —— 前端靠它区分「没跑」和「跑完了」）",
          "job" in j and j["job"] is None, str(j)[:160])

    # ── 拒绝路径 ──
    status, _, body = http("/api/voice/enroll", "POST", {"name": "   "})
    txt = body.decode("utf-8", "replace")
    check("录声纹不给名字 → 409（不是假装开始录）", status == 409, f"实际 {status}")
    check("拒绝理由可读", "人名" in txt, txt[:160])

    if hearing.running:
        skip("听觉正在跑，跳过「没开就该拒绝」这一条",
             "本脚本不替用户关掉正在运行的模块")
    else:
        status, _, body = http("/api/voice/enroll", "POST", {"name": "测试声纹甲"})
        txt = body.decode("utf-8", "replace")
        check("听觉没在跑时录声纹 → 409（不假装成功）", status == 409, f"实际 {status}")
        check("拒绝理由指向「去打开 hearing」", "听觉模块没有开启" in txt, txt[:200])
        status, _, body = http("/api/voice/test", "POST", {})
        check("听觉没在跑时试音 → 409", status == 409, f"实际 {status}")

    # ── 快照必须是**拷贝** ──
    #
    # ★ 作业线程在跑的时候会往 `progress` 里追加，而快照要被 json 序列化 ——
    #   边序列化边追加会撞 `RuntimeError: dictionary changed size`。
    #   实现这个接口的时候真踩过一次，所以拿它当断言钉住。
    fake = {"kind": "test", "label": "试音", "name": None, "state": "running",
            "progress": ["第一行"], "message": "", "started_at": 1.0,
            "finished_at": None}
    with web_app._VOICE_JOB_LOCK:
        web_app.voice_jobs["current"] = fake
    try:
        snap = web_app._voice_job_snapshot()
        check("快照带上了进度行", (snap or {}).get("progress") == ["第一行"], str(snap))
        snap["progress"].append("测试追加的一行")
        check("快照是拷贝：改它不影响作业本身（否则序列化时会炸）",
              fake["progress"] == ["第一行"], str(fake["progress"]))

        status, _, body = http("/api/voice/job")
        got = (json.loads(body) if status == 200 else {}).get("job") or {}
        check("接口能看见一个进行中的作业", got.get("state") == "running", str(got)[:160])

        # 并发防呆：两个作业同时跑会**抢同一份麦克风租约**（各自一份，
        # 但两个人都对着同一个设备说话），用户会以为程序卡了
        ok, msg = web_app._start_voice_job("test")
        if hearing.running:
            check("已有作业在跑时再起一个被拒绝", not ok, str(msg))
            check("拒绝理由说的是「正在…」", "正在" in str(msg), str(msg))
            check("被拒绝时没有把原作业顶掉",
                  web_app.voice_jobs["current"] is fake)
        else:
            # 顺序也是契约：这条闸门在"听觉没开"之后，所以现在拦下它的是**前一条**。
            # 断言它，是为了防止有人调换顺序时把话说错（提示让用户去开 hearing，
            # 而真正的原因其实是已经有一个作业在跑）
            check("听觉没开时，拦下它的是「没开启」那条（闸门顺序是契约）",
                  not ok and "听觉模块没有开启" in str(msg), str(msg))
    finally:
        with web_app._VOICE_JOB_LOCK:
            web_app.voice_jobs["current"] = None

    check("清掉作业之后快照回到 None",
          web_app._voice_job_snapshot() is None)


def test_voice_reply_switch():
    section("10b. 「语音回答」开关（网页与 CLI 是同一个开关）")

    from src.modules.hearing import voice_reply_enabled

    # ★ 先记下**用户的真实选择**，跑完还原 —— 这条断言脚本会写盘
    #   （`data/hearing.json`），不还原的话用户下次启动 agent 时
    #   语音回答的开关状态会**被测试改掉**，而这件事没有任何地方看得出来。
    original = voice_reply_enabled()

    try:
        status, _, body = http("/api/voice/reply", "POST", {"on": True})
        check("打开：返回 200", status == 200, f"实际 {status}")
        j = json.loads(body)
        check("打开之后状态是 true", j.get("voice_reply") is True, body[:200])
        check("打开这个动作**真的落盘**了（不是只回了句话）",
              voice_reply_enabled() is True)

        status, _, body = http("/api/voice/reply", "POST", {"on": True})
        check("★ 幂等：再发一次还是 200，值不变（重试/双击不会出岔）",
              status == 200 and json.loads(body).get("voice_reply") is True,
              body[:200])

        status, _, body = http("/api/voice/reply", "POST", {"on": False})
        j = json.loads(body)
        check("关掉之后状态是 false",
              status == 200 and j.get("voice_reply") is False, body[:200])
        check("关掉也真的落盘了", voice_reply_enabled() is False)

        # ★ 落盘之后 `/api/state` 要跟着变 —— 页面那 2 秒一轮的轮询
        #   读的就是它。这一条是"开关在界面上真的动起来"的关键一半：
        #   端点写对了但状态接口没带上，表现是**点了没反应**
        _, _, body = http("/api/state")
        check("★ /api/state 跟着变（否则点了网页上没反应）",
              (json.loads(body).get("hearing") or {}).get("voice_reply") is False,
              body[:200])

        # 坏 body：不能 500，也不能悄悄改成别的值
        status, _, body = http("/api/voice/reply", "POST", {})
        check("不给 on 时按 false 处理（不崩、也不乱改）",
              status == 200 and voice_reply_enabled() is False, body[:200])
    finally:
        from src.modules.hearing import set_voice_reply
        set_voice_reply(original)
        check("（收尾）用户的原始选择被还原了",
              voice_reply_enabled() is original,
              f"原来 {original}，现在 {voice_reply_enabled()}")


def test_person_clues_static():
    section("10c. 头框线索开关（静态那一半：不起服务器）")

    import src.modules.vision as vmod
    from src.paths import HEARING_PREFS, VISION_PREFS

    # ★ 两个开关各写各的文件。共用一个的话，扳「念出回答」会把「头框线索」
    #   一起抹掉 —— 而两边都显示成功。
    check("★ 视觉偏好与听觉偏好不是同一个文件（两个开关互不覆盖）",
          VISION_PREFS != HEARING_PREFS,
          f"两个都是 {VISION_PREFS}")
    check("而且写在 data/ 下（「用户此刻选了什么」，不是 config 里的设计常量）",
          "/data/" in VISION_PREFS.as_posix()
          and VISION_PREFS.name == "vision.json",
          VISION_PREFS.as_posix())
    check("★ 默认关（用户 2026-09-14：「只有开关打开时才会显示线索」）",
          vmod.PERSON_CLUES_DEFAULT is False)

    # ★ 「同一份东西写两遍就会漂移」：读写偏好只有 src/prefs.py 一份实现，
    #   这个模块只做转发。哪天有人在这里就地写一个 json.dump，两边的
    #   "坏文件怎么办"就会开始不一样（一边静默覆盖、一边只说一次）。
    import inspect

    src = inspect.getsource(vmod)
    check("★ vision.py 自己不碰 json —— 读写偏好的实现只有 src/prefs.py 一份",
          "json.dump" not in src and "json.load" not in src)
    check("   └ 非空探针：它确实 import 了那份实现（不是整段都没了）",
          "from src.prefs import" in src)
    from src.modules import hearing as hmod
    check("听觉那边也一样（搬家之后旧实现留着的只有注释）",
          "json.dump" not in inspect.getsource(hmod))


def test_people_list_static():
    section("10e. 「画面中的人」列表模式（静态：卡片契约 + 跨模块常量）")

    from src.web.page import render_page

    page = render_page()
    check("侧栏有「画面中的人」按钮，进得去这个模式",
          'id="plist"' in page, page[page.find("id=\"plist\"") - 60:][:120])

    # ★ 卡片上那三行必须**和头框同一份实现**。卡片另拼一遍的话，改动一处
    #   而漏掉另一处是迟早的事 —— 而漏掉的表现是"头框上写着情绪、卡片上没有"，
    #   同一个人两处说法不一样，读的人分不出哪边是对的。
    #   判据是**字面同形**（连顺序一起）：两处各一处，共 2 次。
    same = "actLine(p.act) + emoLine(p.emo) + riskLine(p.risk)"
    check("★ 卡片和头框的那三行是同一串字（顺序也一起钉住，共 2 处）",
          page.count(same) == 2, f"命中 {page.count(same)} 次")
    for fn in ("riskLine", "actLine", "emoLine"):
        check(f"   └ {fn}() 只有一份实现（两处都调它，不是各写一个）",
              page.count(f"function {fn}(") == 1,
              f"命中 {page.count('function ' + fn + '(')} 次")

    # ★ 跨模块常量：「已离开」的卡片留多久，必须**长过**个人风险的窗口。
    #   短过它就会在人还在风险窗口里的时候把卡片撤掉 —— 那正是「人刚走出去
    #   两步，列表就当他没来过」。这两个数分在两个模块里（一个在前端、
    #   一个在后端），没有任何东西会提醒改的人另一个也要动，所以钉在这儿。
    from src.vision.risk import WINDOW_SECONDS
    m = re.search(r"GONE_KEEP_MS\s*=\s*(\d+)", page)
    check("★ GONE_KEEP_MS 是个具名常量（不是散在代码里的字面量）",
          m is not None, "没找到 GONE_KEEP_MS = <数字>")
    if m:
        keep = int(m.group(1))
        check("★ 它比 risk.WINDOW_SECONDS 长（卡片不能比风险窗口先撤）",
              keep > WINDOW_SECONDS * 1000,
              f"{keep}ms vs 窗口 {WINDOW_SECONDS}s")


def test_person_clues_switch():
    section("10d. 「头框线索」开关（端点 + 真的落盘 + 状态接口跟着变）")

    from src.modules.vision import person_clues_enabled

    # ★ 先记下**用户的真实选择**，跑完还原 —— 这条断言脚本会写盘
    #   （`data/vision.json`），不还原的话用户下次启动 agent 时
    #   头框上那条线索的开关状态会**被测试改掉**。
    original = person_clues_enabled()

    try:
        status, _, body = http("/api/vision/clues", "POST", {"on": True})
        check("打开：返回 200", status == 200, f"实际 {status}")
        j = json.loads(body)
        check("打开之后状态是 true", j.get("person_clues") is True, body[:200])
        check("打开这个动作**真的落盘**了（不是只回了句话）",
              person_clues_enabled() is True)

        status, _, body = http("/api/vision/clues", "POST", {"on": True})
        check("★ 幂等：再发一次还是 200，值不变（重试/双击不会出岔）",
              status == 200 and json.loads(body).get("person_clues") is True,
              body[:200])

        status, _, body = http("/api/vision/clues", "POST", {"on": False})
        check("关掉之后状态是 false",
              status == 200 and json.loads(body).get("person_clues") is False,
              body[:200])
        check("关掉也真的落盘了", person_clues_enabled() is False)

        # ★ 落盘之后 `/api/state` 要跟着变 —— 页面那 2 秒一轮的轮询读的就是它。
        #   端点写对了但状态接口没带上，表现是**勾了没反应**。
        _, _, body = http("/api/state")
        check("★ /api/state 的 vision.person_clues 跟着变（否则勾了网页上没反应）",
              (json.loads(body).get("vision") or {}).get("person_clues") is False,
              body[:200])

        # 坏 body：不能 500，也不能悄悄改成别的值
        status, _, body = http("/api/vision/clues", "POST", {})
        check("不给 on 时按 false 处理（不崩、也不乱改）",
              status == 200 and person_clues_enabled() is False, body[:200])
    finally:
        from src.modules.vision import set_person_clues
        set_person_clues(original)
        check("（收尾）用户的原始选择被还原了",
              person_clues_enabled() is original,
              f"原来 {original}，现在 {person_clues_enabled()}")


def test_release_and_recover():
    section("12. 停止后端口释放，并能再次启动")

    ok, msg = manager.stop("web")
    check("停止 web 成功", ok, msg)
    print(f"      {msg}")

    check("停止后端口可重新 bind（socket 真的放开了，不是改了个字段）",
          not port_in_use(BIND_HOST, PORT),
          f"{PORT} 仍被占用")

    # 停止后请求应当失败，而不是连到一个半死的服务
    status, _, _ = http("/api/health", timeout=3)
    check("停止后请求连不上（服务确实没了）", status is None,
          f"竟然还返回 {status}")

    ok, msg = manager.start("web")
    check("能再次启动（可恢复）", ok, msg)

    if ok:
        status, _, _ = http("/api/health")
        check("恢复后接口可用", status == 200, f"实际 {status}")


def main():
    print("POI 网页界面验证（Phase 5）")
    print("=" * 56)

    test_page_static()
    test_page_js_syntax()
    test_layout_static()
    test_person_clues_static()
    test_people_list_static()

    up = test_server_up()
    if up:
        test_stream()
        test_detections_sse()
        test_state()
        test_person_api()
        test_module_toggle()
        test_voice_api()
        test_voice_reply_switch()
        test_person_clues_switch()
        test_ask()
        test_release_and_recover()
    else:
        print("\n  ⊘ 服务没起来，动态部分全部跳过")

    manager.stop_all()

    passed = sum(_results)
    total = len(_results)
    print("\n" + "=" * 56)
    if passed == total:
        print(f"✅ 全部通过：{passed}/{total}")
        result = 0
    else:
        print(f"❌ 失败 {total - passed} 项：通过 {passed}/{total}")
        result = 1

    print("""
────────────────────────────────────────────────────────
以下必须用眼睛看（本脚本不假装它能替代浏览器实测）：

  ── 基本观感 ──
  1. 浏览器打开 http://127.0.0.1:8765
  2. 手在镜头前挥 → 出现框，跟着手动
  3. 站起来走到画面边缘 → 框不变形（人脸没被拉扁）
  4. 把窗口从 1920 拉到 1200 → **侧边栏宽度不变**，缩小的是影像
  5. 窗口窄到 1100 以下 → 变成上下堆叠
  6. 在 ASK 里提问 → 回答显示在边栏，不是只弹在终端
  7. 终端 REPL 的提示符**没有被 uvicorn 日志打碎**

  ── 角色 → 颜色 → 头部标签（2026-09-13 改版，重点看这个）──
  8. **先做这一步**：点侧边栏里自己的名字 → 角色选「创生人」→ 保存
     （迁移给已登记的人默认是「普通人」，不改的话第 9 条不会是黄的）
  9. 站到镜头前 → 头部框是**黄色** #ffd166
 10. **框上方紧贴着头**是名字，名字下面是第二行小字，形如
     「创生人 · 中国 · 36岁」。这一行就是你要的「头部附近的基础信息」；
     没出现说明 profileLine 没生效，或者这个人没档案
 11. 侧边栏 SUBJECTS 里你的名字也是**黄色**，后面跟「创生人」
     —— 框和列表的颜色必须一致（两边共用 roleColor()，不一致就是 bug）
 12. 站起来 / 蹲下，让框贴到画面**顶端** → 标签**翻到框下方**，
     名字不被裁掉（这是最常发生的情况，人站着时头就在画面顶部）
 13. **走开 ≥15 秒再回来 → 框仍然是黄色**，第二行基础信息也还在。
     变白 = 人脸识别没认出来（白色是陌生人的颜色），是真 bug；
     变红/变青绿 = 角色读错了

  ── 档案 ──
 14. 点侧边栏里的名字 → 弹出档案面板，已填的字段有值、空的字段**不显示空行**
 15. 改角色为「敌人」保存 → 框**立刻**变红，第二行也跟着变成「敌人」
 16. 改回来（普通人）→ 变青绿 #00ffc8，第二行变「普通人」

  ── 录入 ──
 17. 顶上输入框打一个名字回车 → 弹出新建表单，**默认勾着「顺便采集人脸」**
 18. 保存 → 提示「已录入 XXX」，SUBJECTS 里出现这个人
 19. 生日填 1990-03-08 → 面板里显示出生日**和算出来的年龄**
 20. 把国籍删空再保存 → 再打开，国籍那行**消失**（不是显示成空）；
     同时画面上那人头部标签第二行里的国籍**也没了**（不是留个空位）

  ── 听觉（2026-09-14 新增，重点看这个）──
 ⚠️ 先决条件：**先做完下面的 24 和 26**，否则声纹那一栏永远是空的，
    看到的所有"认不出"都只是"还没录过声纹"
 23. /modules on hearing（或点侧栏 Modules 里 hearing 的开关）→
     MIC 那行显示设备名、INPUT 变成 LISTENING；终端出现「🎧 听觉已开启」
     —— 开关**两边都能用**，且状态一致（第 7 条已经验过同源）
 24. 侧栏 Hearing 面板底下输入自己的名字 → 点「录声纹」→ 念同一句话三遍
     → 进度一行行往上走，最后显示「已记住 XXX 的声音：3 遍」
     ★ 本轮改过：原来这里跟着「最低相似度 x.xx」，那个小数已砍掉；
       进度板也不再说「三遍最低相似度 0.xx」（遍数改成真读数）
     ⚠️ 如果它让你重录，**照着重录** —— 存一份自己跟自己对不上的声纹，
        只会在以后每次唤醒时安静地把你拒掉
 25. 录完之后：ENROLLED 变成 1 人；点自己的名字打开档案，
     顶部那行出现「声纹 N 遍」（不再是「未录声纹」，也不再是裸小数 0.xx）
 26. 点「试音」→ 说一句话 → 进度板给出「判定：…」和候选分数，
     并且**它自己写着「这一遍不会写进记忆」**；试音前后 HEARD 的段数会增加
     （试音自己借了一份麦克风租约，hearing 那边照样在听，这是设计不是 bug）
 27. 看着 Hearing 面板说话 → HEARD 的段数跟着涨，LAST 那行出现
     「N 秒前 · 你自己 · 0.xx」和这一句转出来的文字
 28. **喊「你好」→ 它回答你**（2026-09-14 接通回答这一轮改的就是这条）
     —— 终端出现「🎤 醒来：测试员 — …」**并且紧接着**一条「🤖 Agent: …」，
     **同时扬声器直接出声**（不用点任何东西）；面板 WAKE 计数 +1、
     LAST 那行标「已唤醒」、Ask 里追加了同一句话。
     NEAR MISS 的数字**不动**（命中了就不算 near miss）
     ★ 之前的清单在这里写着「**但它不会回话**」—— 那条已经过期了。
       现在不回答才是问题，先看 `/voice` 里那三行（回答次数 / 语音回答 / 队列）
 29. 「你好，今天天气怎么样」→ 一样能唤醒、能回答（问题部分被当成命令）
 30. 面板上「语音回答」**取消勾选** → 再喊一次 → **只有文字、没有声音**；
     重新勾上（**不用重启**）→ 又有声音。
     `/voice reply off` / `on` 是同一个开关，两边状态必须一致
 31. 让**另一个人**说「你好」→ 终端**不会**出现「🎤 醒来」
     （声纹闸门在唤醒词之前，这就是「别人说唤醒词无效」）；
     但记忆里会多**一条** `person_unknown` 警告（面板 UNKNOWN +1）——
     那是「有人冒充叫我」要被看见，和"唤醒"是两件事。
     同一个人 120 秒内只记一条
 32. **模糊带**：说话时声音小/离得远一点，LAST 那行会变成
     「测试员 · 模糊带（像但不够像）」**黄色**（不是绿油油的「本人」）。
     同一时刻 Ask 里那条回答的署名会写成「PM · 模糊带」
     ★ 这一行现在**只有状态词，没有那个小数**了（2026-09-14 撤的）。
       原来那条断言说"这一行是判断阈值够不够松的唯一依据" —— 那个理由
       现在不成立了：阈值该由 diag_voiceprint.py 拿真人录音标定，
       不该靠在侧栏上读两位小数（而且那个数本身就是占位符）
 33. **回音防护**：它正在说话的时候你自己喊一句「你好」→ 不触发第二轮；
     记忆里那条 `voice_command` 带着 `self_echo`
 34. ★ 阈值警告**换了地方**（2026-09-14）：它在**终端**里、`/voice` 那一屏上，
     **不在网页上了**。所以这一条要反过来看：
     跑 `venv/Scripts/python.exe main.py` → 输入 `/voice` → 应当在输出里看到
     「⚠️ 声纹阈值…占位符…」那一行（不用先开听觉模块，它跟运行状态无关）。
     **网页上不该再有它**；而它哪天从 `/voice` 里也消失了，那才是真问题
     （说明有人把它当定值定下来了）

  ── 态势 / 风险横幅（视觉增强 Phase 6，2026-09-14 新增）──
 ⚠️ 阈值全是**手定先验**（`SPEED_RUSH` / `CLOSE_RATIO` / 整张权重表），
    `diag_behavior.py` 只给观测分布、给不出阈值。所以下面这些"没红"
    只说明**管道通了**，不说明等级判得准 —— 准不准要等真机标定
 38. 侧栏多了一块 Situation，能折叠、收起来重新加载还记得（和其他块一样）；
     里面「风险等级」那一行有值，下面是「线索」列表和「读数」三行
     ★ 里面**不该有分数、权重、也不该有「表情」那一行** —— 表情那一路
       （Phase 3）还没定案，没接的东西不摆占位
 39. 站着不动（不在镜头前晃、不快步走）→ 等级是「低」，**画面上方没有横幅**
     （用户拍板：低只让面板可见，不打扰）
 40. 让人从远处快步走向镜头、或在近处大幅挥动 → 等级升到「中」或「高」，
     **画面左上角出现横幅**，写着「风险等级：中/高」和引用的那几条线索
     中 = 琥珀色，高 = **洋红色**（红只给高）
 41. 点横幅右边的 × → 横幅收起，**并且它不会每 2 秒自己弹回来**
     （记的是服务端那条 `risk_id`，不是定时器）；等级掉回「低」再升上来，
     同一条会**重新**出现（那是新的一次）
 42. ★ **任何等级都不出声**。横幅亮起来的时候扬声器必须是安静的 ——
     「让机器替用户下结论」和「让机器替用户喊出来」是两件事，
     后者用户明确不要（`risk.py` 里也断言着）
 43. 全程画面上**只有头框 + 身份 + 基础信息 + 动作 + 表情 + 风险等级**：
     没有轨迹线、没有骨架、没有箭头。★ 框上那个「UNKNOWN #3」是**给人看的
     序号**（从 1 数起），不是身体轨迹的编号 —— 后者永不上屏（硬规格）

  ── 每个人那一层：头框上的动作 / 表情 / 风险（视觉增强 6b / B 段 / C 段）──
 44. 头框上多出三行，顺序是 **动作 → 表情 → 风险等级**。
     动作形如「举手」、表情形如「表情：中性」、风险形如「风险等级：中」
     （中=琥珀、高=洋红、低=**灰暗**）。
     ★ 「低」**也显示**（2026-09-14 C 段）：后端三档都发就是为了让「低」和
     「还没算出来」分得开 —— 后者**整行不出现**，前者有一行灰字。
     ★ 认出来的人、模糊的人（≈名字?）、陌生人**三种框上都得有这三行**。
     ★ ★ **哪一行取不到就整行不出现**（不写占位、不写「不可判」）——
       这是用户 2026-09-14 拍的规矩：「信息框那里若有数据采集不到就不显示
       对应信息」。所以站着不动时**动作那行多半就是没有的**，那是对的。
 45. 侧栏 Situation 底部有个勾选框「头框上跟一句线索」，默认**没勾** ——
     头框上只有等级。勾上之后同一行后面多一截，形如
     「风险等级：中 · 快速移动」；取消勾选那一截**立刻**消失（不用等刷新，
     也不用重启 agent），重开页面之后还是你上次选的那个
     （它写在 `data/vision.json`，**不是**浏览器里 —— 换台机器看也一样）
 46. ★ 两个开关**互不影响**：扳「念出回答（文字始终都有）」不会动到
     「头框上跟一句线索」，反过来也一样。勾一下 → F12 的 Network 里
     有一条 `POST /api/vision/clues`，body 是 `{"on":true}`
     ★ 而且**对话栏里不会多出一句「已打开」**：开关就在旁边亮着，
       那是回声不是说明（只有写失败时才会留一条错误）
 47. ★ **转过身去**（背对镜头）→ 框还在**头上**、名字/动作/风险**都还在**。
     这是 C 段（2026-09-14）验收的主题：「脸是入口不是载体」——
     靠脸**确认**身份，确认之后锁到身体轨迹上，此后转身不掉。
     ★ 对照组：一个**脸一直没露过**的人（侧后方站着）也该有框，
     框上写 UNKNOWN #N。
     ★ ★ **表情那一行这时应该消失**，这不是漏了：背对着就看不见脸，
       数据本来就采集不到（`emotion.can_judge()` 的「不是正脸」）。
       转回来它自己就回来了 —— 要看见的是**这一行跟着脸走**。
 48. ★ 同一帧里有几个人就该有几个框，**一个人走开只剩另一个人**时，
     走开那个的框**立刻**消失、留下的那个**框不动**（不换号、不跳位）

  ── 「画面中的人」列表（C 段续，2026-09-14）──
 49. 侧栏那一排按钮里点「画面中的人」→ 人物档案栏变成**一列卡片**，
     一人一张。★ 卡片的头和别的面板一样能点着收起来（点标题、或
     聚焦后回车/空格），收起来的状态**刷新之后还记得**
 50. ★ 卡片上写的是**此刻**：动作 / 表情 / 风险等级三行，顺序和头框一致
     （动作 → 表情 → 风险）。取不到的那一行**整行不出现**（同 44 的规矩）
     ★ 没认出来的人写「未登记」，模糊带写「未登记 ≈名字?」——
       **不许**把候选人的年龄国籍摆上去（还没认准）
 51. ★ 让一个人走出画面 → 他的卡片**不立刻消失**，变淡、标「已离开」、
     排到**后面**去，而且那三行**不再显示**（人不在，就没有"此刻"）。
     约 20 秒后那张卡片才真的没了
     ★ 画面里一个人都没有时，列表写的是「画面里没有人」；
       **拔网线/停掉 agent** 之后再打开，写的应该是
       「看不到画面（检测流断了）」—— 这两句不能混
 52. 列表里站着两三个人时，卡片的**先后顺序**和画面上从左到右的顺序
     一致（走动一下就能看出来）
 53. ★ 从卡片上点「打开档案」→ 进单人表单，头部多一个「← 返回」；
     点它回到列表。★ 从 SUBJECTS 里点名字进来的表单**没有**这个键
     （那条路上没有列表可回）

  ── 破坏性，放最后 ──
 35. 拔掉摄像头 → 页面显示 NO SIGNAL 占位图，不是白屏；
     插回 → 应**自动恢复**（camera.py 里有退避重连）
 36. /modules off vision → **摄像头指示灯灭**
 37. /modules off hearing → Windows 的麦克风指示灯**灭**
     （租约全都释放了）；LAST 那行保持不动，不再刷新

  ★ 本清单只到"看得见的行为"。转写准不准、唤醒词认不认得出、
    流水线延迟多少，都不是眼睛能判断的 —— 那三个问题的答案分别在
    scripts/diag_asr_quality.py / diag_wake_word.py / diag_pipeline_latency.py 里。
""")
    return result


if __name__ == "__main__":
    sys.exit(main())
