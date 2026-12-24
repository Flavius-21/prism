"""临时工具：改坏一处 → 跑测试 → 看它变红 → 还原。**不是常驻脚本**

用法（每次只做一处破坏）：
    venv/Scripts/python.exe scripts/_breakrun.py <标签>
    venv/Scripts/python.exe scripts/_breakrun.py --list
标签见下面 `BREAKS`。跑完自己还原，不留 .bak 文件。
"""
import shutil
import subprocess
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"

ENROLL = ROOT / "src" / "audio" / "enroll.py"
FACE_FLOW = ROOT / "src" / "vision" / "face_flow.py"
VISION = ROOT / "src" / "modules" / "vision.py"
TTLCACHE = ROOT / "src" / "ttlcache.py"
ENROLL_PAGE = ROOT / "src" / "web" / "enroll_page.py"
ENROLL_APP = ROOT / "src" / "web" / "enroll_app.py"
JOBS = ROOT / "src" / "web" / "jobs.py"
ENROLL_WINDOW = ROOT / "src" / "modules" / "enroll_window.py"
ENTRY = ROOT / "enroll.py"
CONSOLE = ROOT / "src" / "console.py"
PAGE = ROOT / "src" / "web" / "page.py"
PATHS = ROOT / "src" / "paths.py"
APP = ROOT / "src" / "web" / "app.py"
THEME = ROOT / "src" / "web" / "theme.py"
HEARING = ROOT / "src" / "modules" / "hearing.py"
SPEAKER = ROOT / "src" / "audio" / "speaker.py"
VOCAB = ROOT / "src" / "vision" / "vocab.py"
TRACKER = ROOT / "src" / "vision" / "tracker.py"
POSE = ROOT / "src" / "vision" / "pose.py"
BODIES = ROOT / "src" / "vision" / "bodies.py"
EMOTION = ROOT / "src" / "vision" / "emotion.py"
OBJECTS = ROOT / "src" / "vision" / "objects.py"
BEHAVIOR = ROOT / "src" / "vision" / "behavior.py"
RISK = ROOT / "src" / "vision" / "risk.py"
STORE = ROOT / "src" / "memory" / "store.py"
CONFIG = ROOT / "config" / "default.yaml"

#: 每一条 = (文件, 原串, 替换成, 说明, 用哪个测试脚本验)
BREAKS = {
    # ══ 音频预览 / 点选（scripts/test_enroll_from_audio.py）══
    "transcribe_all": (
        ENROLL,
        '            text, note = "", ""\n            if g["ok"]:',
        '            text, note = "", ""\n            if True:',
        "预览把**每一段**都送进 Whisper（不管选不选得动）",
        "test_enroll_from_audio.py",
    ),
    "per_segment_take": (
        ENROLL,
        '        fname = p.get("file")',
        '        fname = f"{p.get(\'file\')}#{len(seen)}"',
        "按**段**分遍（同一场录音的 3 段算成 3 遍 = 自证）",
        "test_enroll_from_audio.py",
    ),
    "delete_in_place": (
        ENROLL,
        '             "segments": [{k: v for k, v in s.items() if k != "vector"}\n'
        '                          for s in f.get("segments") or []]}',
        '             "segments": [(s.pop("vector", None), s)[1]\n'
        '                          for s in f.get("segments") or []]}',
        "preview_for_ui 就地 pop 掉 vector（缓存里的那份跟着没了）",
        "test_enroll_from_audio.py",
    ),
    "wrong_key_name": (
        ENROLL,
        '                "vector": g["vector"],',
        '                "embedding": g["vector"],',
        "预览行用 `embedding`、入库读 `vector`（两个名字岔开）",
        "test_enroll_from_audio.py",
    ),
    "silent_truncate": (
        ENROLL,
        '                    "n_segments": n_all, "truncated": truncated,',
        '                    "n_segments": len(rows), "truncated": False,',
        "截断了不说（报成「一共就这么多段」）",
        "test_enroll_from_audio.py",
    ),
    # ══ 现场拍脸（scripts/test_face_flow.py）══
    # ★ 这一条**不是**用 `np.mean` 写的 —— `face_flow.py` 根本没 import numpy。
    #   第一版写成 `np.mean(...)`，结果 face_flow 直接 NameError 崩了：
    #   第 9 节那条**静态**断言（「没有直接 np.mean」）报了红，而第 10 节
    #   那两条（真正验数值的）**根本没跑到**。红的是一条无关的断言。
    #   ⇒ 破坏用的写法必须和真代码一样能跑起来，否则验的是"能不能崩"。
    #   `sum(vecs)` 在方向上和 `np.mean` 等价（都没归一化），且三种 vecs 都吃。
    "face_no_normalize": (
        FACE_FLOW,
        '    return {"ok": True, "vector": mean_unit_vectors(vecs), "shots": len(vecs),',
        '    return {"ok": True, "vector": sum(vecs), "shots": len(vecs),',
        "合并后不归一化（等价于按范数加权 —— 两种写法都返回一个向量）",
        "test_face_flow.py",
    ),
    "face_first_not_biggest": (
        FACE_FLOW,
        '            main = max(faces, key=lambda f: f["bbox"][2] * f["bbox"][3])',
        '            main = faces[0]',
        "现场拍脸取第一张脸，不取最大的（合照里几乎必错）",
        "test_face_flow.py",
    ),
    "face_one_reason": (
        FACE_FLOW,
        '                "reason": ("摄像头一帧都没给 —— 它多半根本没打开"\n'
        '                           "（被别的程序占着、或者设备不对），"\n'
        '                           "而不是画面里没人" if not saw_frame else\n'
        '                           "没检测到人脸。请正对镜头、保证光线充足后重试")}',
        '                "reason": "没检测到人脸。请正对镜头、保证光线充足后重试"}',
        "把「摄像头没打开」和「画面里没人脸」合成同一句话",
        "test_face_flow.py",
    ),
    "face_inline_back": (
        VISION,
        '        got = capture_from_camera(camera, self.analyze, shots=shots, log=print)\n'
        '        if not got["ok"]:\n'
        '            return {"status": "error", "message": got["reason"]}\n'
        '\n'
        '        _, dim = store.set_face_embedding(\n'
        '            name, got["vector"], model=self._cfg["model"]\n'
        '        )\n'
        '\n'
        '        return {\n'
        '            "status": "ok",\n'
        '            "message": f"已录入 {name}（{got[\'shots\']} 张取平均，{dim} 维）",\n'
        '            "shots": got["shots"],\n'
        '        }',
        '        got = capture_from_camera(camera, self.analyze, shots=shots, log=print)\n'
        '        if not got["ok"]:\n'
        '            return {"status": "error", "message": got["reason"]}\n'
        '        avg = mean_unit_vectors([got["vector"]])\n'
        '        _, dim = store.set_face_embedding(name, avg, model=self._cfg["model"])\n'
        '        return {"status": "ok", "message": f"已录入 {name}", "shots": 1}',
        "在 `vision.py` 里又算了一遍均值（第二份合并规则）",
        "test_face_flow.py",
    ),
    # ══ TTL 暂存（scripts/test_ttlcache.py）══
    "ttl_no_delete": (
        TTLCACHE,
        '            if self._clock() - at > self._ttl:\n'
        '                self._items.pop(key, None)\n'
        '                return None\n'
        '            return value',
        '            if self._clock() - at > self._ttl:\n'
        '                return None\n'
        '            return value',
        "过期只判不删（返回 None，但那条永远留在内存里）",
        "test_ttlcache.py",
    ),
    "ttl_reject_new": (
        TTLCACHE,
        '            self._items[key] = (now, value)\n'
        '            if len(self._items) > self._max:\n'
        '                oldest = min(self._items, key=lambda k: self._items[k][0])\n'
        '                self._items.pop(oldest, None)\n'
        '        return value',
        '            if len(self._items) >= self._max and key not in self._items:\n'
        '                return value\n'
        '            self._items[key] = (now, value)\n'
        '        return value',
        "满了**拒绝新的**（用户会看到「我明明刚拖进来」）",
        "test_ttlcache.py",
    ),
    "ttl_wall_clock": (
        TTLCACHE,
        '        self._clock = clock or time.monotonic',
        '        self._clock = time.time',
        "偷看墙上时间，不用注入的钟（对时回拨会让刚存进去的就过期）",
        "test_ttlcache.py",
    ),
    # ══ 录入页面（scripts/test_enroll_page.py，node 跑真 JS）══
    # ★ 这一组和上面几组不同：上面改的是 Python，红的是 Python 断言；
    #   这几条改的是**页面里的 JS**，红的是 node 跑出来的断言。
    "plan_by_segment": (
        ENROLL_PAGE,
        '  for (const u of S.uploads){\n'
        '    if (!u.picked.size) continue;\n'
        '    files.push(u.file);\n'
        '    segs += u.picked.size;\n'
        '  }',
        '  for (const u of S.uploads){\n'
        '    for (let i = 0; i < u.picked.size; i++) files.push(u.file);\n'
        '    segs += u.picked.size;\n'
        '  }',
        "按**段**数遍数（一个文件里点 2 段会被算成 2 遍 = 自证）",
        "test_enroll_page.py",
    ),
    "face_box_pixels": (
        ENROLL_PAGE,
        '  const n = total ? (Number(v) / Number(total)) * 100 : 0;',
        '  const n = Number(v);',
        "人脸框直接用像素当百分比（框会跑到画面外）",
        "test_enroll_page.py",
    ),
    "roles_clobber": (
        ENROLL_PAGE,
        '  if (sig === _rolesDrawn) return;\n  _rolesDrawn = sig;\n',
        '',
        "每轮轮询都重建角色下拉框（把用户选的打回第一项）",
        "test_enroll_page.py",
    ),
    "poll_clobbers_form": (
        ENROLL_PAGE,
        '  renderSay(d.jobs);\n}',
        '  renderSay(d.jobs);\n  await loadProfile();\n}',
        "轮询顺手把服务端那一份铺进表单（用户打到一半的字被冲掉）",
        "test_enroll_page.py",
    ),
    "voice_one_not_low": (
        ENROLL_PAGE,
        '  } else if (p.voice_takes === 1){',
        '  } else if (false){',
        "只有 1 遍的声纹不标低置信度（会在档案上看不见）",
        "test_enroll_page.py",
    ),
    "retry_unwired": (
        ENROLL_PAGE,
        '  $("models").addEventListener("click", (e) => {\n'
        '    const b = e.target && e.target.closest ? e.target.closest(".mretry") : null;\n'
        '    if (b) warmup();\n'
        '  });\n\n',
        '',
        "「重试加载」按钮不接事件（点了没反应）",
        "test_enroll_page.py",
    ),
    # ══ 独立录入程序的服务端（scripts/test_enroll_web.py）══
    "public_shallow": (
        ENROLL_APP,
        '    if isinstance(result, dict):\n'
        '        return {k: _public(v) for k, v in result.items()\n'
        '                if k not in _HIDDEN_KEYS}\n'
        '    if isinstance(result, (list, tuple)):\n'
        '        return [_public(v) for v in result]\n'
        '    return result',
        '    return {k: v for k, v in (result or {}).items()\n'
        '            if k not in _HIDDEN_KEYS}',
        "`_public` 退回**只摘顶层**（深层 `takes[i].embedding` 原样出去 → "
        "点人脸每次 500）",
        "test_enroll_web.py",
    ),
    "read_body_buffered": (
        ENROLL_APP,
        '    chunks, total = [], 0\n'
        '    async for chunk in request.stream():\n'
        '        total += len(chunk)\n'
        '        if total > limit:',
        '    chunks, total = [], 0\n'
        '    if True:\n'
        '        chunks = [c async for c in request.stream()]\n'
        '        total = sum(len(c) for c in chunks)\n'
        '        if total > limit:',
        "先整个收完**再**量大小（超限的请求会先把内存吃掉才被拒）",
        "test_enroll_web.py",
    ),
    "upload_body_direct": (
        ENROLL_APP,
        '    from src.vision.face_flow import inspect_photo\n'
        '\n'
        '    try:\n'
        '        data = await _read_body(request)',
        '    from src.vision.face_flow import inspect_photo\n'
        '\n'
        '    try:\n'
        '        data = await request.body()',
        "照片端点改回 `await request.body()`（绕过那个唯一入口）",
        "test_enroll_web.py",
    ),
    "jobs_allow_second": (
        JOBS,
        '            cur = self._current\n'
        '            if cur and cur.get("state") == "running":',
        '            cur = self._current\n'
        '            if cur and cur.get("state") == "starting":',
        "状态名写错 → 同时能跑两件事（两条流水线抢同一个麦克风/模型）",
        "test_enroll_web.py",
    ),
    "jobs_swallow_error": (
        JOBS,
        '            with self._lock:\n'
        '                job["state"] = "error"\n'
        '                job["message"] = f"{type(e).__name__}: {e}"',
        '            with self._lock:\n'
        '                job["state"] = "error"',
        "后台作业的异常不写进 `message`（网页永远停在「正在…」，不报错）",
        "test_enroll_web.py",
    ),
    "profile_name_collides": (
        ENROLL_WINDOW,
        'PROFILE_DIR = DATA_DIR / "profile-editor"',
        'PROFILE_DIR = DATA_DIR / "profile-editor-browser-profile"',
        "录入程序的 profile 目录名与 `browser-profile` 互为子串"
        "（agent 启动时的 kill_leftovers 会杀掉录入窗口，两边都不报错）",
        "test_enroll_web.py",
    ),
    "person_upsert_first": (
        ENROLL_APP,
        '    try:\n'
        '        role = check_role(data.get("role"))\n'
        '    except ValueError as e:\n'
        '        return JSONResponse({"status": "error", "error": str(e)}, status_code=400)\n'
        '\n'
        '    store.upsert_person(name)',
        '    store.upsert_person(name)\n'
        '    try:\n'
        '        role = check_role(data.get("role"))\n'
        '    except ValueError as e:\n'
        '        return JSONResponse({"status": "error", "error": str(e)}, status_code=400)',
        "先 upsert 再校验角色（报错了，但名字已经进库了）",
        "test_enroll_web.py",
    ),
    "upload_name_no_dedupe": (
        ENROLL_APP,
        '    with _name_lock:\n'
        '        n = _name_counts.get(name, 0) + 1\n'
        '        _name_counts[name] = n\n'
        '    return name if n == 1 else f"{name}（第 {n} 次上传）"',
        '    with _name_lock:\n'
        '        _name_counts[name] = _name_counts.get(name, 0) + 1\n'
        '    return name',
        "上传的显示名不去重（同名第二次上传的两个文件被 `enroll_from_picked` "
        "**当成同一个文件** → 2 个文件只算 1 遍）",
        "test_enroll_web.py",
    ),
    # ★ 与上面 `per_segment_take` 是同一次破坏、同一个锚点，只是**验它的测试不一样**：
    #   那条验 `enroll_from_audio` 自己的分遍，这条验**独立程序的端点**有没有
    #   把「一个上传里点 3 段」当成 3 遍。两条断言在两个脚本里，都得有牙齿。
    "web_per_segment_take": (
        ENROLL,
        '        fname = p.get("file")',
        '        fname = f"{p.get(\'file\')}#{len(seen)}"',
        "按**段**分遍（同一个上传里点 3 段被算成 3 遍 = 自证）",
        "test_enroll_web.py",
    ),
    # ══ 独立录入程序的入口（scripts/test_enroll_entry.py）══
    "entry_no_single_instance": (
        ENTRY,
        '    if not port_in_use(BIND_HOST, port):\n        return False',
        '    if not port_in_use(BIND_HOST, port) or True:\n        return False',
        "单实例判据失效（第二次双击会另起一套模型、另占一份内存）",
        "test_enroll_entry.py",
    ),
    "entry_swallow_no_ui": (
        ENTRY,
        '        if a == "--no-ui":\n            ui = False\n        else:\n'
        '            rest.append(a)',
        '        if a == "--no-ui":\n            ui = False\n        rest.append(a)',
        "`--no-ui` 没摘掉（用户照着用法敲，得到的是「认不出的参数」）",
        "test_enroll_entry.py",
    ),
    "entry_window_recorded_on_failure": (
        ENTRY,
        '    print(("✅ " if ok else "⚠️  ") + msg)\n'
        '    if ok:\n'
        '        _window["w"] = window\n'
        '    return ok',
        '    print(("✅ " if ok else "⚠️  ") + msg)\n'
        '    _window["w"] = window\n'
        '    return ok',
        "窗口没起来也把它记进 _window（收尾时会去关一个不存在的东西）",
        "test_enroll_entry.py",
    ),
    "entry_agent_import": (
        ENTRY,
        'import os\nimport sys\nimport time',
        'import os\nimport sys\nimport time\n\nimport main  # 故意把 agent 拉进来',
        "入口把 agent 拉进录入程序的进程（两套模型、两个摄像头句柄）",
        "test_enroll_entry.py",
    ),
    "entry_stop_server_first": (
        ENTRY,
        '    window = _window["w"]\n'
        '    if window is not None:\n'
        '        try:\n'
        '            window.close()          # `_closing=True`，所以不会反过来触发回调',
        '    try:\n'
        '        enroll_app.shutdown()\n'
        '    except Exception:                                           # noqa: BLE001\n'
        '        traceback.print_exc()\n'
        '\n'
        '    window = _window["w"]\n'
        '    if window is not None:\n'
        '        try:\n'
        '            window.close()          # `_closing=True`，所以不会反过来触发回调',
        "先停服再关窗（窗口会有一瞬间连不上服务器）",
        "test_enroll_entry.py",
    ),
    # ★ 同一个锚点、**另一个测试脚本**：录入程序的 profile 目录名撞车，
    #   两个脚本都得报红 —— 一个管着 `check_profile_dir` 本身，
    #   一个管着入口那条「和 agent 同时开着不互杀」
    "entry_profile_collides": (
        ENROLL_WINDOW,
        'PROFILE_DIR = DATA_DIR / "profile-editor"',
        'PROFILE_DIR = DATA_DIR / "profile-editor-browser-profile"',
        "录入程序的 profile 目录名与 `browser-profile` 互为子串",
        "test_enroll_entry.py",
    ),
    "agent_pf_no_lowconf": (
        PAGE,
        '  else if (p.voice_takes === 1)\n'
        '    bits.push(`<span class="warn">声纹 1 遍 · 低置信度</span>`);\n',
        '',
        "agent 档案面板不报「1 遍 · 低置信度」（低置信度声纹在 agent 里看不见了）",
        "test_page_overlay.py",
    ),
    "agent_pf_by_consistency": (
        PAGE,
        '  else if (p.voice_takes === 1)',
        '  else if (p.voice_consistency == null)',
        "判据换成「一致性是 null」（旧库里 2 遍没测一致性的记录会被错标低置信度）",
        "test_page_overlay.py",
    ),
    # ★ 破坏点必须在 **page.py**，不能在 theme.py。
    #   页面是从 theme.py 拼出来的，所以改 theme.py 等于两边一起改 ——
    #   把 THEME_CSS 整个从页面里摘掉之后，仍然一个 `--变量:` 都不剩，
    #   那条断言照样绿（我第一版就写成了改 theme.py，那是个**假破坏**）。
    #   要让它红，只能让**它处**冒出一个变量声明：这正是"抽取没搬干净/
    #   新变量加错了地方"的真形状。
    "theme_stray_var": (
        PAGE,
        '  ::-webkit-scrollbar-track{background:transparent}\n</style>',
        '  ::-webkit-scrollbar-track{background:transparent}\n'
        '  :root{--stray:#ff0;}\n</style>',
        "页面里冒出 THEME_CSS 之外的变量声明（抽取漏下了东西，第 1 节应当报出来）",
        "test_theme.py",
    ),
    "entry_block_buffered": (
        ENTRY,
        '            _stream.reconfigure(encoding="utf-8", errors="replace",\n'
        '                                line_buffering=True)',
        '            _stream.reconfigure(encoding="utf-8", errors="replace")',
        "输出退回块缓冲（重定向到文件时启动那几行卡在缓冲区，崩溃后日志是空的）",
        "test_enroll_entry.py",
    ),
    "console_no_reference": (
        ENTRY,
        'from src.console import install_console_close_handler as install',
        'install = lambda cb: None        # 装了个寂寞',
        "关终端的收尾没接线（留下连不上服务器的孤儿 Edge 窗口）",
        "test_enroll_entry.py",
    ),
    # ══ 折叠栏 + 「念这一句」（2026-09-14）══
    "h2_selector_direct": (
        PAGE,
        '    <h2>Ask</h2>\n',
        '    <div class="ttl"><h2>Ask</h2></div>\n',
        "Ask 的 h2 又裹回一层（`.panel > h2` 匹配不到 → 标题掉回浏览器默认大粗白字）",
        "test_page_overlay.py",
    ),
    "scanline_over_boxes": (
        PAGE,
        '    content:""; position:absolute; inset:0; pointer-events:none; z-index:1;',
        '    content:""; position:absolute; inset:0; pointer-events:none; z-index:5;',
        "扫描线压回头部标签上面（名字/角色那几行字上盖着条纹）",
        "test_page_overlay.py",
    ),
    "foot_repeats_panels": (
        PAGE,
        '    <span>摄像头 ${cam.index ?? 0}</span>',
        '    <span>已登记 ${vis.registered ?? 0} 人</span>\n'
        '    <span>摄像头 ${cam.index ?? 0}</span>',
        "底栏又报「已登记 N 人」（和 Status 面板是两个不同的数，同一个词两个数）",
        "test_page_overlay.py",
    ),
    "say_always_visible": (
        ENROLL_PAGE,
        '  if (!S.say || !running){ box.hidden = true; return; }',
        '  if (!S.say){ box.hidden = true; return; }',
        "「念这一句」退回常驻（用户要求点了要录入才展示）",
        "test_enroll_page.py",
    ),
    "speech_joins_lines": (
        SPEAKER,
        '    text = "\\n\\n".join(out)',
        '    text = " ".join(out)',
        "段落边界退回压平（列表与段落连成一串 = 用户说的「僵硬」）",
        "test_speaker.py",
    ),
    "code_block_spoken": (
        SPEAKER,
        '        if in_code:\n            continue\n',
        '',
        "代码块的内容被念出来（`print(1)` 对听的人毫无意义）",
        "test_speaker.py",
    ),
    "piper_no_fallback": (
        SPEAKER,
        '        print(f"  ⚠️  Piper 合成失败（{why}），改用 SAPI")\n',
        '',
        "Piper 失败时不回落 SAPI（模型缺了它就哑了）",
        "test_speaker.py",
    ),
    "fold_not_persisted": (
        THEME,
        '  const now = foldSaved().filter(x => x !== id);\n'
        '  if (off) now.push(id);\n',
        '  const now = foldSaved().filter(x => x !== id);\n',
        "折叠状态不落盘（收起/展开只在当次生效，关掉窗口再打开全忘光）",
        "test_page_overlay.py",
    ),
    # ★ 这条破坏的形状是"接了两遍"，不是"手抄一份"—— 后者由下一条管。
    #   两者会红在不同的断言上：计数管"用了几份常量"，内容级判据管
    #   "常量之外还有没有一份手写的"。缺任何一条，另一种形状就漏过去了。
    "fold_css_copied": (
        PAGE,
        '    + FOLD_CSS\n',
        '    + FOLD_CSS\n    + FOLD_CSS\n',
        "折叠样式接了两遍（抽了但拼装点复制了一份）",
        "test_theme.py",
    ),
    # ★ 这条才是"漂移"的真形状：别处**手写**一份 foldSaved，格式与常量里那份
    #   不同（所以 count 仍然是 1、上面那条计数断言**全绿**），
    #   只有内容级探针抓得到。这正是本项目"同一份东西写两遍就会漂移"那条教训：
    #   两份并存时，改了一份另一份不动，而两边看起来都对。
    "fold_hand_copied": (
        ENROLL_PAGE,
        "  initFolds();   // 折叠栏：只认 HTML 上的 data-fold，与有没有数据无关",
        "  function foldSaved(){ return []; }   // 手抄的一份\n"
        "  initFolds();   // 折叠栏：只认 HTML 上的 data-fold，与有没有数据无关",
        "页面里手抄了一份折叠实现（计数仍是 1 次，只有内容级判据抓得到）",
        "test_theme.py",
    ),
    # ★ 破坏点必须是**去掉显式放置**，不是去给 body 加高度之类的症状补丁 ——
    #   这条断言钉的是"病因没了"，所以要还原成病因本身（行轨条数 vs 子元素个数）。
    "msg_shift_back": (
        ENROLL_PAGE,
        '    grid-template-rows:auto auto auto minmax(0,1fr) auto;\n'
        '    grid-template-areas:"head" "who" "msg" "main" "foot";\n',
        '    grid-template-rows:auto auto auto minmax(0,1fr) auto;\n',
        "退回靠行轨条数对齐（`#msg:empty` 一摘掉，main/footer 整体上提一格）",
        "test_enroll_page.py",
    ),
    "enroll_sentence_not_sent": (
        APP,
        '        "enroll_sentence": plan["sentence"],\n'
        '        "enroll_takes": plan["takes"],\n',
        '',
        "服务端不下发「念这一句」（页面接不到就整块隐藏，用户又不知道念什么）",
        "test_web.py",
    ),
    "enroll_sentence_not_sent_prog": (
        ENROLL_APP,
        '        "enroll_sentence": plan["sentence"],\n'
        '        "enroll_takes": plan["takes"],\n',
        '',
        "独立录入程序不下发「念这一句」（同上，两个页面各有一处）",
        "test_enroll_web.py",
    ),

    # ══ 接通回答（2026-09-14）══
    #
    # 这一组每一条都对应用户报的那个症状的一种形态：
    # 「我问它问题它也不会回答我，文字和语音回答都没有」。
    # 它们全是**静默**的 —— 改坏了 agent 照样跑，只是不回答。

    "dispatch_blocks_infer": (
        HEARING,
        '        try:\n'
        '            self._dispatch_q.put_nowait(cmd)\n'
        '        except queue.Full:',
        '        try:\n'
        '            from src.conversation import conversation\n'
        '            self._answer(cmd, conversation)\n'
        '        except queue.Full:',
        "把 `ask()` 挪回 `hearing-infer` 上（喊醒之后说的第二句会被丢掉 —— "
        "**这是本轮最贵的顺序错误**）",
        "test_hearing_module.py",
    ),
    "fuzzy_no_dispatch": (
        HEARING,
        '        mine = status in ("match", "fuzzy")',
        '        mine = status in ("match",)',
        "模糊带不算本人（**用户报的第一件事就复活了**：判成 fuzzy → 不回答）",
        "test_hearing_module.py",
    ),
    "no_echo_guard": (
        HEARING,
        '        if not suppressed and not echo and self._cfg["dispatch_to_agent"]:',
        '        if not suppressed and self._cfg["dispatch_to_agent"]:',
        "回音闸门被摘掉（唤醒词是「你好」之后，它听见自己的回答会自激）",
        "test_hearing_module.py",
    ),
    "reply_not_pushed": (
        HEARING,
        '            "last_reply": self._latest_reply(),',
        '            "last_reply": None,',
        "回答不往 `/api/state` 下发（终端里看得见、网页上永远看不见）",
        "test_web.py",
    ),
    "reply_repolluted": (
        PAGE,
        '  if (r.at === LAST_REPLY_AT) return;\n',
        '  if (false) return;\n',
        "`renderReply` 去掉「这一轮画过没有」的判据 → 每 2 秒把同一句回答"
        "往 Ask 里追加一次（刷屏）",
        "test_page_overlay.py",
    ),
    # ★ 与 `reply_repolluted` 是两件事：那条管"同一句会不会画两遍"，
    #   这条管"该画的那一句会不会被吞掉"。红在不同的断言上。
    "reply_first_frame_swallow": (
        PAGE,
        '  if (LAST_REPLY_AT === null && r.at < PAGE_T0){ LAST_REPLY_AT = r.at; return; }\n',
        '  if (LAST_REPLY_AT === null){ LAST_REPLY_AT = r.at; return; }\n',
        "首帧又变回无条件只记账 → 页面刚打开时问的第一句只有声音、文字栏空着",
        "test_page_overlay.py",
    ),
    "speaker_c_drive": (
        SPEAKER,
        '    from src.paths import TMP_DIR\n\n    if break_ms is None:',
        '    from pathlib import Path as _P\n'
        '    TMP_DIR = _P("C:/Users/Public/pma_tmp")\n\n    if break_ms is None:',
        "合成产物的临时目录改成 C 盘字面量（这条约束是硬的：C 盘只剩约 12GB）",
        "test_speaker.py",
    ),
    "echo_window_after_play": (
        SPEAKER,
        '            with self._lock:\n'
        '                self._speaking_until = (time.monotonic() + seconds\n'
        '                                        + ECHO_TAIL_SECONDS)\n'
        '            # SND_ASYNC：立刻返回，声音在后台播；不需要这个进程守着。\n'
        '            winsound.PlaySound(str(path),\n'
        '                               winsound.SND_FILENAME | winsound.SND_ASYNC)',
        '            # SND_ASYNC：立刻返回，声音在后台播；不需要这个进程守着。\n'
        '            winsound.PlaySound(str(path),\n'
        '                               winsound.SND_FILENAME | winsound.SND_ASYNC)\n'
        '            with self._lock:\n'
        '                self._speaking_until = (time.monotonic() + seconds\n'
        '                                        + ECHO_TAIL_SECONDS)',
        "回声窗口挪到 PlaySound **之后**才设（注释写着「在开播之前」，"
        "代码得跟上）",
        "test_speaker.py",
    ),

    # ══ 识物词表（2026-09-14 视觉增强 Phase 0，scripts/test_vocab.py）══
    "vocab_en_returns_zh": (
        VOCAB,
        '    return [e["en"] for e in VOCAB]',
        '    return [e["zh"] for e in VOCAB]',
        "词表出口改喂中文 —— CLIP 的 tokenizer 是英文 BPE，"
        "喂中文**不报错**，只是从此什么都检不准",
        "test_vocab.py",
    ),
    "vocab_unknown_upgrades_risk": (
        VOCAB,
        '    return GROUP_BY_EN.get(en_name, "object")',
        '    return GROUP_BY_EN.get(en_name, "weapon")',
        "查不到的类别回落到 weapon（= 不认识的东西一律当成武器升级风险）",
        "test_vocab.py",
    ),
    "track_no_centroid": (
        TRACKER,
        "        self._match_iou(active, boxes, matched, taken)\n"
        "        self._match_centroid(active, centers, t, matched, taken)",
        "        self._match_iou(active, boxes, matched, taken)",
        "砍掉质心兜底层 —— 只剩 IoU，人一快走（帧间位移超过一个身位）"
        "IoU 就归零，每帧都当新 track，轨迹断成一片",
        "test_tracker.py",
    ),
    "track_no_predict": (
        TRACKER,
        '        if len(hist) < 2:\n'
        '            return hist[-1][1], hist[-1][2]',
        '        return hist[-1][1], hist[-1][2]',
        "质心匹配不外推（拿上一个点当预测位置）—— 两人对穿时"
        "「对方的预测就近在我旁边」成立，贪心先吃掉错的，两 id 对调",
        "test_tracker.py",
    ),
    "track_reap_late": (
        TRACKER,
        'if self._tracks[tid]["missed"] >= self.max_missed:',
        'if self._tracks[tid]["missed"] >= self.max_missed + 100:',
        "delete 判据放宽 100 帧 —— 人不在了 track 也不删，"
        "下次有框飘过就接到死人身上（id 复用 + age 从很久以前算起）",
        "test_tracker.py",
    ),
    "track_reset_keeps_id": (
        TRACKER,
        "        self._tracks.clear()\n        self._next_id = 1",
        "        self._tracks.clear()",
        "reset() 不清 id 计数器 —— 模块重启后 id 接着往上加，"
        "「重启即干净」不成立",
        "test_tracker.py",
    ),
    "track_second_speed_unit": (
        TRACKER,
        '            "speed": None if speed is None else round(speed, 1),',
        '            "speed": None if speed is None else round(speed, 1),\n'
        '            "velocity_mps": None if speed is None else round(speed / 100.0, 2),',
        "快照里多出一个 m/s 的速度 —— 单目算不出 m/s，"
        "这个字段一旦存在，下游迟早会有人拿它当真实速度用",
        "test_tracker.py",
    ),

    "track_contained_as_iou": (
        TRACKER,
        "    smaller = min(aw * ah, bw * bh)\n"
        "    return (iw * ih) / smaller if smaller > 0 else 0.0",
        "    union = aw * ah + bw * bh - iw * ih\n"
        "    return (iw * ih) / union if union > 0 else 0.0",
        "contained() 把分母换成并集 = 退回 IoU —— 这正是它当初该被写成的样子之前"
        "那一版。又高又窄的幽灵框套在真人框里，IoU 只有 0.28，**躲得过 0.60 那道"
        "判据**（模型自己的 NMS 也躲得过，同一个原因），姿态去重静默失效，"
        "风险重新开始说「画面里不止一个人」，**而画面上一个多余的框都没有** —— "
        "上屏画的是人脸框，幽灵框没有脸，从屏幕上永远看不出来",
        "test_tracker.py",
    ),

    # ══ 姿态（2026-09-14 视觉增强 Phase 2a，scripts/test_pose.py）══
    "pose_heavy_top_import": (
        POSE,
        "from math import atan2, degrees, hypot",
        "from math import atan2, degrees, hypot\nfrom ultralytics import YOLO",
        "把 ultralytics 挪到模块顶层 —— 它拖 torch，一 import 就要几秒，"
        "而这个项目已经栽过一次「顶层 import 重库把别的工具拖垮」"
        "（sensor_tools 顶层 import cv2，音频工具全注册不上）",
        "test_pose.py",
    ),
    "pose_back_is_side": (
        POSE,
        '    if all(p is None for p in face):\n        return "back"',
        '    if all(p is None for p in face):\n        return "side"',
        "「背对」降级成「侧脸」—— 这是换掉 insightface 那 5 个脸上关键点的"
        "**唯一理由**（那 5 个点一转身全丢），降级之后风险引擎再也分不出"
        "「面对你说话」和「背对你翻抽屉」",
        "test_pose.py",
    ),
    "pose_lying_after_bent": (
        POSE,
        "    if bbox is not None and len(bbox) >= 4:\n"
        "        w, h = float(bbox[2]), float(bbox[3])\n"
        "        if h > 0 and w > h * LYING_RATIO:\n"
        '            return "lying"\n'
        "    ta = torso_angle(kps, conf_min)\n"
        "    ka = knee_angle(kps, conf_min)\n"
        "    if ta is None and ka is None:\n"
        "        return None\n"
        "    if ta is not None and ta >= BENT_DEG:\n"
        '        return "bent"',
        "    ta = torso_angle(kps, conf_min)\n"
        "    ka = knee_angle(kps, conf_min)\n"
        "    if ta is None and ka is None:\n"
        "        return None\n"
        "    if ta is not None and ta >= BENT_DEG:\n"
        '        return "bent"\n'
        "    if bbox is not None and len(bbox) >= 4:\n"
        "        w, h = float(bbox[2]), float(bbox[3])\n"
        "        if h > 0 and w > h * LYING_RATIO:\n"
        '            return "lying"',
        "把「躺」挪到「弯腰」后面判 —— 躺下时躯干角本来就会变大，"
        "于是躺在地上的人被报成弯腰。判据顺序错了，两条都还在",
        "test_pose.py",
    ),
    "pose_knee_first_side": (
        POSE,
        "        if ang is not None and (best is None or ang < best):",
        "        if ang is not None and best is None:",
        "knee_angle 取先算出来的那条腿，而不是更弯的那条 —— "
        "一条腿伸直一条腿弯（下蹲、抬腿、单膝跪）时角度按直腿算，"
        "下蹲整个判不出来",
        "test_pose.py",
    ),
    "pose_head_down_pixels": (
        POSE,
        "    return (smid[1] - n[1]) / sw <= BOW_RATIO",
        "    return (smid[1] - n[1]) <= 25.0",
        "低头的判据从「除以肩宽」改成像素 —— 阈值是照着一副中等景别的"
        "骨架挑的，人走近两倍这个判据就整段失效（同一个姿势在远处算低头、"
        "近处算直立），而它看起来只是个常数",
        "test_pose.py",
    ),
    "pose_detect_skips_analyze": (
        POSE,
        '            item.update(analyze(d["keypoints"], bbox=d["bbox"], frame_w=w))',
        '            item.update({"facing": None, "posture": None})',
        "detect() 不再调 analyze —— 判据全成了 None，而**检测框照旧吐出来**，"
        "所以画面上一切正常、只有行为分析恒等于「什么都没看出来」",
        "test_pose.py",
    ),
    "pose_no_dedupe": (
        POSE,
        "        return dedupe(out)",
        "        return out",
        "detect_raw() 出口不再去重 —— 姿态模型多吐的那个框原样进结果，「身位」"
        "从 1 变 2，风险跟着说「不止一个人」。把去重放在出口而不是让调用方各自调，"
        "正是因为下游还有两处会被同一个幽灵框毒到：`_assault_pair()` 是**全两两"
        "配对**（assault 权重 0.50，全表最重），`body_for_face()` 取面积最小的"
        "包含框（幽灵框比真人框小，能把**真人的脸抢过去**绑定，按人的风险归因"
        "会挂到另一条轨迹上）",
        "test_pose.py",
    ),
    "pose_dedupe_resorts": (
        POSE,
        "    return [bodies[i] for i in sorted(kept)]",
        "    return [bodies[i] for i in kept]",
        "dedupe() 按分数重排（照抄 `objects.dedupe()` 的返回）—— 「只丢不换序」"
        "这条契约作废。**它不报错、不崩、数字看起来都对**，只是下游全靠位置对齐"
        "的地方（`vision.py` 的 `zip(bs, poses)`、`body_for_face()` 返回的下标、"
        "`tracks[i]`）从此挂到隔壁那个框上 —— 判据全落到了别人身上。"
        "当初改的时候真踩了这一脚，是 test_pose 那条顺序断言抓出来的",
        "test_pose.py",
    ),
    "pose_head_box_no_back": (
        POSE,
        "    else:\n"
        "        smid = _mid(ls, rs)\n"
        "        cx, cy = smid[0], smid[1] - sw * HEAD_TOP_RATIO + bh / 2.0",
        "    else:\n"
        "        return None",
        "head_box() 去掉「没有头关键点就退到肩」那一级 —— 于是**背对时没有框**。"
        "而这正是用户提的那条需求本身（「转过身去之后依然要能追踪识别他」）："
        "`facing()` 判 back 的判据就是脸上五个点全取不到，所以背对的人**必然**"
        "走这一级。去掉之后纯函数那一半全绿，只是人一转身框就没了",
        "test_pose.py",
    ),
    "pose_head_not_in_analyze": (
        POSE,
        '        "head": head_box(kps, frame_w=frame_w, conf_min=conf_min),',
        '        # (head 不挂了)',
        "analyze() 不挂 head —— `detect()` 是上屏那条路唯一的几何出口，"
        "`head_box()` 于是永远没人调。**所有纯函数断言照样全绿**（函数本身没坏），"
        "而生产路径上头框一个都没有：正是「纯函数全绿、线上没框」那一类",
        "test_pose.py",
    ),

    # ══ 身体轨迹 + 脸↔身绑定（2026-09-14 视觉增强 Phase 2b，scripts/test_bodies.py）══
    "body_release_early": (
        BODIES,
        "        for tid in [t for t in self._bindings if t not in alive]:",
        "        for tid in [t for t in self._bindings]:",
        "释放绑定改成「这一帧就释放」（把 `t not in alive` 那个条件删了）—— "
        "身份只活到人脸消失的那一刻，用户要的「哪怕后续背过去了」当场作废。"
        "看起来只是少写一个条件，实际是把「只有 track 真被算死才释放」这条硬规格作废了",
        "test_bodies.py",
    ),
    "body_rebind_on_conflict": (
        BODIES,
        "            if bound is not None:\n"
        "                if bound != pid:\n"
        "                    self._conflicts += 1       # 2. 冲突：记下，不改\n"
        "                continue",
        "            if bound is not None and bound != pid:\n"
        "                    self._conflicts += 1       # 2. 冲突：记下，不改",
        "已绑定的轨迹上出现别人的脸时照样往下走 —— 那条轨迹三帧后**改绑成新身份**，"
        "也就是把 A 的身份挪给了 B。冲突计数照旧在涨，"
        "所以只有「身份仍然是 A」那条断言抓得到",
        "test_bodies.py",
    ),
    "body_no_ambiguity": (
        BODIES,
        "            if len(real) > 1:\n"
        "                continue                       # 1. 歧义\n",
        "",
        "同一帧一个身体框里两张不同身份的脸时不判歧义，随便挑一个往下数 —— "
        "两个人前后重叠时身份按集合迭代顺序落定，谁也不知道会绑到谁",
        "test_bodies.py",
    ),
    "body_bind_first_frame": (
        BODIES,
        "            if n >= self.confirm_frames:",
        "            if n >= 1:",
        "多帧确认改成一帧就绑 —— 某一帧的错认从此**粘死在身体上**，"
        "而绑上之后又不许改，错了再也回不来",
        "test_bodies.py",
    ),
    "body_match_largest": (
        BODIES,
        "        if best is None or area < best[0]:",
        "        if best is None or area > best[0]:",
        "一张脸落在多个身体框里时取**面积最大**的那个 —— 两个人前后重叠时，"
        "后面那个人的脸会被绑到前面那个人身上（重叠时小框才是离镜头近的那个）。"
        "★ Phase 6b 起这个函数**发布路径也在用**，所以错的不只是身份，"
        "头框上的风险等级会一起挂到旁边那个人头上",
        "test_bodies.py",
    ),
    "body_face_needs_id": (
        BODIES,
        '                "face": any(h[0] == tid for h in hits),',
        '                "face": any(h[0] == tid and face_pids[h[1]] for h in hits),',
        "「有脸」被改成「认得出的脸才算脸」—— 画面里站着个陌生人时 face 恒为 False，"
        "**「有脸但没认出来」这条陌生人判据再也传不到风险引擎**，而屏幕上一切正常",
        "test_bodies.py",
    ),
    # ══ 表情（2026-09-14 视觉增强 Phase 3，scripts/test_emotion.py）══
    "emotion_divides_255": (
        EMOTION,
        "    return g.astype(np.float32).reshape(1, 1, size[1], size[0])",
        "    return (g.astype(np.float32) / 255.0).reshape(1, 1, size[1], size[0])",
        "预处理顺手除个 255 —— 这是**照着常识写、实测证明是错的**那一步："
        "缩放之后均匀灰 / 噪声 / 渐变三种完全不同的输入塌成几乎同一个向量，"
        "网络对输入内容失明，而它不报任何错，只是所有脸都判成同一个表情",
        "test_emotion.py",
    ),
    "emotion_ratio_is_pixels": (
        EMOTION,
        "    if frame_w and w < float(frame_w) * min_ratio:",
        "    if frame_w and w < 60.0:",
        "「脸太小」的判据从**占画面宽的比例**改成**固定像素** —— 同一张脸在 720p 下"
        "判得了、切到低分辨率就整段失效（判不了与判得了跟着分辨率翻转），"
        "而它看起来只是个常数",
        "test_emotion.py",
    ),
    "emotion_margin_zero": (
        EMOTION,
        "FACE_MARGIN = 0.10",
        "FACE_MARGIN = 0.0",
        "裁脸不外扩 —— insightface 的框紧贴皮肤边缘，下巴和额头全被切掉，"
        "喂给网络的是一张缺了嘴和额头的脸。不报错，只是判得越来越没根据",
        "test_emotion.py",
    ),
    "emotion_confidence_always": (
        EMOTION,
        '        "confident": float(probs[i]) >= min_top,',
        '        "confident": True,',
        "`confident` 恒为真 —— 一张脸真处在两三种表情之间时分布是平的，"
        "那时候界面会给一个斩钉截铁的标签，而**调用方正是靠这个标志决定要不要"
        "把那个词说出来**",
        "test_emotion.py",
    ),
    "emotion_side_allowed": (
        EMOTION,
        '    if facing in ("side", "back"):',
        '    if facing == "back":',
        "侧脸放行 —— 侧脸裁出来的那块有半张是耳朵和头发，64×64 里剩下的信息"
        "根本不足以判表情，于是**它照常吐一个标签，只是那个标签是噪声**",
        "test_emotion.py",
    ),
    "emotion_heavy_top_import": (
        EMOTION,
        "from math import exp",
        "from math import exp\nimport numpy as np",
        "numpy 提到模块顶层 —— 纯函数层被重库绑住之后，"
        "`can_judge` / `softmax` 就没法再被零依赖地手造输入驱动测试，"
        "**判决逻辑只能藏在模型那条路上验**（与 pose.py 是同一道门）",
        "test_emotion.py",
    ),
    # ══ 识物（2026-09-14 视觉增强 Phase 4，scripts/test_objects.py）══
    "objects_skips_name_check": (
        OBJECTS,
        "            self._check_names(m)",
        "            pass",
        "加载后不复验词表 —— 改了 vocab.py 却忘了重跑烘焙脚本时，"
        "**框上的名字全是错的而画面上看起来完全正常**：一把刀被标成「背包」，"
        "风险引擎读到的 group 跟着一起错",
        "test_objects.py",
    ),
    "objects_heavy_top_import": (
        OBJECTS,
        "from src.vision import vocab",
        "from src.vision import vocab\nimport numpy as np",
        "numpy 提到模块顶层 —— 纯函数层被重库绑住之后，`dedupe` / `clean` 就没法"
        "再被零依赖地手造输入驱动测试（与 pose.py / emotion.py 是同一道门）",
        "test_objects.py",
    ),
    "objects_no_dedupe": (
        OBJECTS,
        "    kept = dedupe(kept, iou_min=dedupe_iou)",
        "    pass",
        "去掉近义词去重 —— 词表里 `knife`/`kitchen knife`、`bottle`/`wine bottle` "
        "这些近义词对会在**同一件实物**上同时点亮，面板把一把刀显示成三件东西，"
        "而风险引擎正是读这个列表的（数量虚高）",
        "test_objects.py",
    ),
    "objects_keeps_person": (
        OBJECTS,
        'SKIP_GROUPS = ("person",)',
        "SKIP_GROUPS = ()",
        "让人进结果 —— 身体框那条线（人脸/姿态）已经在管人了，"
        "两处各报一次的人数从此**对不上**，而界面上两个数字看起来都正常",
        "test_objects.py",
    ),
    "objects_writes_event": (
        OBJECTS,
        "    kept = dedupe(kept, iou_min=dedupe_iou)",
        "    from src.memory import store\n    kept = dedupe(kept, iou_min=dedupe_iou)",
        "识物开始写事件 —— 用户拍板的是「**物品不写事件**，只在面板显示 + 工具查询」。"
        "一把放在桌上的刀每帧记一条，记忆库几小时就被淹掉",
        "test_objects.py",
    ),
    # ══ 行为分析 + 风险（2026-09-14 视觉增强 Phase 5，
    #    scripts/test_behavior.py / test_risk.py）══
    "behavior_lying_as_bent": (
        BEHAVIOR,
        'BENT_POSTURES = {"bent": "弯腰", "crouch": "下蹲"}',
        'BENT_POSTURES = {"bent": "弯腰", "crouch": "下蹲", "lying": "躺"}',
        "把「躺」挂到「弯腰」名下 —— 一个人躺在地上，界面上写的是"
        "「有人弯腰或下蹲」。**界面在说假话**，而这正是这张表故意留缺口的原因",
        "test_behavior.py",
    ),
    "behavior_speed_px": (
        BEHAVIOR,
        "    return float(s) / h",
        "    return float(s)",
        "速度退回 px/s（不除身位）—— 同一个 240px/s，远处的人身上是「快步走过」、"
        "近处的人身上是「冲过来」，而屏幕上只写着一句「有人快速移动」。"
        "单目测不出真实速度，这个量必须按身高归一化",
        "test_behavior.py",
    ),
    "behavior_stranger_ignores_face": (
        BEHAVIOR,
        '    if any(b.get("face") and not b.get("person_id") for b in bodies):',
        '    if any(not b.get("person_id") for b in bodies):',
        "陌生人判据去掉「有脸」那一半 —— 于是一个**已经登记的人转过身去**"
        "（身份还在身体上，这是硬规格；但那张脸上没脸可认）会被报成陌生人，"
        "他每回一次头，风险等级就跟着跳一次",
        "test_behavior.py",
    ),
    "behavior_sound_window_copy": (
        BEHAVIOR,
        "SOUND_WINDOW = risk.WINDOW_SECONDS",
        "SOUND_WINDOW = 60.0",
        "响声窗口抄了另一个数（60 秒）—— 「最近 8 秒里有尖叫 + 陌生人」就变成"
        "「一分钟内出现过」，窗口一过等级该掉下来的时候它不掉",
        "test_behavior.py",
    ),
    "store_drops_risk_type": (
        STORE,
        '    "risk_elevated": "行为分析判定的风险等级升高，等级与线索见 extra",\n',
        "",
        "把 risk_elevated 从事件词表里删掉 —— `log_event` 对词表外的分类是"
        "**raise ValueError**（docstring 说的「返回 None」是假的），于是"
        "判出高风险的**那一刻**才炸，而且记忆里永远没有那条等级",
        "test_behavior.py",
    ),
    "risk_single_source_high": (
        RISK,
        "    if score >= high and n >= min_sources:",
        "    if score >= high:",
        "「高」不再要求两个独立来源 —— 一把放在桌上的菜刀（0.55）加上深夜"
        "（0.15）就能单独判「高」，用户拍板那句「单条线索不得单独触发高」"
        "从此只活在注释里",
        "test_risk.py",
    ),
    "vision_risk_no_throttle": (
        VISION,
        "        if not self._behavior.due(now):\n            return",
        "        if False:\n            return",
        "姿态 + 识物每一帧都跑（70ms/帧）—— 常驻循环从 5fps 掉到十几毫秒一帧的"
        "推理，人脸那条线跟着一起慢，而屏幕上看起来只是「框跟得有点钝」",
        "test_behavior.py",
    ),
    "vision_risk_never_writes": (
        VISION,
        "            self._last_risk_id = self._write_risk(result)",
        "            self._last_risk_id = None",
        "判到该写却不写 —— 风险等级只活在内存里，界面上红一下，记忆里查不到。"
        "「谁在什么时候进过门、当时判了几级」这件事从此没有答案",
        "test_behavior.py",
    ),
    "vision_risk_id_never_cleared": (
        VISION,
        '        elif result["level"] != "high":\n            self._last_risk_id = None',
        '        elif result["level"] != "high":\n            pass',
        "等级掉回低之后**不清**那个 id —— 上一场那条高风险的「已读」跟着进"
        "下一场：下一轮同样判到高，横幅不弹，因为系统以为用户已经看过**另一件"
        "事**了。（人走光那条复位路还在，所以只有一直有人在的画面才暴露）",
        "test_behavior.py",
    ),
    "vision_risk_state_drops_id": (
        VISION,
        '        r["risk_id"] = self._last_risk_id',
        '        r["risk_id"] = None',
        "存了却不发 —— 前半条链全对，最后一寸断了：前端拿到的永远是 None，"
        "只好退回按「等级 + 线索集」记已读，于是两条线索集相同的风险会共用"
        "一个 key，点掉一条等于点掉两条",
        "test_behavior.py",
    ),
    # ══ 态势面板 / 风险横幅（scripts/test_web.py · test_page_overlay.py）══
    "page_riskbar_hidden_rule": (
        PAGE,
        "  #riskbar[hidden]{display:none}\n",
        "",
        "**CSS 优先级的坑**：`#riskbar` 用 flex 布局，而 flex 盖过浏览器给 "
        "`[hidden]` 的 display:none。少了这条覆盖规矩，`bar.hidden = true` "
        "在代码上完全正确、跑起来**什么也不做** —— 横幅永远挂在画面上，"
        "而 DOM 桩里 `hidden === true` 一量就对，node 那侧全绿",
        "test_web.py",
    ),
    "page_risk_not_in_renderstate": (
        PAGE,
        "  renderRisk(vis.risk, vis.running);\n",
        "",
        "后端算了、SSE 也发了，但整页状态刷新时**不画** —— 面板只在 SSE 那条"
        "路上更新，2 秒一次的轮询一到就把态势擦掉。接线断了一处，"
        "看起来「大部分时候是对的」",
        "test_web.py",
    ),
    "app_risk_every_frame": (
        APP,
        "            if sig != risk_sig:",
        "            if True:",
        "SSE **每帧都带**一整份风险（10Hz 搬一份 250ms 才算一次的东西）。"
        "横幅照样会亮，所以肉眼看不出来 —— 但前端从此分不出「没带 = 和上次"
        "一样」和「没带 = 没有风险」，那两句话一旦混掉，横幅就会在两次评估"
        "之间闪",
        "test_web.py",
    ),
    "page_risk_key_by_level": (
        PAGE,
        '  if (r && r.risk_id) return "id:" + r.risk_id;',
        '  if (false) return "id:" + r.risk_id;',
        "「已读」退回**只按等级 + 线索集**记 —— 两条线索集相同的高风险共用"
        "一个 key，用户点掉第一条，真正要紧的第二条再也不出现。"
        "（服务端那条 id 一路都发着，只是前端不用了）",
        "test_page_overlay.py",
    ),
    "app_risk_sig_has_score": (
        APP,
        "    return (r.get(\"level\"), r.get(\"risk_id\"),",
        "    return (r.get(\"level\"), r.get(\"risk_id\"), r.get(\"score\"),",
        "签名里塞进 `score`（加权总分）—— 用户在界面上**根本看不见**这个数"
        "（面板刻意只摆线索不摆数字），而它每个 tick 都在动，于是去重等于没去，"
        "白白把 SSE 变成每帧一份风险",
        "test_web.py",
    ),

    # ══ 归到人（Phase 6b）══
    "near_no_cap": (
        BEHAVIOR,
        "        if d > near_ratio:\n            continue",
        "        if d > near_ratio * 1e6:\n            continue",
        "去掉「多大算身边」的半径上限 —— 画面里只有一个人时，屋子另一头桌上的"
        "一把刀会被归到**他**头上。界面上就成了一句假话，而且看起来完全正常"
        "（数字都在合理范围里，只是不属于他）",
        "test_behavior.py",
    ),
    "assault_shared_clue": (
        BEHAVIOR,
        '            add(bodies[k].get("track_id"), dict(pair[2]))',
        '            add(bodies[k].get("track_id"), pair[2])',
        "assault 那条线索两个人**共用同一个 dict** —— 谁原地改一下，改的是"
        "两个人的线索，而且看不出是谁改的",
        "test_behavior.py",
    ),
    "stranger_needs_face": (
        BEHAVIOR,
        '        if b.get("face") and not b.get("person_id"):',
        '        if not b.get("person_id"):',
        "陌生人判据退化成「没有身份」而不是「有脸但没认出来」—— 转过身去的"
        "已登记者当场变成陌生人（Phase 2 就是因为这个才把身份挪到身体上的）",
        "test_behavior.py",
    ),
    "person_window_kept": (
        RISK,
        "        for tid in [t for t in self._clues if t not in ids]:\n            del self._clues[tid]",
        "        for tid in []:\n            del self._clues[tid]",
        "人走出画面后**不丢**他的窗口 —— 那条 track_id 被下一个人复用时，"
        "新来的人会继承上一个人的历史，头框上挂的是**别人**的等级",
        "test_risk.py",
    ),
    "risk_payload_only_mid_high": (
        VISION,
        "        ev = p.get(\"evidence\") or []",
        "        if p.get(\"level\") not in (\"mid\", \"high\"):\n"
        "            return None\n"
        "        ev = p.get(\"evidence\") or []",
        "把 Phase 6b 那条「只发 mid / high」装回 `_risk_payload` 里 —— "
        "用户 2026-09-14 人工验收拍板翻掉的正是它：低不上屏 = "
        "**每个人的框上永远是空的**，而这正是他当时提的那条需求。"
        "★ 这条破坏**只能**由静态断言抓住：接上前端之后，退回旧规矩的界面上"
        "只是「安静站着的人没有那一行」，看不出是漏了",
        "test_behavior.py",
    ),
    # ══ Phase 6b-2：头框上那一行 + 线索开关 ══
    "face_risk_only_known": (
        PAGE,
        "    tag.innerHTML = head + actLine(p.act) + emoLine(p.emo) + riskLine(p.risk);",
        '    tag.innerHTML = head + (p.name ? actLine(p.act) + emoLine(p.emo) + riskLine(p.risk) : "");',
        "动作 / 表情 / 风险那三行只拼给**认得出来**的人 —— 陌生人框上就没有了。"
        "屏幕上只是少了**几行字**，看不出是漏了（这条就是要挡住"
        "「把它们拼进分支里」那个改法）",
        "test_page_overlay.py",
    ),
    # ══ C 段：框跟着身体轨迹（2026-09-14）══
    "face_risk_skips_low": (
        PAGE,
        '  if (!r) return "";\n  let s = "风险等级："',
        '  if (!r || r.level === "low") return "";\n  let s = "风险等级："',
        "前端把「低」吞掉 —— 退回 B 段之前那个形态：屏幕上「低」和「还没算"
        "出来」长得一模一样（**都是没有这一行**），于是每个人的框上永远是空的。"
        "★ 这正是用户 2026-09-14 人工验收当场看到的那件事",
        "test_page_overlay.py",
    ),
    "page_head_null_invents": (
        PAGE,
        "    if (!p.head || p.body_id == null) return;",
        "    if (p.body_id == null) return;\n    if (!p.head) p.head = [0, 0, 0, 0];",
        "没有头框时**编一个位置出来**（框会缩成左上角一个点）。姿态那三级"
        "瀑布连肩都取不到时给的是 None，那时画在哪儿都是错的 —— "
        "而不画只是少一个框，画错是**把框安到别人脸上**",
        "test_page_overlay.py",
    ),
    "publish_key_renamed": (
        VISION,
        '                "head": ([round(v / s, 4) for v, s in zip(box, (w, h, w, h))]',
        '                "box": ([round(v / s, 4) for v, s in zip(box, (w, h, w, h))]',
        "发布时把 `head` 改个名 —— 前端读不到，**满屏的框全部消失**。"
        "★ 这条**只能**由「前后端字段契约」那条断言抓住：前端自己的测试喂的是"
        "手写的一帧（它验渲染、验不了名字），后端自己的测试只看自己发的键",
        "test_web.py",
    ),
    "page_act_never_drawn": (
        PAGE,
        '  if (!a) return "";\n  return \'<span class="actline">\'',
        '  if (a) return "";\n  return \'<span class="actline">\'',
        "动作那一行**整个不画**（后端发了、前端不用 = 功能没做）。"
        "屏幕上只是少一行「此刻在做什么」，和「这个人没动作」看不出区别",
        "test_page_overlay.py",
    ),
    "face_risk_ignores_switch": (
        PAGE,
        '  if (showClues && r.why) s += " · " + esc(r.why);',
        '  if (r.why) s += " · " + esc(r.why);',
        "线索无条件显示，开关形同虚设 —— 用户 2026-09-14 拍板："
        "只有开关打开时才会显示线索",
        "test_page_overlay.py",
    ),
    "clues_switch_ignores_server": (
        PAGE,
        "  const on = vis.person_clues === true;",
        "  const on = true;",
        "开关的值不信服务端、自己写死（真值应只从 /api/state 来）—— "
        "表现是勾选框和实际设置对不上，而两边看起来都正常",
        "test_page_overlay.py",
    ),
    "clues_not_persisted": (
        VISION,
        '    ok, why = save(VISION_PREFS, "person_clues", ok)',
        '    ok, why = True, ""',
        "端点回了 200 却**没写盘** —— 「设置了但不生效」里最难查的一种",
        "test_web.py",
    ),
    "clues_not_in_state": (
        VISION,
        '            "person_clues": person_clues_enabled(),',
        '            "person_clues": True,',
        "状态接口不报真实值（永远说「开着」）—— 端点写对了，可网页那 2 秒一轮的"
        "轮询读到的是常量，勾了关不掉。★ 这个破坏**只能**由 `/api/state` 那条"
        "断言抓住：POST 的返回体走的是另一条路，它照样是对的",
        "test_web.py",
    ),
    # ══ 「画面中的人」列表模式（2026-09-14，scripts/test_page_overlay.py）══
    "page_card_keeps_dead_risk": (
        PAGE,
        '  const live = gone ? "" : actLine(p.act) + emoLine(p.emo) + riskLine(p.risk);',
        "  const live = actLine(p.act) + emoLine(p.emo) + riskLine(p.risk);",
        "离场的人那张**变淡的**卡片上照样挂着「风险等级：中」—— 那三行说的都是"
        "「此刻」，而人已经不在画面里了，读的人会当成现在的事。"
        "★ 留的是他走之前那一帧的值，数字看着完全正常",
        "test_page_overlay.py",
    ),
    "page_detect_lost_lies": (
        PAGE,
        '      + (DETECT_LOST ? "看不到画面（检测流断了）" : "画面里没有人")',
        '      + "画面里没有人"',
        "检测流断了的时候说「画面里没有人」—— 那是**编的**：我们根本不知道，"
        "可能只是这条 SSE 断了。用户会以为家里没人。"
        "★ 空列表的两种含义（看过了没人 / 根本没在看）必须分开说",
        "test_page_overlay.py",
    ),
    "page_card_fold_leak": (
        PAGE,
        "      PCARDS.delete(id);\n      foldForget(\"pc-\" + id);",
        "      PCARDS.delete(id);",
        "卡片丢掉了却**不抹掉它的折叠记录** —— `body_id` 只涨不落，"
        "localStorage 那个数组会一直涨到写不进去为止；而 `foldSave()` 里的 "
        "`try` 会静默吞掉写失败的异常，于是表现成**所有块**的折叠状态从此"
        "不再保存，界面上看不出任何异常。这是「有一天突然不记得了」那种"
        "最难查的形态",
        "test_page_overlay.py",
    ),
    "vision_prefs_same_file": (
        PATHS,
        'VISION_PREFS = DATA_DIR / "vision.json"',
        'VISION_PREFS = DATA_DIR / "hearing.json"',
        "两个开关共用一个文件 —— 扳「念出回答」会把「头框线索」一起抹掉，"
        "而两边都显示成功",
        "test_web.py",
    ),

    # ══ 画面中的人（2026-09-14 视觉增强 B 段，scripts/test_risk.py / test_behavior.py）══
    "risk_person_skips_quiet": (
        RISK,
        "            out[tid] = assess([c for _, c in (dq or ())])",
        "            if not dq:\n"
        "                continue\n"
        "            out[tid] = assess([c for _, c in (dq or ())])",
        "把「每个人都给一份」退回「只给窗口里还有线索的人」—— 这就是 Phase 6b "
        "原来那条，人工验收当场看见的后果是**每个人的框上永远是空的**"
        "（安静站着的人压根不在结果里），屏幕上只剩全局那一个等级。"
        "★ 这是一处**有意识的设计翻转**，不是手滑：这条破坏红了，正说明"
        "「低也要发」这件事真的被钉住了",
        "test_risk.py",
    ),
    "behavior_action_text_drift": (
        BEHAVIOR,
        "    if p in BENT_POSTURES:\n"
        "        parts.append(BENT_POSTURES[p])",
        "    if p in {\"bent\": \"弯着腰\", \"crouch\": \"蹲着\"}:\n"
        "        parts.append({\"bent\": \"弯着腰\", \"crouch\": \"蹲着\"}[p])",
        "动作的措辞在头框上另抄一份 —— 同一个人弯腰，头框上写「弯着腰」、"
        "线索那一行写「弯腰」。★ 抄成**一模一样**的字面量反而测不出来"
        "（那正是这类漂移最难发现的时候），所以这条破坏照着真实后果写成"
        "「抄了一份、然后各自改各自的」",
        "test_behavior.py",
    ),
    "vision_publish_skips_faceless": (
        VISION,
        "            d = by_body.get(j)",
        "            d = by_body.get(j)\n"
        "            if d is None:\n"
        "                continue",
        "发布时跳过「这一帧没有脸」的身体轨迹 —— 于是**人一转过身去框就没了**，"
        "名字也跟着消失。这正是用户提的那条需求本身（「转过身去之后依然要能"
        "追踪识别他」），也是这一整段（按身体轨迹发布）存在的理由",
        "test_vision_events.py",
    ),
    "vision_risk_invents_low": (
        VISION,
        "            if lv:\n"
        "                item[\"risk\"] = self._risk_payload(lv)",
        "            item[\"risk\"] = self._risk_payload(lv or {\"level\": \"low\"})",
        "「行为 tick 还没轮到这个人」被编成「算过了，是低」—— 人刚出现的那 "
        "250ms 里，界面会说一句它没有依据的话。差别的确看不出来（"
        "「低」本来就是绝大多数情况），正是因为看不出来才要钉住",
        "test_behavior.py",
    ),

    # ══ 表情上屏（2026-09-14）══
    "emotion_zh_dropped": (
        VISION,
        '            b["emo"] = LABELS_ZH.get(top["label"], top["label"])',
        '            b["emo"] = top["label"]',
        "表情**不回中文** —— 头框上会出现「表情：happiness」。"
        "★ 这条只有 `test_vision_events.py` 那条「挂上中文短语」抓得住："
        "它比对的是 `emotion.LABELS_ZH` 那一份，不是「有没有值」",
        "test_vision_events.py",
    ),
    "emotion_never_attached": (
        VISION,
        "            if not ok:\n                continue",
        "            if not ok:\n                pass",
        "**不判也照挂**：脸太小、人背过去时照样算一次表情 —— 屏幕上会出现"
        "一个没有依据的表情。★ 用户要的是「采集不到就不显示对应信息」，"
        "不是「采集不到就猜一个」",
        "test_vision_events.py",
    ),
    "vision_publish_drops_emo": (
        VISION,
        '                "emo": b.get("emo") or "",',
        '                "emo": "",',
        "表情**永远上不去屏**（后端算了、发布时丢掉 = 功能没做）。"
        "屏幕上只是少一行「表情：中性」，和「这个人没表情」看不出区别",
        "test_vision_events.py",
    ),
    "page_emo_never_drawn": (
        PAGE,
        '  if (!e) return "";\n  return \'<span class="emoline">表情：\'',
        '  if (e) return "";\n  return \'<span class="emoline">表情：\'',
        "表情那一行**整个不画**（后端发了、前端不用）。★ 反转之后它还会"
        "在**取不到时**画出一行「表情：」后面空着 —— 两种症状都是这一条",
        "test_page_overlay.py",
    ),

    # ══ Phase 7：配置的三份键集（scripts/test_config.py）══
    "cfg_yaml_key_orphan": (
        CONFIG,
        "  wake_cooldown_seconds: 5.0",
        "  wake_cooldown_seconds: 5.0\n  _probe_orphan_key: 1",
        "在 YAML 里加一个**没有任何默认表认**的键 —— 这就是 "
        "`asr_prompt_pass1` 那个 bug 的形状：用户写进配置文件的值得不到任何"
        "回应（代码读到的是表里的旧默认值），不报错、不警告、日志干净",
        "test_config.py",
    ),
    "cfg_table_key_not_in_yaml": (
        CONFIG,
        "  motion_seconds: 5        #",
        "  # motion_seconds: 5      #",
        "把 `motion_seconds` 从 YAML 里摘掉（表里还有、代码还在读）—— "
        "用户从此**改不了**它：想去 YAML 里调，会发现根本没这个键。"
        "这正是 2026-09-14 Phase 7 扫出来的实况",
        "test_config.py",
    ),
    "cfg_inert_key": (
        VISION,
        '    "threads": 2,',
        '    "threads": 2,\n    "device": "cpu",',
        "往默认表里加回那个**没人读**的 `device` 键 —— 它是个陷阱："
        "用户以为改它能把推理挪到 GPU（YAML 里那段注释原来就是这么暗示的），"
        "而全工程没有任何一行读它，改了不会有任何反应",
        "test_config.py",
    ),
}


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--list":
        for label, (path, _o, _n, why, script) in BREAKS.items():
            print(f"{label:24s} {script:28s} {why}")
        return 0

    # ★ `--check`：**只验锚点还在不在，一条测试都不跑**（秒级）。
    #   为什么需要它：锚点是从源码里抄的一段串，被改的那处一动它就失配 ——
    #   而失配的后果是**这条破坏再也改不动，等于一条失去牙齿的验证**。
    #   实测踩过一次：`poll_clobbers_form` 的锚点是 `refresh()` 的收尾三行，
    #   「念这一句」那一轮在中间插了 `renderSay(d);`，从此它一直命中 0 次。
    #   单跑它会打印「✗ 锚点命中 0 次，改不了」，但**没有任何东西会定期跑全部 51 条**
    #   —— 于是它就那样静静地躺了很久。这个模式就是那个"定期"的最小形态。
    if len(sys.argv) > 1 and sys.argv[1] == "--check":
        stale = []
        for label, (path, old, _n, _why, _s) in BREAKS.items():
            n = path.read_text(encoding="utf-8").count(old)
            if n != 1:
                stale.append((label, path.name, n))
                print(f"  ✗ {label:32s} 锚点命中 {n} 次（{path.name}）")
        print(f"\n锚点 {len(BREAKS) - len(stale)}/{len(BREAKS)} 命中恰好一次")
        if stale:
            print("★ 失配的那些**改不动**，也就是**什么都没在验** —— 要修的是锚点本身，"
                  "不是把这条删掉")
            return 1
        return 0

    label = sys.argv[1] if len(sys.argv) > 1 else None
    if label not in BREAKS:
        print(f"标签要对：{sorted(BREAKS)}")
        return 2

    path, old, new, why, script = BREAKS[label]
    src = path.read_text(encoding="utf-8")
    if src.count(old) != 1:
        print(f"✗ 锚点命中 {src.count(old)} 次，改不了：{label}")
        return 2

    backup = path.with_suffix(path.suffix + ".bak")
    shutil.copy2(path, backup)
    try:
        path.write_text(src.replace(old, new), encoding="utf-8")
        print(f"破坏：{why}\n      {path.name} 改了一处，跑 {script}…\n")
        r = subprocess.run(
            [str(ROOT / "venv" / "Scripts" / "python.exe"), str(SCRIPTS / script)],
            capture_output=True, text=True, encoding="utf-8", errors="replace")
        lines = [l for l in (r.stdout or "").splitlines() if l.startswith("  ✗")]
        if lines:
            print("\n".join(lines[:8]))
        elif r.returncode:
            # 退出码非 0 却没有一行 `  ✗` = 脚本**崩了**（异常从断言求值的过程里
            # 冒出去，后面的断言一条都没跑到）。有牙齿，但报告得很难看 ——
            # 要修的是测试，不是"这条断言没牙齿"。
            tail = (r.stderr or "").strip().splitlines()[-3:]
            print("（没有 `  ✗` —— 是**崩了**，不是没牙齿。栈尾：）")
            print("\n".join("      " + l for l in tail))
        else:
            print("（全绿 —— **这条断言没有牙齿**）")
        print(f"\n退出码 {r.returncode} —— "
              f"{'红了 ✓' if r.returncode else '★ 还是全绿，断言是空的'}")
    finally:
        shutil.copy2(backup, path)
        backup.unlink()
        print("已还原")
    return 0


if __name__ == "__main__":
    sys.exit(main())
