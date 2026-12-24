"""POI 风格 Web 界面 - FastAPI 应用

## 三个流，两种机制

- **影像**走 MJPEG（`multipart/x-mixed-replace`）。前端就是一个
  `<img src="/stream">`，零 JS、不引依赖。
- **框坐标**走 SSE（`/api/detections`）。FastAPI 原生 StreamingResponse，
  同样不引依赖。比 5Hz 轮询省得多，而实现成本和 MJPEG 一样。
- **状态**走普通 JSON 轮询（`/api/state`，2 秒一次）。它变得慢（人进出、
  事件新增），不值得为它维持长连接。

## 绝不绑 0.0.0.0

这是**用户房间里的摄像头画面**。绑到 0.0.0.0 意味着同网段的任何人都能
看到实时影像。这不是可配置项，是硬编码在 WebModule 里的。

## 不做的事

不录像、不回放、不留历史视频。三重理由：存储（C 盘只剩十几 GB）、
隐私（这是卧室/书房的实时画面）、以及用户明确要求。
"""

import asyncio
import json
import threading
import time

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from src.conversation import conversation
from src.memory.store import PERSON_ROLES, store
from src.modules.camera import LOST, STOPPED, camera
from src.modules.hearing import hearing
from src.modules.manager import manager
from src.modules.vision import vision

app = FastAPI(title="Personal Machine", docs_url=None, redoc_url=None)

#: 影像推流的**轮询**间隔。
#:
#: ★ 它不是「每帧间隔」，而是「隔多久去看一眼有没有新帧」。下面按 seq 去重，
#:   同一帧不会推两次，所以轮询快于帧率才是对的 —— 反过来会把帧漏掉。
#:
#: 为什么不能写成 1/30：2026-09-13 实测（scripts/diag_web_stream_fps.py），
#: 写成 1/30 时网页只有 22.8fps，而摄像头明明出 29.8fps。根因既不在摄像头
#: 也不在 JPEG 编码，而在 **Windows 事件循环的计时器粒度** —— 实测数据：
#:
#:     asyncio.sleep(0.0333) 实际 47.5ms  → 上限 21fps   ← 就是实测的 22.8
#:     asyncio.sleep(0.0167) 实际 31.8ms  → 上限 31fps
#:     asyncio.sleep(0.0050) 实际 15.8ms  → 这就是下限，要更短也拿不到
#:
#: Proactor 循环把所有 sleep 向上取整到约 15.6ms 的整数倍。也就是说
#: 「睡一个帧间隔、醒来推一帧」这个写法在这台机器上**结构上**到不了 30fps，
#: 跟参数调没调好无关。改成快于帧率轮询后，靠 seq 去重兜底：一次 sleep
#: 的抖动最多让某一帧晚 15.8ms 发出，不会丢帧。
#:
#: 代价可以忽略：每轮只是取个锁、比个整数，约 63 次/秒。
STREAM_INTERVAL = 1.0 / 120.0

#: SSE 推送间隔。检测结果 5fps 更新，10Hz 足够跟上了
DETECT_INTERVAL = 0.1


def risk_signature(r):
    """态势里**会让屏幕上的字变化**的那几项。

    ★ SSE 是**快路径**（横幅要在等级变化后立刻变），但风险本身每 250ms 才算
      一次、而且大部分时候算出来和上次一样。按整份 dict 去重是错的 ——
      `at` 和 `behavior` / `risk` 两组计数每个 tick 都在动，那样等于每帧
      都带一份风险，10Hz 搬一份不变的东西。
    ★ 判据挑的是「用户看得见的」：等级、落库 id、**每一条线索的名字与读数**。
      - `score`（加权总分）**不在里面**：它是几个手定先验加起来的一个内部分数，
        界面上刻意不显示（面板只摆线索，不摆数字，理由见 page.py 的 renderRisk）
        —— 拿一个用户看不见的数当判据，只会让 SSE 在那上面白刷。
      - `write_reason`（含"冷却还剩 47 秒"）也不在里面：它每秒都在变，而它只在
        面板里以文字出现，跟 2 秒一次的状态轮询一起刷就够了。
    """
    return (r.get("level"), r.get("risk_id"),
            tuple((e.get("kind"), e.get("detail"))
                  for e in (r.get("evidence") or ())))


# ══════════════════════════════════════════════════════════
# 页面
# ══════════════════════════════════════════════════════════

@app.get("/", response_class=HTMLResponse)
async def index():
    from src.web.page import render_page

    return HTMLResponse(render_page())


# ══════════════════════════════════════════════════════════
# 影像流
# ══════════════════════════════════════════════════════════

@app.get("/stream")
async def stream(request: Request):
    """MJPEG 影像流"""

    async def gen():
        # 计数是为了让 camera 线程知道「有人在看」——没人看时它跳过 JPEG 编码，
        # 那是最贵的 CPU 开销（1280x720 约 12-20ms）
        camera.add_subscriber()
        # 用哨兵而不是 -1：占位图的 token 是字符串，真实帧的 token 是 seq，
        # 两者永不相等，所以「摄像头从关到开」这个转换一定会触发一次推送
        last = object()
        try:
            while True:
                if await request.is_disconnected():
                    break

                seq, jpeg = camera.get_jpeg()
                if jpeg is None:
                    # 摄像头没开或还没出帧 —— 交给占位图，不让前端白屏。
                    # 注意这里必须让 token 随状态变化，否则初值 -1 与占位图的
                    # -1 相等，一帧都推不出去，前端永远白屏（占位图成了死代码）
                    token = "OFFLINE" if not camera.running else "CONNECTING"
                    jpeg = camera.placeholder_jpeg(token)
                else:
                    token = seq

                # 新帧才推。同一份 bytes 会被多个浏览器标签复用。
                # 占位图是静态的，推一次就够 —— MJPEG 会一直显示最后一帧，
                # 反复编同一张纯黑图只是白烧 CPU
                if jpeg and token != last:
                    last = token
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
                        + jpeg + b"\r\n"
                    )

                await asyncio.sleep(STREAM_INTERVAL)
        finally:
            camera.remove_subscriber()

    return StreamingResponse(
        gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


# ══════════════════════════════════════════════════════════
# 检测结果流（框坐标）
# ══════════════════════════════════════════════════════════

@app.get("/api/detections")
async def detections(request: Request):
    """SSE：每帧的**画面中的人**（头框坐标归一化 0-1 + 身份 + 动作 + 表情 + 风险）

    ★ payload 的键是 **`people`**（原来是 `detections`）：它按**身体轨迹**
      发布，人转过身去也还在 —— 「脸是入口，不是载体」。路径名没跟着改，
      是为了不动前端与测试里那些已经稳下来的线。
    归一化是有意的：网页那边画面是缩放显示的，给像素坐标前端还得再换算
    一次，而换算要用到当前显示尺寸 —— 窗口一改就错位。
    """

    async def gen():
        last = object()      # 与任何真实 seq 都不相等，保证首帧必发
        risk_sig = object()  # 同上：第一帧一定带一份态势进去
        ticks = 0

        while True:
            if await request.is_disconnected():
                break

            data = vision.latest_people()
            seq = data["seq"]

            if seq != last or ticks % 50 == 0:
                last = seq
                payload = {
                    "seq": seq,
                    "people": data["people"],
                    "stats": data["stats"],
                    "vision_running": vision.running,
                }
                # 态势：**变了才带**。它是横幅的快路径 —— 本来要走 2 秒一次的
                # 状态轮询，等级变了要等半拍才在画面上红起来。
                risk = vision.risk_state()
                sig = risk_signature(risk)
                if sig != risk_sig:
                    risk_sig = sig
                    payload["risk"] = risk
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            ticks += 1
            await asyncio.sleep(DETECT_INTERVAL)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


# ══════════════════════════════════════════════════════════
# 状态
# ══════════════════════════════════════════════════════════

@app.get("/api/state")
def state():
    """状态总览：在场的人、最近事件、模块开关、各方运行状态

    在场数据取自 `store.who_is_home()`，**不是前端自己算的** ——
    这样屏幕上看到的和 Agent 回答的是同一份事实。
    """
    try:
        home = store.who_is_home()
    except Exception:
        home = []

    try:
        events = store.query_events(limit=20)
    except Exception:
        events = []

    cam = camera.status()

    try:
        # ★ 这个调用每 2 秒发生一次，所以 `hearing.status()` 里**绝不碰设备、
        #   绝不加载模型**（见那边 status() 的说明）。它读的都是内存里的计数。
        hear = hearing.status()
    except Exception as e:
        # 听觉出问题不该让整个状态接口挂掉 —— 网页上"看不见视觉"比"看见一个
        # 报错"糟得多。返回一个空壳，前端会显示成"不可用"
        hear = {"running": False, "error": f"{type(e).__name__}: {e}"}

    try:
        voice_job = dict(voice_jobs.get("current") or {})
    except Exception:
        voice_job = {}

    # ★ 这个 import 必须写在函数里，和 main.py / hearing_tools.py 一样 ——
    #   `src/audio/enroll.py` 顶层就 `from src.audio import voiceprint`、
    #   `from src.audio.vad import SileroVad`，模块级 import 会把整条音频栈
    #   （onnxruntime 等）拉进任何 import 本文件的东西。实测：本文件
    #   `import src.web.app` 之后 onnxruntime **不在** sys.modules 里。
    #   代价是**第一次**轮询多花约一秒（之后 sys.modules 命中，可忽略）；
    #   收益是这个 2 秒一次的热路径不为一句提示词去加载推理运行时。
    from src.audio import enroll as enroll_mod

    plan = enroll_mod.plan()

    return {
        "camera": cam,
        "vision": vision.status(),
        "hearing": hear,
        "voice_job": voice_job,
        # ★ 「念这一句」：录声纹时要念的那句话和遍数，**由服务端下发**。
        #   在这之前它从来没进过浏览器 —— `ENROLL_SENTENCE` 唯一的出口是
        #   `enroll()` 的 prompt 回调，而两个网页调用点都没传（不传 =
        #   既不提示也不等），于是用户只看到「第 1/3 遍」，屏幕上没有任何
        #   地方说要念什么。页面里**不能**再写一份：写死就会和
        #   `src/audio/enroll.py` 那句漂移，而漂移之后两边都看起来对。
        #   走 `enroll.plan()` 而不是直接读常量 / 碰 `_cfg()`：那也是
        #   main.py 走的那条路（"命令层别伸手进别人的私有函数"）。
        "enroll_sentence": plan["sentence"],
        "enroll_takes": plan["takes"],
        "conversation": conversation.status(),
        "home": home,
        # 角色词表随状态一起下发，前端的选择框用它渲染 ——
        # 加角色只改 store.PERSON_ROLES 一处，前端不用跟着动
        "roles": [{"value": k, "label": v} for k, v in PERSON_ROLES.items()],
        "events": [
            {
                # store 返回的键是 "type"（见 store._row_to_event），不是
                # "event_type" —— 写成后者会静默地全是 null。前端只是拿
                # detail 兜了底，所以从界面上看不出问题，只有事件分类不见了
                "type": e.get("type"),
                "type_desc": e.get("type_desc"),
                "subject": e.get("subject"),
                "detail": e.get("detail"),
                "level": e.get("level"),
                "timestamp": e.get("timestamp"),
            }
            for e in events
        ],
        "modules": [
            {
                "name": m["name"],
                "description": m["description"],
                "running": m["running"],
                "enabled": m["enabled"],
                "available": m["available"],
                "check_message": m["check_message"],
            }
            for m in manager.list_modules()
        ],
    }


# ══════════════════════════════════════════════════════════
# 提问
# ══════════════════════════════════════════════════════════

@app.post("/api/ask")
def ask(payload: dict):
    """在边栏提问。**同步 def** —— FastAPI 会把它丢进线程池，

    这样 conversation.ask 里的阻塞（等 Ollama 出结果，3-10 秒）不会卡住
    事件循环，影像流和 SSE 照常跑。写成 async def 反而会堵住整个循环。
    """
    text = (payload or {}).get("text", "")
    result = conversation.ask(text)
    return JSONResponse(result)


@app.get("/api/history")
def history():
    return {"messages": conversation.snapshot()}


@app.post("/api/clear")
def clear():
    return JSONResponse(conversation.clear())


# ══════════════════════════════════════════════════════════
# 模块开关（Web 是 CLI 之外的第二入口）
# ══════════════════════════════════════════════════════════

@app.post("/api/modules/{name}/toggle")
def toggle_module(name: str):
    if name not in manager:
        return JSONResponse(
            {"status": "error", "error": f"没有名为 {name} 的模块"}, status_code=404
        )

    if manager.get(name).running:
        ok, msg = manager.stop(name)
    else:
        ok, msg = manager.start(name)

    return JSONResponse({
        "status": "ok" if ok else "error",
        "message": msg,
        "running": manager.get(name).running,
    })


# ══════════════════════════════════════════════════════════
# 人物档案与角色
# ══════════════════════════════════════════════════════════

@app.get("/api/people")
def people():
    """所有已登记的人（含档案与角色）"""
    return {"people": store.list_people()}


@app.get("/api/person/{name}")
def person(name: str):
    """单个人的完整档案（含到访统计）"""
    p = store.get_person(name)
    if not p:
        return JSONResponse(
            {"status": "error", "error": f"没有「{name}」的档案"},
            status_code=404,
        )
    return p


@app.post("/api/person")
def save_person(payload: dict):
    """保存人物档案，可选顺带采集人脸。

    **先采脸、后写档案**，顺序不能反：采脸那条路径会顺手建出 people 记录
    （set_face_embedding → upsert_person），档案才有地方可写。
    反过来先写档案会撞上「查无此人」，而且失败得莫名其妙。
    没勾采脸时会补一次 upsert_person，所以「先记下一个还没见过面的人」
    也是成立的。
    """
    data = payload or {}
    name = (data.get("name") or "").strip()
    if not name:
        return JSONResponse(
            {"status": "error", "error": "需要姓名"}, status_code=400
        )

    face = None
    if data.get("capture_face"):
        if not vision.running:
            return JSONResponse(
                {"status": "error", "error": "视觉模块未启用，无法采集人脸"},
                status_code=400,
            )
        face = vision.register_face(name)
        if face.get("status") != "ok":
            # 采集失败就**不写档案**。用户说的是「拍下这个人并记档」，
            # 悄悄存成一条没有人脸的记录，他会以为录进去了
            return JSONResponse(
                {"status": "error", "error": face.get("message"), "face": face},
                status_code=400,
            )

    store.upsert_person(name)

    try:
        store.set_person_profile(
            name,
            role=data.get("role"),
            nationality=data.get("nationality"),
            birthday=data.get("birthday"),
            occupation=data.get("occupation"),
            notes=data.get("notes"),
        )
    except ValueError as e:
        # 非法角色等。词表校验在 store 里，这里只负责把它变成 400 而不是 500
        return JSONResponse({"status": "error", "error": str(e)}, status_code=400)

    return {"status": "ok", "face": face, "profile": store.get_person(name)}


@app.post("/api/register_face")
def register_face(payload: dict):
    """只采人脸，不动档案。保留给「已建档、想重录一张脸」的场景"""
    name = ((payload or {}).get("name") or "").strip()
    if not name:
        return JSONResponse(
            {"status": "error", "error": "需要人名"}, status_code=400
        )
    # 同步 def：录入要连拍 5 张、睡 0.25 秒，是阻塞操作，
    # 放线程池里才不会卡住影像流
    return JSONResponse(vision.register_face(name))


# ══════════════════════════════════════════════════════════
# 声纹录入 / 试音（后台作业 + 轮询）
# ══════════════════════════════════════════════════════════

#: 声纹作业的进度。**同时只允许一个。**
#:
#: 为什么是"作业 + 轮询"而不是像 `/api/register_face` 那样同步返回：
#: 录一遍声纹要 10 秒以上，而"请念这句话"这种提示必须**在录之前**让用户看到。
#: 同步接口只能等它跑完才回话，那期间浏览器上没有"正在听"的任何迹象 ——
#: 用户会以为按钮坏了，然后再点一次。
#:
#: `_VOICE_JOB_SEQ` 给租约起不同的 owner 名：`microphone.lease()` 对同一个
#: owner 是**幂等**的（返回同一份租约），那是为了防"模块被 start 两次"。
#: 录完一次的租约已经 close 了，但万一有一次没关干净，
#: 复用同一个 owner 名会让下一次拿到一份**死租约**（永远读不到数据、也不报错）。
_VOICE_JOB_LOCK = threading.Lock()
_VOICE_JOB_SEQ = 0
voice_jobs = {"current": None}


def _voice_job_snapshot():
    """当前作业的一份**拷贝**（带锁）。

    ★ 必须拷贝：作业线程在跑的时候会往 `progress` 里追加，而这里返回的
      dict 要被 json 序列化 —— 边序列化边追加会撞出
      `RuntimeError: dictionary changed size`。
    """
    with _VOICE_JOB_LOCK:
        job = voice_jobs.get("current")
        if not job:
            return None
        snap = dict(job)
        snap["progress"] = list(job.get("progress") or [])
        return snap


def _voice_job_log(job, text):
    """作业线程往进度里写一行。网页每 2 秒拉一次，所以这里只追加不推送。"""
    with _VOICE_JOB_LOCK:
        lines = job.setdefault("progress", [])
        lines.append(str(text))
        del lines[:-60]      # 只留最后 60 行，别让一个人的作业把内存撑起来


def _start_voice_job(kind, name=None):
    """起一个声纹作业。返回 `(ok, 消息或作业快照)`"""
    global _VOICE_JOB_SEQ

    if kind == "enroll" and not (name or "").strip():
        return False, "需要人名"
    if not hearing.running:
        return False, ("听觉模块没有开启 —— 录入要用它已经加载好的声纹编码器。"
                       "先打开 hearing（/modules on hearing 或侧栏的开关）")

    with _VOICE_JOB_LOCK:
        cur = voice_jobs.get("current")
        if cur and cur.get("state") == "running":
            return False, f"正在{cur.get('label')}，等它跑完再试"
        _VOICE_JOB_SEQ += 1
        seq = _VOICE_JOB_SEQ
        job = {
            "kind": kind,
            "label": "录入声纹" if kind == "enroll" else "试音",
            "name": name,
            "state": "running",
            "progress": [],
            "message": "",
            "started_at": time.time(),
            "finished_at": None,
        }
        voice_jobs["current"] = job

    t = threading.Thread(target=_voice_job_main, args=(job, kind, name, seq),
                         name=f"voice-web-{kind}", daemon=True)
    t.start()
    return True, _voice_job_snapshot()


def _voice_job_main(job, kind, name, seq):
    """作业线程。**它自己借一份麦克风租约，不蹭 hearing 那份。**

    租约队列是"一条音频流一个消费者"：两个消费者抢同一个队列，每帧只会被
    其中一方拿到，hearing 那边就会看到一段段断裂的音频，silero 在每个断点上
    报一个假边界。新租约 = 同一条设备、各自的队列，两边都能拿到全部帧。
    """
    from src.audio import enroll as enroll_mod
    from src.modules.microphone import microphone

    lease = None
    try:
        try:
            lease = microphone.lease(f"voice_web#{seq}")
        except Exception as e:
            raise RuntimeError(f"拿不到麦克风：{type(e).__name__}: {e}")

        def log(text):
            _voice_job_log(job, text)

        # ★ embedder 复用 hearing 那份（onnxruntime 的 run 是线程安全的），
        #   但 vad 与 segmenter **不能复用** —— silero 带着 64 点上下文和
        #   内部 state，两个线程交错喂帧会互相污染。`TakeRecorder` 的默认
        #   行为就是自己新建那两样，所以这里只传 embedder。
        if kind == "enroll":
            # ★ `prompt=` 必须传。`enroll()` 的 `prompt` 默认是 None，
            #   语义是**既不提示也不等** —— 这正是「录声纹我要说什么我也不知道啊」
            #   的根因：页面上一句话都没有。CLI 那条路传的是 `input()`
            #   （天然在等），网页没有那一步，所以走 `web_prompt`：
            #   打印那句提示 + 睡 WEB_PROMPT_LEAD，给用户反应时间。
            r = enroll_mod.enroll(lease, name, log=log,
                                  prompt=enroll_mod.web_prompt(log),
                                  embedder=hearing.voice_embedder)
        else:
            r = enroll_mod.verify(lease, log=log,
                                  embedder=hearing.voice_embedder)

        with _VOICE_JOB_LOCK:
            if kind == "enroll":
                job["state"] = "ok" if r["ok"] else "error"
                # 这句话由 enroll.py 统一生成，不在这里拼 —— 两个网页原来
                # 各拼了一份，两份都硬编码「三遍」、都对 None 做 :.2f
                job["message"] = enroll_mod.summarize(r)
                job["result"] = {
                    "consistency": r.get("consistency"),
                    "takes": r.get("takes"),
                }
            else:
                verdict = r.get("verdict") or {}
                job["state"] = "ok" if r["ok"] else "error"
                if r["ok"]:
                    matches = (r.get("raw") or {}).get("matches") or []
                    job["message"] = "判定：" + str(verdict.get("reason"))
                    job["result"] = {
                        "status": verdict.get("status"),
                        "name": verdict.get("name"),
                        "score": verdict.get("score"),
                        "gap": verdict.get("gap"),
                        "matches": matches,
                        "spoken": r.get("spoken"),
                        # 试音**不写记忆**。这条要说给用户听，
                        # 否则他会以为刚才那句已经被记下来了
                        "note": "这一遍没有写进记忆，只是试音",
                    }
                else:
                    job["message"] = f"没听清：{r['reason']}"
    except Exception as e:
        with _VOICE_JOB_LOCK:
            job["state"] = "error"
            job["message"] = f"{type(e).__name__}: {e}"
    finally:
        if lease is not None:
            try:
                lease.close()
            except Exception:
                pass
        with _VOICE_JOB_LOCK:
            job["finished_at"] = time.time()


@app.post("/api/voice/enroll")
def voice_enroll(payload: dict):
    """录一个人的声纹（后台作业，前端轮询 `/api/voice/job` 看进度）"""
    name = ((payload or {}).get("name") or "").strip()
    ok, result = _start_voice_job("enroll", name)
    if not ok:
        return JSONResponse({"status": "error", "error": result}, status_code=409)
    return JSONResponse({"status": "ok", "job": result})


@app.post("/api/voice/test")
def voice_test():
    """试音：说一句，看它认为你是谁。**不写记忆、不改库。**"""
    ok, result = _start_voice_job("test")
    if not ok:
        return JSONResponse({"status": "error", "error": result}, status_code=409)
    return JSONResponse({"status": "ok", "job": result})


@app.get("/api/voice/job")
def voice_job():
    """当前声纹作业的进度。没有作业时 `job` 为 null。"""
    return {"job": _voice_job_snapshot()}


@app.post("/api/voice/reply")
def voice_reply(payload: dict):
    """回答要不要念出来。**幂等** —— 传 `{"on": true/false}`，传几次都一样。

    ★ 写的是 `data/hearing.json`（**不是** `config/default.yaml`）：
      那是"用户此刻选了什么"，不是"设计常量为什么是这个值"。理由写在
      `paths.HEARING_PREFS` 上。

    ★ 写失败回 500 而不是假装成功：前端勾完立刻重画，写没成功而界面显示
      成功，用户会以为设置生效了 —— 那是"设置了但不生效"里最难查的一种。
    """
    from src.modules.hearing import set_voice_reply, voice_reply_enabled

    ok, why = set_voice_reply(bool((payload or {}).get("on")))
    if not ok:
        return JSONResponse({"status": "error", "error": why}, status_code=500)
    return {"status": "ok", "voice_reply": voice_reply_enabled(), "message": why}


@app.post("/api/vision/clues")
def vision_clues(payload: dict):
    """头框上要不要跟着显示线索。**幂等** —— 传 `{"on": true/false}`。

    ★ 这是**显示偏好**，不动任何判据：等级算不算得出来、低要不要发，
      全在视觉模块那一路。扳这个开关，屏幕上多/少的是那一截短语。

    ★ 写的是 `data/vision.json`（**不是** `config/default.yaml`）：
      那是"用户此刻选了什么"，不是"设计常量为什么是这个值"。
      与 `/api/voice/reply` 同一个形状、同一份实现（`src/prefs.py`）。

    ★ 写失败回 500 而不是假装成功：前端勾完立刻重画，写没成功而界面显示
      成功，用户会以为设置生效了 —— 那是"设置了但不生效"里最难查的一种。
    """
    from src.modules.vision import person_clues_enabled, set_person_clues

    ok, why = set_person_clues(bool((payload or {}).get("on")))
    if not ok:
        return JSONResponse({"status": "error", "error": why}, status_code=500)
    return {"status": "ok", "person_clues": person_clues_enabled(), "message": why}


@app.get("/api/health")
async def health():
    return {"status": "ok", "vision": vision.running, "hearing": hearing.running}
