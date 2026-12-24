"""麦克风单例 - 全进程唯一直接碰录音设备的地方

## 为什么必须是单例（与 camera.py 同一条理由，但更硬）

`camera.py` 的文件头解释了「两个地方各自 `VideoCapture()` 会互相打断」。
麦克风这边**结构上更糟**：原来 `sensor_tools.mic_record` 每次调用自己
`PyAudio()` + `read()`，而听觉模块要常驻占用同一个设备。在 Windows 上，
同一个进程里开两个 input stream 到同一个端点，表现是间歇性的
「读到全零」或直接抛异常，且完全看时序 —— 复现不了、查不动。

所以：**全项目只有这个文件里出现 `pyaudio.PyAudio()`。**
这条有静态测试守着（scripts/test_microphone.py），不是靠自觉。

## 为什么用「租约」而不是「模块持有」

`vision.start()` 顺手 `camera.start()` 是对的 —— 只有一个消费者要摄像头。
但麦克风**注定有两个**：听觉模块，以及将来的环境音模块。若听觉模块拥有设备生命周期：

- 听觉关掉 → 麦克风关掉 → 环境音明明开着却收不到音
- 反过来环境音先开、听觉后开，两边各自 start()（幂等所以不报错），
  但**谁 stop 谁就把对方静默掐了**

所以改成 `lease(owner)`：**第一个租约打开设备，最后一个租约释放设备。**
谁都不拥有麦克风，大家只是在用。

**顺带解决了一件事**：`mic_record` 那种「临时录一段」不需要单独的实现 ——
它就是一个很快就关的租约。服务和借用在代码里是同一条路，
所以不存在「常驻模式能工作、借用模式坏了」这种只在一边发生的 bug。

## 为什么不注册成 Module

manager 的 `depends_on` 能表达依赖，但那样麦克风会出现在 `/modules` 和网页侧栏里
变成一个**可点的开关**，点下去的结果是「无法停止：hearing 正依赖它」——
一个打开着却关不掉的开关比没有更让人困惑。而且设备是**运行时现实**，
不该进 `data/modules.json` 那个「用户意图」文件。
用户看到的应该是一行一个**能力**（视觉 / 听觉 / 环境音），不是一块硬件。

## ★ stop() 的顺序和 camera.py **相反**，这不是笔误

camera 是「先 join 再 release」，因为 `cap.read()` 是有界的（超时就返回）。
**音频相反**：`stream.read()` 会一直阻塞到有数据为止。只设 `_stop_event`
叫不醒它 —— 线程会卡在 portaudio 里，join 必然超时，设备也不会释放。

所以顺序是：**先 `stop_stream()` 解阻塞 → 再 join → 最后 close + terminate。**

## ★ 读线程自己就是节拍器，绝不能 sleep

`stream.read(512)` 会阻塞到攒够 512 个采样点（32ms @16k）才返回。
这就是节拍。**绝不能写「睡一个 chunk 间隔再读」** —— Windows 的 `time.sleep`
实测粒度是 15.6ms（见 memory: windows-sleep-granularity），一睡就把 32ms 的周期
抬到 48ms，结果是每个周期丢掉 1/3 的样本，而且**不报错**。

反过来，`camera.py` 里那个 `SLEEP_TICK`（「差得少就别睡」）**在音频里不适用** ——
音频不是自由节拍，驱动给什么就是什么。照抄过来是错的，这里说明一下免得后人以为漏了。
"""

from __future__ import annotations

import contextlib
import queue
import threading
import time

from src.paths import ensure_dirs  # noqa: F401

# ─────────────── 状态 ───────────────

STOPPED = "stopped"   # 没有租约，设备已释放
LIVE = "live"         # 正常出帧
LOST = "lost"         # 有租约但读不到数据，正在退避重连

#: 采样率。**实际不可调** —— silero 只认 8k/16k、声纹模型都是 16k、
#: Whisper 内部也重采样到 16k。改 44100 会让 silero 直接报错。
SAMPLE_RATE = 16000

#: 每个 chunk 的**新**采样点数：512 = 32ms @16k。
#:
#: ★ 这个数容易被说错，2026-09-13 实测澄清了一次。它有两层含义，别混起来：
#:
#:   1. **设备帧长** —— `stream.read(CHUNK)` 一次给 512 个**新**采样点。
#:   2. **silero 要的输入长度是 576，不是 512。**
#:      576 = 64 采样点上下文 + 512 新音频，而那 64 个上下文由
#:      `src/audio/vad.py` **自己补**（`CONTEXT_SAMPLES`）。
#:
#:   所以这里 512 是对的、vad.py 补 64 也是对的 —— **两层各守各的**。
#:   错的是"以为 silero 直接吃 512"：喂 512 给它，它**不报错**，
#:   只是每一帧的概率都变成垃圾（实测 0.0006；正确长度下同一段语音是 0.73），
#:   于是 VAD 永远不触发、整条听觉流水线永远听不见，而日志里看不出异常。
#:   完整实测见 `src/audio/vad.py` 的文件头。
#:
#: ⇒ 所以 `start()` 里有一条显式断言，不指望库报错。
CHUNK = 512

#: 单声道。立体声要下混，而 silero/声纹/Whisper 全都要单声道 ——
#: 在设备层就取单声道，省掉一次容易写错的下混。
CHANNELS = 1

#: 每个租约队列的深度（chunk 数）。100 × 32ms ≈ 3.2 秒。
#:
#: 队列满时的策略是**丢最旧的一帧并计数，绝不阻塞** —— 消费者卡住不能把
#: 麦克风也卡住，那会让**所有**租约一起断流。
#:
#: ★ 为什么不用 camera 那种「单槽最新帧」：**VAD 需要每一帧**。
#:   丢一帧 32ms 就是音频里一个不连续点，会让 silero 报一个假边界。
#:   而视觉的推理只要最新帧（旧帧没有价值）。**这是有意的分歧，不是抄漏了。**
DEFAULT_BUFFER_CHUNKS = 100

#: 连续读失败多少次才判定断开。32ms × 10 ≈ 0.32 秒。
READ_FAIL_LIMIT = 10

#: 重连退避序列（秒）
RECONNECT_BACKOFF = (1, 2, 5, 30)


def _load_pyaudio():
    """惰性 import pyaudio

    顶层绝不 import —— 否则「没装音频依赖」会让整个模块无法加载，
    连带把只需要状态的工具一起拖垮。与 camera._load_cv2 同一条规矩。
    """
    import pyaudio
    return pyaudio


class MicrophoneLease:
    """一份麦克风租约。持有它就能持续拿到 chunk；关掉它就少一个消费者。

    用法（推荐 with）：

        with microphone.lease("hearing") as lease:
            while running:
                pcm = lease.read_chunk(timeout=0.5)

    `read_chunk` 超时返回 None 是**正常情况**（暂时没数据），不是错误 ——
    调用方要能靠它定期检查自己的停止标志，否则关不掉。
    """

    __slots__ = ("owner", "_svc", "_q", "_dropped", "_closed", "_created_at")

    def __init__(self, owner, service, maxsize):
        self.owner = owner
        self._svc = service
        self._q = queue.Queue(maxsize=maxsize)
        self._dropped = 0
        self._closed = False
        self._created_at = time.time()

    # ── 内部：由读线程调用 ──

    def _offer(self, pcm):
        """投递一帧。队列满就丢最旧的，**绝不阻塞读线程**。"""
        try:
            self._q.put_nowait(pcm)
            return
        except queue.Full:
            pass
        # 满 → 丢掉最旧的一帧，给新的腾位置
        try:
            self._q.get_nowait()
            self._dropped += 1
        except queue.Empty:
            pass
        try:
            self._q.put_nowait(pcm)
        except queue.Full:
            self._dropped += 1

    # ── 给消费者 ──

    def read_chunk(self, timeout=0.5):
        """取一帧 512 点的 int16 PCM。返回 numpy 数组，或超时的 None。

        返回的数组是**只读**的（底层是本次 read 出来的 bytes，各租约共享同一份，
        不复制）。消费者只该读它 —— 想改请自己 copy。

        ★ 租约已被释放时**抛异常**，不返回 None。
        返回 None 的语义是「这一小会儿没数据」，消费者会 continue 然后接着等 ——
        如果租约已经没了（比如被 `stop()` 从底下收走），那个循环就变成
        **永远转下去、永远听不见**，而且看不出哪里不对。
        抛异常能让消费者立刻发现并收摊，日志里也留得下痕迹。
        """
        if self._closed:
            raise RuntimeError(
                f"麦克风租约 {self.owner!r} 已被释放，不能再读 —— "
                "要么是它的拥有者关了它，要么是设备被 stop() 收了"
            )
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def drain(self):
        """把队列里积压的帧全取出来。返回 list。

        用途：某段处理太慢、恢复后不想再吃陈年音频时，先排空再继续。
        """
        out = []
        while True:
            try:
                out.append(self._q.get_nowait())
            except queue.Empty:
                return out

    def stats(self):
        return {
            "owner": self.owner,
            "queued": self._q.qsize(),
            "capacity": self._q.maxsize,
            "dropped": self._dropped,
            "seconds_held": round(time.time() - self._created_at, 1),
        }

    @property
    def closed(self):
        return self._closed

    def close(self):
        """释放租约。最后一个租约关掉时设备真的被释放。"""
        if self._closed:
            return
        self._closed = True
        self._svc._release_lease(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __repr__(self):
        return f"<MicrophoneLease {self.owner!r} queued={self._q.qsize()}>"


class MicrophoneService:
    """麦克风服务。全进程一个实例（见文件末尾的 microphone）。"""

    def __init__(self, on_transition=None):
        self._on_transition = on_transition or _default_transition_handler

        # 生命周期
        self._thread = None
        self._stop_event = threading.Event()
        self._lifecycle_lock = threading.RLock()

        # 租约表。**用 dict 而不是 set** —— 要能按 owner 找到它，
        # 重复 lease 同一个 owner 时返回同一个对象而不是默默多开一份。
        self._leases = {}
        self._leases_lock = threading.Lock()

        # 设备
        self._pa = None
        self._stream = None
        self._device_index = None
        self._device_name = ""
        self._buffer_chunks = DEFAULT_BUFFER_CHUNKS
        self._read_failures = 0

        # 状态
        self._state = STOPPED
        self._state_lock = threading.Lock()
        self._started_at = None
        self._lost_at = None
        self._chunks_read = 0
        self._last_chunk_at = None

    # ─────────────── 状态查询 ───────────────

    @property
    def state(self):
        with self._state_lock:
            return self._state

    @property
    def running(self):
        return self.state != STOPPED

    @property
    def lease_count(self):
        with self._leases_lock:
            return len(self._leases)

    def status(self):
        """给工具和网页看的当前状态。**必须极廉价** —— 网页每 2 秒拉一次。"""
        with self._state_lock:
            state, lost_at, started_at = self._state, self._lost_at, self._started_at
        with self._leases_lock:
            leases = [l.stats() for l in self._leases.values()]
        return {
            "state": state,
            "running": state != STOPPED,
            "device_index": self._device_index,
            "device_name": self._device_name,
            "sample_rate": SAMPLE_RATE,
            "chunk": CHUNK,
            "chunk_ms": round(CHUNK * 1000 / SAMPLE_RATE, 1),
            "leases": leases,
            "lease_count": len(leases),
            "chunks_read": self._chunks_read,
            "dropped_total": sum(l["dropped"] for l in leases),
            "uptime": round(time.time() - started_at, 1) if started_at else 0,
            "lost_seconds": (
                round(time.time() - lost_at, 1) if lost_at and state == LOST else 0
            ),
        }

    def _set_state(self, to_state, detail=""):
        """状态迁移。只有真的变了才通知 —— 这是去重的关键（照 camera 的做法）。"""
        with self._state_lock:
            from_state = self._state
            if from_state == to_state:
                return False
            self._state = to_state
            if to_state == LOST:
                self._lost_at = time.time()
            elif to_state == LIVE:
                self._lost_at = None

        try:
            self._on_transition(from_state, to_state, detail)
        except Exception as e:
            print(f"  ⚠️  麦克风状态处理出错: {type(e).__name__}: {e}")
        return True

    # ─────────────── 租约 ───────────────

    def lease(self, owner, buffer_chunks=None):
        """取得一份租约。第一个租约打开设备，最后一个关掉时释放。

        同一个 owner 重复调用返回**同一个**租约（幂等）——

        否则 `hearing.start()` 被叫两次就会多一份消费者，而 stop 只关掉一份，
        设备再也释放不掉。这类 bug 表现为「关不掉的麦克风」，且现场看不出来。
        """
        with self._leases_lock:
            existing = self._leases.get(owner)
            if existing is not None and not existing._closed:
                return existing

        ok, msg = self._ensure_started(owner, buffer_chunks)
        if not ok:
            raise RuntimeError(msg)

        with self._leases_lock:
            lease = MicrophoneLease(owner, self, self._buffer_chunks)
            self._leases[owner] = lease
        return lease

    def _release_lease(self, lease):
        with self._leases_lock:
            if self._leases.get(lease.owner) is lease:
                del self._leases[lease.owner]
            remaining = len(self._leases)

        if remaining == 0:
            # 最后一个消费者走了 —— 设备该还了
            self.stop()

    def _ensure_started(self, owner, buffer_chunks=None):
        """第一个租约进来时把设备打开。已在跑就直接返回。"""
        if self.running and self._thread is not None and self._thread.is_alive():
            return True, "麦克风已在运行"
        return self.start(buffer_chunks=buffer_chunks)

    # ─────────────── 启停 ───────────────

    def start(self, device_index=None, buffer_chunks=None):
        """打开设备并启动常驻读取。返回 (ok, message)"""
        ensure_dirs()
        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                return True, "麦克风已在运行"

            # ★ 这一条是硬断言，不是配置校验。
            # 见文件头 CHUNK 的说明：帧长错了**不会有任何报错**，
            # 只会让下游 silero 静默给出垃圾概率。所以必须在这里就炸掉。
            if CHUNK != 512:
                return False, (
                    f"CHUNK 必须是 512（听觉流水线的帧长），当前 {CHUNK}。"
                    "帧长错了不会报错：下游 silero 会静默算出垃圾概率"
                    "（它要的是 512 + 64 上下文 = 576，那 64 个由 vad.py 补），"
                    "于是 VAD 永远不触发。所以这里直接拒绝启动。"
                )

            if buffer_chunks is not None:
                self._buffer_chunks = max(2, int(buffer_chunks))

            opened, result = self._open_device(device_index)
            if opened is None:
                self._set_state(LOST, result)
                return False, result

            self._stream, self._device_name = opened
            self._device_index = result
            self._read_failures = 0
            self._chunks_read = 0
            self._stop_event.clear()
            self._started_at = time.time()

            self._thread = threading.Thread(
                target=self._read_loop, name="microphone-reader", daemon=True
            )
            self._thread.start()

            # ★ 状态在**这里**置好，不能等读取线程去置。
            # 我先前把 _set_state(LIVE) 放在 _read_loop 的第一行，实测撞到：
            # `lease()` 不等线程被调度就返回，于是「刚拿到租约就读 status()」
            # 会得到 stopped —— 设备明明开着，状态却在骗人。
            # 这类竞态在单测里偶发、在生产里表现为「刚打开时状态闪一下 stopped」，
            # 谁都不会去查。启动成功这件事在 start() 里就是已知的，直接说。
            self._set_state(LIVE, f"麦克风已启动：{self._device_name}")
            return True, f"麦克风已启动：{self._device_name}（{SAMPLE_RATE}Hz 单声道）"

    def stop(self, timeout=5.0):
        """停止并**真正释放设备**。返回 (ok, message)

        ★ 顺序与 camera.stop() **相反**，理由见文件头：
          read() 阻塞在 portaudio 上，光 set 标志叫不醒它，必须先 stop_stream()。
        """
        with self._lifecycle_lock:
            # ★ 先作废全部租约。
            # 设备都要关了，挂在上面的租约不可能还有效 —— 留着它们的唯一后果是
            # **下一个 lease() 会把一个死租约发出去**（lease() 看到它没 closed
            # 就直接返回），调用方于是永远读不到数据、也不报错。
            # 这个 bug 我实测撞到过：stop() 之后 lease_count 仍是 2。
            self._invalidate_leases()

            thread = self._thread
            if thread is None or not thread.is_alive():
                self._release()
                self._set_state(STOPPED)
                return True, "麦克风未运行"

            self._stop_event.set()

            # 1) 先解阻塞 —— 这一步是 camera 那边没有的。
            #    只 set event 的话，线程会卡在 read() 里直到驱动再给一帧，
            #    join 大概率超时，然后设备就一直被占着。
            stream = self._stream
            if stream is not None:
                try:
                    stream.stop_stream()
                except Exception:
                    pass

            # 2) 再 join
            thread.join(timeout=timeout)
            alive = thread.is_alive()
            self._thread = None

            # 3) 最后 close + terminate
            self._release()

            self._set_state(STOPPED)
            if alive:
                # join 超时仍活着时，pa.terminate() 是唯一能夺回设备的办法。
                # 它有让卡住的线程崩掉的风险，但**一个永久被占的麦克风比一次
                # 崩溃更糟** —— 崩溃看得见（有栈），被占的麦克风看不见。
                return False, (
                    f"读取线程 {timeout}s 内未退出。已 terminate 强制释放设备，"
                    "下次启动会重新打开。"
                )
            return True, "麦克风已停止，设备已释放"

    def _invalidate_leases(self):
        """把所有租约标记为已释放并清空。

        持有者不会收到通知（没有回调），但它的下一次 `read_chunk` 会抛异常 ——
        这是有意的：一个被从底下收走的租约，沉默地返回 None 会让消费者的
        循环永远空转下去而看不出问题。
        """
        with self._leases_lock:
            stale = list(self._leases.values())
            self._leases.clear()
        for lease in stale:
            lease._closed = True
        return len(stale)

    def _release(self):
        """关 stream、终止 PyAudio。可安全反复调用。"""
        if self._stream is not None:
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None
        self._device_name = ""

    # ─────────────── 打开设备 ───────────────

    def _open_device(self, device_index=None):
        """打开录音流。返回 ((stream, 设备名), 实际index) 或 (None, 原因)

        ★ 默认设备要**显式解析并记下名字**，不能交给 pyaudio 自己去默认。
        这台机器的默认端点可能是「立体声混音」—— 那玩意录的是**扬声器输出**
        （把它放出来的声音再录回去），选到它的症状是「程序一切正常但永远听不到
        人说话」，静默失败、极难排查。记下名字，`/voice status` 里会显示出来，
        用户一眼能看出选错了。
        """
        try:
            pa = _load_pyaudio()
        except Exception as e:
            return None, f"需要安装 pyaudio: {e}"

        try:
            self._pa = pa.PyAudio()
        except Exception as e:
            return None, f"PyAudio 初始化失败: {type(e).__name__}: {e}"

        try:
            if device_index is None:
                info = self._pa.get_default_input_device_info()
                device_index = int(info["index"])
            else:
                info = self._pa.get_device_info_by_index(int(device_index))

            name = str(info.get("name", "?"))

            # 设备真的支持 16k 单声道 int16 吗。不支持就别开 ——
            # 开了也会得到被系统重采样的音频（而 silero 是按 16k 训练的），
            # 或者直接抛一个看不懂的 portaudio 错误。
            try:
                supported = self._pa.is_format_supported(
                    SAMPLE_RATE,
                    input_device=device_index,
                    input_channels=CHANNELS,
                    input_format=self._pa.get_format_from_width(2),
                )
            except Exception as e:
                self._pa.terminate()
                self._pa = None
                return None, (
                    f"设备 {device_index}（{name}）不支持 {SAMPLE_RATE}Hz 单声道: {e}"
                )
            if not supported:
                self._pa.terminate()
                self._pa = None
                return None, f"设备 {device_index}（{name}）不支持 16kHz 单声道"

            stream = self._pa.open(
                format=self._pa.get_format_from_width(2),   # 16 bit
                channels=CHANNELS,
                rate=SAMPLE_RATE,
                input=True,
                input_device_index=device_index,
                frames_per_buffer=CHUNK,
            )
            return (stream, name), device_index

        except Exception as e:
            # 打不开也要把 PyAudio 收掉，否则下一次重连会多一个实例
            if self._pa is not None:
                try:
                    self._pa.terminate()
                except Exception:
                    pass
                self._pa = None
            return None, f"无法打开麦克风 {device_index}: {type(e).__name__}: {e}"

    # ─────────────── 读取线程 ───────────────

    def _read_loop(self):
        import numpy as np

        backoff_step = 0
        # 注意：这里**不**置 LIVE —— start() 已经置过了，
        # 重复置会让「刚拿到租约就读状态」出现竞态窗口。见 start() 里的说明。

        while not self._stop_event.is_set():
            stream = self._stream
            if stream is None:
                break

            try:
                # exception_on_overflow=False：输入溢出（我们处理慢了）时
                # 返回短缓冲而不是抛异常。丢一帧远好过整个线程崩掉。
                raw = stream.read(CHUNK, exception_on_overflow=False)
            except Exception:
                raw = None

            if not raw or len(raw) < CHUNK * 2:
                # 短读/读失败。注意**不能**把短的那截当一帧交出去 ——
                # 那会让下游看到一个不满 512 点的 chunk，而 silero 对它
                # 不会报错、只会算出垃圾概率（见 CHUNK 的说明）。
                self._read_failures += 1
                if self._read_failures >= READ_FAIL_LIMIT:
                    self._set_state(LOST, "麦克风连续读取失败，已断开")
                    self._release()

                    delay = RECONNECT_BACKOFF[min(backoff_step, len(RECONNECT_BACKOFF) - 1)]
                    backoff_step += 1
                    if self._stop_event.wait(delay):
                        break

                    opened, result = self._open_device(self._device_index)
                    if opened is None:
                        continue
                    self._stream, self._device_name = opened
                    self._device_index = result
                    self._read_failures = 0

                    if self._lost_at:
                        gap = time.time() - self._lost_at
                        self._set_state(LIVE, f"麦克风已恢复，中断 {gap:.0f} 秒")
                    else:
                        self._set_state(LIVE, "麦克风已恢复")
                    backoff_step = 0
                continue

            # ★ 不做任何 sleep —— read() 自己就是节拍器。见文件头。
            self._read_failures = 0
            pcm = np.frombuffer(raw, dtype="<i2")   # 只读视图，各租约共享这一份 bytes
            self._chunks_read += 1
            self._last_chunk_at = time.time()

            with self._leases_lock:
                leases = list(self._leases.values())
            for lease in leases:
                lease._offer(pcm)

        self._set_state(STOPPED, "读取线程已退出")

    # ─────────────── 设备枚举（给 diag 用）───────────────

    @staticmethod
    def list_devices():
        """列出所有输入设备。**会创建 PyAudio 实例，别在 check() 里调。**

        返回 [{index, name, host_api, channels, default_rate, is_default,
              looks_like_loopback, supports_16k_mono}]

        ★ `host_api` 这一列不能少：这台机器上「麦克风阵列 (Realtek(R) Audio)」
        在设备表里出现了**五次**（idx 1/5/9/10），因为同一个物理设备被
        MME / DirectSound / WASAPI / WDM-KS 四套 API 各暴露了一遍，
        标称采样率还不一样（44100 / 48000）。
        不显示 API 的话，用户面对五个同名设备根本无从选起。
        """
        pa_mod = _load_pyaudio()
        pa = pa_mod.PyAudio()
        try:
            default_index = None
            with contextlib.suppress(Exception):
                default_index = int(pa.get_default_input_device_info()["index"])

            # host API 名字表（索引 → 名字）
            api_names = {}
            for a in range(pa.get_host_api_count()):
                with contextlib.suppress(Exception):
                    api_names[a] = str(pa.get_host_api_info_by_index(a)["name"])

            out = []
            for i in range(pa.get_device_count()):
                with contextlib.suppress(Exception):
                    info = pa.get_device_info_by_index(i)
                    if int(info.get("maxInputChannels", 0)) <= 0:
                        continue    # 纯输出设备
                    name = str(info.get("name", "?"))

                    # 真的能开 16k 单声道吗 —— 不能开的话选了也白选
                    try:
                        ok16 = bool(pa.is_format_supported(
                            SAMPLE_RATE,
                            input_device=i,
                            input_channels=CHANNELS,
                            input_format=pa.get_format_from_width(2),
                        ))
                    except Exception:
                        ok16 = False

                    out.append({
                        "index": i,
                        "name": name,
                        "host_api": api_names.get(int(info.get("hostApi", -1)), "?"),
                        "channels": int(info.get("maxInputChannels", 0)),
                        "default_rate": int(info.get("defaultSampleRate", 0)),
                        "is_default": i == default_index,
                        "looks_like_loopback": _looks_like_loopback(name),
                        "supports_16k_mono": ok16,
                    })
            return out
        finally:
            pa.terminate()


#: 环回设备的名字里常见这些词。命中不代表一定是，只代表**要人去确认**。
#:
#: ★ 2026-09-13 实测补上了「扬声器 / speaker」这一类 —— 原词表只有
#:   「立体声混音」，漏掉了这台机器上真实存在的两个：
#:     idx 13  电脑扬声器 (Realtek HD Audio 2nd output with HAP)
#:     idx 18  电脑扬声器 (Realtek HD Audio output with HAP)
#:   **输出设备出现在输入列表里，在 WASAPI 里就是环回端点** —— 它录的是扬声器
#:   放出来的声音，和「立体声混音」是同一回事，危险性完全相同。
#:   漏掉它的后果是「程序一切正常但永远听不到人说话」，静默、极难排查。
#:
#: ★ 词表**故意不含**「耳机 / headphone / output」：
#:   这台机器上 idx 21 是 AirPods 的免手持麦克风（`耳机 (…Hands-Free…AirPods Pro)`），
#:   名字里带「耳机」但它是**真麦克风**，标成环回就是误报。
#:   「output」也太宽。判断依据是「**输出设备的典型名字**出现在了输入列表里」，
#:   而扬声器/speaker 才是那个名字。宁可漏报也不能误报 —— 误报会让用户
#:   对一个正常的麦克风失去信任，而漏报只是回到原来的状态。
_LOOPBACK_WORDS = (
    "立体声混音", "stereo mix", "what u hear", "loopback", "wave out",
    "monitor of", "监视器",
    "扬声器", "speaker",
)


def _looks_like_loopback(name):
    low = name.lower()
    return any(w in low for w in _LOOPBACK_WORDS)


def _default_transition_handler(from_state, to_state, detail):
    """默认的迁移处理：写一条事件进记忆

    只在**状态迁移**时调用 —— 麦克风拔了十分钟，记忆里应该是一条「断了」，
    不是几千条。故障被记成刷屏，等于没记。（与 camera 同一条规矩。）
    """
    try:
        from src.memory.store import store
    except Exception:
        return

    if to_state == LOST:
        store.log_event(
            "microphone_issue",
            detail=detail or "麦克风读取失败",
            level="warning",
            extra={"from": from_state},
        )
    elif from_state == LOST and to_state == LIVE:
        store.log_event("system_event", detail=detail or "麦克风已恢复", level="info")


#: 全进程唯一实例
microphone = MicrophoneService()
