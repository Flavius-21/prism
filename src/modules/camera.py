"""摄像头单例 - 全进程唯一直接碰摄像头设备的地方

为什么必须是单例 —— **理由不是「摄像头是独占设备」**：
    那条说法实测是错的。Windows 的 DirectShow 默认不强制独占，两个进程
    能同时打开同一个摄像头并各自拿到帧（验过：模块持有期间外部进程照样
    打开成功）。所以单例防不住别的程序来抢，也不该拿这个当理由。

    真正的理由在**进程内部**：原来 sensor_tools 的 camera_snapshot /
    motion_detect 各自 `cv2.VideoCapture()` 再 `release()`，和常驻的视觉
    模块抢的是同一个进程里的同一个设备句柄 —— 那才会互相打断，表现是
    间歇性的「摄像头读取失败」，且谁先谁后要看时序，极难复现。

    把设备收进一个服务，进程内其他人一律向它要帧，这条路径就只有一个。
    顺带拿到两个好处：一次解码供多方复用、一次编码供多个浏览器标签复用。

两个设计要点，都是踩过才知道的：

1. **reader 线程必须持续排空**
   UVC 摄像头的驱动缓冲是环形队列，不持续读的话，拿到的是几秒前的旧帧。
   用户举手挥一下，屏幕上要过一会儿才动 —— 这种「延迟」其实不是延迟，
   是喂进去的是陈年帧。所以线程只做 `cap.read()` 然后丢掉，保持队列新鲜。

2. **get_frame() 内部一定 frame.copy()**
   OpenCV 的 `read()` 返回的 buffer 会被**下一次 read() 原地覆写**。
   忘记 copy 的话，调用方手里那个数组的内容会在它背后被改掉 ——
   表现是撕裂画面或「幽灵人脸」（上半张是新的、下半张是旧的），
   间歇性、只在时序刚好时出现，是最难查的那类 bug。

一次解码、一次编码：
    摄像头采集 30fps，但推理只要 5fps，网页要的是 MJPEG。
    JPEG 编码（1280x720 约 12-20ms）是这里真正的 CPU 成本，不是读取 ——
    30fps 下每帧预算 33ms，编码就吃掉一半，所以这一项必须盯住。
    编码结果按 seq 缓存 —— 新帧才编一次，N 个浏览器标签复用同一份 bytes；
    没人看的时候干脆不编。
"""

import threading
import time
from contextlib import contextmanager

from src.paths import MODELS_DIR  # noqa: F401  (触发 _divert_caches，必须在 cv2 之前)
from src.paths import ensure_dirs

# ─────────────── 状态 ───────────────

STOPPED = "stopped"   # 没在跑，设备已释放
LIVE = "live"         # 正常出帧
LOST = "lost"         # 在跑但读不到帧，正在退避重连

#: 连续读失败多少次才判定断开。约 0.33 秒 @30fps。
#: 单帧丢失很常见（USB 抖动、曝光调整），不该触发状态迁移。
#: 跟着帧率一起调：这个数乘以帧间隔才是「判定的真实时长」，
#: 帧率翻倍而它不动的话，判定会从 0.7 秒悄悄缩到 0.33 秒。
READ_FAIL_LIMIT = 10

#: 重连退避序列（秒）。越往后等得越久，避免设备真被拔了时空转。
RECONNECT_BACKOFF = (1, 2, 5, 30)

#: 30fps 是**实测**值不是拍脑袋：这台摄像头 720p 稳定 29.5fps
#: （scripts/diag_camera_fps.py）。原来是 15 —— 那是软件循环自己限的速，
#: 摄像头本来就能给 30，白白丢了一半流畅度。
DEFAULT_FPS = 30

#: Windows 上 time.sleep 的**实际**粒度：约 15.6ms（系统计时器刻度）。
#: 睡 1ms 也会变成 15.6ms。实测依据见下面 _read_loop 的节流处。
SLEEP_TICK = 0.015
DEFAULT_SIZE = (1280, 720)   # 方案定的：影像要占版面主角，4:3 填不满宽屏
FALLBACK_SIZE = (640, 480)   # 720p 不支持时回落


def _load_cv2():
    """惰性 import cv2

    顶层绝不 import cv2 —— 否则「没装视觉依赖」会让整个模块无法加载，
    连带把只需要麦克风的工具一起拖垮（这是原有代码的毛病，见 sensor_tools）。
    """
    import cv2
    return cv2


# ─────────────── 状态迁移的处理 ───────────────

def _default_transition_handler(from_state, to_state, detail):
    """默认的迁移处理：写一条事件进记忆

    只在**状态迁移**时调用，不在每次读失败时调用 —— 摄像头拔了十分钟，
    记忆里应该是一条「断了」，不是六百条。故障被记成刷屏，等于没记。
    """
    try:
        from src.memory.store import store
    except Exception:
        return  # 记忆层不可用不该让摄像头线程挂掉

    if to_state == LOST:
        store.log_event(
            "camera_issue",
            detail=detail or "摄像头读取失败",
            level="warning",
            extra={"from": from_state},
        )
    elif from_state == LOST and to_state == LIVE:
        store.log_event("system_event", detail=detail or "摄像头已恢复", level="info")


class CameraService:
    """摄像头服务。全进程一个实例（见文件末尾的 camera）。"""

    def __init__(self, on_transition=None):
        self._on_transition = on_transition or _default_transition_handler

        # 生命周期
        self._thread = None
        self._stop_event = threading.Event()
        self._lifecycle_lock = threading.Lock()   # 保护 start/stop 不并发

        # 帧槽：读线程写，其他线程读
        self._frame_lock = threading.Lock()
        self._frame = None
        self._seq = 0

        # JPEG 缓存：按 seq 复用
        self._jpeg_lock = threading.Lock()
        self._jpeg = None
        self._jpeg_seq = -1

        # 观看者计数：为 0 时跳过编码
        self._subscribers = 0

        # JPEG 编码线程（与读线程分开，理由见 _encode_loop）
        self._encoder = None
        self._encode_wake = threading.Event()

        # 设备与状态
        self._cap = None
        self._index = 0
        self._size = FALLBACK_SIZE
        self._state = STOPPED
        self._state_lock = threading.Lock()
        self._started_at = None
        self._lost_at = None
        self._last_frame_at = None
        self._fps = 0.0
        self._read_failures = 0

        # 一次性借用（服务没跑时给 sensor_tools 用），防止两个借用者同时开设备
        self._borrow_lock = threading.Lock()

    # ─────────────── 状态查询 ───────────────

    @property
    def state(self):
        with self._state_lock:
            return self._state

    @property
    def running(self):
        return self.state != STOPPED

    @property
    def seq(self):
        with self._frame_lock:
            return self._seq

    def status(self):
        """给工具和网页看的当前状态"""
        with self._state_lock:
            state = self._state
            lost_at = self._lost_at
        with self._frame_lock:
            seq, has_frame = self._seq, self._frame is not None
        return {
            "state": state,
            "running": state != STOPPED,
            "index": self._index,
            "resolution": list(self._size),
            "fps": round(self._fps, 1),
            "seq": seq,
            "has_frame": has_frame,
            "subscribers": self._subscribers,
            "lost_seconds": (
                round(time.time() - lost_at, 1) if lost_at and state == LOST else 0
            ),
        }

    def _set_state(self, to_state, detail=""):
        """状态迁移。只有真的变了才通知，这是去重的关键。"""
        with self._state_lock:
            from_state = self._state
            if from_state == to_state:
                return False
            self._state = to_state
            if to_state == LOST:
                self._lost_at = time.time()
            elif to_state == LIVE:
                self._lost_at = None

        # 通知放在锁外：处理器会写数据库，不该占着状态锁
        try:
            self._on_transition(from_state, to_state, detail)
        except Exception as e:
            print(f"  ⚠️  摄像头状态处理出错: {type(e).__name__}: {e}")
        return True

    # ─────────────── 打开 / 关闭设备 ───────────────

    def _open_device(self, index, size, fps=None):
        """打开摄像头并尽量设成目标分辨率与帧率。返回 (cap, 实际size) 或 (None, 原因)"""
        cv2 = _load_cv2()

        # Windows 上 CAP_DSHOW 比默认的 MSMF 打开快，且不会在设备被占时挂起几十秒
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)   # 回落默认后端

        if not cap.isOpened():
            cap.release()
            return None, f"无法打开摄像头 {index}"

        # 缓冲设 1：驱动别替我们排队，我们要的是「现在」
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        width, height = size
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        # 帧率必须**显式设**，不能靠驱动默认。2026-09-13 实测
        # （scripts/diag_camera_fps.py）：不设时有一组配置直接读不到帧，
        # 设成 30 后 720p 稳定拿到 29.5fps。
        #
        # 顺带实测否掉了一个想当然的优化：**不要试图改 FOURCC 提速**。
        # 常见说法是「YUY2 未压缩占带宽、换 MJPG 才能 720p@30」——
        # 但这台机器上六种组合（MJPG/YUY2/不设 × 要30/不限）读回来的
        # FOURCC **全都是 YUY2**，驱动根本不理会这个请求。那台摄像头
        # 在 YUY2 下本来就能跑满 30，加这段只是死代码。
        if fps:
            cap.set(cv2.CAP_PROP_FPS, int(fps))

        # 摄像头不一定听劝，读回真实值。720p 不支持时这里会看到 640x480
        real_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or width
        real_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or height

        return cap, (real_w, real_h)

    # ─────────────── 启停 ───────────────

    def start(self, index=0, size=DEFAULT_SIZE, fps=DEFAULT_FPS):
        """启动常驻采集。返回 (ok, message)"""
        ensure_dirs()
        with self._lifecycle_lock:
            if self._thread and self._thread.is_alive():
                return True, "摄像头已在运行"

            cap, result = self._open_device(index, size, fps)
            if cap is None:
                # 打不开也要记一条，否则用户只会看到「没反应」
                self._set_state(LOST, result)
                return False, result

            real_size = result
            self._cap = cap
            self._index = index
            self._size = real_size
            self._seq = 0
            self._read_failures = 0
            self._stop_event.clear()
            self._started_at = time.time()
            self._target_fps = max(1, int(fps))

            self._thread = threading.Thread(
                target=self._read_loop, name="camera-reader", daemon=True
            )
            self._thread.start()

            self._encode_wake.clear()
            self._encoder = threading.Thread(
                target=self._encode_loop, name="camera-encoder", daemon=True
            )
            self._encoder.start()

            degraded = real_size != tuple(size)
            msg = f"摄像头 {index} 已启动，{real_size[0]}x{real_size[1]}"
            if degraded:
                msg += f"（{size[0]}x{size[1]} 不被支持，已回落）"
            return True, msg

    def stop(self, timeout=5.0):
        """停止并**真正释放设备**。返回 (ok, message)

        「真正释放」的判据不是状态字段变成 stopped，而是**外部进程能重新打开摄像头**。
        所以这里必须 join 掉线程再 release，不能只 set 个标志就返回 ——
        release 之后线程若还在 read，会读到已释放的句柄。
        """
        with self._lifecycle_lock:
            if self._thread is None or not self._thread.is_alive():
                self._release()
                self._set_state(STOPPED)
                return True, "摄像头未运行"

            self._stop_event.set()
            self._thread.join(timeout=timeout)
            alive = self._thread.is_alive()
            self._thread = None

            # 编码线程也要收，否则 stop 之后它还会抱着最后一帧编一次
            if self._encoder is not None:
                self._encode_wake.set()     # 别让它在 0.5s 超时上白等
                self._encoder.join(timeout=timeout)
                self._encoder = None

            self._release()

            with self._frame_lock:
                self._frame = None
            with self._jpeg_lock:
                self._jpeg = None
                self._jpeg_seq = -1

            self._set_state(STOPPED)
            if alive:
                return False, f"读取线程 {timeout}s 内未退出，设备可能仍被占用"
            return True, "摄像头已停止，设备已释放"

    def _release(self):
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    # ─────────────── 读取线程 ───────────────

    def _read_loop(self):
        cv2 = _load_cv2()
        interval = 1.0 / self._target_fps
        window = []          # 最近若干帧的时间戳，用来算实际 fps
        backoff_step = 0

        self._set_state(LIVE, "摄像头已启动")

        while not self._stop_event.is_set():
            t0 = time.monotonic()

            cap = self._cap
            if cap is None:
                break

            try:
                ret, frame = cap.read()
            except Exception:
                ret, frame = False, None

            if not ret or frame is None:
                self._read_failures += 1
                if self._read_failures >= READ_FAIL_LIMIT:
                    # 判定断开 —— 只记这一次，后面重连期间不再记
                    self._set_state(LOST, "摄像头连续读取失败，已断开")
                    self._release()

                    # 退避重连
                    delay = RECONNECT_BACKOFF[min(backoff_step, len(RECONNECT_BACKOFF) - 1)]
                    backoff_step += 1
                    if self._stop_event.wait(delay):
                        break

                    # 重连也要带上帧率 —— 断开前设过的东西，重开后不会自动恢复，
                    # 漏了这个参数就会「一断回到 15fps」且没有任何提示
                    cap, result = self._open_device(
                        self._index, self._size, self._target_fps
                    )
                    if cap is None:
                        continue      # 还是打不开，下一轮继续退避
                    self._cap = cap
                    self._read_failures = 0

                    if self._lost_at:
                        gap = time.time() - self._lost_at
                        self._set_state(LIVE, f"摄像头已恢复，中断 {gap:.0f} 秒")
                    else:
                        self._set_state(LIVE, "摄像头已恢复")
                    backoff_step = 0
                    window.clear()
                else:
                    time.sleep(0.01)
                continue

            # 读成功
            if self._read_failures:
                self._read_failures = 0

            now = time.time()
            with self._frame_lock:
                # copy() 不能省：read() 的 buffer 会被下一次 read() 原地覆写，
                # 不 copy 的话调用方手里的画面会在它背后被改掉
                self._frame = frame.copy()
                self._seq += 1
                seq = self._seq
            self._last_frame_at = now

            # 有人在看才叫编码线程干活。这里**只叫醒、不编码** ——
            # 编一张 720p 要 12-20ms，而 30fps 的帧预算只有 33ms，
            # 串在读线程里就是「读 33ms + 编 15ms」≈ 20fps（实测数据见
            # _encode_loop）。注意这也让读线程的节流算得准：elapsed 里
            # 不再混进编码时间
            if self._subscribers > 0:
                self._encode_wake.set()

            # fps 统计
            window.append(now)
            if len(window) > 30:
                del window[0]
            if len(window) >= 2:
                span = window[-1] - window[0]
                if span > 0:
                    self._fps = (len(window) - 1) / span

            # 按目标帧率节流 —— 但**差得少就别睡**。
            #
            # 2026-09-13 实测（scripts/diag_camera_read_timing.py）：
            # 设了 FPS=30 之后，cap.read() 自己阻塞到下一帧，耗时中位 32.1ms，
            # 而 interval 是 33.3ms —— 差的 1.2ms 一睡就被抬成 15.6ms
            # （SLEEP_TICK），循环周期变成 48ms，帧率从 30 掉到 20。
            # 实测现象是**双峰**：19.9fps / 29.2fps 之间跳，正是「read 偶尔
            # 慢过 33.3ms 就跳过 sleep」造成的。修掉之后回到 ~30fps。
            #
            # 差得少不睡的代价：提前一两毫秒发帧，驱动下一轮自己会把节奏拉回来
            # （read 会阻塞）。所以早发无害，而睡那一下的代价是实打实的。
            remaining = interval - (time.monotonic() - t0)
            if remaining > SLEEP_TICK:
                time.sleep(remaining)

        # 走到这里说明循环退了：或是 stop_event 被置位（stop() 自己会设状态），
        # 或是 cap 没了。补一次状态，保证不会停在 LIVE 上骗人。
        self._set_state(STOPPED, "读取线程已退出")

    def _encode_loop(self):
        """JPEG 编码线程 —— 把编码从读线程里拆出来，两者并行

        为什么必须分线程（2026-09-13 实测，scripts/diag_web_stream_fps.py）：

            无人观看时采集      29.7 fps
            有人在看时产出      19.9-22.9 fps     ← 一有人看就掉
            网页实际收到        20.0-23.6 fps

        根因不是摄像头也不是网络：cv2.imencode 编一张 1280x720 要 12-20ms，
        而 30fps 每帧只有 33ms 预算，读帧本身又要等驱动约 33ms。串在一个
        线程里就是「读 33ms + 编 15ms ≈ 48ms/帧」→ 约 20fps。
        **只有人看的时候才掉帧**，这个现象极具迷惑性：不接观看者测永远是满的。

        ★ 编码在**锁外**做。拿到的 frame 是读线程 copy 出来的快照，而读线程
        只会整体换新对象、从不在原地改它（见 get_frame 的说明），所以锁外
        用它安全。若改成持 _frame_lock 编码，读线程会被卡住 15ms ——
        等于把刚拆开的串行又原样接回去。
        """
        last_encoded = -1

        while not self._stop_event.is_set():
            # 带超时地等：没人看的时候不用每帧空转，但 0.5s 醒一次
            # 保证 stop() 之外的情况也能自己恢复
            self._encode_wake.wait(0.5)
            self._encode_wake.clear()
            if self._stop_event.is_set():
                break
            if self._subscribers <= 0:
                continue      # 没人看就不编 —— 这是最贵的 CPU 开销

            with self._frame_lock:
                seq = self._seq
                frame = self._frame

            # 编不过来时自然只编最新那张、丢掉中间帧：宁可少几帧，
            # 也不要让积压的旧帧延迟发出去
            if frame is None or seq == last_encoded:
                continue

            self._encode_jpeg(seq, frame)
            last_encoded = seq

    def _encode_jpeg(self, seq, frame):
        cv2 = _load_cv2()
        try:
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        except Exception:
            return
        if not ok:
            return
        with self._jpeg_lock:
            self._jpeg = buf.tobytes()
            self._jpeg_seq = seq

    # ─────────────── 取帧 ───────────────

    def get_frame(self):
        """取最新一帧。返回 (seq, frame) 或 (None, None)

        返回的 frame 是**副本**，调用方可以随便改、随便留着，不会被覆写。
        """
        with self._frame_lock:
            if self._frame is None:
                return None, None
            return self._seq, self._frame.copy()

    def get_jpeg(self):
        """取最新一帧的 JPEG 编码。返回 (seq, bytes) 或 (None, None)

        同一个 seq 只会编码一次，多个观看者复用同一份 bytes。
        """
        with self._jpeg_lock:
            if self._jpeg is None:
                return None, None
            return self._jpeg_seq, self._jpeg

    def wait_for_seq(self, target_seq, timeout=5.0):
        """等到帧序号达到 target_seq。返回 (seq, frame) 或 (None, None)

        给「间隔取两帧比较」这类需求用。比 `time.sleep(1)` 再 read() 好在两点：
        - 不阻塞固定时长，帧够了立刻返回
        - 拿到的一定是两个**不同的**序号，不会是同一帧的两份副本
          （sleep 完再 read 有可能读到的还是同一帧，尤其帧率不稳时）
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            seq, frame = self.get_frame()
            if seq is not None and seq >= target_seq:
                return seq, frame
            time.sleep(0.01)
        return self.get_frame()

    def wait_for_frame(self, after_seq, timeout=5.0):
        """等到出现比 after_seq 更新的帧。返回 (seq, frame) 或 (None, None)"""
        if after_seq is None:
            return self.wait_for_seq(0, timeout)
        return self.wait_for_seq(after_seq + 1, timeout)

    # ─────────────── 观看者计数 ───────────────

    def add_subscriber(self):
        self._subscribers += 1
        # 立刻叫醒编码线程：否则第一个观看者要干等到下一帧才拿到第一张图
        self._encode_wake.set()
        return self._subscribers

    def remove_subscriber(self):
        self._subscribers = max(0, self._subscribers - 1)
        return self._subscribers

    # ─────────────── 占位图 ───────────────

    def placeholder_jpeg(self, text="NO SIGNAL"):
        """生成一张占位图。摄像头断线时网页不该报错或白屏。"""
        cv2 = _load_cv2()
        import numpy as np

        w, h = self._size
        img = np.full((h, w, 3), 8, dtype="uint8")   # 近黑底，贴合 POI 配色
        # 网格
        for x in range(0, w, 40):
            cv2.line(img, (x, 0), (x, h), (28, 34, 40), 1)
        for y in range(0, h, 40):
            cv2.line(img, (0, y), (w, y), (28, 34, 40), 1)
        cv2.putText(img, text, (int(w * 0.5) - 90, int(h * 0.5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
        ok, buf = cv2.imencode(".jpg", img)
        return buf.tobytes() if ok else b""

    # ─────────────── 一次性借用（服务没跑时）───────────────

    @contextmanager
    def borrow(self, index=0):
        """临时借用摄像头：惰性打开，用完就关。

        用途：视觉模块**关着**的时候，用户说「拍张照」仍然要能工作。
        所以不能强制一切都依赖常驻服务。

        安全性来自两点：
          1. 服务在跑时直接让调用方走 get_frame()，不进这里（见 sensor_tools）
          2. _borrow_lock 保证同一时刻只有一个借用者，不会自己和自己抢

        产物是 (seq, frame) 语义的 (0, frame)，与常驻模式形状一致。
        """
        cv2 = _load_cv2()
        with self._borrow_lock:
            cap, result = self._open_device(index, self._size)
            if cap is None:
                yield None
                return
            try:
                ret, frame = cap.read()
                # 借来的设备也走同一条 copy 规则，行为一致
                yield frame.copy() if ret and frame is not None else None
            finally:
                cap.release()


#: 全进程唯一实例
camera = CameraService()
