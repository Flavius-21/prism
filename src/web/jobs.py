"""后台作业 + 轮询 —— 一个槽位，**同时只跑一件事**

## 为什么需要它

录一遍声纹要十几秒，采一次脸要一两秒，而这两件事都必须**先给用户看到
提示**（"请念这句话" / "请正对镜头"）再开始。同步接口只能等它跑完才回话，
那期间网页上没有任何"正在做"的迹象 —— 用户会以为按钮坏了，然后再点一次。
所以是"作业 + 轮询"：起一个后台线程，网页每 2 秒拉一次进度。

## 为什么没和 `src/web/app.py` 里那份合并

`app.py` 里已经有一套同形状的东西（`_VOICE_JOB_LOCK` / `voice_jobs` /
`_voice_job_snapshot` / `_voice_job_log` / `_start_voice_job`）。**这里是第二份。**

不合并的理由，逐条可查：

1. **那一份的 worker 是写死的**（`_voice_job_main` 里直接读 `hearing` 与
   `microphone` 两个**进程内单例**）。这一份的 worker 是**参数传进来的**。
   要合并就得把那个单例依赖也参数化 —— 那是在改 agent 的声纹录入路径。
2. **agent 的那条路径至今没在真实硬件上跑过**（`CLAUDE.md` 的「听觉模块人工
   验收清单 23–33 条」还挂着）。为了一个新程序的整洁去动一条没验过的路径，
   风险方向是反的。
3. `scripts/test_web.py` 直接引用那一份的**名字**
   （`web_app._VOICE_JOB_LOCK` / `web_app.voice_jobs` / `_voice_job_snapshot`）。
   改名或改结构，就会在测试里制造一批与本任务无关的改动。

⇒ 所以这里**只重写了纯机制**（锁、序号、快照、日志尾、一次一个）。
**没有一行策略**（"麦克风租约怎么借"、"用哪个 embedder"、"结果怎么措辞"）
被抄过来 —— 它们全在调用方传进来的 `work` 里。

⚠️ 将来如果有人在**能重新做一遍硬件验收**的前提下合并这两份，
   那是一个好改动。在那之前，两份的差别要有意识地看着。
"""

import threading
import time

#: 进度里最多留几行。网页每 2 秒拉一次，只追加不推送，所以不裁的话
#: 一个跑了很久的作业会把内存撑起来；裁掉的是**最早的**那些行。
MAX_PROGRESS_LINES = 60


class JobSlot:
    """一个"同时只跑一件事"的作业槽。

    线程安全。`start()` 在别的作业还跑着时**拒绝**（返回 False），
    而不是排队或抢占 —— 用户点第二次时该看到的是"正在录，等它跑完"，
    不是两个线程同时抢同一个麦克风/摄像头。
    """

    def __init__(self, what="作业"):
        self._what = what
        self._lock = threading.Lock()
        self._seq = 0
        self._current = None

    # ─────────────── 读 ───────────────

    def snapshot(self):
        """当前作业的一份**拷贝**。没有作业时 None。

        ★ 必须拷贝：作业线程在跑的时候会往 `progress` 里追加，而这里返回的
          dict 要被 json 序列化 —— 边序列化边追加会撞出
          `RuntimeError: dictionary changed size`。这是实测撞过的，
          不是理论担心（`app.py` 那边同一句话）。
        """
        with self._lock:
            job = self._current
            if not job:
                return None
            snap = dict(job)
            snap["progress"] = list(job.get("progress") or [])
            return snap

    @property
    def running(self):
        with self._lock:
            return bool(self._current and self._current.get("state") == "running")

    # ─────────────── 写 ───────────────

    def start(self, label, work, *, name=None, kind=None):
        """起一个作业。返回 `(ok, 作业快照或一句拒绝的话)`。

        Args:
            label: 给人看的名字（"录入声纹"），会出现在"正在…"那句话里
            work: `work(job, log)`，在后台线程里跑。
                  `log(文本)` 往进度里追加一行；**不要**直接写 `job["progress"]`
                  （那会绕过锁）。抛出的异常会被接住并记进 `job["message"]`，
                  所以 `work` 里不必写 try。
            name: 这一趟是关于谁的（可能为 None）
            kind: 机器认的那种名（`"face"` / `"voice"`），**和 label 分开**。
                  ★ 为什么不复用 label：label 是**给人看的**，改一次措辞
                    （「录入声纹」→「录制声纹」）网页上那条"要不要显示要念的
                    句子"的判断就会**静默失效** —— 而它失效的样子是
                    "句子不出现了"，与"这次不用念"看起来一模一样。
                    机器判据和给人看的字不能是同一个东西，本项目为这条
                    付过学费（`config-key-must-be-in-defaults`）。
        """
        with self._lock:
            cur = self._current
            if cur and cur.get("state") == "running":
                return False, (f"正在{cur.get('label')}，"
                               f"等它跑完再试")
            self._seq += 1
            seq = self._seq
            job = {
                "label": label,
                "name": name,
                # ★ 机器判据，**和 label 分开两码事**（理由见上面 Args）。
                #   网页拿它决定"这块要不要显示"：只有录声纹才要念句子，
                #   采脸不用。
                "kind": kind,
                # ★ 每次作业一个**新序号**。调用方拿它给麦克风租约起不同的
                #   owner 名 —— `microphone.lease()` 对同一个 owner 是幂等的
                #   （返回同一份租约），那是为了防"模块被 start 两次"。
                #   上一次的租约万一没关干净，复用同一个 owner 名会让下一次
                #   拿到一份**死租约**：永远读不到数据，也不报错。
                "seq": seq,
                "state": "running",
                "progress": [],
                "message": "",
                "started_at": time.time(),
                "finished_at": None,
            }
            self._current = job

        t = threading.Thread(target=self._main, args=(job, work),
                             name=f"enroll-job-{seq}", daemon=True)
        t.start()
        return True, self.snapshot()

    def _main(self, job, work):
        def log(text):
            self.log(job, text)

        try:
            work(job, log)
        except Exception as e:                                      # noqa: BLE001
            # 作业线程里的异常**必须**落进 job["message"]：它是后台线程，
            # 逃出去只会打到 stderr（在这里=启动器的终端），而用户盯着的是
            # 网页 —— 网页会永远停在"正在…"，不报错也不结束。
            with self._lock:
                job["state"] = "error"
                job["message"] = f"{type(e).__name__}: {e}"
        finally:
            with self._lock:
                job["finished_at"] = time.time()

    def log(self, job, text):
        """往进度里写一行。"""
        with self._lock:
            lines = job.setdefault("progress", [])
            lines.append(str(text))
            del lines[:-MAX_PROGRESS_LINES]

    def finish(self, job, state, message, **extra):
        """`work` 收尾时调：记状态 + 一句话，可选再带几个字段给网页用。"""
        with self._lock:
            job["state"] = state
            job["message"] = message
            for k, v in extra.items():
                job[k] = v

    def clear(self):
        """把槽位清空。**给测试和"关掉作业面板"用**，正常路径不需要。"""
        with self._lock:
            self._current = None
