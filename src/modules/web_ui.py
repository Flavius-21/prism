"""Web 界面模块 - 把 uvicorn 包成一个可开关的模块

## 绑定地址是硬编码的 127.0.0.1，不是配置项

这是**用户房间里的摄像头画面**。绑到 0.0.0.0 意味着同一个 Wi-Fi 下的
任何人都能打开看到实时影像 —— 而且不会有任何提示。

做成配置项的风险是：某天为了「手机上也能看」改成 0.0.0.0，然后忘了改回来。
所以这里不给这个选项。真要远程访问，正确做法是走 SSH 隧道或 VPN，
而不是把画面直接挂到局域网上。

## 端口释放的硬证据

「真正释放资源」的判据不是 uvicorn 对象上某个字段变成了 False，
而是**socket 能被重新 bind**。所以 test_modules 里会真的去 bind 一次。
"""

import socket
import threading
import time

from src.modules.base import Module

#: 硬编码，不暴露成配置（见文件头）
BIND_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


def port_in_use(host, port):
    """端口是否被占用。给测试当「真的释放了」的判据用"""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((host, port))
        return False
    except OSError:
        return True
    finally:
        s.close()


class WebModule(Module):
    """POI 风格网页界面。依赖 vision 模块（要有人脸才有东西可显示）"""

    name = "web"
    description = "POI 风格网页界面（影像 + 提问边栏）"
    default_enabled = False
    #: 不依赖 vision：视觉关着时界面依然打开，显示占位图和历史
    depends_on = ()

    def __init__(self):
        self._server = None
        self._thread = None
        self._port = DEFAULT_PORT
        self._started_at = None
        self._last_error = None

    # ─────────────── 依赖 ───────────────

    @staticmethod
    def check():
        """只查包在不在，不 import —— uvicorn/fastapi 的 import 有几百毫秒"""
        import importlib.util

        missing = [
            pkg for pkg, mod in (("fastapi", "fastapi"), ("uvicorn", "uvicorn"))
            if importlib.util.find_spec(mod) is None
        ]
        if missing:
            return False, "缺少依赖: " + "、".join(missing) + "（pip install fastapi uvicorn）"
        return True, "就绪"

    # ─────────────── 启停 ───────────────

    def start(self, port=None, **kwargs):
        if self.running:
            return True, f"网页界面已在运行 http://{BIND_HOST}:{self._port}"

        ok, msg = self.check()
        if not ok:
            self._last_error = msg
            return False, msg

        self._port = int(port or DEFAULT_PORT)

        # 端口被占时 give a 清楚的说明，而不是让 uvicorn 抛一个
        # 埋在日志里的 OSError（uvicorn 的日志在我们的 REPL 里是压掉的）
        if port_in_use(BIND_HOST, self._port):
            self._last_error = (
                f"端口 {self._port} 已被占用。可能是上一次没退干净，"
                f"或另一个程序在用。换个端口即可。"
            )
            return False, self._last_error

        import uvicorn

        from src.web.app import app

        config = uvicorn.Config(
            app,
            host=BIND_HOST,          # 硬编码，见文件头
            port=self._port,
            log_level="warning",
            # access log 会把 REPL 的提示符打碎 —— 每来一个请求就插一行，
            # 用户正在输入的命令会被冲散
            access_log=False,
            # 交给我们的线程管生命周期
            lifespan="on",
        )
        server = uvicorn.Server(config)
        # uvicorn 会自己装信号处理；我们的运行方式下它必须让出来，
        # 否则 Ctrl-C 会被它截走，REPL 的退出路径就走不到了
        server.install_signal_handlers = lambda: None

        self._server = server
        self._thread = threading.Thread(
            target=server.run, name="web-uvicorn", daemon=True
        )
        self._thread.start()
        self._started_at = time.time()

        # 等它真的起来（uvicorn 的 run 是阻塞的，起没起得来看端口）
        deadline = time.time() + 10
        while time.time() < deadline:
            if port_in_use(BIND_HOST, self._port):
                break
            if not self._thread.is_alive():
                self._last_error = "uvicorn 线程意外退出，检查依赖是否完整"
                self._server = None
                self._thread = None
                return False, self._last_error
            time.sleep(0.1)
        else:
            self._last_error = f"启动超时：{self._port} 端口 10 秒内未监听"
            self._teardown()
            return False, self._last_error

        self._last_error = None
        return True, f"网页界面已启动 http://{BIND_HOST}:{self._port}"

    def stop(self, timeout=10.0):
        """停止并**真正释放端口**。

        只设 should_exit 是不够的 —— uvicorn 要跑完它自己的收尾（关连接、
        跑 lifespan shutdown）才会松开 socket。所以必须 join，再用
        「端口能被重新 bind」来验证，而不是信 should_exit 这个标志。
        """
        if self._server is None and self._thread is None:
            return True, "网页界面未在运行"

        server, thread = self._server, self._thread
        if server is not None:
            server.should_exit = True

        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
            if thread.is_alive():
                return False, f"uvicorn 线程 {timeout}s 内未退出，端口可能仍被占用"

        self._teardown()

        # 硬证据：端口真的能重新 bind 了吗
        if port_in_use(BIND_HOST, self._port):
            time.sleep(0.5)
            if port_in_use(BIND_HOST, self._port):
                return False, f"端口 {self._port} 仍被占用 —— 没有真正释放"

        return True, "网页界面已停止，端口已释放"

    def _teardown(self):
        self._server = None
        self._thread = None

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    # ─────────────── 状态 ───────────────

    def status(self):
        return {
            "running": self.running,
            "url": f"http://{BIND_HOST}:{self._port}",
            "host": BIND_HOST,
            "port": self._port,
            "uptime": round(time.time() - self._started_at, 1) if self._started_at else 0,
            "error": self._last_error,
        }


web_ui = WebModule()
