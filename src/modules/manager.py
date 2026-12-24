"""模块管理器 —— 生命周期、依赖、状态持久化

## 状态放在 data/modules.json，不动 config/default.yaml

理由具体，不是洁癖：`config/default.yaml` 是**用户手写意图**，
`data/modules.json` 是**运行时现实**，两者混在一起代价明确 ——
`yaml.safe_dump` 会把注释全部丢光，而 default.yaml 里那段 num_ctx
实测记录就是这么没的，不可逆。

## 只持久化 enabled，永不持久化 running（见 base.py 规则 3）

优先级：状态文件 > config > 代码默认。

- 状态文件里有 → 用它的（用户上次的选择）
- 没有 → 看 config 里 modules.<name>.enabled（首次运行的种子）
- 都没有 → 用模块自己的 default_enabled
"""

from __future__ import annotations

import atexit
import json
from datetime import datetime

from src.paths import DATA_DIR


def _state_path():
    """每次现取，不在 import 时定死

    测试用 _sandbox 换掉 state 文件时，import 时算好的路径就换不掉了 ——
    那样测试会写进真实的状态文件，污染用户的配置。
    """
    from src import paths
    return paths.MODULES_STATE


class ModuleManager:
    """模块注册与生命周期管理。全进程一个实例（见文件末尾的 manager）。"""

    def __init__(self):
        self._modules = {}          # name -> Module
        self._order = []            # 注册顺序，决定列表显示顺序
        self._errors = {}           # name -> 上次 start 失败的原因
        self._enabled = {}          # name -> bool（用户意图）
        self._loaded_state = False
        self._atexit_registered = False

    # ─────────────── 注册 ───────────────

    def register(self, module):
        """登记一个模块实例"""
        if not module.name:
            raise ValueError("模块必须有 name")
        if module.name in self._modules:
            raise ValueError(f"模块 {module.name} 重复注册")
        self._modules[module.name] = module
        self._order.append(module.name)
        return module

    def get(self, name):
        return self._modules.get(name)

    def names(self):
        return list(self._order)

    def __contains__(self, name):
        return name in self._modules

    def __len__(self):
        return len(self._modules)

    # ─────────────── 状态持久化 ───────────────

    def _load_state(self):
        """读状态文件。读不到就当空，不报错 —— 首次运行本来就是没有的"""
        if self._loaded_state:
            return
        self._loaded_state = True

        path = _state_path()
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            enabled = data.get("enabled") or {}
            if isinstance(enabled, dict):
                self._enabled.update(
                    {k: bool(v) for k, v in enabled.items()}
                )
        except Exception as e:
            print(f"  ⚠️  模块状态文件读取失败，按默认处理: {type(e).__name__}: {e}")

    def _save_state(self):
        """写状态文件。**只写 enabled**，不写 running（见 base.py 规则 3）"""
        path = _state_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "enabled": {
                    name: bool(self.is_enabled(name))
                    for name in self._order
                },
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "note": "只记录用户意图(enabled)。running 是运行时现实，不在此文件里",
            }
            path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as e:
            print(f"  ⚠️  模块状态保存失败: {type(e).__name__}: {e}")

    def is_enabled(self, name):
        """用户意图：这个模块该不该开着

        优先级：状态文件 > config > 模块默认
        """
        self._load_state()
        if name in self._enabled:
            return self._enabled[name]

        module = self._modules.get(name)
        if module is None:
            return False

        try:
            from src.config import get_config
            cfg = (get_config("modules") or {}).get(name) or {}
            if "enabled" in cfg and cfg["enabled"] is not None:
                return bool(cfg["enabled"])
        except Exception:
            pass

        return bool(module.default_enabled)

    def set_enabled(self, name, value, persist=True):
        self._load_state()
        self._enabled[name] = bool(value)
        if persist:
            self._save_state()

    # ─────────────── 依赖检查 ───────────────

    def check(self, name):
        """检查单个模块的依赖。返回 (ok, 说明)

        绝不抛异常 —— 依赖缺失是**预期情况**（比如没装视觉栈），
        不是异常。上层要拿这个结果显示给用户看。
        """
        module = self._modules.get(name)
        if module is None:
            return False, f"没有名为 {name} 的模块"

        missing_deps = [
            d for d in module.depends_on
            if d not in self._modules or not self._modules[d].running
        ]
        if missing_deps:
            return False, f"依赖的模块未运行: {'、'.join(missing_deps)}"

        try:
            return module.check()
        except Exception as e:
            return False, f"依赖检查出错: {type(e).__name__}: {e}"

    def check_all(self):
        """返回 {name: (ok, 说明)}"""
        return {name: self.check(name) for name in self._order}

    # ─────────────── 启停 ───────────────

    def start(self, name, **kwargs):
        """启动模块（连同它的依赖）。返回 (ok, 说明)"""
        module = self._modules.get(name)
        if module is None:
            return False, f"没有名为 {name} 的模块"

        # 先确保依赖起来
        for dep in module.depends_on:
            if dep not in self._modules:
                return False, f"{name} 依赖的模块 {dep} 未注册"
            if not self._modules[dep].running:
                ok, msg = self.start(dep, **kwargs)
                if not ok:
                    return False, f"依赖 {dep} 启动失败: {msg}"

        if module.running:
            return True, f"{name} 已在运行"

        ok, msg = self.check(name)
        if not ok:
            self._errors[name] = msg
            return False, msg

        try:
            ok, msg = module.start(**kwargs)
        except Exception as e:
            msg = f"启动时抛出异常: {type(e).__name__}: {e}"
            ok = False

        if ok:
            self._errors.pop(name, None)
            self.set_enabled(name, True)
        else:
            self._errors[name] = msg
        return ok, msg

    def stop(self, name, **kwargs):
        """停止模块。若还有其他运行中的模块依赖它，先拒绝"""
        module = self._modules.get(name)
        if module is None:
            return False, f"没有名为 {name} 的模块"

        dependents = [
            n for n, m in self._modules.items()
            if n != name and m.running and name in m.depends_on
        ]
        if dependents:
            return False, (f"无法停止 {name}：{'、'.join(dependents)} 正依赖它。"
                           f"请先停止 {dependents[0]}")

        if not module.running:
            # 幂等：已经停了也算成功，但状态仍要落盘
            self.set_enabled(name, False)
            return True, f"{name} 未在运行"

        try:
            ok, msg = module.stop(**kwargs)
        except Exception as e:
            ok, msg = False, f"停止时抛出异常: {type(e).__name__}: {e}"

        # 停止的意图要记下来，哪怕 stop 本身报了错
        self.set_enabled(name, False)
        if not ok:
            self._errors[name] = msg
        return ok, msg

    def restart(self, name, **kwargs):
        ok, msg = self.stop(name, **kwargs)
        if not ok:
            return False, f"停止失败: {msg}"
        return self.start(name, **kwargs)

    def start_all(self):
        """按注册顺序启动所有「用户意图为开」的模块。返回 {name: (ok, msg)}"""
        self._load_state()
        results = {}
        for name in self._order:
            if not self.is_enabled(name):
                continue
            results[name] = self.start(name)
        return results

    def stop_all(self):
        """停止所有运行中的模块。**按注册的逆序**停，先停依赖别人的

        这个方法会被 atexit 调用。不做的话，摄像头句柄和 web 端口
        会留在系统里 —— 下次启动会以"摄像头被占用"的形式表现出来，
        而且看不出是上次留下的。
        """
        results = {}
        for name in reversed(self._order):
            module = self._modules.get(name)
            if module is not None and module.running:
                try:
                    ok, msg = module.stop()
                except Exception as e:
                    ok, msg = False, f"{type(e).__name__}: {e}"
                results[name] = (ok, msg)
        return results

    def install_atexit(self):
        """注册退出兜底。main.py 有 3 条退出路径，靠显式调用容易漏"""
        if not self._atexit_registered:
            atexit.register(self.stop_all)
            self._atexit_registered = True

    # ─────────────── 展示 ───────────────

    def list_modules(self):
        """给 /modules 用的完整列表"""
        self._load_state()
        out = []
        for name in self._order:
            module = self._modules[name]
            ok, msg = self.check(name)
            out.append({
                "name": name,
                "description": module.description,
                "running": module.running,
                "enabled": self.is_enabled(name),
                "available": ok,
                "check_message": msg,
                "error": self._errors.get(name),
                "tools": list(module.tools),
                "status": module.status() if module.running else {},
            })
        return out

    def render_list(self):
        """把列表渲染成终端文本"""
        rows = self.list_modules()
        if not rows:
            return "（没有注册任何模块）"

        lines = []
        for r in rows:
            if r["running"]:
                mark, state = "●", "运行中"
            elif r["enabled"]:
                mark, state = "◐", "已启用但未运行"
            else:
                mark, state = "○", "已停止"

            lines.append(f"  {mark} {r['name']:<10} {state:<12} {r['description']}")

            # 不可用时把原因写出来 —— 只说"失败"用户没法处理
            if not r["available"] and not r["running"]:
                lines.append(f"      └─ {r['check_message']}")
            if r["error"]:
                lines.append(f"      └─ 上次错误: {r['error']}")
            if r["tools"]:
                lines.append(f"      └─ 相关工具: {'、'.join(r['tools'])}")

        return "\n".join(lines)


#: 全进程唯一实例
manager = ModuleManager()
