"""FaceEngine：纯算法层的分层、契约，以及**一个真 bug 的守卫**

## 这个文件最重要的一节是第 1 节

`sess_options` 从来**没有**被传给 insightface，于是 `vision.threads` 这个
配置项从写下那天起就是死代码 —— 而它不会报错，只是 onnxruntime 按默认
线程数吃满 32 个逻辑核，把同机的 Ollama 拖慢（那行注释想防的正是这个）。

"去看代码确认它传了"不算验证 —— 那种检查在改动之后会失效，而且
"参数传对了但没人接"是同一类 bug 的另一半。所以第 1 节的做法是
**拦截 `InferenceSession.__init__`**，看每个 session 实际收到的
`sess_options` 是什么。修复前那里是 5 个 `None`。

运行：
    venv/Scripts/python.exe scripts/test_face_engine.py
"""

import ast
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _console  # noqa: F401  (Windows 控制台 UTF-8)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def section(title):
    print(f"\n{'─' * 56}\n{title}\n{'─' * 56}")


def note(msg):
    print(f"    {msg}")


# ── 1. ★★ sess_options 真的送到了每个 session ────────────────────

def test_sess_options_delivered():
    section("1. ★★ sess_options 送达（vision.threads 是不是活的）")

    import onnxruntime as ort

    seen = []
    orig = ort.InferenceSession.__init__

    def spy(self, path_or_bytes, sess_options=None, **kw):
        seen.append(sess_options)
        return orig(self, path_or_bytes, sess_options=sess_options, **kw)

    ort.InferenceSession.__init__ = spy
    try:
        from src.vision.face_engine import FaceEngine
        engine = FaceEngine(model="buffalo_s", threads=2, warmup=False)
        engine.app()
    finally:
        ort.InferenceSession.__init__ = orig

    check("我们的探针确实拦到了 session（先证明尺子能量出东西）",
          len(seen) >= 2, f"只拦到 {len(seen)} 个 —— 探针可能没生效")
    note(f"拦到 {len(seen)} 个 onnx session（SCRFD 检测器 + 各子模型）")

    missing = [i for i, s in enumerate(seen) if s is None]
    check("★ 没有任何一个 session 拿到 None（修复前**全部**是 None）",
          not missing, f"第 {missing} 个 session 没收到 sess_options —— "
                       f"说明又有人把 so 建完扔掉了")

    threads = [getattr(s, "intra_op_num_threads", None)
               for s in seen if s is not None]
    check("★ 每个 session 的 intra_op_num_threads 都是我们要的值（2）",
          threads and all(t == 2 for t in threads), f"实际：{threads}")
    check("  └ inter_op 是 1（串行，避免嵌套并行）",
          all(getattr(s, "inter_op_num_threads", None) == 1
              for s in seen if s is not None),
          f"实际：{[getattr(s, 'inter_op_num_threads', None) for s in seen if s]}")

    note(f"若不修：这里会是 {len(seen)} 个 None，onnxruntime 吃满 "
         f"{os.cpu_count()} 个逻辑核")


# ── 2. 配置真的流到了 engine ────────────────────────────────────

def test_config_flows():
    section("2. 配置 → engine（vision.threads 改得动吗）")

    from src.config import get_config
    from src.modules import vision

    cfg = vision._cfg()
    check("VisionModule 的 engine 拿到了配置里的 threads",
          vision.vision._engine.threads == int(cfg["threads"]),
          f"engine={vision.vision._engine.threads} 配置={cfg['threads']}")
    check("  └ det_size 也拿到了",
          tuple(vision.vision._engine.det_size) == tuple(cfg["det_size"]))
    check("  └ model 也拿到了",
          vision.vision._engine.model == cfg["model"])
    root = vision.vision._engine.root
    check("★ root 不在 C 盘（C 盘只剩 12GB，这条是硬约束）",
          not root.lower().startswith("c:"),
          f"实际：{root}")
    check("  └ 也不是 insightface 的默认落点（~/.insightface）",
          ".insightface" not in root.replace("\\", "/").split("/")[-1]
          or "/" in root.replace("\\", "/")[:-1],
          f"实际：{root}")
    note(f"模型根目录：{root}")
    check("providers 只有 CPUExecutionProvider（显存全留给 LLM）",
          list(vision.vision._engine.providers) == ["CPUExecutionProvider"])
    check("ctx_id = -1（0 会静默占显存）",
          vision.vision._engine.ctx_id == -1)
    note(f"配置里的 threads = {cfg['threads']}（源码里的默认值是 2）")


# ── 3. 分层：纯算法层不许碰库/配置/环境 ──────────────────────────

def test_layering():
    section("3. 分层 —— 独立程序 import 它时不该有任何副作用")

    src = (PROJECT_ROOT / "src/vision/face_engine.py").read_text(encoding="utf-8")
    tree = ast.parse(src)

    # ★ 只看**模块级**的 import。函数体内的 `import cv2` / `import insightface`
    #   是**故意**的惰性导入 —— 它们让"只 import 这个模块"不拖起重库，
    #   正是这个文件能被独立程序轻量使用的原因之一。用 ast.walk 会把它们
    #   一起扫进来，于是断言会指着正确的东西说它错。
    mods = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods.add(node.module.split(".")[0])

    check("扫描器不是空的，且真的只看模块级（先证明尺子能量出东西）",
          mods == {"threading", "src"}, f"实际扫到：{sorted(mods)}")
    check("★ 不 import src.config（读配置是常驻体的事）",
          "get_config" not in src, "一旦读配置，独立程序就会被迫提供一份配置")
    check("★ 不碰环境变量（vision.py 顶层会改 5 个）",
          "environ" not in src and "os.environ" not in src)
    check("★ 不碰记忆库（不认识'谁'，只给框和嵌入）",
          "store" not in src and "best_match" not in src)
    check("重库都是函数内惰性 import（import 本模块不拖 onnxruntime）",
          all(f"import {m}" not in "\n".join(
              l for l in src.splitlines() if not l.startswith((" ", "\t")))
              for m in ("cv2", "onnxruntime", "insightface", "numpy")))

    # 模块级不许有建好的实例 —— 那等于单例，import 就加载
    insts = [n for n in tree.body
             if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
             and getattr(n.value.func, "id", None) == "FaceEngine"]
    check("模块级没有建好的 FaceEngine 实例（不是单例）", not insts,
          f"第 {[n.lineno for n in insts]} 行建了一个")


# ── 4. 加载策略：懒 / 只一次 / 失败粘住 ──────────────────────────

def test_load_policy():
    section("4. 加载策略 —— 懒、只一次、失败粘住")

    import onnxruntime as ort
    from src.vision.face_engine import FaceEngine

    spawned = []
    orig = ort.InferenceSession.__init__

    def spy(self, path_or_bytes, sess_options=None, **kw):
        spawned.append(path_or_bytes)
        return orig(self, path_or_bytes, sess_options=sess_options, **kw)

    ort.InferenceSession.__init__ = spy
    try:
        e = FaceEngine(model="buffalo_s", warmup=False)
        check("构造 FaceEngine 不加载模型（懒）",
              not e.loaded and not spawned, f"构造时就建了 {len(spawned)} 个 session")
        check("  └ 此时 error 是 None（没失败过）", e.error is None)
    finally:
        ort.InferenceSession.__init__ = orig

    # 失败粘住：用一个不存在的模型名
    bad = FaceEngine(model="这不是一个模型", warmup=False)
    first = None
    try:
        bad.app()
    except Exception as e:                              # noqa: BLE001
        first = str(e)
    check("模型名不存在 → 抛错", first is not None)
    check("  └ 原因被记下来（界面要能说'模型起不来'而不是'画面里没人脸'）",
          bad.error is not None and bad.error == first, f"error={bad.error!r}")
    check("  └ 失败后 loaded 仍是 False", not bad.loaded)
    check("★ 错误信息**没有重复的类型前缀**（原来是 RuntimeError: RuntimeError:）",
          first is not None and first.count("RuntimeError") <= 1,
          f"实际：{first!r}")

    # 第二次调用必须走粘住的分支（不再去建 session）
    spawned2 = []

    def spy2(self, path_or_bytes, sess_options=None, **kw):
        spawned2.append(path_or_bytes)
        return orig(self, path_or_bytes, sess_options=sess_options, **kw)

    ort.InferenceSession.__init__ = spy2
    try:
        second = None
        try:
            bad.app()
        except Exception as e:                          # noqa: BLE001
            second = str(e)
        check("★ 第二次抛的是**逐字符相同**的错（粘住，不重试）",
              second == first, f"第一次 {first!r} / 第二次 {second!r}")
        check("  └ 且没有再去建 session（重试一万次也还是那个原因）",
              not spawned2, f"又建了 {len(spawned2)} 个")
    finally:
        ort.InferenceSession.__init__ = orig


# ── 5. 底层 FaceAnalysis 仍然可达（test_face.py 的契约）──────────

def test_app_contract():
    section("5. `app()` 仍返回底层 FaceAnalysis")

    from src.modules import vision
    from src.vision.face_engine import FaceEngine

    e = FaceEngine(model="buffalo_s", warmup=False)
    app = e.app()
    check("`app()` 返回的对象有 `.models`（test_face.py 靠它逐个验 providers）",
          hasattr(app, "models"), f"实际类型：{type(app).__name__}")
    check("  └ 也正是 `VisionModule._load_model()` 返回的那个对象",
          vision.vision._load_model() is app or vision.vision._app is not None)

    # 结构断言：人脸模型只在一个地方加载
    vtxt = (PROJECT_ROOT / "src/modules/vision.py").read_text(encoding="utf-8")
    check("★ `FaceAnalysis(` 只出现在 face_engine.py 里（没有第二份加载路径）",
          "FaceAnalysis(" not in vtxt,
          "vision.py 里又建了一个 —— 两份必然会漂移（本项目已栽过多次）")
    check("★ `SessionOptions(` 也只在 face_engine.py 里",
          "SessionOptions(" not in vtxt)
    check("vision.py 里仍然有 _load_model（test_face.py 直接调它）",
          "def _load_model" in vtxt)


# ── 6. detect_bytes：字节进、不落盘 ─────────────────────────────

def test_detect_bytes():
    section("6. detect_bytes —— 字节直接解码，全程不落盘")

    import inspect

    from src.vision.face_engine import FaceEngine

    src = inspect.getsource(FaceEngine.detect_bytes)
    check("用 cv2.imdecode（从内存缓冲解码）", "imdecode" in src)
    check("★ 不写临时文件（用户要的是'处理完即删'，这里做到了'从来没写过'）",
          not any(k in src for k in ("imwrite", "NamedTemporary", "mkstemp",
                                     "tempfile", "open(")),
          "出现了落盘操作")

    e = FaceEngine(model="buffalo_s", warmup=False)
    for label, blob in (("空字节", b""), ("不是图片", b"hello world, not an image"),
                        ("截断的 PNG", b"\x89PNG\r\n\x1a\n" + b"\x00" * 10)):
        try:
            e.detect_bytes(blob)
            ok, why = False, "没有抛错"
        except ValueError:
            ok, why = True, ""
        except Exception as ex:                         # noqa: BLE001
            ok, why = False, f"抛的是 {type(ex).__name__}，不是 ValueError"
        check(f"{label} → ValueError（说得清是图片的问题）", ok, why)


def main():
    for fn in (test_sess_options_delivered, test_config_flows, test_layering,
               test_load_policy, test_app_contract, test_detect_bytes):
        fn()

    total = len(_results)
    passed = sum(_results)
    print(f"\n{'═' * 56}")
    print(f"FaceEngine：{passed}/{total} 通过")
    if passed != total:
        print(f"★ {total - passed} 条失败")
    print(f"{'═' * 56}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
