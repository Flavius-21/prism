"""工具面验证（Phase 6）

## 这个脚本守的是用户最高准则

> 「将尽可能多的功能以工具的形式提供，而不是考验其能力」

准则本身是句好话，但它没法自动跑。能自动跑的是它的**两个可观测推论**：

1. **每个工具的参数都有非空说明。** 参数说明是模型唯一的"传参说明书"。
   空说明意味着模型只能靠猜 —— 那就是在考验它的能力。这条以前没有守卫，
   所以 `face_register` 的 `name` 参数长期只写了"人名"两个字。
2. **语义重叠的工具要收敛。** 两个工具能回答同一个问题时，模型多一次
   选错的机会。选错不会报错，只会给出一个看起来很像对的错答案。

第 2 条在这里落成「这几个工具必须不在注册表里」，并写明**为什么** ——
否则将来有人觉得"多一个工具又没坏处"就加回来了。

## 模块与工具的分工

工具薄、模块厚。所以这里也验「模块关着时，工具返回可读中文而不是抛异常」——
用户看到「视觉模块未启用，请用 /modules on vision 打开」能自己处理；
看到 `KeyError: 'app'` 只能来问我们。
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import inspect
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _sandbox  # noqa: E402

_sandbox.use_temp_memory("test_tools")
_sandbox.use_temp_state("test_tools")

from src.tools import TOOL_MODULES, load_all  # noqa: E402
from src.tools.registry import registry  # noqa: E402

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def section(title):
    print(f"\n{'─' * 56}\n{title}\n{'─' * 56}")


# ══════════════════════════════════════════════════════════
# 1. 加载与收敛
# ══════════════════════════════════════════════════════════

def test_load():
    section("1. 工具加载")

    names, failed = load_all(verbose=False)
    check(f"加载了 {len(names)} 个工具，无失败", not failed,
          str([(l, str(e)) for l, e in failed]))
    check("注册表非空", len(registry.all()) > 0)

    print("      工具清单: " + "、".join(sorted(registry.all())))
    return names


def test_redundant_tools_gone():
    section("2. 语义重叠的工具必须缺席（核心原则的可执行推论）")

    tools = registry.all()

    # ── face_detect / face_identify ──
    # 常驻巡检之后，「画面里有几张脸」「这个人是谁」的答案已经持续写进
    # 记忆了。留着它们不是多一个能力，而是多一次答错的机会：
    # 用户问「谁在家」，模型调 face_detect 拿到"检测到 1 张人脸"，
    # 然后回答"家里有 1 个人" —— 有脸 ≠ 是家里的人，但它看起来很像对的
    for name, why in [
        ("face_detect", "who_is_home / 到访记录已经持续回答它了；"
                        "它给的「有 1 张脸」会被答成「家里有 1 个人」"),
        ("face_identify", "who_is_home / find_person 已经覆盖它"),
        ("motion_detect", "「有运动」会被答成「有人」甚至「是妈妈回来了」"),
    ]:
        check(f"注册表里没有 {name}", name not in tools, why)

    # ── 该在的必须在 ──
    for name in ("camera_status", "face_register", "object_detect"):
        check(f"注册表里有 {name}", name in tools)


def test_camera_status_exists():
    """camera_status 存在的理由是堵编造，不是多一个信息"""
    section("3. camera_status：让模型查得到「我看不看得见」")

    from src.tools.vision_tools import camera_status

    r = camera_status()
    check("能调用（模块关着也能调，它只读状态）", "note" in r, str(r)[:200])

    for key in ("vision_module", "camera", "registered_people", "note"):
        check(f"返回里有 {key}", key in r, str(sorted(r.keys())))

    check("note 是一句可以直接转述给用户的中文，而不是状态码",
          len(r.get("note", "")) > 10 and re.search(r"[一-鿿]", r["note"]),
          r.get("note"))

    # 模块关着时必须如实说看不到 —— 这是这个工具的全部意义
    from src.modules.vision import vision
    if not vision.running:
        check("模块关着时，note 明确说了看不到（不是含糊其辞）",
              "看不到" in r["note"] or "没有开启" in r["note"], r["note"])
        check("vision_module 报告为 stopped", r["vision_module"] == "stopped", r["vision_module"])


# ══════════════════════════════════════════════════════════
# 4. 参数说明完整性 ← 用户最高准则的直接守卫
# ══════════════════════════════════════════════════════════

def test_param_descriptions():
    section("4. 每个参数都要有非空说明（最高准则的直接守卫）")

    missing = []
    thin = []

    for name, tool in registry.all().items():
        for pname, spec in (tool.parameters or {}).items():
            desc = (spec or {}).get("description") or ""

            # 参数声明了但函数签名里没有 —— schema 生成时会静默忽略它，
            # 表现是「说明写了但不生效」，查起来很费劲
            if pname not in inspect.signature(tool.func).parameters:
                missing.append(f"{name}.{pname}（函数签名里没有这个参数）")
                continue

            if not desc.strip():
                missing.append(f"{name}.{pname}")
            elif len(desc.strip()) < 4:
                thin.append(f"{name}.{pname}: {desc!r}")

    check(f"所有 {len(registry.all())} 个工具的参数都有说明", not missing,
          "缺说明的参数: " + "、".join(missing))
    check("说明不是敷衍的一两个词（<4 字算敷衍）", not thin,
          "太短的: " + "、".join(thin))

    # 工具本身的 description 也要够用 —— 它是模型决定"要不要用这个工具"的依据
    short = [n for n, t in registry.all().items() if len(t.description.strip()) < 20]
    check("每个工具的描述都够长（<20 字说明没说清用途）", not short,
          "太短的: " + "、".join(short))


def test_descriptions_mention_limits():
    """会答错的工具必须自己写明边界，否则模型会拿它硬答开放问题"""
    section("5. 工具的边界要写进描述里")

    tools = registry.all()

    od = tools["object_detect"].description
    check("object_detect 写明了只认 COCO 80 类",
          "80" in od, od[:120])
    check("object_detect 举了具体的中文类别名（模型才知道能问什么）",
          "笔记本电脑" in od and "杯子" in od, od[:200])
    check("object_detect 明确说了「认不出来」时该怎么办",
          "认不出来" in od or "答不了" in od, od[:200])

    cs = tools["camera_status"].description
    check("camera_status 写明了 module stopped 时要如实回答",
          "stopped" in cs and "如实" in cs, cs[:200])

    fr = tools["face_register"].description
    check("face_register 写明了要正对镜头", "正对镜头" in fr, fr[:200])
    check("face_register 写明了会连拍（用户要保持不动）",
          "连拍" in fr or "5 张" in fr, fr[:200])
    check("face_register 的参数说明给出了取名的建议（用户怎么叫他）",
          len(tools["face_register"].parameters["name"]["description"]) > 20,
          tools["face_register"].parameters["name"]["description"])


# ══════════════════════════════════════════════════════════
# 6. 模块关着时的可读拒绝
# ══════════════════════════════════════════════════════════

def test_readable_refusal():
    section("6. 模块关着时返回可读中文，而不是异常")

    from src.modules.vision import vision
    from src.tools.vision_tools import face_register

    if vision.running:
        print("  ⊘ 跳过：视觉模块正开着，验不了「关着」的情形")
        return

    try:
        r = face_register("测试用假名字")
        raised = None
    except Exception as e:
        raised = e
        r = None

    check("关着时调 face_register 不抛异常", raised is None,
          f"{type(raised).__name__}: {raised}")
    if r is not None:
        check("返回 error 状态", r.get("status") == "error", str(r))
        msg = r.get("message", "")
        check("消息是中文且可读", bool(re.search(r"[一-鿿]", msg)), msg)
        check("消息告诉用户怎么处理（给出了 /modules on vision）",
              "/modules on vision" in msg or "打开" in msg, msg)


def _code_only(module):
    """取一个模块的**代码**，去掉所有文档字符串

    必须去掉的原因：本文件头正好在解释"当初为什么会犯这些错"，
    那些词（VideoCapture / FaceAnalysis / ctx_id）会原样出现在文档里。
    直接对源码全文做子串匹配，就会把"解释自己改掉了什么"误判成"还没改"
    —— 本脚本第一版就栽在这上面。用 AST 剥掉文档字符串再比，比按行
    粗筛可靠：注释和字符串字面量也不会误伤。
    """
    import ast

    tree = ast.parse(inspect.getsource(module))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef,
                             ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", None)
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                body.pop(0)
    return ast.unparse(tree)


def test_thin_facade():
    """工具层不许自己加载模型、自己开摄像头 —— 那正是初版的三个致命问题"""
    section("7. 工具是薄门面（AST 检查，只看代码不看文档）")

    import ast

    import src.tools.vision_tools as vt

    code = _code_only(vt)

    # 顶层不许 import 重库：工具层 import 失败会连带拖垮整个工具集
    top_imports = []
    for node in ast.parse(inspect.getsource(vt)).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            top_imports.append(ast.unparse(node))
    joined = "\n".join(top_imports)
    check("顶层不 import cv2", "cv2" not in joined, joined)
    check("顶层不 import insightface", "insightface" not in joined, joined)
    check("顶层不 import ultralytics", "ultralytics" not in joined, joined)

    check("不再自己 VideoCapture（一律走 camera 单例）",
          "VideoCapture" not in code,
          "工具层自己开设备会和常驻循环抢同一个句柄")
    check("不再自己建 FaceAnalysis（模型由模块加载一次）",
          "FaceAnalysis" not in code,
          "每次调用重新加载模型 = 每次调用慢 1-2 秒")
    check("不再往 pickle 里存人脸（已在 SQLite 的 people 表里）",
          "pickle" not in code and "known_faces" not in code,
          "第三份人脸存储 = 三份会互相漂移的事实")
    check("不再有 ctx_id 这种静默抢显存的写法",
          "ctx_id" not in code,
          "ctx_id=0 会让 onnxruntime 抓 CUDA，而显存是留给 qwen3.5b 的")

    # 反过来也要验：删掉的东西得留下解释，否则将来有人会「优化」回来
    doc = vt.__doc__ or ""
    for kw, why in [
        ("ctx_id", "为什么不能给 ctx_id=0 —— 它会静默抢显存且不报错"),
        ("VideoCapture", "为什么要走 camera 单例 —— 进程内抢同一个设备句柄"),
        ("face_identify", "为什么砍掉语义重叠的工具"),
    ]:
        check(f"文档里留了 {kw} 的说明（{why}）", kw in doc)


def main():
    print("工具面验证（Phase 6）")
    print("=" * 56)

    test_load()
    test_redundant_tools_gone()
    test_camera_status_exists()
    test_param_descriptions()
    test_descriptions_mention_limits()
    test_readable_refusal()
    test_thin_facade()

    passed = sum(_results)
    total = len(_results)
    print("\n" + "=" * 56)
    if passed == total:
        print(f"✅ 全部通过：{passed}/{total}")
        return 0
    print(f"❌ 失败 {total - passed} 项：通过 {passed}/{total}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
