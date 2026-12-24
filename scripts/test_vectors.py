"""向量层：纯数学 + 再导出的同一性 + 分层

这个文件存在的理由有两条，**第二条比第一条重要**：

1. `cosine` / `pairwise_consistency` / `mean_vector` 从 `voiceprint.py`
   搬到了 `src/vectors.py`。搬家的验收标准是「原来的调用方一个字都不用改」，
   所以要断言**它们还是同一个函数对象**，不是长得像的复制品。
2. ★ `mean_unit_vectors` 与 `mean_vector` 的差别（先归一化再平均 vs 直接平均）
   **在数学上是静默的** —— 两者都返回一个单位向量，都不报错，都能被存进库。
   差别只在"某一份素材碰巧范数大"时才显出来，而那正是人脸侧的常态
   （insightface 的原始嵌入没有归一化）。所以这里造一个**范数差 10 倍**的
   两组向量，把加权现象量化下来。

运行：
    venv/Scripts/python.exe scripts/test_vectors.py
"""

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _console  # noqa: F401  (Windows 控制台 UTF-8)

import numpy as np  # noqa: E402

from src import vectors  # noqa: E402
from src.audio import voiceprint as vp  # noqa: E402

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
    """只打印、不计入通过数。

    ★ `check(name, True)` 是**恒真断言** —— 它永远通过，所以它虚报了
      通过数，也就污染了"全绿"这个信号。本项目栽过一次同类：
      一条「某处不存在 X」的断言，在扫描范围恒空时恒真。
      想说一句不构成判据的话，用这个。
    """
    print(f"    {msg}")


# ── 1. 再导出：必须是同一个对象 ─────────────────────────────────

def test_reexport_identity():
    section("1. 再导出 —— `vp.x is vectors.x`")

    for name in ("cosine", "mean_vector", "pairwise_consistency"):
        check(f"voiceprint.{name} is vectors.{name}",
              getattr(vp, name) is getattr(vectors, name),
              f"两边不是同一个对象 —— 说明有人重新实现了一份，"
              f"那份必然会和这里漂移")

    check("  └ 而且是**定义**在 vectors 里，不是搬了个壳",
          all(getattr(vectors, n).__module__ == "src.vectors"
              for n in ("cosine", "mean_vector", "pairwise_consistency")),
          "函数体还留在 voiceprint.py —— 那搬家就没发生")
    check("  └ voiceprint 里已经没有这几条的 def 了",
          all(f"def {n}(" not in (PROJECT_ROOT / "src/audio/voiceprint.py")
              .read_text(encoding="utf-8")
              for n in ("cosine", "mean_vector", "pairwise_consistency")))


# ── 2. 边界：零向量必须抛，不能静默 ─────────────────────────────

def test_zero_vector_raises():
    section("2. 零向量 —— 必须抛，不能返回一个数")

    for fn, args, label in (
        (vectors.cosine, (np.zeros(4), np.ones(4)), "cosine(零, 一)"),
        (vectors.cosine, (np.ones(4), np.zeros(4)), "cosine(一, 零)"),
        (vectors.l2_normalize, (np.zeros(4),), "l2_normalize(零)"),
        (vectors.mean_vector, ([np.ones(4), -np.ones(4)],), "mean_vector(互为反向)"),
    ):
        try:
            fn(*args)
            ok, why = False, "没有抛错"
        except ValueError:
            ok, why = True, ""
        except Exception as e:                       # noqa: BLE001
            ok, why = False, f"抛的是 {type(e).__name__}，不是 ValueError"
        check(f"{label} 抛 ValueError", ok, why)

    note("★ 零向量必须抛而不是 0/0 —— 那会产生一个看起来像「很像」的分数")


# ── 3. cosine 对"归没归"没有假设 ────────────────────────────────

def test_cosine_is_scale_invariant():
    section("3. cosine 的尺度无关性（它要能喂未归一的向量）")

    a = np.array([0.3, -0.7, 1.1, 2.0])
    b = np.array([1.0, 0.2, -0.4, 0.9])
    base = vectors.cosine(a, b)

    for k in (0.01, 1.0, 37.0, 1000.0):
        got = vectors.cosine(a * k, b)
        check(f"把 a 放大 {k} 倍，余弦不变",
              abs(got - base) < 1e-9, f"{base!r} → {got!r}")

    check("同向向量余弦 = 1",
          abs(vectors.cosine(np.array([1.0, 2, 3]), np.array([2.0, 4, 6])) - 1.0) < 1e-9)
    check("正交向量余弦 = 0",
          abs(vectors.cosine(np.array([1.0, 0]), np.array([0.0, 1]))) < 1e-9)
    check("反向向量余弦 = -1",
          abs(vectors.cosine(np.array([1.0, 0]), np.array([-1.0, 0])) + 1.0) < 1e-9)

    check("l2_normalize 之后范数是 1",
          abs(float(np.linalg.norm(vectors.l2_normalize(a))) - 1.0) < 1e-6)
    check("  └ 且方向没变",
          abs(vectors.cosine(vectors.l2_normalize(a), a) - 1.0) < 1e-6)


# ── 4. pairwise_consistency：取最小值，不是平均 ─────────────────

def test_pairwise_consistency():
    section("4. pairwise_consistency —— 取最差的那一遍")

    check("★ 少于 2 个向量 → None（「没测过」，不是「单遍」）",
          vectors.pairwise_consistency([np.ones(4)]) is None
          and vectors.pairwise_consistency([]) is None,
          "★ 拿这个 None 兼表「单遍」是错的 —— 库里另有 voice_takes 列")

    # 三个向量：两个互相很像，第三个明显是另一个方向。
    # 平均值会被那"两个很像"拉高，最小值会暴露第三个。
    a = np.array([1.0, 0.0, 0.0, 0.0])
    b = np.array([0.98, 0.2, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0, 0.0])          # 与 a 正交

    cons = vectors.pairwise_consistency([a, b, c])
    sims = [vectors.cosine(a, b), vectors.cosine(a, c), vectors.cosine(b, c)]
    check("★ 它**恰好**等于最差的那一对（不是近似）",
          abs(cons - min(sims)) < 1e-12, f"得到 {cons!r}，最差的一对是 {min(sims)!r}")
    check("  └ 那一对正是与 c 有关的（c 是混进来的另一个方向）",
          abs(cons - vectors.cosine(a, c)) < 1e-12, f"得到 {cons!r}")
    avg = float(np.mean(sims))
    check("★ 它**不是**平均值（平均会把它稀释掉）",
          avg - cons > 0.3, f"最小值 {cons:.3f} vs 平均 {avg:.3f}")

    # 全同 → 1.0
    v = np.array([0.5, 0.5, 0.5, 0.5])
    check("三遍完全相同 → 1.0（但这不代表准，见文件头）",
          abs(vectors.pairwise_consistency([v, v, v]) - 1.0) < 1e-9)


# ── 5. ★★ mean_unit_vectors 的牙齿 ──────────────────────────────

def test_mean_unit_vectors_teeth():
    section("5. ★★ 先归一化再平均 vs 直接平均（按范数加权）")

    # a 的范数是 b 的 10 倍。方向差得远，好让加权现象看得见。
    a = np.array([10.0, 0.0])                    # 范数 10
    b = np.array([0.6, 0.8])                     # 范数 1

    naive = vectors.mean_vector([a, b])          # 直接平均
    unit = vectors.mean_unit_vectors([a, b])     # 先各自归一化

    check("两种合并都返回单位向量（都合法、都不报错）",
          abs(float(np.linalg.norm(naive)) - 1) < 1e-6
          and abs(float(np.linalg.norm(unit)) - 1) < 1e-6)
    note("★ 所以差别**在数学上是静默的** —— 唯一能看出它的地方就是下面这几条")

    # 直接平均的结果应该明显更靠近范数大的那个（a）
    d_naive_a = vectors.cosine(naive, a)
    d_naive_b = vectors.cosine(naive, b)
    check("★ 直接平均的结果被范数大的那份带偏",
          d_naive_a - d_naive_b > 0.3,
          f"cos(结果,a)={d_naive_a:.3f}  cos(结果,b)={d_naive_b:.3f}")

    # 先归一化再平均，两边对称 —— 两份素材分量相同
    d_unit_a = vectors.cosine(unit, a)
    d_unit_b = vectors.cosine(unit, b)
    check("★ 先归一化再平均：两份素材的分量相同（对称）",
          abs(d_unit_a - d_unit_b) < 1e-6,
          f"cos(结果,a)={d_unit_a:.3f}  cos(结果,b)={d_unit_b:.3f}")

    # 反向验证：上面那条对称性不是"随便什么都对称"
    skewed = vectors.mean_vector([np.array([10.0, 0.0]), np.array([0.0, 1.0])])
    check("  └ 反证：直接平均在正交素材上也不对称",
          abs(vectors.cosine(skewed, np.array([1.0, 0.0]))
              - vectors.cosine(skewed, np.array([0.0, 1.0]))) > 0.3,
          "若这条不成立，说明上面那条对称断言是恒真的，证明不了任何事")

    check("声纹仍然用 mean_vector（它的输入本来就是归一的）",
          "mean_vector(vecs)" in (PROJECT_ROOT / "src/audio/enroll.py")
          .read_text(encoding="utf-8"))


# ── 6. 分层：vectors.py 不许碰项目内的任何东西 ──────────────────

def test_layering():
    section("6. 分层 —— vectors.py 只准 import numpy")

    src = (PROJECT_ROOT / "src/vectors.py").read_text(encoding="utf-8")
    tree = ast.parse(src)

    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods.add(node.module.split(".")[0])

    check("扫描器不是空的（先证明尺子能量出东西）",
          mods == {"numpy"}, f"实际扫到：{sorted(mods)}")
    check("★ 不 import 项目内任何模块（它是纯数学层）",
          not any(m == "src" for m in mods),
          "一旦这里 import src.config / src.paths，人脸侧就会被迫"
          "拖上配置与设备依赖 —— 那正是搬家的理由")

    defs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    check("公开的数学函数都在（搬家没有漏掉）",
          set(defs) >= {"cosine", "pairwise_consistency", "mean_vector",
                        "mean_unit_vectors", "l2_normalize"},
          f"实际：{defs}")

    globals_ = [t.id for n in tree.body if isinstance(n, ast.Assign)
                for t in n.targets if isinstance(t, ast.Name)]
    check("没有模块级可变状态（它是无状态的）",
          globals_ == [], f"实际：{globals_}")


def main():
    for fn in (test_reexport_identity, test_zero_vector_raises,
               test_cosine_is_scale_invariant, test_pairwise_consistency,
               test_mean_unit_vectors_teeth, test_layering):
        fn()

    total = len(_results)
    passed = sum(_results)
    print(f"\n{'═' * 56}")
    print(f"向量层：{passed}/{total} 通过")
    if passed != total:
        print(f"★ {total - passed} 条失败")
    print(f"{'═' * 56}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
