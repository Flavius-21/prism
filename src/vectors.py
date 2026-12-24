"""向量运算 —— 余弦、一致性、合并。**纯数学，无状态、无配置、不碰设备**

## 为什么单独一个文件

这些函数原来住在 `src/audio/voiceprint.py` 里。而人脸那边要用**同一套**
一致性逻辑（多张照片录同一个人，判据与「多遍声纹」是同一件事），
从 `src.audio` 里 import 数学函数则会把「音频」这个概念带进人脸的依赖里 ——
`src/vision/` 是刻意不依赖 `src/audio/` 的（见 `face_engine.py` 的文件头）。

搬出来之后 `voiceprint.py` **原样再导出**，所以 `vp.cosine(...)` 这类写法
和所有现有测试**一行都不用改**。这不是重命名，是换住处。

## 一个反直觉的点：拿未归一化的向量算余弦是可以的

`cosine()` 自己除范数，所以它对"归没归"没有假设。这是**故意**的：
`scripts/diag_voiceprint.py` 拿它算录入质量，那个调用方不该被迫先知道
"向量归没归"这件事。人脸那边同理 —— insightface 的原始嵌入**没有归一化**
（`arcface_onnx.get_feat` 直接返回网络输出，是 `compute_sim` 在比较时才除范数）。
"""

import numpy as np


def cosine(a, b):
    """两个向量的余弦。这里不做归一化假设 —— 它也要能喂未归一的向量，
    因为 `diag_voiceprint.py` 会拿它算录入质量，而那个调用方不该被迫
    先知道"向量归没归"这件事。"""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 0 or nb <= 0:
        raise ValueError("余弦相似度的输入里有零向量")
    return float(np.dot(a, b) / (na * nb))


def pairwise_consistency(vectors):
    """一组向量的"多遍一致性" = 两两余弦的**最小值**

    ★ 取最小值不取平均：三遍里有一遍录砸了（感冒、离得远、念错了），
      平均会把它稀释掉，最小值会把它暴露出来。而这个数唯一的作用
      就是**触发让用户重录** —— 那就该由最差的那一遍决定。

    少于 2 个向量返回 None —— 单遍没有"两两"可言。
    ★ 这个 None 是有意义的：它表示"没测过"，**不是**"单遍"。库里
      要区分单遍的话看 `voice_takes` 列，不要拿这个 None 兼表两件事。
    """
    vecs = [np.asarray(v, dtype=np.float64).reshape(-1) for v in vectors]
    if len(vecs) < 2:
        return None
    sims = [cosine(vecs[i], vecs[j])
            for i in range(len(vecs)) for j in range(i + 1, len(vecs))]
    return float(min(sims)) if sims else None


def l2_normalize(v):
    """单位化。零向量会抛 —— 静默返回一个零向量的话，下游的余弦会
    变成 0/0，而那看起来像一个"很像"的分数。"""
    a = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(a))
    if n <= 0:
        raise ValueError("要归一化的向量是零向量")
    return (a / n).astype(np.float32)


def mean_vector(vectors):
    """多遍取平均再 L2 归一化 —— 录入时用的合并方式"""
    m = np.mean([np.asarray(v, dtype=np.float32).reshape(-1) for v in vectors], axis=0)
    n = float(np.linalg.norm(m))
    if n <= 0:
        raise ValueError("多遍声纹的平均向量是零向量")
    return (m / n).astype(np.float32)


def mean_unit_vectors(vectors):
    """**先各自归一化再平均** —— "同一个人的多份素材"的正确合并方式

    ★ 与 `mean_vector` 的差别不是风格，是加权。
      `mean_vector` 直接平均原始向量，于是每个样本按**自己的范数**加权：
      一个范数 30 的嵌入和一个范数 10 的，前者说话的分量是三倍。
      对声纹来说这无所谓（`SpeakerEmbedder` 出来就是归一的），
      但 **insightface 的原始嵌入没有归一化** —— 用它就等于让
      "某张照片碰巧激活得强" 决定整份档案长什么样。

      人脸的多张照片合并走这个，声纹的多遍合并走 `mean_vector`。
    """
    return mean_vector([l2_normalize(v) for v in vectors])
