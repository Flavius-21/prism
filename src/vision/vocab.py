"""识物词表 —— 开放词表的**唯一一份**定义（Phase 0 烘焙用，Phase 4 运行时显示用）

为什么单独一个文件，而不是写在烘焙脚本或 `objects.py` 里：

    「同一份东西写两遍就会漂移」是这个项目付过学费的教训（见 CLAUDE.md 里
    幻觉过滤写了两遍、TTS 夹具三份拷贝那几处）。这份词表天然有两个读者 ——
    烘焙脚本要拿它喂 CLIP，运行时要把 `en` 映射成界面上的 `zh`。抄两份的话，
    改了词表却忘了重烘焙，表现是**模型按旧词表检测、界面按新词表翻译**，
    两边看起来都对，就是框上的名字是错的。所以只有这一份。

★ **喂给 CLIP 的必须是 `en`，绝不能是 `zh`。**
    CLIP 的 ViT-B/32 tokenizer 是英文 BPE。喂中文进去**不报错**，它会安静地
    把每个汉字切成一堆字节级 token，得到一组与语义无关的向量 ——
    于是模型"什么都能检出来一点"、又什么都检不准。这类失败没有任何异常，
    只能靠这条注释和 `test_vocab.py` 里的断言挡住。

分组（`group`）不是装饰，它直接决定风险引擎怎么用：

    person   人。**不由本词表检测**（人脸引擎负责），放在这里是为了
             "刀在人手上"这类上下文比对时有个统一的名字。
    weapon   可作凶器的物品。**单独一条不构成高风险** —— 菜刀在厨房、
             剪刀在书桌上都是常态。必须有上下文（持有者是谁、朝向、
             画面相对速度）才升级。这是"孤立物品不是证据"那条决定的落点。
    hazard   本身就是终态事件的东西（明火、烟雾）。权重最高（0.60），
             ★ 但**单独出现也只到「中」** —— `risk.grade()` 要求「高」
             必须有至少两个独立来源，这一条没有例外（用户 2026-09-14 拍板时
             明确说不要「尖叫 / 玻璃除外」那个例外）。`sound_scream` /
             `sound_glass` 同理。
    object   通用物品。只作上下文，任何时候都不单独升级风险。
"""

from __future__ import annotations

#: 词表。顺序即模型输出的类别索引顺序，**改动顺序等于让已烘焙的权重失效**，
#: 所以只许在末尾追加（或用 `scripts/bake_world_vocab.py` 重新烘焙）。
VOCAB: tuple[dict[str, str], ...] = (
    # ── 人 ──
    {"en": "person", "zh": "人", "group": "person"},
    # ── 可作凶器（需上下文）──
    {"en": "knife", "zh": "刀", "group": "weapon"},
    {"en": "kitchen knife", "zh": "菜刀", "group": "weapon"},
    {"en": "baseball bat", "zh": "棍棒", "group": "weapon"},
    {"en": "hammer", "zh": "锤子", "group": "weapon"},
    {"en": "scissors", "zh": "剪刀", "group": "weapon"},
    {"en": "crowbar", "zh": "撬棍", "group": "weapon"},
    {"en": "wrench", "zh": "扳手", "group": "weapon"},
    {"en": "screwdriver", "zh": "螺丝刀", "group": "weapon"},
    {"en": "rope", "zh": "绳索", "group": "weapon"},
    {"en": "glass bottle", "zh": "玻璃瓶", "group": "weapon"},
    {"en": "brick", "zh": "砖块", "group": "weapon"},
    # ── 直接危险（可单独触发）──
    {"en": "fire", "zh": "火", "group": "hazard"},
    {"en": "smoke", "zh": "烟", "group": "hazard"},
    # ── 通用物品（只作上下文）──
    {"en": "package", "zh": "包裹", "group": "object"},
    {"en": "backpack", "zh": "背包", "group": "object"},
    {"en": "handbag", "zh": "手提包", "group": "object"},
    {"en": "suitcase", "zh": "行李箱", "group": "object"},
    {"en": "box", "zh": "箱子", "group": "object"},
    {"en": "bottle", "zh": "瓶子", "group": "object"},
    {"en": "wine bottle", "zh": "酒瓶", "group": "object"},
    {"en": "cup", "zh": "杯子", "group": "object"},
    {"en": "mask", "zh": "面罩", "group": "object"},
    {"en": "helmet", "zh": "头盔", "group": "object"},
    {"en": "umbrella", "zh": "雨伞", "group": "object"},
    {"en": "cell phone", "zh": "手机", "group": "object"},
    {"en": "laptop", "zh": "笔记本电脑", "group": "object"},
    {"en": "camera", "zh": "相机", "group": "object"},
    {"en": "book", "zh": "书", "group": "object"},
    {"en": "chair", "zh": "椅子", "group": "object"},
    {"en": "table", "zh": "桌子", "group": "object"},
    {"en": "bicycle", "zh": "自行车", "group": "object"},
    {"en": "car", "zh": "汽车", "group": "object"},
    {"en": "truck", "zh": "卡车", "group": "object"},
    {"en": "dog", "zh": "狗", "group": "object"},
    {"en": "cat", "zh": "猫", "group": "object"},
)

#: 英文名 → 中文名。`objects.py` 用它把模型输出翻成界面上的字。
ZH_BY_EN: dict[str, str] = {e["en"]: e["zh"] for e in VOCAB}

#: 英文名 → 分组。风险引擎用它决定"这一条能不能单独升级"。
GROUP_BY_EN: dict[str, str] = {e["en"]: e["group"] for e in VOCAB}


def en_names() -> list[str]:
    """喂给 CLIP 的那串词（烘焙时用）。

    ★ 只有这一个出口。外部若自己拼一份 `[e["en"] for e in VOCAB]`，
       两者从此可以不一致 —— 而词表的顺序**就是模型输出类别的索引**，
       顺序一变，所有已经检测到的东西都会指到别的名字上。
    """
    return [e["en"] for e in VOCAB]


def group_of(en_name: str) -> str:
    """查一个英文类别名属于哪一组。查不到返回 `"object"`（最保守的那一组）。

    返回 `"object"` 而不是抛异常：模型的输出里出现词表外的名字是有可能的
    （换了权重、或旧权重对不上），而那种情况下**沉默地不升级风险**是对的，
    崩溃不是。
    """
    return GROUP_BY_EN.get(en_name, "object")


def zh_of(en_name: str) -> str:
    """英文类别名 → 界面上的中文。查不到就原样返回英文。

    原样返回是为了"看得见它没被翻译"：返回空串或「未知物体」会把
    "词表对不上"这件事藏起来，而那是需要被发现的。
    """
    return ZH_BY_EN.get(en_name, en_name)
