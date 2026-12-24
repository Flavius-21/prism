"""有上限、会过期、线程安全的键值暂存 —— **只活在内存里**

## 它为什么存在

独立录入程序有**两处**暂存，形状一模一样：

| 暂存 | 键 | 值 | 为什么必须留着 |
|---|---|---|---|
| 照片（`vision/face_flow.PhotoCache`） | `photo_id` | 那张图上每张脸的**嵌入** | 用户"先拖照片、看到框、再点框"，而点框那一下必须拿回**当初那次检测**的嵌入 |
| 音频（`web/enroll_app.AudioCache`） | `upload_id` | 那个文件切出的**每一段的嵌入** | 同上：用户看到段文字之后才点 |

这两处的规则一字不差（有上限、会过期、过期即删、加锁），所以**只有这一份实现**。
写第二份的代价不是多敲几行 —— 是"过期即删"这类规矩会在其中一份里慢慢失效，
而它失效的样子是**内存里多了几 MB 的嵌入**，没有任何人会注意到。

## 三条不显然的规矩

1. **过期是「读过就删」，不只是「读的时候当作没有」。**
   只判不删的话，一个再也不会被读到的条目会一直躺在内存里 ——
   而那恰好是「只留特征、不长期留存」这条规矩最容易被绕过去的地方。

2. **满了丢最旧的，不是拒绝新的。**
   用户刚拖进来的那张照片/那个文件才是他**正在用**的那份。
   拒绝新的会让他盯着一个「怎么回事」的界面。

3. **删除和读取在同一把锁里。** 少了这个，两个线程可以同时
   "判没过期 → 都返回一份引用"，而其中一份刚被另一个线程删掉 ——
   表现是**偶发**的"点了一个框，程序说不认识它"。
"""

import threading
import time


class TtlCache:
    """`key -> value`，有上限、有存活时间、线程安全。**不做序列化、不落盘。**

    Args:
        max_items: 最多同时留几条。超了丢**最旧**的（按放入时刻）
        ttl: 存活秒数
        clock: 时钟函数，默认 `time.monotonic`。
               ★ 用单调钟不用 `time.time()` —— 后者会被系统对时**往回拨**，
               于是刚放进去的条目可以"还没过期就已经是过去的"（或反过来
               永远不过期）。测试注入假时钟也是为了这个。
    """

    def __init__(self, max_items, ttl, clock=None):
        self._max = int(max_items)
        self._ttl = float(ttl)
        self._clock = clock or time.monotonic
        self._items = {}                    # key -> (放入时刻, value)
        self._lock = threading.Lock()

    def put(self, key, value):
        """存一条。返回存进去的 `value`（方便调用方直接把它发出去）。"""
        now = self._clock()
        with self._lock:
            self._items[key] = (now, value)
            if len(self._items) > self._max:
                oldest = min(self._items, key=lambda k: self._items[k][0])
                self._items.pop(oldest, None)
        return value

    def get(self, key):
        """取一条；**不存在或已过期都返回 None**（见文件头第 1 条）。

        ★ 调用方拿到的 value 是**共享引用**，不是拷贝。对嵌入这种只读的
          numpy 数组来说这是对的（拷一份 512 维 float32 每个请求都白花时间）；
          但**调用方不得就地改它** —— 改了，缓存里那一份跟着变。
          `enroll.preview_for_ui()` 那条"构建新字典、绝不 pop"的规矩就是为此。
        """
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            at, value = item
            if self._clock() - at > self._ttl:
                self._items.pop(key, None)
                return None
            return value

    def drop(self, key):
        with self._lock:
            self._items.pop(key, None)

    def clear(self):
        with self._lock:
            self._items.clear()

    def __len__(self):
        return len(self._items)

    def __contains__(self, key):
        """⚠️ **不判过期**，只回答「这个键在字典里吗」。

        所以它的值会**随调用历史变化**：一个过期的键，在它被 `get()` 到
        之前 `in` 是 True（条目还在，只是已经没用了），被 `get()` 过一次
        之后 `in` 就是 False（那时才真的删掉）。**拿它当判据等于拿一个
        取决于"之前有没有人读过"的值做决定。**

        要判过期就用 `get()`。留着这个方法是给无关过期的场合用的
        （"这个 id 出现过吗"这种纯粹的存在性问题）。
        """
        with self._lock:
            return key in self._items
