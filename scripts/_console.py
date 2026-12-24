"""让诊断脚本在 Windows 控制台下也能正常打印中文与符号

Windows 的控制台默认是 GBK 编码，直接 print 中文或 ✓ ✗ 这类符号会抛
UnicodeEncodeError 把脚本打断。这里把标准输出切到 UTF-8，并让无法编码的
字符退化成替代符而不是异常。

用法：脚本开头写一行 `import _console  # noqa: F401` 即可。
"""

import sys

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass
