"""模块级可 pickle 函数：供 ProcessPoolExecutor 子进程调用。

⚠️ 这些函数必须放在模块级（不能是嵌套函数/lambda），否则子进程
pickle 时找不到定义。本文件按职责拆分原 core.py 顶部的四个函数。

子进程通过 `from bigarraylist.algorithms.parallel import _sort_chunk` 路径找到定义。
"""

from __future__ import annotations

from typing import Any, TypeVar

T = TypeVar("T")


def linear_find_in_chunk(args: tuple[list[T], T, int]) -> list[tuple[int, T]]:
    """在单个 chunk 内查找所有等于 target 的元素，返回 (全局下标, 元素) 列表。"""
    chunk, target, start_index = args
    return [(i, item) for i, item in enumerate(chunk, start=start_index) if item == target]


def sort_chunk(args: tuple[Any, ...]) -> list[T]:
    """对单个 chunk 排序，返回新列表（不修改原 chunk）。

    args 形如 ``(chunk, key, reverse)``（0.3.0+）；
    向后兼容也接受 ``(chunk, key)``（reverse=False）和 ``(chunk,)``（key=None, reverse=False）。
    """
    if len(args) == 3:
        chunk, key, reverse = args
    elif len(args) == 2:
        chunk, key = args
        reverse = False
    else:
        (chunk,) = args
        key = None
        reverse = False
    return sorted(chunk, key=key, reverse=reverse)


# 有序性检查哨兵：不能用 None（元素本身可能是 None）
_NO_VALUE: Any = object()


def chunk_is_sorted(args: tuple[list[T]]) -> bool:
    """判断单个 chunk 是否升序（模块级，供子进程 pickle 调用）。

    相邻两两比较 + 提前退出（P2-1）：乱序输入（is_sorted 的常见否决场景）
    在第一对逆序处立即返回 False，不再像 ``chunk == sorted(chunk)`` 那样
    先付一次完整排序 + O(n) 拷贝；全有序输入退化为 O(n) 线性扫描
    （纯 Python 字节码，比 Timsort 的 C 比较慢，但省掉整块 sorted 拷贝的
    内存峰值）。进程池路径还要把整个 chunk pickle 传给子进程，
    传输开销本来就占大头。
    """
    (chunk,) = args
    it = iter(chunk)
    prev = next(it, _NO_VALUE)
    if prev is _NO_VALUE:
        return True
    for x in it:
        if x < prev:  # type: ignore[operator]
            return False
        prev = x
    return True


# ==================== 向后兼容别名 ====================
# 重构前这些函数在 bigarraylist.core 模块下，名字带下划线前缀。
# 现有测试 / 外部代码若直接 import，保留别名避免破坏。
_linear_find_in_chunk: Any = linear_find_in_chunk
_sort_chunk: Any = sort_chunk
_chunk_is_sorted: Any = chunk_is_sorted

__all__ = [
    "chunk_is_sorted",
    "linear_find_in_chunk",
    "sort_chunk",
]
