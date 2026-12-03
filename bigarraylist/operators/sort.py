"""排序算子 mixin：sort / is_sorted / 外部排序接入。

核心改进（对比重构前）：
    - 不再内联 _external_sort 实现，改为调用 algorithms.external_sort.external_sort
    - 通过 self._get_config() 读 BigArrayConfig 的阈值，所有阈值可配
    - 默认走 streaming 模式（内存峰值 O(块数) 而非 O(数据总量)）
"""

from __future__ import annotations

import bisect as _bisect_mod
import heapq
import itertools
from collections import deque
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import Future
from typing import Any, Generic, TypeVar

from .._fast import coerce_target, fast_numeric
from ..algorithms._pool import default_workers, get_pool
from ..algorithms.external_sort import external_sort
from ..algorithms.parallel import chunk_is_sorted, sort_chunk
from ..config import BigArrayConfig
from ..utils.scale import choose_parallel_chunk_size

T = TypeVar("T")


class SortMixin(Generic[T]):
    """排序算子 mixin。不声明 __slots__（多继承冲突）。

    继承 Generic[T] 仅用于类型推导（让 T 在 mixin 内被绑定）；
    运行时通过 cooperative multiple inheritance 与 _CoreBase 组合，
    _fresh_iter / __len__ / _get_config 实际由 _CoreBase 提供。
    """

    # 协作契约：实际实现由 _CoreBase 通过 MRO 提供
    def __len__(self) -> int:  # pragma: no cover - 协作契约
        raise NotImplementedError

    def _fresh_iter(self) -> Iterator[T]:  # pragma: no cover - 协作契约
        raise NotImplementedError

    def _get_config(self) -> BigArrayConfig:  # pragma: no cover - 协作契约
        raise NotImplementedError

    def is_sorted(self, max_workers: int | None = None) -> bool:
        """判断数据是否已按升序排列。

        数值内存源用 C 单遍检查并提前退出；其他大数据按块并行（滑动窗口限制
        在飞行中的块数），同时验证块内有序及相邻块边界，一旦能判定无序就
        提前返回，不再读取后续数据。
        """
        n = len(self)
        if n <= 1:
            return True
        fast = fast_numeric(self)
        if fast is not None:
            return fast.py_is_sorted()  # type: ignore[no-any-return]

        cfg: BigArrayConfig = self._get_config()
        data = self._fresh_iter()

        # 小数据：直接流式 O(n) 判断，进程启动开销不划算
        if n < cfg.linear_parallel_threshold:
            try:
                prev: Any = next(data)
            except StopIteration:
                return True
            for item in data:
                if prev > item:
                    return False
                prev = item
            return True

        workers = max_workers or default_workers()
        chunk_size = choose_parallel_chunk_size(n, workers, cfg.parallel_chunk_min_size)
        pool = get_pool(max_workers)
        # 滑动窗口：限制在飞行中的块数。读得比 worker 判得快时，主线程在窗口满后
        # 等最旧的一块结果——块内一旦无序就能停下，不会把整条流白白读完
        window = max(2, workers * 2)
        in_flight: deque[Future[bool]] = deque()
        has_prev_tail = False
        prev_tail: Any = None
        try:
            exhausted = False
            while not exhausted:
                while not exhausted and len(in_flight) < window:
                    chunk = list(itertools.islice(data, chunk_size))
                    if not chunk:
                        exhausted = True
                        break
                    # 已跑完的块里出现无序：不必再读后续数据（只看已完成的，不阻塞）
                    if any(fut.done() and not fut.result() for fut in in_flight):
                        return False
                    # 相邻块边界逆序（第 i 块尾 > 第 i+1 块头）：读到这里即可判定，不必等 worker
                    if has_prev_tail and prev_tail > chunk[0]:
                        return False
                    prev_tail = chunk[-1]
                    has_prev_tail = True
                    in_flight.append(pool.submit(chunk_is_sorted, (chunk,)))
                # 窗口满：等最旧的一块；块内无序到这里就停
                if in_flight and not in_flight.popleft().result():
                    return False
            return True
        finally:
            # 早停/异常：取消未启动的 future（共享池保持运行）；对已完成的调用是空操作
            for fut in in_flight:
                fut.cancel()

    def _big_iter_sort(
        self,
        max_workers: int | None = None,
        key: Callable[[T], Any] | None = None,
        reverse: bool = False,
    ) -> Generator[T, None, None]:
        """大数据排序：按数据量分流。

        - 小数据（< config.linear_parallel_threshold）：直接 sorted() 物化，单进程
        - 中数据（threshold ~ external_sort_threshold）：
            * memory_parallel_sort_enabled=False（默认）：直接 sorted()——
              实测 30 万 float 走分块并行 1.139s vs sorted() 0.046s（负优化），
              1M 以内纯 C Timsort ≈ 0.15s，不值得开进程（P0-2 Step 1）
            * memory_parallel_sort_enabled=True：分块并行排序 + 内存多路归并
              （适合"CPU 核数多 + 元素比较贵"的场景），任务粒度
              max(parallel_chunk_min_size, n // (workers*4))（P0-2 Step 2）
        - 大数据（>= config.external_sort_threshold）：外部排序
          * 默认 streaming 模式：阶段 2 批量帧 load（每批 pickle_batch_size 条），
            内存峰值 = O(块数 × batch_size)，仍远小于数据总量（P0-1）
          * block 模式（external_sort_streaming_merge=False）：归并阶段所有块
            整块 load 到内存，峰值 ≈ 数据总量，但速度快 3~5 倍

        参数：
            max_workers: 进程池并行度；None 用默认
            key:         排序键函数（类似 ``sorted(data, key=...)``）；None 按元素本身排序
                         ⚠️ 多进程路径要求 key 可 pickle（模块级函数或 functools.partial）
            reverse:     True 降序，False 升序（默认）。全链路支持。

        全程操作 _fresh_iter()（外部排序内部也用），不碰 self.__data——
        可以重复调用，不会污染实例状态。
        """
        n = len(self)
        cfg: BigArrayConfig = self._get_config()

        # 小数据，或（默认关掉中数据并行分支时的）中数据：直接 sorted()。
        # 纯 C Timsort 对 1M 以内数据远快于任何多进程方案（P0-2）。
        if n < cfg.external_sort_threshold and not (
            cfg.memory_parallel_sort_enabled and n >= cfg.linear_parallel_threshold
        ):
            yield from sorted(self._fresh_iter(), key=key, reverse=reverse)  # type: ignore[type-var, arg-type]
            return

        # 大数据走外部排序（统一走 algorithms.external_sort）
        if n >= cfg.external_sort_threshold:
            yield from external_sort(
                self._fresh_iter(),
                n,
                config=cfg,
                max_workers=max_workers,
                key=key,
                reverse=reverse,
            )
            return

        # 中数据（memory_parallel_sort_enabled=True 才到这里）：
        # 分块并行排序 + 内存多路归并；共享池 + 大块粒度（P0-2 Step 2）
        data = self._fresh_iter()
        workers = max_workers or default_workers()
        chunk_size = choose_parallel_chunk_size(n, workers, cfg.parallel_chunk_min_size)

        pool = get_pool(max_workers)
        futures: list[Any] = []
        try:
            while True:
                chunk = list(itertools.islice(data, chunk_size))
                if not chunk:
                    break
                futures.append(pool.submit(sort_chunk, (chunk, key, reverse)))
            sorted_chunks = [fut.result() for fut in futures]
        except BaseException:
            for fut in futures:
                if not fut.done():
                    fut.cancel()
            raise

        yield from heapq.merge(*sorted_chunks, key=key, reverse=reverse)

    def _external_sort(
        self,
        max_workers: int | None = None,
        key: Callable[[T], Any] | None = None,
        reverse: bool = False,
    ) -> Generator[T, None, None]:
        """外部排序（向后兼容别名）。

        重构后实际实现位于 algorithms.external_sort.external_sort。
        本方法仅作为旧调用入口（如有人写 self._external_sort(...)）。
        """
        cfg: BigArrayConfig = self._get_config()
        yield from external_sort(
            self._fresh_iter(),
            len(self),
            config=cfg,
            max_workers=max_workers,
            key=key,
            reverse=reverse,
        )

    def _binary_search(
        self,
        target: T,
        max_workers: int | None = None,
        key: Callable[[T], Any] | None = None,
    ) -> Generator[tuple[int, T], None, None]:
        """二分查找（先排序，再 bisect）。

        数值内存源且无 key 时在 C 排序副本上直接二分（py_bisect_range），
        不再把整个数组物化成 list；target 与后端类型不兼容时退回物化 +
        bisect。其他源沿用三级排序分流后物化。随后夹出 [left, right) 命中区间，
        返回 (排序后下标, 命中元素)，而不是原始数据下标。
        """
        fast = fast_numeric(self) if key is None else None
        if fast is not None:
            v = coerce_target(fast, target)
            if v is not None:
                left, right = fast.py_sorted_copy(False).py_bisect_range(v)
                for i in range(left, right):
                    # 命中元素与 v 等值且同类型（int 源即 target，float 源为 float）
                    yield (i, v)
                return
            sorted_list: list[T] = fast.py_sorted_copy(False).py_to_list()
        else:
            sorted_iter: Generator[T, None, None] = self._big_iter_sort(
                max_workers=max_workers, key=key
            )
            sorted_list = list(sorted_iter)
        if key is None:
            left = _bisect_mod.bisect_left(sorted_list, target)  # type: ignore[call-overload]
            right = _bisect_mod.bisect_right(sorted_list, target)  # type: ignore[call-overload]
        else:
            # Python 3.10+ bisect 支持 key 参数（对 list 元素和 target 都应用 key）
            left = _bisect_mod.bisect_left(sorted_list, target, key=key)  # type: ignore[call-overload]
            right = _bisect_mod.bisect_right(sorted_list, target, key=key)  # type: ignore[call-overload]
        for i in range(left, right):
            yield (i, sorted_list[i])


__all__ = ["SortMixin"]
