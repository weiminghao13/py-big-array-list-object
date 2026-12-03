"""蓄水池抽样（Reservoir Sampling）：从总量未知的流里等概率抽 k 个。

数学保证：每个元素被选中的概率都是 k/N（N 为实际总量，无需预先知道）。
内存 O(k)，无需预知 N。大数据分析里做随机采样的必备算法。

算法：Algorithm L（Li 1994）跳步蓄水池抽样。基于"给每个元素配一个均匀
随机数、保留最小的 k 个"的次序统计量表示：维护当前第 k 小的阈值 W，
新元素的随机数 < W 才被接收。W 在两次接收之间恒定，因此"跳过多少个
元素"服从参数 W 的几何分布，可用一次对数求逆直接算出——跳过的元素
零随机调用，只在被接收的元素上消耗 O(1) 个随机数。总随机数期望
O(k·log(n/k))：1M 元素抽 100 个约 3 千次调用，算法 R 要约 100 万次。
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Generator, Iterable
from itertools import islice
from typing import TypeVar

T = TypeVar("T")


def _uniform_positive(rand: Callable[[], float]) -> float:
    """抽一个 (0, 1) 开区间均匀数。

    random() 可能返回 0.0（概率 2^-53），log(0) 无定义，遇到就重抽。
    """
    u = rand()
    while u <= 0.0:
        u = rand()
    return u


def reservoir_sample(
    stream: Iterable[T],
    k: int,
    seed: int | None = None,
) -> Generator[T, None, None]:
    """Algorithm L 跳步蓄水池抽样。

    参数：
        stream: 任意可迭代对象（不要求预知长度）
        k:      要抽取的样本数（必须 >= 1，调用方校验）
        seed:   随机种子，None 表示系统随机；传 int 可复现

    返回：生成器，产出 k 个元素（若流总量 < k，产出全部元素）

    算法（与算法 R 同分布——均匀 k-子集，但随机数消耗从 O(n) 降为
    期望 O(k·log(n/k))；同 seed 的具体输出与 0.3.0 的算法 R 不同）：
        - 先存前 k 个到 reservoir；W = 前 k 个随机数中的第 k 小（~u^(1/k)）
        - 每轮按几何分布跳过若干元素（零随机调用），接收下一个元素
          随机替换池中某一个，然后 W *= V^(1/k)（V ~ U(0,1)）
        - 一遍流式扫描结束，池中 k 个即为等概率样本
    """
    if k <= 0:
        # 公开入口 .sample() 已校验 k >= 1；模块级直调时 k<=0 返回空
        # （与旧算法 R 行为一致：k<=0 时永远不进池）
        return
    rng = random.Random(seed)
    rand = rng.random
    slot = rng.randrange
    it = iter(stream)
    reservoir: list[T] = list(islice(it, k))
    if len(reservoir) < k:
        # 流不足 k 条：全部返回（与算法 R 行为一致）
        yield from reservoir
        return

    # W = 当前"第 k 小"的均匀随机数阈值：新元素的随机数 < W 才被接收
    w = math.exp(math.log(_uniform_positive(rand)) / k)

    while True:
        # 跳步：W 固定期间每次接收概率恒为 W → 跳过数服从几何分布，
        # floor(log(u)/log(1-W)) 是精确逆变换（log1p 对小 W 数值更稳）
        if w >= 1.0:
            # w 舍入到 1.0（真值 ≈ 1-1e-16，接收概率 ≈ 1）：直接接收下一个
            skip = 0
        else:
            u = _uniform_positive(rand)
            skip = int(math.log(u) / math.log1p(-w))
        try:
            for _ in range(skip):
                next(it)  # 跳过的元素不消耗随机数
            item = next(it)  # 接收的元素
        except StopIteration:
            yield from reservoir
            return
        reservoir[slot(k)] = item
        # 更新阈值：接收随机数 u < W 的新元素后，新的第 k 小 = W * V^(1/k)
        w *= math.exp(math.log(_uniform_positive(rand)) / k)
        # w=0 下溢需要 i > ~1e308·k 个元素，实际不可达，无需防护


__all__ = ["reservoir_sample"]
