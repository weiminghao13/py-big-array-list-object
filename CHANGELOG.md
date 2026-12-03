# Changelog

本项目所有重要变更都会记录在此文件中。
格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/)。

## [Unreleased]

### 修复
- **float 源快路崩溃**：`map` / `filter` / `reduce` / `count_if` 与 ≥1M 的
  `sum` / `min` / `max` 并行聚合，此前对 float 源误调用 `Float64Array` 未实现的
  方法（`py_map` / `py_filter` / `py_reduce` / `py_count_if` / `py_*_parallel`），
  直接抛 `AttributeError`。现在这批快路仅对 `Int64Array` 生效，float 源回退
  通用 Python 路径（结果正确；后续可为 Float64Array 补齐对应 C 实现恢复快路）。
  新增回归测试锁死该行为。

### 优化
- **`build_buckets` 三项热点修复**（1M int：1.005s → 0.773s，Python 峰值
  139.9MB → 61.1MB）：`key_func=None` 不再走恒等 lambda（建桶与 `find` 均
  元素直查）；整批桶缓冲直接 `pickle.dump`，免 `dump_batches` 内部重建 list
  的那次拷贝（`_hash_bucket_distinct` 同款）；新增配置
  `bucket_max_buffered_entries`（默认 262_144，0/负数不限）封顶所有桶批缓冲
  的元素总数——此前峰值 = min(n, 桶数 × pickle_batch_size)，均匀数据下几乎
  全部数据滞留内存到收尾才落盘。
- **`chunk_is_sorted` 相邻比较 + 提前退出**：`is_sorted` 非数值进程池路径的
  块级判断从 `chunk == sorted(chunk)`（整块排序 + O(n) 拷贝）改为相邻两两
  比较、首次逆序立即返回 False。262k 乱序块 47.9ms → 0.0ms；全有序块
  3.1ms → 4.2ms（纯 Python 循环比 Timsort 慢 ~36%，换取省掉整块拷贝）。
  数值源不受影响（C 单遍检查在前）。
- **`sample` 换 Algorithm L 跳步蓄水池抽样**：随机调用次数从 O(n)
  （每元素一次 `randint`）降为期望 O(k·log(n/k))——1M 元素抽 100 个实测
  200.7ms → 24.5ms（8.2x）。分布与算法 R 等价（穷举 + 段频 chi² 检验无偏）。
  ⚠️ 同 seed 的具体输出与 0.3.0 不同（算法替换；库从不承诺跨版本锁定随机输出）。
- **`binary_search` 数值快路不再物化 list**：`Int64Array` / `Float64Array` 新增
  C 级 `py_bisect_range`，直接在排序副本上二分（1M int 源省掉一次 N 个 Python
  对象的分配）。命中元素与 `target` 等值且同类型（float 源为 float）；唯一可见
  差异：产出的是 `target` 的值而非源数组里的那个对象，源元素为 `-0.0`、`target`
  为 `0.0` 时产出 `0.0`（`find` 的数值快路本就如此）。超出 int64 范围的 `target`
  正常返回未命中。
- **降序归并去掉逐元素包装**：外部排序与内存并行排序的降序归并改用
  `heapq.merge(..., reverse=True)`，删除 `operators/sort.py` 与
  `algorithms/external_sort.py` 里重复的 `_ReverseWrapper`。相等元素的先后顺序
  不变（保持输入顺序，与 `sorted(..., reverse=True)` 一致）。
- **float 源 `sum` / `min` / `max` 恢复多线程快路**：`Float64Array` 补齐
  `py_sum_parallel` / `py_min_parallel` / `py_max_parallel`，≥ `fast_parallel_threshold`
  的 float 源不再只能走串行 C 版。⚠️ 该量级下 float `sum` / `avg` 改为分段求和，
  结果可能与之前的串行累加相差末位（通常更接近精确值）；`min` / `max` 的 NaN
  语义与内置 `min` / `max` 一致。
- **`is_sorted` 提前返回**：非数值大数据路径读流时实时检查相邻块边界，并以
  滑动窗口（`workers × 2` 块）限制在飞行中的块数——一旦能判定无序就返回，
  不再读取后续数据，也不会像之前那样先把整条流排进进程池。本机 3M 字符串
  实测：块间违例 357 ms → 2 ms，块内违例 120 ms → 27 ms，完全有序 364 ms → 172 ms。
- **切块下沉到 C**：`_parallel_find` / `is_sorted` / 内存并行排序用
  `list(itertools.islice(...))` 取代逐元素 `append` 循环。
- **`FastListResult.sum`** 改用内置 `sum()`（原为逐元素 lambda 的 `reduce`）。

### 清理（无引用死代码）
- 移除 `BigArrayConfig.chunk_size_map` 字段与 `_DEFAULT_CHUNK_MAP` 常量：
  配置项从未被任何读取点使用（⚠️ 若有外部代码传过 `chunk_size_map=...`
  构造参数，升级后会收到 `TypeError`——该参数本来就不生效）。
- 移除 `_fast` 的 `fast_int64` / `fast_float64` / `_fast_numeric`（统一入口
  `fast_numeric` 已覆盖），`fileio` 的 `item_file_iter` / `dump_sorted_frames`，
  `parallel` 的 `bisect_find_in_chunk`（及其 `algorithms` 重导出与兼容别名），
  `Int64Array.py_map_filter_sum`，`StreamMixin._avg`，`_CoreBase._copy_iter`。

### 文档
- `docs/architecture.md`：版本头更新至 0.3.0；分层图补 `_fast` 层；
  排序分流表对齐现行默认（内存并行排序 opt-in）；外部排序 streaming 模式
  改为批量帧描述；新增"数值快路径"章节；临时文件清单补 `big_stream_*` /
  `big_distinct_*`。
- `docs/api_reference.md`：补 `length` 参数与 `from_stream`；`sort` 补
  `key`/`reverse`；新增 `sort_numeric` / `view` / 聚合方法；`LazyChain` 终结
  算子补 `min`/`max`/`sum`/`avg`；`BigArrayConfig` 表删 `chunk_size_map` 并补
  齐全部现行字段。
- README：快速开始链式示例的输出注释修正为 `[30, 40, 50, 90, 60]`；
  质量工具（133 个测试、严格 mypy）；设计要点对齐批量帧 + C 归并；
  项目结构补 `_fast/` / `fileio` / `_pool` / `benchmarks`。
- `examples/demo.py` 两处预期输出注释修正；`from_stream` / `external_sort`
  docstring 对齐批量帧格式。

## [0.3.0] - 2026-08-25

### 新增
- **`from_stream()` 类方法**：从一次性流（generator/iterator）构造，自动磁盘落盘，
  内存 O(1)，可处理远超内存的数据量。落盘后数据可重复迭代，所有算子正常工作。
- **构造函数 `length` 参数**：当 source 没有 `__len__` 但可重复迭代时（如文件对象、
  自定义可迭代类），手动指定长度可跳过 `list()` 物化，真正惰性构造。
- **`sort(reverse=True)`**：全链路支持降序，包括小数据（sorted）、中数据（分块并行+
  多路归并）、大数据（external_sort）。归并阶段通过 `_ReverseWrapper` 取反比较实现。
- **聚合方法**：`min(key=, default=)` / `max(key=, default=)` / `sum()` / `avg()` /
  `count()`，单遍 O(n) O(1) 内存。BigArrayList 和 LazyChain 均支持。
- **`__repr__`**：`print(arr)` 显示 `BigArrayList(len=1000000, source=list)`，
  不再是裸内存地址。
- **Cython 数值快路径层（`_fast`）**：int64/float64 紧凑数组后端，`sort` /
  `find` / `in` / `sum` / `min` / `max` / `distinct` / `is_sorted` / `view` /
  `map` / `filter` 等算子在数值内存源上走 C 实现；结果按 (源id, 源长度) 实例级缓存。
  `.pyd` 未编译时全部静默回退纯 Python。
- **自描述二进制帧（`algorithms/fileio.py`）**：内部临时文件统一批量帧格式
  （每批 `pickle_batch_size` 条），纯数值批走 int64/float64 原生字节帧零 pickle。
- **外部排序 C 多路归并（`merge_ops`）**：streaming 模式下同类型纯数值帧在 C 层
  归并（k 路堆），混合/非数值帧回退 `heapq.merge`；纯数值块阶段 1 直接主进程
  C 排序落盘，不再进进程池。
- **共享懒加载进程池（`algorithms/_pool.py`）**：进程级复用，省掉 Windows spawn
  冷启动；早停时仍取消未启动任务，池由 atexit 兜底关闭。
- **`view()` / `sort_numeric()`**：数值源零拷贝切片视图与显式 C 排序入口。

### 优化
- **`find()` 真正惰性早停**：改用滑动窗口（workers*2 个飞行任务），按块顺序 yield，
  调用方 break/close() 时取消所有未启动的 chunk 任务。之前是一次性提交全部 chunk，
  早停时剩余 chunk 白跑。
- **构造函数简化**：移除冗余的 Generator 二次检查分支（generator 不可能有 `__len__`，
  原分支永远走不到），逻辑更清晰。
- **内部临时文件批量帧化（P0-1）**：外部排序落盘、分桶建桶、from_stream 落盘
  从逐条 pickle 改为批量帧，读写快 13~37 倍。

### 向后兼容
- 所有旧 API 签名不变，`BigArrayList(source)` 行为与 0.2.0 完全一致。
- `sort_chunk` 函数兼容旧的 2 元组/1 元组调用格式。

## [Unreleased]

### 工程化
- 项目结构从"脚本项目"重构为标准 Python 包：新增 `bigarraylist/` 包，源码拆为
  `core.py`（BaseBigArrayList）/ `api.py`（BigArrayList）/ `scale.py`（ScaleHelper）。
- 新增 `pyproject.toml`：声明项目元信息与 Python 版本要求。
- 测试迁移到 `tests/`，并从 `unittest` 改写为 `pytest` 函数风格 + `conftest` 共享
  fixtures；拆为 `test_core` / `test_api` / `test_scale` 三个模块，新增 3 个用例，
  共 46 个测试全过。
- 引入代码质量护栏：`ruff`（格式化 + Lint，全绿）、`mypy`（静态类型，moderate 配置）、
  `pre-commit`（提交前自动 ruff）。
- 新增 `.gitignore`、`LICENSE`(MIT)、`docs/`、`examples/`。

### 代码质量（由 ruff / mypy 驱动）
- `core.py`：把 `_extract_bucket_idx` 里的内联 `import re` 提到模块顶部。
- `core.py`：`cycle()` / `_append_iter()` 的 `for ...: yield` 改为 `yield from`。
- `core.py`：`__contains__` 改用 `any()` 表达。
- `core.py`：外部排序阶段 2 的 `for ...: files.append(open(...))` 改为
  `files.extend(...)`。

## [0.1.0] - 2026-08-23

### 新增
- **惰性流核心**：`BaseBigArrayList` 提供 `_fresh_iter()` 独立迭代器机制，所有算子
  零副作用、可重复调用；`__next__` 遵循标准 `StopIteration` 协议，`.cycle()` 提供无限循环。
- **CRUD 算子**：`append` / `remove` / `replace` / `insert`，全部惰性、不物化。
- **查找**：
  - `find`：线性并行查找（多进程分块），惰性、可早停。
  - `binary_search`：先排序后 bisect，返回排序后下标。
  - `bucket_find`：哈希分桶 + 单桶扫描，返回原始下标，临时桶文件 finally 清理。
  - `sample`：蓄水池抽样，O(k) 内存，无需预知总量。
  - `build_index`：二级索引 dict[key] -> list[下标]。
  - `auto_find`：按数据量自动选线性 / 分桶策略。
- **排序**：三级分流——<10w 直接 `sorted()`、10w~100w 内存多进程分块排序、≥100w
  外部排序（整块 pickle 落盘 + heapq.merge 多路归并，临时文件清理）。
- **流式算子**：`map` / `filter` / `reduce` / `slice` / `distinct` / `concat` /
  `chain` / `group_by` / `count_if`，全部惰性、非物化。
- **量级助手**：`ScaleHelper`（十万 / 百万 / 千万 / 亿）+ `choose_chunk_size`
  （内存排序，100~1000/块）+ `choose_external_sort_chunk_size`（外部排序，目标 32 块、
  单块 100k~5M）。
