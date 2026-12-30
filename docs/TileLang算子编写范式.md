# TileLang 算子编写范式与工程目录结构

> 本文档基于 [tile-ai/tilelang](https://github.com/tile-ai/tilelang) 主仓库的源码与文档整理，涵盖 TileLang 的核心编程范式、Kernel 编写流程，以及算子（示例）在仓库中的组织方式。

## 1. 编程范式：Tile 级程序模型

TileLang 的编程范式与 Ascend C 的“三级流水”有本质区别。Ascend C 要求开发者显式管理 CopyIn/Compute/CopyOut 三个阶段和 Queue 同步；TileLang 则将**一个 tile（数据块）作为基本的程序单位**，你描述“每个 tile 做什么”，编译器负责将其映射到线程、生成流水线，并插入必要的同步。

这一范式的核心抽象只有四个：**Kernel（网格）→ Parallel/Pipelined（迭代）→ Alloc（内存域）→ Copy（数据搬运）**。

### 1.1 Kernel 定义：`@T.prim_func`

TileLang kernel 是一个被 `@T.prim_func` 修饰的 TIR（TVM IR）函数，参数用 `T.Tensor` 或 `T.Buffer` 标注形状与数据类型。

```python
import tilelang
import tilelang.language as T

@T.prim_func
def add_kernel(
    A: T.Tensor((N,), "float32"),
    B: T.Tensor((N,), "float32"),
    C: T.Tensor((N,), "float32"),
):
    ...
```

形状可以是具体整数，也可以用 `T.dyn["K"]` 声明符号维度，或在内核体内直接读取 `M = A.shape[0]`。dtype 支持字符串（`"float32"`）、TileLang 类型（`T.float32`）和框架类型（`torch.float32`），编译器会自动归一化。

### 1.2 Kernel 启动：`T.Kernel`

`with T.Kernel(...)` 声明一个 tile 程序的网格。位置参数给出各轴的网格范围，返回值是当前程序在这些轴上的索引。

```python
with T.Kernel(N // BLOCK, threads=256) as bx:           # 1D 网格
with T.Kernel(N // BN, M // BM, threads=256) as (bx, by):  # 2D 网格
```

关键语义：**`T.Kernel` 内部的代码运行在 tile-program 级别，你通常不需要直接操作线程索引**。在 CUDA 目标上，一个 tile program 对应一个 thread block，`bx`/`by` 就是 `blockIdx.x`/`blockIdx.y`。需要线程级控制时，可以用 `T.get_thread_binding(0)` 获取 `threadIdx.x`，但这会限制 kernel 只能编译到支持 SIMT 线程的目标。

### 1.3 迭代表达：`T.Parallel` 与 `T.Pipelined`

TileLang 用两个高阶原语替代手写循环：

| 原语 | 语义 | 典型用途 |
| :--- | :--- | :--- |
| **`T.Parallel(ext0, ext1, ...)`** | 嵌套并行循环，编译器将迭代空间展平后按线程切分，并自动向量化 | 逐元素操作、tile 内的标量计算 |
| **`T.Pipelined(iters, num_stages=N)`** | 软件流水线，将 producer（拷贝）和 consumer（计算）跨迭代重叠 | GEMM、Attention 等计算密集型算子的主循环 |

```python
# 逐元素并行
for i, j in T.Parallel(BM, BN):
    C_local[i, j] = A_shared[i, j] + B_shared[i, j]

# 软件流水：Global→Shared 的拷贝与 tile 级 GEMM 重叠
for ko in T.Pipelined(T.ceildiv(K, BK), num_stages=3):
    T.copy(A[by * BM, ko * BK], A_s)
    T.copy(B[ko * BK, bx * BN], B_s)
    T.gemm(A_s, B_s, C_f)
```

`T.Parallel` 的设计意图是让你**用符号化数学 API（`+`、`*`、`T.max` 等）表达计算**，而不是显式调用底层向量指令；编译器会将其 lower 为目标平台的原生向量操作（在 Ascend 上即 AscendC vector 指令）。

### 1.4 内存域：`T.alloc_*`

TileLang 用 alloc 原语显式区分内存层级，这是发挥硬件性能的关键：

```python
A_s = T.alloc_shared((BM, BK), "float16")     # on-chip，block 内可见
C_f = T.alloc_fragment((BM, BN), "float32")   # per-thread 寄存器 fragment
T.clear(C_f)                                    # 清零累加器
```

完整的内存分配 API 包括 `alloc_shared`、`alloc_fragment`、`alloc_local`、`alloc_global`、`alloc_var` 等。Shared 用于 staging 从 Global Memory 搬入的 tile；Fragment 用于寄存器级累加，是 GEMM 类算子的核心累加器载体。

### 1.5 数据搬运：`T.copy`

`T.copy(src, dst)` 在内存域之间搬运 tile，extent 可以推断，也可以显式广播。

```python
T.copy(A[by * BM, ko * BK], A_s)   # Global → Shared，tile 拷贝
T.copy(C_f, C[by * BM, bx * BN])   # Fragment → Global
```

与 Ascend C 的 `DataCopy` 不同，`T.copy` 的源和目标可以是 buffer、buffer region 或 buffer load，编译器负责推导拷贝范围。

### 1.6 编译与执行：`@tilelang.jit` 或 `tilelang.compile`

TileLang 的编译模型是**即时编译（JIT）**。最简洁的方式是用 `@tilelang.jit` 装饰一个返回 `T.prim_func` 的函数：

```python
@tilelang.jit(out_idx=[-1])          # 最后一个参数为输出，自动分配并返回
def add(N, dtype="float32"):
    @T.prim_func
    def main(A: T.Tensor((N,), dtype), B: T.Tensor((N,), dtype), C: T.Tensor((N,), dtype)):
        with T.Kernel(T.ceildiv(N, 256), threads=256) as bx:
            for i in T.Parallel(256):
                idx = bx * 256 + i
                if idx < N:
                    C[idx] = A[idx] + B[idx]
    return main

kernel = add(1 << 20)                # JIT 编译，返回可调用对象
C = kernel(A, B)                     # 调用，输出由 out_idx 自动分配
```

`@tilelang.jit` 的关键参数：`out_idx` 指定输出 tensor 的索引（支持负数），`target` 指定编译目标（如 `"cuda"`、`"pto"`），`execution_backend` 可选 `"cython"`、`"nvrtc"`、`"tvm_ffi"` 等。等价的两步方式是先用 `@T.prim_func` 定义，再调用 `tilelang.compile(program, out_idx=..., target=...)`。

## 2. 一个完整的 TileLang 算子示例（GEMM）

把上述要素组合起来，一个 TileLang 风格的 GEMM kernel 如下：

```python
@tilelang.jit(out_idx=[-1])
def matmul(M, N, K, BM=128, BN=128, BK=64, num_stages=3):
    @T.prim_func
    def main(
        A: T.Tensor((M, K), "float16"),
        B: T.Tensor((K, N), "float16"),
        C: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=256) as (bx, by):
            A_s = T.alloc_shared((BM, BK), "float16")
            B_s = T.alloc_shared((BK, BN), "float16")
            C_f = T.alloc_fragment((BM, BN), "float32")
            T.clear(C_f)
            for ko in T.Pipelined(T.ceildiv(K, BK), num_stages=num_stages):
                T.copy(A[by * BM, ko * BK], A_s)
                T.copy(B[ko * BK, bx * BN], B_s)
                T.gemm(A_s, B_s, C_f)
            T.copy(C_f, C[by * BM, bx * BN])
    return main
```

这个 kernel 的结构与 Ascend C 的三级流水框架形成清晰对照：`T.Pipelined` 替代了手动的 Queue double-buffer，`T.alloc_shared`/`T.alloc_fragment` 替代了 `TPipe.InitBuffer`，`T.gemm` 替代了显式的 Cube/Vector 指令编排。

## 3. 算子目录结构

TileLang 的“算子”与 Ascend C 的工程化算子有本质差异：**TileLang 算子通常是独立的 Python 脚本，直接放在 `examples/` 下的算子类目录中，没有 `op_host/` 与 `op_kernel/` 的强制分层**。下面分别给出仓库级目录和算子级的组织方式。

### 3.1 仓库顶层结构

```
tilelang/
├── tilelang/               # DSL 核心 Python 包
│   ├── language/           # 语言前端：T.Kernel、T.Parallel、T.copy 等原语
│   ├── jit/                # JIT 编译与执行后端
│   ├── engine/             # 编译流水线编排（lower、codegen）
│   ├── autotuner/          # 自动调优
│   ├── backend/            # 后端公共基础设施（pass-pipeline 注册等）
│   ├── cuda/  rocm/  metal/  cpu/  ascend/   # 各后端特定实现
│   └── ...
├── examples/               # 跨硬件算子参考实现（核心参考区）
├── docs/                   # 官方文档（programming_guides 等）
├── src/                    # Native C++ 构建/运行时层
├── testing/                # 测试
└── CMakeLists.txt
```

`tilelang/` 是 DSL 语义层的 Python 包，`examples/` 是算子参考实现区，`src/` 是 C++ 侧的构建与运行时基础设施。后端代码按 `tilelang/<backend>/` 组织，公共的 pass-pipeline 注册、codegen 入口注册放在 `tilelang/backend/`。

### 3.2 `examples/` 的算子类目录组织

`examples/` 按**算子类别**划分为子目录，每个子目录下直接放置该算子的 Python 实现脚本，通常命名为 `example_*.py`。

```
examples/
├── gemm/                   # 矩阵乘
│   ├── example_gemm.py
│   ├── example_gemm_intrinsic.py
│   └── ...
├── flash_attention/        # FlashAttention
│   ├── example_flash_attention.py
│   └── fa_opt/
│       └── flash_attn_bhsd_expert_*.py   # Expert 模式极致优化
├── dequantize_gemm/        # 反量化 GEMM
├── linear_attention/       # 线性注意力
├── deepseek_mla/           # DeepSeek MLA
├── deepseek_nsa/           # DeepSeek NSA（Native Sparse Attention）
├── sparse_flash_attention/ # 稀疏 FlashAttention
└── ...
```

官方 README 列出的代表性示例包括 Dequantization GEMM、Flash Attention、Flash Linear Attention、Native Sparse Attention（`examples/deepseek_nsa/`）等。一个算子目录内部通常只包含一两个 `.py` 文件，**不需要单独的 CMakeLists.txt 或 Tiling 头文件**——tile 尺寸、线程数等“tiling 参数”以 Python 函数参数或模块常量的形式存在于同一脚本中。

### 3.3 算子脚本的典型内部结构

一个 `example_*.py` 内部的组织顺序基本固定：

```python
# 1. 导入
import tilelang
import tilelang.language as T

# 2. Kernel 定义（@T.prim_func 或 @tilelang.jit 包裹）
@T.prim_func
def my_kernel(...):
    ...

# 3. 编译与调用
kernel = tilelang.compile(my_kernel, out_idx=[-1], target="cuda")
C = kernel(A, B)

# 4. 正确性校验（通常用 torch 对照）
torch.testing.assert_close(C, C_ref, rtol=..., atol=...)
```

对于需要多级调优的算子（如 FlashAttention），`examples/flash_attention/fa_opt/` 下会进一步按优化级别组织（`expert_*` 脚本对应 Expert 模式的极致优化），但仍然是**脚本级组织，而非工程级分层**。

### 3.4 与 Ascend C 目录架构的关键差异

| 维度 | Ascend C（`msopgen` 工程） | TileLang（`examples/`） |
| :--- | :--- | :--- |
| 基本单位 | 一个算子是一个**工程**（目录） | 一个算子是一个**Python 脚本** |
| Host/Kernel 分离 | `op_host/` 与 `op_kernel/` 强制分离 | 不分离，kernel 定义与 Host 调用在同一脚本 |
| Tiling 文件 | 独立的 `*_tiling.h` 与 Tiling 实现 | tiling 参数作为 Python 函数参数/常量 |
| 构建入口 | `build.sh` + 三层 CMakeLists | 无构建脚本，Python 直接运行或 `@jit` 即时编译 |
| 算子间共享 | 通过 CMake 和工程模板复用 | 通过 `import` 复用 Python 函数和原语 |

如果你的目标是把一个 TileLang 算子**工程化**为可复用、可调优的组件，推荐的做法是在 `examples/` 之外建立自己的包目录，把 kernel 定义、调优参数搜索（`autotuner`）和 Host 胶水代码按 Python 模块拆分，但 TileLang 本身不规定这套结构，由使用者自行约定。

## 4. 快速上手路径

1. **安装**：`pip install tilelang`（或从源码编译以启用特定后端）。
2. **阅读官方编程指南**：`docs/programming_guides/language_basics.md` 是编程范式的权威入口；如果目标是 Ascend 后端，`tilelang/ascend/README.md` 提供了 NPU 特有的注意事项。
3. **对照 `examples/` 修改**：从 `examples/gemm/example_gemm.py` 或 `examples/flash_attention/` 起步，替换 shape、dtype 和 tiling 参数，比从零编写更高效。
4. **用 `@tilelang.jit` 即时验证**：修改后直接运行脚本，JIT 会在首次调用时编译，错误信息会携带 Python 源码位置，便于定位问题。

---

**参考来源**：TileLang 主仓库 `README.md`、`docs/programming_guides/language_basics.md`、`docs/programming_guides/control_flow.md`、`examples/` 目录结构，以及 TileLang Language Spec（wiki）。