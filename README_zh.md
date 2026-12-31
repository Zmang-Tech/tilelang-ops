# TileLang Operators — CUDA / CANN 双后端算子库

[English](README.md) | **简体中文**

> 仓库地址：<https://github.com/Zmang-Tech/tilelang-ops> · 分支 **`ops-v001`** —— `tilelang-ops` 的第一个算子版本。
> 使用 TileLang 实现 **全部 705 个 ATen 基础算子**，并同时适配 **NVIDIA CUDA** 与 **华为昇腾 CANN** 两个平台。

## 版本内容

- **705 / 705** 个 ATen 算子（12 个算子族），清单见 `ops_manifest.json`。
- **CUDA 后端**：全部算子在本地 **NVIDIA RTX A5000 (sm_86)** 上完成编译与运行，并与 PyTorch 2.11 ATen 参考结果进行数值比对（形状、dtype、数值）。
- **CANN 后端**：所有设备端 kernel 由同一份 TileLang 计算宏生成，并通过 TileLang Ascend 流水线 lower 为 **AscendC** 源码。在具备 CANN `bisheng` 与 `torch_npu` 的昇腾机器上，可用 `./test_ops.sh --backend cann --cann-mode run` 在 NPU 上执行同一套测试。
- **单算子入口**：`src/<op>/<op>.py`（`build_kernel(config=None, backend=...)`）与 `src/<op>/test_<op>.py`，兼容原始 `TileLangOperators` 工程脚手架。
- **验证与编译脚本**：`test_ops.sh`（全量数值 + lower 验证）与 `build.sh`（编译验证，生成 CUDA `.so` 与 AscendC 源码）。
- **调优 kernel 与性能图集**：按算子族做了 CUDA 优化（分块 GEMM、隐式 GEMM 卷积、128-bit 向量化逐元素、warp 级归约 / 融合 layer norm、radix FFT），并配套 54 点调优基准与 705 算子规范配置全量回归；图表、方法与原始数据见 [`performance/`](performance/README.md)。
- **文档**：中英文 README 与 [`performance/`](performance/README.md) 图集说明；开发指南、算子目录、验证报告与算子清单（`DEV_GUIDE.md`、`OPERATOR_CATALOG.md`、`VERIFICATION.md`、`OPS.md`、`ops_schemas.json`）保留在本地 `docs/` 工作区目录，不纳入 Git 仓库。

### 验证快照（`ops-v001`）

| 检查项 | 结果 |
| :--- | :--- |
| `./test_ops.sh --jobs 8` — 覆盖算子 | **705 / 705**（656 个 TileLang 设备 kernel 算子 + 49 个主机/元数据算子） |
| CUDA 数值验证（RTX A5000，sm_86，对照 PyTorch 2.11 ATen 参考） | **705 / 705 PASS**，0 失败（8 分片 12–35 秒，热/冷启动） |
| CANN 源码 lower 验证（`target=ascend`，全部设备 kernel） | **705 / 705 PASS**，0 失败 |
| `./build.sh --jobs 8` — 编译验证 | 双后端 **705 / 705 PASS**：CUDA 生成 `.so` 与主机/设备源码，CANN 生成 `.cu` 源码（约 13 秒） |

逐算子验证报告（`VERIFICATION.md`）与规范测试用例（`OPERATOR_CATALOG.md`）在本地由上述报告生成，不纳入 Git 仓库。

### 性能图集（RTX A5000，严格 FP32）

本版本在 705 算子库的基础上加入了按算子族的 CUDA 优化：共享内存分块 + 寄存器累加的 GEMM、带共享 halo 的隐式 GEMM 卷积、128-bit 向量化逐元素 kernel、warp 级归约与单 kernel 融合 layer norm、radix-2/4/8 FFT、单 kernel `cat`，以及宿主端 PrimFunc 缓存。基准采用 CUDA Graph 回放计时（仅 GPU kernel 时间，不含 host 开销）、交替轮次的配对中位数比值，双端关闭 TF32。

- **`mm`**：128³–1024³ 相对 cuBLAS 为 1.00–1.20×；1024³ 达到 **14.10 TFLOPS**（cuBLAS 13.32）。
- **`bmm` / `conv2d`（BS=1…16）**：`bmm` 全 BS 段快 1.18–4.15×；`conv2d` 在 BS≤4 快 1.18–1.44×，BS=8/16 约 0.89×（cuDNN 仍更强）。
- **逐元素（`add`/`gelu`/`exp`，1M–64M）**：在 HBM 带宽（~630–690 GB/s）下与 PyTorch 持平（±1–2%；唯一 0.93× 点为时钟噪声），1M 元素时较旧标量 kernel 快约 1.2–1.3×。
- **`native_layer_norm` / `sum` / `fft_fft`**：layer norm 1.66–2.35×、sum 1.01–1.50×、FFT 18 个点中 17 个更快（1.01–1.59×；仅 BS=128, N=1024 为 0.95×，已触及 DRAM 拷贝带宽下限）。
- **705 算子规范配置全量回归**：578 个可比算子中 **424 个更快（73.4%）**，几何平均 **1.27×**、中位数 **1.14×**；556 个采用 CUDA Graph 计时、22 个采用 wall-clock 计时，127 个因 host/meta、CPU 参考或输入形状可变而排除。

![GEMM（mm）吞吐与延迟随矩阵规模变化](performance/mm_tflops_scaling.png)

*GEMM（`mm`）：共享内存分块 + TM×TN 寄存器累加 + `T.Pipelined` 拷贝；1024³ 时 14.10 对 13.32 TFLOPS。*

![bmm 与 conv2d 的 Batch Size 扩展](performance/batch_size_scaling.png)

*BS 扩展：调优后的 `bmm`（1.18–4.15×）与共享 halo 隐式 GEMM `conv2d`（BS≤4 为 1.18–1.44×；BS=8/16 约 0.89×）。*

![逐元素算子带宽与延迟](performance/elementwise_bandwidth.png)

*逐元素：128-bit 向量化读写 + grid-stride 尾部处理；64M 元素时达到约 630–690 GB/s，与 PyTorch 持平。*

![相对 PyTorch/ATen 参考的数值精度](performance/precision_summary.png)

*数值精度（严格 FP32）：所测调优负载上 max_abs ≤ 1e-4、rel_l2 ≤ 4.5e-7；radix FFT 精度较旧的直接 DFT 提升 1–2 个数量级。*

![native_layer_norm 与 sum 扩展](performance/norm_reduce_scaling.png)

*每行一个 warp + 向量化读 + warp shuffle 归约：融合 `native_layer_norm`（1.66–2.35×）与 `sum`（1.01–1.50×）。*

![FFT 延迟随长度与 batch 变化](performance/fft_scaling.png)

*N≤128 采用 warp-shuffle radix-2，N=256–1024 采用共享内存 Stockham radix-4/8；18 个点中 17 个快于 cuFFT。*

![全算子规范配置回归按族汇总](performance/all_ops_regression.png)

*全算子规范配置回归：578 个可比算子的按族几何平均加速比与分布（24 个恰为 1.00×，154 个未更快）。*

**并非所有算子都更快**：2-D/3-D 与实数 FFT 仍走直接 DFT 回退（0.30–0.74×），反向 padding、grid-sampler 与 split/unbind 类算子在极小规范形状上较慢，22 个无法 graph 捕获的算子采用含 host 开销的 wall-clock 计时。完整清单与限制见 [`performance/README.md`](performance/README.md)。

完整图集（测量方法、按族优化说明、全部 7 张图的结果表、705 算子回归明细、限制与复现命令）见 [`performance/README.md`](performance/README.md)。

### 算子族划分

| 算子族 | 数量 | 覆盖范围 |
| :--- | ---: | :--- |
| `elementwise` | 251 | 一元/二元/三元逐元素公式、激活函数、原地 `_` 版本、比较、位运算/逻辑运算、逐元素反向 |
| `special` | 63 | 特殊函数（Airy、Bessel、Chebyshev/Hermite/Laguerre/Legendre 多项式、ndtr/ndtri、zeta、entr、erfcx、gamma/digamma/polygamma、不完全 gamma）、复数辅助算子 |
| `reduction` | 48 | 归约/扫描（`sum`、`mean`、`std`、`var`、`norm`、`logsumexp`、`cumsum`、`cumprod`、`cummax/cummin`、`argmax/argmin`、`amax/amin/aminmax`）、排序（`sort`、`topk`、`kthvalue`、`median`、`mode`）、`histc`、`bincount`、`searchsorted`、`bucketize`、`isin`、`segment_reduce`、`pdist`/`pairwise_distance`、`unique_*` |
| `matmul` | 17 | `mm`、`bmm`、`matmul`、`mv`、`dot`、`vdot`、`addmm`、`addbmm`、`baddbmm`、`addmv`、`addr`、`linear(+_backward)` |
| `linalg` | 21 | Cholesky 族、`linalg_inv_ex`、LU/LDL 分解与求解、QR、Householder 乘积、`ormqr`、SVD、`eig/eigvals`、三角求解、矩阵指数、叉积 |
| `fft` | 22 | `fft/ifft/rfft/irfft/hfft/ihfft` 的一维/二维/N 维变换、`fftshift/ifftshift`、`stft/istft` |
| `spatial` | 53 | `conv2d/convolution(+_backward)`、`im2col/col2im`、2D/3D 池化（含反向）、自适应/最大反池化/分数池化、反射/复制/常数填充、上采样、网格采样、仿射网格、通道/像素重排、unfold |
| `nn` | 37 | 原生/cudnn/miopen batch norm（含反向）、layer norm、group norm、embedding、BCE/MSE/SmoothL1/Huber/soft-margin/hinge/margin/multi-margin/NLL 损失（含反向）、log-sigmoid、GLU |
| `random` | 31 | `rand/randn/randint/randperm`、均匀/正态/柯西/指数/几何/对数正态/Poisson/bernoulli/multinomial、dropout 系列、带噪声 RReLU |
| `indexing` | 66 | `cat/stack/split/chunk/unbind`、gather/scatter/index_* 系列、masked 系列、`diag/diagonal/tril/triu`、`nonzero`、`repeat`、`flip/roll/rot90`、`take`、`tensor_split` |
| `meta` | 87 | 创建/填充/拷贝/类型转换（`zeros`、`ones`、`full`、`arange`、`linspace`、`logspace`、`eye`、`clone`、`copy_`、`to`、`fill_`、`zero_`、`new_*`）以及视图/布局/元数据（`view`、`reshape`、`permute`、`transpose`、`expand`、`squeeze`、`unsqueeze`、`as_strided`、`size`、`stride`、`numel`、`is_*`、`sym_*`、`item` 等） |
| `rnn` | 9 | `gru`、`lstm`、`rnn_relu`、`rnn_tanh` 以及遗留/量化 RNN 入口 |

## 快速开始

### 环境要求

- Linux，Python 3.10+
- PyTorch 2.11（已验证：`2.11.0+cu130`）与 TileLang `0.1.16`
- 运行验证需要 CUDA 工具链与 NVIDIA GPU（已验证：RTX A5000，`sm_86`）
- 可选：昇腾环境需 CANN 工具链（`bisheng`）与 `torch_npu` 以在 NPU 上运行

仓库可直接从源码目录使用，无需额外安装。

### 验证全部 705 个算子

```bash
cd tilelang-ops

# 全量验证：CUDA 数值测试 + CANN 源码 lower，自动并行分片
./test_ops.sh

# 等价的显式命令
python -m tilelang_ops.runner --backend both --json logs/verify/report.json

# 子集与常用选项
./test_ops.sh --backend cuda --jobs 8           # 仅 CUDA 数值验证
./test_ops.sh --ops add,abs,conv2d              # 指定算子
./test_ops.sh --group reduction,special         # 指定算子族
./test_ops.sh --cann-mode run                   # 在昇腾 NPU 上运行（需 torch_npu）
```

`test_ops.sh` 会先校验 705 个清单算子全部注册、`src/` 生成文件无过期，然后并行分片运行并输出 `logs/verify/report.json`。本地验证报告（`docs/VERIFICATION.md`，不提交）由以下命令生成：

```bash
python scripts/make_verification_doc.py logs/verify/report.json --build-report logs/build/report.json
```

### 编译验证

```bash
./build.sh                       # 编译全部算子的 CUDA .so 并 lower AscendC 源码
./build.sh --backend cuda --jobs 8
./build.sh --ops add,matmul --backend both
./build.sh --clean               # 先清理 build/ 再编译
```

编译产物：

```
build/<op>/cuda/<op>.cu, <op>_host.c, <op>.so, kernel_meta.json
build/<op>/cann/<op>.cu        # AscendC 源码（存在 bisheng 时同时编译 .so）
logs/build/report.json
```

### 单算子测试入口

```bash
python src/add/test_add.py --backend cuda
# 或 ./build.sh 生成后的统一测试入口：
./build/add/test_add --backend cuda
./build/gelu/test_gelu --backend both --json logs/gelu.json
```

### 基准测试与性能图集

```bash
python performance/benchmark_ops.py              # 54 点调优基准 -> performance/results.json
python performance/run_all_ops_regression.py     # 705 算子规范配置全量回归 -> performance/all_ops_results.json
python performance/plot_metrics.py               # 重新生成 performance/ 下的 7 张图
```

全算子回归在 RTX A5000 上约需 15–20 分钟（无法 graph 捕获的算子会在新进程中用 wall-clock 复测）；`benchmark_ops.py --quick` 提供缩小版冒烟测试。硬件/软件环境、计时口径、结果表与全部图表见 [`performance/README.md`](performance/README.md)。

### 作为库调用

```python
import torch
from tilelang_ops.registry import get_case, run_op

# 使用算子的默认测试配置运行：
y = run_op("abs", "cuda")

# 或显式传入输入：
x = torch.randn(1024, device="cuda")
y = run_op("abs", "cuda", inputs={"self": x})
```

每个 `OpCase` 还暴露 `make_inputs`、`reference`、`impl`、`build_kernels` 接口，详见本地开发指南 `docs/DEV_GUIDE.md`（不提交）。

## 设计说明

### 一份 TileLang 计算宏，两套代码生成

每个设备端算子只编写一次计算体（使用公共数学 API），后端包装器分别生成：

- **CUDA**：`with T.Kernel(grid, threads=threads) as bx: for tid in T.Parallel(threads): ...`
- **CANN**：`with T.Kernel(grid) as bx: with T.SimtVF(threads=threads): for tid in T.Parallel(threads): ...`

计算体采用固定的 **8 输入 + 4 输出扁平槽位**模型（`tilelang_ops/flat.py`）：所有张量以 1-D 连续缓冲区传入，未使用的槽位传入 1 元素占位缓冲。这样可以统一覆盖一元/二元/三元算子、规约输出、多输出算子（如 `max_pool*_with_indices`、`native_batch_norm`、`frexp`）以及反向算子，而无需为每个算子单独编写参数装配逻辑。

- 逐元素算子以声明式表格定义（`tilelang_ops/ops/elementwise_*.py`），由 `tilelang_ops/elementwise_core.py` 自动处理广播、dtype、原地运算与多输出。
- 复数算子通过实部视图（`torch.view_as_real` / `torch.view_as_complex`）实现，从而复用 CUDA/Ascend 的浮点流水线。
- 随机算子使用 TileLang Philox RNG（`T.rng_init` / `T.rng_rand` / `T.rng_rand_float`）并以固定种子保证可复现。
- 组合型算子（如 RNN 单元、多维 FFT、隐式矩阵展开）由多个 TileLang kernel 组合完成；`build_kernels()` 返回全部 PrimFunc，确保 CANN lower 覆盖所有子 kernel。
- 纯元数据/视图算子（`size`、`stride`、`view`、`permute`、`is_*` 等）使用主机端视图语义（`cann_mode="host"`）；所有创建/填充/拷贝/转换与计算型算子均使用 TileLang 设备 kernel。

### 仓库结构

```
tilelang_ops/
  common.py             # 后端目标、lower/编译缓存、dtype 与张量辅助
  flat.py               # 固定 8 输入/4 输出的扁平 kernel 包装（CUDA + CANN）
  registry.py           # OpCase 注册表与通用比较工具
  runner.py             # `python -m tilelang_ops.runner` 验证 CLI
  elementwise_core.py   # 声明式逐元素算子族构建器
  ops/                  # 自动发现的算子族实现
    elementwise*.py     # 251 个逐元素算子
    special/            # 特殊函数 + 复数算子
    reduction/          # 归约/扫描/排序/搜索
    matmul/             # 矩阵乘系列
    linalg/             # 矩阵分解与求解
    fft/                # FFT 系列 + STFT
    spatial/            # 卷积/池化/填充/上采样/网格采样/unfold
    nn/                 # 归一化、损失、embedding、GLU
    random/             # 随机分布、dropout、RReLU
    indexing/           # gather/scatter/index/cat/diag/tril/nonzero
    meta/               # 创建、拷贝、类型转换、视图、元数据
    rnn/                # RNN/GRU/LSTM 与遗留/量化入口
src/<op>/<op>.py        # 生成的单算子入口（build_kernel）
src/<op>/test_<op>.py   # 生成的单算子测试入口
scripts/                # 清单/覆盖率/src 生成、编译驱动、报告工具
performance/            # 基准脚本、results.json、all_ops_results.json、7 张图与说明
build.sh                # 编译验证脚本
test_ops.sh             # 全量验证脚本
ops_manifest.json       # 705 个算子与算子族映射
# 仅保留在本地（不提交，已写入 .gitignore）：
# docs/                 # OPS.md、schema、开发指南、算子目录、验证报告、编写范式
# build/ logs/ outputs/ # 构建产物与报告
```

## 验证方法

| 检查项 | 方法 |
| :--- | :--- |
| CUDA 正确性 | 每个算子构造确定性输入，在克隆输入上运行 ATen 参考实现，再在 CUDA 上运行 TileLang 实现，比较形状、dtype 与数值（按 dtype 设定 `rtol/atol`，bool/整数精确比较）。 |
| CANN 适配 | 对每个算子调用 `build_kernels(cfg, "cann")`，并逐个将 PrimFunc 通过 `tilelang.lower(..., target="ascend")` lower 为 AscendC 源码；要求设备端源码非空。存在 `torch_npu` 时，`--cann-mode run` 会在 NPU 上执行同一套数值测试。 |
| 编译验证 | `test_ops.sh` 执行时会把每个 CUDA kernel 通过 `tvm_ffi` 编译后运行；`build.sh` 另外导出每个算子的 `.so` 库，并 lower/编译全部 CANN kernel。 |
| 随机算子 | 固定种子 + 性质检查（取值范围、dtype/形状、矩统计、mask 比例、排列合法性、公式不变量）。 |
| 非唯一输出 | 特征值/SVD 采用不变量比较（排序后的谱、重构 `A V = V diag(lambda)` / 奇异值）；对顺序/并列敏感算子使用确定性输入。 |

逐算子验证报告与平台说明保留在本地 `docs/VERIFICATION.md`（不提交）。

## 说明与限制

- **本机 CANN 运行**：当前开发机为纯 CUDA 环境，未安装 CANN 工具链与 `torch_npu`。因此 CANN 适配在源码 lower 层完成验证（每个 kernel 均生成 AscendC 源码）；建议在昇腾环境使用 `./test_ops.sh --backend cann --cann-mode run` 复跑 NPU 运行时测试。
- **厂商/遗留入口**（`cudnn_batch_norm*`、`miopen_*`、`mkldnn_rnn_layer*`、`quantized_gru/lstm`）在规范测试用例上实现了与原生等价算子相同的数学语义，不调用厂商私有库。
- **随机算子**采用统计性质验证，不与 PyTorch RNG 逐 bit 比较。
- **性能**：计算密集型代表算子（`mm`/`bmm`/`addmm`、`conv2d`、连续同构逐元素、18 个归约、前向 layer norm、2 的幂 1-D 复 FFT、`cat`）已加入 CUDA 快速路径；CANN 保留通用 kernel，未做性能基准。705 算子规范回归中 578 个可比算子有 424 个更快（几何平均 1.27×）；已知落后项包括 BS=8/16 的 `conv2d`、2-D/实数 FFT、反向 padding、split/unbind 以及仅能 wall-clock 计时的动态形状算子。详见 [`performance/README.md`](performance/README.md)。
- **文档**：`docs/` 为本地工作区文档，不纳入 Git 跟踪；仓库仅提交中英文 README 与 `performance/` 图集。
- 不提交任何构建产物（`build/`、`logs/`、`outputs/` 已忽略）。

## 参考资料

- TileLang 编程范式与算子目录结构：本地 `docs/TileLang算子编写范式.md`（不提交）、`source_codes/tilelang`（`examples/`、`tilelang/language/`）。
- Ascend C 三级流水范式与 CANN 工程约定：本地 `docs/AscendC算子编写范式.md`（不提交）、`source_codes/tilelang-ascend`（`examples/`、`docs/`、`tilelang/language/`）。
- 规格驱动的算子与测试参考：`source_codes/TileOPs`（`src/tileops/_ops/`、`tests/`）。
- 算子清单与 schema（本地工作区）：`docs/OPS.md`、`docs/ops_schemas.json`。

## 许可证

MIT — 见 [LICENSE](LICENSE)。