# TachyonOps（超光算子库）— CUDA / CANN 双后端算子库

[English](README.md) | **简体中文**

> **TachyonOps（超光算子库）** · 仓库地址：<https://github.com/Zmang-Tech/tilelang-tachyon-ops> · PyPI：<https://pypi.org/project/tachyon-ops/> · 分支 **`ops-v001`** · 版本 **0.2.1**（标签 **`v0.2.1`**）。
> 使用 TileLang 以规范名称 **`tachyon_<op>`** 实现 **全部 705 个 ATen 基础算子**，同时适配 **NVIDIA CUDA** 与 **华为昇腾 CANN** 两个平台。

## 版本内容

- **705 / 705** 个 ATen 算子（12 个算子族）已按规范名称 **`tachyon_<op>`** 实现并注册（清单见 `ops_manifest.json`），例如 `tachyon_add`、`tachyon_mm`、`tachyon_bmm`、`tachyon_conv2d`、`tachyon_native_layer_norm`、`tachyon_sum`、`tachyon_fft_fft`、`tachyon_logsumexp`。不带前缀的 ATen/PyTorch 名称仅作为参考/基础名称；裸名称在 `get_case`、`run_op` 与 `--ops` 中作为便捷别名被接受，而规范文档与 API 统一使用 `tachyon_<op>`。
- **CUDA 后端**：全部算子在本地 **NVIDIA RTX A5000 (sm_86)** 上完成编译与运行，并与 PyTorch 2.11 ATen 参考结果进行数值比对（形状、dtype、数值）。
- **CANN 后端**：所有设备端 kernel 由同一份 TileLang 计算宏生成，并通过 TileLang Ascend 流水线 lower 为 **AscendC** 源码。在具备 CANN `bisheng` 与 `torch_npu` 的昇腾机器上，可用 `./test_ops.sh --backend cann --cann-mode run` 在 NPU 上执行同一套测试。
- **单算子入口**：`src/tachyon_<op>/tachyon_<op>.py`（`build_kernel(config=None, backend=...)`）与 `src/tachyon_<op>/test_tachyon_<op>.py`；编译产物为 `build/tachyon_<op>/<backend>/tachyon_<op>.{cu,so}` 以及启动脚本 `build/tachyon_<op>/test_tachyon_<op>`。
- **打包与安装**：已发布到 PyPI：[`tachyon-ops` 0.2.1](https://pypi.org/project/tachyon-ops/)（`pip install tachyon_ops`）。`pyproject.toml`（setuptools）用于构建 wheel `dist/tachyon_ops-0.2.1-py3-none-any.whl`。运行依赖（`torch`、`tilelang`、`numpy`）声明在 wheel 元数据中，pip 会自动安装；同时提供 `tachyon-ops` 命令行入口。详见[安装](#安装)。
- **验证与编译脚本**：`test_ops.sh`（全量数值 + lower 验证）与 `build.sh`（编译验证，生成 CUDA `.so` 与 AscendC 源码）。
- **调优 kernel 与性能图集**：按算子族做了 CUDA 优化（分块 GEMM、隐式 GEMM 卷积、128-bit 向量化逐元素、warp 级归约 / 融合 layer norm、radix FFT），并配套 54 点调优基准与 705 算子规范配置全量回归；图表、方法与原始数据见 [`performance/`](performance/README.md)。
- **文档**：中英文 README、[CHANGELOG.md](CHANGELOG.md)、[`performance/`](performance/README.md) 图集说明，以及已提交到 [`docs/`](docs/) 的项目文档：[开发指南](docs/DEV_GUIDE.md)、[算子目录](docs/OPERATOR_CATALOG.md)、[验证报告](docs/VERIFICATION.md)、[算子清单](docs/OPS.md) 与算子 schema（[ops_schemas.json](docs/ops_schemas.json)）。

### 验证快照（v0.2.1）

| 检查项 | 结果 |
| :--- | :--- |
| `./test_ops.sh --jobs 8` — 覆盖算子 | **705 / 705**（656 个 TileLang 设备 kernel 算子 + 49 个主机/元数据算子） |
| CUDA 数值验证（RTX A5000，sm_86，对照 PyTorch 2.11 ATen 参考） | **705 / 705 PASS**，0 失败（8 分片 12–35 秒，热/冷启动） |
| CANN 源码 lower 验证（`target=ascend`，全部设备 kernel） | **705 / 705 PASS**，0 失败 |
| `./build.sh --jobs 8` — 编译验证 | 双后端 **705 / 705 PASS**：CUDA 生成 `.so` 与主机/设备源码，CANN 生成 `.cu` 源码 |

逐算子验证报告（[`docs/VERIFICATION.md`](docs/VERIFICATION.md)）与规范测试用例（[`docs/OPERATOR_CATALOG.md`](docs/OPERATOR_CATALOG.md)）由上述报告生成并提交到 Git；重跑验证/编译脚本后可重新生成。

### 性能图集（RTX A5000，严格 FP32）

本版本在 705 算子库的基础上加入了按算子族的 CUDA 优化：共享内存分块 + 寄存器累加的 GEMM、带共享 halo 的隐式 GEMM 卷积、128-bit 向量化逐元素 kernel、warp 级归约与单 kernel 融合 layer norm、radix-2/4/8 FFT、单 kernel `cat`，以及宿主端 PrimFunc 缓存。基准采用 CUDA Graph 回放计时（仅 GPU kernel 时间，不含 host 开销）、交替轮次的配对中位数比值，双端关闭 TF32。

以下数字全部来自**最新一次严格 FP32 运行**：调优基准 [`performance/results.json`](performance/results.json)（54 个测量点，快照 **2026-12-31 11:02 +0800**）与全算子回归 [`performance/all_ops_results.json`](performance/all_ops_results.json)（705 个算子，快照 **2026-12-31 14:54 +0800**）。统计口径区分 CUDA Graph 计时、wall-clock 计时与被排除算子。

- **`tachyon_mm`**：128³–1024³ 相对 cuBLAS 依次为 1.21 / 1.00 / 1.01 / 1.08 / 1.10×；1024³ 达到 **14.17 TFLOPS**（cuBLAS 13.12）。
- **`tachyon_bmm` / `tachyon_conv2d`（BS=1…16）**：`tachyon_bmm` 全 BS 段快 1.18–4.16×；`tachyon_conv2d` 在 BS=1/2/4 快 1.44 / 1.18 / 1.21×，BS=8/16 为 0.87 / 0.84×（cuDNN 仍更强）。
- **逐元素（`tachyon_add` / `tachyon_gelu` / `tachyon_exp`，1M–64M）**：与 PyTorch 持平，0.94–1.04×；64M 元素时三个 kernel 均受 HBM 带宽限制（约 628–637 GB/s），1M 工作集部分命中 L2（约 676–766 GB/s）。唯一 0.94× 点是 16M 处的 `tachyon_add`。
- **`tachyon_native_layer_norm` / `tachyon_sum` / `tachyon_fft_fft`**：layer norm 在 BS=1/2/4/8/16 为 1.84 / 1.79 / 1.60 / 2.09 / 2.32×；sum 在 4K–64K 行为 1.50 / 1.03 / 1.01 / 1.01×（4K 行时 1198 GB/s）；`tachyon_fft_fft` 全部 18 个测量点均快于 cuFFT（1.02–1.47×）。
- **0.2.1 之后的性能迭代**：反向 padding 改为逆坐标/区间收集（`tachyon_reflection_pad2d_backward` 0.31→1.32×、`tachyon_reflection_pad3d_backward` 0.08→0.94×、`tachyon_replication_pad3d_backward` 0.30→1.03×）；`index_fill`/`index_fill_` 缓存启动器与设备暂存缓冲（0.33→1.75× / 0.12→1.00×）；adaptive max pool 只遍历有效窗口（`tachyon_adaptive_max_pool3d` 0.47→1.64×）；grid-sampler 反向将坐标显式物化（3-D 0.22→1.22×、2-D 0.62→1.20×）；NLL 前向融合归约（0.67→1.04×）；`stack` 融合拷贝（0.75→1.16×）；`upsample_nearest2d_backward` 使用预像区间（0.58→0.89×）。
- **705 算子规范配置全量回归**：578 个可比算子中 **432 个更快（74.7%）**，22 个恰为 1.00×、124 个更慢（合计 146 个未更快）；几何平均 **1.30×**、中位数 **1.14×**；556 个采用 CUDA Graph 计时（421 胜 / 113 负，几何平均 1.32×、中位数 1.15×）、22 个采用 wall-clock 计时（11 胜 / 11 负，中位数 0.96×，含 host 开销）；127 个被排除（49 个 host/meta、63 个 special 的 CPU 参考、14 个其他 CPU 参考、1 个输入形状可变算子）。

![GEMM（tachyon_mm）吞吐与延迟随矩阵规模变化](performance/mm_tflops_scaling.png)

*GEMM（`tachyon_mm`）：共享内存分块 + TM×TN 寄存器累加 + `T.Pipelined` 拷贝；128³–1024³ 为 1.00–1.21×，1024³ 时 14.17 对 13.12 TFLOPS。*

![tachyon_bmm 与 tachyon_conv2d 的 Batch Size 扩展](performance/batch_size_scaling.png)

*BS 扩展：调优后的 `tachyon_bmm`（1.18–4.16×）与共享 halo 隐式 GEMM `tachyon_conv2d`（BS=1/2/4 为 1.44 / 1.18 / 1.21×；BS=8/16 为 0.87 / 0.84×）。*

![逐元素算子带宽与延迟](performance/elementwise_bandwidth.png)

*逐元素：128-bit 向量化读写 + grid-stride 尾部处理，与 PyTorch 持平（0.94–1.04×）；64M 元素时受 HBM 带宽限制，约 628–637 GB/s。*

![相对 PyTorch/ATen 参考的数值精度](performance/precision_summary.png)

*数值精度（严格 FP32）：9 个精度代表点均处于正常 FP32 舍入范围——最大误差为 max_abs 9.92e-5 / rel_l2 4.46e-7（`tachyon_mm` 512³）；`tachyon_fft_fft` 的 max_abs 范围为 2.4e-6–3.83e-5；`tachyon_add`、`tachyon_exp`、`tachyon_bmm` 在 1e-10 下限下精确为 0。*

![tachyon_native_layer_norm 与 tachyon_sum 扩展](performance/norm_reduce_scaling.png)

*每行一个 warp + 向量化读 + warp shuffle 归约：融合 `tachyon_native_layer_norm`（1.60–2.32×）与 `tachyon_sum`（1.01–1.50×，4K 行时 1198 GB/s）。*

![FFT 延迟随长度与 batch 变化](performance/fft_scaling.png)

*N≤128 采用 warp-shuffle radix-2，N=256–1024 采用共享内存 Stockham radix-4/8；18 个点全部快于 cuFFT（1.02–1.47×）。*

![全算子规范配置回归按族汇总](performance/all_ops_regression.png)

*全算子规范配置回归：578 个可比算子的按族几何平均加速比与分布（22 个恰为 1.00×，146 个未更快）。*

**并非所有算子都更快**：未走 radix 路径的 2-D/N-D 与实数 FFT 仍使用直接 DFT 回退（0.30–0.91×；`tachyon_fft_rfft` 为 0.91×），以拷贝 kernel 物化 PyTorch 视图的 split/unbind/chunk 类算子仍为 0.21–0.32×，空张量/分配类元数据算子（`tachyon_empty*` 约 0.49–0.53×）以及 `tachyon_positive`（0.48×）/`tachyon_unfold`（0.49×）在 PyTorch 仅分配或返回视图的场景下会启动一个 kernel，依赖 host 同步的动态形状 wall-clock 算子（`tachyon_nonzero` 0.11×、`tachyon_masked_select` 0.18×、`tachyon_repeat_interleave` 0.30×）受调度/同步开销主导，batch-norm 反向变体为 0.68–0.86×，`tachyon_upsample_nearest2d_backward`（0.89×）与 `tachyon_reflection_pad3d_backward`（0.94×）仍略低于持平。22 个采用 wall-clock 计时的算子因包含 host 开销而 11 胜 11 负（中位数 0.96×）。完整清单与限制见 [`performance/README.md`](performance/README.md)。

完整图集（测量方法、按族优化说明、全部 7 张图的结果表、705 算子回归明细、限制与复现命令）见 [`performance/README.md`](performance/README.md)。

### 算子族划分

下表算子名称均采用规范形式 `tachyon_<op>`；去掉前缀的裸名称（如 `add` 对应 `tachyon_add`）是 ATen 基础名称，作为便捷别名被接受。

| 算子族 | 数量 | 覆盖范围 |
| :--- | ---: | :--- |
| `elementwise` | 251 | 一元/二元/三元逐元素公式（`tachyon_add`、`tachyon_gelu`、`tachyon_exp` 等）、激活函数、原地 `_` 版本、比较、位运算/逻辑运算、逐元素反向 |
| `special` | 63 | 特殊函数（Airy、Bessel、Chebyshev/Hermite/Laguerre/Legendre 多项式、ndtr/ndtri、zeta、entr、erfcx、gamma/digamma/polygamma、不完全 gamma）、复数辅助算子 |
| `reduction` | 48 | 归约/扫描（`tachyon_sum`、`tachyon_mean`、`tachyon_std`、`tachyon_var`、`tachyon_norm`、`tachyon_logsumexp`、`tachyon_cumsum`、`tachyon_cumprod`、`tachyon_cummax`/`tachyon_cummin`、`tachyon_argmax`/`tachyon_argmin`、`tachyon_amax`/`tachyon_amin`/`tachyon_aminmax`）、排序（`tachyon_sort`、`tachyon_topk`、`tachyon_kthvalue`、`tachyon_median`、`tachyon_mode`）、`tachyon_histc`、`tachyon_bincount`、`tachyon_searchsorted`、`tachyon_bucketize`、`tachyon_isin`、`tachyon_segment_reduce`、`tachyon_pdist`/`tachyon_pairwise_distance`、`tachyon_unique_*` |
| `matmul` | 17 | `tachyon_mm`、`tachyon_bmm`、`tachyon_matmul`、`tachyon_mv`、`tachyon_dot`、`tachyon_vdot`、`tachyon_addmm`、`tachyon_addbmm`、`tachyon_baddbmm`、`tachyon_addmv`、`tachyon_addr`、`tachyon_linear`（含 `_backward`） |
| `linalg` | 21 | Cholesky 族、`tachyon_linalg_inv_ex`、LU/LDL 分解与求解、QR、Householder 乘积、`tachyon_ormqr`、SVD、`tachyon_linalg_eig`/`tachyon_linalg_eigvals`、三角求解、矩阵指数、叉积 |
| `fft` | 22 | `tachyon_fft_fft`/`tachyon_fft_ifft`/`tachyon_fft_rfft`/`tachyon_fft_irfft`/`tachyon_fft_hfft`/`tachyon_fft_ihfft` 的一维/二维/N 维变换、`tachyon_fft_fftshift`/`tachyon_fft_ifftshift`、`tachyon_stft`/`tachyon_istft` |
| `spatial` | 53 | `tachyon_conv2d`/`tachyon_convolution`（含 `_backward`）、`tachyon_im2col`/`tachyon_col2im`、2D/3D 池化（含反向）、自适应/最大反池化/分数池化、反射/复制/常数填充、上采样、网格采样、仿射网格、通道/像素重排、unfold |
| `nn` | 37 | 原生/cudnn/miopen batch norm（含反向）、layer norm、group norm、embedding、BCE/MSE/SmoothL1/Huber/soft-margin/hinge/margin/multi-margin/NLL 损失（含反向）、log-sigmoid、GLU |
| `random` | 31 | `tachyon_rand`/`tachyon_randn`/`tachyon_randint`/`tachyon_randperm`、均匀/正态/柯西/指数/几何/对数正态/Poisson/bernoulli/multinomial、dropout 系列、带噪声 RReLU |
| `indexing` | 66 | `tachyon_cat`/`tachyon_stack`/`tachyon_split`/`tachyon_unbind`/`tachyon_unsafe_chunk`、gather/scatter/index_* 系列、masked 系列、`tachyon_diag`/`tachyon_diagonal`/`tachyon_tril`/`tachyon_triu`、`tachyon_nonzero`、`tachyon_repeat`、`tachyon_flip`/`tachyon_roll`/`tachyon_rot90`、`tachyon_take`、`tachyon_tensor_split` |
| `meta` | 87 | 创建/填充/拷贝/类型转换（`tachyon_zeros`、`tachyon_ones`、`tachyon_full`、`tachyon_arange`、`tachyon_linspace`、`tachyon_logspace`、`tachyon_eye`、`tachyon_clone`、`tachyon_copy_`、`tachyon_to`、`tachyon_fill_`、`tachyon_zero_`、`tachyon_new_*`）以及视图/布局/元数据（`tachyon_view`、`tachyon_reshape`、`tachyon_permute`、`tachyon_transpose`、`tachyon_expand`、`tachyon_squeeze`、`tachyon_unsqueeze`、`tachyon_as_strided`、`tachyon_size`、`tachyon_stride`、`tachyon_numel`、`tachyon_is_*`、`tachyon_sym_*`、`tachyon_item` 等） |
| `rnn` | 9 | `tachyon_gru`、`tachyon_lstm`、`tachyon_rnn_relu`、`tachyon_rnn_tanh` 以及遗留/量化 RNN 入口 |

## 快速开始

### 环境要求

- Linux，Python 3.10+
- PyTorch 2.11（已验证：`2.11.0+cu130`）与 TileLang `0.1.16`
- 运行验证需要 CUDA 工具链与 NVIDIA GPU（已验证：RTX A5000，`sm_86`）
- 可选：昇腾环境需 CANN 工具链（`bisheng`）与 `torch_npu` 以在 NPU 上运行
- 运行性能脚本还需绘图依赖（`matplotlib`、`Pillow`）；它们不是运行依赖。

### 安装

```bash
# 从 PyPI 安装（已发布 0.2.1；PyPI 展示名为 tachyon-ops）：
# pip 会根据 wheel 元数据自动安装运行依赖（torch、tilelang、numpy）。
pip install tachyon_ops

# 或在仓库根目录安装已构建的 wheel（同一产物）：
pip install dist/tachyon_ops-0.2.1-py3-none-any.whl

# 从源码目录进行可编辑 / 开发安装：
pip install -e .

# 需要运行性能脚本时，追加绘图依赖（matplotlib、Pillow）：
pip install -e ".[bench]"     # 或：pip install matplotlib Pillow
```

验证安装与命令行入口：

```bash
python -c "import tachyon_ops; print(tachyon_ops.__version__)"   # 0.2.1
tachyon-ops --list                                               # 705 个规范 tachyon_<op> 名称
```

`tachyon-ops` 是 `python -m tachyon_ops.runner` 的命令行入口。也可以不安装、直接在源码目录中使用仓库：辅助脚本与生成的入口会自动定位 Python 环境，并将仓库根目录加入 `sys.path`。修改打包元数据后可用 `./scripts/build_wheel.sh` 重新构建 wheel（输出：`dist/tachyon_ops-0.2.1-py3-none-any.whl`）。

### 验证全部 705 个算子

```bash
cd tilelang-tachyon-ops

# 全量验证：CUDA 数值测试 + CANN 源码 lower，自动并行分片
./test_ops.sh

# 等价的显式命令
python -m tachyon_ops.runner --backend both --json logs/verify/report.json

# 子集与常用选项（规范 tachyon_<op> 名称；裸 ATen 名称可作为别名）
./test_ops.sh --backend cuda --jobs 8
./test_ops.sh --ops tachyon_add,tachyon_abs,tachyon_conv2d
./test_ops.sh --group reduction,special
./test_ops.sh --cann-mode run                   # 在昇腾 NPU 上运行（需 torch_npu）
```

`test_ops.sh` 会先校验 705 个清单算子全部注册、`src/` 生成文件无过期，然后并行分片运行并输出 `logs/verify/report.json`。已提交的验证报告（[`docs/VERIFICATION.md`](docs/VERIFICATION.md)）由以下命令生成：

```bash
python scripts/make_verification_doc.py logs/verify/report.json --build-report logs/build/report.json
```

### 编译验证

```bash
./build.sh                       # 编译全部算子的 CUDA .so 并 lower AscendC 源码
./build.sh --backend cuda --jobs 8
./build.sh --ops tachyon_add,tachyon_mm --backend both
./build.sh --clean               # 先清理 build/ 再编译
```

编译产物：

```
build/tachyon_<op>/cuda/tachyon_<op>.cu, tachyon_<op>_host.c, tachyon_<op>.so, kernel_meta.json
build/tachyon_<op>/cann/tachyon_<op>.cu        # AscendC 源码（存在 bisheng 时同时编译 .so）
build/tachyon_<op>/test_tachyon_<op>           # 生成的单算子启动脚本
logs/build/report.json
```

组合型算子可能额外生成带 `_k1`、`_k2` 等后缀的子 kernel 文件。

### 单算子测试入口

```bash
python src/tachyon_add/test_tachyon_add.py --backend cuda
# 或 ./build.sh 生成后的统一测试入口：
./build/tachyon_add/test_tachyon_add --backend cuda
./build/tachyon_gelu/test_tachyon_gelu --backend both --json logs/gelu.json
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
import tachyon_ops
from tachyon_ops.registry import get_case, run_op

print(tachyon_ops.__version__)      # "0.2.1"
print(len(tachyon_ops.list_names()))  # 705 个规范名称，例如 "tachyon_abs"

# 使用算子的默认测试配置运行：
y = run_op("tachyon_abs", "cuda")

# 或显式传入输入：
x = torch.randn(1024, device="cuda")
y = run_op("tachyon_abs", "cuda", inputs={"self": x})

# get_case 接受规范名称；裸 ATen 名称作为便捷别名：
case = get_case("tachyon_add")       # get_case("add") 解析到同一个 case
```

首次调用 `list_names()`、`get_case()`、`all_cases()` 或 `run_op()` 时会惰性加载全部算子 case（显式 `import tachyon_ops.ops` 同样有效）。每个 `OpCase` 还暴露 `make_inputs`、`reference`、`impl`、`build_kernels` 接口，详见[开发指南](docs/DEV_GUIDE.md)。命名常量与辅助函数（`BRAND_NAME`、`PACKAGE_NAME`、`prefix_op_name`、`strip_op_prefix` 等）位于 `tachyon_ops/naming.py`。

## 设计说明

### 一份 TileLang 计算宏，两套代码生成

每个设备端算子只编写一次计算体（使用公共数学 API），后端包装器分别生成：

- **CUDA**：`with T.Kernel(grid, threads=threads) as bx: for tid in T.Parallel(threads): ...`
- **CANN**：`with T.Kernel(grid) as bx: with T.SimtVF(threads=threads): for tid in T.Parallel(threads): ...`

计算体采用固定的 **8 输入 + 4 输出扁平槽位**模型（`tachyon_ops/flat.py`）：所有张量以 1-D 连续缓冲区传入，未使用的槽位传入 1 元素占位缓冲。这样可以统一覆盖一元/二元/三元算子、规约输出、多输出算子（如 `max_pool*_with_indices`、`native_batch_norm`、`frexp`）以及反向算子，而无需为每个算子单独编写参数装配逻辑。

- 逐元素算子以声明式表格定义（`tachyon_ops/ops/elementwise_*.py`），由 `tachyon_ops/elementwise_core.py` 自动处理广播、dtype、原地运算与多输出。
- 复数算子通过实部视图（`torch.view_as_real` / `torch.view_as_complex`）实现，从而复用 CUDA/Ascend 的浮点流水线。
- 随机算子使用 TileLang Philox RNG（`T.rng_init` / `T.rng_rand` / `T.rng_rand_float`）并以固定种子保证可复现。
- 组合型算子（如 RNN 单元、多维 FFT、隐式矩阵展开）由多个 TileLang kernel 组合完成；`build_kernels()` 返回全部 PrimFunc，确保 CANN lower 覆盖所有子 kernel。
- 纯元数据/视图算子（`size`、`stride`、`view`、`permute`、`is_*` 等）使用主机端视图语义（`cann_mode="host"`）；所有创建/填充/拷贝/转换与计算型算子均使用 TileLang 设备 kernel。
- 每个算子以规范名称 `tachyon_<op>` 注册；注册辅助函数通过 `tachyon_ops.naming.prefix_op_name` 归一化裸 ATen 基础名称。生成的 `src/tachyon_<op>` 入口与 `ops_manifest.json` 使用同一套规范名称。

### 仓库结构

```
tachyon_ops/
  __init__.py           # 品牌/版本元数据与注册表导出
  _version.py           # __version__ = "0.2.1"
  naming.py             # TachyonOps 命名常量与 tachyon_* 辅助函数
  common.py             # 后端目标、lower/编译缓存、dtype 与张量辅助
  flat.py               # 固定 8 输入/4 输出的扁平 kernel 包装（CUDA + CANN）
  registry.py           # OpCase 注册表与通用比较工具
  runner.py             # `python -m tachyon_ops.runner` / `tachyon-ops` 验证 CLI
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
src/tachyon_<op>/tachyon_<op>.py       # 生成的单算子入口（build_kernel）
src/tachyon_<op>/test_tachyon_<op>.py  # 生成的单算子测试入口
scripts/                # 清单/覆盖率/src 生成、编译驱动、wheel、报告工具
performance/            # 基准脚本、results.json、all_ops_results.json、7 张图与说明
build.sh                # 编译验证脚本
test_ops.sh             # 全量验证脚本
pyproject.toml          # tachyon_ops 0.2.1 的 setuptools 打包配置
CHANGELOG.md            # 版本变更记录
ops_manifest.json       # 705 个规范 tachyon_<op> 算子与算子族映射
docs/                   # 已提交的项目文档：DEV_GUIDE.md、OPERATOR_CATALOG.md、VERIFICATION.md、OPS.md、ops_schemas.json
# 仅保留在本地（不提交，已写入 .gitignore）：
# docs/TileLang算子编写范式.md, docs/AscendC算子编写范式.md  # 本地编写范式参考资料
# build/ logs/ outputs/ # 构建产物与报告（wheel 构建到 dist/）
```

## 验证方法

| 检查项 | 方法 |
| :--- | :--- |
| CUDA 正确性 | 每个算子构造确定性输入，在克隆输入上运行 ATen 参考实现，再在 CUDA 上运行 TileLang 实现，比较形状、dtype 与数值（按 dtype 设定 `rtol/atol`，bool/整数精确比较）。 |
| CANN 适配 | 对每个算子调用 `build_kernels(cfg, "cann")`，并逐个将 PrimFunc 通过 `tilelang.lower(..., target="ascend")` lower 为 AscendC 源码；要求设备端源码非空。存在 `torch_npu` 时，`--cann-mode run` 会在 NPU 上执行同一套数值测试。 |
| 编译验证 | `test_ops.sh` 执行时会把每个 CUDA kernel 通过 `tvm_ffi` 编译后运行；`build.sh` 另外导出每个算子的 `.so` 库，并 lower/编译全部 CANN kernel。 |
| 随机算子 | 固定种子 + 性质检查（取值范围、dtype/形状、矩统计、mask 比例、排列合法性、公式不变量）。 |
| 非唯一输出 | 特征值/SVD 采用不变量比较（排序后的谱、重构 `A V = V diag(lambda)` / 奇异值）；对顺序/并列敏感算子使用确定性输入。 |

逐算子验证报告与平台说明保存在 [`docs/VERIFICATION.md`](docs/VERIFICATION.md)。

## 说明与限制

- **本机 CANN 运行**：当前开发机为纯 CUDA 环境，未安装 CANN 工具链与 `torch_npu`。因此 CANN 适配在源码 lower 层完成验证（每个 kernel 均生成 AscendC 源码）；建议在昇腾环境使用 `./test_ops.sh --backend cann --cann-mode run` 复跑 NPU 运行时测试。
- **厂商/遗留入口**（`tachyon_cudnn_batch_norm*`、`tachyon_miopen_*`、`tachyon_mkldnn_rnn_layer*`、`tachyon_quantized_gru`/`tachyon_quantized_lstm`）在规范测试用例上实现了与原生等价算子相同的数学语义，不调用厂商私有库。
- **随机算子**采用统计性质验证，不与 PyTorch RNG 逐 bit 比较。
- **性能（最新严格 FP32 运行）**：计算密集型代表算子（`tachyon_mm`/`tachyon_bmm`/`tachyon_addmm`、`tachyon_conv2d`、连续同构逐元素、18 个归约、前向 layer norm、2 的幂 1-D 复 FFT、`tachyon_cat`）以及 0.2.1 之后迭代的反向 padding、index fill、adaptive pooling、grid-sampler 反向、NLL、`stack` 与 nearest-upsample 反向均已加入 CUDA 快速路径；CANN 保留通用 kernel，未做性能基准。705 算子规范回归中 578 个可比算子有 432 个更快（几何平均 1.30×，中位数 1.14×）；已知落后项包括 BS=8/16 的 `tachyon_conv2d`（0.87 / 0.84×）、2-D/N-D 与实数 FFT（0.30–0.91×）、split/unbind/chunk（0.21–0.32×）、仅分配类元数据算子（约 0.49–0.53×）、依赖 host 同步的动态形状算子以及 batch-norm 反向（0.68–0.86×）。22 个无法 graph 捕获的算子采用含 host 开销的 wall-clock 计时（11 胜 / 11 负，中位数 0.96×）；127 个算子被排除在统计之外（49 个 host/meta、63 个 special 的 CPU 参考、14 个其他 CPU 参考、1 个形状可变算子）。详见 [`performance/README.md`](performance/README.md)。
- **精度**：调优基准为严格 FP32（双端关闭 TF32）。全部 54 个测量点中 rel_l2 最大为 5.47e-7；最大逐元素偏差为 `tachyon_mm` 在 1024³ 的 max_abs 1.98e-4（512³ 时为 9.92e-5），属于正常的 FP32 累加顺序差异；`tachyon_fft_fft` 的 max_abs 范围为 2.4e-6–3.83e-5。大累加场景建议以 rel_l2 而非逐元素 max_abs 衡量精度。
- **文档**：开发指南、算子目录、验证报告、算子清单与算子 schema 已提交到 [`docs/`](docs/)；两篇编写范式参考资料（`TileLang算子编写范式.md`、`AscendC算子编写范式.md`）保留在本地并被 Git 忽略。
- 不提交 `build/`、`logs/`、`outputs/` 下的构建产物（`build/`、`logs/`、`outputs/` 已忽略；wheel 构建到 `dist/`）。

## 参考资料

- TileLang 编程范式与算子目录结构：本地 `docs/TileLang算子编写范式.md`（不提交）、`source_codes/tilelang`（`examples/`、`tilelang/language/`）。
- Ascend C 三级流水范式与 CANN 工程约定：本地 `docs/AscendC算子编写范式.md`（不提交）、`source_codes/tilelang-ascend`（`examples/`、`docs/`、`tilelang/language/`）。
- 规格驱动的算子与测试参考：`source_codes/TileOPs`（`src/tileops/_ops/`、`tests/`）。
- 算子清单与 schema：[`docs/OPS.md`](docs/OPS.md)、[`docs/ops_schemas.json`](docs/ops_schemas.json)。

## 许可证

MIT — 见 [LICENSE](LICENSE)。
