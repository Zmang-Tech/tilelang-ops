以下是基于 Ascend C 官方编程范式整理的算子开发指南文档，可直接保存为 `.md` 文件使用。内容涵盖了核函数定义、流水线编程模型，以及 `msopgen` 生成的标准工程目录架构。

---

# Ascend C 算子开发指南：编程范式与标准工程架构

> 本文档基于 CANN 官方文档整理，适用于 Ascend C 自定义算子的工程化开发。

## 1. 编程范式概述

Ascend C 的编程范式是一种 **流水线式（Pipeline）** 的编程模型。AI Core 内部的执行单元（Vector、Cube、DMA 等）异步并行地处理指令，从输入数据到输出数据需要经过多个阶段任务的处理。

Ascend C 将算子核内的处理程序划分为多个**流水任务**，通过 **Queue（队列）** 完成任务间通信和同步，并通过 **Pipe（资源管理模块）** 统一管理内存、事件等资源。

## 2. Vector 编程范式（三级流水）

Vector 编程范式是最基础的算子实现范式，将算子流程分为 **CopyIn → Compute → CopyOut** 三个基本任务。

### 2.1 三个基本阶段

| 阶段 | 职责 | 关键操作 |
| :--- | :--- | :--- |
| **CopyIn** | 将输入数据从 Global Memory 搬运到 Local Memory（Unified Buffer） | `AllocTensor` → `DataCopy` → `EnQue` |
| **Compute** | 从 Local Memory 获取数据并执行矢量计算 | `DeQue` → 计算 API → `EnQue` |
| **CopyOut** | 将计算结果从 Local Memory 搬运回 Global Memory | `DeQue` → `DataCopy` → `FreeTensor` |

**TPosition 逻辑内存位置**：Ascend C 用 `TPosition` 抽象表达各级别存储，隐藏硬件架构细节。

| TPosition | 映射的物理内存 | 用途 |
| :--- | :--- | :--- |
| `GM` | Global Memory | 全局存储 |
| `VECIN` | Unified Buffer | 矢量计算搬入数据的存放位置 |
| `VECOUT` | Unified Buffer | 矢量计算搬出数据的存放位置 |
| `VECCALC` | Unified Buffer | 临时变量 |

### 2.2 编程代码框架

```cpp
AscendC::TPipe pipe;           // 创建全局资源管理
AscendC::TQue<QuePosition::VECIN, 2> queIn;   // CopyIn 队列（double buffer）
AscendC::TQue<QuePosition::VECOUT, 2> queOut; // CopyOut 队列

// Init 阶段
pipe.InitBuffer(queIn, 2, 1024);   // 开启 double buffer，将数据一分为二，实现流水并行
pipe.InitBuffer(queOut, 2, 1024);

for (/* 遍历数据分片 */) {
    // CopyIn 阶段
    auto tensor = queIn.AllocTensor<float>();
    AscendC::DataCopy(tensor, gm, len);
    queIn.EnQue(tensor);

    // Compute 阶段
    auto tensorIn = queIn.DeQue<float>();
    auto tensorOut = queOut.AllocTensor<float>();
    AscendC::Abs(tensorOut, tensorIn, len);
    queIn.FreeTensor(tensorIn);
    queOut.EnQue(tensorOut);

    // CopyOut 阶段
    auto tensorOut = queOut.DeQue<float>();
    AscendC::DataCopy(gmOut, tensorOut, len);
    queOut.FreeTensor(tensorOut);
}
```
上述框架清晰展示了三级流水的结构，`double buffer` 是提升流水线并行度的关键手段。

## 3. 核函数（Kernel）定义规范

核函数是算子在 Device 侧的入口，需遵循以下定义规则：

- 使用 **`__global__`** 限定符，标识它是一个核函数，可被 `<<<>>>` 调用。
- 使用 **`__aicore__`** 限定符，标识该核函数在 Device 侧 AI Core 上执行。
- 入参统一使用 **`GM_ADDR`** 宏修饰。

```cpp
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    KernelAdd op;
    op.Init(x, y, z);
    op.Process();
}
```

核函数内通常调用算子类的 `Init`（内存初始化）和 `Process`（核心逻辑）方法。核函数的调用是**异步**的。

## 4. 算子类（Kernel 类）实现

算子类封装了 `Init`、`Process` 以及 `CopyIn`/`Compute`/`CopyOut` 等私有成员函数，是三级流水范式的具体承载者。

```cpp
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z)
    {
        // 设置 Global Tensor 内存地址
        // 通过 TPipe 为输入输出 Queue 分配内存
    }
    __aicore__ inline void Process()
    {
        CopyIn();
        Compute();
        CopyOut();
    }
private:
    __aicore__ inline void CopyIn()  { /* ... */ }
    __aicore__ inline void Compute() { /* ... */ }
    __aicore__ inline void CopyOut() { /* ... */ }
};
```
`Init` 完成 GM 地址绑定和 Queue 内存分配，`Process` 串联三级流水。

## 5. 标准算子工程目录架构

### 5.1 `msopgen` 生成的标准工程结构

使用 `msopgen` 工具创建算子工程后，会生成一套完整的模板目录。以 `AddCustom` 算子为例，**粗体文件**是开发者需要修改的核心文件，其余文件通常无需改动。

```
AddCustom/
├── build.sh                    # 编译入口脚本
├── CMakeLists.txt              # 算子工程的 CMakeLists.txt
├── CMakePresets.json           # 编译配置项
├── cmake/
│   ├── config.cmake
│   ├── func.cmake
│   ├── intf.cmake
│   ├── makeself.cmake
│   └── util/                   # 算子工程编译所需脚本及公共编译文件
├── framework/                  # 算子插件实现文件目录（单算子模型生成不依赖，通常无需关注）
├── op_host/                    # Host 侧实现文件
│   ├── **add_custom_tiling.h** # 算子 tiling 定义文件
│   ├── **add_custom.cpp**      # 算子原型注册、shape 推导、信息库、tiling 实现
│   └── CMakeLists.txt
├── op_kernel/                  # Kernel 侧实现文件
│   ├── **add_custom.cpp**      # 核函数代码实现
│   └── CMakeLists.txt
└── scripts/                    # 自定义算子工程打包相关脚本
```

**核心实现文件一览**：

| 文件 | 职责 |
| :--- | :--- |
| `op_host/add_custom.cpp` | 算子原型定义（`OpDef` 继承类）、Shape 推导、Tiling 实现、算子注册 |
| `op_host/add_custom_tiling.h` | Tiling 数据结构定义 |
| `op_kernel/add_custom.cpp` | 核函数定义与算子类实现（三级流水） |

> 官方说明：目录中的**粗体文件**是后续开发需要修改的文件，其他文件无需修改。

### 5.2 另一种常见组织方式：按算子划分

当工程包含**多个算子且各算子独立性较高**时，按算子划分目录更便于维护——每个算子的 Host、Kernel、Tiling 文件放在同一目录下，新增算子只需添加一个独立子目录。

```
ops/
├── add_custom/
│   ├── add_custom_kernel.cpp   # 核函数实现
│   ├── add_custom_tiling.h     # Tiling 数据结构定义
│   └── CMakeLists.txt
├── add_custom2/
│   └── ...
└── ...
```

### 5.3 工程目录的组织原则

算子工程的目录组织**并非固定不变**，只要 `CMakeLists.txt` 正确传入源文件并通过 `npu_op_*` 系列接口声明核函数信息，多种组织方式均可编译通过。选择依据可归纳为：

| 组织方式 | 特点 | 适用场景 |
| :--- | :--- | :--- |
| **按 Host/Kernel 划分** | Host 和 Kernel 代码分目录，三层 CMakeLists | 单算子或少量算子，`msopgen` 默认结构 |
| **按算子划分** | 每个算子一个独立目录，自维护源文件清单 | 多算子工程，算子间独立性高 |
| **完全平铺** | Host、Kernel、Tiling 文件全部放在同一目录 | 极简场景，依赖 CMake 正确传参 |

## 6. 编译与部署流程

1. **生成工程**：`msopgen gen -i add_custom.json -f tf -c ai_core-{SocVersion} -lan cpp -out ./output_data`
2. **实现算子**：修改 `op_host/` 下的原型与 Tiling，修改 `op_kernel/` 下的核函数与算子类。
3. **编译**：执行 `build.sh`，生成自定义算子安装包（`.run` 文件）。
4. **安装**：`./custom_opp_<os>_<arch>.run`，算子包会部署到 `opp/vendors/<vendor_name>/` 目录下。
5. **调用**：编译完成后自动生成单算子 API，形式为“两段式接口”（`XxxGetWorkspaceSize` + `Xxx`）。

---

**参考来源**：CANN 官方文档（编程范式、核函数、工程创建、编译部署等章节）。