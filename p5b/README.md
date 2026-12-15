# M6-P5B · 双精度正态随机数的 CUDA 实现

M6-P5B consumes one uniform 64-bit word per sample. To integrate it, use [m6p5b.cuh](m6p5b.cuh) and [m6p5b.dat](m6p5b.dat). See the [Philox example](example.cu) for advancing generator state across launches. This is a research prototype designed and implemented by OpenAI’s Codex AI assistant. The repository owner requested the investigation and hosts the code. The owner did not design M6-P5B.

M6-P5B 基于分段逆变换。最高位决定符号，余下 63 位决定幅度。每个均匀字固定产生一个 double，无拒绝、无补抽。与 [M6-I 基线](reference/m6i.cuh)相比，P5B 将七次多项式降为五次，每层从 64 段增加到 256 段，每段从 48 字节压缩至 32 字节。表容量由 192 KiB 增至 512 KiB。新旧版本的正态输出末位可能不同。

## 1　快速接入

从仓库根目录进入 `p5b`，在已配置 CUDA 和 MSVC 的 PowerShell 中运行下列命令。测试设备采用 sm_89。

```powershell
cd p5b
nvcc -std=c++17 -O3 -arch=sm_89 example.cu -o example.exe
.\example.exe
```

- 在宿主端为每个设备构造 `m6p5b::Table table("m6p5b.dat")`。加载器检查表长度和校验值。向内核传递 `table.get()`，在所有使用者完成后再销毁对象。
- 设备端用 `m6p5b::normal(word, ptr)` 将一个完整的 64 位均匀字变换为 double。用 `m6p5b::pair(curand4(&state), ptr)` 一次生成两个样本。示例连续生成两批，保留每个线程的 Philox 状态。
- `m6p5b::normal<true>(word, ptr)` 使用整数位打包。默认路径用硬件整数转 double，再调整指数。两者均采用最近偶数舍入。实际性能取决于调用内核的指令组合。
- 应用集成只需头文件和系数表。基准测试使用的 [Xoshiro128++](../research/common.h) 和 [M6-I](reference/) 单独保留用于复现。复用的基准材料沿用原项目的 [MIT 声明](../research/LICENSE)。

## 2　性能与适用范围

同一台 GeForce RTX 4060 Laptop GPU，驱动 610.47，CUDA 13.0.88，MSVC 14.37，`-O3 -arch=sm_89 -std=c++17`。未开启快速数学。两种实现都用 Xoshiro128++，每次启动 192 个线程块，每块 256 个线程。CUDA 事件包括均匀数生成、变换与消费，表上传和校验回读在计时外。下表列出首轮中位数。G/s 表示每秒十亿个双精度标量。速度比为 M6-I 耗时除以 P5B 耗时。

| 工作负载 | M6-I | M6-P5B | 速度比与配对 95% 区间 |
|---|---:|---:|---:|
| 生成并累加 | 37.71 G/s | 47.25 G/s | 1.253× [1.204, 1.306] |
| 先独立舍入再累加 | 38.36 G/s | 50.29 G/s | 1.311× [1.285, 1.332] |
| 写入显存 | 28.25 G/s | 28.15 G/s | 0.996× [0.951, 1.013] |
| 双阱模拟，50,000 步 | 247.16 ms | 250.35 ms | 0.987× [0.968, 1.031] |
| 双阱模拟，50,000 步，高位判断 | 202.15 ms | 198.53 ms | 1.018× [0.916, 1.029] |

**如何看待 50.29 G/s。** 独立舍入使用 `__dadd_rn`，在寄存器内累加 402,653,184 个样本。写出测试将 100,663,296 个样本完整写入显存。两者的性能不可互换。P5B 同时采用新表、定点求值、合并两步的 Xoshiro 更新与硬件转换，表中给出整套实现的收益。

[首轮](results/summary.csv)和[同机复跑](results/repeat-summary.csv)保留原多算法实验中 P5B 与 M6-I 的全部计时行。发布时用仓库内的[双算法基准](bench.cu)另做了[独立编译实测](results/standalone/summary.csv)。三组独立舍入吞吐量依次为 50.29 对 38.36、47.36 对 36.58、45.30 对 35.12 G/s。三个速度比分别为 [1.311](results/ratios.csv)、[1.295](results/repeat-ratios.csv) 和 [1.290](results/standalone/ratios.csv)。运行顺序和浮动频率会影响绝对速度。尚未经其他团队或不同架构复现。

每组短测为两批各 13 轮，长测为 9 轮。每批预热一轮，轮内随机打乱算法顺序，使用相同种子。区间用批内成对重抽样 50,000 次计算。模拟每轮有 98,304 条轨迹，初值 −1，漂移 x(1−x²)，步长 0.002，噪声增量 0.02Z。记录首次达到 +1 的步号，未到达记为 0，所有轨迹均算到固定步数。对有限 double 和 +1 阈值，检查有符号高字可替代浮点比较。此优化适用于两种算法，不能把全部应用提速归给生成器。固定时长测试有右删失，无法直接给出无截断 MFPT。

## 3　精度与复现

[全输入误差核查](BOUND.md)给出绝对误差上界 9.0321×10⁻¹⁶。P5B 存在[段内逆序](results/witnesses.csv)，不适用于需要单调逆 CDF 的用途。有限输入可达的最大幅度约为 9.1553。边缘误差界不保证随机源的独立性。

在 `p5b` 目录中运行。CPU 核查使用 Python 3.11.5 和 NumPy 1.26.0，保留相邻的 `research` 目录。

| 命令 | 用途 |
|---|---|
| `python analyze.py` | 从三组逐轮 CSV 重算并核对汇总和置信区间 |
| `python generate.py` | 从头生成系数，与归档表逐字节比较 |
| `python certify.py` | 逐段核查误差、乘法范围、中心非零性和分段交界 |
| `python validate.py` | 编译并运行 GPU 核查，比较输出位、随机源和逐轨迹结果 |
| `.\benchmark.ps1` | 重新编译并测量两个实现，新结果单独写入 `fresh/` |

[数值测试](results/points.csv)包含 561,590 个输入字，两个 P5B 编码路径均与 Python 整数复算逐位相同。在 14,813 个高精度参考点上的最大绝对误差为 8.881×10⁻¹⁶。合并更新与原 Xoshiro128++ 的 100,663,296 个 64 位字全部一致。[轨迹核查](results/paths.csv)使用三个额外种子共 294,912 条轨迹，P5B 和 M6-I 首次到达标记全部相同，终态最大绝对差约 2.52×10⁻¹²。另附每种算法 12,582,912 个样本的[边缘统计](results/stats.csv)。
