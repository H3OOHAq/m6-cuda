# M6 · Gaussian random numbers on CUDA

**Design attribution.** OpenAI’s Codex AI assistant designed the M6 variant, wrote the CUDA implementation, and ran the experiments in response to a research request. The GitHub account owner requested the investigation and hosts the repository. **The account owner did not design M6.** This is an AI-generated research prototype. The results have not been independently replicated.

**设计归属**　M6 这一具体方案由 OpenAI 的 Codex AI 助手设计。助手编写了 CUDA 实现，并在本地 GPU 上完成性能与精度测试。仓库所有者提出研究请求并托管成果，**没有参与 M6 的算法设计**。已有方法和基准代码的贡献归原作者。实验尚未经独立团队复现。

[中文技术报告](research/README.md) · [文献与同卡对照](comparison/REPORT.md) · [全输入误差分析](research/BOUND.md)

## M6-P5B · CUDA / FP64

[Integration and results / 中文说明](p5b/README.md) · [CUDA header](p5b/m6p5b.cuh) · [512 KiB table](p5b/m6p5b.dat) · [Philox example](p5b/example.cu) · [Numerical checks](p5b/BOUND.md)

**M6-P5B** maps one uniform 64-bit word to one approximate standard normal double. It uses a degree-five fixed-point polynomial on each of 16,384 segments. The coefficients and output bits differ from the original M6 and the integer baseline M6-I. The design attribution above also applies to M6-P5B.

On one RTX 4060 Laptop GPU with Xoshiro128++, P5B generated and accumulated **50.29 billion samples/s** with separate binary64 rounding, versus **38.36 billion/s** for M6-I. The [original run](p5b/results/ratios.csv), [same-machine repeat](p5b/results/repeat-ratios.csv) and [standalone benchmark](p5b/results/standalone/ratios.csv) measured **1.311×, 1.295× and 1.290×** throughput, respectively. Array writes and the full Langevin simulation showed much smaller differences. These measurements include the uniform source.

The computed absolute error bound is **9.0321 × 10⁻¹⁶** against the ideal midpoint quantile. Local reversals occur. See the [assumptions and counterexample](p5b/BOUND.md).

**中文摘要**　M6-P5B 由 OpenAI 的 Codex AI 助手设计与实现，仓库所有者提出研究请求并托管代码。每个样本单独舍入为 double 再累加时，三次同卡测试相对 M6-I 的吞吐量提升为 29.0% 至 31.1%。写入显存、完整模拟和数值精度的结果见[中文报告](p5b/README.md)。

From the repository root in a Windows developer shell with CUDA and C++17, run

```powershell
cd p5b
nvcc -std=c++17 -O3 -arch=sm_89 example.cu -o example.exe
.\example.exe
python analyze.py
cd ..
```

## How the original M6 works

M6 transforms one uniform 64-bit word into an approximate standard normal sample. The top bit controls the sign. Leading zeros and the next six bits select a segment of the normal survival quantile. A degree-seven polynomial uses three FP32 and four FP64 fused multiply-adds. The output is FP64. The device table occupies 192 KiB. Each draw consumes a fixed number of bits without rejection.

## Quick start for the original M6

From the repository root with CUDA and a compatible C++17 compiler, run the following in a Windows developer shell. The measured GPU uses sm_89.

```powershell
cd research
nvcc -std=c++17 -O3 -arch=sm_89 example.cu -o example.exe
.\example.exe
```

For integration use [m6.cuh](research/m6.cuh), [dq.cuh](research/dq.cuh) and [q6.dat](research/q6.dat). Construct one `dq::M6Table` per device and keep it alive until all kernels using its pointer have completed. See [example.cu](research/example.cu) for a Philox example.

## Original M6 results and limits

These are within-run ratios of median times for a double-well Langevin simulation with 98,304 paths on one RTX 4060 Laptop GPU. A ratio above one favors M6. The studies have different step counts and timing protocols. Compare each row within its study.

| Baseline | Uniform source | Steps per path | Baseline time / M6 time | Data |
|---|---|---:|---:|---|
| ZGauss8 | Xoshiro128++ | 50,000 | 3.10× | [Study](research/speedups.csv) |
| 256-layer Ziggurat | Xoshiro128++ | 50,000 | 1.44× | [Separate run](research/zigsde.csv) |
| Luu B.5, adapted | Philox | 20,000 | 4.12× | [Comparison](comparison/results.csv) |
| H6m, same mixed table with floating-point indexing | Philox | 20,000 | 1.26× | [Ablation](comparison/ablation_results.csv) |
| D6, same integer indexing with FP64 evaluation | Philox | 20,000 | 1.057× | [Ablation](comparison/ablation_results.csv) |

H6m and D6 are controls built for this investigation. No claim of universal speed leadership or mathematical priority is made. GPU architecture, memory pressure and precision requirements may change the ranking.

The [integer enclosure](research/BOUND.md) bounds absolute error against the ideal midpoint quantile by 1.93e−15 under the stated rounding and FMA assumptions. Local one-ULP reversals occur. The largest attainable magnitude is approximately 9.1553 standard deviations. Applications requiring a monotone inverse or more extreme tails need a different implementation.

## Reproducing the original studies

Run `python verify.py --tables` separately inside `research` and `comparison` with Python 3.11 and NumPy. These offline checks rebuild coefficients and recompute archived statistics. For fresh GPU runs see [research instructions](research/README.md) and [comparison instructions](comparison/REPORT.md). The optional cuRANDDx run requires the separate NVIDIA package. No NVIDIA SDK files or executables are included.

## Prior work and rights

Hierarchical inversion and piecewise approximation have established precedents in [Lee et al.](https://doi.org/10.1109/FPT.2006.270388), [Cheung et al.](https://doi.org/10.1109/TVLSI.2007.900748) and [Giles and Sheridan-Methven](https://doi.org/10.1145/3604935). See the [literature review](comparison/REPORT.md) for other implementations and coefficient sources.

Existing Xoshiro, ZGauss8 and Ziggurat benchmark materials retain the original project's [MIT notice](research/LICENSE). That notice identifies the source of reused materials and does not attribute the M6 design to the original copyright holder. No new repository-wide license is granted here.
