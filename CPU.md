PASI-482 已完成七个 CPU 算子的三轮优化。

最终源码位于 `Operator/code/triton_cpu/`。本机原目录实际使用下划线；flash attention 未纳入本次任务。代码包括 Triton、PyTorch 和内嵌 C++ 的 CPU 实现。每个文件的候选来源和 SHA-256 见 `Iteration/PASI-482/version-manifest.json`。

使用本机已安装的 Triton CPU 虚拟环境：Python 3.10.12、PyTorch 2.14.1+cpu、Triton 3.8.0+cpu。CPU 为 AMD EPYC 9654，测试固定 CPU 0–7、8 个线程。版本和计时汇总见 `Iteration/PASI-482/`；完整环境、测试与知识库记录作为附件交付在 Multica issue PASI-482。需要 Triton CPU 后端、PyTorch、支持 OpenMP 的 C++ 编译器以及与源码编译参数匹配的 x86 SIMD 指令集；首次调用原生实现时会在本机同步编译。

从仓库根目录快速验证 mm：

```bash
source ~/.venvs/triton-cpu/bin/activate
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=ACTIVE BENCH_SECONDS=5 PERF_WAIT_SEC=0 taskset -c 0-7 python Operator/benchmark/mm_benchmark.py
```

其余算子可运行同目录对应的 benchmark 脚本。基准会先检查正确性，再进行包含分配和分发开销的 CPU 计时。完整实验使用多次试验与隔离进程交错复测，统计口径见各轮 Profiler 报告。

当前 CPU 接口保留输入实现的范围：连续、非空 FP16/FP32 CPU 张量；aminmax/softmax 为受支持宽度的末轴操作，topk 为受支持 k 范围的一维操作，conv2d 的 groups=1。详细约束见源码，正确性范围见报告。

实验记录包包含初始快照、所有候选、每轮选择、知识卡、SQLite 数据库、命令、逐试次统计和错误记录。各轮制卡快照保留所有候选的历史卡片；最终有效案例库剔除了失败版本，以数据库和最终知识卡为准。其中历史绝对路径用于本轮溯源；重跑历史清单时需改为解压位置。逐调用压缩 CSV、编译缓存和编译产物未重复打入记录包。

本机硬件计数器不可用；报告中的逻辑带宽与吞吐由计时推算。跨轮耗时比与当轮重测基线的比较分别记录，参见 `Iteration/PASI-482/final-summary.md` 和 `Iteration/PASI-482/selection-history.csv`。
