# PASI-381：K3 七算子优化实验

目标为 SpacemiT K3 的 AI CPU，未使用 GPU。范围是 abs、aminmax、topk、softmax、mv、mm、conv2d；flash attention 不参与。`baseline/` 保存原始源码和 benchmark，`round0/selected/` 保存通过正确性检查的修复起点。修复不计入三轮性能优化。

每个算子独立执行三轮：Designer 给出候选方案，Coder 从该算子上一轮已验证的胜出版本实现，Verifier 在 K3 上检查正确性并串行测量，Conductor 按证据选择。`roundN/ready/` 记录候选与父版本 SHA256；`roundN/selected/manifest.json` 记录胜出源、被拒绝候选、完整样本及选择理由。缺少任一算子时 manifest 明确为 PARTIAL，不创建未经验证的占位版本。

筛选使用原 benchmark 的形状、类型、reference 和断言；仅去除 perf 挂载等待，并将计时窗缩短为 2 秒。额外预热 5 次，记录三个独立窗口的平均耗时，以三者中位数比较，包含 Python wrapper、分配及必要布局复制。seed=20261221，CPU affinity=0–7，PyTorch threads=16。只有正确且增益超过样本波动与 1% 门槛的候选才替换 incumbent；失败和变慢的尝试也完整记录。

运行环境为 riscv64、PyTorch 2.9.1+debian、Triton 3.6.0 的 K3 CPU backend、FlagGems 5.0.2、Python 3.14.4。远端虚拟环境为 `/home/bianbu/.venv`。本地 TTIR/元数据检查不作为目标编译、正确性或性能通过的证据。源码通过 benchmark 的 importlib 加载，绕过算子注册：在目标环境激活虚拟环境后，可运行 `python Operator/benchmark/<op>_benchmark.py`，原脚本包含 30 秒等待和 60 秒计时。

正确性范围限于报告逐项列出的 forward/API 用例，不声称覆盖全部 PyTorch API、反向传播或所有输入。原有 aminmax、softmax、mv、mm、conv2d 的 BF16 后端编译限制，以及 TopK 的非最后维度限制单列；abs 和 TopK 原本支持的 BF16 必须保留。特殊值、真实 stride、尾部、out/inplace 和索引精确性按受影响路径检查；未修改 fallback 的证据复用须有源码/AST 和 SHA256 证明。

原仓库 TopK 使用 `torch.topk` fallback。实验将其替换为 Triton，故报告区分原仓库性能与纯 Triton 修复起点性能，避免把框架 fallback 与同一实现的优化轮混为一谈。

新增边界检查发现旧 aminmax 在 grid=513 时完全不写输出，以及旧 softmax 在部分重叠 out 时覆盖未读输入。旧起点与尝试保留为 superseded 证据；`aminmax_recovery/`、`softmax_recovery/` 分别保存修复后的独立正确起点及重新执行的三轮。其他五项继续自己的正确版本链。`delivery_roundN_manifest.json` 合并七项有效版本与父链；旧 AM/SM 的部分路径通过不作为整体通过。

`protocol.md` 规定测量与选择，归档内的 `history.md` 保存调用和失败路由，设计说明以各算子的后续修订为准。`merge_round.py` 合并独立验证批次，`select_round.py` 核验 aggregate PASS、源码/父版本哈希和计时样本后冻结胜出版本。

仓库保留正式源码、验证摘要、四份七项交付清单及校验工具。清单中的快照和原始证据路径以仓库根目录为基准，完整文件通过 Multica 结果附件交付；解压至仓库后可重放版本链校验。主线和恢复线各按自身 operator_scope 完成选择，`build_delivery.py` 仅在七项各三轮全部验证通过后生成合并交付清单。
