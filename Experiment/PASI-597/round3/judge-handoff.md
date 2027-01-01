第3轮 Judge 可用输出交接（Conductor 依据其公开运行输出整理）

Judge 已读第二轮结果与当前源码，确认缺少动态硬件计数器，不能据此确认瓶颈类别；将把性能事实与待验证假设分开，正式报告仍在整理。原始限制为 baseline/logs/ncu.csv 的 ERR_NVGPUCTRPERM；静态 compiler metadata 不是硬件利用率或访存计数器。

按父任务要求，证据不足不阻塞 Analyze。请立即逐个读取 round2/profile/winners.json 指向的七份真实源码、results.json/report.md，以及原 intro/benchmark，依据通用 Optimization 文档提出低置信度可验证方案。正式 round3/judge/report.md、judgements.json 可用后再吸收其输入，但不必等待这些文件才能开始直接读代码。

第二轮已完整评测21新候选+7incumbent、独立复测18，唯一失败 r2_o2_mv 为不支持 .ca + .evict_last 的 PTXAS 编译错误。abs、aminmax、mv 保留第一轮胜者；conv2d/mm/softmax/topk 采用第二轮胜者。aminmax small_out 遗留失败仍在，第三轮必须安排将修复与最佳无 out 热路径分离的候选。
