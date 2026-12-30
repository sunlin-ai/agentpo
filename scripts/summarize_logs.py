# -*- coding: utf-8 -*-
"""
scripts/summarize_logs.py —— 离线统计推理日志，得到平均 token 消耗 / Pass@1

【这个脚本干什么】
训练时 reward_manager_agentpo.py 会把每条样本的推理信息逐条写成 JSONL 日志
（默认路径 AGENTPO_LOG_PATH 指定的文件，字段见下）。本脚本读这个日志，
统计出毕设要求的两个核心指标：
  1. 平均 token 消耗（总 token、协作者总 token、执行者总 token）
  2. Pass@1（答案正确率）
并按难度等级(level)分组，方便之后做对比分析。

【日志字段】（reward_manager_agentpo.py 写入的 log_entry）
  run_id            实验编号
  question          问题原文
  level             难度等级 3/4/5
  hint_text         协作者提示文本
  actor_input       执行者输入（拼好的 prompt）
  actor_output      执行者解答
  collab_in_tokens  协作者输入 token
  collab_out_tokens 协作者输出 token
  collab_total_tokens  协作者总 token
  actor_in_tokens   执行者输入 token
  actor_out_tokens  执行者输出 token
  actor_total_tokens   执行者总 token
  total_tokens      总 token
  is_correct        对错 0/1

【运行方法】
    python scripts/summarize_logs.py /path/to/reasoning_log.jsonl

【产物】控制台打印统计表（也可以改代码导出 CSV）。
"""

import json
import sys
from collections import defaultdict


def stat(log_path: str) -> None:
    """读取 JSONL 日志，统计平均 token 消耗与 Pass@1。"""
    rows = []
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    if not rows:
        print("日志为空，请检查 AGENTPO_LOG_PATH 是否指向正确的文件。")
        return

    n = len(rows)

    def mean(values):
        return sum(values) / len(values) if values else 0.0

    # ---- 总体统计 ----
    print("=" * 60)
    print(f"样本数: {n}")
    print("-" * 60)
    print(f"平均总 token 消耗:       {mean([r['total_tokens'] for r in rows]):.2f}")
    print(f"  平均协作者总 token:    {mean([r.get('collab_total_tokens', 0) for r in rows]):.2f}")
    print(f"    协作者输入 token:    {mean([r.get('collab_in_tokens', 0) for r in rows]):.2f}")
    print(f"    协作者输出 token:    {mean([r.get('collab_out_tokens', 0) for r in rows]):.2f}")
    print(f"  平均执行者总 token:    {mean([r.get('actor_total_tokens', 0) for r in rows]):.2f}")
    print(f"    执行者输入 token:    {mean([r.get('actor_in_tokens', 0) or 0 for r in rows]):.2f}")
    print(f"    执行者输出 token:    {mean([r.get('actor_out_tokens', 0) or 0 for r in rows]):.2f}")
    correct = sum(r['is_correct'] for r in rows)
    print(f"Pass@1:                  {correct / n:.4f}  ({correct}/{n})")
    print("=" * 60)

    # ---- 按难度等级分组 ----
    level_groups = defaultdict(list)
    for r in rows:
        level_groups[r.get('level')].append(r)

    print("\n按难度等级分组:")
    print("-" * 60)
    print(f"{'level':<8}{'样本数':<8}{'平均总token':<14}{'Pass@1':<10}")
    for level in sorted(level_groups, key=lambda x: (x is None, x)):
        g = level_groups[level]
        gc = sum(r['is_correct'] for r in g)
        label = "None" if level is None else str(level)
        print(f"{label:<8}{len(g):<8}{mean([r['total_tokens'] for r in g]):<14.2f}{gc/len(g):<10.4f}")
    print("=" * 60)

    # ---- 按 run_id 分组（消融实验用） ----
    run_groups = defaultdict(list)
    for r in rows:
        run_groups[r.get('run_id')].append(r)
    if len(run_groups) > 1:
        print("\n按 run_id 分组（消融实验对比）:")
        print("-" * 60)
        print(f"{'run_id':<20}{'样本数':<8}{'平均总token':<14}{'Pass@1':<10}")
        for rid in sorted(run_groups):
            g = run_groups[rid]
            gc = sum(r['is_correct'] for r in g)
            print(f"{str(rid):<20}{len(g):<8}{mean([r['total_tokens'] for r in g]):<14.2f}{gc/len(g):<10.4f}")
        print("=" * 60)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python scripts/summarize_logs.py <日志文件路径>")
        print("示例: python scripts/summarize_logs.py /home/agentpo/runs/AgentPO/xxx/reasoning_log.jsonl")
        sys.exit(1)
    stat(sys.argv[1])
