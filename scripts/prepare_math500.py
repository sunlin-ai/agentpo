# -*- coding: utf-8 -*-
"""
scripts/prepare_math500.py —— 准备毕业设计的数学训练/测试数据

【这个脚本干什么】
从 MATH500 数据集里，挑出难度等级为 3、4、5 的题目（比较难的题），
用【固定的随机种子】分成互不相交的两份：
  - 训练集：100 道（用来训练"协作者"模型）
  - 测试集：100 道（用来评估训练效果）
再转成 AgentPO 训练框架要求的 parquet 格式。

【为什么要固定种子】
随机种子 = 随机打乱顺序时的"抽签规则"。固定了种子，每次运行抽出来的
100 道题都完全一样，实验才可复现（别人用同样种子跑，能得到同一批题）。

【为什么训练集和测试集要不相交】
测试集是"考卷"，训练集是"练习册"。同一道题既练习又考试，模型只是
"背答案"，测不出真实推理能力，所以两者不能有重复。

【运行方法】（在仓库根目录下执行）
    pip install datasets pandas pyarrow
    python scripts/prepare_math500.py

【产物】
    data/train_level3to5_100.parquet   （训练 100 道）
    data/test_level3to5_100.parquet    （测试 100 道）
"""

import os
import random

# 国内镜像：从 hf-mirror.com 下载 HuggingFace 数据（快、可达）
# setdefault 意思是"如果环境变量里已设了 HF_ENDPOINT 就用那个，没设才用镜像"
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import pandas as pd


# 随机种子：写死成 42（惯例数字），保证每次切分结果一致、可复现。
# 论文里要写明"种子 42"，别人才能复现你的数据。
SEED = 42


def to_agentpo(sub_df: pd.DataFrame) -> pd.DataFrame:
    """
    把一批题目转成 AgentPO 训练框架要求的 parquet 格式。

    输入 sub_df 是 pandas 表格，包含列：
      - problem   题目原文
      - solution  官方逐步解答
      - answer    最终答案（短字符串）
      - level     难度等级（整数 1~5）
      - subject   学科

    输出列（AgentPO 框架要读的字段）：
      - problem      题目原文（保持不变）
      - solutions    官方解答包成列表（critic 模式要用）
      - reward_model 一个"嵌套字典"，里面放判分需要的所有信息
      - data_source  数据来源标记（判分函数用）
    """
    out = sub_df[["problem"]].copy()

    # solutions：AgentPO 的 critic 模式需要"执行者的初始解答"，
    # 这里直接把官方 solution 包成列表 [解答]。
    # 我们主要用 assistant 模式，这个字段暂时用不到，但格式要留对。
    out["solutions"] = sub_df["solution"].map(lambda s: [str(s)])

    # reward_model：这是【最关键的字段】。
    # 判分函数(reward_fn.py)要从这里读"标准答案"来判断协作者帮执行者
    # 有没有把题做对；同时把"难度等级 level"塞进来，这样日志里能记录
    # 每道题的难度，方便之后按难度做对比分析。
    #
    # 注意两个细节：
    #   1. ground_truth 必须是【裸字符串】（如 "14/3"），不能是列表！
    #      因为 reward_fn.py 的 is_equal 会做字符串拼接 "\\boxed{" + ground_truth + "}"，
    #      传列表会 TypeError。
    #   2. level 转成 int，方便之后按数值分组统计。
    def build_reward_model(row):
        return {
            "style": "rule",                          # 规则判分（不用神经网络）
            "ground_truth": str(row["answer"]),       # 标准答案（字符串，不能是列表！）
            "level": int(row["level"]),               # 难度等级，塞进来便于日志
        }
    out["reward_model"] = sub_df.apply(build_reward_model, axis=1)

    # data_source：数据来源标记。判分函数按这个字段区分不同数据集。
    # 这里统一标 "MATH500"。
    out["data_source"] = "MATH500"

    return out


def main():
    # 1) 下载并加载 MATH500 数据集（500 道题，含 problem/solution/answer/level/subject 列）
    #    split="test"：MATH500 只有一个叫 test 的分片（这里的 "test" 是
    #    HuggingFace 数据集的分片名，不是"测试集"的意思，别和后面切分混淆）。
    from datasets import load_dataset
    print("正在下载 MATH500 数据集...")
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    df = ds.to_pandas()
    print(f"MATH500 共 {len(df)} 道题")

    # 2) 只挑难度等级 3、4、5 的题（较难的题，正是毕设要研究的对象）
    pool = df[df["level"].isin([3, 4, 5])].reset_index(drop=True)
    print(f"level 3~5 共 {len(pool)} 道题")

    # 3) 用固定种子打乱顺序，再切分成 训练100 + 测试100，天然不相交
    #    random.seed(SEED) 让"打乱"这个动作每次结果都一样
    random.seed(SEED)
    idx = list(range(len(pool)))
    random.shuffle(idx)
    train_idx = sorted(idx[:100])      # 前 100 道当训练集
    test_idx = sorted(idx[100:200])    # 接下来 100 道当测试集

    # 4) 转格式并保存
    os.makedirs("data", exist_ok=True)
    to_agentpo(pool.loc[train_idx]).to_parquet(
        "data/train_level3to5_100.parquet", index=False
    )
    to_agentpo(pool.loc[test_idx]).to_parquet(
        "data/test_level3to5_100.parquet", index=False
    )

    # 5) 打印结果，人工核对
    overlap = len(set(train_idx) & set(test_idx))
    print(f"训练集 {len(train_idx)} 道，测试集 {len(test_idx)} 道，交集 {overlap} 道")
    print(f"种子 = {SEED}（复现时请保持此种子）")
    print("产物：data/train_level3to5_100.parquet 和 data/test_level3to5_100.parquet")


if __name__ == "__main__":
    main()
