"""
answer_anylse.py —— 多答案聚合判分工具:一题采样多个答案时,按不同策略"投票/加权"选出最终答案,再判对错。

术语解释:
  - 多数投票(majority vote):出现次数最多的答案作为最终答案;
  - ORM(Outcome Reward Model,结果奖励模型):只看最终答案给整条回答打分;
  - PRM(Process Reward Model,过程奖励模型):给推理的每一步打分,可衍生出
    "取最低步骤分""最后一步分"等不同的答案权重;
  - 策略名 → 聚合函数 的映射表 AGG_FN_MAP 由 vote_utils 模块提供。

典型用法:被上层评测脚本调用 judge_ans(),衡量"采样 n 个答案 + 聚合"后的单题正确率。

注意:
  1. 本文件第 1 行导入的 vote_utils 模块在本仓库中不存在,需先提供该模块才能运行;
  2. 文件名 anylse 疑为 analysis 的笔误(按"只增不改"规则保留原样)。
"""
from vote_utils import (
    MAJORITY_VOTE,
    PRM_MIN_MAX,
    PRM_MIN_VOTE,
    PRM_LAST_VOTE,
    PRM_LAST_MAX,
    AGG_FN_MAP,
)
from typing import Any, Callable, Dict, Optional, List, Union
import numpy as np
# 备查用的聚合策略清单:多数投票 + 4 种基于 PRM 分数的策略
# (本文件内未直接使用该列表,仅供上层脚本引用/挑选策略)
CHOSEN_AGGR_METHODS = [
    MAJORITY_VOTE,
    PRM_MIN_MAX,
    PRM_MIN_VOTE,
    PRM_LAST_MAX,
    PRM_LAST_VOTE,
]
# 答案抽取失败时的占位符:聚合前会把等于它的候选答案剔除
INVALID_ANS = "[invalid]"

def judge_ans(
    problem_str: str,
    extracted_groundtruth: str,
    output_list: List[str],
    v_list: List[float],
    aggration_mode: str,
    extract_answer_fn,
    judge_correct_fn,
    normalize=False,
):
    """对一道题的多个候选答案做聚合,并判定聚合结果是否正确。

    输入:
      problem_str: 题目原文;extracted_groundtruth: 已抽取好的标准答案;
      output_list: 模型对同一题的多个候选回答(全文);
      v_list: 与 output_list 一一对齐的奖励分数(ORM/PRM 打的);
      aggration_mode: 聚合策略名(必须是 vote_utils.AGG_FN_MAP 中存在的键);
      extract_answer_fn: 从回答文本中抽取最终答案的函数(抽不到时返回 INVALID_ANS);
      judge_correct_fn: 判断"聚合答案与标准答案是否等价"的函数;
      normalize: 策略名含 "orm" 时,是否先把分数线性归一化到 [0,1](仅对 [-1,1] 打分有意义)。
    输出:1 = 聚合出的最终答案正确;0 = 错误或所有候选答案均无效。
    """
    ans_list = [extract_answer_fn(txt) for txt in output_list]
    # 先从每条回答文本中抽取答案,再把无效答案(等于 INVALID_ANS 的)连同其分数一起剔除
    valid_ans_list, valid_v_list = [], []
    for i, ans in enumerate(ans_list):
        if ans != INVALID_ANS:
            valid_ans_list.append(ans)
            valid_v_list.append(v_list[i])
    # 所有候选答案都无效时直接判 0 分
    if len(valid_ans_list) == 0:
        return 0

    # ORM 类策略可选做分数归一化:平移到非负再缩放到 [0,1],避免负分干扰加权聚合
    if "orm" in aggration_mode and normalize:
        # score_normalization: this is only necessary for [-1, 1] values
        valid_v_list = np.array(valid_v_list)
        valid_v_list -= valid_v_list.min()
        valid_v_list /= valid_v_list.max() + 1e-3
        valid_v_list = valid_v_list.tolist()
    # 按所选策略(多数投票/PRM 加权等)从候选答案中聚合出唯一的最终答案,再与标准答案比对判分
    aggregated_ans = AGG_FN_MAP[aggration_mode](valid_ans_list, valid_v_list)

    return (
        1 if judge_correct_fn(problem_str, extracted_groundtruth, aggregated_ans) else 0
    )
