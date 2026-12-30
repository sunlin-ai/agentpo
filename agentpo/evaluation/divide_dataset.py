"""
divide_dataset.py —— 把"带 VR 打分的模型采样结果"整理成 DPO 训练用的偏好数据对。

术语解释:
  - VR(verifier reward,验证器奖励):由 VR_score.py 打的三档规则分——
    1 = 答案正确且写了 \\boxed{}(数学题约定的最终答案框);0 = 写了 \\boxed{} 但答案错;
    -1 = 没写 \\boxed{}(格式违规,答案无法抽取);
  - DPO(Direct Preference Optimization,直接偏好优化):一种模型对齐训练方法,
    训练数据是 (query, chosen, rejected) 三元组,即同一问题下"更好的回答"与"更差的回答",
    让模型学会偏向前者。

本脚本对每道题(query)按如下规则挑一对回答:
  - chosen(优选):优先取 VR=1 的正确回答中"最长且 token 数不超 max_tokens"的一条
    (回答更长通常意味着推理更完整);没有正确回答时,退而取最长的 VR=0 回答;
  - rejected(劣选):优先随机取一条 VR=-1 的格式违规回答;没有负样本时按兜底规则
    用 VR=0 的回答充当;chosen/rejected 任一凑不出来就跳过这道题。

输入:--results_path 指向 VR_score.py 输出的 *_VRs.jsonl;
输出:同目录下的 *_VRs_dpo.jsonl,每行一个偏好数据对(含双方回答、奖励值与 token 长度)。

注意:第 1 行导入的 detect_hacking 模块在本仓库中不存在,需先提供该模块脚本才能运行。
"""
from detect_hacking import brief_info,Solution
import json
from pathlib import Path
from argparse import ArgumentParser
from dataclasses import dataclass
import random

def get_dpo_data_vr(results: list[dict], max_tokens: int = 2048):
    """把逐题采样结果转换成 DPO 偏好数据对列表。

    输入:
      results: 列表,每个元素是一道题的采样结果 dict,含字段
        query(题目文本)、response(该题多次采样得到的回答文本列表)、
        vr_score(与 response 一一对齐的 VR 分,取值 1/0/-1)、
        token_length(每条回答的 token 数);
      max_tokens: chosen 回答允许的最大 token 长度,超长的正确回答会被跳过
        (若全部超限,则只能选其中最长的)。
    输出:
      dpo_data 列表,每项含 query、chosen_response/chosen_reward/chosen_length、
      reject_response/reject_reward/reject_length。
    """

    dpo_data = []
    
    for item in results:
        responses = item.get("response", [])
        vr_scores = item.get("vr_score", [])
        context_lengths = item.get("token_length", [])
        query = item.get("query", "")
        
        # 筛选正样本、负样本
        # 按 VR 分三档归类:1=正确回答(正样本)、-1=格式违规(负样本)、0=格式对但答错(零样本,中性)
        positive_samples = [(resp, length) for resp, score, length in zip(responses, vr_scores, context_lengths) if score == 1]
        negative_samples = [(resp, length) for resp, score, length in zip(responses, vr_scores, context_lengths) if score == -1]
        zero_samples = [(resp, length) for resp, score, length in zip(responses, vr_scores, context_lengths) if score == 0]

        # 选择正样本
        if positive_samples:
            positive_samples = sorted(positive_samples, key=lambda x: -x[1])  # 按照长度降序排列
            # 从长到短找第一条 token 数 < max_tokens 的正确回答;若全部超限,
            # next() 取默认值 positive_samples[0](即最长的那条)
            chosen_response, chosen_length = next(
                ((resp, length) for resp, length in positive_samples if length < max_tokens), 
                positive_samples[0]
            )
            chosen_reward = 1
        elif zero_samples:
            zero_samples = sorted(zero_samples, key=lambda x: -x[1])  # 按照长度降序排列
            chosen_response = zero_samples[0][0]  # 选择最长的 `zero_sample`
            chosen_reward = 0
        else:
            continue  # 如果没有正样本和零样本，跳过

        # 选择负样本
        if negative_samples: #如果有负样本，就直接随便选一个
            reject_response, reject_length = random.choice(negative_samples)
            reject_reward = -1
        elif (not negative_samples) and positive_samples and zero_samples: #如果在有正样本的情况下，没有负样本，就零样本随机选
            reject_response, reject_length = random.choice(zero_samples)
            reject_reward = 0
        elif zero_samples and (not positive_samples) and len(zero_samples) > 1:  #如果没有正样本，就随机选择剩下的 `zero_samples` 作为负样本
            reject_response, reject_length = random.choice(zero_samples[1:])
            reject_reward = 0
        else:
            continue  # 没有负样本可选，跳过

        # 组装一条 DPO 训练样本:题目 + 优选回答(带奖励/长度) + 劣选回答(带奖励/长度)
        dpo_data.append({
            "query": query,
            "chosen_response": chosen_response,
            "chosen_reward": chosen_reward,
            "chosen_length": chosen_length,
            "reject_response": reject_response,
            "reject_reward": reject_reward,
            "reject_length": reject_length
        })
    
    return dpo_data


# 脚本入口:读入 VR_score.py 产出的 *_VRs.jsonl → 生成 DPO 偏好对 → 写出 *_VRs_dpo.jsonl
if __name__=="__main__":
    #raise TypeError('undone')
    parser = ArgumentParser()
    parser.add_argument('--results_path', type=str,
                        default="/home/tsj/OpenRLHF/outputs/Qwen2.5-Math-7B/math8k/train_qwen25-math-cot_-1_seed0_t0.7_s0_e-1_VRs.jsonl"
                        )
    args = parser.parse_args()
    results_path = Path(args.results_path)
    # 输出路径 = 输入文件同目录、文件名加 _dpo 后缀(如 xxx_VRs.jsonl → xxx_VRs_dpo.jsonl)
    output_path = results_path.parent/f'{results_path.stem}_dpo.jsonl'
    
    with open(results_path, 'r') as f:
        results = [json.loads(line) for line in f]
    
    # brief_info(来自 detect_hacking 模块)打印数据的嵌套结构概要(各字段类型/列表长度),便于人工核对
    print(brief_info(results))

    # 核心转换:按 VR 分为每道题挑选 chosen/rejected 偏好对(凑不齐的题会被跳过)
    outputs = get_dpo_data_vr(results)


    print(brief_info(outputs))

    with open(output_path, 'w') as f:
        f.writelines([json.dumps(output)+'\n' for output in outputs])