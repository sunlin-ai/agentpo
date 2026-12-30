"""
evaluate.py —— 离线判分脚本:对"已经保存在磁盘上的模型预测结果"单独计算准确率等指标。

在整个评测流水线中的位置:
  第一步:math_eval.py 等脚本让模型对数学题批量生成答案,把每题结果存成 jsonl 文件
        (jsonl = 每行一个 JSON 对象的文本文件),字段包括题目、gt(标准答案)、
        pred(模型预测答案的列表,同一题采样几次就有几条)等;
  第二步:本脚本读入这种文件,只做"判分 + 统计",不再调用模型推理。

判分核心是 grader.py 里的 math_equal_process():用符号计算判断预测答案与标准答案
是否在数学上等价(而不是要求字符串完全一样),例如 1/2、0.5、\\frac{1}{2} 视为同一答案。

命令行示例:
    python evaluate.py --data_name math --file_path outputs/xxx.jsonl

打印的汇总指标(JSON 格式):
  - acc: 准确率(百分比),取"第 1 次采样"的得分均值;
  - acc_pass_k: pass@k 指标(仅当代码调用传 use_pass_k=True 时计算;命令行未提供该开关);
  - type_acc: 按题目类型(代数/几何等)分别统计的准确率(样本带 type 字段时);
  - timeout_samples / empty_samples: 判分超时、模型输出为空的样本数。
"""
import math
import argparse
import numpy as np
from tqdm import tqdm
from pebble import ProcessPool
from concurrent.futures import TimeoutError

from grader import *

from parser import *
from utils import load_jsonl
from python_executor import PythonExecutor



def evaluate(data_name, prompt_type, samples: list=None, file_path: str=None, max_num_samples=None, execute=False,use_pass_k=False):
    """
    对一批样本的预测结果逐条判分,并汇总准确率等指标。

    输入(samples 与 file_path 二选一):
      - samples: 内存中的样本列表,每个元素是 dict,必须含 'pred'(模型预测答案列表);
      - file_path: jsonl 文件路径,每行一个同样格式的样本(math_eval.py 保存的即此格式);
      - data_name: 数据集名(如 "math"/"gsm8k"),决定标准答案的解析方式;
      - max_num_samples: 只判前 N 个样本(调试用);
      - use_pass_k: 是否额外计算 pass@k 指标;
      - prompt_type / execute: 当前函数体内并未使用,仅为与调用方接口保持一致而保留。
    返回三元组 (samples, result_json, score_mat):
      - samples: 每个样本被写回 'score' 字段(与 'pred' 一一对应的 True/False 列表);
      - result_json: 汇总指标字典(acc、timeout_samples 等);
      - score_mat: 得分矩阵,每行一个样本、每列对应第几次采样。
    """
    assert samples or file_path, "samples or file_path must be provided"
    # 未直接传入内存样本时,从 jsonl 文件逐行加载
    if not samples:
        samples = list(load_jsonl(file_path))
    # 统一编号:样本自带 idx(题目序号)则按 idx 去重后排序;否则用行号补一个 idx,
    # 保证后续每条样本都有稳定的唯一编号
    if 'idx' in samples[0]:
        samples = {sample['idx']: sample for sample in samples}.values()
        samples = sorted(samples, key=lambda x: x['idx']) 
    else:
        samples = [dict(idx=idx, **sample) for idx, sample in enumerate(samples)]

    # 调试用:只保留前 max_num_samples 个样本
    if max_num_samples:
        print(f"max_num_samples: {max_num_samples} / {len(samples)}")
        samples = samples[:max_num_samples]
    
    # parse gt
    # 解析标准答案:parse_ground_truth() 按各数据集自己的格式,把参考答案拆成
    # gt_cot(参考解题过程,CoT 即 Chain-of-Thought"一步步推理"文本)与 gt(最终答案)
    for sample in samples:
        sample['gt_cot'], sample['gt'] = parse_ground_truth(sample, data_name)
    # 展平判分任务:每条预测生成一个 (全局序号, 预测答案, 该题标准答案, 数据集名) 元组,
    # 一次性交给进程池并行判断"预测与标准答案是否数学等价"
    params = [(idx, pred, sample['gt'],data_name) for idx, sample in enumerate(samples) for pred in sample['pred']]

    scores = []
    timeout_cnt = 0 

    # 用 pebble 的进程池执行 math_equal_process(符号化等价判断可能很慢甚至死循环,
    # 故单条判分设 3 秒超时),超时按"答错"(False)处理并计数;tqdm 用于显示进度条
    with ProcessPool(max_workers=1) as pool:
        future = pool.map(math_equal_process, params, timeout=3)
        iterator = future.result()
        with tqdm(total=len(samples), desc="Evaluate") as progress_bar:
            while True:
                try:
                    result = next(iterator)
                    scores.append(result)
                except StopIteration:
                    break
                except TimeoutError as error:
                    print(error)
                    scores.append(False)
                    timeout_cnt += 1
                except Exception as error:
                    print(error.traceback)
                    exit()
                progress_bar.update(1) 

    # 把扁平的判分结果按样本切回:每个样本得到与 pred 等长的 score 列表,并拼成得分矩阵
    idx = 0
    score_mat = []
    for sample in samples:
        sample['score'] = scores[idx: idx+len(sample['pred'])]
        assert len(sample['score']) == len(sample['pred'])
        score_mat.append(sample['score'])
        idx += len(sample['pred'])

    # 各题采样次数可能不同,用该题最后一个得分把短行补齐,使 score_mat 成为矩形矩阵
    max_len = max([len(s) for s in score_mat])

    for i, s in enumerate(score_mat):
        if len(s) < max_len:
            score_mat[i] = s + [s[-1]] * (max_len - len(s)) # pad

    # output mean of each column of scores
    # 逐列求均值:第 j 列 = 所有题目"第 j 次采样"的准确率;acc 取第 0 列(即单次采样准确率)
    col_means= np.array(score_mat).mean(axis=0)
    mean_score = list(np.round(col_means * 100, decimals=1))

    result_json = {
        "num_samples": len(samples),
        "num_scores": len(scores),
        "timeout_samples": timeout_cnt,
        "empty_samples": len([s for s in samples if not s['pred'][-1]]),
        "acc": mean_score[0]
    }

    # pass@k 指标:每题采样 k 个答案,"k 个里至少一个正确"即算该题通过,再对全部题目求比例。
    # 这里取 k = 1,2,4,8,…(不超过总采样列数):对得分矩阵前 k 列求和,和大于 0 记 1(通过),
    # 最后求所有题目的通过率(百分比)。注意这是"至少一次通过"的宽松口径,并非无偏 pass@k 估计
    if use_pass_k:
        acc_pass_k=[]
        ids = list(2 ** np.arange(0, int(math.log2(len(col_means))) + 1))
        for id in ids:
            score_pass_k = np.array(score_mat)[:,:id].sum(axis=1)
            score_pass_k = np.where(score_pass_k > 1, 1, score_pass_k)
            col_means= np.array(score_pass_k).mean(axis=0)
            acc_pass_k.append(np.round(col_means * 100, decimals=1))
        result_json.update({"acc_pass_k": acc_pass_k})

    # each type score
    # 若样本带 type 字段(题目类型,如代数/几何/数论),按类型分别统计准确率;
    # 每题只取最后一次采样的得分(sample['score'][-1]),按类型名排序后写入 result_json
    if "type" in samples[0]:
        type_scores = {}
        for sample in samples:
            if sample['type'] not in type_scores:
                type_scores[sample['type']] = []
            type_scores[sample['type']].append(sample['score'][-1])
        type_scores = {k: np.round(np.array(v).mean() * 100, decimals=1) for k, v in type_scores.items()}
        type_scores = {k: v for k, v in sorted(type_scores.items(), key=lambda item: item[0])}
        result_json['type_acc'] = type_scores

    print(result_json)
    return samples, result_json, score_mat


def parse_args():
    """解析命令行参数:
    --data_name 数据集名(决定答案解析方式,默认 math);
    --prompt_type 提示风格(当前判分逻辑未使用);
    --file_path 待判分的预测结果 jsonl 路径(必填);
    --max_num_samples 最多判多少个样本;--execute 开关(当前函数体内未使用)。
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_name", type=str, default="math")
    parser.add_argument("--prompt_type", type=str, default="tool-integrated")
    parser.add_argument("--file_path", type=str, default=None, required=True)
    parser.add_argument("--max_num_samples", type=int, default=None)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    return args

# 脚本入口:对已保存的预测结果文件直接判分并打印指标 JSON
if __name__ == "__main__":
    args = parse_args()
    evaluate(data_name=args.data_name, prompt_type=args.prompt_type, file_path=args.file_path,
             max_num_samples=args.max_num_samples, execute=args.execute)
