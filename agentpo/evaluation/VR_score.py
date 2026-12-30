"""
VR_score.py —— 给已保存的模型采样结果打 VR 分(verifier reward,验证器奖励),输出 *_VRs.jsonl。

这里的"验证器"是纯规则判分,不调用任何打分模型(文件顶部导入的部分模型类是 PRM 版脚本的遗留):
对每题的每条回答,用正则查找 \\boxed{...}(数学题约定的"最终答案框"),按两条件定三档分:
    +1:上游判分正确(score 为真)且 \\boxed{} 内确有内容 —— 答案对且格式合规;
     0:写了 \\boxed{} 但答案错误(或框内为空) —— 格式对、结果错;
    -1:整条回答里没有 \\boxed{} —— 格式违规(答案无法抽取)。
三档分供 divide_dataset.py 构造 DPO 偏好对:1 当 chosen(优选),-1 当 rejected(劣选)。

用法:python VR_score.py --model_name <分词器路径> --results_path <采样结果.jsonl>
  其中 model_name 仅用于加载 tokenizer(分词器)统计每条回答的 token 长度,不加载模型权重;
  输入 jsonl 每行需含 query/question(题目)、response/code(多次回答)、score(上游判分)。
"""
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer, Qwen2Tokenizer, Qwen2Model
import torch.nn.functional as F
import json
from pathlib import Path
from tqdm import tqdm
from argparse import ArgumentParser
import re
import os

# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

# 以下三个常量中,SEP 与 PRM_STEP_SEP 是"PRM(过程奖励模型)打分版"脚本的遗留,本规则版并未使用
SEP = '\n\n'
# 采样时约定使用的系统提示:要求模型一步步推理,并把最终答案放进 \boxed{}(preprocess 会把它写入每条记录的 system 字段)
SYSTEM = 'Please reason step by step, and put your final answer within \\boxed{{}}.'
# PRM 打分时用于分隔推理步骤的特殊标记(本文件未使用)
PRM_STEP_SEP = '<extra_0>'
# PRM_STEP_SEP = '\n\n'

def brief_info(data):
    """递归生成数据的"结构概要":dict 逐键展开,list 显示 (长度, 首元素结构),
    标量显示类型名。用于快速检查 jsonl 数据的字段构成(不关心具体值)。
    输入:任意嵌套数据;输出:同结构的概要 dict/元组/字符串。"""
    info: dict[str, int|list] = {}
    if isinstance(data, dict):
        for k, v in data.items():
            info[k] = brief_info(v)
        return info
    elif isinstance(data, list):
        return (len(data), brief_info(data[0])) if len(data) > 0 else (len(data), )
    else:
        return str(type(data))
    
def preprocess(results_path: str|Path, tokenizer):
    """读入采样结果 jsonl 并做字段规整,返回 list[dict]:
    - 统一命名:question→query(题目)、code→response(该题多次采样的回答列表);
    - 写入 system 提示词字段;
    - 用 tokenizer(分词器)计算每条回答的 token_length(token 数,供后续按长度筛选)。"""
    results_path = results_path if isinstance(results_path, Path) else Path(results_path)
    with open(results_path, 'r') as f:
        results = [json.loads(line) for line in f]
    print(brief_info(results))

    for result in tqdm(results, desc="Preprocessing"):
        if 'question' in result:
            result['query'] = result.pop('question')
        if 'code' in result:
            result['response'] = result.pop('code')
        result['system'] = SYSTEM
        result['token_length'] = [len(tokenizer.encode(output)) for output in result['response']] 
        
    print(brief_info(results))
    return results

def score(results: list[dict]):
    """核心打分函数:对每题的每条回答,按"是否含非空 \\boxed{} + 上游判分 score"给出 VR 分
    (1=对且格式合规 / 0=有框但错 / -1=无框格式违规,含义见模块 docstring),
    写回每条记录的 vr_score 字段(与 response 列表一一对齐)。
    注:item['score'] 来自上游判分结果,即 math_eval 系列脚本保存 jsonl 时写入的每题得分列表。"""
    for item in results:
        vr_score = []
        for sc, resp in zip(item.get("score", []), item.get("response", [])):
            # 非贪婪匹配所有 \boxed{...}:注意答案本身含 } 时(如 \boxed{\frac{1}{2}})只截到第一个 },
            # 但用于"是否写了非空答案框"的判断已足够
            boxed_matches = re.findall(r"\\boxed{(.*?)}", resp)
            if boxed_matches:
                contains_value = any(match.strip() for match in boxed_matches)  # 确保 `\boxed{}` 内有数值
                vr_score.append(1 if sc and contains_value else 0)
            else:
                vr_score.append(-1)

        item["vr_score"] = vr_score
        # item["len"] = [len(resp) for resp in item.get("response", [])]
    
    return results
            
# 脚本入口:加载分词器 → 读入并规整采样结果 → 打 VR 分 → 写出 *_VRs.jsonl(供 divide_dataset.py 使用)
if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--model_name', type=str,
                        default="/home/tsj/OpenRLHF/hf_models/Qwen2.5-Math-7B"
                        )
    parser.add_argument('--results_path', type=str,
                        default="/home/tsj/OpenRLHF/outputs/Qwen2.5-Math-7B/math8k/train_qwen25-math-cot_-1_seed0_t0.7_s0_e-1.jsonl"
                        )
    args = parser.parse_args()
    results_path = Path(args.results_path)
    # 输出路径 = 输入文件同目录、文件名加 _VRs 后缀
    output_path = results_path.parent/f'{results_path.stem}_VRs.jsonl'

    # 只加载分词器(tokenizer)用于统计 token 长度,不加载模型权重
    tokenizer = AutoTokenizer.from_pretrained(
                args.model_name, trust_remote_code=True
            )


    results = preprocess(results_path, tokenizer)
    
    results = score(results)

    with open(output_path, 'w') as f:
        f.writelines([json.dumps(result)+'\n' for result in results])