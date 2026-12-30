"""math_inference.py —— 数学评测流水线的早期/简化版脚本（与 math_eval.py 同源）。

【一句话功能】与 math_eval.py 基本相同：加载数学基准数据集 → 用 vLLM 或
HuggingFace 批量推理 → 提取 \\boxed{} 答案 → 数学等价判分 → 输出 acc 指标。

【与 math_eval.py 的区别】（阅读时请以 math_eval.py 为准，本文件更像历史存档）
- 少了 --top_k 与 --use_pass_k 参数：不计算 pass@k（k 次采样至少对一次即通过）；
- setup() 不统计每个数据集的耗时；
- main() 不保存得分矩阵 score_mat.npy；
- 判分调用 `all_samples, result_json = evaluate(...)` 只解包 2 个值，而当前
  仓库的 evaluate.py 实际返回 3 个值 (samples, result_json, score_mat)，
  因此本脚本按现状运行到该行会抛 ValueError（疑似未同步更新的遗留问题）；
- 输出处理循环里残留一个无实际作用的 pass 占位语句。
仓库的 scripts/test.sh 调用的是 math_eval.py，未引用本文件。

【名词速查】vLLM=高吞吐大模型推理引擎；tokenizer=文本与 token 序列互转的分词器；
\\boxed{}=LaTeX 答案框记号，模型把最终答案写在里面便于程序提取；
temperature=温度采样（0 为贪心解码，越高越随机）；few-shot=在题目前附示范例题；
n_sampling=每题独立采样次数（多数投票/pass@k 的数据基础）。
"""
import random
import os
import argparse
import time
# vLLM：高吞吐推理引擎；LLM 为离线批量推理类，SamplingParams 为生成超参数类。
from vllm import LLM, SamplingParams
from datetime import datetime
# tqdm：终端进度条工具。
from tqdm import tqdm

import torch
# transformers：HuggingFace 模型库（AutoTokenizer 分词器 / AutoModelForCausalLM 自回归模型）。
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---- 以下均为本目录（agentpo/evaluation/）下的本地模块，含义与 math_eval.py 相同 ----
# evaluate：判分汇总器（sympy/latex2sympy 数学等价比较，输出 acc 等指标）。
from evaluate import evaluate
# utils：随机种子、jsonl 读写、construct_prompt（按模板拼接完整提示词）。
from utils import set_seed, load_jsonl, save_jsonl, construct_prompt
# parser：题面/标准答案抽取、预测答案提取与清洗；星号导入还带入了 numpy(np)、json。
from parser import *
# trajectory：extract_program——从模型输出中抽取 ```python 代码块。
from trajectory import *
# data_loader：按数据集名加载基准数据（本地 jsonl 优先，否则从 HuggingFace 下载）。
from data_loader import load_data
# PythonExecutor：沙箱化 Python 代码执行器。
from python_executor import PythonExecutor
# model_utils：HuggingFace 后端的模型加载与批量生成工具。
from model_utils import load_hf_lm_and_tokenizer, generate_completions

# 系统提示词：要求模型"一步步推理，并把最终答案放进 \boxed{}"。
# 双花括号 {{}} 是 str.format 的转义写法，格式化后变回 \boxed{}。
# 本文件中它只被下方 apply_chat_template 分支里已注释掉的一行引用
# （Qwen 系列模型的对话模板自带同样指令）。
SYSTEM = 'Please reason step by step, and put your final answer within \\boxed{{}}.'


def parse_args():
    """解析命令行参数（各参数含义与 math_eval.py 的 parse_args 完全一致，
    但本版本没有 --top_k 与 --use_pass_k 两个参数）。

    返回 argparse 命名空间对象 args，按用途分四类：
    1) 评什么数据：data_names / data_dir / split / num_test_sample / start / end / shuffle；
    2) 评什么模型、什么后端：model_name_or_path / use_vllm / use_safetensors /
       gpu_memory_utilization / pipeline_parallel_size；
    3) 怎么生成：temperature / top_p / n_sampling / max_tokens_per_call / apply_chat_template；
    4) 提示词与输出控制：prompt_type / num_shots / adapt_few_shot / save_outputs /
       overwrite / seed。
    """
    parser = argparse.ArgumentParser()
    # 逗号分隔的数据集名列表，如 "aime24,math500,olympiadbench"。
    parser.add_argument("--data_names", default="math8k", type=str)
    # 数据集根目录：每个基准对应 {data_dir}/{data_name}/{split}.jsonl 文件。
    parser.add_argument("--data_dir", default="/home/tsj/OpenRLHF/evaluation/data", type=str)
    # 被评测模型路径（HuggingFace 格式目录或 HF Hub 模型 id）。
    parser.add_argument("--model_name_or_path", default="", type=str)
    # 评测输出目录（明细 jsonl 与指标 json 存放处）。
    parser.add_argument("--output_dir", default="/home/tsj/OpenRLHF/evaluation/outputs/Qwen2.5-Math-7B", type=str)
    # 提示词模板名，对应 utils.py 的 PROMPT_TEMPLATES 字典。
    parser.add_argument("--prompt_type", default="qwen25-math-cot", type=str)
    # 数据集切分：train / test 等。
    parser.add_argument("--split", default="train", type=str)
    # 只取前 num_test_sample 条样本（快速调试用），-1 表示全量。
    parser.add_argument("--num_test_sample", default=-1, type=int)  # -1 for full data
    # 随机种子（配合 utils.set_seed 保证可复现）。
    parser.add_argument("--seed", default=0, type=int)
    # start/end：只评测 [start, end) 数据切片，多进程分片并行评测的基础；end=-1 到末尾。
    parser.add_argument("--start", default=0, type=int)
    parser.add_argument("--end", default=-1, type=int)
    # temperature（温度采样）：0=贪心解码（输出确定），越高输出越随机多样。
    parser.add_argument("--temperature", default=0.7, type=float)
    # 每道题独立采样次数（把同一 prompt 复制 n 份实现）。
    parser.add_argument("--n_sampling", default=8, type=int)
    # top_p（核采样）：每步只在累积概率达到 p 的最小候选词集合里采样；1=不截断。
    parser.add_argument("--top_p", default=1, type=float)
    # 单次生成调用的 token 数上限（token 是模型处理文本的最小单位）。
    parser.add_argument("--max_tokens_per_call", default=2048, type=int)
    # 以下 action="store_true" 开关：命令行出现即为 True。
    # --shuffle：评测前打乱样本顺序（用时间戳做种子，不可复现）。
    parser.add_argument("--shuffle", action="store_true")
    # --use_vllm：用 vLLM 引擎推理；不加则退回 HuggingFace 原生 generate。
    parser.add_argument("--use_vllm", action="store_true")
    # --save_outputs：把每题明细（prompt、生成文本、预测、得分）存成 jsonl。
    parser.add_argument("--save_outputs", action="store_true")
    # --overwrite：忽略旧结果全部重评；不加则"断点续评"（跳过已评过的样本 idx）。
    parser.add_argument("--overwrite", action="store_true")
    # --use_safetensors：HF 后端用 safetensors 格式（更安全更快的权重文件格式）加载。
    parser.add_argument("--use_safetensors", action="store_true")
    # few-shot（少样本提示）示例个数：0 = zero-shot 不给例题。
    parser.add_argument("--num_shots", type=int, default=0)
    # vLLM 允许占用的显存比例（主要用于 KV 缓存预分配）。
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)

    # --apply_chat_template：用 tokenizer 把 prompt 包成模型原生对话模板。
    parser.add_argument(
        "--apply_chat_template",
        action="store_true",
        help="Apply chat template to prompt.",
    )
    # vLLM 流水线并行度；张量并行度 = 可见 GPU 总数 / 本参数（见 setup()）。
    parser.add_argument("--pipeline_parallel_size", type=int, default=1)
    # --adapt_few_shot：只对选择题（答案 A-E）附带 few-shot 示例，其余题型 zero-shot。
    parser.add_argument(
        "--adapt_few_shot",
        action="store_true",
        help="Few shot for multiple-choice questions, zero shot for others.",
    )
    args = parser.parse_args()
    # 温度=0（贪心解码）时 vLLM 要求 top_p 必须为 1，这里强制覆盖避免非法组合报错。
    args.top_p = (
        1 if args.temperature == 0 else args.top_p
    )  # top_p must be 1 when using greedy sampling (vllm)
    return args


def prepare_data(data_name, args):
    """为单个数据集准备待评样本并确定输出文件路径（支持断点续评），逻辑与
    math_eval.py 的同名函数一致。

    步骤：加载数据 → 截取 num_test_sample → 可选打乱 → 取 [start, end) 切片 →
    拼输出文件名 → 读入输出目录中同前缀的旧结果 → 按 idx 去重并剔除已评样本。

    输入：data_name 数据集名；args 命令行参数。
    输出：(examples 待推理样本列表, processed_samples 已评旧结果列表, out_file 输出路径)。
    """
    # 从 data_loader 加载原始数据（本地 jsonl 缓存或 HuggingFace 下载）。
    examples = load_data(data_name, args.split, args.data_dir)

    # sample `num_test_sample` from dataset
    # 顺序截取前 N 条（随机抽样版本被注释保留）。
    if args.num_test_sample > 0:
        # examples = random.sample(examples, min(args.num_test_sample, len(examples)))
        examples = examples[: args.num_test_sample]

    # shuffle
    # 可选打乱：以当前时间戳为种子，每次运行顺序不同（不可复现）。
    if args.shuffle:
        random.seed(datetime.now().timestamp())
        random.shuffle(examples)

    # select start and end
    # 取 [start, end) 切片（end=-1 取到末尾），用于多进程数据分片。
    examples = examples[args.start: len(examples) if args.end == -1 else args.end]

    # get out_file name
    # 输出文件名前缀编码 split/prompt 类型/样本数/种子/温度，后缀编码 start/end 切片；
    # （dt_string 与 model_name 算出后未使用，历史遗留。）
    dt_string = datetime.now().strftime("%m-%d_%H-%M")
    model_name = "/".join(args.model_name_or_path.split("/")[-2:])
    out_file_prefix = f"{args.split}_{args.prompt_type}_{args.num_test_sample}_seed{args.seed}_t{args.temperature}"
    output_dir = args.output_dir
    # 传入的 output_dir 不存在时退回相对路径 outputs/<output_dir>。
    if not os.path.exists(output_dir):
        output_dir = f"outputs/{output_dir}"
    out_file = f"{output_dir}/{data_name}/{out_file_prefix}_s{args.start}_e{args.end}.jsonl"
    os.makedirs(f"{output_dir}/{data_name}", exist_ok=True)

    # load all processed samples
    # 断点续评：未指定 --overwrite 时，读入输出目录里所有同前缀的旧 jsonl 结果，
    # 这些样本不必重新推理。
    processed_samples = []
    if not args.overwrite:
        processed_files = [
            f
            for f in os.listdir(f"{output_dir}/{data_name}/")
            if f.endswith(".jsonl") and f.startswith(out_file_prefix)
        ]
        for f in processed_files:
            processed_samples.extend(
                list(load_jsonl(f"{output_dir}/{data_name}/{f}"))
            )

    # dedepulicate
    # 按 idx 去重（后写入的覆盖先写入的），再把已评样本从待评列表剔除。
    processed_samples = {sample["idx"]: sample for sample in processed_samples}
    processed_idxs = list(processed_samples.keys())
    processed_samples = list(processed_samples.values())
    examples = [example for example in examples if example["idx"] not in processed_idxs]
    return examples, processed_samples, out_file


def setup(args):
    """总调度：加载一次模型 → 依次评测 --data_names 中每个数据集 → 汇总打印 acc。

    与 math_eval.py 的 setup 相比不统计耗时。模型只加载一次、所有数据集复用。
    输入：args 命令行参数；无返回值，结果表格直接打印。
    """
    # load model
    # 从环境变量 CUDA_VISIBLE_DEVICES 读出可见 GPU 列表（如 "0,1,2,3"）。
    available_gpus = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if args.use_vllm:
        # vLLM 后端：tensor_parallel_size（张量并行，把每层模型切片放到多张卡）
        # = GPU 总数 / pipeline_parallel_size（流水线并行，把模型按层分段）；
        # trust_remote_code=True 允许执行模型仓库自带的自定义代码；
        # gpu_memory_utilization 限制显存占用比例。
        llm = LLM(
            model=args.model_name_or_path,
            tensor_parallel_size=len(available_gpus) // args.pipeline_parallel_size,
            pipeline_parallel_size=args.pipeline_parallel_size,
            trust_remote_code=True,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )

        # vLLM 内部自带分词器，默认置 None；仅 --apply_chat_template 需要时
        # 才额外加载 HF tokenizer 用于拼对话模板。
        tokenizer = None
        if args.apply_chat_template:
            tokenizer = AutoTokenizer.from_pretrained(
                args.model_name_or_path, trust_remote_code=True
            )
    else:
        # HuggingFace 后端：加载 fp16（半精度）模型与 tokenizer（见 model_utils.py）。
        llm, tokenizer = load_hf_lm_and_tokenizer(
            model_name_or_path=args.model_name_or_path,
            load_in_half=True,
            use_fast_tokenizer=True,
            use_safetensors=args.use_safetensors,
        )

    # infer & eval
    # 拆分逗号分隔的数据集列表，逐个调用 main() 评测并收集指标。
    data_list = args.data_names.split(",")
    results = []
    for data_name in data_list:
        results.append(main(llm, tokenizer, data_name, args))

    # add "avg" result to data_list and results
    # 追加 "avg"：各数据集 acc 的简单平均（非按题数加权）。
    data_list.append("avg")
    results.append(
        {
            "acc": sum([result["acc"] for result in results]) / len(results),
        }
    )

    # print all results
    # 打印制表符对齐的汇总表：第一行数据集名，第二行准确率(%)；
    # pad 取最长名字宽度，ljust 左对齐补空格。
    pad = max([len(data_name) for data_name in data_list])
    print("\t".join(data_name.ljust(pad, " ") for data_name in data_list))
    print("\t".join([f"{result['acc']:.1f}".ljust(pad, " ") for result in results]))


def is_multi_choice(answer):
    """判断答案字符串是否完全由选项字母 A-E 组成（如 "A"、"ABD"）。

    输入：answer 字符串；输出：布尔值。用于识别选择题答案以便做字母清洗。
    注意：空字符串会返回 True（循环体不执行）。
    """
    for c in answer:
        if c not in ["A", "B", "C", "D", "E"]:
            return False
    return True


def main(llm, tokenizer, data_name, args):
    """对【单个数据集】完成"出题 → 批量推理 → 提取答案 → 判分 → 存结果"全流程。

    输入:
        llm: 已加载好的模型（vLLM 的 LLM 对象或 HF 模型）
        tokenizer: 分词器（vLLM 后端下通常只在 --apply_chat_template 时用到）
        data_name: 数据集名（如 "math500"）
        args: 命令行参数
    输出:
        result_json：本数据集的指标字典（acc、耗时等），由 setup() 汇总打印。

    流程分段（对照代码里的注释）:
        ① prepare_data 取待评样本（自动跳过已评过的 → 断点续评）
        ② 逐题拼完整提示词（few-shot 模板 + 题目）
        ③ 每题复制 n_sampling 份 → vLLM/HF 批量生成
        ④ 若是工具集成题型（模型输出 python 代码块），最多 4 轮
           "生成→执行代码→把执行结果拼回去→继续生成"
        ⑤ 从最终输出里抽取预测答案（run_execute/parser），选择题做字母清洗
        ⑥ 交给 evaluate() 判分（数学等价比较），存 jsonl 明细与指标 json
    """
    # ① 取数据：examples=还没评的题；processed_samples=以前评过的旧结果；
    #    out_file=本次结果的输出路径
    examples, processed_samples, out_file = prepare_data(data_name, args)
    print("=" * 50)
    print("data:", data_name, ",remain samples:", len(examples))
    if len(examples) > 0:
        # 打印第一条样本方便肉眼核对数据格式
        print(examples[0])

    # init python executor
    # ② 准备"代码沙箱执行器"（评测 PAL/工具集成题型时，模型不直接给答案，
    #    而是写 Python 程序，由执行器跑出结果当作模型的答案）：
    if "pal" in args.prompt_type:
        # PAL 模板约定程序里定义 solution() 函数，取其返回值当答案
        executor = PythonExecutor(get_answer_expr="solution()")
    else:
        # 其他模板：把程序的标准输出(print 的内容)当答案
        executor = PythonExecutor(get_answer_from_stdout=True)

    samples = []
    # ③ 逐题构造"待推理样本"：解析题面、标准答案，拼完整提示词
    for example in tqdm(examples, total=len(examples)):
        idx = example["idx"]

        # parse question and answer
        # parse_question：按数据集名从原始字段里取出题面文本；
        # 返回空串表示这道题数据有问题，跳过（continue）
        example["question"] = parse_question(example, data_name)
        if example["question"] == "":
            continue
        # parse_ground_truth：取出标准解题过程(gt_cot)和标准答案(gt_ans)
        gt_cot, gt_ans = parse_ground_truth(example, data_name)
        example["gt_ans"] = gt_ans
        # construct_prompt：按 prompt_type 模板把(可选 few-shot 示例 +)题目
        # 拼成发给模型的最终提示词
        full_prompt = construct_prompt(example, data_name, args)

        if idx == args.start:
            # 打印本批第一条的完整提示词，方便核对模板拼接是否正确
            print(full_prompt)

        sample = {
            "idx": idx,
            "question": example["question"],
            "gt_cot": gt_cot,
            "gt": gt_ans,
            "prompt": full_prompt,
        }

        # add remain fields
        # 把数据集自带的元信息字段（难度 level、题型 type、单位 unit、
        # 选择题选项 choices 等）一并带进结果，方便事后按维度分析。
        for key in [
            "level",
            "type",
            "unit",
            "solution_type",
            "choices",
            "solution",
            "ques_type",
            "ans_type",
            "answer_type",
            "dataset",
            "subfield",
            "filed",
            "theorem",
            "answer",
        ]:
            if key in example:
                sample[key] = example[key]
        samples.append(sample)

    # repeat n times
    # ④ 每题的提示词复制 n_sampling 份（如 8 份）：同一道题独立采样多次，
    # 之后按"多数投票/pass@k"等口径统计，减小单次采样的偶然性。
    # 展平成一维列表：[题1,题1,...,题2,题2,...]（每题连续 n 份）
    input_prompts = [
        sample["prompt"] for sample in samples for _ in range(args.n_sampling)
    ]
    if args.apply_chat_template:
        # 可选：把裸提示词再包上模型原生的"对话模板"（不同模型的特殊标记
        # 格式不同，如 Qwen 的 <|im_start|>user...）。
        # 被注释的 system 行：Qwen 模板已自带"一步步推理"指令，不必重复。
        input_prompts = [
            tokenizer.apply_chat_template(
                [
                    # {"role": "system", "content": SYSTEM}, # qwen 自带了
                    {"role": "user", "content": prompt.strip()},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for prompt in input_prompts
        ]
    # remain_prompts：还"没跑完"的提示词队列，带 (序号, 文本) 二元组，
    # 序号用于最后按原顺序还原；end_prompts：已经"跑完"的收集桶。
    remain_prompts = input_prompts
    remain_prompts = [(i, prompt) for i, prompt in enumerate(remain_prompts)]
    end_prompts = []

    # 多轮上限：cot/pal 一轮定胜负；工具集成题型最多 4 轮
    # （生成代码→执行→续写→再执行……直到模型给出最终答案）
    max_func_call = 1 if args.prompt_type in ["cot", "pal"] else 4

    # 停止词：模型生成到这些字符串就停下。
    # 前三个是各模型的"回答结束"特殊标记；后面按模板追加"下一题开始"的
    # 分界符（few-shot 时防止模型自问自答接着编下一道题）。
    stop_words = ["</s>", "<|im_end|>", "<|endoftext|>"]

    # 按模板类型追加各自的停止词（字面量里 \n 表示换行符）：
    if args.prompt_type in ["cot"]:
        # cot few-shot 模板里题目之间用 "\n\nQuestion:" 分隔
        stop_words.append("\n\nQuestion:")
    if args.prompt_type in ["pal", "tool-integrated", "jiuzhang_tora"]:
        # 代码类模板：遇到"---"分隔线或代码执行结果块 "```output" 就停，
        # 停下来正是为了插入真实执行结果
        stop_words.extend(["\n\n---", "```output"])
    elif args.prompt_type in ["wizard_zs", "platypus_fs"]:
        stop_words.extend(["Instruction", "Response"])
    elif "jiuzhang" in args.prompt_type:
        stop_words.append("\n\n## Question")
    elif "numina" in args.prompt_type:
        stop_words.append("\n### Problem")
    elif "pure" in args.prompt_type:
        stop_words.append("\n\n\n")

    # start inference
    # measure time use
    # ⑤ 推理主循环：最多 max_func_call 轮（cot/pal 只跑 1 轮）
    start_time = time.time()
    for epoch in range(max_func_call):
        print("-" * 20, "Epoch", epoch)
        current_prompts = remain_prompts
        if len(current_prompts) == 0:
            # 所有样本都跑完了，提前结束
            break

        # get all outputs
        # 拆出纯文本列表送去批量生成
        prompts = [item[1] for item in current_prompts]
        if args.use_vllm:
            # vLLM 批量生成：一次吃进全部 prompts，引擎内部自动连续批处理，
            # 比逐条调用快得多。SamplingParams 各参数：
            # temperature/top_p 见文件头名词速查；max_tokens 单条长度上限；
            # n=1 每条提示词只回一条（多样性靠上面的 n_sampling 复制实现）；
            # stop=停止词列表；stop_token_ids：Qwen2 系的结束 token 编号
            # （151645=<|im_end|>, 151643=<|endoftext|>），其他模型传 None。
            outputs = llm.generate(
                prompts,
                SamplingParams(
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=args.max_tokens_per_call,
                    n=1,  # n: Number of output sequences to return for the given prompt.
                    stop=stop_words,
                    stop_token_ids=(
                        [151645, 151643]
                        if "qwen2" in args.model_name_or_path.lower()
                        else None
                    ),
                ),
            )

            # vLLM 异步返回，按 request_id 排回输入顺序；
            # outputs[i].outputs[0].text 是第 i 条提示词的第一段生成文本
            outputs = sorted(outputs, key=lambda x: int(x.request_id))  # sort outputs by request_id
            outputs = [output.outputs[0].text for output in outputs]
            # token_lens = [len(tokenizer.encode(output)) for output in outputs]  # 计算 token 长度
        else:
            # HuggingFace 后端：model_utils.generate_completions 按 batch_size=16
            # 分批调用 model.generate（慢，但没有 vLLM 依赖）
            outputs = generate_completions(
                model=llm,
                tokenizer=tokenizer,
                prompts=prompts,
                max_new_tokens=args.max_tokens_per_call,
                batch_size=16,
                stop_id_sequences=stop_words,
            )

        # 生成条数必须与输入条数一致（vLLM/HF 都保证按序一一对应）
        assert len(outputs) == len(current_prompts)


       



        # process all outputs
        # ⑥ 分流：判断每条输出是"跑完了"还是"需要执行代码后继续"
        remain_prompts = []
        remain_codes = []
        for (i, query), output in zip(current_prompts, outputs):
            # 下一行的 pass 是历史遗留的占位语句，无实际作用（原样保留）
            pass

            # 去掉输出末尾空白，把新生成的内容接到完整上下文 query 后面
            output = output.rstrip()
            query += output
            if args.prompt_type == "pal":
                # PAL 模板：整段输出就是程序，直接进入"待执行"队列；
                # extract_program 从 ```python ...``` 代码块里抽出纯代码
                remain_prompts.append((i, query))
                if "```python" in output:
                    output = extract_program(query)
                remain_codes.append(output)
            elif args.prompt_type == "cot":
                # 思维链模板：输出即最终解答，直接进"已完成"桶
                end_prompts.append((i, query))
            elif "boxed" not in output and output.endswith("```"):
                # 工具集成模板：输出以 ``` 结尾且还没给出 \boxed 答案
                # = 模型写完了一段代码在等执行结果 → 抽代码、进待执行队列
                program = extract_program(query)
                remain_prompts.append((i, query))
                remain_codes.append(program)
            else:
                # 其余情况：输出里已有 \boxed 答案（或被停止词截停），算完成
                end_prompts.append((i, query))

        # execute the remain prompts
        # ⑦ 沙箱批量执行代码，把执行结果拼回上下文，供下一轮继续生成：
        remain_results = executor.batch_apply(remain_codes)
        for k in range(len(remain_prompts)):
            i, query = remain_prompts[k]
            # 每条执行结果是 (结果, 错误报告) 二元组：成功用结果，失败用报告
            # （让模型看到报错信息，下一轮自己改代码——这就是"工具集成推理"）
            res, report = remain_results[k]
            exec_result = res if res else report
            if "pal" in args.prompt_type:
                # PAL 约定：执行结果也要包进 \boxed{}
                exec_result = "\\boxed{" + exec_result + "}"
            # 按模板格式把结果伪装成"代码输出块"接在上下文后面
            exec_result = f"\n```output\n{exec_result}\n```\n"
            query += exec_result
            # not end
            # 已到最后一轮还没完成 → 附加提示语后强制收尾
            if epoch == max_func_call - 1:
                query += "\nReach max function call limit."
            remain_prompts[k] = (i, query)

    # unsolved samples
    # ⑧ 收尾：把仍留在待执行队列里的样本（跑满轮数也没给出答案的）
    # 并入完成桶，并按序号排序还原成与 input_prompts 相同的顺序
    print("Unsolved samples:", len(remain_prompts))
    end_prompts.extend(remain_prompts)
    # sort by idx
    end_prompts = sorted(end_prompts, key=lambda x: x[0])

    # remove input_prompt from end_prompt
    # ⑨ 从"提示词+全部生成内容"里剥掉原始提示词，只留模型写的内容（code）；
    # 再按停止词截断，去掉模型多生成的尾巴
    codes = []
    assert len(input_prompts) == len(end_prompts)
    for i in range(len(input_prompts)):
        _, end_prompt = end_prompts[i]
        # split(原提示词)[-1]：取原提示词之后的部分 = 模型生成的全部内容
        code = end_prompt.split(input_prompts[i])[-1].strip()
        for stop_word in stop_words:
            if stop_word in code:
                code = code.split(stop_word)[0].strip()
        codes.append(code)

    # extract preds
    # ⑩ 从生成内容里抽取"预测答案"：run_execute 按模板类型处理
    # （cot → 找 \boxed{}；pal/工具集成 → 沙箱执行程序取输出），
    # 返回 (预测答案, 执行报告) 列表
    results = [
        run_execute(executor, code, args.prompt_type, data_name) for code in codes
    ]
    time_use = time.time() - start_time

    # put results back to examples
    # ⑪ 把 n_sampling 份结果按题归组（每题连续 n 份），塞回各自的 sample：
    all_samples = []
    for i, sample in enumerate(samples):
        code = codes[i * args.n_sampling: (i + 1) * args.n_sampling]
        result = results[i * args.n_sampling: (i + 1) * args.n_sampling]
        preds = [item[0] for item in result]
        reports = [item[1] for item in result]
        # token_lengths = token_lens[i * args.n_sampling : (i + 1) * args.n_sampling]
        # 选择题答案清洗：标准答案是选项字母而预测不是（或反之）时，
        # 用 choice_answer_clean/过滤非字母字符的方式尽力抢救出 A-E 选项
        for j in range(len(preds)):
            if sample["gt"] in ["A", "B", "C", "D", "E"] and preds[j] not in [
                "A",
                "B",
                "C",
                "D",
                "E",
            ]:
                preds[j] = choice_answer_clean(code[j])
            elif is_multi_choice(sample["gt"]) and not is_multi_choice(preds[j]):
                # remove any non-choice char
                preds[j] = "".join(
                    [c for c in preds[j] if c in ["A", "B", "C", "D", "E"]]
                )

        # prompt 字段太长且已无用，从结果里删掉；保留代码/预测/执行报告
        sample.pop("prompt")
        # sample.update({"code": code, "pred": preds, "report": reports, "token_length": token_lengths})
        sample.update({"code": code, "pred": preds, "report": reports})
        all_samples.append(sample)

    # add processed samples
    # ⑫ 合并本次新评的与历史已评的样本，交给 evaluate() 判分汇总。
    # 【注意-原样保留】这里按 2 个返回值解包，而当前仓库的 evaluate.py
    # 实际返回 3 个值 (samples, result_json, score_mat)，运行到此处会抛
    # "too many values to unpack"——本脚本是历史存档版本，主流程请用
    # math_eval.py（其同名调用已适配 3 元组）。
    all_samples.extend(processed_samples)
    all_samples, result_json = evaluate(
        samples=all_samples,
        data_name=data_name,
        prompt_type=args.prompt_type,
        execute=True,
    )

    # save outputs
    # ⑬ 存明细 jsonl（仅当本次确实评了新样本且开了 --save_outputs）
    if len(processed_samples) < len(all_samples) and args.save_outputs:
        save_jsonl(all_samples, out_file)

    # 指标里补记耗时（秒 + "分:秒"可读格式）
    result_json["time_use_in_second"] = time_use
    result_json["time_use_in_minite"] = (
        f"{int(time_use // 60)}:{int(time_use % 60):02d}"
    )

    # 指标 json 落盘（文件名 = 明细文件名把 .jsonl 换成 _metrics.json；
    # 被注释的一行是旧版命名，多带了 prompt_type 字段）
    with open(
            # out_file.replace(".jsonl", f"_{args.prompt_type}_metrics.json"), "w"
            out_file.replace(".jsonl", f"_metrics.json"), "w"
    ) as f:
        json.dump(result_json, f, indent=4)
    return result_json


# 脚本入口：解析参数 → 固定随机种子（保证可复现）→ 启动评测总调度
if __name__ == "__main__":
    args = parse_args()
    set_seed(args.seed)
    setup(args)
