"""math_eval.py —— AgentPO 数学基准评测流水线的主入口脚本。

【一句话功能】加载 AIME24 / MATH500 / OlympiadBench / Minerva / AMC23 等数学基准
数据集，用 vLLM（或 HuggingFace Transformers）对训练好的模型做批量推理，从模型
输出中提取 \\boxed{} 里的最终答案，再用符号计算库（latex2sympy / sympy）做"数学
等价"判分，最后输出 acc（准确率）、可选 pass@k 指标，并把明细与指标写入文件。
仓库根目录的 scripts/test.sh 在训练结束后调用的正是本脚本。

【新手名词表】
- vLLM：一个高吞吐的大模型推理引擎，能把成千上万条 prompt 一起排队批量生成，
  速度远高于 HuggingFace 原生 generate，是评测时的首选后端。
- tokenizer（分词器）：把文本切成模型能理解的整数序列（token）的组件，
  token 是模型处理文本的最小单位。
- \\boxed{答案}：LaTeX 排版记号。数学模型被训练成把最终答案写在 \\boxed{42}
  这样的方框里，评测程序据此用正则提取答案。
- few-shot（少样本提示）：在正式问题前面附上 num_shots 个"例题+示范解答"给
  模型参考；一个例子都不给叫 zero-shot（零样本）。
- temperature（温度采样）：控制生成随机性的参数。0 = 贪心解码（每步都选概率
  最高的词，输出确定）；温度越高，输出越随机多样。
- top_p / top_k：另外两个采样截断参数（核采样 / 前 k 采样），见 parse_args 注释。
- pass@k：同一道题独立采样 k 次，只要有一次答对就算通过，用来衡量模型
  "多次尝试"的能力；n_sampling 就是这里的 k 次采样。
- checkpoint 合并：训练框架（verl/FSDP）保存的分片权重需先合并成一个完整的
  HuggingFace 模型目录，才能被 vLLM 加载（见 scripts/test.sh 里的 model_merger）。

【整体流程】parse_args 解析命令行 → setup 加载模型并遍历所有数据集 →
对每个数据集调用 main（构建 prompt → 批量推理 → 可选执行代码 → 提取答案 →
判分 → 落盘）→ setup 汇总打印各数据集 acc、平均 acc 与耗时。
"""
import random
import os
import argparse
import time
# vLLM：高吞吐推理引擎。LLM 是它的离线批量推理类（一次喂入所有 prompt），
# SamplingParams 是生成超参数类（温度、top_p、最大 token 数、停止词等）。
from vllm import LLM, SamplingParams
from datetime import datetime
# tqdm：在终端显示进度条的小工具。
from tqdm import tqdm


import torch
# transformers：HuggingFace 的模型库。AutoTokenizer 自动加载与模型配套的分词器，
# AutoModelForCausalLM 自动加载"因果语言模型"（即自回归文本生成模型）。
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---- 以下都是本目录（agentpo/evaluation/）下的本地模块 ----
# evaluate：判分汇总器。对每条预测答案与标准答案调用 grader 的 math_equal
# 做数学等价比较，返回 acc / pass@k 等指标和逐题得分矩阵 score_mat。
from evaluate import evaluate
# utils：set_seed 固定随机种子；load_jsonl/save_jsonl 读写 jsonl（每行一个 JSON
# 的文件格式）；construct_prompt 按 prompt_type 模板把题面拼成完整提示词。
from utils import set_seed, load_jsonl, save_jsonl, construct_prompt
# parser：提供 parse_question（抽题面）、parse_ground_truth（抽标准答案）、
# run_execute（从生成文本/代码中得出预测答案）、choice_answer_clean（清洗选择题
# 答案）等。注意星号导入顺带把 utils 里的 numpy(np)、json 带进了本模块命名空间，
# 文件末尾的 np.save / json.dump 正是依赖这一点。
from parser import *
# trajectory：提供 extract_program——从模型输出里抽取 ```python ...``` 代码块，
# 用于"工具集成推理"（模型写 Python 代码、由沙箱执行得到数值答案）。
from trajectory import *
# data_loader：按数据集名加载基准数据（优先读本地 jsonl 缓存，没有则从
# HuggingFace Hub 下载并缓存）。
from data_loader import load_data
# PythonExecutor：沙箱化 Python 执行器，批量运行模型生成的代码并收集
# stdout / 返回值 / 报错信息。
from python_executor import PythonExecutor
# model_utils：HuggingFace 后端的模型加载与批量生成工具
# （不加 --use_vllm 时走的备选推理路径）。
from model_utils import load_hf_lm_and_tokenizer, generate_completions

# 系统提示词（system prompt）：要求模型"一步步推理，并把最终答案放进 \boxed{}"。
# 字符串里的双花括号 {{}} 是给 str.format 用的转义写法，格式化后会变回 \boxed{}。
# 注意：本文件中它只被 apply_chat_template 分支里已注释掉的那行引用——因为
# Qwen 系列模型的对话模板自带同样的指令（见下文"qwen 自带了"注释）。
SYSTEM = 'Please reason step by step, and put your final answer within \\boxed{{}}.'


def parse_args():
    """解析命令行参数，返回 argparse 的命名空间对象 args。

    所有参数按用途分四类：
    1) 评什么数据：data_names / data_dir / split / num_test_sample / start / end / shuffle；
    2) 评什么模型、用什么后端：model_name_or_path / use_vllm / use_safetensors /
       gpu_memory_utilization / pipeline_parallel_size；
    3) 怎么生成：temperature / top_p / top_k / n_sampling / max_tokens_per_call /
       apply_chat_template；
    4) 提示词与输出控制：prompt_type / num_shots / adapt_few_shot / save_outputs /
       overwrite / use_pass_k / seed。
    """
    parser = argparse.ArgumentParser()
    # 逗号分隔的数据集名列表，如 "aime24,math500,olympiadbench,minerva_math,amc23"，
    # setup() 会逐个评测。
    parser.add_argument("--data_names", default="math8k", type=str)
    # 数据集根目录：每个基准对应 {data_dir}/{data_name}/{split}.jsonl 文件
    # （由 data_loader.load_data 读取或自动下载缓存）。
    parser.add_argument("--data_dir", default="/home/tsj/OpenRLHF/evaluation/data", type=str)
    # 被评测模型的路径：HuggingFace 格式的本地目录（通常是 checkpoint 合并后的产物）
    # 或 HF Hub 上的模型 id。
    parser.add_argument("--model_name_or_path", default="", type=str)
    # 评测输出目录：存放每题明细 .jsonl、指标 _metrics.json、得分矩阵 _score_mat.npy。
    parser.add_argument("--output_dir", default="/home/tsj/OpenRLHF/evaluation/outputs/Qwen2.5-Math-7B", type=str)
    # 提示词模板名，对应 utils.py 的 PROMPT_TEMPLATES 字典。例如 "qwen25-math-cot"
    # 把题面包成 Qwen 对话格式；"pal"/"tool-integrated" 则引导模型写 Python 代码解题。
    parser.add_argument("--prompt_type", default="qwen25-math-cot", type=str)
    # 数据集切分（split）：train / test 等。
    parser.add_argument("--split", default="train", type=str)
    # 只取前 num_test_sample 条样本做评测，用于小规模快速调试。
    parser.add_argument("--num_test_sample", default=-1, type=int)  # -1 for full data
    # 随机种子：配合 utils.set_seed 固定 numpy/random 的种子，保证结果可复现。
    parser.add_argument("--seed", default=0, type=int)
    # start/end：只评测数据集的 [start, end) 切片。多个进程各跑一段即可实现
    # "数据分片"并行评测，end=-1 表示一直取到最后一条。
    parser.add_argument("--start", default=0, type=int)
    parser.add_argument("--end", default=-1, type=int)
    # temperature（温度采样）：0=贪心解码（每步都选概率最高的词，输出唯一确定）；
    # 大于 0 时按概率分布随机采样，温度越高输出越多样。评测 pass@k 时用高温度。
    parser.add_argument("--temperature", default=0.7, type=float)
    # 每道题独立采样的次数（即 pass@k 里的 k 次尝试），实现方式是把同一 prompt
    # 复制 n_sampling 份一起送入推理引擎。
    parser.add_argument("--n_sampling", default=8, type=int)
    # top_p（核采样）：每步只在"累积概率达到 p 的最小候选词集合"里采样；1 表示不截断。
    parser.add_argument("--top_p", default=1, type=float)
    # top_k：每步只从概率最高的前 k 个词里采样；-1 表示不启用该截断。
    parser.add_argument("--top_k", default=-1, type=int)
    # 单次生成调用最多产出的 token 数（token 是模型处理文本的最小单位），
    # 防止模型无限续写；工具集成模式下这是"每轮"的上限。
    parser.add_argument("--max_tokens_per_call", default=2048, type=int)
    # 以下 action="store_true" 的开关参数：命令行出现即为 True，不出现为 False。
    # --shuffle：评测前打乱样本顺序。
    parser.add_argument("--shuffle", action="store_true")
    # --use_vllm：用 vLLM 引擎推理（推荐，吞吐高）；不加则退回 HuggingFace 原生生成。
    parser.add_argument("--use_vllm", action="store_true")
    # --save_outputs：把每题的完整明细（prompt、生成文本、预测、得分）存成 jsonl。
    parser.add_argument("--save_outputs", action="store_true")
    # --overwrite：忽略输出目录里的旧结果、全部重评；不加则启用"断点续评"
    # （见 prepare_data：已评过的样本 idx 会被跳过）。
    parser.add_argument("--overwrite", action="store_true")
    # --use_safetensors：HF 后端加载权重时使用 safetensors 格式
    # （一种比 pickle 更安全、加载更快的模型权重文件格式）。
    parser.add_argument("--use_safetensors", action="store_true")
    # few-shot 示例个数：0 = zero-shot（不给例题），n = 在题目前附 n 个示范题解。
    parser.add_argument("--num_shots", type=int, default=0)
    # vLLM 预分配的显存占比上限（0.9 = 允许用掉每张卡 90% 的显存做 KV 缓存等）。
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    # --use_pass_k：额外计算 pass@1/2/4/... 指标。注意此处 type=bool 是 argparse
    # 的常见坑：命令行传任意非空字符串（包括 "false"）都会被 bool() 转成 True。
    parser.add_argument("--use_pass_k", type=bool, default=False)

    # --apply_chat_template：用 tokenizer 把 prompt 包成模型原生的对话模板
    # （自动加上角色标记等特殊 token），适用于对话（chat）模型。
    parser.add_argument(
        "--apply_chat_template",
        action="store_true",
        help="Apply chat template to prompt.",
    )
    # vLLM 流水线并行度：把模型按层切成多段放到不同 GPU 组上；
    # 张量并行度（每层切到几张卡）= 可见 GPU 总数 / 本参数，见 setup()。
    parser.add_argument("--pipeline_parallel_size", type=int, default=1)
    # --adapt_few_shot：自适应少样本——只对选择题（答案是 A-E 字母）附带示例，
    # 其余题型保持 zero-shot。
    parser.add_argument(
        "--adapt_few_shot",
        action="store_true",
        help="Few shot for multiple-choice questions, zero shot for others.",
    )
    args = parser.parse_args()
    # 温度=0（贪心解码）时 vLLM 要求 top_p 必须为 1，这里强制覆盖，
    # 避免 "temperature=0 但 top_p<1" 的非法组合直接报错。
    args.top_p = (
        1 if args.temperature == 0 else args.top_p
    )  # top_p must be 1 when using greedy sampling (vllm)
    return args


def prepare_data(data_name, args):
    """为单个数据集准备待评样本，并确定本次输出文件路径（支持断点续评）。

    处理步骤：加载数据集 → 截取前 num_test_sample 条 → 可选打乱 →
    取 [start, end) 切片 → 拼输出文件名 → 扫描输出目录中同前缀的旧结果文件 →
    按 idx 去重，并把已评过的样本从待评列表中剔除。

    输入：data_name 数据集名（如 "math500"）；args 命令行参数。
    输出：三元组 (examples, processed_samples, out_file)——
      examples：本次还需要推理的样本字典列表；
      processed_samples：以前已经评完的旧结果（含预测与得分），后面会直接并入；
      out_file：本次明细输出的 .jsonl 文件路径。
    """
    # 从 data_loader 加载原始数据（本地 jsonl 缓存或 HuggingFace 下载）。
    examples = load_data(data_name, args.split, args.data_dir)

    # sample `num_test_sample` from dataset
    # 注意这里是"顺序截取前 N 条"，而不是随机抽样（随机版本 random.sample 被注释保留）。
    if args.num_test_sample > 0:
        # examples = random.sample(examples, min(args.num_test_sample, len(examples)))
        examples = examples[: args.num_test_sample]

    # shuffle
    # 可选打乱：用"当前时间戳"做种子，因此每次运行的顺序都不同（不保证可复现）。
    if args.shuffle:
        random.seed(datetime.now().timestamp())
        random.shuffle(examples)

    # select start and end
    # 取 [start, end) 切片；end=-1 时取到末尾。多进程分工评测不同分片就靠这两个参数。
    examples = examples[args.start: len(examples) if args.end == -1 else args.end]

    # get out_file name
    # 拼输出文件路径：文件名前缀编码了 split/prompt 类型/样本数/种子/温度，
    # 后缀 _s{start}_e{end} 编码数据分片范围；同一配置的多次分片运行因此可以互相识别。
    # （dt_string 与 model_name 两个变量算出来后并未被使用，属历史遗留。）
    dt_string = datetime.now().strftime("%m-%d_%H-%M")
    model_name = "/".join(args.model_name_or_path.split("/")[-2:])
    out_file_prefix = f"{args.split}_{args.prompt_type}_{args.num_test_sample}_seed{args.seed}_t{args.temperature}"
    output_dir = args.output_dir
    # 如果传入的 output_dir 不存在，就退回到相对路径 outputs/<output_dir> 下。
    if not os.path.exists(output_dir):
        output_dir = f"outputs/{output_dir}"
    out_file = f"{output_dir}/{data_name}/{out_file_prefix}_s{args.start}_e{args.end}.jsonl"
    os.makedirs(f"{output_dir}/{data_name}", exist_ok=True)

    # load all processed samples
    # 断点续评机制：未指定 --overwrite 时，把输出目录里所有以相同前缀开头的旧
    # jsonl 结果全部读进来——这些样本已经推理并判过分，无需再算一遍。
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
    # 按 idx（样本编号）去重：同一题可能出现在多个旧文件里，字典后写入的覆盖先写入的。
    processed_samples = {sample["idx"]: sample for sample in processed_samples}
    processed_idxs = list(processed_samples.keys())
    processed_samples = list(processed_samples.values())
    # 把已评过的样本从本次待评列表中剔除，剩下的才需要真正跑推理。
    examples = [example for example in examples if example["idx"] not in processed_idxs]
    return examples, processed_samples, out_file

def setup(args):
    """总调度函数：加载一次模型 → 依次评测 --data_names 里的每个数据集 → 汇总打印。

    模型只加载一次、所有数据集复用，避免反复占用显存与加载时间。
    输入：args 命令行参数；无返回值，评测表格直接打印到终端。
    """
    # load model
    # 从环境变量 CUDA_VISIBLE_DEVICES 读出本进程可见的 GPU 列表（如 "0,1,2,3"）。
    available_gpus = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if args.use_vllm:
        # vLLM 后端：创建离线推理引擎 LLM。
        # tensor_parallel_size（张量并行）：把模型每一层切片放到多张卡上联合计算，
        #   这里 = 可见 GPU 总数 / 流水线并行度；
        # pipeline_parallel_size（流水线并行）：把模型按层分成多段、每段一组卡；
        # trust_remote_code=True：允许执行 HF Hub 上模型仓库自带的自定义 Python 代码；
        # gpu_memory_utilization：vLLM 允许占用的显存比例（主要用于 KV 缓存）。
        llm = LLM(
            model=args.model_name_or_path,
            tensor_parallel_size=len(available_gpus) // args.pipeline_parallel_size,
            pipeline_parallel_size=args.pipeline_parallel_size,
            trust_remote_code=True,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )

        # tokenizer = AutoTokenizer.from_pretrained(
        #         args.model_name_or_path, trust_remote_code=True
        #     )
        # vLLM 内部自带分词器，这里默认置 None；只有需要 --apply_chat_template
        # （用对话模板包装 prompt）时才额外加载一个 HF tokenizer。
        tokenizer = None
        if args.apply_chat_template:
            tokenizer = AutoTokenizer.from_pretrained(
                args.model_name_or_path, trust_remote_code=True
            )
    else:
        # HuggingFace 后端：加载 fp16（半精度浮点，省一半显存）模型与配套 tokenizer，
        # 详见 model_utils.load_hf_lm_and_tokenizer。速度慢于 vLLM，适合小规模评测。
        llm, tokenizer = load_hf_lm_and_tokenizer(
            model_name_or_path=args.model_name_or_path,
            load_in_half=True,
            use_fast_tokenizer=True,
            use_safetensors=args.use_safetensors,
        )

    # infer & eval
    # --data_names 是逗号分隔字符串，拆开后逐个数据集评测；
    # results 收集每个数据集的指标字典，cost_times 记录各自耗时（秒）。
    data_list = args.data_names.split(",")
    results,cost_times = [],[]
    for data_name in data_list:
        start_time=time.time()
        results.append(main(llm, tokenizer, data_name, args))
        cost_times.append(time.time()-start_time)

    # 逐数据集打印完整指标行（acc、样本数、超时数、可选 pass@k 等）。
    print("=====================================")
    for data_name, result in zip(data_list,results):
        print(f"\n\n{data_name}: {result}")
    print("=====================================")

    # add "avg" result to data_list and results
    # 追加 "avg" 汇总项：对各数据集的 acc 求简单平均。
    # 注意这是"每个数据集准确率的平均"，不是按题目总数加权的平均；
    # 耗时列表同理追加平均耗时。
    data_list.append("avg")
    results.append(
        {
            "acc": sum([result["acc"] for result in results]) / len(results),
        }
    )
    cost_times.append(sum(cost_times)/len(cost_times))

    # print all results
    # 打印制表符对齐的汇总表：第一行数据集名、第二行准确率(%)、第三行耗时(秒)；
    # pad 取最长数据集名，用 ljust 把每列补齐到相同宽度方便肉眼对齐。
    pad = max([len(data_name) for data_name in data_list])
    print("\t".join(data_name.ljust(pad, " ") for data_name in data_list))
    print("\t".join([f"{result['acc']:.1f}".ljust(pad, " ") for result in results]))
    print("\t".join([f"{cost_time:.1f}".ljust(pad, " ") for cost_time in cost_times]))


def is_multi_choice(answer):
    """判断答案字符串是否完全由选项字母 A-E 组成（如 "A"、"ABD"）。

    输入：answer 字符串（预测答案或标准答案）；输出：布尔值。
    用途：识别"选择题/多选组合题"的答案，从而对预测做相应的字母清洗。
    注意：空字符串会返回 True（循环体一次都不执行）。
    """
    for c in answer:
        if c not in ["A", "B", "C", "D", "E"]:
            return False
    return True


def main(llm, tokenizer, data_name, args):
    """对单个数据集执行完整评测：建 prompt → 批量推理(可执行代码) → 抽答案 → 判分 → 落盘。

    输入：
      llm：已加载的 vLLM 引擎（--use_vllm）或 HuggingFace 模型对象；
      tokenizer：分词器（vLLM 且不用对话模板时为 None）；
      data_name：数据集名；args：命令行参数。
    输出：result_json 指标字典（acc、样本数、超时数、可选 acc_pass_k、耗时），
      供 setup() 汇总；同时把明细 jsonl、得分矩阵 npy、指标 json 写入输出目录。

    核心思路：每道题的 prompt 连续复制 n_sampling 份一起采样；对"工具集成"类
    prompt（模型边推理边写 Python 代码），每轮生成后检查输出是否以未闭合的代码块
    结尾——是则用 PythonExecutor 沙箱执行代码，把结果拼回 prompt 让模型继续写，
    最多 max_func_call 轮；最终从完整生成文本中提取预测答案，交给 evaluate()
    用 latex2sympy/sympy 做数学等价判分。
    """
    # 准备待评样本、旧结果（断点续评）与输出文件路径。
    examples, processed_samples, out_file = prepare_data(data_name, args)
    # 打印数据集名与剩余待评样本数，并展示第一条样本方便人工检查数据格式。
    print("=" * 50)
    print("data:", data_name, ",remain samples:", len(examples))
    if len(examples) > 0:
        print(examples[0])

    # init python executor
    # 初始化 Python 沙箱执行器（用于 PAL / 工具集成推理：模型不心算，而是写
    # 程序由计算机算出答案）。
    # PAL 模式约定代码里定义 solution() 函数，其返回值即答案（get_answer_expr）；
    # 其他模式直接把代码 print 到标准输出的内容当作答案（get_answer_from_stdout）。
    if "pal" in args.prompt_type:
        executor = PythonExecutor(get_answer_expr="solution()")
    else:
        executor = PythonExecutor(get_answer_from_stdout=True)

    # samples：本数据集所有标准化后的待评样本记录。
    samples = []
    for example in tqdm(examples, total=len(examples)):
        idx = example["idx"]

        # parse question and answer
        # 不同数据集字段名不同，parse_question 统一抽出题面文本；
        # 题面为空说明是无效样本，直接跳过。
        example["question"] = parse_question(example, data_name)
        if example["question"] == "":
            continue
        # parse_ground_truth 抽出参考解题过程 gt_cot（ground-truth chain-of-thought，
        # 标准思维链）与参考最终答案 gt_ans（判分时的"标准答案"）。
        gt_cot, gt_ans = parse_ground_truth(example, data_name)
        example["gt_ans"] = gt_ans
        # 按 --prompt_type 对应的模板（utils.PROMPT_TEMPLATES）把题面拼成完整
        # 提示词，few-shot 示例也在这一步插入。
        full_prompt = construct_prompt(example, data_name, args)

        # 只打印切片第一条的完整 prompt，供人工核对模板拼接是否正确。
        if idx == args.start:
            print(full_prompt)

        # 标准化样本记录：idx 数据集内唯一编号、question 题面、gt_cot 参考解答、
        # gt 标准答案（判分依据）、prompt 最终喂给模型的完整提示词。
        sample = {
            "idx": idx,
            "question": example["question"],
            "gt_cot": gt_cot,
            "gt": gt_ans,
            "prompt": full_prompt,
        }

        # add remain fields
        # 把各数据集可能携带的其他元数据字段（难度 level、题型 type、选择题选项
        # choices、参考解 solution 等）原样复制进 sample，供判分后按类型/难度
        # 分组统计（evaluate.py 里的 type_acc）。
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
    # 把每个样本的 prompt 连续复制 n_sampling 份展平成一个大列表：
    # 总条数 = 样本数 × n_sampling。这就是"每题采样 k 次"（pass@k / 多数投票）
    # 的数据基础——temperature>0 时同一 prompt 的每次生成结果都不同。
    # 注意排列顺序：同一题的 n_sampling 份是相邻的，后文按此约定切回每题的结果。
    input_prompts = [
        sample["prompt"] for sample in samples for _ in range(args.n_sampling)
    ]
    if args.apply_chat_template:
        # 可选：用 tokenizer 把裸 prompt 包成模型原生对话模板（自动添加
        # <think>...<|im_start|>assistant 之类的角色标记）。
        # tokenize=False：只拼字符串不转 token id；add_generation_prompt=True：
        # 在末尾补上"助手请开始回答"的引导标记。
        # system 行被注释掉，因为 Qwen 的对话模板自带同样的系统指令（见行尾注释）。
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
    # remain_prompts：还"在生成中"的 (全局序号 i, 当前完整文本) 对；
    # end_prompts：已经生成完毕的。序号 i 用于多轮生成后恢复与 input_prompts
    # 一致的顺序（vLLM 返回顺序不保证与输入一致）。
    remain_prompts = input_prompts
    remain_prompts = [(i, prompt) for i, prompt in enumerate(remain_prompts)]
    end_prompts = []

    # 最多允许几轮"生成→执行代码→再生成"：cot（纯思维链，不执行代码）与
    # pal（一段代码直接出答案）只需 1 轮；tool-integrated 等模式最多 4 轮。
    max_func_call = 1 if args.prompt_type in ["cot", "pal"] else 4

    # 停止词列表：生成文本一旦命中这些字符串立刻停止。前三个是各家模型的
    # "文本结束"特殊标记；后面按 prompt 模板追加"下一题开始"的标志，
    # 防止模型答完后自顾自地续写新题目。
    stop_words = ["</s>", "<|im_end|>", "<|endoftext|>"]

    # 按 prompt 模板类型追加各自的停止词：
    # cot 模板多题之间用 "Question:" 分隔；pal/tool-integrated 用 "---" 分隔题目、
    # "```output" 是留给执行结果的位置；wizard/platypus 用 Instruction/Response；
    # jiuzhang（九章）模板用 "## Question"；numina 用 "### Problem"；
    # pure 系列用连续三个换行。
    if args.prompt_type in ["cot"]:
        stop_words.append("\n\nQuestion:")
    if args.prompt_type in ["pal", "tool-integrated", "jiuzhang_tora"]:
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
    # 正式推理开始，计时从这里算起（后面的 time_use 只统计推理+执行代码的时间）。
    start_time = time.time()
    # 多轮生成主循环：每轮对当前所有"未完成"的 prompt 各生成一次；
    # 需要执行代码的模式下，执行结果会拼回 prompt 进入下一轮（epoch）。
    for epoch in range(max_func_call):
        print("-" * 20, "Epoch", epoch)
        current_prompts = remain_prompts
        # 所有 prompt 都已生成完毕则提前结束。
        if len(current_prompts) == 0:
            break

        # get all outputs
        # 取出本轮所有待生成 prompt 的纯文本（丢掉序号，序号在 current_prompts 里保留）。
        prompts = [item[1] for item in current_prompts]
        if args.use_vllm:
            # vLLM 批量生成：一次性把所有 prompt 交给推理引擎，内部自动做
            # 连续批处理调度（比逐条生成快得多）。
            outputs = llm.generate(
                prompts,
                # SamplingParams：本次生成的超参数集合。
                SamplingParams(
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    # max_tokens：单次生成的 token 数上限。
                    max_tokens=args.max_tokens_per_call,
                    # n=1：每条 prompt 只返回 1 条输出——"每题采样 n_sampling 次"
                    # 已在前文用"prompt 复制 n 份"实现，不依赖这里的 n。
                    n=1,  # n: Number of output sequences to return for the given prompt.
                    # stop：停止词（字符串匹配），生成文本一旦命中立即截断。
                    stop=stop_words,
                    # stop_token_ids：按 token id 停止（比字符串匹配更可靠）。
                    # Qwen2 系列：151645 = <|im_end|>（对话轮结束标记），
                    # 151643 = <|endoftext|>（文本结束标记）；其他模型不设。
                    stop_token_ids=(
                        [151645, 151643]
                        if "qwen2" in args.model_name_or_path.lower()
                        else None
                    ),
                ),
            )

            # vLLM 并发调度的返回顺序不保证与输入一致，按 request_id
            # （提交时分配的自增编号）排序，恢复成与 prompts 相同的顺序；
            # 再逐条取出第一条候选输出的纯文本。
            outputs = sorted(
                outputs, key=lambda x: int(x.request_id)
            )  # sort outputs by request_id
            outputs = [output.outputs[0].text for output in outputs]
            # token_lens = [len(tokenizer.encode(output)) for output in outputs]  # 计算 token 长度
        else:
            # HuggingFace 备选后端：调用 model_utils.generate_completions，
            # 按 batch_size=16 分批 generate，遇到 stop_words 停止，
            # 返回值同样与 prompts 一一对应（已去掉 prompt 前缀）。
            outputs = generate_completions(
                model=llm,
                tokenizer=tokenizer,
                prompts=prompts,
                max_new_tokens=args.max_tokens_per_call,
                batch_size=16,
                stop_id_sequences=stop_words,
            )

        # 安全断言：输出条数必须与输入 prompt 条数一致，否则后文按位配对会错位。
        assert len(outputs) == len(current_prompts)

        # process all outputs
        # 逐条分类本轮输出：query = "prompt + 迄今全部生成文本"；把本轮新生成
        # 的 output 接到 query 末尾后，决定这条样本是"待执行代码"还是"已完成"。
        # remain_prompts/remain_codes：本轮需要沙箱执行代码再继续生成的；
        # end_prompts：生成已结束的。
        remain_prompts = []
        remain_codes = []
        for (i, query), output in zip(current_prompts, outputs):
            output = output.rstrip()
            query += output
            if args.prompt_type == "pal":
                # PAL 模式：整道题靠一段程序解决，所有输出都进入"待执行"队列；
                # 若输出里有 ```python 代码块，用 extract_program 抽出纯程序文本。
                remain_prompts.append((i, query))
                if "```python" in output:
                    output = extract_program(query)
                remain_codes.append(output)
            elif args.prompt_type == "cot":
                # 纯思维链模式：不执行任何代码，一次生成即视为完成。
                end_prompts.append((i, query))
            elif "boxed" not in output and output.endswith("```"):
                # 工具集成模式：输出以 ``` 结尾且还没出现 \boxed 答案，
                # 说明模型刚写完一个代码块，正等待我们执行并把结果喂回去。
                program = extract_program(query)
                remain_prompts.append((i, query))
                remain_codes.append(program)
            else:
                # 其余情况（如已给出 \boxed 答案）：视为生成完成。
                end_prompts.append((i, query))

        # execute the remain prompts
        # 把本轮收集的所有代码一次性送进 Python 沙箱批量执行；
        # remain_results[k] = (res 执行结果, report 失败时的报错信息)。
        remain_results = executor.batch_apply(remain_codes)
        for k in range(len(remain_prompts)):
            i, query = remain_prompts[k]
            res, report = remain_results[k]
            # 有正常输出用输出，否则把报错信息喂回给模型（让它看到错误自行修正）。
            exec_result = res if res else report
            if "pal" in args.prompt_type:
                # PAL 模式：程序的返回值就是最终答案，直接包成 \boxed{...} 格式。
                exec_result = "\\boxed{" + exec_result + "}"
            # 把执行结果包成 ```output ...``` 文本块拼回 prompt，
            # 下一轮生成时模型就能"看到"代码运行结果并继续推理。
            exec_result = f"\n```output\n{exec_result}\n```\n"
            query += exec_result
            # not end
            # 已经是最后一轮（不会再有下一次生成）：明确告诉模型调用次数已达上限，
            # 促使它基于已有信息直接给出答案。
            if epoch == max_func_call - 1:
                query += "\nReach max function call limit."
            remain_prompts[k] = (i, query)

    # unsolved samples
    # 跑满 max_func_call 轮后仍未"自然结束"的样本（例如代码反复报错、一直没写出
    # \boxed 答案），打印数量并全部并入已完成列表，保证每条输入都有对应输出。
    print("Unsolved samples:", len(remain_prompts))
    end_prompts.extend(remain_prompts)
    # sort by idx
    # 按全局序号 i 排序，恢复成与 input_prompts 完全一致的顺序
    # （即"第 0 题×n_sampling、第 1 题×n_sampling、……"）。
    end_prompts = sorted(end_prompts, key=lambda x: x[0])

    # remove input_prompt from end_prompt
    # 从完整对话文本中减去原始输入 prompt，得到纯粹的"模型生成部分"
    # （思维链文本和/或代码）；再截掉可能残留的停止词。
    codes = []
    assert len(input_prompts) == len(end_prompts)
    for i in range(len(input_prompts)):
        _, end_prompt = end_prompts[i]
        code = end_prompt.split(input_prompts[i])[-1].strip()
        for stop_word in stop_words:
            if stop_word in code:
                code = code.split(stop_word)[0].strip()
        codes.append(code)

    # extract preds
    # 提取预测答案：run_execute 按 prompt_type 处理每条生成文本——
    # 代码类模式先执行代码取结果，文本类模式则从中抽取 \boxed{} 里的内容并规范化。
    # 返回 (预测答案, 执行/抽取报告) 二元组列表，顺序与 codes（即 input_prompts）一致。
    results = [
        run_execute(executor, code, args.prompt_type, data_name) for code in codes
    ]
    # 推理+代码执行总耗时（秒）。
    time_use = time.time() - start_time

    # put results back to examples
    # 把展平的生成结果按样本归位：第 i 题对应 codes/results 中连续的
    # [i*n_sampling, (i+1)*n_sampling) 这一段（前文复制 prompt 时的排列约定）。
    all_samples = []
    for i, sample in enumerate(samples):
        code = codes[i * args.n_sampling: (i + 1) * args.n_sampling]
        result = results[i * args.n_sampling: (i + 1) * args.n_sampling]
        # preds：n_sampling 个预测答案；reports：对应的执行/抽取报告。
        preds = [item[0] for item in result]
        reports = [item[1] for item in result]
        # token_lengths = token_lens[i * args.n_sampling : (i + 1) * args.n_sampling]
        # 选择题答案清洗（逐个采样检查）：
        # 情况一：标准答案是单个 A-E 字母但预测不是 → 用 choice_answer_clean
        #         从生成文本里强行抽取选项字母；
        # 情况二：标准答案是字母组合（如 "ABD"）但预测混入了别的字符 →
        #         只保留预测中的 A-E 字母。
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

        # prompt 太长，落盘前删掉以节省文件体积（question/gt 等字段已足够复现）。
        sample.pop("prompt")
        # sample.update({"code": code, "pred": preds, "report": reports, "token_length": token_lengths})
        sample.update({"code": code, "pred": preds, "report": reports})
        all_samples.append(sample)

    # add processed samples
    # --use_pass_k 打开时提示将计算 pass@k 指标（k = 1,2,4,8,...：
    # 每题取前 k 次采样，只要有一次答对就算通过）。
    if args.use_pass_k:
        print('✨pass_k will be used!')

    # 并入断点续评恢复的旧结果，保证判分覆盖数据集的全部样本。
    all_samples.extend(processed_samples)
    # 核心判分：evaluate() 内部用 latex2sympy/sympy 把预测答案与标准答案都解析成
    # 符号表达式再做"数学等价"比较（例如 0.5、\frac{1}{2}、50\% 视为同一答案），
    # 比较在独立进程池中带 3 秒超时执行，防止符号计算卡死。
    # 返回：带 score 字段的样本列表、指标字典 result_json（acc / acc_pass_k /
    # 超时数等）、得分矩阵 score_mat（每行一题、每列一次采样，元素为 0/1）。
    all_samples, result_json, score_mat = evaluate(
        samples=all_samples,
        data_name=data_name,
        prompt_type=args.prompt_type,
        execute=True,
        use_pass_k=args.use_pass_k
    )

    # save outputs
    # 仅当本次有新结果（样本数多于旧结果）且开启 --save_outputs 时，
    # 把全部样本明细写成 jsonl（每行一个 JSON 对象，含题面、生成文本、预测、得分）。
    if len(processed_samples) < len(all_samples) and args.save_outputs:
        save_jsonl(all_samples, out_file)

    # 把耗时补进指标字典：秒数 + "分:秒" 字符串（minite 为原代码拼写，保持原样）。
    result_json["time_use_in_second"] = time_use
    result_json["time_use_in_minite"] = (
        f"{int(time_use // 60)}:{int(time_use % 60):02d}"
    )

    # 得分矩阵另存为 .npy（NumPy 二进制数组格式），便于后续离线分析
    # 每次采样的准确率、题目难度分布等。
    score_mat_file = out_file.replace(".jsonl", f"_score_mat.npy")
    np.save(score_mat_file, np.array(score_mat))

    # 指标写入 <out_file 前缀>_metrics.json（缩进 4 格便于阅读），
    # 这是每个数据集最终的评测结果文件。
    with open(
            # out_file.replace(".jsonl", f"_{args.prompt_type}_metrics.json"), "w"
            out_file.replace(".jsonl", f"_metrics.json"), "w"
    ) as f:
        json.dump(result_json, f, indent=4)

    # 返回指标字典，供 setup() 汇总打印各数据集对比表。
    return result_json


# 脚本入口（python math_eval.py ...）：解析命令行参数 → 固定随机种子保证可复现 →
# 启动 setup() 完成"加载模型 + 遍历数据集评测 + 汇总输出"。
if __name__ == "__main__":
    args = parse_args()
    set_seed(args.seed)
    setup(args)
