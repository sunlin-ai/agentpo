"""
math_eval_promptpo.py —— PromptPO 变体评测脚本:评测"协作者模型 + 执行者模型"两个模型
协作解数学题的效果(对应论文里用强化学习训练的协作范式)。

与 math_eval.py 的关系:整体骨架相同(数据加载 → 构造提示词 → vLLM 批量生成 → 必要时多轮
执行 Python 代码 → 抽取 \\boxed{} 答案 → evaluate() 判分 → 保存 jsonl/score_mat.npy/metrics),
核心区别是把"解题"拆成两个角色:
  - 执行者(actor):远端 API 模型(如 Qwen-plus/DeepSeek,经 OpenAI 兼容接口调用,
    见 --actor_model 与 get_solution()),负责产出最终解答;
  - 协作者(collaborator):本地用 vLLM/HF 加载的模型(--model_name_or_path),负责提供辅助信息。
--cooperation_mode 决定三种协作方式:
  - base:无协作基线,执行者直接解原题(系统提示为普通助手);其输出会被 critic 模式复用;
  - assistant:协作者先按系统提示 SYSTEM 把原题"改写得更易懂",其输出作为提示拼进
    "Problem: 原题 (Hint: 协作者输出)" 再交给执行者求解;
  - critic:协作者按 verification_system_prompt 审阅执行者的初版解答(base 模式产物)、
    只指出错误与逻辑缺口,执行者再根据 "原题 + Comment: 意见" 修订出最终解答。

单数据集流程:prepare_data 按模式选数据源(critic 读 base 模式的输出目录)→ main 构造带
系统提示的对话模板 → 协作者本地批量生成中间结果(mid_result)→ get_solution 分批流式调用
执行者 API 得到最终解答 → 判分并保存(mid_result 一并写入结果 jsonl)。
"""
import random
import os
import argparse
import time
from vllm import LLM, SamplingParams
from datetime import datetime
from tqdm import tqdm


import torch
from openai import OpenAI
from transformers import AutoTokenizer, AutoModelForCausalLM

from evaluate import evaluate
from utils import set_seed, load_jsonl, save_jsonl, construct_prompt
from parser import *
from trajectory import *
from data_loader import load_data
from python_executor import PythonExecutor
from model_utils import load_hf_lm_and_tokenizer, generate_completions

# available_gpus = "6"
# os.environ["CUDA_VISIBLE_DEVICES"] = available_gpus

# base 模式的系统提示:执行者以普通助手身份直接解题
SYSTEM_base = "You are a helpful AI assistant."

# assistant 模式的系统提示:要求协作者把题目改写得更通俗易懂(改写结果作为 Hint 给执行者)
SYSTEM = "Rewrite the question below to make it easier to understand."

# critic 模式的系统提示:要求协作者审阅"题目+当前解答",只指出错误/逻辑缺口/缺失论证,不代写解答
verification_system_prompt ="""Given a question and its current solution, analyze the solution and provide concise, specific feedback identifying any errors, logical gaps, or missing justifications. 
Do not rewrite the solution, only highlight issues. 
"""

# 商用 API(阿里云 dashscope 兼容网关)的密钥占位:当前为空字符串,实际使用前需自行填入
openai_api_key_ai_lab = ''

# 自建推理服务(vLLM 等部署出的 OpenAI 兼容接口)的"模型别名 → 服务地址 base_url"映射表
llm_model_dict = {
    "Qwen2.5-72b": "http://174.34.106.21:10001/v1",
    # "Qwen2.5-7b": "http://174.34.106.21:10003/v1",
    "Qwen2.5-14b": "http://174.34.106.20:10001/v1",
    # "Qwen2.5-7b": "http://174.34.106.20:10001/v1",
    "Qwen3-4b": "http://174.34.106.20:10003/v1",
    "llm-grpo": "http://174.34.106.20:10060/v1",
    # "Llama-3.1-8B": "http://174.34.106.20:10003/v1",
    "Llama-3.2-3B": "http://174.34.106.21:10005/v1",
    "Llama-3.1-8B": "http://174.34.106.21:10005/v1",
    "aliyuncs-api": "https://vpc-cn-beijing.dashscope.aliyuncs.com/compatible-mode/v1",
}

# 商用 API 模型的"别名 → [实际模型名, api_key]"映射(统一走下面的 aliyuncs-api 网关)
configs = {
    "Qwen-max-uaes-1206": ["qwen-max", openai_api_key_ai_lab],
    "Qwen-plus-uaes-1206": ["qwen-plus", openai_api_key_ai_lab],
    "deepseek-r1-uaes-1206": ["deepseek-r1", openai_api_key_ai_lab],
    "deepseek-v3-uaes-1206": ["deepseek-v3", openai_api_key_ai_lab],
    "qwq-32b-preview-uaes-1206": ["qwq-32b-preview", openai_api_key_ai_lab],
}

# "自建服务"模型白名单:--actor_model 的名字在 llm_model_dict 里就走内网直连(api_key 随意),
# 否则按 configs + aliyuncs-api 网关调用商用模型
uaes_model_list = ["Qwen2.5-72b", "Qwen2.5-14b", "Qwen2.5-7b", "Qwen2.5-3b","Llama-3.2-3B", "Llama-3.1-8B", "Qwen3-4b"]


def parse_args():
    """命令行参数:大部分同 math_eval.py(数据集/采样参数/vLLM 开关等);
    PromptPO 新增两个关键参数:--actor_model(远端执行者模型别名)与
    --cooperation_mode(协作模式:base/assistant/critic,见模块 docstring)。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_names", default="aime24,math500,olympiadbench,minerva_math,amc23", type=str)
    parser.add_argument("--data_dir", default="/home/sunl/verl_rl/evaluate_math/evaluation/data", type=str)
    parser.add_argument("--model_name_or_path", default="/home/sunl/verl_rl/ckpts/Qwen2.5-3B-Instruct", type=str)
    parser.add_argument("--output_dir", default="runs/hard1000_dapo_last", type=str)
    parser.add_argument("--prompt_type", default="llama3", type=str)
    parser.add_argument("--split", default="test", type=str)
    parser.add_argument("--num_test_sample", default=-1, type=int)  # -1 for full data
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--start", default=0, type=int)
    parser.add_argument("--end", default=5, type=int)
    parser.add_argument("--temperature", default=0, type=float)
    parser.add_argument("--n_sampling", default=1, type=int)
    parser.add_argument("--top_p", default=1, type=float)
    parser.add_argument("--top_k", default=-1, type=int)
    parser.add_argument("--max_tokens_per_call", default=768, type=int)
    parser.add_argument("--shuffle", default=False)
    parser.add_argument("--use_vllm", default=True)
    parser.add_argument("--save_outputs", default=True)
    parser.add_argument("--overwrite",  default=True)
    parser.add_argument("--use_safetensors", default=False)
    parser.add_argument("--num_shots", type=int, default=0)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--use_pass_k", type=bool, default=True)
    # PromptPO 新增:远端"执行者"模型别名(见 llm_model_dict/configs)与协作模式
    parser.add_argument("--actor_model", type=str, default="Qwen-plus-uaes-1206")
    parser.add_argument("--cooperation_mode", type=str, default="critic")
    parser.add_argument("--apply_chat_template",default=True, help="Apply chat template to prompt.",)
    parser.add_argument("--pipeline_parallel_size", type=int, default=1)
    parser.add_argument(
        "--adapt_few_shot",
        action="store_true",
        help="Few shot for multiple-choice questions, zero shot for others.",
    )
    args = parser.parse_args()
    args.top_p = (
        1 if args.temperature == 0 else args.top_p
    )  # top_p must be 1 when using greedy sampling (vllm)
    return args


def get_solution(prompt_lst, llm_model, cooperation_mode):
    """调用远端"执行者"模型,为一批提示词生成最终解答。

    输入:
      prompt_lst: 拼好的提示词列表(已含原题及协作者的 Hint/Comment);
      llm_model: 执行者模型别名(--actor_model);
      cooperation_mode: 协作模式,决定执行者的系统提示——critic 用"请依据意见修订解答",
        base/assistant 用"一步步推理并把最终答案放进 \\boxed{}"。
    过程:按 BATCH_SIZE=64 分批;每批先为所有提示词发起流式(stream)chat.completions
      请求,再逐个把流式分片(chunk)拼成完整回答;单条出错只打印异常并记为空串,不中断整批。
    输出:与 prompt_lst 等长的回答文本列表。
    """
    BATCH_SIZE=64
    
    # 选择接入方式:别名在白名单里 → 自建服务直连(模型名取服务自报的第一个);
    # 否则 → 走阿里云兼容网关,真实模型名与密钥从 configs 取
    if llm_model in uaes_model_list:
        llm_model_base = llm_model
        openai_api_base = llm_model_dict[llm_model_base]
        openai_api_key = "empty"
        client = OpenAI(api_key=openai_api_key, base_url=openai_api_base, timeout=6000)
        model = client.models.list().data[0].id

    else:
        llm_model_base = "aliyuncs-api"
        openai_api_base = llm_model_dict[llm_model_base]
        model, openai_api_key = configs[llm_model]
        client = OpenAI(api_key=openai_api_key, base_url=openai_api_base, timeout=6000)

    # 按协作模式选执行者的系统提示(critic=修订解答;base/assistant=正常解题并要求 \boxed 格式答案)
    if cooperation_mode=="critic":
        system_prompt='You have an opportunity to improve your solution. Please review Current Solution and Comment carefully. Correct errors and fill justification gaps if any.'
        
    elif cooperation_mode in ["base", "assistant"]:
        system_prompt='Please reason step by step, and put your final answer within \\boxed{{}}.'

    all_responses = []

    for i in range(0, len(prompt_lst), BATCH_SIZE):
        batch_prompts = prompt_lst[i:i + BATCH_SIZE]
        print(f"Processing batch {i//BATCH_SIZE + 1}, prompts {i} to {min(i + BATCH_SIZE - 1, len(prompt_lst) - 1)}") 
        
        batch_messages = []
        for prompt in batch_prompts:
            # 每条提示词追加"一步步思考并把最终答案放进 \boxed{}"的要求
            # (注意:这不是 f-string,{{}} 会原样以两个花括号传给模型,见交付报告)
            prompt += " Let's think step by step and output the final answer within \\boxed{{}}."
            messages = [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': prompt}
            ]
            batch_messages.append(messages)

        # 先为整批提示词逐条创建流式请求(相当于并发发出),下一步再统一收流,提高吞吐
        batch_completions = []
        for messages in batch_messages:
            completion = client.chat.completions.create(
                messages=messages,
                model=model,
                stream=True,
                max_tokens=2048,
                temperature=0,
                top_p=1.0
            )
            batch_completions.append(completion)

        # 逐条把流式返回的 chunk 拼接成完整回答文本;任何一条中途出错就记为空串并继续
        batch_responses = []
        for completion in batch_completions:
            response_item = ""
            try:
                for chunk in completion: 
                    content = chunk.choices[0].delta.content
                    if content is not None:
                        response_item += content
            except Exception as e:
                print(f"Error processing a completion in batch: {e}")
                response_item = "" 
            batch_responses.append(response_item)

        all_responses.extend(batch_responses)

    return all_responses


def prepare_data(data_name, args):
    """与 math_eval.py 的 prepare_data 基本一致(截取题目、拼输出文件名、断点续跑去重),
    区别在数据源:critic 模式不用原始数据集,而是去读 base 模式的输出目录
    (outputs/runs/Base_<actor_model>),因为"审阅"需要执行者的初版解答(sample['code'][0]);
    is_org_data 标志告知 load_data 按原始数据集还是按已推理结果 jsonl 的格式解析。
    返回:(待跑样本列表, 已完成样本列表, 输出文件路径)。"""
    if args.cooperation_mode=="critic":
        is_org_data=False
        data_dir=f"/home/sunl/verl_rl/evaluate_math/outputs/runs/Base_{args.actor_model}"
        
    elif args.cooperation_mode in ["base","assistant"]:
        is_org_data=True
        data_dir=args.data_dir

    examples = load_data(data_name, args.split, data_dir, is_org_data)

    # sample `num_test_sample` from dataset
    if args.num_test_sample > 0:
        # examples = random.sample(examples, min(args.num_test_sample, len(examples)))
        examples = examples[: args.num_test_sample]

    # shuffle
    if args.shuffle:
        random.seed(datetime.now().timestamp())
        random.shuffle(examples)

    # select start and end
    examples = examples[args.start: len(examples) if args.end == -1 else args.end]

    # get out_file name
    dt_string = datetime.now().strftime("%m-%d_%H-%M")
    model_name = "/".join(args.model_name_or_path.split("/")[-2:])
    out_file_prefix = f"{args.split}_{args.prompt_type}_{args.num_test_sample}_seed{args.seed}_t{args.temperature}"
    output_dir = args.output_dir
    if not os.path.exists(output_dir):
        output_dir = f"outputs/{output_dir}"
    out_file = f"{output_dir}/{data_name}/{out_file_prefix}_s{args.start}_e{args.end}.jsonl"
    os.makedirs(f"{output_dir}/{data_name}", exist_ok=True)

    # load all processed samples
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
    processed_samples = {sample["idx"]: sample for sample in processed_samples}
    processed_idxs = list(processed_samples.keys())
    processed_samples = list(processed_samples.values())
    examples = [example for example in examples if example["idx"] not in processed_idxs]
    return examples, processed_samples, out_file

def setup(args):
    """加载本地"协作者"模型(vLLM 或 HF transformers),逐个数据集调用 main() 推理+评测,
    最后打印逐数据集明细与含平均值(avg)/耗时的汇总表。
    注意:即使执行者走远端 API,本脚本仍会按 --model_name_or_path 加载本地协作者模型。"""
    # load model
    available_gpus = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if args.use_vllm:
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
        tokenizer = None
        if args.apply_chat_template:
            tokenizer = AutoTokenizer.from_pretrained(
                args.model_name_or_path, trust_remote_code=True
            )
    else:
        llm, tokenizer = load_hf_lm_and_tokenizer(
            model_name_or_path=args.model_name_or_path,
            load_in_half=True,
            use_fast_tokenizer=True,
            use_safetensors=args.use_safetensors,
        )

    # infer & eval
    data_list = args.data_names.split(",")
    results,cost_times = [],[]
    for data_name in data_list:
        start_time=time.time()
        results.append(main(llm, tokenizer, data_name, args))
        cost_times.append(time.time()-start_time)

    print("=====================================")
    for data_name, result in zip(data_list,results):
        print(f"\n\n{data_name}: {result}")
    print("=====================================")

    # add "avg" result to data_list and results
    data_list.append("avg")
    results.append(
        {
            "acc": sum([result["acc"] for result in results]) / len(results),
        }
    )
    cost_times.append(sum(cost_times)/len(cost_times))

    # print all results
    pad = max([len(data_name) for data_name in data_list])
    print("\t".join(data_name.ljust(pad, " ") for data_name in data_list))
    print("\t".join([f"{result['acc']:.1f}".ljust(pad, " ") for result in results]))
    print("\t".join([f"{cost_time:.1f}".ljust(pad, " ") for cost_time in cost_times]))


def is_multi_choice(answer):
    """判断答案字符串是否只由选项字母 A-E 组成(用于决定是否按选择题方式清洗预测答案)。"""
    for c in answer:
        if c not in ["A", "B", "C", "D", "E"]:
            return False
    return True


def main(llm, tokenizer, data_name, args):
    """单个数据集的 PromptPO 评测主流程:
    1) 构造样本;按 cooperation_mode 决定提示词内容与系统提示,并用协作者模型的
       chat 模板包成对话文本(此后每条输入是 (原始问题, 模板化提示词) 二元组);
    2) 每轮(epoch):协作者模型本地批量生成中间输出(改写/点评),拼成给执行者的新提示词,
       get_solution 调远端执行者 API 生成解答;若解答以 ``` 结尾且无 \\boxed,则抽出其中
       Python 代码执行、把结果拼回提示词进入下一轮(最多 4 轮,同 math_eval.py 的工具集成逻辑);
    3) 抽取答案、evaluate() 判分,保存 jsonl/score_mat.npy/metrics.json,
       并把第 0 轮协作者的中间输出写入每条样本的 mid_result 字段。
    返回:该数据集的指标字典 result_json。"""
    examples, processed_samples, out_file = prepare_data(data_name, args)
    print("=" * 50)
    print("data:", data_name, ",remain samples:", len(examples))
    if len(examples) > 0:
        print(examples[0])

    # init python executor
    if "pal" in args.prompt_type:
        executor = PythonExecutor(get_answer_expr="solution()")
    else:
        executor = PythonExecutor(get_answer_from_stdout=True)

    samples = []
    for example in tqdm(examples, total=len(examples)):
        idx = example["idx"]

        # parse question and answer
        example["question"] = parse_question(example, data_name)
        if example["question"] == "":
            continue
        gt_cot, gt_ans = parse_ground_truth(example, data_name)
        example["gt_ans"] = gt_ans
        full_prompt = construct_prompt(example, data_name, args)

        sample = {
            "idx": idx,
            "question": example["question"],
            "gt_cot": gt_cot,
            "gt": gt_ans,
            "prompt": full_prompt,
        }

        # add remain fields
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
            "code"
        ]:
            if key in example:
                sample[key] = example[key]
        samples.append(sample)

    # repeat n times
    # 按协作模式构造执行者的输入与协作者的系统提示:base/assistant 直接用原题;
    # critic 用 "原题 + 待审解答"(解答取自 base 模式保存的 sample['code'][0])
    if args.cooperation_mode == "base":
        system_prompt=SYSTEM_base
        input_prompts = [
            sample["question"] for sample in samples for _ in range(args.n_sampling)
        ]
    
    elif args.cooperation_mode =="assistant":
        system_prompt=SYSTEM
        input_prompts = [
            sample["question"] for sample in samples for _ in range(args.n_sampling)
        ]
        
    elif args.cooperation_mode=="critic":
        # critic:把执行者的初版解答拼进 "Question: ...\n\nCurrent Solution: ..." 提示词,交给协作者审阅
        system_prompt=verification_system_prompt
        input_prompts=[]
        for sample in samples:
            ques=sample["question"]
            sol=sample["code"][0]
            for _ in range(args.n_sampling):
                input_prompts.append(f"Question: {ques}\n\nCurrent Solution: {sol}")
        
    # 用协作者模型的 chat 模板把 (系统提示, 用户内容) 包成对话文本;
    # 此后 input_prompts 变为 (原始问题文本, 模板化提示词) 二元组
    if args.apply_chat_template:
        input_prompts = [(prompt,
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": system_prompt}, # qwen 自带了
                    {"role": "user", "content": prompt.strip()},
                ],
                tokenize=False,
                add_generation_prompt=True,
            ))
            for prompt in input_prompts
        ]

    print(input_prompts[0][1])

    remain_prompts = input_prompts
    # 三元组 (全局序号 i, 原始问题文本, 模板化提示词):序号用于最后按原顺序还原结果
    remain_prompts = [(i, question, prompt) for i, (question,prompt) in enumerate(remain_prompts)]
    end_prompts = []
    # mid_results 收集第 0 轮协作者的中间输出(题目改写/解答点评),最终写入结果的 mid_result 字段
    mid_results=[]
    
    max_func_call = 1 if args.prompt_type in ["cot", "pal"] else 4

    stop_words = ["</s>", "<|im_end|>", "<|endoftext|>"]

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
    start_time = time.time()
    for epoch in range(max_func_call):
        print("-" * 20, "Epoch", epoch)
        current_prompts = remain_prompts
        if len(current_prompts) == 0:
            break

        remain_prompts = []
        remain_codes = []

        # assistant/critic 模式:先让本地协作者模型对当前提示词批量生成中间输出(改写/点评)
        if args.cooperation_mode in ["assistant","critic"]:
            # get all outputs
            prompts = [item[2] for item in current_prompts]
            if args.use_vllm:
                outputs = llm.generate(
                    prompts,
                    SamplingParams(
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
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

                outputs = sorted(
                    outputs, key=lambda x: int(x.request_id)
                )  # sort outputs by request_id
                outputs = [output.outputs[0].text for output in outputs]
                # token_lens = [len(tokenizer.encode(output)) for output in outputs]  # 计算 token 长度
            else:
                outputs = generate_completions(
                    model=llm,
                    tokenizer=tokenizer,
                    prompts=prompts,
                    max_new_tokens=args.max_tokens_per_call,
                    batch_size=16,
                    stop_id_sequences=stop_words,
                )

            assert len(outputs) == len(current_prompts)

            # process all outputs
            # 把协作者输出拼进给执行者的提示词:assistant 加 "(Hint: ...)",critic 加 "Comment: ..."
            prompt_lst=[]
            for current_prompt,output in zip(current_prompts, outputs):
                output = output.rstrip()
                question=current_prompt[1]
                if args.cooperation_mode=="assistant":
                    prompt=f"Problem: {question} (Hint: {output})"
                
                elif args.cooperation_mode=="critic":
                    prompt=f"{question}\n\nComment: {output}"

                prompt_lst.append(prompt)
                if epoch==0:
                    mid_results.append(output)

            if epoch==0:
                print(prompt_lst[0])
        else:
            # base 模式:没有协作者环节,直接把原始问题(模板化提示词)交给执行者
            prompt_lst = [current_prompt[1] for current_prompt in current_prompts]
        
        # 调用远端执行者模型,生成本轮的(修订后)解答
        outputs=get_solution(prompt_lst, args.actor_model, args.cooperation_mode)

        # 与 math_eval.py 相同的收尾判断:解答以 ``` 结尾且无 \boxed → 抽出代码执行、进入下一轮;
        # 否则视为已完成,放入 end_prompts 等待抽取答案
        for (i, question, query), output in zip(current_prompts, outputs):
            output = output.rstrip()
            query += output
            if args.prompt_type == "pal":
                remain_prompts.append((i, question, query))
                if "```python" in output:
                    output = extract_program(query)
                remain_codes.append(output)
            elif "boxed" not in output and output.endswith("```"):
                program = extract_program(query)
                remain_prompts.append((i, question, query))
                remain_codes.append(program)
            elif args.prompt_type == "cot":
                end_prompts.append((i, query))
            else:
                end_prompts.append((i, query))

        # execute the remain prompts
        remain_results = executor.batch_apply(remain_codes)
        for k in range(len(remain_prompts)):
            i, question, query = remain_prompts[k]
            res, report = remain_results[k]
            exec_result = res if res else report
            if "pal" in args.prompt_type:
                exec_result = "\\boxed{" + exec_result + "}"
            exec_result = f"\n```output\n{exec_result}\n```\n"
            query += exec_result
            # not end
            if epoch == max_func_call - 1:
                query += "\nReach max function call limit."
            remain_prompts[k] = (i, question, query)

    # unsolved samples
    print("Unsolved samples:", len(remain_prompts))
    end_prompts.extend(remain_prompts)
    # sort by idx
    end_prompts = sorted(end_prompts, key=lambda x: x[0])

    # remove input_prompt from end_prompt
    codes = []
    assert len(input_prompts) == len(end_prompts)
    for i in range(len(input_prompts)):
        # 注意:此处按二元组解包,但 end_prompts 里混有两种元组——上面 append 的是 (i, query),
        # 而 remain_prompts 扩展进来的是 (i, question, query) 三元组;一旦有样本走了代码执行轮次,
        # 这行会抛 "too many values to unpack"(疑似 bug,按"只增不改"规则保留,见交付报告)
        _, end_prompt = end_prompts[i]
        code = end_prompt.split(input_prompts[i][1])[-1].strip()
        for stop_word in stop_words:
            if stop_word in code:
                code = code.split(stop_word)[0].strip()
        codes.append(code)

    # extract preds
    results = [
        run_execute(executor, code, args.prompt_type, data_name) for code in codes
    ]
    time_use = time.time() - start_time

    # put results back to examples
    all_samples = []
    for i, sample in enumerate(samples):
        
        # 每个样本取其协作者中间输出写入 mid_result(base 模式无中间输出,置空串);
        # 注意这里按"样本序号 i"取 mid_results,而 mid_results 是按"提示词条数"追加的,
        # n_sampling>1 时会错位(默认 n_sampling=1 无影响,见交付报告)
        mid_result=mid_results[i] if args.cooperation_mode in ["assistant","critic"] else ""
        
        code = codes[i * args.n_sampling: (i + 1) * args.n_sampling]
        result = results[i * args.n_sampling: (i + 1) * args.n_sampling]
        preds = [item[0] for item in result]
        reports = [item[1] for item in result]
        # token_lengths = token_lens[i * args.n_sampling : (i + 1) * args.n_sampling]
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

        sample.pop("prompt")
        # sample.update({"code": code, "pred": preds, "report": reports, "token_length": token_lengths})
        sample.update({"code": code, "pred": preds, "report": reports,"mid_result":mid_result})
        all_samples.append(sample)

    # add processed samples
    if args.use_pass_k:
        print('✨pass_k will be used!')

    all_samples.extend(processed_samples)
    all_samples, result_json, score_mat = evaluate(
        samples=all_samples,
        data_name=data_name,
        prompt_type=args.prompt_type,
        execute=True,
        use_pass_k=args.use_pass_k
    )

    # save outputs
    if len(processed_samples) < len(all_samples) and args.save_outputs:
        save_jsonl(all_samples, out_file)

    result_json["time_use_in_second"] = time_use
    result_json["time_use_in_minite"] = (
        f"{int(time_use // 60)}:{int(time_use % 60):02d}"
    )

    score_mat_file = out_file.replace(".jsonl", f"_score_mat.npy")
    np.save(score_mat_file, np.array(score_mat))

    with open(
            # out_file.replace(".jsonl", f"_{args.prompt_type}_metrics.json"), "w"
            out_file.replace(".jsonl", f"_metrics.json"), "w"
    ) as f:
        json.dump(result_json, f, indent=4)

    return result_json


if __name__ == "__main__":
    args = parse_args()
    set_seed(args.seed)
    setup(args)
