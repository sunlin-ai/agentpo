"""
math_eval_debug.py —— math_eval.py 的调试/小批量复跑变体:用少量样本快速验证
"5 个数学基准(aime24/math500/olympiadbench/minerva_math/amc23)评测 + pass@k"的完整流程。

整体骨架与 math_eval.py 逐行相同(数据加载→构造提示词→vLLM 批量生成→必要时多轮执行
Python 代码→抽取 \\boxed{} 答案→evaluate 判分→保存结果),区别只在以下几处:
  1. 文件开头硬编码 GPU:available_gpus = "6" 并立即写入环境变量 CUDA_VISIBLE_DEVICES,
     固定只用一张 6 号卡(math_eval.py 是运行时读环境变量,支持多卡张量并行);
  2. 命令行默认值全部改为"调试小跑":数据集换成上述 5 个测试基准、split=test、
     --end 5(每数据集只跑前 5 题)、temperature=0(贪心解码,输出基本可复现)、
     n_sampling=2(每题采样 2 次)、prompt_type=llama3、默认模型 Llama-3.2-3B-Instruct、
     use_pass_k 默认 True;
  3. --use_vllm/--save_outputs/--overwrite 从 action="store_true" 开关改成 default=True 的
     "带值参数":默认开启,但命令行再传这些旗标时必须跟一个值(argparse 行为变化,见交付报告);
  4. setup() 的张量并行卡数直接对硬编码字符串求 len("6")=1,即单卡;
  5. 删掉了每个数据集跑完后 "=====" 分隔的逐数据集明细打印(仍保留最终汇总表);
  6. main() 中 evaluate() 的返回值只解包 2 个(all_samples, result_json),而当前 evaluate.py
     返回 3 个值(多一个 score_mat 得分矩阵),运行到此处会抛 "too many values to unpack";
     相应地也删掉了 score_mat 的 np.save 落盘(math_eval.py 会保存 *_score_mat.npy)。

术语:vLLM 是高吞吐的大模型批量推理引擎;pass@k 指"每题采样 k 次,至少一次答对"的比例;
temperature=0 即每步都选概率最高的 token(贪心解码)。
"""
import random
import os
import argparse
import time
from vllm import LLM, SamplingParams
from datetime import datetime
from tqdm import tqdm


import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from evaluate import evaluate
from utils import set_seed, load_jsonl, save_jsonl, construct_prompt
from parser import *
from trajectory import *
from data_loader import load_data
from python_executor import PythonExecutor
from model_utils import load_hf_lm_and_tokenizer, generate_completions

SYSTEM = 'Please reason step by step, and put your final answer within \\boxed{{}}.'
# 【与 math_eval.py 差异①】调试用硬编码:只暴露 6 号 GPU(单卡),并在模块导入时就设置好环境变量;
# math_eval.py 中无此两行,GPU 列表在 setup() 里从环境变量读取
available_gpus = "6"
os.environ["CUDA_VISIBLE_DEVICES"] = available_gpus

# 【差异②③】命令行默认值整体改为"小规模调试跑":5 个测试基准、split=test、每题区间 [0,5)、
# 贪心解码、每题采样 2 次、pass@k 默认开启;且 use_vllm/save_outputs/overwrite 不再是开关旗标
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_names", default="aime24,math500,olympiadbench,minerva_math,amc23", type=str)
    parser.add_argument("--data_dir", default="/home/sunl/verl_rl/evaluate_math/evaluation/data", type=str)
    parser.add_argument("--model_name_or_path", default="/home/sunl/verl_rl/ckpts/unsloth_Llama-3.2-3B-Instruct", type=str)
    parser.add_argument("--output_dir", default="runs/hard1000_dapo_last", type=str)
    parser.add_argument("--prompt_type", default="llama3", type=str)
    parser.add_argument("--split", default="test", type=str)
    parser.add_argument("--num_test_sample", default=-1, type=int)  # -1 for full data
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--start", default=0, type=int)
    # 只评测下标区间 [start, end) 内的题目:默认前 5 题,用于快速验证流程(math_eval.py 默认 -1 即全量)
    parser.add_argument("--end", default=5, type=int)
    parser.add_argument("--temperature", default=0, type=float)
    parser.add_argument("--n_sampling", default=2, type=int)
    parser.add_argument("--top_p", default=1, type=float)
    parser.add_argument("--top_k", default=-1, type=int)
    parser.add_argument("--max_tokens_per_call", default=2048, type=int)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--use_vllm", default=True)
    parser.add_argument("--save_outputs", default=True)
    parser.add_argument("--overwrite", default=True)
    parser.add_argument("--use_safetensors", action="store_true")
    parser.add_argument("--num_shots", type=int, default=0)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--use_pass_k", type=bool, default=True)

    parser.add_argument(
        "--apply_chat_template",
        action="store_true",
        help="Apply chat template to prompt.",
    )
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


def prepare_data(data_name, args):
    """加载指定数据集,并按 num_test_sample/shuffle/start/end 截取要评测的题目;
    拼出输出 jsonl 文件名;若非 overwrite 模式,还会读入目录下同前缀的已完成结果,
    按 idx 去重后跳过(断点续跑)。与 math_eval.py 完全一致。
    返回:(待跑样本列表, 已完成样本列表, 输出文件路径)。"""
    examples = load_data(data_name, args.split, args.data_dir)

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
    """初始化本地推理引擎(vLLM 或 HF transformers 二选一),逐个数据集调用 main()
    完成"推理+判分",最后打印含平均值(avg)与耗时的汇总表。
    【差异④】与 math_eval.py 不同:这里不读环境变量,张量并行卡数直接用文件开头
    硬编码字符串 available_gpus="6" 的长度(len=1),即固定单卡。"""
    # load model
    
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

    # 【差异⑤】math_eval.py 在此处还有一段 "=====" 分隔的逐数据集结果明细打印,调试版省略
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
    """单个数据集的完整评测流程(与 math_eval.py 基本一致,仅 evaluate 返回值解包处不同):
    1) prepare_data 取题 → 逐题解析题面/标准答案并用 construct_prompt 拼提示词;
    2) 每题复制 n_sampling 份,交给 vLLM/HF 批量生成;输出以 ``` 结尾且无 \\boxed 时,
       抽出其中 Python 代码执行、把结果拼回提示词继续生成(最多 4 轮,cot/pal 模式只 1 轮);
    3) 从最终解答中抽取预测答案(选择题答案会做字母清洗);
    4) 调 evaluate() 判分统计(含 pass@k),保存 jsonl 与 metrics.json。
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

        if idx == args.start:
            print(full_prompt)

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
        ]:
            if key in example:
                sample[key] = example[key]
        samples.append(sample)

    # repeat n times
    input_prompts = [
        sample["prompt"] for sample in samples for _ in range(args.n_sampling)
    ]
    if args.apply_chat_template:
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
    remain_prompts = input_prompts
    remain_prompts = [(i, prompt) for i, prompt in enumerate(remain_prompts)]
    end_prompts = []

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

        # get all outputs
        prompts = [item[1] for item in current_prompts]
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
        remain_prompts = []
        remain_codes = []
        for (i, query), output in zip(current_prompts, outputs):
            output = output.rstrip()
            query += output
            if args.prompt_type == "pal":
                remain_prompts.append((i, query))
                if "```python" in output:
                    output = extract_program(query)
                remain_codes.append(output)
            elif args.prompt_type == "cot":
                end_prompts.append((i, query))
            elif "boxed" not in output and output.endswith("```"):
                program = extract_program(query)
                remain_prompts.append((i, query))
                remain_codes.append(program)
            else:
                end_prompts.append((i, query))

        # execute the remain prompts
        remain_results = executor.batch_apply(remain_codes)
        for k in range(len(remain_prompts)):
            i, query = remain_prompts[k]
            res, report = remain_results[k]
            exec_result = res if res else report
            if "pal" in args.prompt_type:
                exec_result = "\\boxed{" + exec_result + "}"
            exec_result = f"\n```output\n{exec_result}\n```\n"
            query += exec_result
            # not end
            if epoch == max_func_call - 1:
                query += "\nReach max function call limit."
            remain_prompts[k] = (i, query)

    # unsolved samples
    print("Unsolved samples:", len(remain_prompts))
    end_prompts.extend(remain_prompts)
    # sort by idx
    end_prompts = sorted(end_prompts, key=lambda x: x[0])

    # remove input_prompt from end_prompt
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
    results = [
        run_execute(executor, code, args.prompt_type, data_name) for code in codes
    ]
    time_use = time.time() - start_time

    # put results back to examples
    all_samples = []
    for i, sample in enumerate(samples):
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
        sample.update({"code": code, "pred": preds, "report": reports})
        all_samples.append(sample)

    # add processed samples
    if args.use_pass_k:
        print('✨pass_k will be used!')

    all_samples.extend(processed_samples)
    # 【差异⑥】这里只解包 2 个返回值,而当前 evaluate.py 的 evaluate() 返回 3 个
    # (samples, result_json, score_mat),运行到此行会抛 "too many values to unpack";
    # 疑似调试版基于旧版 evaluate.py(两返回值)编写后未同步更新——按"只增不改"规则保留原样
    all_samples, result_json = evaluate(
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

    # 【差异⑥续】math_eval.py 在此处还会把得分矩阵 score_mat 用 np.save 存成 *_score_mat.npy,
    # 调试版删掉了该步骤;下面仅把汇总指标 result_json 写成 *_metrics.json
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
