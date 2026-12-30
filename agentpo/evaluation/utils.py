# ======================================================================
# 本文件总览（中文导读）
# ----------------------------------------------------------------------
# utils.py 是评测流水线的"通用工具函数集"，提供四类支持：
# 1) 可复现性与文件读写：set_seed（固定随机种子）、
#    load_jsonl / save_jsonl（按行读写 JSONL 数据文件）；
# 2) few-shot 提示管理：EXAMPLES（示例库，来自 examples.py）、
#    load_prompt（按数据集挑选示例）、PROMPT_TEMPLATES（各模型的提示
#    模板字典）、construct_prompt（把示例 + 模板拼成完整提示词）；
# 3) 展示辅助：key_map、show_sample（美化打印一条评测样本）。
#
# 术语解释：
# - JSONL：每行一个独立 JSON 对象的文本格式，便于流式读写大数据集；
# - few-shot（少样本提示）：在正式问题前面附上若干"例题+示范解答"
#   （demos），引导模型按同样的格式解题作答；num_shots 即例题个数，
#   num_shots=0 称为 zero-shot（零样本，不给例子）；
# - 提示模板（prompt template）：带占位符的字符串（{input} 放题目、
#   {output} 放示范解答），用于把例题包装成特定模型习惯的对话/指令格式。
# ======================================================================
import os
import json
import random
# ⚠ 疑似遗留问题（仅说明不修改）：json 和 os 在文件开头第 1、2 行已经
# 导入过，下面这两行属于重复导入。不会报错（Python 会缓存已导入的
# 模块），但属于冗余代码。
import json
import os
import numpy as np
from pathlib import Path
from typing import Iterable, Union, Any

# numpy：科学计算库（这里只用它设置随机数种子）；
# examples.py 提供 get_examples()：各数据集的 few-shot 示例库。
from examples import get_examples


# ----------------------------------------------------------------------
# set_seed：固定随机种子，保证实验可复现。
# 做什么：给 numpy 随机数发生器、Python 内置 random 模块、以及环境变量
#   PYTHONHASHSEED（影响字符串哈希顺序，进而影响某些遍历顺序）分别
#   设置同一个种子。
# 为什么：评测中的随机操作（数据打乱、采样生成等）若种子不固定，
#   每次运行结果都会有微小差异，无法复现实验。
# 输入：seed 整数种子（默认 42，社区惯用的"幸运数字"）。无返回值。
# ----------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"Random seed set as {seed}")


# ----------------------------------------------------------------------
# load_jsonl：按行读取 JSONL 文件（每行是一个独立的 JSON 对象）。
# 用 yield 构成"生成器"（generator，惰性迭代器）：不一次性把整个文件
# 读进内存，而是读一行解析一行、按需产出，适合处理大数据集。
# 输入：file —— 文件路径（字符串或 pathlib.Path 对象）。
# 输出：迭代器，逐个产出每行解析出的对象（通常是字典）。
# ⚠ 疑似遗留问题（仅说明不修改）：遇到解析失败的坏行时打印内容后
#   直接 exit() 终止整个进程，处理方式偏激进。
# ----------------------------------------------------------------------
def load_jsonl(file: Union[str, Path]) -> Iterable[Any]:
    with open(file, "r", encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except:
                print("Error in loading:", line)
                exit()


# ----------------------------------------------------------------------
# save_jsonl：把样本列表写成 JSONL 文件（每行一个 JSON 对象）。
# 细节：先用 os.makedirs(exist_ok=True) 自动创建目标目录（目录已存在
#   也不报错）；json.dumps 的 ensure_ascii=False 让中文等非 ASCII 字符
#   按原样写入而不是转成 \uXXXX 转义，方便人工查看结果文件。
# 输入：samples —— 可迭代的样本集合（通常是字典列表）；
#   save_path —— 输出文件路径。无返回值（打印保存路径提示）。
# ----------------------------------------------------------------------
def save_jsonl(samples, save_path):
    # ensure path
    folder = os.path.dirname(save_path)
    os.makedirs(folder, exist_ok=True)

    with open(save_path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print("Saved to", save_path)


# lower_keys：把字典的所有键统一转成小写（值保持不变），返回新字典。
# 为什么：不同数据集的字段名大小写不一（如 "Answer" 与 "answer"），
# 统一成小写能减少后续解析代码里的分支判断。
def lower_keys(example):
    new_example = {}
    for key, value in example.items():
        if key != key.lower():
            new_key = key.lower()
            new_example[new_key] = value
        else:
            new_example[key] = value
    return new_example


# EXAMPLES：模块加载时就读取好的 few-shot 示例库，结构为
# {数据集名: [(例题1, 示范解答1), (例题2, 示范解答2), ...]}。
# 放在模块顶层意味着 import 本文件时执行一次、之后全局复用（只读缓存）。
EXAMPLES = get_examples()


# ----------------------------------------------------------------------
# load_prompt：按数据集挑选 few-shot 示例。
# 做什么：num_shots 为 0/None 时直接返回空列表（zero-shot，不给例子）；
#   否则先把数据集名"归并"——同类型的数据集共用一套示例库：
#     gsm_hard/svamp/tabmwp/asdiv/mawps 都用 gsm8k（小学应用题）的示例；
#     math_oai/hungarian_exam/math-oai/aime24/amc23 都用 math（竞赛数学）的；
#     sat_math 用 mmlu_stem（选择题）的；高考系列与初中数学共用 gaokao 的。
#   然后从 EXAMPLES 里切出前 num_shots 组示例返回。
# 输入：data_name 数据集名、prompt_type 提示类型（当前仅用于
#   tool-integrated -> tora 的名称映射，不影响示例内容）、num_shots 示例个数。
# 输出：[(题目, 解答), ...] 元组列表。
# ----------------------------------------------------------------------
def load_prompt(data_name, prompt_type, num_shots):
    if not num_shots:
        return []

    if data_name in ["gsm_hard", "svamp", "tabmwp", "asdiv", "mawps"]:
        data_name = "gsm8k"
    if data_name in ["math_oai", "hungarian_exam", "math-oai", "aime24", "amc23"]:
        data_name = "math"
    if data_name in ["sat_math"]:
        data_name = "mmlu_stem"
    if data_name in [
        "gaokao2024_I",
        "gaokao2024_II",
        "gaokao_math_qa",
        "gaokao2024_mix",
        "cn_middle_school",
    ]:
        data_name = "gaokao"

    if prompt_type in ["tool-integrated"]:
        prompt_type = "tora"

    return EXAMPLES[data_name][:num_shots]


# ----------------------------------------------------------------------
# PROMPT_TEMPLATES：各模型/各方法的提示模板字典。
# 每个条目是一个三元组（题目模板, 答案模板, 示例分隔符）：
#   - 题目模板含 {input} 占位符，之后用 .format(input=题目) 填入题面；
#   - 答案模板含 {output} 占位符，填入示例的示范解答；
#   - 分隔符用于连接多组示例（如 "\n\n" 或 "\n---\n"）。
# 模板风格模仿各模型的官方对话/指令格式，例如：
#   "qwen25-math-cot" 用 Qwen 的 <|im_start|> 对话标记并要求答案写进
#   \boxed{}；"llama3" 用 Llama-3 的 <|start_header_id|> 格式；
#   "mistral" 用 [INST]...[/INST]；"tora" 是工具集成推理（代码解题）格式。
# 小知识：模板里的 "\\boxed{{}}" —— 双花括号 {{}} 是 format 字符串中
#   字面量 "{}" 的转义写法（因为 format 会把单花括号当作占位符）。
# ⚠ 疑似遗留问题（仅说明不修改）："kpmath" 模板只有二元组（缺少第 3 个
#   分隔符元素），而 construct_prompt 会取 prompt_temp[2]，一旦使用
#   kpmath 模板将触发 IndexError（列表越界）。
# ----------------------------------------------------------------------
PROMPT_TEMPLATES = {
    "direct": ("Question: {input}\nAnswer: ", "{output}", "\n\n"),
    "cot": ("Question: {input}\nAnswer: ", "{output}", "\n\n\n"),
    "pal": ("Question: {input}\n\n", "{output}", "\n---\n"),
    "tool-integrated": ("Question: {input}\n\nSolution:\n", "{output}", "\n---\n"),
    "self-instruct": ("<|user|>\n{input}\n<|assistant|>\n", "{output}", "\n"),
    "tora": ("<|user|>\n{input}\n<|assistant|>\n", "{output}", "\n"),
    "wizard_zs": (
        "### Instruction:\n{input}\n\n### Response: Let's think step by step.",
        "{output}",
        "\n\n\n",
    ),
    "platypus_fs": (
        "### Instruction:\n{input}\n\n### Response:\n",
        "{output}",
        "\n\n\n",
    ),
    "deepseek-math": (
        "User: {input}\nPlease reason step by step, "
        "and put your final answer within \\boxed{{}}.\n\nAssistant:",
        "{output}",
        "\n\n\n",
    ),
    "kpmath": (
        "User: Please reason step by step and put your final answer at the end "
        'with "The answer is: ".\n\n{input}\n\nAssistant:',
        "{output}",
    ),
    "jiuzhang": (
        "## Question\n{input}\n\n## Solution\n",
        "{output}",
        "\n\n\n",
    ),
    "jiuzhang_tora": (
        "## Question\n{input}\n\n## Code Solution\n",
        "{output}",
        "\n\n\n",
    ),
    "jiuzhang_nl": (
        "## Question\n{input}\n\n## Natural Language Solution\n",
        "{output}",
        "\n\n\n",
    ),
    "mmiqc": (
        'Please solve the following problem and put your answer at the end with "The answer is: ".\n\n{input}\n\n',
        "{output}",
        "\n\n\n",
    ),
    "abel": (
        "Question:\n{input}\nAnswer:\nLet's think step by step.\n",
        "{output}",
        "\n\n",
    ),
    "shepherd": ("{input}\n", "{output}", "\n\n\n"),
    "qwen-boxed": (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n{input}\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
        "<|im_start|>assistant\n",
        "{output}",
        "\n\n",
    ),
    "qwen25-math-cot": (
        "<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
        "<|im_start|>user\n{input}<|im_end|>\n"
        "<|im_start|>assistant\n",
        "{output}",
        "\n\n",
    ),
    "qwen25-math-cot-extra": (
        "<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
        "<|im_start|>user\n{input} Let\'s think step by step and output the final answer within \\boxed{{}}<|im_end|>\n"
        "<|im_start|>assistant\n",
        "{output}",
        "\n\n",
    ),
    "qwen25-math-cot-grpo": (
        "<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{{}}.\nRespond in the following format:\n<reasoning>\n...\n</reasoning>\n<answer>\n...\n</answer><|im_end|>\n"
        "<|im_start|>user\n{input}<|im_end|>\n"
        "<|im_start|>assistant\n",
        "{output}",
        "\n\n",
    ),
    "llama3": (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 15 Jul 2025\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        "{input} Let\'s think step by step and output the final answer within \\boxed{{}}.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
        "{output}", 
        "\n\n"
    ),
    "qwen25-math-cot-ft": (
        '{input}\n\nPlease reason step by step with steps separated by "\n\n", and put your final answer within \\boxed{{}}.',
        "{output}",
        "\n\n",
    ),
    "qwen25-math-cot-PRIME": (
        '{input}\n\nPresent the answer in LaTex format: \\boxed{{}}',
        "{output}",
        "\n\n",
    ),
    "mathstral": (
        "{input}\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
        "{output}",
        "\n\n",
    ),
    "internlm-math-fs": ("Question:{input}\nAnswer:", "{output}", "\n"),
    "internlm-math-chat": (
        "<|im_start|>user\n{input}<|im_end|>\n" "<|im_start|>assistant\n",
        "{output}",
        "\n\n",
    ),
    "mistral": (
        "[INST] {input}[/INST]",
        "{output}",
        "\n\n",
    ),
    "numina": ("### Problem: {input}\n### Solution:", " {output}", "\n\n"),
}


# ----------------------------------------------------------------------
# construct_prompt：把一条样本组装成最终喂给模型的完整提示词。
# 流程：
#   1) 选示例：开启 adapt_few_shot 且是高考系列数据集时固定用 5 组，
#      否则用 args.num_shots 组（调用 load_prompt）；
#   2) 提示类型名归一化（platypus_fs -> cot、tool-integrated -> tora，
#      仅影响后面的特殊处理分支；取模板仍用原始 args.prompt_type）；
#   3) 从 PROMPT_TEMPLATES 取（题目模板, 答案模板, 分隔符）三元组；
#   4) 把每组示例按"题目模板+答案模板"渲染后用分隔符拼接成 demo_prompt；
#      qwen25-math-cot 特殊：直接把"题\n答"拼在一起（历史补丁 hotfix，
#      让所有示例装进同一轮对话，不再逐组套对话标记）；
#   5) 渲染当前题目得到 context；若示例为空（zero-shot），或开启
#      adapt_few_shot 且本题不是选择题（标准答案不是 A~E 字母），
#      则只用 context——即"自适应少样本"：选择题才给示例，防止示例
#      把模型带偏；
#   6) 否则拼接 demo_prompt + 分隔符 + context（qwen25-math-cot 再把
#      整体塞进题目模板，实现单轮多示例）；
#   7) platypus_fs 再包一层固定的"指令说明"外壳；tora 在前面追加一段
#      长指令（要求结合分步推理与 Python 代码解题、答案放 \boxed{}）。
# 输入：example 样本字典（需含 "question" 字段；adapt_few_shot 时还需
#   "gt_ans" 字段）、data_name 数据集名、args 命令行参数对象
#   （需有 prompt_type / num_shots / adapt_few_shot 属性）。
# 输出：完整提示词字符串（strip(" ") 去掉首尾空格——原作者标注"重要"，
#   因为首尾空格会影响部分模型的分词与续写行为）。
# ----------------------------------------------------------------------
def construct_prompt(example, data_name, args):
    if args.adapt_few_shot and data_name in [
        "gaokao2024_I",
        "gaokao2024_II",
        "gaokao_math_qa",
        "gaokao2024_mix",
        "cn_middle_school",
    ]:
        demos = load_prompt(data_name, args.prompt_type, 5)
    else:
        demos = load_prompt(data_name, args.prompt_type, args.num_shots)
    prompt_type = args.prompt_type
    if prompt_type == "platypus_fs":
        prompt_type = "cot"
    if prompt_type == "tool-integrated":
        prompt_type = "tora"

    # 取模板用的仍是"原始"的 args.prompt_type（上面的名称映射结果
    # prompt_type 只用于后面的 tora 特殊分支）。
    prompt_temp = PROMPT_TEMPLATES[args.prompt_type]

    splitter = prompt_temp[2]
    input_template, output_template, splitter = (
        prompt_temp[0],
        prompt_temp[1],
        prompt_temp[2],
    )
    if args.prompt_type == "qwen25-math-cot":
        # Hotfix to support putting all demos into a single turn
        demo_prompt = splitter.join([q + "\n" + a for q, a in demos])
    else:
        demo_prompt = splitter.join(
            [
                input_template.format(input=q) + output_template.format(output=a)
                for q, a in demos
            ]
        )
    # 渲染当前题目：把题面文本填进题目模板的 {input} 占位符。
    context = input_template.format(input=example["question"])
    # 什么时候"不给示例"：demo_prompt 为空（zero-shot 或没有示例可用），
    # 或者开启 adapt_few_shot 且本题不是选择题（标准答案不在 A~E 中）
    # ——自适应少样本策略：只有选择题才附示例，其余题型直接零样本，
    # 避免示例的解法风格把模型带偏。
    if len(demo_prompt) == 0 or (
        args.adapt_few_shot and example["gt_ans"] not in ["A", "B", "C", "D", "E"]
    ):
        full_prompt = context
    else:
        if args.prompt_type == "qwen25-math-cot":
            # Hotfix to supportting put all demos into a single turn
            full_prompt = demo_prompt + splitter + example["question"]
            full_prompt = input_template.format(input=full_prompt)
        else:
            full_prompt = demo_prompt + splitter + context

    if args.prompt_type == "platypus_fs":
        full_prompt_temp = (
            "Below is an instruction that describes a task. "
            "Write a response that appropriately completes the request.\n\n"
            "### Instruction:\n{instruction}\n\n### Response:\n"
        )
        full_prompt = full_prompt_temp.format(instruction=full_prompt)

    # ToRA（Tool-integrated Reasoning Assistant，工具集成推理）模式：
    # 在最前面追加一段长指令，要求模型"分步推理 + 编写 Python 函数解题"、
    # 用 Sympy 的 pi 与 Rational 保留精确值、最终答案用 \boxed{} 给出。
    # 注意：下面是三引号多行字符串（指令正文的一部分），
    # 字符串内部不能添加任何内容，否则会改变提示词本身。
    if prompt_type == "tora":
        full_prompt = (
            """Integrate step-by-step reasoning and Python code to solve math problems using the following guidelines:

- Analyze the question and write functions to solve the problem; the function should not take any arguments.
- Present the final result in LaTeX using a `\boxed{}` without any units.
- Utilize the `pi` symbol and `Rational`` from Sympy for $\pi$ and fractions, and simplify all fractions and square roots without converting them to decimal values.

Here are some examples you may refer to:

---

"""
            + full_prompt
        )

    return full_prompt.strip(" ")  # important!


# key_map：样本字段名 -> 展示名称的映射表（show_sample 美化打印用），
# 如 "gt" 显示成 "Ground Truth"（标准答案）、"pred" 显示成 "Prediction"
# （模型预测）、"gt_cot" 显示成 "Reference CoT"（参考思维链解题过程）。
key_map = {
    "gt": "Ground Truth",
    "pred": "Prediction",
    "gt_cot": "Reference CoT",
    "score": "Score",
}


# ----------------------------------------------------------------------
# show_sample：美化打印一条评测样本，便于人工检查结果。
# 打印内容依次为：基本信息字段（idx 序号 / type 题型 / level 难度 /
#   dataset 数据集，存在才打印，字段名首字母大写）；题面 question；
#   代码解题内容 code 与执行报告 report（若存在：print_all_preds=True
#   打印全部多次采样的代码与报告，否则只打印第一次的）；预测答案
#   pred[0]；以及 gt 标准答案 / score 得分 / unit 单位 / gt_cot 参考
#   解题过程（经 key_map 换成易读的展示名）。
# 输入：sample 样本字典、print_all_preds 是否打印所有预测。无返回值。
# ----------------------------------------------------------------------
def show_sample(sample, print_all_preds=False):
    print("==" * 20)
    for key in ["idx", "type", "level", "dataset"]:
        if key in sample:
            # capitalize
            print("{}: {}".format(key[0].upper() + key[1:], sample[key]))
    print("Question:", repr(sample["question"]))
    if "code" in sample:
        if print_all_preds:
            for code in sample["code"]:
                print("-" * 20)
                print("code:", code)
            print("Execution:", sample["report"])
        else:
            print("Solution:\n", sample["code"][0])
            print("Execution:", sample["report"][0])
    if "pred" in sample:
        print("Prediction:", repr(sample["pred"][0]))
    for key in ["gt", "score", "unit", "gt_cot"]:
        if key in sample:
            _key = key_map.get(key, key)
            print("{}: {}".format(_key, repr(sample[key])))
    print()
