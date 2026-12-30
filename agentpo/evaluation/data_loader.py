"""data_loader.py —— 评测基准数据集的"进货员"。

【一句话功能】给 math_eval.py 等评测脚本按名字加载数据集：
本地有 jsonl 缓存就直接读；没有就从 HuggingFace Hub 下载、
统一字段名（全部转小写）、编上序号 idx，再存成本地 jsonl 缓存。

【加载优先级】
  1) {data_dir}/{数据集名}/{split}.jsonl 存在 → 直接读（本项目 test.sh 评测的
     aime24/amc23/olympiadbench/minerva_math 就走这条路——它们不在下面的
     下载分支里，必须事先把 jsonl 文件放到 evaluation/data/ 下）；
  2) 否则按数据集名走 HuggingFace load_dataset 下载分支
     （math/gsm8k/svamp/asdiv/mawps/mmlu_stem/carp_en），下载后写缓存。

【名词解释】
- jsonl：每行一个 JSON 对象的数据文件格式（一行 = 一道题）。
- split：数据集切分名（train/test/validation）。
- idx：每道题的唯一序号，评测的断点续评、结果排序都靠它。
"""
import os
import json
import random
# datasets：HuggingFace 数据集库（下载/过滤/拼接/转换）
import datasets
from datasets import load_dataset, Dataset, concatenate_datasets
# 本地工具：load_jsonl 读 jsonl 文件；lower_keys 把字典的键统一转成小写
from utils import load_jsonl, lower_keys


def load_data(data_name, split, data_dir="./data",is_org_data=True):
    """按名字加载一个评测数据集，返回题目字典的列表。

    参数:
        data_name: 数据集名，如 "math500"、"aime24"、"gsm8k"
        split: 用哪个切分，如 "test"
        data_dir: 数据根目录（每个数据集一个子目录）
        is_org_data: True=读原始数据文件 {split}.jsonl；
            False=读一份"已用 qwen25-math-cot-extra 模板、温度0 跑过"的
            旧评测输出文件（复用别人预测结果时用）
    返回:
        list[dict]：每个 dict 是一道题（含 idx、question、answer 等字段，
        具体字段随数据集而异，由 parser.py 按数据集名分别解析）
    """
    # ---- 第一步：确定要读的文件路径 ----
    if is_org_data:
        data_file = f"{data_dir}/{data_name}/{split}.jsonl"
    else:
        data_file = f"{data_dir}/{data_name}/test_qwen25-math-cot-extra_-1_seed0_t0.0_s0_e-1.jsonl"
    print(data_file)
    
    # ---- 第二步：本地有缓存就直接读；没有就按名字下载 ----
    if os.path.exists(data_file):
        examples = list(load_jsonl(data_file))
    else:
        # MATH 系列（竞赛数学题库；math500/math8k 是它的子集，
        # 这里都从 HuggingFace 的 competition_math 数据集拉取）
        if data_name == "math" or data_name == "math500" or data_name == "math8k":
            dataset = load_dataset(
                "competition_math",
                split=split,
                name="main",
                cache_dir=f"{data_dir}/temp",
            )
        # GSM8K：小学数学应用题（最经典的入门级基准）
        elif data_name == "gsm8k":
            dataset = load_dataset(data_name, split=split)
        # SVAMP：小学数学应用题变体
        elif data_name == "svamp":
            # evaluate on training set + test set
            # 该基准惯例是训练集+测试集合在一起评（数据量本来就小）
            dataset = load_dataset("ChilleD/SVAMP", split="train")
            dataset = concatenate_datasets(
                [dataset, load_dataset("ChilleD/SVAMP", split="test")]
            )
        # ASDiv：学术机构出的应用题集
        elif data_name == "asdiv":
            dataset = load_dataset("EleutherAI/asdiv", split="validation")
            dataset = dataset.filter(
                lambda x: ";" not in x["answer"]
            )  # remove multi-answer examples
            # ↑ 过滤掉"一题多答案"（答案里带分号）的样本，判分口径更干净
        # MAWPS：四个子题库拼成的应用题集合
        elif data_name == "mawps":
            examples = []
            # four sub-tasks
            for data_name in ["singleeq", "singleop", "addsub", "multiarith"]:
                sub_examples = list(load_jsonl(f"{data_dir}/mawps/{data_name}.jsonl"))
                for example in sub_examples:
                    # 给每条样本打上"来自哪个子题库"的标记
                    example["type"] = data_name
                examples.extend(sub_examples)
            dataset = Dataset.from_list(examples)
        # MMLU-STEM：综合知识考试 MMLU 里的理工科子集（选择题）
        elif data_name == "mmlu_stem":
            dataset = load_dataset("hails/mmlu_no_train", "all", split="test")
            # only keep stem subjects
            # 只保留下面列出的 18 个理工科目（数学/物理/化学/计算机等）
            stem_subjects = [
                "abstract_algebra",
                "astronomy",
                "college_biology",
                "college_chemistry",
                "college_computer_science",
                "college_mathematics",
                "college_physics",
                "computer_security",
                "conceptual_physics",
                "electrical_engineering",
                "elementary_mathematics",
                "high_school_biology",
                "high_school_chemistry",
                "high_school_computer_science",
                "high_school_mathematics",
                "high_school_physics",
                "high_school_statistics",
                "machine_learning",
            ]
            # 把列名 subject 统一改名成 type（各数据集字段名对齐）
            dataset = dataset.rename_column("subject", "type")
            dataset = dataset.filter(lambda x: x["type"] in stem_subjects)
        # CARP-EN：中文数学题翻译成英文的数据集（本地 jsonl）
        elif data_name == "carp_en":
            dataset = load_jsonl(f"{data_dir}/carp_en/test.jsonl")
        else:
            # 其他名字（如 aime24/amc23/olympiadbench/minerva_math）不在
            # 下载分支里——它们必须提前放好本地 jsonl 缓存，否则走到这里报错
            raise NotImplementedError(data_name)

        # ---- 第三步：统一格式并写入本地缓存 ----
        examples = list(dataset)
        # 所有字段名转小写（不同数据集大小写混乱，如 "Question"/"question"，
        # 统一后 parser.py 才能用同一套键名取数据）
        examples = [lower_keys(example) for example in examples]
        dataset = Dataset.from_list(examples)
        # 存成 jsonl 缓存，下次运行直接走"本地已有"分支
        os.makedirs(f"{data_dir}/{data_name}", exist_ok=True)
        dataset.to_json(data_file)

    # add 'idx' in the first column
    # 第四步：确保每道题有唯一序号 idx（没有就按顺序编号 0,1,2,...）。
    # idx 是断点续评（跳过已评样本）和结果排序的关键。
    if "idx" not in examples[0]:
        examples = [{"idx": i, **example} for i, example in enumerate(examples)]

    # dedepulicate & sort
    # 按 idx 排序（原注释写的"去重&排序"，实际代码只做了排序）
    examples = sorted(examples, key=lambda x: x["idx"])
    return examples
