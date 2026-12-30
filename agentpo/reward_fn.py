# 判断答案是否等价

# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ============================================================================
# reward_fn.py —— "判卷老师"：判断执行者大模型的解答对不对
# ============================================================================
# 【这个文件在整个项目里的位置】
# train.sh 里配置 custom_reward_function.path=.../reward_fn.py，
# main_dapo.py 的 get_custom_reward_fn() 会动态加载本文件的 compute_score
# 函数，交给 AgentPORewardManager 使用。每一步训练时：
#   执行者大模型的解答文本 + 数据集标准答案 → compute_score() → 1.0(对)/0.0(错)
# 这个分数就是强化学习的奖励来源。
#
# 【为什么判分这么麻烦？】
# 数学答案的写法千变万化：\frac{1}{2}、0.5、\dfrac12 其实是同一个数；
# (3, \frac{\pi}{2}) 和 \left(3, \frac{\pi}{2}\right) 也是同一个点。
# 直接比较字符串会把大量正确答案误判为错。所以本文件做两层处理：
#   1) 文本层面：从解答里找到 \boxed{...}（LaTeX 的"把答案框起来"记号，
#      模型被提示词要求把最终答案写在框里），再做各种规范化
#      （normalize_final_answer：去单位词、去空格、统一分数写法等）；
#   2) 数学层面：用 math_verify 库（HuggingFace 出品的数学答案校验工具，
#      内部靠 SymPy 符号计算）判断两个表达式是否数学等价。
#
# 【名词解释】
# - LaTeX：学术界常用的排版标记语言，数学模型习惯用它输出公式。
# - \boxed{答案}：LaTeX 里给内容加方框的命令，这里是"最终答案"的约定记号。
# - 正则表达式(regex)：一种文本匹配模式语言，用来"按花样找字符串"。
# ============================================================================

import re
# regex 是 re 的增强版第三方库，支持递归匹配等高级语法（下面的花括号配对要用）
import regex
from typing import Optional
# is_equiv：verl 自带的字符串级数学答案等价判断（本文件实际主要用 math_verify）
from verl.utils.reward_score.math import is_equiv
# math_verify：HuggingFace 开源的"数学答案校验"库——
# 把 LaTeX/表达式解析成 SymPy 符号对象后做等价判断，能处理 \frac、\pi、
# 区间、矩阵等各种写法。TimeoutException 是它解析超时时抛的异常。
from math_verify.errors import TimeoutException
from math_verify.metric import math_metric
from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig


# ---------------------------------- #
#                math
# ---------------------------------- #

def last_boxed_only_string(string: str) -> Optional[str]:
    """Extract the last LaTeX boxed expression from a string.

    Args:
        string: Input string containing LaTeX code

    Returns:
        The last boxed expression or None if not found

    中文说明：从解答文本里找出【最后一个】完整的 "\\\\boxed{...}" 片段。
    为什么取最后一个？模型可能在推理中途也写过 \\\\boxed，
    按约定最终答案在最后面。
    难点：\\\\boxed{ 里面还可能嵌套花括号（比如 \\\\boxed{\\\\frac{1}{2}}），
    不能用简单的正则找右花括号，得用下面的"括号配对计数"法：
    从左往右扫描，遇 { 计数+1、遇 } 计数-1，计数归零处才是真正的结尾。
    """
    # rfind：从右往左找第一次出现的位置（= 找最后一个 \boxed{）
    # 代码里的 "\\boxed{" 在 Python 字符串中表示 \boxed{（\\ 是反斜杠转义）
    idx = string.rfind("\\boxed{")
    if idx < 0:
        # 整段解答里根本没有 \boxed → 模型没按格式给答案，返回 None
        return None

    # 扫描游标，从 \boxed{ 的起点出发
    i = idx
    # 记录配对成功的右花括号位置
    right_brace_idx = None
    # 当前"尚未闭合"的花括号层数
    num_left_braces_open = 0

    # 括号配对计数扫描：进入一个 { 层数+1，遇到 } 层数-1；
    # 层数减到 0 说明找到了与第一个 { 配对的 }，即答案框的结尾
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    # 截取完整的 "\boxed{...}"（含首尾）；括号没配对成功则返回 None
    return string[idx : right_brace_idx + 1] if right_brace_idx is not None else None


def remove_boxed(s: str) -> str:
    """Remove the LaTeX boxed command from a string.

    Args:
        s: String with format "\\boxed{content}"

    Returns:
        The content inside the boxed command

    中文说明：脱掉"答案框"外壳——输入 "\\boxed{42}"，返回 "42"。
    就是把开头的 \\boxed{ 和结尾的 } 去掉，只留框里的内容。
    """
    left = "\\boxed{"
    # 两个断言确认输入确实是 \boxed{...} 的格式，否则说明调用方传错了
    assert s[: len(left)] == left, f"box error: {s}"
    assert s[-1] == "}", f"box error: {s}"
    # 切片：掐头（len(left) 个字符）去尾（最后 1 个字符）
    return s[len(left) : -1]



# Constants for normalization
# ---- 规范化常量表 1：文本替换规则（左边 → 右边）----
# 目的：把答案里各种"噪声写法"统一成便于比较的标准形式。
# 例如：英文冠词 "an "/"a " 删掉；句号+美元符号 ".$"→"$"；
# "mbox" 是 "text" 的笔误写法，统一成 text；所有空格删掉……
# 注意：下面 normalize_final_answer 会按从上到下的顺序依次做纯文本替换。
SUBSTITUTIONS = [
    ("an ", ""),
    ("a ", ""),
    (".$", "$"),
    ("\\$", ""),
    (r"\ ", ""),
    (" ", ""),
    ("mbox", "text"),
    (",\\text{and}", ","),
    ("\\text{and}", ","),
    ("\\text{m}", "\\text{}"),
]

# ---- 规范化常量表 2：需要整个删掉的词 ----
# 大多是"单位词/量词"（美元、英寸、小时、公里、分、度、厘米、磅……）：
# 答案 "5 dollars" 和 "5" 在数学上是同一个答案，比较前先把单位词删掉。
# 还有一些 LaTeX 排版残留（\ldots、\text{}、\; 等）也一并清理。
REMOVED_EXPRESSIONS = [
    "square",
    "ways",
    "integers",
    "dollars",
    "mph",
    "inches",
    "hours",
    "km",
    "units",
    "\\ldots",
    "sue",
    "points",
    "feet",
    "minutes",
    "digits",
    "cents",
    "degrees",
    "cm",
    "gm",
    "pounds",
    "meters",
    "meals",
    "edges",
    "students",
    "childrentickets",
    "multiples",
    "\\text{s}",
    "\\text{.}",
    "\\text{\ns}",
    "\\text{}^2",
    "\\text{}^3",
    "\\text{\n}",
    "\\text{}",
    r"\mathrm{th}",
    r"^\circ",
    r"^{\circ}",
    r"\;",
    r",\!",
    "{,}",
    '"',
    "\\dots",
]


def normalize_final_answer(final_answer: str) -> str:
    """Normalize a final answer to a quantitative reasoning question.

    Args:
        final_answer: The answer string to normalize

    Returns:
        Normalized answer string

    中文说明：把最终答案"洗"成统一格式，让字符串比较尽量公平。
    清洗流水线（对照下方分段注释）：
      取等号右边 → 按两张常量表做替换/删词 → 剥掉 LaTeX 外壳
      → 补全 frac/sqrt 简写 → 去掉千分位逗号 → 去首尾空格。
    例如 "x = \\text{5 dollars}" 会被洗成 "5"。
    """
    # 若答案形如 "x=5"，只保留等号后面的 "5"（split 后取最后一段）
    final_answer = final_answer.split("=")[-1]

    # Apply substitutions and removals
    # 依次套用两张规范化常量表：先做"替换"，再做"删词"
    for before, after in SUBSTITUTIONS:
        final_answer = final_answer.replace(before, after)
    for expr in REMOVED_EXPRESSIONS:
        final_answer = final_answer.replace(expr, "")

    # Extract and normalize LaTeX math
    # 下面几行 re.sub 是正则替换，作用是"剥壳"：
    # 第1行：如果整串里有 $...$（LaTeX 数学环境定界符），只保留两个 $ 之间的内容
    final_answer = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", final_answer)
    # 第2~5行：把 \text{xx}、\textbf{xx}、\overline{xx}、\boxed{xx} 的壳去掉，
    # 只留壳里的 xx（\\2 表示正则里的第 2 个捕获组）
    final_answer = re.sub(r"(\\text\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", final_answer)

    # Normalize shorthand TeX:
    #  \fracab -> \frac{a}{b}
    #  \frac{abc}{bef} -> \frac{abc}{bef}
    #  \fracabc -> \frac{a}{b}c
    #  \sqrta -> \sqrt{a}
    #  \sqrtab -> sqrt{a}b
    # 处理 LaTeX 简写：有人写 frac12 表示二分之一，这里补上花括号变成 frac{1}{2}；
    # sqrt2 同理补成 sqrt{2}。（花括号是 LaTeX 的分组符号）
    final_answer = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", final_answer)
    final_answer = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", final_answer)
    # 到这里 $ 符号已无用，全部删掉
    final_answer = final_answer.replace("$", "")

    # Normalize numbers
    # 千分位处理："1,234" 这种纯数字（去掉逗号后全是数字）→ "1234"
    if final_answer.replace(",", "").isdigit():
        final_answer = final_answer.replace(",", "")

    return final_answer.strip()


def is_equal(model_output: str, ground_truth: str, timeout_score: float = 0) -> bool:
    """用 math_verify 库做【数学层面】的等价判断（不是字符串比较！）。

    这是判分的"主力武器"：它能把 "\\frac{1}{2}"、"0.5" 这类不同写法
    解析成 SymPy 符号表达式后判断是否数学相等。

    参数:
        model_output: 模型解答文本（可以很长，math_verify 会自己从中抽取答案）
        ground_truth: 标准答案（纯答案文本，不带框）
        timeout_score: 解析超时时给多少分（默认 0 分，宁可漏判不误判）
    返回:
        1.0 表示等价（对），0.0 表示不等价或解析失败。
        【注意-原样保留】类型注解写的是 bool，实际返回的是 float 分数。
    """
    # math_metric(...) 创建一个"校验函数"：
    # - gold_extraction_target：告诉它"标准答案"按 LaTeX 格式解析
    # - pred_extraction_target：告诉它"模型输出"先按普通表达式、
    #   再按 LaTeX 两种方式尝试抽取答案
    verify_func = math_metric(
        gold_extraction_target=(LatexExtractionConfig(),),
        pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig()),
    )
    ret_score = 0.0

    # Wrap the ground truth in \boxed{} format for verification
    # math_verify 习惯从 \boxed{...} 里找标准答案，所以先手动给它套个框
    ground_truth_boxed = "\\boxed{" + ground_truth + "}"
    try:
        # 校验！返回 (分数, 抽取详情)；分数 1.0=等价，0.0=不等价
        ret_score, _ = verify_func([ground_truth_boxed], [model_output])
    except Exception:
        # 解析出错（LaTeX 写坏了等）→ 保持 0 分，判错
        # 【注意-原样保留】这个 except Exception 会拦截所有异常，
        # 所以下面的 except TimeoutException 分支实际永远轮不到执行。
        pass
    except TimeoutException:
        ret_score = timeout_score
    return ret_score


# ----------------------------------------------------------------------------
# is_correct_minerva：按 "Minerva 标准" 判断解答是否正确。
# （Minerva 是 Google 的数学推理模型项目，它的评测判分方法是业界常用基准，
#   math-evaluation-harness 等开源评测框架都沿用这套逻辑）
# 判断策略是"双保险"：
#   首选：数学等价判断（is_equal，靠 SymPy 符号计算，能识别不同写法）；
#   兜底：如果 math_verify 抛异常，退回"规范化后的字符串完全相等"判断。
# 返回 (是否正确, 规范化后的预测答案)——后者用于日志记录，方便人工排查。
# ----------------------------------------------------------------------------
def is_correct_minerva(solution_str: str, gt: str, gt_need_extract: bool = False, answer_pattern: str = r"(?i)Answer\s*:\s*([^\n]+)") -> tuple[bool, str]:
    """Check if the solution is correct according to Minerva criteria.

    Args:
        solution_str: The solution string to check
        gt: The ground truth answer
        gt_need_extract: Whether the ground truth needs extraction
        answer_pattern: Regex pattern to extract the answer

    Returns:
        Tuple of (is_correct, normalized_prediction)
    """
    # Extract answer from solution
    # 下面这个正则是【递归正则】（需要 regex 增强库，标准 re 不支持）：
    #   r'''\\boxed{((?>[^{}]+|\{(?1)\})*)}'''
    # 大白话解释：匹配 \boxed{ ... }，其中 (?1) 表示"递归套用第 1 个
    # 捕获组自己"，因此能正确处理任意层嵌套花括号，比如
    # \boxed{\frac{1}{2}} 里层还有 {1}{2}。(?>...) 是"原子组"，
    # 匹配失败时不回溯，防止正则在长文本上爆炸卡死。
    pattern = r'''\\boxed{((?>[^{}]+|\{(?1)\})*)}'''
    # VERBOSE 允许正则里写空白/注释；DOTALL 让 . 能匹配换行
    match = regex.findall(pattern, solution_str, flags=regex.VERBOSE | regex.DOTALL)
    if match:
        # 找到了 \boxed → 取【最后一个】作为最终答案
        pred = match[-1].strip()
    else:
        # 没找到 \boxed → 退而求其次，找 "Answer: xxx" 格式
        # （answer_pattern 默认值 (?i)Answer\s*:\s*([^\n]+)：
        #   (?i)=忽略大小写，\s*=\s 任意空白，([^\n]+)=捕获到行尾）
        match = re.findall(answer_pattern, solution_str)
        # 还没有就标记为无效答案 "[INVALID]"（规范化后必然≠标准答案 → 判错）
        pred = match[-1] if match else "[INVALID]"
        
    # 对抽取出的答案做规范化清洗（见 normalize_final_answer）
    pred = normalize_final_answer(pred)

    # Process ground truth
    # 首选路线：把【整段解答】和标准答案交给 math_verify 做数学等价判断
    try:
        is_correct=is_equal(solution_str,gt)
    except:
        # 兜底路线：math_verify 出任何异常时（裸 except 捕获一切，原样保留），
        # 改用"纯文本比较"：双方都规范化后看字符串是否一模一样
        if gt_need_extract:
            # 标准答案自己也裹在 \boxed 里时，先脱框再规范化
            gt = normalize_final_answer(remove_boxed(last_boxed_only_string(gt)))
        else:
            gt = normalize_final_answer(gt)
        is_correct=pred == gt
        
    return is_correct, pred


# ----------------------------------------------------------------------------
# is_correct_strict_box：【严格模式】判分——只认解答结尾的 \boxed 答案框，
# 并且要求框里的内容和标准答案【逐字符完全一致】（不做数学等价判断）。
# 返回 (1 或 -1, 抽取出的答案)。比 minerva 方式更苛刻，用于特定实验对比。
# ----------------------------------------------------------------------------
def is_correct_strict_box(pred: str, gt: str, pause_tokens_index: Optional[list[int]] = None) -> tuple[int, Optional[str]]:
    """Check if the prediction is correct using strict boxed answer criteria.

    Args:
        pred: The prediction string
        gt: The ground truth answer
        pause_tokens_index: Indices of pause tokens

    Returns:
        Tuple of (score, extracted_prediction)
    """
    # Extract the relevant part of the prediction
    # 只看解答的"结尾部分"（答案按约定写在最后）：
    if pause_tokens_index is not None:
        # pause token（暂停符）实验变体：从最后一个暂停符往前推 100 字符开始看。
        # 暂停符是某些"让模型停下来再想想"研究里插入的特殊 token。
        assert len(pause_tokens_index) == 4
        pred = pred[pause_tokens_index[-1] - 100 :]
    else:
        # 常规情况：只取解答的最后 100 个字符
        pred = pred[-100:]

    # Extract and check the boxed answer
    # 从结尾片段里抽出 \boxed{...} 并脱框；找不到框就是 None（必判错）
    boxed_pred = last_boxed_only_string(pred)
    extracted_pred = remove_boxed(boxed_pred) if boxed_pred is not None else None

    # 严格字符串相等 → 1 分；否则 -1 分
    return 1 if (extracted_pred == gt) else -1, extracted_pred


# ----------------------------------------------------------------------------
# verify：判分"总调度"——按开关选择严格模式或 Minerva 模式。
# 返回 (是否正确 True/False, 抽取出的预测答案)。
# ----------------------------------------------------------------------------
def verify(solution_str: str, answer: str, strict_box_verify: bool = False, pause_tokens_index: Optional[list[int]] = None) -> bool:
    """Verify if the solution is correct.

    Args:
        solution_str: The solution string to verify
        answer: The ground truth answer
        strict_box_verify: Whether to use strict box verification
        pause_tokens_index: Indices of pause tokens

    Returns:
        True if the solution is correct, False otherwise
    """
    if strict_box_verify:
        # 严格模式：把 1/-1 换算成 True/False
        correct, pred = is_correct_strict_box(solution_str, answer, pause_tokens_index)
        return correct == 1, pred

    # 默认模式：Minerva 判分（数学等价优先，字符串比较兜底）
    correct, pred = is_correct_minerva(solution_str, answer)
    return correct, pred

# ----------------------------------------------------------------------------
# compute_score：本文件对外的【唯一入口】！
# main_dapo.py 动态加载的就是这个函数，AgentPORewardManager 每条样本调一次：
#   输入执行者的解答文本 + 标准答案 → 输出 {"score": 1.0/0.0, "acc": ..., "pred": ...}
# "score" 就是强化学习的奖励：执行者做对 → 协作者这一步得 1 分，否则 0 分。
# ----------------------------------------------------------------------------
def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    strict_box_verify: bool = False,
    pause_tokens_index: Optional[list[int]] = None,
    extra_info=None
) -> dict:
    """Compute the reward score for a solution.

    Args:
        solution_str: The solution string
        ground_truth: The ground truth answer
        strict_box_verify: Whether to use strict box verification
        pause_tokens_index: Indices of pause tokens

    Returns:
        Reward score (1.0 for correct, -1.0 for incorrect)
    """
    # 【注意-原样保留】上方英文 docstring 说错误得 -1.0，
    # 但下面实际代码是错误得 0.0（reward = 1.0 if correct else 0.0）。
    # 以代码为准：本项目奖励是 0/1 二值。（data_source、extra_info、
    # strict_box_verify 等参数在本实现里未使用，保留是为了兼容调用方接口。）
    # Limit solution length for efficiency

    
    # 只取解答最后 300 个字符来判分——答案在结尾，截短能大幅提速
    # （右边原作者注释：MATH-500 数据集里最长的答案也只有 159 字符）
    solution_str = solution_str[-300:]  # The longest answer in MATH-500 has 159 characters

    # Verify the solution
    # 调用 verify 判分（默认 Minerva 模式：抽 \boxed → 数学等价判断）
    correct, pred = verify(solution_str, ground_truth, strict_box_verify, pause_tokens_index)

    # 对 → 奖励 1.0；错 → 奖励 0.0
    reward = 1.0 if correct else 0.0
    # acc：准确率统计用的布尔值（奖励管理器会收集进 TensorBoard 曲线）
    acc = correct

    # 返回字典而不是单个数字，这样奖励管理器还能拿到 acc/pred 做日志统计
    return {
        "score": reward,
        "acc": acc,
        "pred": pred,
    }

# 自测入口：直接 `python reward_fn.py` 运行时，用一个样例演示判分流程——
# 解答里写的是 \boxed{(3.0, \frac{\pi}{2})}（极坐标点），
# 标准答案是 \left( 3, \frac{\pi}{2} \right)，写法不同但数学等价，应判 True。
if __name__ == "__main__":
    solution_str="Thus, the final answer is: \\boxed{(3.0, \\frac{\pi}{2})}"
    ground_truth= "\left( 3, \\frac{\pi}{2} \\right)"
    correct, pred = verify(solution_str, ground_truth, strict_box_verify=False, pause_tokens_index=None)
    print(correct,pred)
  