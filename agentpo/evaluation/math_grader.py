# Copyright 2025 Garena Online Private Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Provides a math answer grading function with high recall.
Based on HF math_verify, verl, open reasoner zero, etc.
"""

import re
import signal
from itertools import islice, zip_longest
from math import isclose
from typing import Optional
import regex
import sympy
from latex2sympy2_extended import latex2sympy
from math_verify.metric import math_metric
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse,verify
                         
from pylatexenc import latex2text
from sympy import N, simplify
from sympy.parsing import sympy_parser
from sympy.parsing.latex import parse_latex
from sympy.parsing.sympy_parser import parse_expr


# ======================================================================
# 本文件总览（中文导读）
# ----------------------------------------------------------------------
# 这是 AgentPO 数学评测流水线的"判分核心"：判断模型给出的答案
# （prediction / model_answer）与标准答案（ground truth / gt_answer）
# 在数学意义上是否相等，并为强化学习训练提供奖励函数。
#
# 先解释几个贯穿全文件的术语：
# - LaTeX：一种排版数学公式的标记语言，例如 \frac{1}{2} 表示二分之一、
#   \sqrt{3} 表示根号 3。模型和标准答案常用 LaTeX 书写，判分前要先"看懂"它。
# - \boxed{...}：LaTeX 中把内容装进方框的命令。业界约定：模型应把最终
#   答案写在 \boxed{} 内，评测程序优先从这里抽取答案。
# - SymPy：Python 的符号计算库（symbolic mathematics），能把 "x+1" 这样的
#   字符串变成可做代数化简、求值的表达式对象，从而判断 \frac{1}{2} 与 0.5
#   相等、x/y+y/x 与 2 相等。
# - parse_latex / latex2sympy：把 LaTeX 字符串转换成 SymPy 表达式的解析器。
# - math_verify：HuggingFace 开源的"抽取+验证"数学答案工具库，
#   本文件用它做兜底（最后一道防线）的等价判断。
# - 正则表达式（regex）：一种描述文本模式的迷你语言，用于在字符串中
#   查找、匹配、替换符合某种模式的片段。
# - 归一化（normalize）：把同一数学含义的不同写法清洗成统一形态，
#   例如去掉单位、空格、\left\right 等装饰，便于直接比较。
#
# 判分的总体思路（层层递进，命中任何一层即算"相等"）：
#   1) 字符串归一化后直接比较（最快，见 _strip_string / _normalize）；
#   2) 转成数值比较，允许 1e-4 相对误差（见 numeric_equal）；
#   3) 转成 SymPy 符号表达式做代数化简比较（见 symbolic_equal）；
#   4) 用 math_verify 库做更全面的解析比较（最慢的兜底，见 is_latex_equal）。
#
# 文件末尾是一组"奖励函数"（reward function，强化学习术语：给模型输出
# 打分的函数），如 boxed_reward_fn：先抽取 \boxed{} 里的答案再判分，
# 返回 (格式信息字典, 奖励分数)。
# ======================================================================
# ----------------------------------------------------------------------
# mathd_normalize_answer：MATH 数据集（作者 Dan Hendrycks）官方风格的答案归一化。
# 做什么：先去掉答案外层包裹的 \text{...}（LaTeX 文本模式命令），
#   再调用 _strip_string 做一整套标准化清洗（去单位、统一分数写法等），
#   让"写法不同但含义相同"的答案在字符串层面就能对上。
# 输入：answer —— 可能为 None 的答案字符串。
# 输出：归一化后的字符串；输入为 None 时返回 None；清洗过程抛异常时原样返回。
# 为什么：这是判分的第一道快速通道——字符串完全相等就不用做昂贵的符号计算。
# ----------------------------------------------------------------------
# Dan Hendrycks' code
def mathd_normalize_answer(answer: Optional[str]) -> Optional[str]:
    if answer is None:
        return None
    answer = answer.strip()
    try:
        # Remove enclosing `\text{}`.
        # 下面这个正则的含义（^\\text\{(?P<text>.+?)\}$）：
        #   ^...$         —— 要求匹配整个字符串（从开头到结尾）；
        #   \\text\{      —— 字面上的 "\text{"（Python 源码里 \\ 表示一个反斜杠）；
        #   (?P<text>.+?) —— 非贪婪地捕获中间任意内容，捕获组命名为 text；
        #   \}            —— 字面上的右花括号 "}"。
        # 即：若整个答案恰好被 \text{...} 包住，就取出里面的内容。
        m = re.search("^\\\\text\{(?P<text>.+?)\}$", answer)
        if m is not None:
            answer = m.group("text").strip()
        return _strip_string(answer)
    except:
        return answer


# ----------------------------------------------------------------------
# unit_texts：一份"单位/噪声词"清单（主要来自 MathQA 数据集的经验总结）。
# 为什么需要它：模型输出答案时经常带上单位或量词，如 "5 miles"、"3 degrees"，
# 而标准答案往往只有数字 "5"。判分前需要把这些词删掉，只留数学内容。
# 注意：清单里还混有 "a ."、"b ." 这类选择题选项标号以及 "monkey"、"apple"
# 等应用题常见名词，用于更激进的答案清洗。
# ----------------------------------------------------------------------
# units mainly from MathQA
unit_texts = [
    "east",
    "degree",
    "mph",
    "kmph",
    "ft",
    "m sqaure",
    " m east",
    "sq m",
    "deg",
    "mile",
    "q .",
    "monkey",
    "prime",
    "ratio",
    "profit of rs",
    "rd",
    "o",
    "gm",
    "p . m",
    "lb",
    "tile",
    "per",
    "dm",
    "lt",
    "gain",
    "ab",
    "way",
    "west",
    "a .",
    "b .",
    "c .",
    "d .",
    "e .",
    "f .",
    "g .",
    "h .",
    "t",
    "a",
    "h",
    "no change",
    "men",
    "soldier",
    "pie",
    "bc",
    "excess",
    "st",
    "inches",
    "noon",
    "percent",
    "by",
    "gal",
    "kmh",
    "c",
    "acre",
    "rise",
    "a . m",
    "th",
    "π r 2",
    "sq",
    "mark",
    "l",
    "toy",
    "coin",
    "sq . m",
    "gallon",
    "° f",
    "profit",
    "minw",
    "yr",
    "women",
    "feet",
    "am",
    "pm",
    "hr",
    "cu cm",
    "square",
    "v â € ™",
    "are",
    "rupee",
    "rounds",
    "cubic",
    "cc",
    "mtr",
    "s",
    "ohm",
    "number",
    "kmph",
    "day",
    "hour",
    "minute",
    "min",
    "second",
    "man",
    "woman",
    "sec",
    "cube",
    "mt",
    "sq inch",
    "mp",
    "∏ cm ³",
    "hectare",
    "more",
    "sec",
    "unit",
    "cu . m",
    "cm 2",
    "rs .",
    "rs",
    "kg",
    "g",
    "month",
    "km",
    "m",
    "cm",
    "mm",
    "apple",
    "liter",
    "loss",
    "yard",
    "pure",
    "year",
    "increase",
    "decrease",
    "d",
    "less",
    "Surface",
    "litre",
    "pi sq m",
    "s .",
    "metre",
    "meter",
    "inch",
]

# 给清单里每个词再生成一个复数形式（如 "mile" -> "miles"）追加进清单，
# 这样单数和复数写法都能被后面的清洗步骤删掉。
unit_texts.extend([t + "s" for t in unit_texts])


# ----------------------------------------------------------------------
# _strip_string：MATH 官方评测脚本中的字符串清洗函数（归一化主力）。
# 做什么：按固定顺序对答案字符串做几十种小清洗，例如：
#   去换行/空格、把 \\ 换成 \、矩阵环境统一成 pmatrix、\tfrac/\dfrac 统一成
#   \frac、删掉 \left \right、删单位和百分号、补全 \frac12 -> \frac{1}{2}、
#   把 0.5 改写成 \frac{1}{2} 等。
# 输入：待清洗的答案字符串。输出：清洗后的字符串。
# 为什么：两个数学上相同的答案可能有几十种 LaTeX 写法，先"梳洗打扮"成统一
#   形态，才能用简单的字符串相等来判分（这是最快的一层判断）。
# ----------------------------------------------------------------------
def _strip_string(string):
    # 内部函数 _fix_fracs：补全 LaTeX 分数的花括号。
    # 模型可能写 "\frac12"（省略花括号），这里把它规范成 "\frac{1}{2}"，
    # 以便与标准答案写法一致。实现思路：按 "\frac" 切分字符串，逐段检查
    # 后面两个字符是不是 "{"，不是就手动补上花括号；段太短（异常写法）
    # 则放弃修复、原样返回。
    def _fix_fracs(string):
        substrs = string.split("\\frac")
        new_str = substrs[0]
        if len(substrs) > 1:
            substrs = substrs[1:]
            for substr in substrs:
                new_str += "\\frac"
                if substr[0] == "{":
                    new_str += substr
                else:
                    try:
                        assert len(substr) >= 2
                    except:
                        return string
                    a = substr[0]
                    b = substr[1]
                    if b != "{":
                        if len(substr) > 2:
                            post_substr = substr[2:]
                            new_str += "{" + a + "}{" + b + "}" + post_substr
                        else:
                            new_str += "{" + a + "}{" + b + "}"
                    else:
                        if len(substr) > 2:
                            post_substr = substr[2:]
                            new_str += "{" + a + "}" + b + post_substr
                        else:
                            new_str += "{" + a + "}" + b
        string = new_str
        return string

    # 内部函数 _fix_a_slash_b：把 "a/b" 形式的分数改写成 "\frac{a}{b}"。
    # 仅当字符串恰好含一个 "/" 且两边都能转成整数时才改写，否则原样返回
    # （避免误伤 x/y 这类代数式）。assert 校验改写前后数值一致，防止误改。
    def _fix_a_slash_b(string):
        if len(string.split("/")) != 2:
            return string
        a = string.split("/")[0]
        b = string.split("/")[1]
        try:
            a = int(a)
            b = int(b)
            assert string == "{}/{}".format(a, b)
            new_string = "\\frac{" + str(a) + "}{" + str(b) + "}"
            return new_string
        except:
            return string

    # 内部函数 _remove_right_units：删掉答案右侧的单位。
    # 经验规律（原作者注释）：在 MATH 验证集中 "\text{ "（text 后带空格）
    # 几乎只用于书写单位，如 "5\text{ miles}"，因此按它切开、只留左半部分。
    def _remove_right_units(string):
        # "\\text{ " only ever occurs (at least in the val set) when describing units
        if "\\text{ " in string:
            splits = string.split("\\text{ ")
            assert len(splits) == 2
            return splits[0]
        else:
            return string

    # 内部函数 _fix_sqrt：把 "\sqrt3" 这类省略花括号的根号补全成 "\sqrt{3}"，
    # 与标准答案写法对齐。按 "\sqrt" 切分后检查每段首字符是否为 "{"，
    # 不是则把首字符包进花括号。
    def _fix_sqrt(string):
        if "\\sqrt" not in string:
            return string
        splits = string.split("\\sqrt")
        new_string = splits[0]
        for split in splits[1:]:
            if split[0] != "{":
                a = split[0]
                new_substr = "\\sqrt{" + a + "}" + split[1:]
            else:
                new_substr = "\\sqrt" + split
            new_string += new_substr
        return new_string

    # ===== 从这里开始是清洗主流程（按顺序执行，每步都直接改写 string）=====
    # linebreaks
    # 删除换行符：答案不应跨行，换行只是排版噪声。
    string = string.replace("\n", "")
    # print(string)

    # remove inverse spaces
    # "\!" 是 LaTeX 的"负空格"命令（把字符挤紧），对数学含义无影响，删掉。
    string = string.replace("\\!", "")
    # print(string)

    # replace \\ with \
    # 把双反斜杠换回单反斜杠：模型输出经过 JSON/字符串转义后常出现
    # "\\frac" 这类双重转义写法，统一成 "\frac" 才能继续处理。
    string = string.replace("\\\\", "\\")
    # print(string)

    # matrix
    # 下面两个正则把 LaTeX 的 array 矩阵环境统一改写成 pmatrix 环境，
    # 接着把 bmatrix（方括号矩阵）也替换成 pmatrix（圆括号矩阵）。
    # 目的：不同矩阵写法归一之后可以直接做字符串比较。
    string = re.sub(r"\\begin\{array\}\{.*?\}", r"\\begin{pmatrix}", string)
    string = re.sub(r"\\end\{array\}", r"\\end{pmatrix}", string)
    string = string.replace("bmatrix", "pmatrix")

    # replace tfrac and dfrac with frac
    # \tfrac（行内小分数）、\dfrac（显示大分数）与 \frac 数学含义相同，
    # 只是排版大小不同，统一替换成 \frac。
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")
    # 下面把不等号命令统一成短写法：\neq(不等于)->\ne、\leq(小于等于)->\le、
    # \geq(大于等于)->\ge，两种写法含义完全相同。
    string = (
        string.replace("\\neq", "\\ne")
        .replace("\\leq", "\\le")
        .replace("\\geq", "\\ge")
    )
    # print(string)

    # remove \left and \right
    # \left 和 \right 是 LaTeX 里让括号随内容自动伸缩的排版命令
    # （如 \left( \right)），不影响数学含义，删掉后各种括号写法即可统一。
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")
    # print(string)

    # Remove unit: miles, dollars if after is not none
    # 正则 \\text{.*?}$ 匹配"结尾处的 \text{...}"并删除——
    # 结尾的 \text{} 通常就是单位（如 "5\text{ miles}"）。
    # 只有删除后不为空串且确实发生了变化才采用删除结果。
    _string = re.sub(r"\\text{.*?}$", "", string).strip()
    if _string != "" and _string != string:
        # print("Warning: unit not removed: '{}' -> '{}'".format(string, _string))
        string = _string

    # Remove unit: texts
    # 用正则逐个删除 unit_texts 清单里的单位词。
    # 正则 (^|\W)unit($|\W) 的含义：单位词前面必须是字符串开头或非字母
    # 数字字符（\W），后面必须是结尾或非字母数字字符——这样只删除
    # "独立的单词"，不会误删单词内部的字母（如不会把 "minimum" 里的
    # "min" 删掉）。外层循环 2 遍是为了处理相邻单位词共享边界字符、
    # 一遍删不干净的情况。
    for _ in range(2):
        for unit_text in unit_texts:
            # use regex, the prefix should be either the start of the string or a non-alphanumeric character
            # the suffix should be either the end of the string or a non-alphanumeric character
            _string = re.sub(r"(^|\W)" + unit_text + r"($|\W)", r"\1\2", string)
            if _string != "":
                string = _string

    # Remove circ (degrees)
    # 删除角度符号：^{\circ} 和 ^\circ 都表示"度"（如 90^\circ），
    # 单位不参与数学比较，删掉只留数值。
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")

    # remove dollar signs
    # 删掉转义的美元符号 "\$"（货币单位），如 "\$5" -> "5"。
    string = string.replace("\\$", "")

    # remove units (on the right)
    # 调用上面定义的内部函数，删掉右侧 "\text{ ...}" 形式的单位。
    string = _remove_right_units(string)

    # remove percentage
    # 删除百分号：LaTeX 转义写法 "\%" 与普通写法 "%" 都删掉，
    # "50\%" 归一成 "50"（百分号不参与数值比较）。
    string = string.replace("\\%", "")
    string = string.replace("\%", "")

    # " 0." equivalent to " ." and "{0." equivalent to "{." Alternatively, add "0" if "." is the start of the string
    # 统一"省略整数部分 0"的小数写法：把 " .5" 补成 " 0.5"、
    # "{.5" 补成 "{0.5"；若字符串以 "." 开头也补上 "0"。
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    # if empty, return empty string
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string

    # to consider: get rid of e.g. "k = " or "q = " at beginning
    # 如果答案形如 "x=5"（按 "=" 恰好切成两段、且左边是不超过 2 个字符
    # 的变量名前缀），就只保留等号右边的值 "5" 来参与比较。
    if len(string.split("=")) == 2:
        if len(string.split("=")[0]) <= 2:
            string = string.split("=")[1]

    # fix sqrt3 --> sqrt{3}
    # 调用内部函数补全根号花括号。
    string = _fix_sqrt(string)

    # remove spaces
    # 删掉所有空格：LaTeX 中空格不影响数学含义，删掉后便于字符串比较。
    string = string.replace(" ", "")

    # \frac1b or \frac12 --> \frac{1}{b} and \frac{1}{2}, etc. Even works with \frac1{72} (but not \frac{72}1). Also does a/b --> \\frac{a}{b}
    # 调用内部函数补全分数花括号。
    string = _fix_fracs(string)

    # manually change 0.5 --> \frac{1}{2}
    # 特例：把小数 0.5 统一改写成分数 \frac{1}{2}，
    # 因为 MATH 数据集的标准答案习惯用最简分数书写。
    if string == "0.5":
        string = "\\frac{1}{2}"

    # NOTE: X/Y changed to \frac{X}{Y} in dataset, but in simple cases fix in case the model output is X/Y
    # 调用内部函数把 "a/b" 整数分数改写成 "\frac{a}{b}"。
    string = _fix_a_slash_b(string)

    return string


# ----------------------------------------------------------------------
# SUBSTITUTIONS：一组 (旧写法, 新写法) 替换对，来自 Google Minerva 论文
# （arXiv:2206.14858）的答案归一化方案，供 normalize_final_answer 使用。
# 作用包括：删掉冠词 "a "/"an "、句尾句点、美元符、空格，
# 把 \mbox 统一成 \text、"\text{and}" 换成逗号等。
# ----------------------------------------------------------------------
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


# ----------------------------------------------------------------------
# REMOVED_EXPRESSIONS：需要直接删除的"噪声片段"清单（同样来自 Minerva 论文）。
# 包括单位词（inches、feet、degrees...）、无意义标记（\ldots 省略号、
# 空的 \text{}）、甚至题目人名 "sue" 等。删除这些碎片后再比较，
# 可避免它们干扰字符串判等。
# ----------------------------------------------------------------------
REMOVED_EXPRESSIONS = [
    "square",
    "ways",
    "integers",
    "dollars",
    "mph",
    "inches",
    "ft",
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


# ----------------------------------------------------------------------
# normalize_final_answer：Minerva 论文风格的最终答案归一化。
# 做什么：先套用 SUBSTITUTIONS 替换和 REMOVED_EXPRESSIONS 删除，
#   再用正则从各种包裹中提取核心内容（$...$ 数学模式、\text{...}、
#   \textbf{...} 粗体、\overline{...} 上划线、\boxed{...} 方框），
#   然后把 \fracab、\sqrta 这类省略花括号的简写补全，
#   最后把 "100,000" 这种千分位数字还原成 "100000"。
# 输入：最终答案字符串。输出：归一化后的字符串。
# ----------------------------------------------------------------------
def normalize_final_answer(final_answer: str) -> str:
    """
    Normalize a final answer to a quantitative reasoning question.
    This code comes from https://arxiv.org/pdf/2206.14858.pdf, page18.
    """
    # final_answer = final_answer.split("=")[-1]

    for before, after in SUBSTITUTIONS:
        final_answer = final_answer.replace(before, after)
    for expr in REMOVED_EXPRESSIONS:
        final_answer = final_answer.replace(expr, "")

    # Extract answer that is in LaTeX math, is bold,
    # is surrounded by a box, etc.
    # 下面 5 个正则逐个"剥壳"（re.sub 的第 3 个参数里 \2、\3 表示
    # 第 2、3 个捕获组的内容）：
    # 1) 若串里有 $...$（LaTeX 数学模式定界符），只保留第一对 $ 之间的内容；
    # 2) \text{...}：去掉命令，保留花括号内文字；
    # 3) \textbf{...}：去掉粗体命令，保留内容；
    # 4) \overline{...}：去掉上划线命令，保留内容；
    # 5) \boxed{...}：去掉方框命令，保留答案本体。
    final_answer = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", final_answer)
    final_answer = re.sub(r"(\\text\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", final_answer)

    # Normalize shorthand TeX:
    # \fracab -> \frac{a}{b}
    # \frac{abc}{bef} -> \frac{abc}{bef}
    # \fracabc -> \frac{a}{b}c
    # \sqrta -> \sqrt{a}
    # \sqrtab -> sqrt{a}b
    # 第一个正则 (frac)([^{])(.)：frac 后面若紧跟"非 { 的一个字符 + 任意
    # 一个字符"，就给这两个字符分别套上花括号；第二个正则同理处理 sqrt。
    final_answer = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", final_answer)
    final_answer = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", final_answer)
    final_answer = final_answer.replace("$", "")

    # Normalize 100,000 -> 100000
    # 若去掉所有逗号后是纯数字（说明逗号只是千分位分隔符），就删掉逗号。
    if final_answer.replace(",", "").isdigit():
        final_answer = final_answer.replace(",", "")

    return final_answer


# ----------------------------------------------------------------------
# repeatness：检测字符串是否"高度重复"（复读机式退化输出）。
# 背景：语言模型解码出错时可能无限重复同一段文字，产生又长又重复的
#   "答案"。这类输出应直接判 0 分，而且不值得送进 SymPy 解析（可能极慢）。
# 算法：经典字符串算法——后缀数组（suffix array，把字符串所有后缀按字典序
#   排序得到的数组）+ 最长公共前缀 LCP（相邻排名后缀共享的前缀长度）。
#   LCP 总和越大，说明重复出现的子串越多。
# 判断式：2*sum(LCP)/(n*(n+1)) > 0.2，即重复度超过 20% 判为"复读机"。
# 输入：字符串 s。输出：True（重复超标）/ False（正常）。
# ----------------------------------------------------------------------
def repeatness(s: str):
    # 内部函数 ranks：把列表每个元素替换成它的"排名"（对去重排序后的
    # 下标）。这是倍增法构造后缀数组的基础操作：每轮用
    # (当前排名, k 位之后的排名) 二元组重新排名，k 每轮翻倍，
    # O(log n) 轮后所有后缀的排名互不相同即收敛。
    def ranks(l):
        index = {v: i for i, v in enumerate(sorted(set(l)))}
        return [index[v] for v in l]

    # 内部函数 suffixArray：倍增法（doubling algorithm）构造后缀数组。
    # zip_longest + islice 用来把"排名数组"和"右移 k 位的排名数组"配对；
    # fillvalue=-1 表示越界位置排名最小。
    # 返回 (每个后缀的排名数组, 后缀数组本身)。
    def suffixArray(s):
        line = ranks(s)
        n, k, ans, sa = len(s), 1, line, [0] * len(s)
        while k < n - 1:
            line = ranks(list(zip_longest(line, islice(line, k, None), fillvalue=-1)))
            ans, k = line, k << 1
        for i, k in enumerate(ans):
            sa[k] = i
        return ans, sa

    # 内部函数 lcp：Kasai 算法求 LCP 数组——
    # lcp[i] = 排名第 i 的后缀与排名第 i+1 的后缀的最长公共前缀长度。
    # 利用"相邻后缀的 LCP 递减不超过 1"的性质，整体 O(n) 完成。
    def lcp(arr, suffixArr, inv_suff):
        n, ans, k = len(arr), [0] * len(arr), 0

        for i in range(n):
            if inv_suff[i] == n - 1:
                k = 0
                continue

            j = suffixArr[inv_suff[i] + 1]
            while i + k < n and j + k < n and arr[i + k] == arr[j + k]:
                k += 1

            ans[inv_suff[i]] = k
            if k > 0:
                k -= 1

        return ans

    # 主流程：字符转 Unicode 码点 -> 构造后缀数组 -> 求 LCP 总和 ->
    # 与阈值 0.2 比较。长度 <= 1 的串谈不上重复，直接返回 0。
    arr = [ord(i) for i in s]
    n = len(arr)
    if n <= 1:
        return 0
    c, sa = suffixArray(arr)
    cnt = sum(lcp(arr, sa, c))

    return (cnt * 2 / (n * (n + 1))) > 0.2


# ----------------------------------------------------------------------
# timeout：一个"限时执行"的上下文管理器（context manager，即配合 with
#   语句使用、进入时做准备、退出时做收尾的类，需实现 __enter__/__exit__）。
# 做什么：with timeout(秒数): 包住一段代码，若超时还没跑完就抛出
#   TimeoutError 中断它，防止 SymPy 化简等耗时操作卡死整个评测。
# 实现原理：Unix 的 SIGALRM 闹钟信号——signal.alarm(n) 让操作系统在 n 秒后
#   给本进程发信号，处理函数 handle_timeout 把信号转成 Python 异常抛出。
# ⚠ 已知局限（仅说明，不修改代码）：SIGALRM 只存在于 Unix/Linux/macOS；
#   在 Windows 上没有 signal.SIGALRM，使用本类会抛 AttributeError。
# ----------------------------------------------------------------------
class timeout:
    # 构造函数：记录超时秒数和超时时要抛的错误信息。
    def __init__(self, seconds=1, error_message="Timeout"):
        self.seconds = seconds
        self.error_message = error_message

    # 信号处理函数：闹钟时间一到，操作系统调用它，抛出 TimeoutError，
    # 从而打断 with 代码块里正在执行的语句。
    def handle_timeout(self, signum, frame):
        raise TimeoutError(self.error_message)

    # 进入 with 块时调用：注册 SIGALRM 信号处理函数，并启动 n 秒闹钟。
    def __enter__(self):
        signal.signal(signal.SIGALRM, self.handle_timeout)
        signal.alarm(self.seconds)

    # 退出 with 块时调用：signal.alarm(0) 取消闹钟（代码正常跑完就不再打断）。
    def __exit__(self, type, value, traceback):
        signal.alarm(0)


# ----------------------------------------------------------------------
# latex_eval：把 LaTeX 字符串解析成 SymPy 符号对象，并求出数值近似。
# 输入：latex —— LaTeX 表达式字符串（如 "\frac{1}{2}"）。
# 输出：二元组 (sym, val)：sym 是符号表达式对象（如 1/2），
#   val 是 evalf() 求出的浮点数值（如 0.5）。
# 为什么同时返回两者：符号形式可做精确代数比较，数值形式可做近似比较，
#   两条路互补（见 _is_latex_equal 的用法）。
# ----------------------------------------------------------------------
def latex_eval(latex):
    sym = parse_latex(latex)
    val = sym.evalf()
    return sym, val


# ----------------------------------------------------------------------
# numeric_equal：数值层面的相等判断。
# 用 math.isclose 允许 1e-4 的"相对误差"（rel_tol）：两数之差相对于
# 数值本身的比例在万分之一以内即视为相等。为什么不用严格相等？因为模型
# 输出的小数位数、浮点舍入可能与标准答案略有出入，严格相等会大量误判。
# 注意（原作者注释）：相对容差的取值对合成的 GSM-Hard 数据集成绩影响很大。
# ----------------------------------------------------------------------
def numeric_equal(prediction: float, reference: float):
    # Note that relative tolerance has significant impact
    # on the result of the synthesized GSM-Hard dataset
    # if reference.is_integer():
    #     return isclose(reference, round(prediction), abs_tol=1e-4)
    # else:
    # prediction = round(prediction, len(str(reference).split(".")[-1]))
    return isclose(reference, prediction, rel_tol=1e-4)


# ----------------------------------------------------------------------
# symbolic_equal：符号层面的相等判断（本文件最核心的比较函数之一）。
# 做什么：把两个字符串尽量解析成 SymPy 表达式，然后依次尝试 5 种判等方式：
#   1) 直接相等：字符串形式相同或对象相等；
#   2) 化简相等：a.equals(b)，或 simplify(a-b)==0（simplify 是 SymPy 的
#      自动化简，可判断 x/y+y/x 与 2 相等这类代数恒等式）；
#   3) 方程相等：若 a、b 都是方程（有 lhs 左边/rhs 右边属性），比较
#      |lhs-rhs| 是否相等（这样 "x=2" 与 "2=x" 也算对）；
#   4) 数值相等：N() 把表达式算成浮点数后按 1e-4 相对误差比较；
#   5) 矩阵相等：若都是矩阵且形状相同，逐元素四舍五入到 3 位小数后比较。
# 输入：a、b —— 待比较的两个答案（字符串或已解析对象）。输出：True/False。
# 设计：每一步都包在 try/except 里，解析或比较失败就跳到下一步，
#   全部失败返回 False——"宁可漏判也不崩溃"的高可用性策略。
# ----------------------------------------------------------------------
def symbolic_equal(a, b):
    # 内部函数 _parse：依次尝试三种解析器（parse_latex、parse_expr、
    # latex2sympy），谁先成功就用谁。每种解析器都先试"把 \\ 换成 \"的
    # 版本（处理双重转义），失败再试原文。三种全部失败就返回原字符串
    # （后续比较步骤会因类型不符抛异常而被 except 捕获跳过）。
    def _parse(s):
        for f in [parse_latex, parse_expr, latex2sympy]:
            try:
                return f(s.replace("\\\\", "\\"))
            except:
                try:
                    return f(s)
                except:
                    pass
        return s

    # 先把两个输入尽量解析成 SymPy 对象。
    a = _parse(a)
    b = _parse(b)

    # direct equal
    try:
        if str(a) == str(b) or a == b:
            return True
    except:
        pass

    # simplify equal
    # 化简相等：equals() 是 SymPy 的"数学相等"判断（内部会尝试化简），
    # simplify(a-b)==0 则把差式自动化简后看是否为 0，两条路互为补充。
    try:
        if a.equals(b) or simplify(a - b) == 0:
            return True
    except:
        pass

    # equation equal
    # 方程相等：SymPy 的 Equation 对象有 lhs（左边）/rhs（右边）属性；
    # 比较 |lhs-rhs| 可以让方向相反、移项过的方程也判等。
    try:
        if (abs(a.lhs - a.rhs)).equals(abs(b.lhs - b.rhs)):
            return True
    except:
        pass

    # 数值兜底：N() 把 SymPy 表达式求成浮点数值，再按 1e-4 相对误差比较。
    # 例如 sqrt(2)/2 与 1/sqrt(2) 若化简失败，数值上仍能判等。
    try:
        if numeric_equal(float(N(a)), float(N(b))):
            return True
    except:
        pass

    # matrix
    # 矩阵比较：shape 是矩阵形状（行数, 列数）；applyfunc 对矩阵每个元素
    # 套用函数（这里四舍五入保留 3 位小数），容忍标准答案与模型输出的
    # 小数精度差异。
    try:
        # if a and b are matrix
        if a.shape == b.shape:
            _a = a.applyfunc(lambda x: round(x, 3))
            _b = b.applyfunc(lambda x: round(x, 3))
            if _a.equals(_b):
                return True
    except:
        pass

    return False


# ----------------------------------------------------------------------
# _is_latex_equal：三段式的 LaTeX 等价判断（内部实现，被 is_latex_equal 取代）。
# 流程：1) 直接解析两个串，比较符号形式或数值形式；
#   2) 失败则先用 normalize_final_answer 归一化，再解析比较；
#   3) 仍失败则直接比较归一化后的字符串。
# 输入/输出：两个 LaTeX 答案字符串 -> True/False。
# ⚠ 疑似遗留问题（仅说明不修改）：最内层 except 中引用的 norm1/norm2
#   在第 2 步归一化本身抛异常时可能尚未定义，会引发 NameError。
# ----------------------------------------------------------------------
def _is_latex_equal(str1, str2):
    try:
        sym1, val1 = latex_eval(str1)
        sym2, val2 = latex_eval(str2)
        if sym1 == sym2 or val1 == val2:
            return True
        else:
            raise ValueError
    except Exception:  # noqa
        try:
            norm1, norm2 = normalize_final_answer(str1), normalize_final_answer(str2)
            sym1, val1 = latex_eval(norm1)
            sym2, val2 = latex_eval(norm2)
            if sym1 == sym2 or val1 == val2:
                return True
        except Exception:  # noqa
            return norm1 == norm2
    return False


# ----------------------------------------------------------------------
# is_latex_equal：带 1 秒超时保护的 LaTeX 等价判断（慢速兜底通道）。
# 流程：
#   1) 用 with timeout(1) 限时，防止 SymPy 化简卡死整个评测；
#   2) 若答案很长（>128 字符）且 repeatness 判定为复读机输出，直接 False；
#   3) 先做 _normalize 归一化字符串比较（快）；相等即 True；
#   4) 不相等再调用 HuggingFace math_verify 库：parse() 按"LaTeX（优先
#      匹配 \boxed{}）+ 普通表达式"两种配置从文本中抽取答案对象，
#      verify() 再判断两组对象是否数学等价。
#      参数含义：boxed_match_priority=0 —— \boxed{} 匹配优先级最高；
#      fallback_mode="no_fallback" —— 抽取失败不做降级重试；
#      extraction_mode=["first_match"] —— 只取第一个匹配；
#      parsing_timeout / timeout_seconds —— 各环节 1 秒超时。
# 输入：given_answer 模型答案、ground_truth 标准答案。输出：True/False。
# ----------------------------------------------------------------------
def is_latex_equal(given_answer: str, ground_truth: str) -> bool:
    try:
        with timeout(1):
            try:
                # 第一道防线：超长且高度重复（复读机）的答案直接判错，
                # 避免把病态输入送进后面的解析器浪费时间甚至挂起。
                if (len(given_answer) > 128 and repeatness(given_answer)) or (
                    len(ground_truth) > 128 and repeatness(ground_truth)
                ):
                    return False
                # First conduct normalized string matching.
                ground_truth_normalized = _normalize(ground_truth)
                given_normalized = _normalize(given_answer)
                if ground_truth_normalized is None:
                    return False
                if ground_truth_normalized == given_normalized:
                    return True

                # Next call math verify.
                # ⚠ 疑似遗留问题（仅说明不修改）：下面两行 replace 的返回值
                # 没有赋回变量。Python 字符串不可变，replace 不会原地修改，
                # 因此这两行实际上是空操作，换行符并没有被删除。
                given_answer.replace("\n", "")
                ground_truth.replace("\n", "")
                # 给没有 $ 定界符的答案补上一对 $，因为 math_verify 的
                # LaTeX 抽取配置期望数学内容被 $...$ 包裹。
                if not "$" in given_answer:
                    given_answer = f"${given_answer}$"
                if not "$" in ground_truth:
                    ground_truth = f"${ground_truth}$"
                return verify(
                    parse(
                        ground_truth,
                        extraction_config=(
                            LatexExtractionConfig(boxed_match_priority=0),
                            ExprExtractionConfig(),
                        ),
                        fallback_mode="no_fallback",
                        extraction_mode=["first_match"],
                        parsing_timeout=1,
                    ),
                    parse(
                        given_answer,
                        extraction_config=(
                            LatexExtractionConfig(boxed_match_priority=0),
                            ExprExtractionConfig(),
                        ),
                        fallback_mode="no_fallback",
                        extraction_mode=["first_match"],
                        parsing_timeout=1,
                    ),
                    timeout_seconds=1,
                )
                # or symbolic_equal(ground_truth, given_answer)
            except Exception:
                return False
    except TimeoutError:
        return False


# ----------------------------------------------------------------------
# is_value_equal：轻量级"值相等"判断（MATH 官方 is_equiv 的变体）。
# 做什么：两边都先做 mathd_normalize_answer 归一化，然后：
#   字符串相等 -> True；否则尝试都转成 float 数值比较，相等也 -> True。
# 输入：given_answer 模型答案、ground_truth 标准答案（开头 assert 断言
#   标准答案非 None）。输出：True/False。
# ----------------------------------------------------------------------
def is_value_equal(given_answer: str, ground_truth: str) -> bool:
    assert ground_truth is not None
    ground_truth_normalized_mathd = mathd_normalize_answer(ground_truth)
    given_answer_normalized_mathd = mathd_normalize_answer(given_answer)

    str_equal = ground_truth_normalized_mathd == given_answer_normalized_mathd
    try:
        number_equal = float(ground_truth_normalized_mathd) == float(
            given_answer_normalized_mathd
        )
        return str_equal or number_equal
    except Exception:
        return str_equal


# ----------------------------------------------------------------------
# 下面是另一套判分体系（源自 MATH/Minerva 官方评测脚本）的配置与小工具。
# BAD_SUBSTRINGS / BAD_REGEXES：危险的"指数套指数"模式清单，如 "^{2^3}"、
#   "^20"。为什么：SymPy 展开这类表达式可能产生天文数字级的计算量，
#   直接挂起进程；遇到这些模式就放弃符号判等（宁可不判，不可卡死）。
# TUPLE_CHARS：被视为元组/区间边界的括号字符集合，供 split_tuple 使用。
# ----------------------------------------------------------------------
# sympy might hang -- we don't care about trying to be lenient in these cases
BAD_SUBSTRINGS = ["^{", "^("]
BAD_REGEXES = ["\^[0-9]+\^", "\^[0-9][0-9]+"]
TUPLE_CHARS = "()[]"


# ----------------------------------------------------------------------
# _sympy_parse：把文本解析成 SymPy 表达式。
# 先 "^" 换成 Python 的幂运算符 "**"，再用 SymPy 官方解析器 parse_expr；
# transformations 参数在标准变换之外额外加入
# implicit_multiplication_application，使 "2x" 这种省略乘号的写法
# 也能被理解为 2*x。
# ----------------------------------------------------------------------
def _sympy_parse(expr: str):
    """Parses an expression with sympy."""
    py_expr = expr.replace("^", "**")
    return sympy_parser.parse_expr(
        py_expr,
        transformations=(
            sympy_parser.standard_transformations
            + (sympy_parser.implicit_multiplication_application,)
        ),
    )


# ----------------------------------------------------------------------
# _parse_latex：把 LaTeX 转换成 SymPy 能读懂的普通表达式字符串。
# 步骤：1) \tfrac/\dfrac 统一成 \frac；2) 在每个 \frac 前加一个空格
#   （原作者注释：便于处理"带分数"如 7\frac{3}{4}）；3) 用 pylatexenc 库
#   的 LatexNodes2Text 把 LaTeX 转成纯文本；4) 手工替换几个特殊符号：
#   √->sqrt、π->pi、∞->inf、∪->U、·->*、×->*。
# 输入：LaTeX 表达式字符串。输出：去 LaTeX 化后的表达式字符串。
# ----------------------------------------------------------------------
def _parse_latex(expr: str) -> str:
    """Attempts to parse latex to an expression sympy can read."""
    expr = expr.replace("\\tfrac", "\\frac")
    expr = expr.replace("\\dfrac", "\\frac")
    expr = expr.replace("\\frac", " \\frac")  # Play nice with mixed numbers.
    expr = latex2text.LatexNodes2Text().latex_to_text(expr)

    # Replace the specific characters that this parser uses.
    expr = expr.replace("√", "sqrt")
    expr = expr.replace("π", "pi")
    expr = expr.replace("∞", "inf")
    expr = expr.replace("∪", "U")
    expr = expr.replace("·", "*")
    expr = expr.replace("×", "*")

    return expr.strip()


# _is_float：判断字符串能否转成浮点数。能 -> True，不能 -> False。
def _is_float(num: str) -> bool:
    try:
        float(num)
        return True
    except ValueError:
        return False


# _is_int：判断一个浮点数值是否"几乎是整数"——与最接近的整数之差
# 不超过 1e-7 即认为是整数（容忍浮点误差，如 3.0000000001）。
def _is_int(x: float) -> bool:
    try:
        return abs(x - int(round(x))) <= 1e-7
    except:
        return False


# _is_frac：用正则判断字符串是否是 "a/b" 形式的数字分数。
# 正则 ^-?[0-9]+.?/0*[1-9][0-9]*.?$ 的含义：
#   可选负号 + 数字分子 + 任意单个字符（.? 常用来容忍尾部杂符）
#   + "/" + 不以 0 开头的数字分母（0*[1-9][0-9]* 允许 "007" 这类写法）
#   + 任意单个字符 + 结尾锚定。
def _is_frac(expr: str) -> bool:
    return bool(re.search(r"^-?[0-9]+.?/0*[1-9][0-9]*.?$", expr))


# _str_is_int：判断字符串表示的数值是否几乎是整数。
# 先用 _strip_properly_formatted_commas 去掉千分位逗号（"1,000"->"1000"），
# 再转 float 用 _is_int 的标准判断；任何异常都视为"不是整数"。
def _str_is_int(x: str) -> bool:
    try:
        x = _strip_properly_formatted_commas(x)
        x = float(x)
        return abs(x - int(round(x))) <= 1e-7
    except:
        return False


# _str_to_int：把字符串（可能含千分位逗号，如 "1,000"）转成 int 整数返回。
def _str_to_int(x: str) -> bool:
    x = x.replace(",", "")
    x = float(x)
    return int(x)


# ----------------------------------------------------------------------
# _inject_implicit_mixed_number：处理"带分数"写法（整数+真分数，如 7¾）。
# 正则 ([0-9]) +([0-9]) 匹配"数字 空格 数字"，在中间插入 "+"，
# 使 "7 3/4" 变成可计算的 "7+3/4"（隐式加法显式化）。
# ----------------------------------------------------------------------
def _inject_implicit_mixed_number(step: str):
    """
    Automatically make a mixed number evalable
    e.g. 7 3/4 => 7+3/4
    """
    p1 = re.compile("([0-9]) +([0-9])")
    step = p1.sub("\\1+\\2", step)  ## implicit mults
    return step


# ----------------------------------------------------------------------
# _strip_properly_formatted_commas：只删除"规范的千分位逗号"。
# 正则 (\d)(,)(\d\d\d)($|\D) 的含义：逗号前面是 1 位数字、后面恰好跟
# 3 位数字，且再往后是字符串结尾或非数字字符——这样 "1,000,000" 会变成
# "1000000"，而元组 "(1, 2)" 里的逗号不会被误删。
# while 循环反复替换以处理多重千分位（每轮删一层），直到不再变化。
# ----------------------------------------------------------------------
def _strip_properly_formatted_commas(expr: str):
    # We want to be careful because we don't want to strip tuple commas
    p1 = re.compile("(\d)(,)(\d\d\d)($|\D)")
    while True:
        next_expr = p1.sub("\\1\\3\\4", expr)
        if next_expr == expr:
            break
        expr = next_expr
    return next_expr


# ----------------------------------------------------------------------
# _normalize：Minerva/MATH 评测的答案归一化主函数
# （供 is_latex_equal 和 grade_answer_sympy 使用）。清洗顺序：
#   去外层 \text{} -> 去 % 和 $ 符号 -> " or "/" and " 换成逗号 ->
#   million/billion/trillion 换成 10 的幂乘法 -> 删常见单位词与角度符号
#   ^\circ -> 去首尾成对花括号 -> 值为整数的浮点数改写成整数串 ->
#   含 "\" 的 LaTeX 用 _parse_latex 转纯文本 -> 收紧负号（"- 5"->"-5"）
#   并处理带分数 -> 删所有空格与残留花括号 -> 转小写 ->
#   "1,000" 等整数串规范成 "1000"。
# 输入：答案表达式字符串（可为 None，此时返回 None）。输出：归一化字符串。
# ----------------------------------------------------------------------
def _normalize(expr: str) -> str:
    """Normalize answer expressions."""
    if expr is None:
        return None

    # Remove enclosing `\text{}`.
    m = re.search("^\\\\text\{(?P<text>.+?)\}$", expr)
    if m is not None:
        expr = m.group("text")

    expr = expr.replace("\\%", "%")
    expr = expr.replace("\\$", "$")
    expr = expr.replace("$", "")
    expr = expr.replace("%", "")
    expr = expr.replace(" or ", " , ")
    expr = expr.replace(" and ", " , ")

    expr = expr.replace("million", "*10^6")
    expr = expr.replace("billion", "*10^9")
    expr = expr.replace("trillion", "*10^12")

    for unit in [
        "degree",
        "cm",
        "centimeter",
        "meter",
        "mile",
        "second",
        "minute",
        "hour",
        "day",
        "week",
        "month",
        "year",
        "foot",
        "feet",
        "inch",
        "yard",
    ]:
        expr = re.sub(f"{unit}(es)?(s)? *(\^[0-9]+)?", "", expr)
    expr = re.sub(f"\^ *\\\\circ", "", expr)

    if len(expr) > 0 and expr[0] == "{" and expr[-1] == "}":
        expr = expr[1:-1]

    expr = re.sub(",\\\\! *", "", expr)
    if _is_float(expr) and _is_int(float(expr)):
        expr = str(int(round(float(expr))))
    if "\\" in expr:
        try:
            expr = _parse_latex(expr)
        except:
            pass

    # edge case with mixed numbers and negative signs
    expr = re.sub("- *", "-", expr)

    expr = _inject_implicit_mixed_number(expr)
    expr = expr.replace(" ", "")

    # if we somehow still have latex braces here, just drop them
    expr = expr.replace("{", "")
    expr = expr.replace("}", "")

    # don't be case sensitive for text answers
    expr = expr.lower()

    if _str_is_int(expr):
        expr = str(_str_to_int(expr))

    return expr


# count_unknown_letters_in_expr：统计表达式中不同字母的个数。
# 先剔除 "sqrt"、"frac" 这两个命令词，避免把命令名里的字母误当成变量
# （如 "\sqrt{x}" 若不排除会数出 s、q、r、t、x 五个"变量"）。
def count_unknown_letters_in_expr(expr: str):
    expr = expr.replace("sqrt", "")
    expr = expr.replace("frac", "")
    letters_in_expr = set([x for x in expr if x.isalpha()])
    return len(letters_in_expr)


# ----------------------------------------------------------------------
# should_allow_eval：判断一个表达式是否"值得且安全"送进 SymPy 化简。
# 拒绝条件（返回 False）：
#   1) 未知字母超过 2 个——多元表达式化简太慢，且答案里出现多个变量
#      通常意味着解析出了垃圾文本；
#   2) 含 BAD_SUBSTRINGS（"^{ "、"^(" 等）或匹配 BAD_REGEXES 的指数嵌套
#      模式——SymPy 展开它们可能耗时爆炸甚至挂起。
# 返回 True 表示允许尝试符号化简。
# ----------------------------------------------------------------------
def should_allow_eval(expr: str):
    # we don't want to try parsing unknown text or functions of more than two variables
    if count_unknown_letters_in_expr(expr) > 2:
        return False

    for bad_string in BAD_SUBSTRINGS:
        if bad_string in expr:
            return False

    for bad_regex in BAD_REGEXES:
        if re.search(bad_regex, expr) is not None:
            return False

    return True


# ----------------------------------------------------------------------
# are_equal_under_sympy：用 SymPy 判断两个"归一化后"的表达式是否相等。
# 方法：构造差式 "(标准答案)-(模型答案)"，通过 should_allow_eval 的安全
# 检查后用 _sympy_parse 解析、simplify 化简，结果为 0 即相等。
# 任何异常都被吞掉并返回 False（判分器自身绝不能崩溃）。
# ----------------------------------------------------------------------
def are_equal_under_sympy(ground_truth_normalized: str, given_normalized: str):
    are_equal = False
    try:
        expr = f"({ground_truth_normalized})-({given_normalized})"
        if should_allow_eval(expr):
            sympy_diff = _sympy_parse(expr)
            simplified = sympy.simplify(sympy_diff)
            if simplified == 0:
                are_equal = True
    except:
        pass
    return are_equal


# ----------------------------------------------------------------------
# split_tuple：把元组/区间字符串拆成元素列表，如 "(1, 2)" -> ["1", "2"]。
# 规则：只有当首尾字符都是 TUPLE_CHARS 里的括号、且中间不再嵌套任何括号
# 时才拆分；否则整个字符串作为单元素列表返回。
# 拆分前先删千分位逗号，避免 "(1,000)" 被错拆成两个元素。
# ----------------------------------------------------------------------
def split_tuple(expr: str):
    """
    Split the elements in a tuple/interval, while handling well-formatted commas in large numbers
    """
    expr = _strip_properly_formatted_commas(expr)
    if len(expr) == 0:
        return []
    if (
        len(expr) > 2
        and expr[0] in TUPLE_CHARS
        and expr[-1] in TUPLE_CHARS
        and all([ch not in expr[1:-1] for ch in TUPLE_CHARS])
    ):
        elems = [elem.strip() for elem in expr[1:-1].split(",")]
    else:
        elems = [expr]
    return elems


# ----------------------------------------------------------------------
# last_boxed_only_string：从解题文本中截取"最后一个" \boxed{...}
# （或 \fbox{...}）片段，返回值包含命令本身。
# 实现：rfind 反向查找最后一次出现的位置，然后从左往右扫描做花括号配对
# 计数（遇 { 加 1、遇 } 减 1，减到 0 时即闭合位置）——这样
# \boxed{\frac{1}{2}} 这种内部还嵌套花括号的答案也能被完整截取。
# 输入：完整解题文本。输出："\boxed{...}" 子串；找不到或括号不闭合则 None。
# ----------------------------------------------------------------------
def last_boxed_only_string(string):
    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx == None:
        retval = None
    else:
        retval = string[idx : right_brace_idx + 1]

    return retval


# remove_boxed：去掉 "\boxed{" 前缀和 "}" 后缀，只留答案内容。
# 用 assert 校验格式；格式不合法（包括传入 None）时经 except 返回 None。
def remove_boxed(s):
    left = "\\boxed{"
    try:
        assert s[: len(left)] == left
        assert s[-1] == "}"
        return s[len(left) : -1]
    except:
        return None


# extract_boxed_answer：上面两个函数的组合——从解题文本中直接抽出
# \boxed{} 里的最终答案字符串（找不到时为 None）。
def extract_boxed_answer(solution: str) -> str:
    """Extract the answer from inside a LaTeX \\boxed{} command"""
    solution = last_boxed_only_string(solution)
    solution = remove_boxed(solution)
    return solution


# ----------------------------------------------------------------------
# grade_answer_sympy：Minerva/MATH 官方判分函数（SymPy 版）。
# 流程：两边先 _normalize 归一化；字符串相等直接 True；
# 再用 split_tuple 把元组答案拆成元素逐个比较：
#   - 两边都是 "a/b" 分数写法时要求字符串完全一致——不允许 2/4 判等于
#     1/2，因为 MATH 数据集要求分数必须约到最简（原作者注释）；
#   - 一边是整数而另一边不是时直接 False（同样为了严格要求）；
#   - 其余情况交给 are_equal_under_sympy 做符号化简判断。
# 输入：given_answer 模型答案、ground_truth 标准答案。输出：True/False。
# ----------------------------------------------------------------------
def grade_answer_sympy(given_answer: str, ground_truth: str) -> bool:
    ground_truth_normalized = _normalize(ground_truth)
    given_normalized = _normalize(given_answer)

    if ground_truth_normalized is None:
        return False

    if ground_truth_normalized == given_normalized:
        return True

    if len(given_normalized) == 0:
        return False

    # 把答案按元组拆成元素列表；单元素答案拆出来就是它本身。
    ground_truth_elems = split_tuple(ground_truth_normalized)
    given_elems = split_tuple(given_normalized)

    # 标准答案是多元组时：括号类型（首字符）和结尾字符必须一致，
    # 元素个数也必须相同，否则直接判错。
    if len(ground_truth_elems) > 1 and (
        ground_truth_normalized[0] != given_normalized[0]
        or ground_truth_normalized[-1] != given_normalized[-1]
    ):
        is_correct = False
    elif len(ground_truth_elems) != len(given_elems):
        is_correct = False
    else:
        # 逐元素比较，任何一对不相等就整体判错（提前 break 短路）。
        for ground_truth_elem, given_elem in zip(ground_truth_elems, given_elems):
            if _is_frac(ground_truth_elem) and _is_frac(given_elem):
                # if fractions aren't reduced, then shouldn't be marked as correct
                # so, we don't want to allow sympy.simplify in this case
                is_correct = ground_truth_elem == given_elem
            elif _str_is_int(ground_truth_elem) != _str_is_int(given_elem):
                # if the ground truth answer is an integer, we require the given answer to be a strict match (no sympy.simplify)
                is_correct = False
            else:
                is_correct = are_equal_under_sympy(ground_truth_elem, given_elem)
            if not is_correct:
                break

    return is_correct


# ----------------------------------------------------------------------
# grade_answer_mathd：MATH 官方判分函数（纯字符串版，最快的一层）。
# 两边做 mathd_normalize_answer 归一化后直接比较字符串是否相等。
# 输入：given_answer 模型答案、ground_truth 标准答案。输出：True/False。
# ----------------------------------------------------------------------
def grade_answer_mathd(given_answer: str, ground_truth: str) -> bool:
    ground_truth_normalized_mathd = mathd_normalize_answer(ground_truth)
    given_answer_normalized_mathd = mathd_normalize_answer(given_answer)

    # be at least as lenient as mathd
    if ground_truth_normalized_mathd == given_answer_normalized_mathd:
        return True
    return False


# ----------------------------------------------------------------------
# extract_answer：从模型输出的解题过程中抽取最终答案。
# 抽取优先级：
#   1) 文本里出现 "\boxed" -> 用 extract_boxed_answer 截取最后一个方框；
#   2) 否则用 regex 库（注意：不是标准 re，是功能更强的第三方 regex 包）
#      的递归模式再找一次 \boxed{...}（详见下方正则说明）；
#   3) 还不行就用正则找 "Answer: xxx" 形式的行；都找不到记为 "[INVALID]"。
# 最后对抽到的答案做 normalize_final_answer 归一化。
# ⚠ 疑似遗留问题（仅说明不修改）：函数辛苦算出的 pred 并没有被返回，
#   末尾固定 return None；调用方（如 grade）因此可能拿到 None 当答案。
# ----------------------------------------------------------------------
def extract_answer(passage: str) -> str:
    if "\\boxed" in passage:
        return extract_boxed_answer(passage)
    
    # 下面这个正则用了 regex 库的递归语法（标准 re 库不支持）：
    #   (?>...)   —— 原子分组：匹配成功后不再回溯，提高效率；
    #   [^{}]+    —— 一段不含花括号的内容；
    #   |\{(?1)\} —— 或者 "{ + 递归调用第 1 组自身 + }"，从而支持任意层嵌套。
    # 整体效果：精确匹配花括号完全配对的 \boxed{...}，
    # 内部嵌套花括号（如 \boxed{\frac{1}{2}}）也不会被截断。
    pattern = r'''\\boxed{((?>[^{}]+|\{(?1)\})*)}'''
    match = regex.findall(pattern, passage, flags=regex.VERBOSE | regex.DOTALL)
    if match:
        pred = match[-1].strip()
    else:
        # 兜底正则：(?i) 表示忽略大小写，匹配 "Answer:"（冒号前后允许
        # 空白）后面直到行尾的内容 ([^\n]+)，即把冒号后的整行当答案。
        answer_pattern= r"(?i)Answer\s*:\s*([^\n]+)"
        match = re.findall(answer_pattern,passage)
        pred = match[-1] if match else "[INVALID]"
        
    # 对抽取结果做 Minerva 风格归一化。
    # ⚠ 疑似遗留问题：归一化结果存回 pred 后并未被返回——
    # 函数末尾固定 return None，pred 实际被丢弃（仅说明，不修改）。
    pred = normalize_final_answer(pred)


    return None


# ----------------------------------------------------------------------
# grade：本文件对外的"总判分入口"。
# 流程：若标准答案里也带 \boxed{}，先用 extract_answer 抽出内容；
#   然后按"先快后慢"的顺序判分：grade_answer_mathd（字符串归一化比较）
#   或 grade_answer_sympy（符号化简比较）任一为 True 即算答对；
#   fast=False 时再追加 is_latex_equal（math_verify 慢速兜底）提高召回率。
# 输入：model_answer 模型答案、gt_answer 标准答案、fast 是否快速模式。
# 输出：True（答对）/ False（答错或无法判定）。
# ----------------------------------------------------------------------
def grade(model_answer: str, gt_answer: str, fast: bool = True):
    # 有的数据集标准答案本身也写成 "\boxed{...}"，先抽取出纯答案再比较。
    if "\\boxed" in gt_answer:
        gt_answer = extract_answer(gt_answer)
    correct = grade_answer_mathd(model_answer, gt_answer) or grade_answer_sympy(
        model_answer, gt_answer
    )
    if not fast:
        # 慢速模式：追加 math_verify 兜底判断，把前面字符串/符号比较
        # 漏判的"其实相等"找回来（提高召回率，代价是速度更慢）。
        # This mode further uses math_verify to recall originally false positives.
        # Will be a bit slower, and sensitive to bad inputs.
        correct = correct or is_latex_equal(
            model_answer,
            gt_answer,
        )
    return correct


# ----------------------------------------------------------------------
# boxed_reward_fn：强化学习训练用的奖励函数（reward function）之一。
# 背景：AgentPO 用强化学习（RL）训练模型，需要一个函数给模型的每次
#   回答打分，分数就是训练信号（奖励）。
# 流程：extract_answer 从模型回复抽取答案 -> 抽不到则返回
#   ({"formatted": False}, 0.0)（连格式都不对，0 分）-> 抽到则调用
#   grade 与标准答案比较；标准答案可以是单个字符串，也可以是多个
#   可接受答案组成的列表（任意一个相等即算对，用 |= 累积结果）。
# 返回：二元组 (信息字典, 奖励分数)。答对 {"formatted": True}, 1.0；
#   答错 {"formatted": True}, 0.0 —— 格式对但答案错时不给格式分，
#   防止模型学会"只写格式不解题"来骗取奖励（reward hacking，奖励作弊）。
# ⚠ 疑似遗留问题（仅说明不修改）：若 gt_answer 既不是 str/int/float
#   也不是 list，is_correct 从未被赋值就会被使用，将抛 UnboundLocalError。
# ----------------------------------------------------------------------
def boxed_reward_fn(model_response, gt_answer, fast=False):
    model_answer = extract_answer(model_response)
    if model_answer is None:
        return {"formatted": False}, 0.0  # Cannot even parse anything.
    # 标准答案若是 int/float 数字类型，统一转成字符串再判分。
    if isinstance(gt_answer, float) or isinstance(gt_answer, int):
        gt_answer = str(gt_answer)
    if isinstance(gt_answer, str):
        is_correct = grade(model_answer, gt_answer, fast)
    elif isinstance(gt_answer, list):
        is_correct = False
        for gt in gt_answer:
            is_correct |= grade(model_answer, gt, fast)
    if is_correct:
        return {"formatted": True}, 1.0  # Correctness reward.
    else:
        return {
            "formatted": True
        }, 0.0  # Formatted but wrong answer; no format reward to avoid hacking.

# ----------------------------------------------------------------------
# boxed_reward_fn2：基于 HuggingFace math_verify 库的奖励函数（新版实现）。
# 流程：只截取模型回复的最后 300 个字符（答案通常在结尾，同时避免超长
#   输入拖慢解析）-> 用 math_metric 构造验证器（标准答案按 LaTeX 配置
#   抽取、模型答案按"普通表达式 + LaTeX"两种配置抽取）-> 标准答案若
#   没带 \boxed{} 则先包一层 -> 打分并二值化成 1.0/0.0。
#   任何异常发生时回退（fallback）到旧版 boxed_reward_fn（慢速模式）。
# 返回：与 boxed_reward_fn 相同的 (信息字典, 奖励分数) 二元组。
# ----------------------------------------------------------------------
def boxed_reward_fn2(model_response, gt_answer, fast=False):
    try:
        # 只取回复末尾 300 个字符：最终答案几乎总在结尾，截断可防止
        # 超长文本拖慢解析甚至触发超时。
        model_response = model_response[-300:]
        verify_func = math_metric(
        gold_extraction_target=(LatexExtractionConfig(),),
        pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig()),
        )
        # 标准答案没有 \boxed{} 包裹时补一层，统一成验证器期望的格式。
        ground_truth_boxed = "\\boxed{" + gt_answer + "}" if "\\boxed{" not in gt_answer else gt_answer
        ret_score, _ = verify_func([ground_truth_boxed], [model_response])
        ret_score = 1.0 if ret_score else 0.0
        result={"formatted": True}, ret_score

    except:
        result=boxed_reward_fn(model_response, gt_answer, fast=False)   
    return result


# ----------------------------------------------------------------------
# answer_tag_reward_fn：面向 AgentPO 自家模型的奖励函数（严格格式版）。
# 与 boxed_reward_fn 的区别：要求模型输出必须同时包含 "</think> <answer>"
# 和 "</answer>" 标签（即"先思考、后作答"的固定格式，这是 AgentPO
# 训练时约定好的输出协议），从最后一个 <answer>...</answer> 之间取答案；
# 答案里若还有 \boxed{} 再抽一层。格式不符直接 ({"formatted": False}, 0.0)。
# 其余判分与打分逻辑同 boxed_reward_fn（答对 1.0 / 答错 0.0，
# 答错时不给格式分以防 reward hacking）。
# ----------------------------------------------------------------------
def answer_tag_reward_fn(model_response, gt_answer, fast=False):
    # We are strict about format to evaluate our models.
    if "</think> <answer>" in model_response and "</answer>" in model_response:
        model_answer = model_response.split("<answer>")[-1].replace("</answer>", "")
        if "\\boxed" in model_answer:
            model_answer = extract_answer(model_answer)
            if model_answer is None:
                return {"formatted": True}, 0.0
        if isinstance(gt_answer, float) or isinstance(gt_answer, int):
            gt_answer = str(gt_answer)
        if isinstance(gt_answer, str):
            is_correct = grade(model_answer, gt_answer, fast)
        elif isinstance(gt_answer, list):
            is_correct = False
            for gt in gt_answer:
                is_correct |= grade(model_answer, gt, fast)
        if is_correct:
            return {"formatted": True}, 1.0  # Correctness reward.
        else:
            return (
                {"formatted": True},
                0.0,
            )  # Formatted but wrong answer; no format reward to avoid hacking.
    else:
        return {"formatted": False}, 0.0  # Unformatted.


# ----------------------------------------------------------------------
# answer_tag_reward_fn_for_orz：给基线模型 open-r1-zero（简称 orz）用的
# 宽松版奖励函数。与 answer_tag_reward_fn 的唯一区别：只要求出现
# "<answer>" 和 "</answer>" 标签即可，不要求前面的 "</think> "——
# 因为基线模型不是按 AgentPO 的格式训练的，对比实验时应放宽格式要求，
# 只考察解题正确性。其余逻辑完全相同。
# ----------------------------------------------------------------------
def answer_tag_reward_fn_for_orz(model_response, gt_answer, fast=False):
    # We are a bit less strict for baselines.
    if "<answer>" in model_response and "</answer>" in model_response:
        model_answer = model_response.split("<answer>")[-1].replace("</answer>", "")
        if "\\boxed" in model_answer:
            model_answer = extract_answer(model_answer)
            if model_answer is None:
                return {"formatted": True}, 0.0
        if isinstance(gt_answer, float) or isinstance(gt_answer, int):
            gt_answer = str(gt_answer)
        if isinstance(gt_answer, str):
            is_correct = grade(model_answer, gt_answer, fast)
        elif isinstance(gt_answer, list):
            is_correct = False
            for gt in gt_answer:
                is_correct |= grade(model_answer, gt, fast)
        if is_correct:
            return {"formatted": True}, 1.0  # Correctness reward.
        else:
            return (
                {"formatted": True},
                0.0,
            )  # Formatted but wrong answer; no format reward to avoid hacking.
    else:
        return {"formatted": False}, 0.0  # Unformatted.