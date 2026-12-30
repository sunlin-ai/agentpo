# ======================================================================
# 本文件总览（中文导读）
# ----------------------------------------------------------------------
# parser.py 负责评测流水线的第一步——"从模型输出中抽取答案"，
# 改造自开源项目 math-evaluation-harness（ToRA 等评测框架一系）。
#
# 背景知识：
# - 模型解题后会输出一大段文字（推理过程 + 最终答案），评测程序需要
#   从这段话里准确地"抠出"最终答案，才能拿去与标准答案做数学等价判断
#   （判分逻辑见 grader.py / math_grader.py）。
# - 常见的答案标记方式：LaTeX 的 \boxed{...} 方框、"the answer is ..."、
#   "final answer is $...$. I hope"（Minerva 风格）、中文"答案是"、
#   选择题的选项字母 (A)/(B)...；实在没有标记时就取全文最后一个数字。
#
# 本文件主要内容：
# 1) LaTeX/文本归一化工具：_fix_fracs、_fix_a_slash_b、_fix_sqrt、
#    strip_string（核心清洗函数）、clean_units、convert_word_number；
# 2) 答案抽取：extract_answer（按数据集与标记风格分派）、find_box
#    （截取 \boxed{} 内容）、extract_multi_choice_answer 与
#    choice_answer_clean（选择题）、extract_theoremqa_answer（定理问答）；
# 3) 数据集适配：parse_ground_truth（解析各数据集的标准答案字段）、
#    parse_question（拼接各数据集的题面文本）；
# 4) 执行调度：run_execute（区分"直接文本答案"与"写代码算答案"两种模式）。
# ======================================================================
import random
import regex
import re
import sympy
# latex2sympy2：第三方 "LaTeX -> SymPy 表达式" 解析器（仓库自带目录，勿改）。
from latex2sympy2 import latex2sympy
from typing import TypeVar, Iterable, List, Union, Any, Dict
# word2number：把英文单词数字（如 "twenty one"）转换成阿拉伯数字 21 的库。
from word2number import w2n
# 通配导入同目录 utils.py 的全部公开函数（run_execute 会用到其中的
# extract_program / extract_program_output 等）。
from utils import *


# ----------------------------------------------------------------------
# _fix_fracs：补全 LaTeX 分数 \frac 省略的花括号。
# 例如 "\frac12" -> "\frac{1}{2}"、"\frac1b" -> "\frac{1}{b}"。
# 实现：按 "\frac" 切分字符串，逐段检查紧随的两个字符是否为 "{"，
# 不是就手动补上花括号；段长度不足（写法异常）时放弃修复、原样返回。
# 输入/输出：待规范化的 LaTeX 字符串。
# ----------------------------------------------------------------------
def _fix_fracs(string):
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        substrs = substrs[1:]
        for substr in substrs:
            new_str += "\\frac"
            if len(substr) > 0 and substr[0] == "{":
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


# ----------------------------------------------------------------------
# _fix_a_slash_b：把 "a/b" 形式的简单分数改写成 "\frac{a}{b}"。
# 与 math_grader.py 的同名函数相比多了对根号的保护：若 a 或 b 中含
# "sqrt" 就不把它转成 int（保留原样），避免破坏 "\sqrt{2}/2" 这类答案。
# 仅当字符串恰好含一个 "/"、且 assert 校验改写前后内容一致时才替换，
# 否则原样返回（防止误伤 x/y 之类的代数式）。
# ----------------------------------------------------------------------
def _fix_a_slash_b(string):
    if len(string.split("/")) != 2:
        return string
    a = string.split("/")[0]
    b = string.split("/")[1]
    try:
        if "sqrt" not in a:
            a = int(a)
        if "sqrt" not in b:
            b = int(b)
        assert string == "{}/{}".format(a, b)
        new_string = "\\frac{" + str(a) + "}{" + str(b) + "}"
        return new_string
    except:
        return string


# _fix_sqrt：用正则 \\sqrt(\w+) 把 "\sqrt3" 补全成 "\sqrt{3}"。
# 正则含义：\w+ 匹配一个或多个"单词字符"（字母/数字/下划线），
# 替换串里的 \1 表示原样引用第 1 个捕获组——即把根号后面的裸字符
# 包进花括号。已有花括号的写法（\sqrt{3}）不满足 \w+ 开头，不受影响。
def _fix_sqrt(string):
    _string = re.sub(r"\\sqrt(\w+)", r"\\sqrt{\1}", string)
    return _string


# convert_word_number：把英文单词数字转成阿拉伯数字字符串，
# 如 "twenty one" -> "21"。转换失败（不是合法的单词数字）时原样返回。
def convert_word_number(text: str) -> str:
    try:
        text = str(w2n.word_to_num(text))
    except:
        pass
    return text


# ----------------------------------------------------------------------
# unit_texts：单位/噪声词清单（主要来自 MathQA 数据集），内容与
# math_grader.py 中的清单相同。strip_string 清洗答案时用它删除
# "5 miles" 里的 "miles" 等单位/量词，只保留数学内容。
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

# 给清单里每个词再生成一个复数形式（"mile" -> "miles"）追加进清单，
# 使单数和复数写法都能被删掉。
unit_texts.extend([t + "s" for t in unit_texts])


# ----------------------------------------------------------------------
# strip_string：本文件最核心的答案归一化（清洗）函数。
# 做什么：把任意写法的答案字符串整理成统一形态，步骤大致为：
#   去换行/首尾空白/句尾句点 -> 删 LaTeX 负空格 "\!" -> 矩阵环境统一成
#   pmatrix -> \tfrac/\dfrac 统一成 \frac -> 不等号统一短写法 ->
#   删 \left \right、还原转义花括号 -> 删结尾 \text{...} 单位 ->
#   （可选）删 unit_texts 单位词 -> 删角度符号/美元符/百分号/圆括号定界符
#   -> 单词数字转阿拉伯数字 -> 去 \text{} 与 "x=" 等前缀、统一空集与
#   实数集写法 -> 无穷大统一成 \infty -> 删 "and" 与 \mbox{...} ->
#   虚数单位 j 统一成 i -> 删小数尾部无效零（1.000 -> 1）->
#   补全小数点前的 0 -> 删短变量名前缀 -> 补全 \sqrt 与 \frac 花括号 ->
#   删所有空格。
# 输入：string 待清洗字符串；skip_unit=True 时跳过单位词删除
#   （carp_en、minerva_math 等数据集的答案本身可能携带单位语义，不能删）。
# 输出：归一化后的字符串。
# 为什么：判分前先把两边答案"梳洗"成同一形态，大量写法差异就能用
#   简单的字符串相等解决，又快又稳。
# ----------------------------------------------------------------------
def strip_string(string, skip_unit=False):
    string = str(string).strip()
    # linebreaks
    string = string.replace("\n", "")

    # right "."
    string = string.rstrip(".")

    # remove inverse spaces
    # replace \\ with \
    string = string.replace("\\!", "")
    # string = string.replace("\\ ", "")
    # string = string.replace("\\\\", "\\")

    # matrix
    # 把 LaTeX 的 array 矩阵环境统一改写成 pmatrix，并把 bmatrix
    # （方括号矩阵）也换成 pmatrix（圆括号矩阵），统一矩阵写法。
    string = re.sub(r"\\begin\{array\}\{.*?\}", r"\\begin{pmatrix}", string)
    string = re.sub(r"\\end\{array\}", r"\\end{pmatrix}", string)
    string = string.replace("bmatrix", "pmatrix")

    # replace tfrac and dfrac with frac
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")
    string = (
        string.replace("\\neq", "\\ne")
        .replace("\\leq", "\\le")
        .replace("\\geq", "\\ge")
    )

    # remove \left and \right
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")
    string = string.replace("\\{", "{")
    string = string.replace("\\}", "}")

    # Remove unit: miles, dollars if after is not none
    _string = re.sub(r"\\text{.*?}$", "", string).strip()
    if _string != "" and _string != string:
        # print("Warning: unit not removed: '{}' -> '{}'".format(string, _string))
        string = _string

    if not skip_unit:
        # Remove unit: texts
        for _ in range(2):
            for unit_text in unit_texts:
                # use regex, the prefix should be either the start of the string or a non-alphanumeric character
                # the suffix should be either the end of the string or a non-alphanumeric character
                _string = re.sub(r"(^|\W)" + unit_text + r"($|\W)", r"\1\2", string)
                if _string != "":
                    string = _string

    # Remove circ (degrees)
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")

    # remove dollar signs
    string = string.replace("\\$", "")
    string = string.replace("$", "")
    string = string.replace("\\(", "").replace("\\)", "")

    # convert word number to digit
    # 英文单词数字转阿拉伯数字（"five" -> "5"）；不是合法单词数字则原样保留。
    string = convert_word_number(string)

    # replace "\\text{...}" to "..."
    # 用正则去掉 \text{...} 命令只留内容；随后删除 "x="、"y\in" 等变量
    # 前缀（答案本体不含变量名）；空集 \emptyset 统一写成 "{}"，
    # 开区间 (-\infty,\infty) 统一写成实数集符号 \mathbb{R}。
    string = re.sub(r"\\text\{(.*?)\}", r"\1", string)
    for key in ["x=", "y=", "z=", "x\\in", "y\\in", "z\\in", "x\\to", "y\\to", "z\\to"]:
        string = string.replace(key, "")
    string = string.replace("\\emptyset", r"{}")
    string = string.replace("(-\\infty,\\infty)", "\\mathbb{R}")

    # remove percentage
    string = string.replace("\\%", "")
    string = string.replace("\%", "")
    string = string.replace("%", "")

    # " 0." equivalent to " ." and "{0." equivalent to "{." Alternatively, add "0" if "." is the start of the string
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")

    # cdot
    # string = string.replace("\\cdot", "")
    if (
        string.startswith("{")
        and string.endswith("}")
        and string.isalnum()
        or string.startswith("(")
        and string.endswith(")")
        and string.isalnum()
        or string.startswith("[")
        and string.endswith("]")
        and string.isalnum()
    ):
        string = string[1:-1]

    # inf
    # 无穷大统一写法：infinity -> \infty；串里没有 \infty 时才把裸 "inf"
    # 也换成 \infty（避免把已替换好的 "\infty" 二次替换）；
    # "+\inity" 是前面替换可能产生的残缺碎片，这里修正回 \infty。
    string = string.replace("infinity", "\\infty")
    if "\\infty" not in string:
        string = string.replace("inf", "\\infty")
    string = string.replace("+\\inity", "\\infty")

    # and
    # 删除连接词 "and"（如 "1 and 2" -> "1 2"）与 \mathbf 粗体命令。
    # 注意：replace 不区分单词边界，单词内部的 "and"（如 "standard"）
    # 也会被删掉——这是继承自上游项目的激进做法（仅说明，不修改）。
    string = string.replace("and", "")
    string = string.replace("\\mathbf", "")

    # use regex to remove \mbox{...}
    string = re.sub(r"\\mbox{.*?}", "", string)

    # quote
    # ⚠ 疑似遗留问题（仅说明不修改）：下面两行 replace 的返回值没有
    # 赋回 string。Python 字符串不可变，replace 不会原地修改，
    # 因此"去引号"操作实际上不生效。
    string.replace("'", "")
    string.replace('"', "")

    # i, j
    # 虚数单位统一：工程领域习惯用 j 表示虚数单位，数学领域用 i；
    # 当串里有 j 且没有 i 时，把 j 换成 i。
    if "j" in string and "i" not in string:
        string = string.replace("j", "i")

    # replace a.000b where b is not number or b is end, with ab, use regex
    # 删除小数尾部的无效零：正则 (\d+)\.0*([^\d]) 把 "5.000x" 变成 "5x"，
    # (\d+)\.0*$ 把结尾的 "5.000" 变成 "5"——这样 5.0 与 5 的字符串也能对上。
    string = re.sub(r"(\d+)\.0*([^\d])", r"\1\2", string)
    string = re.sub(r"(\d+)\.0*$", r"\1", string)

    # if empty, return empty string
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string

    # to consider: get rid of e.g. "k = " or "q = " at beginning
    # 答案形如 "x=5" 时（按 "=" 恰好切两段、左边不超过 2 个字符），
    # 只保留等号右边的值。
    if len(string.split("=")) == 2:
        if len(string.split("=")[0]) <= 2:
            string = string.split("=")[1]

    string = _fix_sqrt(string)
    string = string.replace(" ", "")

    # \frac1b or \frac12 --> \frac{1}{b} and \frac{1}{2}, etc. Even works with \frac1{72} (but not \frac{72}1). Also does a/b --> \\frac{a}{b}
    string = _fix_fracs(string)

    # NOTE: X/Y changed to \frac{X}{Y} in dataset, but in simple cases fix in case the model output is X/Y
    string = _fix_a_slash_b(string)

    return string


# ----------------------------------------------------------------------
# extract_multi_choice_answer：从少样本提示（few-shot，即在输入里给模型
# 展示若干例题作示范）场景的输出里抽取选择题答案。
# 步骤：若模型开始"续写"下一道例题（出现 "Problem:"），先砍掉其后内容；
# 把 "choice is" 统一替换成 "answer is"；再用正则
# "answer is \(?(?P<ans>[abcde])\)?" 匹配回答——\(? 与 \)? 表示括号
# 可有可无，(?P<ans>[abcde]) 是命名捕获组，取出选项字母并转大写。
# 找不到时返回占位符 "placeholder"（后续判分自然为错）。
# ----------------------------------------------------------------------
def extract_multi_choice_answer(pred_str):
    # TODO: SFT models
    if "Problem:" in pred_str:
        pred_str = pred_str.split("Problem:", 1)[0]
    pred_str = pred_str.replace("choice is", "answer is")
    patt = regex.search(r"answer is \(?(?P<ans>[abcde])\)?", pred_str.lower())
    if patt is not None:
        return patt.group("ans").upper()
    return "placeholder"


# 触发词常量：few-shot 示范中答案句的固定开头（"choice is"/"answer is"），
# choice_answer_clean 用它们定位答案的位置。
direct_answer_trigger_for_fewshot = ("choice is", "answer is")


# ----------------------------------------------------------------------
# choice_answer_clean：选择题答案清理（完整版；grader.py 里是简化版）。
# 步骤：
#   1) 判断是否为 ICL 情境（In-Context Learning，即少样本提示）：
#      若触发词出现超过 1 次，说明模型把示范例题也"续写"了出来，
#      只保留第一段（按 \n\n 切的第一块）作为有效答案区；
#   2) 按触发词切分文本，取最后一段作为答案候选；能切出多段
#      （说明找到了触发词）时记 answer_flag=True；
#   3) 清理首尾杂符（换行、句点、斜杠、空格、冒号）后，
#      用正则 \b(A|B|C|D|E)\b 找"孤立的"选项字母；
#   4) 有触发词时取第一个候选字母（答案紧跟触发词出现），
#      无触发词时取最后一个（模型边推理边提到选项，最终答案在末尾）。
# 输入：pred 模型输出片段。输出：清理后的答案（通常为单个大写字母）。
# ----------------------------------------------------------------------
def choice_answer_clean(pred: str):
    pred = pred.strip("\n")

    # Determine if this is ICL, if so, use \n\n to split the first chunk.
    # ICL = In-Context Learning（上下文学习，即 few-shot 少样本提示）。
    # 触发词出现次数 > 1，说明输出里混入了示范例题的重复内容，
    # 只取第一段（模型对自己题目的回答）。
    ICL = False
    for trigger in direct_answer_trigger_for_fewshot:
        if pred.count(trigger) > 1:
            ICL = True
    if ICL:
        pred = pred.split("\n\n")[0]

    # Split the trigger to find the answer.
    # re.split 按多个触发词同时切分："|".join 把触发词连成"或"正则
    # （"choice is|answer is"），切出多段说明找到了触发词。
    preds = re.split("|".join(direct_answer_trigger_for_fewshot), pred)
    if len(preds) > 1:
        answer_flag = True
        pred = preds[-1]
    else:
        answer_flag = False

    pred = pred.strip("\n").rstrip(".").rstrip("/").strip(" ").lstrip(":")

    # Clean the answer based on the dataset
    # 正则 \b(A|B|C|D|E)\b：\b 是"单词边界"（字母数字与其他字符的交界），
    # 保证只匹配独立出现的选项字母，不会误匹配单词内部的字母。
    tmp = re.findall(r"\b(A|B|C|D|E)\b", pred.upper())
    if tmp:
        pred = tmp
    else:
        pred = [pred.strip().strip(".")]

    if len(pred) == 0:
        pred = ""
    else:
        if answer_flag:
            # choose the first element in list ...
            pred = pred[0]
        else:
            # choose the last e
            pred = pred[-1]

    # Remove the period at the end, again!
    pred = pred.rstrip(".").rstrip("/")

    return pred


# ----------------------------------------------------------------------
# find_box：截取文本中最后一个 "boxed" 后面的花括号内容
# （即 \boxed{...} 里的答案本体）。
# 实现：按 "boxed" 切分取最后一段；若以 "{" 开头，用栈计数做花括号配对
# （遇 { 加 1、遇 } 减 1，减到 0 即闭合），配对过程中的字符累积为答案
# ——这样 \boxed{\frac{1}{2}} 内部嵌套的花括号也能完整保留；
# 若不是 "{" 开头（如 \boxed 5 或 $ 包裹的写法），退化为取第一个 "$"
# 之前的内容。
# 输入：pred_str 模型输出。输出：方框内的答案字符串；无内容则空串。
# ----------------------------------------------------------------------
def find_box(pred_str: str):
    ans = pred_str.split("boxed")[-1]
    if not ans:
        return ""
    if ans[0] == "{":
        stack = 1
        a = ""
        for c in ans[1:]:
            if c == "{":
                stack += 1
                a += c
            elif c == "}":
                stack -= 1
                if stack == 0:
                    break
                a += c
            else:
                a += c
    else:
        a = ans.split("$")[0].strip()
    return a


# ----------------------------------------------------------------------
# clean_units：把答案里的"单位与符号"转换成可计算的数值形式，
# 主要服务于 TheoremQA 等需要数值比较的数据集：
# π/\pi 按 3.14 代入（内部函数 convert_pi_to_number 用多条正则处理
# "3π"、"{π}"、"*π" 等各种上下文），"%" 换成 "/100"，删除货币符号
# $ 和 ¥、温度单位 °C 与度数符号 ° 等。
# 输入/输出：清理后的答案字符串。
# ----------------------------------------------------------------------
def clean_units(pred_str: str):
    """Clean the units in the number."""

    # 内部函数：把 π 相关写法统一替换成数值 3.14。
    # 用到两个正则技巧：
    #   (?<![\d}]) 是"否定后行断言"——只有 π 前面不是数字或 } 时
    #     才直接替换成 3.14（避免把 "3π" 变成 "33.14" 这种粘连）；
    #   (\d)(\\?π) 匹配"数字紧挨着 π"（如 3π），替换成 "3*3.14"，
    #     显式补上乘号。
    # 后面两条再处理 "{π}" 与 "*π" 的上下文。
    def convert_pi_to_number(code_string):
        code_string = code_string.replace("\\pi", "π")
        # Replace \pi or π not preceded by a digit or } with 3.14
        code_string = re.sub(r"(?<![\d}])\\?π", "3.14", code_string)
        # Replace instances where π is preceded by a digit but without a multiplication symbol, e.g., "3π" -> "3*3.14"
        code_string = re.sub(r"(\d)(\\?π)", r"\1*3.14", code_string)
        # Handle cases where π is within braces or followed by a multiplication symbol
        # This replaces "{π}" with "3.14" directly and "3*π" with "3*3.14"
        code_string = re.sub(r"\{(\\?π)\}", "3.14", code_string)
        code_string = re.sub(r"\*(\\?π)", "*3.14", code_string)
        return code_string

    pred_str = convert_pi_to_number(pred_str)
    pred_str = pred_str.replace("%", "/100")
    pred_str = pred_str.replace("$", "")
    pred_str = pred_str.replace("¥", "")
    pred_str = pred_str.replace("°C", "")
    pred_str = pred_str.replace(" C", "")
    pred_str = pred_str.replace("°", "")
    return pred_str


# ----------------------------------------------------------------------
# extract_theoremqa_answer：TheoremQA 数据集（定理应用题，答案多为
# 数值或判断/选择）的答案抽取。
# 分派逻辑：
#   - 文本含 yes/true -> 归一成 "True"；含 no/false -> "False"（判断题）；
#   - 含 "(a)"~"(f)" 选项标记 -> 原样保留（选择题，交给后续流程处理）；
#   - 否则按数值答案处理：有 "boxed" 先用 find_box 抽取；
#     answer_flag=True 时取 "=" 右边、clean_units 清洗单位，再用
#     latex2sympy 转成 SymPy 表达式后 eval 求出数值；转换失败则用正则
#     剥离尾部单位文字（如 "3.5 meters" -> "3.5"）；
#     answer_flag=False 时"绝望兜底"：正则找出全文所有数字，取最后一个。
# ⚠ 安全提示（仅说明不修改）：eval(tmp) 会把 latex2sympy 的转换结果
#   当作 Python 代码执行，而输入来自模型输出，存在代码注入风险；
#   另外 yes/no 判断用的是"子串包含"，像 "yesterday" 这类词也会命中 "yes"。
# ----------------------------------------------------------------------
def extract_theoremqa_answer(pred: str, answer_flag: bool = True):
    if any([option in pred.lower() for option in ["yes", "true"]]):
        pred = "True"
    elif any([option in pred.lower() for option in ["no", "false"]]):
        pred = "False"
    elif any(
        [
            option in pred.lower()
            for option in ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
        ]
    ):
        pass
    else:
        # Some of the models somehow get used to boxed output from pre-training
        # 有些模型在预训练中习惯了 \boxed{} 输出格式，先尝试抽取方框内容。
        if "boxed" in pred:
            pred = find_box(pred)

        if answer_flag:
            # Extract the numbers out of the string
            # 取最后一个 "=" 的右边作为答案值（"x = 5" -> "5"），
            # 清洗单位后转成 SymPy 表达式再 eval 求出数值。
            pred = pred.split("=")[-1].strip()
            pred = clean_units(pred)
            try:
                tmp = str(latex2sympy(pred))
                pred = str(eval(tmp))
            except Exception:
                if re.match(r"-?[\d\.]+\s\D+$", pred):
                    pred = pred.split(" ")[0]
                elif re.match(r"-?[\d\.]+\s[^\s]+$", pred):
                    pred = pred.split(" ")[0]
        else:
            # desparate search over the last number
            # 正则 -?\d*\.?\d+ 匹配"可选负号 + 数字（可带小数点）"，
            # 找出文本中所有数字，取最后一个作为答案（绝望兜底策略）。
            preds = re.findall(r"-?\d*\.?\d+", pred)
            if len(preds) >= 1:
                pred = preds[-1]
            else:
                pred = ""

    return pred


# ----------------------------------------------------------------------
# extract_answer：答案抽取总入口——从模型输出 pred_str 中抠出最终答案。
# 分派顺序（命中即止）：
#   1) 选择题数据集（mmlu_stem/sat_math/aqua/gaokao2023）直接用
#      choice_answer_clean 清理出选项字母；
#   2) Minerva 风格标记 "final answer is $...$. I hope"：取两标记之间内容；
#   3) "boxed"：取最后一个 boxed 后的花括号配对内容（栈计数法，同 find_box）；
#   4) 英文标记 "he answer is"（故意少写首字母 t，可同时命中
#      "the answer is" 和 "The answer is" 两种大小写开头）取后面部分；
#   5) "final answer is" 同上；
#   6) 中文标记 "答案是"：取其后到空行为止的内容（中文 few-shot 场景）；
#   7) 都没有：use_last_number=True 时用正则取全文最后一个数字兜底。
# 之后统一清理：选择题数据集再抽一次选项字母；删除换行与缩进；
# 去掉开头冒号、结尾句点/斜杠；最后 strip_string 归一化
# （carp_en、minerva_math 两个数据集跳过单位删除）。
# 输入：pred_str 模型输出、data_name 数据集名、use_last_number 开关。
# 输出：抽取并归一化后的答案字符串（可能为空串）。
# ----------------------------------------------------------------------
def extract_answer(pred_str, data_name, use_last_number=True):
    # 先删除西里尔字母片段 "ки"（\u043a\u0438 是它的 Unicode 转义写法）：
    # 部分模型输出会混入这个噪声词，会影响后续的模式匹配。
    pred_str = pred_str.replace("\u043a\u0438", "")
    if data_name in ["mmlu_stem", "sat_math", "aqua", "gaokao2023"]:
        # TODO check multiple choice
        return choice_answer_clean(pred_str)

    # Minerva（Google 数学模型）提示词约定的答案标记：
    # "final answer is $...$. I hope it is correct."，取两个标记之间的内容。
    if "final answer is $" in pred_str and "$. I hope" in pred_str:
        # minerva_math
        tmp = pred_str.split("final answer is $", 1)[1]
        pred = tmp.split("$. I hope", 1)[0].strip()
    # \boxed{...} 抽取：按 "boxed" 切分取最后一段，用栈计数做花括号配对
    # （遇 { 加 1、遇 } 减 1，减到 0 即闭合），完整保留嵌套内容。
    elif "boxed" in pred_str:
        ans = pred_str.split("boxed")[-1]
        if len(ans) == 0:
            return ""
        elif ans[0] == "{":
            stack = 1
            a = ""
            for c in ans[1:]:
                if c == "{":
                    stack += 1
                    a += c
                elif c == "}":
                    stack -= 1
                    if stack == 0:
                        break
                    a += c
                else:
                    a += c
        else:
            a = ans.split("$")[0].strip()
        pred = a
    # "he answer is" 可同时命中 "the answer is" 与 "The answer is"
    # （故意少写首字母 t，兼容大小写两种开头）。
    elif "he answer is" in pred_str:
        pred = pred_str.split("he answer is")[-1].strip()
    elif "final answer is" in pred_str:
        pred = pred_str.split("final answer is")[-1].strip()
    # 中文 few-shot 标记："答案是"，取其后到第一个空行（\n\n）为止的内容。
    elif "答案是" in pred_str:
        # Handle Chinese few-shot multiple choice problem answer extraction
        pred = pred_str.split("答案是")[1].strip().split("\n\n")[0].strip()
    # 兜底策略：全文找数字取最后一个。正则 -?\d*\.?\d+ 匹配"可选负号 +
    # 可选整数部分 + 可选小数点和小数部分"；查找前先删掉千分位逗号，
    # 避免 "1,234" 被拆成两个数字。
    else:  # use the last number
        if use_last_number:
            pattern = "-?\d*\.?\d+"
            pred = re.findall(pattern, pred_str.replace(",", ""))
            if len(pred) >= 1:
                pred = pred[-1]
            else:
                pred = ""
        else:
            pred = ""

    # choice answer
    # 选择题数据集的二次清理：从抽取结果里再找"孤立的"选项字母
    # （\b 单词边界正则，取最后一个候选）；找不到就退化为
    # 去掉首尾空白和句点的整段文本。
    if (
        data_name in ["sat_math", "aqua"]
        or "mmlu" in data_name
    ):
        tmp = re.findall(r"\b(A|B|C|D|E)\b", pred.upper())
        if tmp:
            pred = tmp[-1]
        else:
            pred = pred.strip().strip(".")

    # multiple line
    # 删除换行及其后的缩进空白（答案不应跨行）；
    # 再去掉开头冒号、结尾句点和斜杠等残留标点。
    # pred = pred.split("\n")[0]
    pred = re.sub(r"\n\s*", "", pred)
    if pred != "" and pred[0] == ":":
        pred = pred[1:]
    if pred != "" and pred[-1] == ".":
        pred = pred[:-1]
    if pred != "" and pred[-1] == "/":
        pred = pred[:-1]
    # 最后做统一归一化；carp_en 和 minerva_math 的答案可能本身携带
    # 单位语义，跳过单位词删除（skip_unit=True）以免误伤。
    pred = strip_string(pred, skip_unit=data_name in ["carp_en", "minerva_math"])
    return pred


# 归一化豁免名单：这两个数据集的标准答案不做 strip_string 清洗
# （只统一不等号写法），见 parse_ground_truth 末尾的后处理分支。
STRIP_EXCEPTIONS = ["carp_en", "minerva_math"]


# ----------------------------------------------------------------------
# parse_ground_truth：按数据集解析"标准答案"。
# 背景：不同基准数据集存放答案的字段名和格式各不相同——有的给完整解答
# 过程（需要再抽一次答案），有的直接给最终值，有的用 "####" 分隔过程与
# 答案（GSM8K），有的是选择题下标（MMLU）。本函数用一长串 if/elif 把
# 各数据集统一成二元组 (gt_cot 参考解题过程, gt_ans 标准答案)。
# 特例：example 里若已带 "gt_cot" 和 "gt" 字段（预处理过的数据）则直接
# 使用；math 数据集的 gt_cot 是完整解答，需再跑一次 extract_answer。
# 末尾统一后处理：gt_cot 转字符串去空白；非豁免数据集的答案做
# strip_string 归一化，豁免数据集（STRIP_EXCEPTIONS）只把 \neq/\leq/\geq
# 统一成短写法。
# 输入：example 单条样本字典、data_name 数据集名。
# 输出：(gt_cot, gt_ans)；不认识的数据集抛 NotImplementedError。
# ----------------------------------------------------------------------
def parse_ground_truth(example: Dict[str, Any], data_name):
    # 预处理过的数据：gt_cot/gt 字段已就绪；math 数据集的 gt_cot 是
    # 完整解答文本，仍需从中抽取最终答案；豁免数据集直接用原值。
    if "gt_cot" in example and "gt" in example:
        if data_name in ["math"]:
            gt_ans = extract_answer(example["gt_cot"], data_name)
        elif data_name in STRIP_EXCEPTIONS:
            gt_ans = example["gt"]
        else:
            gt_ans = strip_string(example["gt"])
        return example["gt_cot"], gt_ans

    # parse ground truth
    if data_name in ["math", "minerva_math", "math500"]:
        gt_cot = example["solution"]
        gt_ans = extract_answer(gt_cot, data_name)
    elif data_name in ["math8k"]:
        gt_cot = example["answer"] # it is nothing
        gt_ans = example["answer"]
    elif "NuminaMath" in data_name:
        gt_cot = example["solution"]
        gt_ans = extract_answer(gt_cot, data_name)
    # GSM8K（小学数学应用题）：answer 字段格式为 "解题过程 #### 最终数字"，
    # 按 "####" 一刀切成过程与答案两部分。
    elif data_name == "gsm8k":
        gt_cot, gt_ans = example["answer"].split("####")
    elif data_name == "svamp":
        gt_cot, gt_ans = example["Equation"], example["Answer"]
    elif data_name == "asdiv":
        gt_cot = example["formula"]
        gt_ans = re.sub(r"\(.*?\)", "", example["answer"])
    elif data_name == "mawps":
        gt_cot, gt_ans = None, example["target"]
    # TabMWP（表格数学题）：数值型答案要转成 float——
    # 分数 "a/b" 做除法、千分位逗号删掉、百分数除以 100。
    elif data_name == "tabmwp":
        gt_cot = example["solution"]
        gt_ans = example["answer"]
        if example["ans_type"] in ["integer_number", "decimal_number"]:
            if "/" in gt_ans:
                gt_ans = int(gt_ans.split("/")[0]) / int(gt_ans.split("/")[1])
            elif "," in gt_ans:
                gt_ans = float(gt_ans.replace(",", ""))
            elif "%" in gt_ans:
                gt_ans = float(gt_ans.split("%")[0]) / 100
            else:
                gt_ans = float(gt_ans)
    elif data_name == "carp_en":
        gt_cot, gt_ans = example["steps"], example["answer"]
    # MMLU（大规模选择题基准）：answer 字段是 0~3 的数字下标，
    # 用 "ABCD"[下标] 映射回选项字母。
    elif data_name == "mmlu_stem":
        abcd = "ABCD"
        gt_cot, gt_ans = None, abcd[example["answer"]]
    elif data_name == "sat_math":
        gt_cot, gt_ans = None, example["Answer"]
    elif data_name == "aqua":
        gt_cot, gt_ans = None, example["correct"]
    elif data_name in ["gaokao2023en", "college_math", "gaokao_math_cloze"]:
        gt_cot, gt_ans = None, example["answer"].replace("$", "").strip()
    elif data_name == "gaokao_math_qa":
        gt_cot, gt_ans = None, example["label"]
    elif data_name in ["gaokao2024_mix", "cn_middle_school"]:
        if len(example["choice_answer"]) > 0:
            gt_cot, gt_ans = None, example["choice_answer"]
        else:
            gt_cot, gt_ans = None, example["answer"]
    elif data_name == "olympiadbench":
        gt_cot, gt_ans = None, example["final_answer"][0].strip("$")
    elif data_name in [
        "aime24",
        "aime25",
        "amc23",
        "cmath",
        "gaokao2024_I",
        "gaokao2024_II",
        "imo2024",
    ]:
        gt_cot, gt_ans = None, example["answer"]
    else:
        raise NotImplementedError(f"`{data_name}`")
    # post process
    gt_cot = str(gt_cot).strip()
    if data_name not in STRIP_EXCEPTIONS:
        gt_ans = strip_string(gt_ans, skip_unit=data_name == "carp_en")
    else:
        gt_ans = (
            gt_ans.replace("\\neq", "\\ne")
            .replace("\\leq", "\\le")
            .replace("\\geq", "\\ge")
        )
    return gt_cot, gt_ans


# ----------------------------------------------------------------------
# parse_question：按数据集拼接"题面文本"（喂给模型的完整题目）。
# 不同数据集的题目字段与选项格式差异很大：
#   - asdiv/svamp：题干 body 与问题 question 拼在一起；
#   - tabmwp：表格 + 问题 + 选项；
#   - mmlu_stem/sat_math/aqua/gaokao_math_qa：把选项统一整理成
#     "(A) xxx (B) xxx" 的形式附在题干后（"Answer Choices:" 行）；
#   - 其余数据集按 question/problem/Question/input 的字段优先级取值。
# 末尾还会查看标准答案：若是 true/false 或 yes/no，在题面后追加
# "(True or False)"/"(Yes or No)" 提示，明确告诉模型这是判断题。
# 输入：example 单条样本、data_name 数据集名。输出：题面字符串。
# ----------------------------------------------------------------------
def parse_question(example, data_name):
    question = ""
    if data_name == "asdiv":
        question = f"{example['body'].strip()} {example['question'].strip()}"
    elif data_name == "svamp":
        body = example["Body"].strip()
        if not body.endswith("."):
            body = body + "."
        question = f'{body} {example["Question"].strip()}'
    elif data_name == "tabmwp":
        title_str = (
            f'regarding "{example["table_title"]}" ' if example["table_title"] else ""
        )
        question = f"Read the following table {title_str}and answer a question:\n"
        question += f'{example["table"]}\n{example["question"]}'
        if example["choices"]:
            question += (
                f' Please select from the following options: {example["choices"]}'
            )
    elif data_name == "carp_en":
        question = example["content"]
    elif data_name == "mmlu_stem":
        options = example["choices"]
        assert len(options) == 4
        for i, (label, option) in enumerate(zip("ABCD", options)):
            options[i] = f"({label}) {str(option).strip()}"
        options = " ".join(options)
        # question = f"{example['question'].strip()}\nWhat of the following is the right choice? Explain your answer.\n{options}"
        question = f"{example['question'].strip()}\nAnswer Choices: {options}"
    elif data_name == "sat_math":
        options = example["options"].strip()
        assert "A" == options[0]
        options = "(" + options
        for ch in "BCD":
            if f" {ch}) " in options:
                options = regex.sub(f" {ch}\) ", f" ({ch}) ", options)
        # question = f"{example['question'].strip()}\nWhat of the following is the right choice? Explain your answer.\n{options.strip()}"
        question = f"{example['question'].strip()}\nAnswer Choices: {options}"
    elif "aqua" in data_name:
        options = example["options"]
        choice = "(" + "(".join(options)
        choice = choice.replace("(", " (").replace(")", ") ").strip()
        choice = "\nAnswer Choices: " + choice
        question = example["question"].strip() + choice
    elif data_name == "gaokao_math_qa":
        options_dict = example["options"]
        options = []
        for key in options_dict:
            options.append(f"({key}) {options_dict[key]}")
        options = " ".join(options)
        question = f"{example['question'].strip()}\n选项: {options}"
    else:
        for key in ["question", "problem", "Question", "input"]:
            if key in example:
                question = example[key]
                break
    # assert question != ""
    # Yes or No question
    # 判断题提示：解析标准答案，若是 true/false 或 yes/no，
    # 在题面末尾追加作答格式说明，让模型知道要用判断句回答。
    _, gt_ans = parse_ground_truth(example, data_name)
    if isinstance(gt_ans, str):
        gt_lower = gt_ans.lower()
        if gt_lower in ["true", "false"]:
            question += " (True or False)"
        if gt_lower in ["yes", "no"]:
            question += " (Yes or No)"
    return question.strip()


# ----------------------------------------------------------------------
# run_execute：把模型输出转成"最终预测答案"的调度函数。
# 三种模式：
#   - prompt_type 含 "program_only"：模型输出本身就是程序执行结果文本，
#     用 extract_program_output（来自 utils.py）提取打印内容；
#   - prompt_type 是 "pot"/"pal"（Program-of-Thought / Program-Aided
#     Language model，即"让模型写 Python 代码解题"的提示方式）且
#     execute=True：用 extract_program 抽出代码，交给 executor
#     （PythonExecutor，见 python_executor.py）在子进程沙箱里执行，
#     返回值 prediction 是执行结果、report 是执行报告；
#   - 其余（普通文本推理）：直接用 extract_answer 从文本抽答案。
# 最后统一 strip_string 归一化（carp_en、minerva_math 跳过单位删除）。
# 输入：executor 代码执行器、result 模型输出、prompt_type 提示类型、
#   data_name 数据集名、execute 是否真的执行代码。
# 输出：(prediction 预测答案, report 执行报告)；
#   result 为空或为 "error" 时返回 (None, None)。
# ----------------------------------------------------------------------
def run_execute(executor, result, prompt_type, data_name, execute=False):
    if not result or result == "error":
        return None, None
    report = None

    if "program_only" in prompt_type:
        prediction = extract_program_output(result)
    elif prompt_type in ["pot", "pal"] and execute:
        code = extract_program(result)
        prediction, report = executor.apply(code)
    else:
        prediction = extract_answer(result, data_name)

    # prediction = strip_string(prediction, skip_unit=data_name == "carp_en")
    prediction = strip_string(prediction, skip_unit=data_name in STRIP_EXCEPTIONS)
    return prediction, report


# _test_extract_answer：手工测试函数（开发调试用，不参与评测流程）。
# 用一段"复读机式"（不断重复同一句话、且 \boxed 未闭合）的模型输出
# 测试 extract_answer 的健壮性，并测试 choice_answer_clean 对含 LaTeX
# 杂符文本（"\mathrm{(D)\}1,008,016"）的清理效果。
# 注意：函数体内含一个三引号多行字符串（测试样例文本），
# 不要在字符串内部添加任何内容。
def _test_extract_answer():
    text = """
This is still not equal to $0$, so we must have made another mistake.

When we subtracted $7$ from $\frac{386}{64}$, we should have subtracted $7 \cdot 64$ from $386$, not the other way around. Let's correct that:

\[\frac{386}{64} - 7 = \frac{386}{64} - \frac{7 \cdot 64}{1 \cdot 64} = \frac{386 - 448}{64} = \frac{-62}{64}.\]

This is still not equal to $0$, so we must have made another mistake.

When we subtracted $7$ from $\frac{386}{64}$, we should have subtracted $7 \cdot 64$ from $386$, not the other way around. Let's correct that:

\[\frac{386}{64}
"""
    print(extract_answer(text, "math-oai", use_last_number=False))
    print(choice_answer_clean("\mathrm{(D)\}1,008,016"))
    # should output a dict


# 只有直接运行本文件（python parser.py）而不是被 import 时，才执行测试。
if __name__ == "__main__":
    _test_extract_answer()
