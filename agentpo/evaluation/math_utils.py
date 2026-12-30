"""数学评测的"答案比对"工具集（本文件的真实功能）。

【这个文件是干什么的】
在 AgentPO 的数学基准评测里，模型对每道题会输出一段自由文本，而标准答案
（label）通常是 LaTeX 数学式或数字，比如 "\\frac{1}{2}"、"15"、"2\\sqrt{3}"。
两边"写法不同但数学上相等"的情况非常多（0.5 vs 1/2、\\dfrac vs \\frac、
带不带 $ 符号……），不能简单做字符串全等比较。本文件负责回答一个问题：
"模型的答案和标准答案在数学上到底等不相等？"——相等就算这道题做对了，
这个对错正是评测打分（以及训练时奖励信号）的依据。

【主要函数一览】
  compare_numerical_ans   纯数值比较（处理逗号/美元符/百分号后比大小）
  my_parse_latex          把 LaTeX 字符串解析成 SymPy 符号表达式
  is_number               判断字符串是不是数字
  percentage_to_fraction  把文本里的百分数改写成小数
  clean_expr_str          把五花八门的写法归一化成标准 LaTeX
  parse_latex_answer      清洗 + 解析一步到位（失败返回 None）
  my_equals / is_expr_equal  符号层面的"相等"判断
  compare_ans             总入口：字符串比较 -> 符号比较 -> 数字兜底（带 5 秒超时）
  vote                    多数投票（注意：有 bug，见该函数处说明）
  contains_number / rough_compare_ans  从整段生成文本里粗找答案的兜底方案

【名词解释】
  LaTeX：数学公式的排版写法，如 \\frac{1}{2} 表示二分之一；
  SymPy：Python 的符号数学库，能把公式变成可化简、可判等的计算对象；
  parse_latex：SymPy 提供的"LaTeX 文本 -> 符号表达式"解析器。

【使用情况】当前仓库里没有其他文件 import 本模块，属于可独立运行的
工具/实验代码（文件末尾自带 __main__ 演示）。
"""
# 下面这批导入中，re（正则表达式）是真正用到的核心；time、os、json、random、
# string、Enum、tqdm、OrderedDict、dataclasses、pandas 在本文件里均未被实际
# 使用（疑似从别处拷贝遗留，只报告不修改）。
import re
import time
import os
import json
import random
import string
from enum import Enum, auto
from tqdm import tqdm
from collections import OrderedDict
import dataclasses
import pandas as pd
# timeout_decorator：给函数加"最长执行时间"的装饰器，超时即中断（见 compare_ans）。
# mpmath：高精度数学库（SymPy 的数值计算后端），这里 import 了但并未直接使用。
import timeout_decorator
import mpmath
# SymPy：符号数学库，本文件的核心依赖；sp 是它的惯用别名。
import sympy as sp
# parse_latex：把 LaTeX 字符串解析成 SymPy 表达式（依赖 antlr 运行时等外部组件）。
from sympy.parsing.latex import parse_latex
# 疑似问题（只报告不修改）：下一行重复 import 了 sympy as sp。
import sympy as sp
# 以下 simplify/latex/Relational/solvify/reduce_inequalities/parse_expr 等导入
# 在当前代码里均未被实际使用，属于历史遗留。
from sympy import simplify
from sympy.printing import latex
from sympy.core.relational import Relational
from sympy.solvers.solveset import solvify
from sympy.solvers.inequalities import reduce_inequalities
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication,
)


def compare_numerical_ans(ans_p, ans_l):
    """纯数值比较：把两个"看起来像数字的字符串"转成浮点数后比大小。

    输入：ans_p（prediction，模型预测答案）、ans_l（label，标准答案），均应为字符串。
    输出：True 表示两数之差的绝对值小于 1e-3（近似相等），否则 False。
    为什么需要：很多数学题答案就是数字，但模型可能输出 "1,000"、"$5"、"50%"
    这类带格式的写法；先剥掉逗号/美元符、把百分号换算成小数，再按浮点比较，
    并用 1e-3 的容差吸收四舍五入带来的微小误差。
    注意（疑似问题，只报告不修改）：任一参数若不是字符串（比如 ans_l 传了
    float），会在 .replace 处抛 AttributeError，函数没有捕获这种异常。
    """
    # 预测答案缺失（None）直接判错。
    if ans_p is None:
        return False
    # 去掉千分位逗号和货币符号："1,000" -> "1000"，"$5" -> "5"。
    ans_p = ans_p.replace(",", "").replace("$", "")
    ans_l = ans_l.replace(",", "").replace("$", "")
    try:
        # "50%" -> 0.5：rstrip("%") 去掉末尾百分号，再除以 100。
        if ans_p.endswith("%"):
            ans_p = float(ans_p.rstrip("%")) / 100
        # 字符串统一转成 float；任何转换失败（比如答案根本不是数字）都判"不相等"。
        if isinstance(ans_p, str):
            ans_p = float(ans_p)
        if isinstance(ans_l, str):
            ans_l = float(ans_l)
    except Exception as e:
        return False
    # 容差比较：差距小于 0.001 视为相等。
    return abs(ans_p - float(ans_l)) < 1e-3


def my_parse_latex(expr_str):
    """把 LaTeX 字符串解析成 SymPy 符号表达式（带三处针对性修补）。

    输入：expr_str，已清洗过的 LaTeX 文本，如 "\\frac{1}{2}"。
    输出：SymPy 表达式对象——之后可以做化简、判等、代入等符号运算。
    为什么要修补：SymPy 的 parse_latex 对一些常见写法支持不好——
      1) 不认识 \\dfrac（论文排版常用的"显示模式分数"），先统一替换成 \\frac；
      2) 会把 \\pi 解析成普通符号 "pi" 而不是圆周率常数，这里替换回 sp.pi；
      3) 会把虚数单位 i 解析成普通符号，这里替换成 sp.I（SymPy 的虚数单位）。
    """
    # \\dfrac 与 \\frac 数学含义相同，统一写法以降低解析失败率。
    expr_str = expr_str.replace("dfrac", "frac")
    expr = parse_latex(expr_str)
    # 原文出现 \\pi 时，把被误解析成普通符号的 "pi" 换回真正的圆周率常数。
    if "\\pi" in expr_str:
        expr = expr.subs({sp.Symbol("pi"): sp.pi})
    # 把普通符号 i 换成虚数单位 I（应对复数答案，如 "2+3i"）。
    expr = expr.subs({sp.Symbol("i"): sp.I})
    return expr


def is_number(element: str) -> bool:
    """判断一个字符串能否被解释成数字。

    做法：去掉所有空格后尝试 float() 转换，成功即返回 True。
    float() 认识的写法都算数字：如 "3"、"-2.5"、"1e6"，也包括 "inf"、"nan"。
    注意：传入 None 会在 .replace 处抛 AttributeError（只报告不修改），
    调用方需保证传的是字符串。
    """
    try:
        float(element.replace(" ", ""))
        return True
    except ValueError:
        return False


def percentage_to_fraction(text):
    """把文本里所有百分数改写成小数形式，如 "50%" -> "0.5"、"12.5%" -> "0.125"。

    输入/输出：都是字符串。
    为什么：百分数和小数是同一数值的不同写法，统一成小数之后才好做数值比较。
    （当前文件内没有函数调用它，属于备用工具。）
    """
    # 正则含义：一段数字（可带小数部分）后面紧跟百分号，如 "50%"、"12.5%"。
    pattern = r"(\d+(\.\d+)?%)"
    # 注意：re.findall 对"带捕获组"的模式返回的是分组内容元组，
    # 所以下面要用 match[0] 取到完整的百分数字符串。
    matches = re.findall(pattern, text)
    for match in matches:
        percentage_str = match[0]
        # 去掉 "%" 转成浮点数再除以 100："12.5%" -> 0.125。
        percentage = float(percentage_str.strip("%")) / 100
        fraction = str(percentage)
        # 用换算后的小数字符串替换原文里的百分数写法。
        text = text.replace(percentage_str, fraction)
    return text


def clean_expr_str(expr_str):
    """答案字符串"清洗归一化"：把模型/数据集里五花八门的数学写法，统一成
    SymPy parse_latex 能解析的标准 LaTeX 形式。

    输入：原始答案字符串（可能混着 $、%、空格、Python 风格运算符等杂质）。
    输出：清洗后的 LaTeX 风格字符串。
    为什么需要：同一个数学含义可能写成 "0.5"、"\\frac{1}{2}"、"$\\dfrac{1}{2}$"、
    "2**3"、"x != 1" 等等；不先统一格式，后面的解析和判等就无从谈起。
    """
    # 第一段：链式 replace 做"字符级"替换，逐条含义——
    #   " . "/". " -> "."：修掉小数点周围的多余空格（"3 . 5" -> "3.5"）；
    #   "**" -> "^"：Python 的乘方写法换成 LaTeX 的 ^（必须先于 * 的替换）；
    #   "\\pm" -> ""：去掉正负号（这类答案本身有歧义，直接丢弃该符号）；
    #   "*" -> "\\times "：剩下的单个星号按"乘法"处理，换成 LaTeX 乘号；
    #   "\\\\" -> "\\"：连续双反斜杠归一成单反斜杠；
    #   "\\ne "/"!="/"≠" -> "\\neq"、">=" -> "\\ge"、"<=" -> "\\le"：不等号统一；
    #   dfrac/tfrac -> frac：各种分数命令统一成 \\frac；
    #   去掉 $、\\$、%、\\%、\\!（LaTeX 负间距符）等装饰性符号；
    #   "^\\circ" -> "\\times \\pi / 180"：把角度制的"度"换算成弧度表达式；
    #   "//" -> "/"：双斜杠除法归一；去掉双引号。
    expr_str = (
        expr_str.replace(" . ", ".")
        .replace(". ", ".")
        .replace("**", "^")
        .replace("\\pm", "")
        .replace("*", "\\times ")
        .replace("\\\\", "\\")
        .replace("\\ne ", "\\neq ")
        .replace("!=", "\\neq")
        .replace(">=", "\\ge")
        .replace("<=", "\\le")
        .replace("≠", "\\neq")
        .replace("dfrac", "frac")
        .replace("tfrac", "frac")
        .replace("\\$", "")
        .replace("$", "")
        .replace("\\%", "")
        .replace("%", "")
        .replace("\\!", "")
        .replace("^\circ", "\\times \\pi / 180")
        .replace("//", "/")
        .replace('"', "")
        # .replace(",", "") # TODO
    )
    # 第二段：用正则表达式（re.sub：按模式批量改写字符串，\\1/\\2 是"第 1/2 个
    # 捕获组"的占位符）修补"缺花括号"的 LaTeX 写法。逐条含义——
    #   多个连续反斜杠压成一个；
    #   ^(3) -> ^{3}：乘方带圆括号时换成花括号（LaTeX 只认 ^{...}）；
    #   \\frac12 / \\frac 1 23 / \\frac{1}2 / \\frac1{2} -> \\frac{1}{23} 等：
    #     给"裸数字"的分子分母补花括号（四条正则分别覆盖不同的残缺组合）；
    #   \\log_28 -> \\log_{2}{8}：对数的底数与真数补花括号；
    #   \\sqrt3、sqrt(3)、" sqrt" -> \\sqrt{3}：根号写法归一（含漏写反斜杠的情况）；
    #   去掉 \\left、\\right、\\right.：这些只是"括号自动伸缩"的排版指令，
    #     不改变数学含义，parse_latex 有时反而会被它们卡住。
    # expr_str = re.sub(r"\^\s(.*)", r"\^\s{\1}", expr_str)
    expr_str = re.sub(r"\\+", r"\\", expr_str)
    expr_str = re.sub(r"\^\s?\((.*?)\)", r"^{\1}", expr_str)
    expr_str = re.sub(r"\\frac\s?(\d)\s?(\d+)", r"\\frac{\1}{\2}", expr_str)
    expr_str = re.sub(r"\\log_\s?(\d)\s?(\d+)", r"\\log_{\1}{\2}", expr_str)
    expr_str = re.sub(r"\\frac\s?{(.*?)}\s?(\d)", r"\\frac{\1}{\2}", expr_str)
    expr_str = re.sub(r"\\frac\s?(\d)\s?{(.*?)}", r"\\frac{\1}{\2}", expr_str)
    expr_str = re.sub(r"\\sqrt\s?(\d)", r"\\sqrt{\1}", expr_str)
    expr_str = re.sub(r"sqrt\s?\((\d+)\)", r"\\sqrt{\1}", expr_str)
    expr_str = re.sub(r"sqrt\s?\((.*?)\)", r"\\sqrt{\1}", expr_str)
    expr_str = expr_str.replace(" sqrt", "\\sqrt")
    expr_str = (
        expr_str.replace("\\left", "").replace("\\right.", "").replace("\\right", "")
    )
    return expr_str


def parse_latex_answer(sample):
    """"清洗 + 解析"一步到位：原始答案字符串 -> SymPy 表达式；失败返回 None。

    输入：sample，答案字符串（也容忍 int/float，会先转成字符串）。
    输出：SymPy 表达式对象；若解析过程抛出任何异常，打印 "[parse failed]"
    并返回 None——上层 compare_ans 见到 None 就判"不相等"。
    为什么用裸 except：parse_latex 可能抛出的异常种类繁多（LaTeX 语法错误、
    antlr 运行时错误等），统一兜底最省事；但这样也会把真正的程序 bug 一并
    吞掉（只报告不修改）。
    """
    # 数字类型先转成字符串，保证后面的 replace/正则处理都能进行。
    if isinstance(sample, int) or isinstance(sample, float):
        sample = str(sample)
    #     return sample
    # 先做格式清洗（见 clean_expr_str），再解析成符号表达式（见 my_parse_latex）。
    sample = clean_expr_str(sample)
    try:
        expr = my_parse_latex(sample)
    except:
        print("[parse failed]", sample)
        return None
    return expr


def my_equals(ans_p, ans_l):
    """对 SymPy 的 .equals() 做一层薄封装：符号级判等。

    .equals() 会尝试代数化简、必要时代入随机数值验证，能识别
    "\\frac{1}{2}" 与 "0.5"、"\\sqrt{4}" 与 "2" 这类"形式不同但值相等"的情况。
    代价是可能很慢甚至不收敛——所以外层 compare_ans 加了 5 秒超时保护。
    返回值：True/False/None（SymPy 判不出来时返回 None，因此调用处常再套 bool()）。
    """
    return ans_p.equals(ans_l)


def is_expr_equal(ans_p, ans_l, is_strict=False):
    """判断两个 SymPy 表达式是否"数学相等"，内置多条从严到宽的判定规则。

    输入：ans_p（预测答案）、ans_l（标准答案），一般都已解析成 SymPy 对象；
    is_strict=True 时意图是跳过"方程 vs 数字"的宽松规则（但实现有瑕疵，见下）。
    输出：True/False。
    判定顺序：
      1) 任一方为 None -> False；标准答案若仍是普通字符串 -> 退化成字符串全等；
      2) 一方是方程 sp.Eq（如 "x = 3"）、另一方是纯数字 3 -> 比较方程右侧与数字；
      3) 两边自由符号（未知数）集合不同 -> False；
      4) 结构完全相同（SymPy 的 ==）-> True；
      5) 标准答案是关系式（Relational，如 "x > 2"）：关系类型相同且左右两侧
         分别相等 -> True；
      6) 最后兜底：my_equals 符号级判等，异常则 False。
    """
    def is_equ_num_equal(equation, number):
        """子规则：一边是"x = 数值"型方程、另一边是纯数值时，比较方程右侧与该数值。

        例如预测答案 "x = 3"、标准答案 "3"，应判为相等。
        前提：equation 是 sp.Eq 且右侧（rhs）是数字、number 也是数字；
        判等优先用 my_equals，出异常就退化成 == 精确比较。
        前提不满足时隐式返回 None（调用处按"假值"处理，即本规则不适用）。
        """
        if (
            isinstance(equation, sp.Eq)
            # and isinstance(equation.lhs, sp.Symbol)
            and equation.rhs.is_number
            and number.is_number
        ):
            try:
                ret = my_equals(equation.rhs, number)
                return bool(ret)
            except:
                return equation.rhs == number

    # 规则 1：任何一方解析失败（None）直接判错。
    if ans_p is None or ans_l is None:
        return False
    # 规则 1b：标准答案没被解析成 SymPy 对象（仍是字符串）时，只能做字符串全等。
    if isinstance(ans_l, str):
        return ans_p == ans_l

    # 规则 2："方程 vs 数字"宽松匹配（两个方向各试一次）。
    # 疑似问题（只报告不修改）：and/or 没加括号，按 Python 优先级实际等价于
    # "(not is_strict and is_equ_num_equal(ans_l, ans_p)) or is_equ_num_equal(ans_p, ans_l)"，
    # 即 is_strict=True 时第二个方向依然生效，与"严格模式"的意图不符。
    if (
        not is_strict
        and is_equ_num_equal(ans_l, ans_p)
        or is_equ_num_equal(ans_p, ans_l)
    ):
        return True

    # 规则 3：自由符号（未知数）集合必须一致（如两边都只含 x），否则不可能相等。
    if ans_p.free_symbols != ans_l.free_symbols:
        return False

    # 规则 4：结构级全等——SymPy 的 == 要求"表达式树完全相同"，是最快的一条路径。
    if ans_p == ans_l:
        return True

    # 规则 5：标准答案是关系式（不等式/等式，Relational 家族，如 "x > 2"）时，
    # 要求两边"关系类型完全相同"（如都是 StrictGreaterThan）且左右两侧分别相等。
    # 取不到 lhs/rhs 属性等情况会抛异常，打印日志后继续走最终兜底。
    if isinstance(ans_l, sp.core.relational.Relational):
        try:
            if (
                type(ans_l) == type(ans_p)
                and my_equals(ans_p.lhs, ans_l.lhs)
                and my_equals(ans_p.rhs, ans_l.rhs)
            ):
                return True
        except Exception as e:
            print(ans_p, ans_l, e)
    # 规则 6：最终兜底——SymPy 符号级判等。my_equals 可能返回 None（判不出来），
    # 用 bool() 把 None 归为 False；抛异常也一律归为 False。
    try:
        ret = my_equals(ans_p, ans_l)
        return bool(ret)
    except:
        return False


# 下面是旧版 compare_ans 被整段注释掉的残骸：逻辑与现行版本几乎相同，只是少了
# "抠出最后一个数字再比"的兜底步骤。保留仅作历史参考，不要取消注释
# （否则会与后面的新版 compare_ans 重名，把新版覆盖掉）。
# @timeout_decorator.timeout(5)
# def compare_ans(ans_p_str, ans_l_str, is_strict=False):
#     ans_p_str = clean_expr_str(ans_p_str)
#     ans_p_str = ans_p_str.replace(",", "").replace("$", "")
#     ans_l_str = clean_expr_str(ans_l_str)
#     ans_l_str = ans_l_str.replace(",", "").replace("$", "")
#     if ans_p_str is None:
#         return False
#     if ans_p_str.replace(" ", "") == ans_l_str.replace(" ", ""):
#         return True
#     ans_p = parse_latex_answer(ans_p_str)
#     if ans_p is None:
#         return False
#     ans_l = parse_latex_answer(ans_l_str)
#     if ans_l is None:
#         return False
#     return is_expr_equal(ans_p, ans_l, is_strict=is_strict)


def extract_answer_number(sentence: str) -> float:
    """从一段文字里抠出"最后一个数字"，作为猜测的最终答案。

    做法：去掉千分位逗号后，用正则找出所有形如"可选负号 + 整数 + 可选小数
    部分"（如 "-3"、"2.5"）的片段，返回最后一个。约定俗成：解题文本通常把
    最终答案写在结尾附近。
    输出类型说明（疑似问题，只报告不修改）：类型标注写的是 -> float，
    实际返回的是"字符串"；一个数字都没找到时返回空字符串 ""。
    """
    sentence = sentence.replace(",", "")
    pred = [s for s in re.findall(r"-?\d+\.?\d*", sentence)]
    if not pred:
        return ""
    return pred[-1]


# ----------------------------------------------------------------------------
# compare_ans：整个评测判分的"总入口"。上游打分逻辑把"模型答案字符串"和
# "标准答案字符串"交给它，得到 True（答对）/ False（答错）。
# 装饰器 @timeout_decorator.timeout(5) 给函数整体加 5 秒时限，防止 SymPy 判等
# 在个别病态表达式上卡死，拖垮整场评测。
# 疑似问题（只报告不修改）：timeout_decorator 默认靠 Unix 的 SIGALRM 信号实现，
# Windows 上没有该信号，装饰阶段就会报错——在 Windows 直接 import 本文件可能失败。
# ----------------------------------------------------------------------------
@timeout_decorator.timeout(5)
def compare_ans(ans_p_str, ans_l_str, is_strict=False):
    """比较"模型答案"与"标准答案"是否相等（字符串 -> 符号 -> 数字，三级兜底）。

    输入：ans_p_str（预测答案字符串）、ans_l_str（标准答案字符串）、
    is_strict（是否禁用 is_expr_equal 里的宽松规则）。
    输出：True（判为相等/答对）或 False（判为不等/答错）。
    判定流程：
      1) 双方先做 clean_expr_str 清洗，并去掉逗号/美元符；
      2) 忽略空格后字符串全等 -> True（最快路径，覆盖大量简单数字答案）；
      3) 双方解析成 SymPy 表达式，任一解析失败 -> False；
      4) is_expr_equal 符号判等 -> True；
      5) 兜底：从预测串里抠出"最后一个数字"再与标准答案判等
         （应对"答案是 15。"这类带叙述文字的输出；源码 TODO 也承认此法不总合适）。
    """
    ans_p_str = clean_expr_str(ans_p_str)
    # 第 1 步收尾：再剥掉千分位逗号与美元符号。
    ans_p_str = ans_p_str.replace(",", "").replace("$", "")
    ans_l_str = clean_expr_str(ans_l_str)
    ans_l_str = ans_l_str.replace(",", "").replace("$", "")
    # 疑似死代码（只报告不修改）：clean_expr_str 必然返回字符串，ans_p_str
    # 走到这里不可能是 None，此判断永远为假。
    if ans_p_str is None:
        return False
    # 第 2 步：忽略所有空格后字符串全等，直接判对（无需动用昂贵的符号计算）。
    if ans_p_str.replace(" ", "") == ans_l_str.replace(" ", ""):
        return True
    # 第 3 步：双方解析成 SymPy 表达式；任何一方解析不出来就判错。
    ans_p = parse_latex_answer(ans_p_str)
    if ans_p is None:
        return False
    ans_l = parse_latex_answer(ans_l_str)
    if ans_l is None:
        return False
    # 第 4 步：符号级判等（能识别 1/2 == 0.5、sqrt(4) == 2 等"写法不同值相同"）。
    if is_expr_equal(ans_p, ans_l, is_strict=is_strict):
        return True
    # TODO not suitable
    # 第 5 步兜底：符号判等失败后，从预测串里抠出最后一个数字再比一次。
    # 例如模型输出 "The answer is 15 dollars"，抠出 "15" 与标准答案 "15" 相等。
    # 风险：抠出的数字未必是最终答案（可能是中间结果），源码 TODO 也承认这点。
    ans_p_str = extract_answer_number(ans_p_str)
    if is_number(ans_p_str):
        ans_p = parse_latex_answer(ans_p_str)
        if is_expr_equal(ans_p, ans_l, is_strict=is_strict):
            return True
    # 所有途径都没能证明相等 -> 判错。
    return False


def vote(answers):
    """多数投票（majority voting）：返回出现次数最多的答案。

    用途：self-consistency 类评测中，同一道题让模型采样多条推理路径，取"票数
    最多"的答案作为最终预测，比只信一条输出更稳。
    输入：答案列表；输出：出现次数最多的那个元素（并列时取 Counter 内部顺序的第一个）。
    疑似 bug（只报告不修改）：Counter 来自 collections 模块，但文件头部只有
    "from collections import OrderedDict"，从未导入 Counter——一旦调用本函数
    会直接抛 NameError。
    """
    counter = Counter(answers)
    return counter.most_common(1)[0][0]


def contains_number(s):
    """判断字符串里是否含有至少一个阿拉伯数字字符。

    "3"、"1.5"、"abc2" 都算含数字；"three" 这类英文单词不算。
    实现：any(...) 只要有一个字符满足 i.isdigit()（是数字字符）就返回 True。
    """
    return any(i.isdigit() for i in s)


def rough_compare_ans(generation, answer):
    """"粗暴兜底"判分：不看答案格式，直接在整段生成文本里找与标准答案相等的数字。

    使用场景：模型没按模板输出（比如没写 \\boxed{...} 之类的答案框），正规抽取
    流程拿不到答案时，退而求其次做"全文找数字"。
    输入：generation —— 模型的完整输出文本；answer —— 标准答案字符串。
    输出：1 表示"疑似答对"，0 表示没找到相等的数字。
    逻辑分三步：
      1) 从最后一行往前找第一行"含数字"的行（最终答案通常写在结尾附近）；
      2) 把该行按空白切成词，跳过两类词：紧邻 +/-/*///^ 运算符的（那是算式
         片段不是答案）和不含数字的；
      3) 剩下的候选词做数值比较（compare_numerical_ans），相等且词里没有
         "="（避免把 "x=15" 这种未定型的方程当答案）就返回 1。
    注意：若所有行都不含数字，for 循环不会 break，line 停留在"第一行"——
    Python 循环结束后变量保留最后一次取值（只报告不修改）。
    """
    # [::-1] 是"倒序切片"：从最后一行开始往前扫，找到第一行含数字的就停。
    for line in generation.split("\n")[::-1]:
        if contains_number(line):
            break
    words = line.split()
    for i, w in enumerate(words):
        # 候选词左边紧贴运算符 -> 它是算式的一部分（如 "3 + 4" 里的 "3"），跳过。
        if i > 0 and words[i - 1] in ["+", "-", "*", "/", "^"]:
            continue
        # 右边紧贴运算符，同理跳过。
        if i < len(words) - 1 and words[i + 1] in ["+", "-", "*", "/", "^"]:
            continue
        # 不含数字的词（纯文字）跳过。
        if not contains_number(w):
            continue
        # 数值上等于标准答案、且不含等号（排除 "x=15" 这类还在方程里的数）-> 判对。
        # 疑似笔误（只报告不修改）：" ".join(w[i:]) 里的 w 是"单个词"、i 是词在
        # 句中的下标，对单个词再做 w[i:] 切片多半不是作者本意（或许想写 words[i:]）。
        if compare_numerical_ans(w.replace("$", ""), answer) and "=" not in " ".join(
            w[i:]
        ):
            return 1
    return 0


# ----------------------------------------------------------------------------
# 手动演示/自测入口：直接 `python math_utils.py` 时运行。
# 下面构造了一个"真实翻车现场"——pred 是某次评测中模型的完整输出，里面带着
# 一大段反复报错的 Python 代码（求 f(x)=|x-p|+|x-15|+|x-p-15| 的最小值），
# 标准答案 label 是 "15"。用它可以人工验证 compare_ans 能否从这种又长又脏的
# 输出里正确判分（期望靠"抠最后一个数字"等兜底逻辑命中 15）。
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    pred = "To find the minimum value of $f(x)$, we need to find the critical points where the derivative of $f(x)$ is either zero or undefined. Let's write a function to solve this problem:\n\n```python\nfrom sympy import symbols, diff, solve\n\ndef find_minimum_value():\n    x, p = symbols('x p')\n    f = abs(x - p) + abs(x - 15) + abs(x - p - 15)\n    f_prime = diff(f, x)\n    critical_points = solve(f_prime, x)\n    \n    # Evaluate f(x) at the critical points and endpoints\n    values = [f.subs(x, p), f.subs(x, 15)]\n    for point in critical_points:\n        values.append(f.subs(x, point))\n    \n    # Find the minimum value\n    minimum_value = min(values)\n    \n    return minimum_value\n\nresult = find_minimum_value()\nprint(result)\n```\n```output\nValueError(\"\\nCan't calculate derivative wrt re(x) + I*im(x).\")\n```\nIt seems that there is an error in the code. Let's modify the code to handle the case when the derivative is undefined.\n\n```python\nfrom sympy import symbols, diff, solve, oo\n\ndef find_minimum_value():\n    x, p = symbols('x p')\n    f = abs(x - p) + abs(x - 15) + abs(x - p - 15)\n    f_prime = diff(f, x)\n    critical_points = solve(f_prime, x)\n    \n    # Evaluate f(x) at the critical points and endpoints\n    values = [f.subs(x, p), f.subs(x, 15)]\n    for point in critical_points:\n        if point.is_real:\n            values.append(f.subs(x, point))\n    \n    # Find the minimum value\n    minimum_value = min(values)\n    \n    return minimum_value\n\nresult = find_minimum_value()\nprint(result)\n```\n```output\nValueError(\"\\nCan't calculate derivative wrt re(x) + I*im(x).\")\n```\nApologies for the error in the code. It seems that the derivative calculation is causing an issue. Let's modify the code to handle the absolute value function and find the minimum value using a different approach.\n\n```python\nfrom sympy import symbols, Piecewise, Min, oo\n\ndef find_minimum_value():\n    x, p = symbols('x p')\n    f = abs(x - p) + abs(x - 15) + abs(x - p - 15)\n    \n    # Define the piecewise function for f(x)\n    f_piecewise = Piecewise((f, x <= p), (f.subs(x, p), p < x <= 15), (f.subs(x, 15), x > 15))\n    \n    # Find the minimum value\n    minimum_value = Min(f_piecewise, (x, p, 15))\n    \n    return minimum_value\n\nresult = find_minimum_value()\nprint(result)\n```\n```output\nTypeError('cannot determine truth value of Relational')\n```\nApologies for the error in the code. It seems that the piecewise function is causing an issue. Let's modify the code to handle the absolute value function and find the minimum value using a different approach.\n\n```python\nfrom sympy import symbols, Min, oo\n\ndef find_minimum_value():\n    x, p = symbols('x p')\n    f = abs(x - p) + abs(x - 15) + abs(x - p - 15)\n    \n    # Find the minimum value\n    minimum_value = Min(f, (x, p, 15))\n    \n    return minimum_value\n\nresult = find_minimum_value()\nprint(result)\n```\n"
    # 标准答案："15"。
    label = "15"
    # 把整段生成文本与标准答案交给 compare_ans 判定，打印 True/False。
    print(compare_ans(pred, label))
