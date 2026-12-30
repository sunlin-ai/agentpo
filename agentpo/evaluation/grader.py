"""
This logic is largely copied from the Hendrycks' MATH release (math_equivalence), and borrowed from:
- https://github.com/microsoft/ProphetNet/tree/master/CRITIC
- https://github.com/openai/prm800k
- https://github.com/microsoft/ToRA/blob/main/src/eval/grader.py
- https://github.com/deepseek-ai/DeepSeek-Math/blob/main/evaluation/eval/eval_utils.py
"""

import re
import regex
import multiprocessing
from math import isclose
from typing import Union
from collections import defaultdict

# 第三方库说明：sympy 是符号计算库（simplify 做自动代数化简，N 把表达式
# 求成数值）；latex2sympy2 是本仓库自带的 "LaTeX -> SymPy" 解析器
# （第三方代码，不要改动它）。
from sympy import simplify, N
from sympy.parsing.sympy_parser import parse_expr
from sympy.parsing.latex import parse_latex
from latex2sympy2 import latex2sympy

# ======================================================================
# 本文件总览（中文导读）
# ----------------------------------------------------------------------
# grader.py 是"通用数学答案判分框架"：改造自 Hendrycks MATH 官方评测脚本
# （math_equivalence），并借鉴了 Microsoft ProphetNet/CRITIC、OpenAI prm800k、
# ToRA、DeepSeek-Math 等多个开源项目的实现（见文件头部 docstring）。
#
# 与 math_grader.py 的主要区别：本文件以 math_equal 为核心，覆盖更多题型——
# 数值题、选择题（答案 A~E）、元组/区间、矩阵（pmatrix/bmatrix）、方程、
# 百分号、千分位逗号等；并且提供"子进程超时保护"（call_with_timeout），
# 基于 multiprocessing 实现，跨平台可用（不依赖 Unix 的 SIGALRM 信号）。
#
# 核心概念速览：
# - LaTeX：数学排版标记语言，如 \frac{1}{2} 表示二分之一；
# - SymPy：Python 符号计算库，可对表达式做化简（simplify）、求数值（N）；
# - 相对容差：|a-b| 相对于数值本身小于 1e-4 即认为两数相等；
# - 子进程：由主进程启动的独立进程，卡死时可被强杀而不拖垮主进程。
#
# 典型调用链：评测脚本 -> math_equal_process（多进程适配）-> math_equal
#   -> numeric_equal（数值层）/ symbolic_equal（符号层）。
# ======================================================================
# from .parser import choice_answer_clean, strip_string
# from parser import choice_answer_clean
from math_verify.errors import TimeoutException
from math_verify.metric import math_metric
from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig
# from .math_grader import boxed_reward_fn2

# ----------------------------------------------------------------------
# choice_answer_clean：选择题答案清理。
# 做什么：把预测文本去掉首尾换行、末尾句点/斜杠、空格、开头冒号；
#   再用正则 \b(A|B|C|D|E)\b 寻找"孤立的"选项字母（先 upper() 统一大小写），
#   找到候选就取最后一个；找不到字母则把清理后的整段文本当作答案。
# 输入：pred —— 从模型输出抽取的原始答案文本。
# 输出：清理后的答案字符串（选择题通常是单个大写字母）。
# 说明：这是 parser.py 中同名函数的简化版（不处理 ICL 少样本提示的情况）。
# ----------------------------------------------------------------------
def choice_answer_clean(pred: str):
    pred = pred.strip("\n").rstrip(".").rstrip("/").strip(" ").lstrip(":")
    # Clean the answer based on the dataset
    # 正则 \b(A|B|C|D|E)\b 的含义：\b 是"单词边界"（字母数字与其他字符
    # 的交界处），保证只匹配独立出现的选项字母，而不会匹配到别的单词
    # 内部的字母（如 "Apple" 里的 A）。
    tmp = re.findall(r"\b(A|B|C|D|E)\b", pred.upper())
    if tmp:
        pred = tmp
    else:
        pred = [pred.strip().strip(".")]
    pred = pred[-1]
    # Remove the period at the end, again!
    pred = pred.rstrip(".").rstrip("/")
    return pred


# ----------------------------------------------------------------------
# parse_digits：把"像数字的字符串"尽量转换成 Python 浮点数 float。
# 处理两类情况：1) 先删除千分位逗号（"1,000" -> 1000.0）；
#   2) 转换失败且以 "%" 结尾时，去掉百分号（及其前面可能残留的反斜杠）
#   再除以 100（"50\%" -> 0.5）。
# 输入：num —— 字符串（或任何能 str() 的类型）。
# 输出：解析成功返回 float；彻底失败返回 None。
# ----------------------------------------------------------------------
def parse_digits(num):
    num = regex.sub(",", "", str(num))
    try:
        return float(num)
    except:
        # 百分号处理：如 "50%" -> 0.5（先去掉可能残留的 "\" 再除以 100）。
        if num.endswith("%"):
            num = num[:-1]
            if num.endswith("\\"):
                num = num[:-1]
            try:
                return float(num) / 100
            except:
                pass
    return None


# is_digit：与 parse_digits 配对使用的谓词函数——
# 判断一个字符串能否被解析成数字（能 -> True）。
def is_digit(num):
    # paired with parse_digits
    return parse_digits(num) is not None


# ----------------------------------------------------------------------
# str_to_pmatrix：把 "{1,2},{3,4}" 这类坐标/矩阵式字符串转换成 LaTeX 的
# pmatrix 矩阵形式。步骤：用正则 \{.*,.*\} 找出所有"含至少一个逗号的花
# 括号片段"，去掉最外层花括号，把逗号替换成反斜杠（作为 LaTeX 矩阵的
# 行分隔符），再包上 \begin{pmatrix}...\end{pmatrix}；多个片段用 ", " 连接。
# 为什么：模型可能用嵌套花括号写矩阵/坐标，而标准答案用 LaTeX 矩阵环境
# （或相反），统一成同一种格式后才能比较（见 math_equal 的 pmatrix 分支）。
# ----------------------------------------------------------------------
def str_to_pmatrix(input_str):
    input_str = input_str.strip()
    matrix_str = re.findall(r"\{.*,.*\}", input_str)
    pmatrix_list = []

    for m in matrix_str:
        m = m.strip("{}")
        pmatrix = r"\begin{pmatrix}" + m.replace(",", "\\") + r"\end{pmatrix}"
        pmatrix_list.append(pmatrix)

    return ", ".join(pmatrix_list)


# ----------------------------------------------------------------------
# math_equal：本文件的核心判分函数——判断模型答案 prediction 与标准答案
# reference 是否"数学等价"。策略是多层递进，命中任何一层即返回 True：
#   0) 字符串直接相等（忽略大小写与首尾空白）；
#   1) 选择题：标准答案是 A~E 选项字母时，清洗 prediction 后比较；
#   2) 数值相等：两边都能转成数字时按 1e-4 相对容差比较；
#      include_percentage=True 时会把标准答案 ÷100、原值、×100 各试一次
#      （兼容一边写 0.5、另一边写 50% 的情况）；
#   3) 括号归一化：剥掉 [](){}  后比较；元组则拆成元素逐个递归比较；
#   4) 矩阵：pmatrix/bmatrix 按行、列拆开后逐元素递归比较；
#   5) 方程：两边各含一个 "=" 时移项作差做符号判断（兼容整体反号）；
#      只有一边带短变量名前缀（如 "x="）时取等号右边继续比较；
#   6) 符号相等：symbolic_equal 用 SymPy 解析化简判断；timeout=True 时
#      改在限时 1 秒的子进程里跑，超时强杀（防止 SymPy 挂起）。
# 输入：prediction 模型答案、reference 标准答案（str/float/bool），
#   以及若干行为开关；data_name 目前未参与判断（相关代码被注释掉了）。
# 输出：True（等价）/ False（不等价或无法判断）。
# ----------------------------------------------------------------------
def math_equal(
    prediction: Union[bool, float, str],
    reference: Union[float, str],
    include_percentage: bool = True,
    is_close: bool = True,
    timeout: bool = False,
    data_name=None,
) -> bool:
    """
    Exact match of math if and only if:
    1. numerical equal: both can convert to float and are equal
    2. symbolic equal: both can convert to sympy expression and are equal
    """

    # （下面被注释掉的是历史实验分支：曾对 AIME 数据集改用
    # math_grader.boxed_reward_fn2 判分，现已停用，统一走 math_equal。）
    # if "aime" in data_name.lower():
    #     ret_score=boxed_reward_fn2(prediction,reference)[1]
    #     is_correct=True if ret_score==1.0 else False
    #     return is_correct
            
    # print("Judge:", prediction, reference)
    # 第 0 层（最快通道）：任一为 None 直接 False；
    # 字符串完全相同（忽略大小写与首尾空白）直接 True。
    if prediction is None or reference is None:
        return False
    if str(prediction.strip().lower()) == str(reference.strip().lower()):
        return True
    # 第 1 层（选择题）：标准答案是选项字母 A~E 时，把模型输出用
    # choice_answer_clean 清洗出选项字母再比较，
    # 例如从 "The answer is B." 中提取出 "B"。
    if (
        reference in ["A", "B", "C", "D", "E"]
        and choice_answer_clean(prediction) == reference
    ):
        return True

    # 第 2 层（数值相等）：两边都能解析成数字才进入本分支。
    # include_percentage=True 时生成 3 个候选值（参考值÷100、原值、×100），
    # 命中任意一个即算相等——兼容百分号写法差异（0.5 vs 50%）。
    # is_close 控制用 1e-4 相对容差（numeric_equal）还是严格 == 比较。
    # 注意：一旦进入本数值分支，无论相等与否都在这里 return（返回 True
    # 或 False），不再走后面的符号判断——数字题以数值判断为准。
    try:  # 1. numerical equal
        if is_digit(prediction) and is_digit(reference):
            prediction = parse_digits(prediction)
            reference = parse_digits(reference)
            # number questions
            if include_percentage:
                gt_result = [reference / 100, reference, reference * 100]
            else:
                gt_result = [reference]
            for item in gt_result:
                try:
                    if is_close:
                        if numeric_equal(prediction, item):
                            return True
                    else:
                        if item == prediction:
                            return True
                except Exception:
                    continue
            return False
    except:
        pass

    # prediction 是"空值"（空字符串、空列表等假值）但又不是数字 0 或
    # 布尔 False 时，说明模型没有给出有效答案，直接判 False。
    if not prediction and prediction not in [0, False]:
        return False

    # 2. symbolic equal
    reference = str(reference).strip()
    prediction = str(prediction).strip()

    # 第 3 层准备（矩阵格式统一）：模型答案写了 pmatrix 矩阵、而标准答案
    # 没有时，把标准答案从嵌套花括号形式也转成 pmatrix 形式
    # （见 str_to_pmatrix），使两者格式一致可比较。
    ## pmatrix (amps)
    if "pmatrix" in prediction and not "pmatrix" in reference:
        reference = str_to_pmatrix(reference)

    # 第 3 层（括号归一化）：若 prediction 带 [] 或 () 外壳而 reference
    # 不是另一种括号开头，则两边都剥掉外层括号；随后删掉所有 {}()，
    # 剩余内容忽略大小写比较——这样 "(1,2)"、"[1,2]"、"{1,2}" 能互相判等。
    ## deal with [], (), {}
    pred_str, ref_str = prediction, reference
    if (
        prediction.startswith("[")
        and prediction.endswith("]")
        and not reference.startswith("(")
    ) or (
        prediction.startswith("(")
        and prediction.endswith(")")
        and not reference.startswith("[")
    ):
        pred_str = pred_str.strip("[]()")
        ref_str = ref_str.strip("[]()")
    for s in ["{", "}", "(", ")"]:
        ref_str = ref_str.replace(s, "")
        pred_str = pred_str.replace(s, "")
    if pred_str.lower() == ref_str.lower():
        return True

    # 第 3 层续（元组逐元素比较）：两边都是括号包裹时按逗号拆分，
    # 元素个数相同则对每一对元素递归调用 math_equal，全部相等才 True。
    # 递归让每个元素也能享受完整的数值/符号判断流程
    # （如 (1,4.5) 与 (1,\frac{9}{2}) 可判等）。
    ## [a, b] vs. [c, d], return a==c and b==d
    if (
        regex.match(r"(\(|\[).+(\)|\])", prediction) is not None
        and regex.match(r"(\(|\[).+(\)|\])", reference) is not None
    ):
        pred_parts = prediction[1:-1].split(",")
        ref_parts = reference[1:-1].split(",")
        if len(pred_parts) == len(ref_parts):
            if all(
                [
                    math_equal(
                        pred_parts[i], ref_parts[i], include_percentage, is_close
                    )
                    for i in range(len(pred_parts))
                ]
            ):
                return True
    # 第 4 层（矩阵比较）：两边都是 \begin{pmatrix}...\end{pmatrix} 或
    # \begin{bmatrix}...\end{bmatrix} 时，去掉首尾环境标记，按 LaTeX
    # 行分隔符 "\\" 拆行、行内按列分隔符 "&" 拆列，然后逐元素递归调用
    # math_equal 比较；行数、列数、每个元素的值全部一致才判等。
    if (
        (
            prediction.startswith("\\begin{pmatrix}")
            or prediction.startswith("\\begin{bmatrix}")
        )
        and (
            prediction.endswith("\\end{pmatrix}")
            or prediction.endswith("\\end{bmatrix}")
        )
        and (
            reference.startswith("\\begin{pmatrix}")
            or reference.startswith("\\begin{bmatrix}")
        )
        and (
            reference.endswith("\\end{pmatrix}") or reference.endswith("\\end{bmatrix}")
        )
    ):
        pred_lines = [
            line.strip()
            for line in prediction[
                len("\\begin{pmatrix}") : -len("\\end{pmatrix}")
            ].split("\\\\")
            if line.strip()
        ]
        ref_lines = [
            line.strip()
            for line in reference[
                len("\\begin{pmatrix}") : -len("\\end{pmatrix}")
            ].split("\\\\")
            if line.strip()
        ]
        matched = True
        if len(pred_lines) == len(ref_lines):
            for pred_line, ref_line in zip(pred_lines, ref_lines):
                pred_parts = pred_line.split("&")
                ref_parts = ref_line.split("&")
                if len(pred_parts) == len(ref_parts):
                    if not all(
                        [
                            math_equal(
                                pred_parts[i],
                                ref_parts[i],
                                include_percentage,
                                is_close,
                            )
                            for i in range(len(pred_parts))
                        ]
                    ):
                        matched = False
                        break
                else:
                    matched = False
                if not matched:
                    break
        else:
            matched = False
        if matched:
            return True

    # 第 5 层（方程比较，分三种情况）：
    # a) 两边都恰好含一个 "="：各自改写成 "左边 - (右边)" 的差式，
    #    用符号判断两个差式是否相等；还会给其中一个差式整体乘 -1 再试，
    #    这样 "x-1=0" 与 "1-x=0"（两边反号）也能判等；
    # b) 只有 prediction 含 "=" 且左边是不超过 2 个字符的前缀（如 "x="）：
    #    取等号右边与 reference 递归比较；
    # c) reference 是同样情况时对称处理。
    if prediction.count("=") == 1 and reference.count("=") == 1:
        pred = prediction.split("=")
        pred = f"{pred[0].strip()} - ({pred[1].strip()})"
        ref = reference.split("=")
        ref = f"{ref[0].strip()} - ({ref[1].strip()})"
        if symbolic_equal(pred, ref) or symbolic_equal(f"-({pred})", ref):
            return True
    elif (
        prediction.count("=") == 1
        and len(prediction.split("=")[0].strip()) <= 2
        and "=" not in reference
    ):
        if math_equal(
            prediction.split("=")[1], reference, include_percentage, is_close
        ):
            return True
    elif (
        reference.count("=") == 1
        and len(reference.split("=")[0].strip()) <= 2
        and "=" not in prediction
    ):
        if math_equal(
            prediction, reference.split("=")[1], include_percentage, is_close
        ):
            return True

    # 第 6 层（最后一层）：SymPy 符号判断。timeout=True 时把
    # symbolic_equal 放进限时子进程执行（call_with_timeout，超时强杀
    # 并判 False）；否则在当前进程直接调用。都没命中则返回 False。
    # symbolic equal with sympy
    if timeout:
        if call_with_timeout(symbolic_equal_process, prediction, reference):
            return True
    else:
        if symbolic_equal(prediction, reference):
            return True

    return False



# ----------------------------------------------------------------------
# is_equal：基于 HuggingFace math_verify 库的等价判断（另一条判分通道）。
# 流程：用 math_metric 构造验证器——标准答案按 LaTeX 配置抽取（先包一层
#   \boxed{}），模型输出按"普通表达式 + LaTeX"两种配置抽取；验证器返回
#   0~1 的分数，这里只有满分 1 才算正确。
# 输入：model_output 模型完整输出、ground_truth 标准答案、
#   timeout_score 超时情况下应给的分数（默认 0，见下方已知问题）。
# 输出：True/False。
# ⚠ 疑似遗留问题（仅说明不修改）：except Exception 写在 except
#   TimeoutException 之前，而 TimeoutException 是 Exception 的子类，
#   Python 按顺序匹配 except 分支，所以 TimeoutException 分支永远不会
#   被执行（死代码），timeout_score 参数实际不生效。
# ----------------------------------------------------------------------
def is_equal(model_output: str, ground_truth: str, timeout_score: float = 0) -> bool:
    verify_func = math_metric(
        gold_extraction_target=(LatexExtractionConfig(),),
        pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig()),
    )
    ret_score = 0.0

    # Wrap the ground truth in \boxed{} format for verification
    # 把标准答案包进 \boxed{}，统一成验证器期望的 LaTeX 答案格式。
    ground_truth_boxed = "\\boxed{" + ground_truth + "}"
    try:
        ret_score, _ = verify_func([ground_truth_boxed], [model_output])
    except Exception:
        pass
    except TimeoutException:
        ret_score = timeout_score
    
    # 验证器返回 0~1 的分数；这里要求满分 1 才算正确（二值化）。
    res=True if ret_score==1 else False
    return res


# ----------------------------------------------------------------------
# math_equal_process：多进程池的适配包装。
# 为什么：用 multiprocessing.Pool 批量并行判分时，工作函数每次只能接收
# 一个参数，所以把 (序号, 模型答案, 标准答案, 数据集名) 打包成列表
# param 传入，这里再解包调用 math_equal。
# 输入：param —— 列表/元组，param[1] 模型答案、param[2] 标准答案、
#   param[3] 数据集名。输出：True/False。
# ----------------------------------------------------------------------
def math_equal_process(param):
    # try:
    #     is_correct=is_equal(param[-2], param[-1])
    # except:
    #     is_correct=math_equal(param[-2], param[-1])
    is_correct=math_equal(param[1], param[2], data_name=param[3])
    return is_correct


# numeric_equal：数值相等判断，允许 1e-4 的相对容差（math.isclose）。
# 相对容差 = 两数之差相对于数值本身的比例上限；例如 100.001 与 100.002
# 相差 1e-5 相对量，小于 1e-4，判为相等。
# 说明：与 math_grader.py 中同名函数实现一致（两个文件各自保留一份拷贝）。
def numeric_equal(prediction: float, reference: float):
    # Note that relative tolerance has significant impact
    # on the result of the synthesized GSM-Hard dataset
    # if reference.is_integer():
    #     return isclose(reference, round(prediction), abs_tol=1e-4)
    # else:
    # prediction = round(prediction, len(str(reference).split(".")[-1]))
    return isclose(reference, prediction, rel_tol=1e-4)


# ----------------------------------------------------------------------
# symbolic_equal：SymPy 符号等价判断（与 math_grader.py 同名函数实现一致）。
# 先把两边尽量解析成 SymPy 对象，然后依次尝试 5 种判等方式：
#   1) 直接相等（字符串形式或对象相等）；
#   2) 化简相等：a.equals(b) 或 simplify(a-b)==0（可判断代数恒等式）；
#   3) 方程相等：比较 |lhs-rhs|（lhs/rhs 即方程的左/右边），
#      使 "x=2" 与 "2=x" 也判等；
#   4) 数值相等：N() 求成浮点数后按 1e-4 相对容差比较；
#   5) 矩阵相等：形状相同则逐元素四舍五入到 3 位小数后比较。
# 每步都包在 try/except 里，失败就试下一步；全部失败返回 False。
# ----------------------------------------------------------------------
def symbolic_equal(a, b):
    # 内部函数 _parse：依次尝试三种解析器（parse_latex、parse_expr、
    # latex2sympy），谁先成功用谁；每种都先试"把 \\ 换成 \"的版本
    # （处理双重转义）再试原文；全部失败则返回原字符串。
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

    a = _parse(a)
    b = _parse(b)

    # direct equal
    try:
        if str(a) == str(b) or a == b:
            return True
    except:
        pass

    # simplify equal
    try:
        if a.equals(b) or simplify(a - b) == 0:
            return True
    except:
        pass

    # equation equal
    try:
        if (abs(a.lhs - a.rhs)).equals(abs(b.lhs - b.rhs)):
            return True
    except:
        pass

    try:
        if numeric_equal(float(N(a)), float(N(b))):
            return True
    except:
        pass

    # matrix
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


# symbolic_equal_process：在子进程里执行的工作函数——调用 symbolic_equal
# 后把结果放进 output_queue（multiprocessing.Queue，跨进程通信队列），
# 供父进程取回。配合 call_with_timeout 实现"超时可强杀"的符号判断。
def symbolic_equal_process(a, b, output_queue):
    result = symbolic_equal(a, b)
    output_queue.put(result)


# ----------------------------------------------------------------------
# call_with_timeout：带超时限制的子进程函数调用（跨平台的超时方案，
# 对比 math_grader.py 里只能在 Unix 用的 SIGALRM 信号方案）。
# 原理：用 multiprocessing.Process 启动子进程运行 func（约定 func 最后
# 把结果放进传入的队列），join(timeout) 最多等待 timeout 秒：
#   - 子进程还活着 -> 说明超时，terminate() 强杀并返回 False；
#   - 正常结束 -> 从队列取出结果返回。
# 为什么需要：SymPy 化简某些病态输入（如指数嵌套）可能永不终止，
# 限时强杀可保证整个评测流程不被单个样本卡死。
# ⚠ 疑似遗留问题（仅说明不修改）：若子进程在写入队列前就异常退出，
#   output_queue.get() 没有传超时参数，会永久阻塞。
# ----------------------------------------------------------------------
def call_with_timeout(func, *args, timeout=1, **kwargs):
    # Queue 是父子进程间的通信管道：子进程把判分结果 put 进去，
    # 父进程稍后 get 出来。
    output_queue = multiprocessing.Queue()
    process_args = args + (output_queue,)
    process = multiprocessing.Process(target=func, args=process_args, kwargs=kwargs)
    process.start()
    process.join(timeout)

    # join 返回后子进程仍存活，说明超时：terminate 强杀子进程，
    # 判分结果按 False 处理（超时的输入太病态，不值得继续等）。
    if process.is_alive():
        process.terminate()
        process.join()
        return False

    return output_queue.get()

# _test_math_equal：手工测试函数（开发调试用，不参与评测流程）。
# 保留了大量被注释掉的历史测试用例——都是各种"难判"的等价/不等价对，
# 如小数 vs 分数、矩阵 vs 嵌套括号、方程反号、区间表示等；
# 当前生效的只有一组简单用例。直接运行本文件时会执行它。
def _test_math_equal():
    # print(math_equal("0.0833333333333333", "\\frac{1}{12}"))
    # print(math_equal("(1,4.5)", "(1,\\frac{9}{2})"))
    # print(math_equal("\\frac{x}{7}+\\frac{2}{7}", "\\frac{x+2}{7}", timeout=True))
    # print(math_equal("\\sec^2(y)", "\\tan^2(y)+1", timeout=True))
    # print(math_equal("\\begin{pmatrix}-\\frac{7}{4}&-2\\\\4&\\frac{1}{4}\\end{pmatrix}", "(\\begin{pmatrix}-\\frac{7}{4}&-2\\\\4&\\frac{1}{4}\\\\\\end{pmatrix})", timeout=True))

    # pred = '\\begin{pmatrix}\\frac{1}{3x^{2/3}}&0&0\\\\0&1&0\\\\-\\sin(x)&0&0\\end{pmatrix}'
    # gt = '(\\begin{pmatrix}\\frac{1}{3\\sqrt[3]{x}^2}&0&0\\\\0&1&0\\\\-\\sin(x)&0&0\\\\\\end{pmatrix})'

    # pred= '-\\frac{8x^2}{9(x^2-2)^{5/3}}+\\frac{2}{3(x^2-2)^{2/3}}'
    # gt= '-\\frac{2(x^2+6)}{9(x^2-2)\\sqrt[3]{x^2-2}^2}'

    # pred =  '-34x-45y+20z-100=0'
    # gt = '34x+45y-20z+100=0'

    # pred = '\\frac{100}{3}'
    # gt = '33.3'

    # pred = '\\begin{pmatrix}0.290243531202435\\\\0.196008371385084\\\\-0.186381278538813\\end{pmatrix}'
    # gt = '(\\begin{pmatrix}0.29\\\\0.196\\\\-0.186\\\\\\end{pmatrix})'

    # pred = '\\frac{\\sqrt{\\sqrt{11}+\\sqrt{194}}}{2\\sqrt{33}+15}'
    # gt = '\\frac{\\sqrt{\\sqrt{11}+\\sqrt{194}}}{15+2\\sqrt{33}}'

    # pred = '(+5)(b+2)'
    # gt = '(a+5)(b+2)'

    # pred = '\\frac{1+\\sqrt{5}}{2}'
    # gt = '2'

    # pred = '\\frac{34}{16}+\\frac{\\sqrt{1358}}{16}', gt = '4'
    # pred = '1', gt = '1\\\\sqrt{19}'

    # pred = "(0.6,2.6667]"
    # gt = "(\\frac{3}{5},\\frac{8}{3}]"

    # 当前生效的测试用例：判断 "x+1" 与 "x+2n+1" 是否等价（应输出 False）。
    gt = "x+2n+1"
    pred = "x+1"

    print(math_equal(pred, gt, timeout=True))


# 只有直接运行本文件（python grader.py）而不是被 import 时，才执行测试。
if __name__ == "__main__":
    _test_math_equal()
