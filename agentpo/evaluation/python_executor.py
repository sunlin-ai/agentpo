# ======================================================================
# 本文件总览（中文导读）
# ---------------------------------------------------------------------
# python_executor.py：为"让模型写 Python 代码解数学题"的评测方式
# （PoT/PAL/ToRA 一类方法）提供程序执行器——在子进程沙箱里真正运行
# 模型生成的代码，把执行结果作为模型的"答案"。
#
# 背景知识：
# - 子进程沙箱：子进程（subprocess/child process）是由主进程启动的独立
#   进程，有自己的内存空间。把不可信的代码（模型生成的内容）放进子进程
#   执行，一旦死循环、崩溃或超时，直接杀掉子进程即可，不会拖垮主评测流程；
# - exec / eval：Python 内置函数，动态执行"代码字符串"。exec 执行语句
#   （赋值、定义函数等，无返回值）；eval 计算单个表达式并返回其值；
# - 进程池（ProcessPool，来自 pebble 库）：一次启动多个工作进程排队
#   执行任务；pebble 版支持"每个任务限时"，超时自动杀工作进程，
#   这是标准库 multiprocessing.Pool 不具备的能力。
#
# 主要组件：
# - GenericRuntime：最小执行环境（在受控的全局变量字典里 exec/eval，
#   禁止 input() 交互）；
# - DateRuntime / ColorObjectRuntime：预置了特定变量的专用运行时；
# - PythonExecutor：对外执行器，把代码切成行、批量送进子进程池限时
#   执行、收集 (结果, 执行报告) 并截断过长输出。
# ======================================================================
import os
import io
import regex
# io：提供 StringIO（内存中的"文件"，用于捕获 print 输出）；
# pickle：把对象序列化成字节，用于检查执行结果能否安全地跨进程传回；
# traceback：提取异常调用栈文本，用于生成错误报告；
# copy：浅拷贝运行时模板的变量字典。
import pickle
import traceback
import copy
import datetime
import dateutil.relativedelta
# multiprocess：标准库 multiprocessing 的增强分支（序列化能力更强），
# 这里用它的 Pool 与 cpu_count（CPU 核心数）。
import multiprocess
from multiprocess import Pool
from typing import Any, Dict, Optional
# pebble.ProcessPool：第三方进程池，支持"每个任务限时"，超时自动杀掉
# 工作进程并在取结果时抛 TimeoutError（标准库 Pool 没有此能力）。
from pebble import ProcessPool
# tqdm：终端进度条库（任务多时显示执行进度）。
from tqdm import tqdm
# TimeoutError：pebble 超时抛出的异常类型（沿用 concurrent.futures 的定义）。
from concurrent.futures import TimeoutError
# partial：偏函数应用——预先绑定函数的部分参数，得到新函数。
from functools import partial
# timeout_decorator：装饰器式限时工具，timeout(秒数)(函数) 把函数包装成
# 限时版本。注意：其默认实现依赖 Unix 的 SIGALRM 信号（与 math_grader.py
# 的 timeout 类同原理），在 Windows 上存在兼容性问题。
from timeout_decorator import timeout
# redirect_stdout：上下文管理器，把代码里的 print 输出临时重定向到
# 指定缓冲区（这里是 StringIO），用于捕获程序的打印内容当"答案"。
from contextlib import redirect_stdout


# ----------------------------------------------------------------------
# GenericRuntime：最小化的 Python 代码执行环境（"运行时"）。
# 设计：本类不做真正的进程隔离（隔离由 PythonExecutor 的进程池负责），
# 它只提供一个受控的命名空间来 exec/eval：
# - GLOBAL_DICT：全局变量字典模板（基类为空），__init__ 会浅拷贝一份
#   作为实例的 _global_vars，代码执行产生的一切（变量、函数）都存在这里；
# - HEADERS：执行前需要先跑的"前置代码"清单（基类为空），子类可通过
#   GLOBAL_DICT/HEADERS 预置导入和变量；
# - 安全限制：exec_code 用正则检查代码中是否调用 input()（交互式读取
#   会阻塞等待用户输入，把执行卡死），发现即抛 RuntimeError 拒绝执行。
# ⚠ 安全说明（仅说明不修改）：这个"沙箱"非常弱——只拦截 input()，
#   代码仍可调用 os、open 等危险功能（源码注释里可见曾考虑拦截 "os."
#   但被注释掉了）；真正的安全隔离依靠外层子进程 + 超时强杀。
# ----------------------------------------------------------------------
class GenericRuntime:
    GLOBAL_DICT = {}
    LOCAL_DICT = None
    HEADERS = []
    # 构造函数：从类属性模板拷贝一份全新的全局/局部变量字典
    # （copy.copy 浅拷贝，实例之间互不污染），然后逐条执行 HEADERS
    # 里的前置代码，预先填充执行环境。
    def __init__(self):
        self._global_vars = copy.copy(self.GLOBAL_DICT)
        self._local_vars = copy.copy(self.LOCAL_DICT) if self.LOCAL_DICT else None

        for c in self.HEADERS:
            self.exec_code(c)

    # exec_code：在本运行时的全局命名空间 _global_vars 里执行一段代码
    # 字符串（语句，无返回值）。先用正则 (\s|^)?input\( 检查是否调用了
    # input()——前面是空白或行首的 "input(" 即命中，交互式读取会永久
    # 阻塞执行，因此直接抛 RuntimeError 拒绝运行。
    def exec_code(self, code_piece: str) -> None:
        if regex.search(r'(\s|^)?input\(', code_piece):
        # regex.search(r'(\s|^)?os.', code_piece):
            raise RuntimeError()
        exec(code_piece, self._global_vars)

        # TODO: use: https://github.com/shroominic/codebox-api
        # @high safe exec in sandbox
        # byte_code = compile_restricted(
        #     code_piece,
        #     filename='<inline code>',
        #     mode='exec'
        # )
        # print("global vars:", self._global_vars)
        # _print_ = PrintCollector
        # exec(byte_code, {'__builtins__': utility_builtins}, None)
        
    # eval_code：计算单个"表达式"字符串并返回其值。
    # 与 exec_code 的区别：eval 只能算表达式（如 "result"、"1+2"），
    # 但会把值返回给调用方——常用于取最后一行代码的计算结果当答案。
    def eval_code(self, expr: str) -> Any:
        return eval(expr, self._global_vars)
    
    # inject：把外部变量字典注入运行时全局命名空间
    # （例如把题目给定的已知量预先塞进代码执行环境）。
    def inject(self, var_dict: Dict[str, Any]) -> None:
        for k, v in var_dict.items():
            self._global_vars[k] = v
    
    # answer 属性（@property 把方法伪装成属性访问）：约定代码把最终
    # 结果存进名为 answer 的变量，执行完后通过 runtime.answer 取出。
    @property
    def answer(self):
        return self._global_vars['answer']

# DateRuntime：日期类题目专用运行时。通过 GLOBAL_DICT 预置
# datetime（日期时间类）、timedelta/relativedelta（dateutil 库的
# 时间差对象，支持"加 1 年 2 个月"这类日历运算），模型代码无需
# import 即可直接使用这些名字。
class DateRuntime(GenericRuntime):
    GLOBAL_DICT = {
        'datetime': datetime.datetime, 
        'timedelta': dateutil.relativedelta.relativedelta,
        'relativedelta': dateutil.relativedelta.relativedelta
    }


# CustomDict：dict 的子类，重写 __iter__（迭代协议入口）——迭代时先把
# 键冻结成 list 快照再遍历。为什么：普通字典在迭代过程中不允许增删键
# （会抛 RuntimeError: dictionary changed size during iteration），
# 而模型生成的代码常常"边遍历边修改"，快照式迭代可以容忍这种行为。
class CustomDict(dict):
    def __iter__(self):
        return list(super().__iter__()).__iter__()

# ColorObjectRuntime：颜色对象类题目（源自上游项目的颜色混合等题型）
# 专用运行时：把执行环境里的内建 dict 替换成上面"可边迭代边修改"的
# CustomDict，让模型代码里对字典的常见写法不至于报错。
class ColorObjectRuntime(GenericRuntime):
    GLOBAL_DICT = {'dict': CustomDict}


# ----------------------------------------------------------------------
# PythonExecutor：对外的统一代码执行器（parser.run_execute 会用到它）。
# 组成：持有一个 runtime（执行环境）、答案获取方式配置和超时秒数；
# apply/batch_apply 把代码切成行后送进 pebble ProcessPool 子进程池
# 限时执行，收集每段代码的 (结果, 执行报告)。
# 四种答案获取方式（由构造参数决定）：
# - get_answer_from_stdout=True：捕获代码 print 出的内容当答案；
# - get_answer_symbol="answer"：执行全部代码后取指定名字变量的值；
# - get_answer_expr="..."：执行全部代码后再计算指定表达式当答案；
# - 三者都不设（PoT 惯例）：执行前 n-1 行语句，把最后一行当表达式求值。
# batch_apply 实际用 auto_mode=True：最后一行有 print 就捕获标准输出，
# 否则求值最后一行。
# ⚠ 疑似遗留问题（仅说明不修改）：
# 1) __init__ 里创建的 self.pool（multiprocess 进程池）从未被使用，
#    也从未关闭，白白占用 CPU 核心数个进程资源；
# 2) batch_apply 的工作进程数是 min(代码数, 1)，恒等于 1——被注释掉的
#    原始代码用 os.cpu_count()，当前实现批量执行实际是单进程串行；
# 3) execute 内部的 timeout_decorator 依赖 Unix SIGALRM 信号，Windows
#    上有兼容性问题；源码注释 "this timeout not work" 也自证部分超时
#    机制未生效，真正兜底的是 pool.map 的 timeout 参数（超时杀进程）。
# ----------------------------------------------------------------------
class PythonExecutor:
    def __init__(
        self,
        runtime: Optional[Any] = None,
        get_answer_symbol: Optional[str] = None,
        get_answer_expr: Optional[str] = None,
        get_answer_from_stdout: bool = False,
        timeout_length: int = 5,
    ) -> None:
        # runtime 缺省时用 GenericRuntime；answer_symbol/answer_expr/
        # get_answer_from_stdout 决定答案获取方式；timeout_length 是
        # 每段代码允许运行的最长秒数（默认 5 秒）。
        self.runtime = runtime if runtime else GenericRuntime()
        self.answer_symbol = get_answer_symbol
        self.answer_expr = get_answer_expr
        self.get_answer_from_stdout = get_answer_from_stdout
        # ⚠ 疑似遗留问题（仅说明不修改）：这个 multiprocess 进程池创建后
        # 从未被任何方法使用（batch_apply 用的是 pebble ProcessPool），
        # 也从未 close/join，属于浪费资源的死代码。
        self.pool = Pool(multiprocess.cpu_count())
        self.timeout_length = timeout_length

    # process_generation_to_code：把每段生成的代码文本切成"行列表"。
    # 输入：gens —— 代码字符串列表（每条题目一段代码）。
    # 输出：列表的列表——每段代码先去首尾空白，再按换行符 \n 拆成行。
    # 为什么按行存：execute 需要区分"前 n-1 行语句"与"最后一行表达式"。
    def process_generation_to_code(self, gens: str):
        return [g.strip().split('\n') for g in gens]

    # execute：在工作子进程里真正执行代码的核心函数。
    # 声明为 @staticmethod（静态方法，不依赖实例状态）：所有配置都通过
    # 参数显式传入，函数才能被序列化送进子进程执行。
    # 参数：code —— 代码行列表；其余为答案获取方式与超时配置；
    # auto_mode=True 时自动判断取答案方式（见下）。
    # 返回：(result 执行结果, report 执行报告) 二元组——
    # 成功时 report 为 "Done"，失败时为异常摘要（如 "NameError: ..."）。
    @staticmethod
    def execute(
        code,
        get_answer_from_stdout = None,
        runtime = None,
        answer_symbol = None,
        answer_expr = None,
        timeout_length = 10,
        auto_mode=False
    ):
        try:
            # auto_mode：自动判断答案获取方式（batch_apply 实际使用的模式）。
            if auto_mode:
                # 情况 1：最后一行代码含 print( —— 整体执行全部代码，
                # 用 redirect_stdout 把 print 输出重定向到 StringIO 内存
                # 缓冲区，执行完再读出全部内容作为结果。
                if "print(" in code[-1]:
                    program_io = io.StringIO()
                    with redirect_stdout(program_io):
                        timeout(timeout_length)(runtime.exec_code)('\n'.join(code))
                    program_io.seek(0)
                    result = program_io.read()
                # 情况 2：最后一行没有 print —— 把前 n-1 行当语句执行，
                # 再把最后一行当表达式求值，其值即结果（PoT 惯例：
                # 最后一行就是答案表达式）。
                # ⚠ 疑似调试遗留（仅说明不修改）：print(code) 会把整段
                # 代码打印到评测进程的标准输出，刷屏且拖慢速度。
                else:
                    print(code)
                    timeout(timeout_length)(runtime.exec_code)('\n'.join(code[:-1]))
                    result = timeout(timeout_length)(runtime.eval_code)(code[-1])
            else:
                # 非 auto 模式：按构造 PythonExecutor 时配置的方式取答案
                # （下面四个分支按优先级三选一 + 默认）。
                if get_answer_from_stdout:
                    program_io = io.StringIO()
                    with redirect_stdout(program_io):
                        timeout(timeout_length)(runtime.exec_code)('\n'.join(code))
                    program_io.seek(0)
                    result = program_io.read()
                # answer_symbol 模式：执行全部代码后，直接从运行时的
                # 全局变量字典 _global_vars 里取指定名字变量的值当答案
                # （如约定俗成的变量名 "answer"）。
                elif answer_symbol:
                    timeout(timeout_length)(runtime.exec_code)('\n'.join(code))
                    result = runtime._global_vars[answer_symbol]
                # answer_expr 模式：执行全部代码后，再把配置的表达式
                # 求值一次，其值即答案。
                elif answer_expr:
                    timeout(timeout_length)(runtime.exec_code)('\n'.join(code))
                    result = timeout(timeout_length)(runtime.eval_code)(answer_expr)
                # 默认（PoT）模式：前 n-1 行当语句执行，最后一行求值当答案。
                # timeout(秒数)(函数) 是 timeout_decorator 的用法：把函数
                # 包装成限时版本，超时会抛异常中断执行。
                else:
                    timeout(timeout_length)(runtime.exec_code)('\n'.join(code[:-1]))
                    result = timeout(timeout_length)(runtime.eval_code)(code[-1])
            # 成功执行到这里：report 记为 "Done"。随后做两项健全性检查：
            # str(result) 确认结果能转成字符串；pickle.dumps(result) 确认
            # 结果能被序列化——只有可序列化的对象才能从子进程传回父进程，
            # 不可序列化的结果在这里就会抛异常、按失败处理。
            report = "Done"
            str(result)
            pickle.dumps(result) # serialization check
        # 裸 except 捕获一切异常（超时、语法错误、运行时错误、序列化
        # 失败都算）：result 置空串；report 取 traceback 文本的倒数第二行
        # ——通常是 "XxxError: 错误消息" 这一行，简明地说明失败原因。
        except:
            result = ''
            report = traceback.format_exc().split('\n')[-2]
        return result, report

    # apply：执行单段代码的便捷入口——把它包成单元素列表交给
    # batch_apply 批量接口，再取出第一个（也是唯一一个）结果。
    # 返回：(result 结果字符串, report 报告字符串)。
    def apply(self, code):
        return self.batch_apply([code])[0]

    # truncate：截断过长字符串——超过 max_length（默认 400）时保留
    # 前一半与后一半、中间用 "..." 连接。防止模型输出或执行结果
    # 撑爆日志与结果文件。
    @staticmethod
    def truncate(s, max_length=400):
        half = max_length // 2
        if len(s) > max_length:
            s = s[:half] + "..." + s[-half:]
        return s

    # ----------------------------------------------------------------------
    # batch_apply：批量执行多段代码（本类的核心方法）。
    # 流程：
    #   1) process_generation_to_code 把每段代码切成行列表；
    #   2) 打开 pebble ProcessPool（⚠ 工作进程数被写死为最多 1 个，
    #      批量执行实际是串行，见下方行内说明）；
    #   3) 用 functools.partial 把 execute 的配置参数预先绑定好，
    #      得到只接收"代码行列表"的新函数，交给 pool.map 逐任务调度；
    #      map 的 timeout 参数是 pebble 的关键能力：单个任务超时即杀掉
    #      工作进程，结果迭代到它时抛 TimeoutError；
    #   4) while 循环逐个收集结果：正常 -> 追加 (result, report)；
    #      超时 -> 追加占位 ("", "Timeout Error") 并计数；其他异常 ->
    #      打印后 exit() 终止整个评测进程（⚠ 处理方式偏激进）；
    #      代码段超过 100 条时显示 tqdm 进度条；
    #   5) 后处理：结果与报告统一转字符串、去首尾空白、超长按 truncate
    #      截断，按输入顺序打包返回。
    # 输入：batch_code —— 代码字符串列表。
    # 输出：[(结果, 报告), ...] 列表，与输入一一对应。
    # ----------------------------------------------------------------------
    def batch_apply(self, batch_code):
        all_code_snippets = self.process_generation_to_code(batch_code)

        timeout_cnt = 0
        all_exec_results = []
        # 被注释的一行是原始实现：工作进程数 = min(代码段数, CPU 核心数)。
        # ⚠ 疑似遗留问题（仅说明不修改）：当前实现把上限写死为 1，
        # 即无论多少段代码都只用 1 个工作进程串行执行，批量并行被禁用。
        # with ProcessPool(max_workers=min(len(all_code_snippets), os.cpu_count())) as pool:
        with ProcessPool(max_workers=min(len(all_code_snippets), 1)) as pool:
            # partial 偏函数应用：把 self.execute 的各个配置参数预先绑定，
            # 生成一个"只接收代码行列表"的新函数 executor，
            # pool.map 就能把它统一应用到每个任务上。
            executor = partial(
                self.execute,
                get_answer_from_stdout=self.get_answer_from_stdout,
                runtime=self.runtime,
                answer_symbol=self.answer_symbol,
                answer_expr=self.answer_expr,
                timeout_length=self.timeout_length, # this timeout not work
                auto_mode=True
            )
            # pool.map：把每个"代码行列表"当一个任务调度执行。
            # timeout 参数是 pebble 的能力：单任务超过时限即杀掉对应
            # 工作进程，之后迭代结果到该任务时会抛 TimeoutError。
            future = pool.map(executor, all_code_snippets, timeout=self.timeout_length)
            iterator = future.result()

            if len(all_code_snippets) > 100:  
                progress_bar = tqdm(total=len(all_code_snippets), desc="Execute")  
            else:  
                progress_bar = None 

            # 逐个收集执行结果：next(iterator) 每次取一个任务的结果——
            # StopIteration 表示全部收完，正常退出循环；
            # TimeoutError 表示某任务超时被杀，补 ("", "Timeout Error")
            # 占位并计数；其他异常则打印后 exit() 直接终止整个评测进程
            # （⚠ 疑似过于激进，仅说明不修改）。
            while True:
                try:
                    result = next(iterator)
                    all_exec_results.append(result)
                except StopIteration:
                    break
                except TimeoutError as error:
                    print(error)
                    all_exec_results.append(("", "Timeout Error"))
                    timeout_cnt += 1
                except Exception as error:
                    print(error)
                    exit()
                if progress_bar is not None:
                    progress_bar.update(1) 
            
            if progress_bar is not None:
                progress_bar.close() 

        # 后处理：结果与报告统一转字符串、去首尾空白，超过 400 字符的
        # 用 truncate 截断（保头尾、中间省略号），按输入顺序打包返回。
        batch_results = []
        for code, (res, report) in zip(all_code_snippets, all_exec_results):
            # post processing
            res, report = str(res).strip(), str(report).strip()
            res, report = self.truncate(res), self.truncate(report)
            batch_results.append((res, report))
        return batch_results


# _test：手工测试函数（开发调试用）。准备一段"用 SymPy 求矩阵零空间
# （nullspace，即 Ax=0 的全部解空间）基向量并 print 结果"的代码，
# 用 get_answer_from_stdout=True 的 PythonExecutor 执行并打印捕获到的
# 标准输出。注意：函数体内含三引号多行字符串（测试代码正文），
# 字符串内部不能添加任何内容。直接运行本文件时执行。
def _test():
    batch_code = [
        """
from sympy import Matrix

def null_space_basis():
    # Define the matrix
    A = Matrix([[3, 3, -1, -6], [9, -1, -8, -1], [7, 4, -2, -9]])

    # Compute the basis for the null space
    basis = A.nullspace()

    # Round the elements of the basis vectors to three decimal places
    basis_rounded = [v.evalf(3) for v in basis]

    return basis_rounded

result = null_space_basis()
print(result)
        """
    ]

    executor = PythonExecutor(get_answer_from_stdout=True)
    predictions = executor.apply(batch_code[0])
    print(predictions)


# 只有直接运行本文件（python python_executor.py）而不是被 import 时，
# 才执行下面的测试函数。
if __name__ == '__main__':
    _test()