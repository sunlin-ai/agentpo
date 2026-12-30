"""
trajectory.py —— 处理"工具集成推理"(tool-integrated reasoning)文本与结构化轨迹的互相转换。

背景:让模型边推理边写 Python 代码解题时,模型输出是一段交替出现的纯文本——
推理文字(rationale)→ ```python 代码块(program)→ ```output 执行结果(output)→ 再推理……
(文件开头原有的字符串常量就展示了这种格式。)本模块提供:
  - text_to_trajectory():把这种大文本解析成 [{"role": ..., "content": ...}, ...] 轨迹列表;
  - trajectory_to_text():反向拼回文本;
  - extract_program():从轨迹中抽取"可整体重新执行"的 Python 程序;
  - extract_program_output():用正则抽取 ```output 围栏里的执行结果;
  - is_execution_success():用错误关键词粗判一次代码执行是否成功。

math_eval.py 主流程会用到 extract_program():当模型输出以 ``` 结尾(说明它写完一段代码、
在等执行结果)时,把代码抽出来交给 python_executor 真正运行,再把运行结果拼回提示词,
让模型继续下一轮推理(最多 4 轮)。
"""
import re
"""
trajcectory:
[
    {"role": "rationale", "content": "..."},
    {"role": "program", "content": "..."},
    {"role": "output", "content": "..."},
    {"role": "rationale", "content": "..."},
    ...
]
"""

# 把模型输出的交错文本(推理/代码/执行结果)解析为轨迹列表。
# 输入 traj_str:完整文本;返回 [{"role": "rationale"|"program"|"output", "content": str}, ...]。
# (原函数带一个空 docstring,按"不改已有行"的规则保留,说明写在这里)
def text_to_trajectory(traj_str: str) -> None:
    """
    """
    # 状态机逐行扫描:遇到 ```python 进入 program(代码)状态;program 状态下遇到单独一行 ```
    # 表示代码结束、切换到 output(等待执行结果)状态;```output 行开启结果块、其后的 ``` 结束
    # 结果块并回到 rationale(推理文字)状态;其余行都追加为当前角色的正文内容
    # parse the above interleaved string of raionale, program, output, raionale, program, output, ...
    # output a list of dict
    trajectory = []
    cur_role = "rationale"
    cur_content = ""

    # print(traj_str)
    for i, line in enumerate(traj_str.split("\n")):
        if line == "```python": # program begin
            assert cur_role == "rationale"
            if cur_content:
                trajectory.append({"role": cur_role, "content": cur_content})
                cur_content = ""
            cur_role = "program"
        elif cur_role == "program" and line == "```": # program end
            assert cur_content
            trajectory.append({"role": cur_role, "content": cur_content}) 
            cur_content = ""
            cur_role = "output"
        elif cur_role == "output" and line.startswith("```output"): # output begin
            assert cur_content == ""
        elif cur_role == "output" and line == "```": # output end
            trajectory.append({"role": cur_role, "content": cur_content})
            cur_content = ""
            cur_role = "rationale"
        else: # content
            cur_content += line
            if i < len(traj_str.split("\n")) - 1:
                cur_content += "\n"
    # the last content
    if cur_content:
        trajectory.append({"role": cur_role, "content": cur_content})
    return trajectory


def trajectory_to_text(trajectory: list) -> str:
    """把轨迹列表拼回交错文本(text_to_trajectory 的逆变换)。
    program 内容包上 ```python 围栏,output 内容包上 ```output 围栏,rationale 原样拼接。
    输入:轨迹列表;输出:单个字符串。"""
    text = ""
    for item in trajectory:
        content = item["content"]
        if item["role"] == "program":
            content = f"```python\n{content}```\n"
        elif item["role"] == "output":
            content = f"```output\n{content}```\n"
        text += content
    return text


def is_execution_success(output):
    """粗判一段代码执行输出是否"成功":输出文本(转小写)中不含 error/exception/cannot/nan
    等错误关键词即视为成功。输入:执行输出字符串;输出:True/False。
    注意这是关键词启发式判断,正常输出里恰好含这些词(如打印省略号"...")会被误判。"""
    error_key_words = ["error", "exception", "no algorithms", "no algorithms", "cannot", "nan", "..."]
    success = all([k not in output.lower() for k in error_key_words])
    return success


def extract_program(text:str=None, trajectory:list=None, last_only=False) -> str:
    """从轨迹(或原始文本)中抽取"可整体重新执行"的 Python 程序。

    规则:执行成功的代码块保留;执行失败的代码块丢弃,只抢救其中的 import/from 行并
    插到第一段程序开头(保证依赖不丢);最后一段代码(还不知道执行结果)总是保留;
    除最后一段外,删掉各段里以 print( 开头的行(重跑时由执行器统一收集标准输出)。
    参数:text 与 trajectory 至少提供一个;last_only=True 时只返回最后一段代码。
    输出:拼接好的程序文本;文本解析失败时返回一段必然抛异常的占位代码。
    """
    assert text is not None or trajectory is not None, "Either text or trajectory should be provided."
    if trajectory is None:
        try:
            trajectory = text_to_trajectory(text)
        except:
            return "raise ValueError('Invalid trajectory')"

    program_list = []
    import_lines = []
    for i, item in enumerate(trajectory):
        if item["role"] == "program":
            cur_program = item["content"]
            if i < len(trajectory) - 1:
                assert trajectory[i+1]["role"] == "output"
                output = trajectory[i+1]["content"].strip()
                if is_execution_success(output):
                    program_list.append(cur_program)
                else:
                    # extract import lines only
                    for line in cur_program.split("\n"):
                        if line.startswith("import") or line.startswith("from"):
                            import_lines.append(line)
            else:
                program_list.append(cur_program)
    # add import lines to the first program
    if len(program_list) == 0:
        program_list.append("")
    if len(import_lines) > 0:
        program_list[0] = "\n".join(import_lines) + "\n" + program_list[0]
    for i, program in enumerate(program_list[:-1]):
        program_list[i] = "\n".join([line for line in program.split("\n") if not line.strip().startswith("print(")])

    if last_only:
        program = program_list[-1]
    else:
        program = "\n".join(program_list)
    return program


# 用正则抽出所有 ```output ...``` 围栏里的执行结果;last_only=True 只返回最后一段(没有则返回空串)
def extract_program_output(pred_str, last_only=True):
    """
    extract output between ```output\n...\n```, use regex, there might be multiple outputs, each output may have multiple lines
    """
    outputs = re.findall(r"```output\n(.*?)\n```", pred_str, re.DOTALL)
    if last_only:
        return outputs[-1] if len(outputs) > 0 else ""
    else:
        return outputs


# 自测用例:用一段"中国剩余定理"示例轨迹验证 文本→轨迹→文本 能无损往返(断言相等);
# 直接运行本文件(python trajectory.py)即执行该测试
def _test_str_to_trajectory():
    traj_text = """We can use the Chinese Remainder Theorem to solve this system of congruences. The Chinese Remainder Theorem states that if $n_1, n_2, \ldots, n_k$ are pairwise coprime (i.e., the greatest common divisor of any two of them is 1), and if $a_1, a_2, \ldots, a_k$ are any integers, then there is a number $x$ that satisfies the system of congruences:

$x \equiv a_1 \pmod{n_1}$
$x \equiv a_2 \pmod{n_2}$
$\vdots$
$x \equiv a_k \pmod{n_k}$

Moreover, any two solutions of this system are congruent modulo the product $n_1n_2 \cdots n_k$.

Let's write a function to solve this:

```python
from sympy import symbols, solve

def smallest_x():
    x = symbols('x')
    # Solve the system of congruences
    solution = solve([x - 7, x - 17], x, domain='Z')
    # Return the smallest positive solution
    return min([sol for sol in solution if sol >= 0])

result = smallest_x()
print(result)
```
```output
ValueError: min() arg is an empty sequence
```
The error in the last example is due to the incorrect usage of the `solve` function. The `solve` function is used to solve equations, not congruences. To solve a system of congruences, we can use the `solve_congruence` function from the `sympy.ntheory.modular` module.

Here is the corrected code:

```python
from sympy.ntheory.modular import solve_congruence

def smallest_x():
    # Solve the system of congruences
    solution = solve_congruence(('x', 7, 12), ('x', 17, 11))
    # Return the smallest positive solution
    return solution[0][0]

result = smallest_x()
print(result)
```
```output
good
```
ValueError: too many values to unpack (expected 2)
The error in the last example is due to the incorrect usage of the `solve_congruence` function. The `solve_congruence` function returns a tuple of two elements: the solution and the modulus. We need to unpack these two values correctly.

Here is the corrected code:

```python
from sympy.ntheory.modular import solve_congruence

def smallest_x():
    # Solve the system of congruences
    solution, modulus = solve_congruence(('x', 7, 12), ('x', 17, 11))
    # Return the smallest positive solution
    return solution

result = smallest_x()
print(result)
```"""

    import pprint
    trajectory = text_to_trajectory(traj_text)
    pprint.pprint(trajectory)

    text = trajectory_to_text(trajectory)
    assert text == traj_text

    # print(extract_program(traj_text))


if __name__ == "__main__":
    _test_str_to_trajectory()