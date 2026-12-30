# ============================================================================
# test.sh —— 评测脚本：测一测训练好的模型数学能力有多强
# ============================================================================
# 用法：bash scripts/test.sh   （跑之前必须改路径，见下方【必改】标注）
#
# 整体流程分两步：
#   第 1 步（merge）：训练时模型被 FSDP 切片保存在多张卡各自的
#       checkpoint 分片里，评测前要先用 verl 的 model_merger 工具把分片
#       合并成一个标准的 HuggingFace 格式模型目录；
#   第 2 步（evaluate）：调用 agentpo/evaluation/math_eval.py，
#       用 vLLM 在 5 个数学基准（AIME24、MATH500、OlympiadBench、
#       Minerva Math、AMC23）上批量做题并判分。
#
# set -ex 是 bash 的调试开关：
#   -e：任何命令出错立刻退出（不带病运行）；
#   -x：执行每条命令前先把它打印出来（方便看清实际跑了什么）。
set -ex

# 用几号 GPU 卡做评测（这里只评测、不训练，一张卡通常够）
export CUDA_VISIBLE_DEVICES=5
# vLLM 多进程用 spawn 方式启动（Windows/某些 Linux 环境下 fork 会死锁，
# spawn 更稳；这是 vLLM 官方推荐的设置）
export VLLM_WORKER_MULTIPROC_METHOD="spawn"

# ---- 实验标记（只影响输出目录命名，随便改）----
# 【已知小坑-原样保留】LOSS_TYPE 名字里的 dapo_7B/focal_1.5B 是作者旧实验
# 的遗留命名，与 AgentPO 无关，仅用于拼输出目录名。
LOSS_TYPE="dapo_7B_passk_1.5" # focal_1.5B
# STEP="last"：想评测第几步的 checkpoint（last=最后一步；也可填数字如 100）
STEP="last"

# 【必改！】checkpoint_path：训练产出的 actor 分片 checkpoint 目录。
# 【已知小坑-原样保留】下面第 1 步合并命令用到的 ${checkpoint_path}
# 只存在于被注释掉的行里，当前脚本并没有给它赋值——直接运行会因
# 路径为空而失败。使用前请取消注释并改成你自己的路径，例如：
# checkpoint_path=$HOME/runs/AgentPO/<实验名>/last/actor
# checkpoint_path=/home/sunl/verl_rl/runs/DAPO/DAPO-Qwen2.5-7B/last/actor
# 【必改！】MERGE_MODEL_PATH：合并后模型的输出目录（也是第 2 步评测的输入）。
# MERGE_MODEL_PATH=/home/sunl/verl_rl/runs/DAPO/DAPO-Qwen2.5-7B/merged_hf_model_${STEP}
MERGE_MODEL_PATH=/home/sunl/verl_rl/runs/EXPO/DAPO-Qwen2.5-7B
# 也可以直接评测一个现成的 HuggingFace 模型（跳过训练产出），如下一行：
# MERGE_MODEL_PATH=/home/sunl/verl_rl/ckpts/Qwen_Qwen2.5-Math-7B

# 评测结果（每题的模型输出 jsonl、判分明细、汇总指标）保存目录
OUTPUT_DIR="runs/${LOSS_TYPE}_${STEP}"

# 提示词模板类型：math_eval.py 内置了多种出题模板（不同模型的官方推荐
# 格式不同）。qwen25-math-cot-extra 是 Qwen2.5-Math 系列用的"思维链"
# （CoT=Chain-of-Thought，让模型一步步推理再给答案）模板；行尾备注
# 说明还有 llama3 风格可选。模板内容在 evaluation/examples.py 里。
PROMPT_TYPE="qwen25-math-cot-extra"  #  llama3

# ---- 评测规模与采样设置 ----
# MAX_K=128：每道题采样 128 次回答（配合 pass@k 指标：128 次里只要
# 有一次答对就算"通过"，衡量模型的探索上限；同时也报告平均准确率 avg@k）
MAX_K=128
# USE_PASS_K=true：启用 pass@k 统计
USE_PASS_K=true
# 评测哪些基准数据集（逗号分隔）：
#   aime24=2024 美国数学邀请赛（30 题，很难）
#   math500=MATH 数据集的 500 题子集（最常用的标尺）
#   olympiadbench=奥数级题
#   minerva_math=Google Minerva 论文用的数学题
#   amc23=2023 美国数学竞赛
# 下一行被注释的版本多了 aime25（2025 年试题）
DATA_NAME="aime24,math500,olympiadbench,minerva_math,amc23"
# DATA_NAME="aime24,aime25,math500,olympiadbench,minerva_math,amc23"
# 用数据集的哪个分片（test=测试集）
SPLIT="test"

# NUM_TEST_SAMPLE=-1：每个数据集取多少题，-1=全部
# SEED=0：随机种子（保证采样可复现）
# START=0 / END=-1：题目范围（从第 0 题到最后；用于把大数据集切给多人分跑）
NUM_TEST_SAMPLE=-1
SEED=0
START=0
END=-1

# ---- 生成参数 ----
# TEMPERATURE=1.5：很高的温度 = 故意让 128 次采样"放开了随机多样化"，
# 这是 pass@k 评测的标准做法（温度低了 128 次答案雷同，pass@k 没意义）
# TOP_P/TOP_K：核采样/前k采样阈值（1.0/-1 = 基本不限制）
# MAX_TOKENS=2048：每题回答最长 2048 token
TEMPERATURE=1.5
TOP_P=1.0
TOP_K=-1
MAX_TOKENS=2048

# 下面被注释的一组是"常规评测"参数（温度 0.6、限 top_p/top_k、
# 允许最长 32000 token 的超长推理，适合 Qwen3 之类的推理模型）：
# TEMPERATURE=0.6
# TOP_P=0.95
# TOP_K=20
# MAX_TOKENS=32000

# merge checkpoints
# ---- 第 1 步：合并 FSDP 分片 checkpoint → 标准 HuggingFace 模型 ----
# model_merger 是 verl 自带的工具脚本：把训练时按卡切分保存的模型分片
# （--local_dir 指向 .../global_step_x/actor 这类目录）拼回一个完整模型
# 存到 --target_dir。backend fsdp 表示分片格式是 FSDP 的。
# 【提醒】如前所述 ${checkpoint_path} 当前未定义，运行前必须先赋值！
# （这也是一条 \ 续行命令，中间不能插注释行）
python ../verl/scripts/model_merger.py merge  \
    --backend fsdp \
    --local_dir  ${checkpoint_path} \
    --target_dir  ${MERGE_MODEL_PATH} \

# evaluate dataset
# ---- 第 2 步：正式评测 ----
# TOKENIZERS_PARALLELISM=false：关闭分词器多线程（评测进程本来就多，
# 再开分词多线程容易死锁，HuggingFace 官方建议关掉）。
# 行首的 "环境变量=值 \" + 换行接命令：表示只为这一条命令临时设置该变量。
# python -u：不缓冲输出，日志实时打印（-u = unbuffered）。
# 后面每个 --xxx 都是 math_eval.py 的命令行参数（argparse 风格），
# 含义与上方 shell 变量一一对应；--use_vllm 表示用 vLLM 引擎加速推理，
# --save_outputs 把每题的模型原始输出存成 jsonl（方便事后复查错例），
# --overwrite 覆盖旧结果，--gpu_memory_utilization 0.9 表示 vLLM 最多
# 占用 90% 显存。（同样是 \ 续行命令，中间不能插注释行）
TOKENIZERS_PARALLELISM=false \
python -u "agentpo/evaluation/math_eval.py" \
    --model_name_or_path ${MERGE_MODEL_PATH} \
    --max_tokens_per_call ${MAX_TOKENS} \
    --data_name ${DATA_NAME} \
    --data_dir "evaluation/data" \
    --output_dir ${OUTPUT_DIR} \
    --split ${SPLIT} \
    --prompt_type ${PROMPT_TYPE} \
    --num_test_sample ${NUM_TEST_SAMPLE} \
    --seed ${SEED} \
    --temperature ${TEMPERATURE} \
    --top_p ${TOP_P} \
    --top_k ${TOP_K} \
    --n_sampling ${MAX_K} \
    --start ${START} \
    --end ${END} \
    --use_vllm \
    --save_outputs \
    --overwrite \
    --gpu_memory_utilization 0.9 \
    --use_pass_k ${USE_PASS_K} \

# （下面这行原本就被注释：评测完删掉合并出的大模型目录以省磁盘；
#   需要时取消注释即可。我们保持原样未动。）
# rm -rf ${MERGE_MODEL_PATH}