#!/usr/bin/env bash
# ============================================================================
# train.sh —— AgentPO 训练启动脚本（一键开训的"总开关"）
# ============================================================================
# 用法（在仓库根目录、Linux + NVIDIA GPU 环境下）：
#     CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train.sh
#
# 它做的事：先把几十个超参数定义成 shell 变量（方便你集中修改），
# 最后一条 python3 -m agentpo.main_dapo 命令把这些变量以"key=value" 的形式传给 Hydra 配置系统，启动强化学习训练。
#
# 【跑之前必须改的地方】
#   1. 下面的 HOME：改成你机器上的项目根目录；
#   2. MODEL_PATH：协作者模型（被训练的小模型）的权重目录；
#   3. 数据文件路径：math8k 的 parquet 文件；
#   4. agentpo/llm_fn.py：执行者大模型的 API 地址（原地址是作者内网！）；
#   5. trainer.n_gpus_per_node：改成你实际的 GPU 数。
#
# 【本脚本对应的实验】exp_name 说明了配置：
# assistant 模式（协作者给提示）+ 协作者是 Qwen2.5-3B + 执行者是 Llama-3.2-3B + 用 500 道难题训练。
# ============================================================================

# 【新增】回到仓库根目录，保证 Hydra 的 searchpath 相对路径、数据相对路径都正确
cd "$(dirname "$0")/.."

# 【新增】把仓库根目录和 agentpo/ 目录加进 PYTHONPATH。
# 原因：reward_manager_agentpo.py 里是绝对导入 from llm_fn import ...，
# 只有 agentpo/ 目录在 sys.path 里才能找到 llm_fn 模块，否则报 ModuleNotFoundError。
export PYTHONPATH="$(pwd):$(pwd)/agentpo:${PYTHONPATH}"

# 项目名和实验名：只用于日志目录组织和 TensorBoard 显示，随便起
project_name='AgentPO'
exp_name='assistant_Qwen2.5-3B_API_1'

# ---- 算法选择 ----
# adv_estimator=grpo：优势估计器用 GRPO（Group Relative Policy Optimization，组相对策略优化）。
# 大白话：同一道题让模型答 n 次（一组），组内"答对的比答错的好"——用组内奖励的相对高低（减均值除标准差）当作优势值，
# 这样就不需要像 PPO 那样单独训练一个价值网络(Critic)，省一半显存。
adv_estimator=grpo

# ---- KL 正则（全部关闭）----
# KL 散度：衡量"训练中的模型"和"初始模型"的输出分布差多远。
# 很多 RLHF 方案用 KL 惩罚防止模型跑偏，但 DAPO/GRPO 一系工作发现在数学任务上关掉 KL 效果更好，所以这里系数全设 0。
use_kl_in_reward=False
kl_coef=0.0
use_kl_loss=False
kl_loss_coef=0.0

# ---- PPO 裁剪比例（DAPO 的 "Clip-Higher" 技巧）----
# PPO 更新时会限制"新策略相对旧策略的变化幅度"：概率比超出 [1-clip_ratio_low, 1+clip_ratio_high] 就裁剪掉梯度。
# DAPO 的创新：把上界(0.28)设得比下界(0.2)高，给"低概率 token 变高"留更大空间，鼓励模型探索新表达，避免熵坍缩（输出越来越死板）。
clip_ratio_low=0.2
clip_ratio_high=0.28

# ---- 长度设置（单位都是 token 数）----
# max_prompt_length：题目（协作者的输入）最长 256 token，超了截断/过滤。
# 行尾的 # 4096 是作者留的备注（原版 DAPO 用 4096），不是生效值！
# max_response_length：协作者回答（提示/评语）最长 768 token。
max_prompt_length=256    #  4096
max_response_length=768  # 768, 1500, 2048, 4096

# 超长缓冲惩罚（DAPO 的 "Overlong Punishment"）：回答快写到长度上限时
# 按比例扣分，惩罚"话说不完被硬截断"的样本。本项目关闭了此功能。
enable_overlong_buffer=False
overlong_buffer_len=$((1024 * 4))
overlong_penalty_factor=1.0

# 损失聚合方式 token-mean：所有 token 的损失求平均
# （另一种常见选择 seq-mean-token-mean 是先按句子平均再平均；token-mean 下长回答的每个 token 权重相同）
loss_agg_mode="token-mean"

# ---- 动态采样（DAPO 的 "Dynamic Sampling"，本项目关闭）----
# 思想：一道题的 n 个回答如果全对或全错，组内优势全为 0，
# 这批数据白算。开启后会把这种"零方差组"过滤掉、继续生成新批次
# 直到凑够有效样本。enable_filter_groups=False 表示不过滤（全收）。
enable_filter_groups=False
filter_groups_metric=acc
max_num_gen_batches=10

# ---- 批量大小（这几个数的关系容易绕晕，仔细读）********************************************************************************----
# train_prompt_bsz=4：每个训练步真正用于更新的题目数
# gen_prompt_bsz=12：每轮生成的题目数（=4*3，为过滤模式预留余量，过滤关闭时多生成的部分也会被截断到训练批量）
# n_resp_per_prompt=16：每道题让协作者生成 16 条不同回答
#   （GRPO 的"组"就是这 16 条；组内比较谁帮执行者帮得更好）
# 所以每步实际处理的序列数 = 4 题 * 16 回答 = 64 条
# train_prompt_mini_bsz=4：一次参数更新用的题目数（与 train_prompt_bsz 相同 = 每批数据只更新一次参数，即 on-policy 风格）
train_prompt_bsz=4
gen_prompt_bsz=$((train_prompt_bsz * 3))
n_resp_per_prompt=16  # 4
train_prompt_mini_bsz=4

# ---- Ray 集群规模 ----
# NNODES=1：单机（用几台机器跑；单机多卡就保持 1）
# Ray
NNODES=1

# Paths
# 【必改！】HOME=项目在你机器上的根目录  ckpts 里面下载 Qwen2.5-3B-Instruct   data 里面准备数据*****************************************
# 注意：这里覆盖了 shell 内置的 $HOME（用户主目录）变量——原作者图省事的
# 写法，副作用是本脚本运行期间 $HOME 不再指向你的用户主目录。
HOME="/home/agentpo"

## model
# MODEL_PATH=【被训练的协作者模型】的 HuggingFace 权重目录。
# 论文用 Qwen2.5-3B-Instruct 这类小模型当协作者（下面被注释的几行是作者试过的其他候选：Qwen2.5-Math-7B / Math-1.5B / Llama-3.2-3B）。
# MODEL_PATH=$HOME/ckpts/Qwen_Qwen2.5-Math-7B
MODEL_PATH=$HOME/ckpts/Qwen2.5-3B-Instruct
# MODEL_PATH=$HOME/ckpts/Qwen_Qwen2.5-Math-1.5B
# MODEL_PATH=$HOME/ckpts/unsloth_Llama-3.2-3B-Instruct

# 训练产出（checkpoint、TensorBoard 日志）保存目录
CKPTS_DIR=$HOME/runs/$project_name/$exp_name

# 【新增】推理日志（逐条记录）落到 checkpoint 目录旁，并用实验名区分 run_id。
# 原因：Hydra 启动后会把 cwd 切到 outputs/日期/时间/ 下，若用默认路径，
# 日志会散落在 Hydra 运行目录里难找；这里显式指定到 CKPTS_DIR 下。
export AGENTPO_LOG_PATH=$CKPTS_DIR/reasoning_log.jsonl
export AGENTPO_RUN_ID=$exp_name
# 【新增】提前建好日志/checkpoint 目录。reward_manager 在启动早期就会
# open(AGENTPO_LOG_PATH, "a")，若目录不存在会 FileNotFoundError。
mkdir -p "$CKPTS_DIR"

## data
# 训练数据：math8k 数据集里筛出的 1000 道"难题"（论文实验再截取前 500 道，见下面 dataset_num=500）。
# 文件名带 solutions 表示每道题还配了执行者模型预先写好的初始解答
# （critic 模式挑错要用；assistant 模式虽然用不到 solutions，但两种模式共用同一份数据文件）。
# 被注释的两行是不带 solutions 的旧版文件名。
# math_train_hard1000_path=$HOME/data/math8k/math8k_hard_1000.parquet
# math_test_path=$HOME/data/math8k/test.parquet
math_train_hard1000_path=$HOME/data/train_level3to5_100.parquet
math_test_path=$HOME/data/test_level3to5_100.parquet

# 拼成 Hydra 需要的 Python 列表字符串形式：['路径1','路径2',...]
# （verl 的 data.train_files 配置项接受文件列表）
TRAIN_FILE="['$math_train_hard1000_path']"
TEST_FILE="['$math_test_path']"

# Algorithm
# ---- 采样参数（控制 rollout 生成回答时的"随机程度"）----
# temperature=1.0：温度。越高输出越随机多样，越低越保守。训练时用 1.0 保持充分探索（GRPO 需要组内回答有对有错才有学习信号）。
# top_p=1.0：核采样阈值，1.0 = 不裁剪候选词（配合高温度做探索）。
# top_k=-1 # 0 for HF rollout, -1 for vLLM rollout（行尾是作者备注：vLLM 引擎里 -1 表示不限制候选词数量）
# val_top_p=0.7：验证/评测时用更保守的 0.7（评估要稳定反映真实水平）。
temperature=1.0
top_p=1.0
top_k=-1 # 0 for HF rollout, -1 for vLLM rollout
val_top_p=0.7

# Performance Related Parameter
# ---- 性能参数（不影响算法效果，只影响显存/速度）----
# sp_size=2：Ulysses 序列并行度——把一条长序列切成 2 段放到 2 张卡上协同计算（省单卡显存、加速长序列）。
# use_dynamic_bsz=True：动态批大小——不按"条数"而按"总 token 数"凑批，长短不一的样本能装得更满，GPU 利用率更高。
# actor/infer_ppo_max_token_len：动态批的 token 上限（=题目+回答的总长）。
# offload=True：FSDP 参数/优化器状态在不用时搬到 CPU 内存（省显存，代价是来回搬运慢一点）——小显存跑大模型的常用手段。
# gen_tp=2：vLLM 生成引擎的张量并行度（一个模型切到 2 张卡上做推理）。
sp_size=2
use_dynamic_bsz=True
actor_ppo_max_token_len=$((max_prompt_length + max_response_length))
infer_ppo_max_token_len=$((max_prompt_length + max_response_length))
offload=True
gen_tp=2

# add focal weight
# ---- AgentPO 特有配置（本项目的灵魂所在）----
# dataset_num=500：只用训练文件的前 500 道题（论文设置）。
# reward_manager=agentpo：选择 AgentPO 专用奖励管理器（agentpo/reward_manager_agentpo.py——调执行者解题、按执行者对错给奖励）。
# actor_model=Llama-3.2-3B：【执行者】用哪个大模型（行尾注释列出了可选值：
#   本地部署的 Llama-3.1-8B、Qwen2.5-7b、Qwen3-4b，或云端 Qwen-plus 等；地址在 agentpo/llm_fn.py 里配置）。执行者固定不训练！
# cooperation_mode=assistant：合作模式（行尾注释：可选 critic / assistant）。
# custom_dataset：自定义数据集类的文件路径（verl 会动态加载其中的 RLHFCustomDataset，见 rl_dataset.py）。
# return_raw_chat=False：不需要把原始对话消息传给 rollout 后端。
dataset_num=-1
reward_manager=agentpo
actor_model=actor-api # Llama-3.2-3B Llama-3.1-8B, Qwen2.5-7b, Qwen3-4b, Qwen-plus-uaes-1206
cooperation_mode=assistant #  critic assistant
custom_dataset=$HOME/agentpo/rl_dataset.py
return_raw_chat=False

# ============================================================================
# 【正式启动训练】
# python3 -m agentpo.main_dapo：以模块方式运行 agentpo/main_dapo.py（训练总入口）。
# 后面每一行 "xxx.yyy=${变量} \" 都是一条 Hydra 配置覆盖项：
#   - 点号是配置层级（如 actor_rollout_ref.actor.optim.lr = 模型→actor→优化器→学习率）；
#   - 行尾的 \ 是 bash 续行符，表示"命令还没完，下一行接着"。
#     【所以这 80 多行其实是一条命令，中间不能插入注释行，否则会断开！】
#
# 各配置组速查（详细含义见各文件内注释）：
#   data.*                 → 数据：文件路径、题目字段名(problem)、自定义数据集类、
#                            长度上限、批量大小（rl_dataset.py 使用）
#   actor_rollout_ref.*    → 被训练的协作者模型：rollout=生成回答(vLLM)，
#                            actor=训练更新(FSDP)，ref=参考模型；
#                            含学习率、裁剪比例、显存优化开关等
#   algorithm.*            → 算法：grpo 优势估计、合作模式、动态采样过滤、KL 开关
#   reward_model.*         → 奖励：reward_manager=agentpo（核心！）、执行者模型名、
#                            超长惩罚配置；custom_reward_function.path 指向判分函数
#   trainer.*              → 训练器：GPU 数、日志方式、验证/存档频率、轮数、输出目录
#
# 【已知小坑-原样保留】下面 use_focal_weight / use_balance_weight / use_thres_weight / focal_gamma 四个变量在本脚本里从未赋值，
# bash 会把它们展开成空字符串（Hydra 收到 "key=" 即置为 null）。效果上等于关闭这几个
# dp_actor.py 里的实验性加权功能；若想启用，需在上方自己补上变量定义，例如 use_focal_weight=True、focal_gamma=1.5。
# ============================================================================
python3 -m agentpo.main_dapo \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${TEST_FILE}" \
    data.prompt_key=problem \
    data.truncation='left' \
    data.custom_cls.path=${custom_dataset} \
    data.custom_cls.name='RLHFCustomDataset' \
    data.dataset_num=${dataset_num} \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.return_raw_chat=${return_raw_chat} \
    data.gen_batch_size=${gen_prompt_bsz} \
    data.train_batch_size=${train_prompt_bsz} \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    algorithm.adv_estimator=${adv_estimator} \
    algorithm.cooperation_mode=${cooperation_mode} \
    algorithm.use_kl_in_reward=${use_kl_in_reward} \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    algorithm.filter_groups.enable=${enable_filter_groups} \
    algorithm.filter_groups.max_num_gen_batches=${max_num_gen_batches} \
    algorithm.filter_groups.metric=${filter_groups_metric} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len} \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz} \
    actor_rollout_ref.actor.fsdp_config.param_offload=${offload} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${offload} \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=${sp_size} \
    actor_rollout_ref.actor.use_focal_weight=${use_focal_weight} \
    actor_rollout_ref.actor.use_balance_weight=${use_balance_weight} \
    actor_rollout_ref.actor.use_thres_weight=${use_thres_weight} \
    actor_rollout_ref.actor.focal_gamma=${focal_gamma} \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp} \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=$((max_prompt_length + max_response_length)) \
    actor_rollout_ref.rollout.temperature=${temperature} \
    actor_rollout_ref.rollout.top_p=${top_p} \
    actor_rollout_ref.rollout.top_k="${top_k}" \
    actor_rollout_ref.rollout.max_num_seqs=${actor_ppo_max_token_len} \
    actor_rollout_ref.rollout.val_kwargs.temperature=${temperature} \
    actor_rollout_ref.rollout.val_kwargs.top_p=${val_top_p} \
    actor_rollout_ref.rollout.val_kwargs.top_k=${top_k} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=${offload} \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=${sp_size} \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
    custom_reward_function.path=$HOME/agentpo/reward_fn.py \
    reward_model.reward_manager=${reward_manager} \
    reward_model.actor_model=${actor_model} \
    reward_model.overlong_buffer.enable=${enable_overlong_buffer} \
    reward_model.overlong_buffer.len=${overlong_buffer_len} \
    reward_model.overlong_buffer.penalty_factor=${overlong_penalty_factor} \
    trainer.logger=['console','tensorboard'] \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes="${NNODES}" \
    trainer.val_before_train=True \
    trainer.test_freq=100 \
    trainer.save_freq=100 \
    trainer.total_epochs=1 \
    trainer.default_local_dir="${CKPTS_DIR}" \
    trainer.resume_mode=auto "$@"
