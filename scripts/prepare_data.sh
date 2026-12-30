#!/usr/bin/env bash
# 数据准备：下载 MATH500 + 切分（训练100/测试100，固定seed）
set -e

# 国内镜像（你的长期习惯）
export HF_ENDPOINT=https://hf-mirror.com

cd "$(dirname "$0")/.."     # 回到仓库根目录
mkdir -p data

# 1. 下载 MATH500 并转 parquet（也可直接 python 内下载）
python scripts/prepare_math500.py

# 2. 校验产出
ls -lh data/*.parquet
