CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 deepspeed main.py --choose_model qwen_linear --basepath /home/wjp/pretrained_models/Qwen2.5-0.5B-Instruct --trainpath /home/wjp/projects/EAGLE/data/qwen2_data/sft_data/all_filtered_500.jsonl --savedir /home/wjp/projects/EAGLE/eagle/checkpoint/qwen_linear_new_all --deepspeed_config ds_config.json> ../logs/qwen_linear_new_all.log






CUDA_VISIBLE_DEVICES=0 python benchmark.py \
    --base_model_path /home/wjp/pretrained_models/Qwen2.5-0.5B-Instruct \
    --ea_model_path /home/wjp/projects/EAGLE/eagle/checkpoint/qwen_filtered_500/state_5 \
    --few_shots \
    --model_type qwen2 \
    --depth 3 \
    --top_k 1 \
    --total_token 4 \
    --dataset_name sum




export PYTHONPATH=/mnt/nas/wangjiaping/EAGLE

# CUDA_VISIBLE_DEVICES=1 python benchmark.py \
#     --base_model_path /home/wjp/pretrained_models/Qwen2.5-0.5B-Instruct \
#     --ea_model_path /home/wjp/projects/EAGLE/eagle/checkpoint/qwen_linear_new_new_filtered_500/state_6 \
#     --few_shots \
#     --model_type qwen3 \
#     --depth 3 \
#     --top_k 1 \
#     --total_token 4 \
#     --dataset_name humaneval



CUDA_VISIBLE_DEVICES=0 python benchmark.py \
    --base_model_path /mnt/nas/wangjiaping/pretrained_models/Qwen3-8B \
    --ea_model_path /mnt/nas/wangjiaping/projects/SpecForge/outputs/linear_attn/epoch_2_step_75000 \
    --few_shots \
    --model_type qwen3 \
    --depth 3 \
    --top_k 1 \
    --total_token 4 \
    --dataset_name gsm8k \
    --output_path /mnt/nas/wangjiaping/projects/eagle3_output/qwen3-linear-eagle3/gsm8k.jsonl


CUDA_VISIBLE_DEVICES=0 python benchmark.py \
    --base_model_path /mnt/nas/wangjiaping/pretrained_models/Qwen3-8B \
    --ea_model_path /mnt/nas/wangjiaping/projects/SpecForge/outputs/softmax_attn/epoch_2_step_75000 \
    --few_shots \
    --model_type qwen3 \
    --depth 3 \
    --top_k 1 \
    --total_token 4 \
    --dataset_name gsm8k \
    --output_path /mnt/nas/wangjiaping/projects/eagle3_output/qwen3-linear-eagle3/gsm8k.jsonl



# 测试mt-bench
CUDA_VISIBLE_DEVICES=0 python gen_ea_answer_llama3chat.py \
    --base-model-path /disk3/wjp/pretrained_models/Qwen3-8B \
    --ea-model-path /disk3/wjp/ckpt/qwen3_linear_new_new_compl/state_5 \
    --depth 3 \
    --top-k 1 \
    --total-token 4




# 训练qwq
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 deepspeed main.py \
    --choose_model qwen \
    --basepath /disk1/huggingface/hub/models--Qwen--QwQ-32B/snapshots/976055f8c83f394f35dbd3ab09a285a984907bd0 \
    --trainpath /home/wjp/projects/EAGLE/data/qwen2_data/sft_data/all_filtered_500_train.jsonl \
    --savedir /disk3/wjp/ckpt/qwq \
    --deepspeed_config ds_config.json


# baseline测试
CUDA_VISIBLE_DEVICES=0 python benchmark.py     \
    --base_model_path /mnt/nas/wangjiaping/pretrained_models/Qwen3-8B     \
    --ea_model_path /mnt/nas/wangjiaping/projects/SpecForge/outputs/linear_attn/epoch_4_step_125000       \
    --model_type qwen3     --depth 3     --top_k 10     --total_token 30      \
    --output_path /mnt/nas/wangjiaping/projects/eagle3_output/qwen3-linear-eagle3/gsm8k.jsonl \
    --use_tree \
    --few_shots \
    --vanilla \
    --max-new-tokens 256 \
    --dataset_name longbench


# eagle3测试
CUDA_VISIBLE_DEVICES=1 python benchmark.py     \
    --base_model_path /mnt/nas/wangjiaping/pretrained_models/Qwen3-8B     \
    --ea_model_path /mnt/nas/wangjiaping/projects/SpecForge/outputs/linear_attn/epoch_4_step_125000       \
    --model_type qwen3      \
    --output_path /mnt/nas/wangjiaping/projects/eagle3_output/qwen3-linear-eagle3/gsm8k.jsonl \
    --use_tree \
    --few_shots \
    --max-new-tokens 256 \
    --depth 3     --top_k 10     --total_token 30     --dataset_name alpaca 

CUDA_VISIBLE_DEVICES=1 python benchmark.py     \
    --base_model_path /mnt/nas/wangjiaping/pretrained_models/Qwen3-8B     \
    --ea_model_path /mnt/nas/wangjiaping/projects/SpecForge/outputs/softmax_attn/epoch_2_step_75000       \
    --model_type qwen3       \
    --output_path /mnt/nas/wangjiaping/projects/eagle3_output/qwen3-linear-eagle3/gsm8k.jsonl \
    --use_tree \
    --few_shots \
    --max-new-tokens 256 \
    --depth 3     --top_k 1     --total_token 3 --dataset_name gsm8k


# mt-bench 测试
CUDA_VISIBLE_DEVICES=0 python gen_ea_answer_qwen3.py \
    --ea-model-path /mnt/nas/wangjiaping/projects/SpecForge/outputs/linear_attn/epoch_4_step_125000     \
    --base-model-path /mnt/nas/wangjiaping/pretrained_models/Qwen3-8B     \
    --max-new-token 256     \
    --temperature 0 \
    --use-eagle3 \
    --depth 2 \
    --top-k 10 \
    --total-token 30 \
    --temperature 0 \
    