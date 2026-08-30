
# Set variables
name="DiffSwap++"
device=0
CKPT="models/DiffSwap++/checkpoints/last.ckpt"

## CelebA ##
Results_dir="results/CelebA/${name}"
CONFIG="models/DiffSwap++/configs/project.yaml"


# Run inference

CUDA_VISIBLE_DEVICES=${device} python scripts/inference_test_bench.py \
    --outdir "${Results_dir}" \
    --config "${CONFIG}" \
    --ckpt "${CKPT}" \
    --scale 3 \
    --n_samples 10 \
    --device_ID ${device} \
    --dataset "CelebA" \
    --ddim_steps 50


## FFHQ ##
CONFIG="models/DiffSwap++/configs/project_ffhq.yaml"
Results_dir="results/FFHQ/${name}"

CUDA_VISIBLE_DEVICES=${device} python scripts/inference_test_bench.py \
    --outdir "${Results_dir}" \
    --config "${CONFIG}" \
    --ckpt "${CKPT}" \
    --scale 3 \
    --n_samples 10 \
    --device_ID ${device} \
    --dataset "FFHQ" \
    --ddim_steps 50


    



