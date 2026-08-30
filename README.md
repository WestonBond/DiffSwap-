# DiffSwap++: 3D Latent-Controlled Diffusion for Identity-Preserving Face Swapping

## Requirements
A suitable [conda](https://conda.io/) environment named `DS` can be created
and activated with:

```
conda create -n "DS" python=3.10.13 -y
conda activate DS
sh setup.sh
```

## 3D Feature Extraction

To set up the environment required for 3D feature extraction, please follow the installation instructions provided in the [VISION-SJTU/3dSwap](https://github.com/VISION-SJTU/3dSwap) repository. 

Once your environment is configured, use the `extract_features_batch.py` script located in our `feature_extraction` folder to perform the extraction.

## Pretrained model

Download our trained model [here](https://huggingface.co/WestonBond/DiffSwapPP/blob/main/last.ckpt).

## Other dependencies 

Download the following models from the provided links and place them in the corresponding paths to perform face swapping and quantitative evaluation.



#### face parsing model (segmentation) 
[Other_dependencies/face_parsing/79999_iter.pth](https://drive.google.com/file/d/154JgKpzCPW82qINcVieuPH3fZ2e0P812/view)

#### Arcface ID retrieval model 
[Other_dependencies/arcface/model_ir_se50.pth](https://drive.google.com/file/d/1KW7bjndL3QG3sxBbZxreGHigcCCpsDgn/view)

#### Landmark detection model 
[Other_dependencies/DLIB_landmark_det/shape_predictor_68_face_landmarks.dat](https://github.com/italojs/facial-landmarks-recognition/blob/master/shape_predictor_68_face_landmarks.dat)

#### Expression model (For quantitative analysis only) 
[Other_dependencies/face_recon/epoch_latest.pth](https://drive.google.com/file/d/1BlDBB4dLLrlN3cJhVL4nmrd_g6Jx6uP0/view?usp=drive_link)

[eval_tool/Deep3DFaceRecon_pytorch_edit/BFM/*.mat](https://github.com/sicxu/Deep3DFaceRecon_pytorch/tree/master/BFM)


#### pose model (For quantitative analysis only)
[Other_dependencies/Hopenet_pose/hopenet_robust_alpha1.pkl](https://github.com/human-analysis/RankGAN/blob/master/models/hopenet_robust_alpha1.pkl)

## Testing

To test our model on a dataset with facial masks (Follow dataset preparation), you can use `scripts/inference_test_bench.py`. For example, 
```
CUDA_VISIBLE_DEVICES=${device} python scripts/inference_test_bench.py \
    --outdir "${Results_dir}" \
    --config "${CONFIG}" \
    --ckpt "${CKPT}" \
    --scale 3.5 \
    --n_samples 10 \
    --device_ID ${device} \
    --dataset "CelebA" \
    --ddim_steps 50
```
or simply run:
```
sh inference_test_bench.sh
```
For a choosen folder of source and targets do faceswapping run this:
```
sh inference_selected.sh
```

## Training

### Data preparing
- Download CelebAHQ dataset

The data structure is like this:
```
dataset/FaceData
├── CelebAMask-HQ
│  ├── CelebA-HQ-img
│  │  ├── 0.png
│  │  ├── 1.png
│  │  ├── ...
│  ├── CelebA-HQ-mask
│  │  ├── Overall_mask
│  │  │   ├── 0.png
│  │  │   ├── ...
```

To create Overall mask from CelebAHQ datasets masks, simply use process_CelebA_mask.py

### Download the pretrained model of Stable Diffusion
We utilize the pretrained Stable Diffusion v1-4 as initialization, please download the pretrained models from [Hugging Face](https://huggingface.co/CompVis/stable-diffusion-v-1-4-original) and save the model to directory `pretrained_models`. Then run the following script to add zero-initialized weights for 5 additional input channels of the UNet (4 for the encoded masked-image and 1 for the mask itself).
```
python scripts/modify_checkpoints.py
```

### Training DiffSwap++
To train a new model on CelebAHQ, you can use `main.py`. For example,
```
python -u main.py \
--logdir models/DiffSwap++/ \
--pretrained_model pretrained_models/sd-v1-4-modified-9channel.ckpt \
--base configs/train.yaml \
--scale_lr False 
```
or simply run:
```
sh train.sh
```

## Test Benchmark

To prepare FFHQ masks, run

```
python esitmate_FFHQ_mask.py --seg12
```

To get the face swapping outcomes on CelebA and FFHQ datasets run,

```
bash inference_test_bench.sh
```


## Quantitative Results

To evaluate the face swapping in terms if FID, ID retrieval, Pose and Expression simply run:

```
bash evaluate_all.sh
```

## Acknowledgements

This work is built upon [REFace](https://github.com/sanoojan/reface). We thank the authors for their excellent work.