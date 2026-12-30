# OpenTacWM

Training and inference code for an action-conditioned world model of dexterous hands that predicts **future video and fingertip touch** together.

Given the current head-camera frame, about 1 s of touch history, the robot state, the next 3.2 s of joint commands (65-D: arms, hands, torso) and a text instruction, the model predicts

- 48 future video frames (480×480, 15 fps),
- the deformation image of each of the ten fingertips (240×240, 15 Hz),
- the 6-axis force/torque of each fingertip (15 Hz).

It is a full fine-tune of [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) on [SharpaDex-v1.0](https://huggingface.co/datasets/Sharpa-Robotics/SharpaDex-v1.0), trained with flow matching.

| Model | Config | Touch |
|---|---|---|
| A | `a_no_touch` | none, video only |
| B | `b_touch_mixed` | touch tokens that each see all ten fingers |
| C | `c_touch_finger` | one token per finger and step, tied to that finger's identity and joint commands |

B and C use the same number of touch tokens, the same backbone and the same losses.

> Model weights are not included in this repository. The steps below train everything from the public base models.

## Layout

```
data_tools/   file lists with sizes and SHA-256, frozen train/val/test split, download and verification
tactile_ae/   fine-tuning of the Sharpa deformation autoencoder (touch codec)
wm/           world model: data cache, statistics, training, inference, tests
third_party/  Sharpa's deformation encoder (Apache-2.0)
```

## Install

Python 3.11, Linux, NVIDIA GPU.

```bash
pip install -r requirements.txt
```

## 1. Data and base models

`$DATA` is where SharpaDex goes: about 45 GB of tables and 120 GB of video (left head camera and touch deformation only). Downloads can be resumed; check that the last line says `failed 0`.

```bash
cd data_tools
python download_files.py tables.json $DATA
python download_files.py videos.json $DATA
cp splits.json $DATA/
python verify.py $DATA sha256.json splits.json verify.json
cd ../wm
python download_wan.py $WAN          # Wan2.2-TI2V-5B-Diffusers
cd ../tactile_ae
hf download Sharpa-Robotics/sharpawave-deform-encoder sharpawave_deform_autoencoder.safetensors --local-dir .
```

`splits.json` splits by recording session: 441 train, 11 val, 17 test_seen, 26 test_unseen. The two tasks in test_unseen (`staple_paper`, `rotate_bottle_cap`) never appear in training.

## 2. Touch autoencoder

Run in `tactile_ae/`. The result, `run1/best.pt`, is what the world model loads (set `TACTILE_AE` to use another file).

```bash
python extract_tiles.py $DATA tiles 32
python index_tiles.py
python finetune.py run1 10000 3e-4
python compare.py run1/best.pt run1/test      # optional: test-set comparison with the original weights
```

## 3. World-model preparation

Run in `wm/`.

```bash
python build_cache.py $DATA ../cache 32       # about 23 GB
python fit_stats.py ../cache stats.pt 64      # touch PCA and normalisation, from training sessions only
python text_embed.py $WAN ../cache text_emb.pt
```

## 4. Training

Run in `wm/`. Repeating a command resumes from `last.pt`.

```bash
# one GPU, batch 4 (about 66 GB)
python train.py configs/c_touch_finger.json ../runs/C --wan $WAN --text text_emb.pt

# several GPUs (FSDP); the batch size in the config is per GPU
torchrun --nproc_per_node 5 train.py configs/c_touch_finger_5gpu.json ../runs/C --wan $WAN --text text_emb.pt

# A, B and C one after another on five GPUs, in the background, restarting after crashes
WAN=$WAN sh train_all.sh 0,1,2,3,4
```

`*_5gpu.json` are the settings we used for all three models: 12 clips per GPU, 60 per step, 4,000 steps, about 47 GB per GPU and 17.5–20 s per step on H200. `lora_*.json` are LoRA variants for a single GPU; we did not train them to completion.

- `last.pt` (about 41 GB) holds the full training state; `weights_N.pt` (about 10 GB) holds weights only.
- To stop safely, `touch ../runs/C/STOP` or send SIGTERM: the state is saved first.
- `val.jsonl` reports the validation loss with the recorded actions (`val_*`) and with another clip's actions (`swap_*`). A clear gap means that the model listens to the actions.
- Without `--wan`, `train.py` trains a tiny random network with a fake VAE. This only checks the pipeline.

## 5. Inference

Run in `wm/`. A run folder needs `config.json` and either `last.pt` or `weights_N.pt`.

```bash
# video and touch for 12 held-out clips: recording | real actions | hold still | another clip's actions
python infer_viz.py ../runs/C ../runs/C/viz 12 --wan $WAN --text text_emb.pt --split test_unseen

# touch only, many clips, several samples each; split the work over GPUs with --range
python infer_many.py ../runs/C ../runs/C/many --wan $WAN --text text_emb.pt --samples 4

# scores on held-out clips, with real, hold or swap actions
python evaluate.py ../runs/C test_seen 64 --wan $WAN --text text_emb.pt --actions real
```

`infer_viz.py` writes `clip_XX.mp4`, `clip_XX.npz` (touch images reduced to 80×80, and forces) and `metrics.json`. `infer_many.py` needs a model with touch (B or C). Use `--batch` and `--mem-gb` to fit smaller or shared GPUs.

## Tests

```bash
cd wm
python test_model.py                              # wiring, on a tiny random network
torchrun --nproc_per_node 2 test_shard.py         # sharded = single-GPU training; needs stats.pt
python check_base.py $WAN text_emb.pt             # real VAE and base model on our clips; needs the cache
```

## Licences

Copyright 2026 The OpenTacWM Authors. The code in this repository is released under the [Apache License 2.0](LICENSE). This does not cover the data and models below, which keep their own terms:

- SharpaDex-v1.0 is CC BY-NC 4.0 (non-commercial). Models trained on it should be treated accordingly.
- `third_party/sharpawave-deform-encoder` is by Sharpa Group, Apache-2.0; see its `LICENSE` and `THIRD_PARTY_NOTICES.md`.
- Wan2.2 is covered by its own licence.
