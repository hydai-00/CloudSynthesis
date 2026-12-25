# Controllable Cloud Synthesis via Pixelwise Class-Aware Adversarial Learning

RGB training and inference for 256 × 256 satellite imagery. The repository contains code only.

## Setup

Use Python 3.9 on Linux with an NVIDIA GPU and a CUDA toolkit matching PyTorch.

```bash
pip install -r requirements.txt
pip install mamba-ssm==2.0.4 --no-build-isolation
```

## Data

Use RGB JPEGs from SEN12MS-CR and indexed PNG masks from CloudSEN12+ (p509).

```text
data/
  cloudy_jpg/
  cloud_free_jpg/
  splits_ori.csv
  high/{train,val}/{RGB,label2}/
  test_jpg/{cloudy_jpg,cloud_free_jpg}/
```

Match cloudy and clear images by filename. The CSV needs columns `split` and `roi`, with split 1 rows in sorted training filename order. Match each label to its RGB image by relative path and stem. Mask values are 0 for background, 1 for thick cloud, 2 for thin cloud and 3 for shadow.

## Training

```bash
python train.py teacher  --data data
python train.py prepare  --data data
python train.py layout   --data data
python train.py renderer --data data
```

Preparation builds coverage buckets and the texture bank from the training split. The default run directory is `runs/rgb`. Layout training uses 5,000 updates and renderer training uses 120 epochs.

## Inference

```bash
python test.py --clear clear.jpg --cover 0.6 --thick-share 0.5 --point 80 120
```

Repeat `--point X Y` for multiple locations on the 256 × 256 image. The outputs are `output/cloudy.png` and `output/mask.png`.

For RGB FID with reference layouts, run `python test.py --test-dir data/test_jpg`.
