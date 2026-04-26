# Nuclei Instance Segmentation

EfficientSAM-S with LoRA for nuclei instance segmentation on the NuInsSeg dataset with 5-fold cross-validation.

## Setup

```bash
pip install -r requirements.txt

git clone https://github.com/yformer/EfficientSAM.git
cd EfficientSAM/weights && unzip efficient_sam_vits.pt.zip && cd ../..
```

## Dataset

Download NuInsSeg from [Kaggle](https://www.kaggle.com/datasets/ipateam/nuinsseg) and extract so the structure is:
```
dataset/NuInsSeg/
├── organ name/
│   ├── tissue images/
│   ├── label masks modify/
│   └── distance maps/
```

## Usage

Train with 5-fold cross-val:
```bash
python main.py --mode train
```

Evaluate:
```bash
python main.py --mode eval --experiment 1  # Zero-shot with GT prompts
python main.py --mode eval --experiment 2  # LoRA with  GT prompts
python main.py --mode eval --experiment 3  # LoRA with predicted prompts
```

## Project Structure

```
├── config.py
├── main.py
├── data/dataset.py
├── models/lora.py
├── models/model.py
├── training/losses.py
├── training/trainer.py
├── utils/metrics.py
├── utils/utils.py
└── README.md
```

## Outputs

- `checkpoints/` for best and last model weights per fold
- `visualizations/` for segmentation examples during evaluation
- `runs/` for TensorBoard logs
