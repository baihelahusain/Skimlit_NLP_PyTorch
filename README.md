# SkimLit - PyTorch Implementation

Sequential sentence classification for medical abstracts inspired by the PubMed 200k RCT paper.

This repository contains:
- `skimlit_pytorch.py`: core PyTorch model definitions and utilities
- `train.py`: training/evaluation scaffold
- `SkimLit_PyTorch.ipynb` and `SkimLit_NLP_Project.ipynb`: exploratory notebooks

## Dataset

The project uses the PubMed 200k RCT dataset from:
- https://github.com/Franck-Dernoncourt/pubmed-rct

Download it in the repo root:

```bash
git clone https://github.com/Franck-Dernoncourt/pubmed-rct
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start (notebooks)

Open one of the notebooks and run the cells in order:
- `SkimLit_PyTorch.ipynb`
- `SkimLit_NLP_Project.ipynb`

## Training script

`train.py` provides a training pipeline scaffold. It expects preprocessed inputs and a tokenizer/embedding pipeline that you will need to implement for full training.

Example invocation:

```bash
python train.py --model tribrid --epochs 5 --batch_size 32
```

## Notes

- The local virtual environment folder `skimlit_env` should not be committed.
- Model performance numbers are not included here because they depend on the final data preprocessing and training setup you use.

## Acknowledgments

- Franck Dernoncourt and Ji Young Lee for the PubMed 200k RCT dataset
- Original paper: https://arxiv.org/abs/1710.06071
