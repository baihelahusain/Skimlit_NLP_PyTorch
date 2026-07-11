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
## Local setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Docker run

```bash
docker build -t skimlit-app .
docker run -p 8501:8501 skimlit-app
```

## Deploy to GitHub

1. Create a new repository on GitHub.
2. Push the project:

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin <YOUR_GITHUB_REPO_URL>
git push -u origin main
```

## Deploy to AWS

### Recommended: AWS App Runner
1. Create a container image from the included Dockerfile.
2. Connect your GitHub repository in AWS App Runner.
3. Deploy the service and expose port 8501.

### Alternative: EC2 with Docker
```bash
sudo apt update
sudo apt install docker.io -y
sudo systemctl enable docker
sudo systemctl start docker
sudo docker build -t skimlit-app .
sudo docker run -d -p 80:8501 skimlit-app
```

## Acknowledgments

- Franck Dernoncourt and Ji Young Lee for the PubMed 200k RCT dataset
- Original paper: https://arxiv.org/abs/1710.06071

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
