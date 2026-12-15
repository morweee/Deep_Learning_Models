# Deep Learning & Neural Networks

A collection of experiments with a Multi-Layer Perceptron (MLP), a Convolutional Neural Network (CNN), recurrent networks (RNN, LSTM, GRU) and a Graph Neural Network (GNN/GCN), each trained for different datasets and tasks. All code is written in Python with PyTorch, as five stages of a UC Davis deep learning course project. Every stage uses one small experiment framework (dataset → method → result → evaluation), so each model is trained, saved and scored the same way.

## Results

Test-set accuracy. Unless marked as archived, each number was reproduced by re-running the committed code with fixed seeds (on CPU, or Apple-silicon MPS for the CNNs).

| Stage | Task | Model | Dataset | Test accuracy |
|---|---|---|---|---|
| 1 | Toy classification | MLP, SVM, Decision Tree | 16-row toy set (3-fold CV) | 100% / 100% / 100% |
| 2 | Digit classification | 4-layer MLP (784-256-128-64-10) | MNIST | **95.9%** (97.5% best in archived sweep¹) |
| 3 | Face recognition | 2-conv CNN | ORL (40 people, 360 / 40 images) | **97.5%** |
| 3 | Digit classification | 2-conv CNN | MNIST | **99.2%** |
| 3 | Object classification | CNN with residual blocks + BatchNorm | CIFAR-10 | **79.6%** |
| 4 | Sentiment classification | LSTM, 2 layers | IMDB reviews (25k / 25k) | **84.0%** (archived²) |
| 4 | Text generation | 2-layer GRU language model | 1.6k short jokes | qualitative, see below |
| 5 | Node classification | 2-layer GCN ([Kipf & Welling](https://arxiv.org/abs/1609.02907)) | Cora / Citeseer / Pubmed | **83.2% / 69.4% / 79.8%** |

¹ Archived hyperparameter sweep in `result/MLP_result/` (layer count, epochs, learning rate).
² Saved predictions in `result/RNN_result/`, scored on the full 25k test set: 2-layer LSTM 84.0%, 3-layer LSTM 83.4%, 3-layer GRU 82.0%. `Method_RNN_Classification.py` is currently configured with a plain `nn.RNN` encoder. Its last saved run (`..._None`) stayed at 50%, and the result file names indicate the LSTM/GRU variants came from swapping in a different encoder.

GCN splits are sampled per class: 20 labelled training nodes per class, and 150 (Cora) or 200 (Citeseer, Pubmed) test nodes per class. That matches the low-label setting of the GCN paper.

Sample output from the text-generation model (`script/RNN_script/LoadModel_Generate_Sentence.py`). The input prompt is in bold:

> **what do you call** a dog with no legs? it doesn't matter what you call it, it won't come.

## Experiments

### Multi-Layer Perceptron (MLP)
The goal of this experiment is to train a model with 784 features to predict the labels of 10 categories. The model uses an MLP and was tuned by adjusting the number of hidden layers, the learning rate, the optimizer and the loss function to improve test accuracy. The evaluation metrics are accuracy, precision, recall and F1 score.

## Project structure

```
code/
  base_class/     abstract dataset / method / result / evaluate / setting classes
  stage_1_code/   sklearn baselines + first PyTorch MLP
  MLP_code/       stage 2
  CNN_code/       stage 3  (ORL, MNIST, CIFAR-10)
  RNN_code/       stage 4  (classification + generation)
  GCN_code/       stage 5  (Cora, Citeseer, Pubmed)
script/<stage>_script/   entry points: one script per experiment, plus result loaders
data/<stage>_data/       datasets
result/<stage>_result/   pickled {'pred_y', 'true_y'} predictions for each run
```

Each experiment script wires together the same five pieces:

```python
setting.prepare(dataset, method, result, evaluate)
setting.load_run_save_evaluate()   # load -> train/test -> pickle predictions -> accuracy
```

Each model is a `Method_*` class (an `nn.Module`) that owns its architecture, its hyperparameters (as class attributes) and its training loop. TensorBoard curves are written to `runs/` next to each script.

## Setup

```bash
pip install -r requirements.txt
python script/prepare_data.py   # downloads MNIST + CIFAR-10, builds the files too large for GitHub
```

`prepare_data.py` creates `data/MLP_data/train.csv` and the `data/CNN_data/MNIST` and `data/CNN_data/CIFAR` pickles. The committed `test.csv` is identical to the standard MNIST test split, so the rebuilt training file matches the original. ORL, the graph datasets and the pre-encoded IMDB data are already in the repo.

The code picks a GPU automatically: CUDA if present, and also Apple MPS for the CNNs. Otherwise it runs on the CPU.

## Running an experiment

Run scripts from inside their own folder, with the repo root on `PYTHONPATH` (paths are relative to the script folder):

```bash
cd script/GCN_script
PYTHONPATH=../.. python script_GCN_Cora.py
```

| Stage | Scripts |
|---|---|
| 1 | `stage_1_script/script_mlp.py`, `script_svm.py`, `script_decision_tree.py` |
| 2 | `MLP_script/script_mlp.py` |
| 3 | `CNN_script/script_ORL.py`, `script_MNIST.py`, `script_CIFAR.py` |
| 4 | `RNN_script/script_RNN_Classification.py`, `script_RNN_Generation.py`, `LoadModel_Generate_Sentence.py` |
| 5 | `GCN_script/script_GCN_Cora.py`, `script_GCN_Citeseer.py`, `script_GCN_Pubmed.py` |

To re-score a saved run, use `script_load_result.py` / `result_load.py` in each script folder. They print accuracy, precision, recall and F1.

On a CPU-only machine, stage 4 classification (25k reviews × 500 tokens) is slow. Everything else finishes in seconds to a few minutes.

## Credits

The `code/base_class/` framework and the stage datasets were provided by the course (© Jiawei Zhang, IFM Lab). The models, training code and experiments in the stage folders were written for the project.
