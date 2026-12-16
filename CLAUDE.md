# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A staged UC Davis deep learning course project in PyTorch. It is built on a course-provided template (the `code/base_class/` abstract classes, © Jiawei Zhang / IFM Lab). Each stage trains one model family on its own datasets:

| Stage folder | Model(s) | Datasets |
|---|---|---|
| `stage_1` | MLP, SVM, Decision Tree (sklearn baselines) | 16-row toy file |
| `MLP` (stage 2) | MLP | MNIST-style CSV (label in column 0) |
| `CNN` (stage 3) | CNN | ORL faces, MNIST, CIFAR-10 |
| `RNN` (stage 4) | RNN/LSTM/GRU classifier, RNN text generator | IMDB-style sentiment, joke text |
| `GCN` (stage 5) | 2-layer GCN (Kipf & Welling) | Cora, Citeseer, Pubmed |

Every stage uses the same layout: `code/<X>_code/` (library), `script/<X>_script/` (entry points), `data/<X>_data/`, `result/<X>_result/`.

## Running

There is no build system, no tests and no linter. Install with `pip install -r requirements.txt`. Run `python script/prepare_data.py` once to rebuild the gitignored datasets that are too large to commit: `data/MLP_data/train.csv` and the `data/CNN_data/MNIST` and `CIFAR` pickles.

Scripts must be run **from inside their own script directory** with the **repo root on `PYTHONPATH`**:

```bash
cd script/CNN_script
PYTHONPATH=../.. python script_ORL.py
```

- All data and result paths are relative to the script directory (`'../../data/...'`, `'../../result/...'`), including paths hard-coded inside `Method_*.py` files.
- The top-level package is named `code`, which shadows Python's stdlib `code` module. Without `PYTHONPATH` set to the repo root, `from code.X_code...` fails with "'code' is not a package". The original workflow was PyCharm, which adds the content root automatically.
- Device selection goes through `code/utils.py:get_device()`. It picks CUDA, then MPS (opt-in; the CNNs and the RNN classifier use it), then CPU. Never use MPS for the GCN models: they use torch sparse ops, which MPS does not support.
- On CPU, the GCN, ORL and MLP scripts take seconds and MNIST/CIFAR take minutes. RNN classification is slow on CPU but takes minutes on a GPU (CUDA or MPS).
- `SummaryWriter()` is created as a class attribute in most `Method_*` classes. This means TensorBoard logs are written to `./runs/` in the script directory as soon as the module is imported. View them with `tensorboard --logdir script/<X>_script/runs`.
- `script_load_result.py` / `result_load.py` in each script folder unpickle a saved result and print accuracy, precision, recall and F1.

## Architecture: the setting/dataset/method/result/evaluate pipeline

Each script builds five objects and hands them to a Setting:

```
setting.prepare(dataset, method, result, evaluate)
setting.load_run_save_evaluate()
  → dataset.load()           returns a dict of raw data
  → method.data = {...}      the Setting reshapes it into the method's expected dict
  → method.run()             trains, then returns {'pred_y': ..., 'true_y': ...}
  → result.save()            pickles that dict to <folder_path><file_name>_<fold_count>
  → evaluate.evaluate()      accuracy_score on the same dict
```

Key conventions:
- **Configuration is done by mutating attributes after construction.** Paths, dataset names and file names are set this way (`data_obj.dataset_source_folder_path = ...`). Hyperparameters (`max_epoch`, `learning_rate`, ...) are **class attributes** on the `Method_*` class, so to change them you edit the class.
- `Method_*` classes use multiple inheritance, `(method, nn.Module)`, and call both `__init__`s explicitly. They define `train(X, y)`, `test()`, a `train_metric()`/`train_score()` that prints training-set metrics and pickles a `_Train` result, and `run()`.
- **Because `train(X, y)` overrides `nn.Module.train(mode)`, calling `self.eval()` or `model.train(False)` raises a TypeError.** To switch modes, call `nn.Module.train(self, False)` (or `True`) instead. The CNN `predict()` and the RNN `test()` already do this.
- The CNN methods scale pixels by `/255` inside `_to_tensor()`. Training and inference must both go through it.
- The data dict contract between Setting and Method is usually `{'train': {'X', 'y'}, 'test': {'X', 'y'}}`. GCN is different: it passes the loader output through unchanged, `{'graph': {'X', 'y', 'edge', 'node', 'utility': {'A'}}, 'train_test_val': {'idx_train', 'idx_test', 'idx_val'}}`. The GCN loader builds the symmetric-normalized adjacency and draws the per-class train/test/val split (20 train nodes per class).
- Result files have no extension. The `_None` suffix means `fold_count` was never set. Results from different hyperparameter runs were kept by renaming the files (e.g. `MLP_prediction_result_400_epoch_LR_5e-4`).
- Each stage has its own copy of `Evaluate_Accuracy`, `Result_Saver`, `Result_Loader` and Setting classes. These copies are nearly identical but not shared.

### RNN data pipeline (preprocessing scripts run before training)
- Classification: `DataProcessed_Classification.py` (reads `train/pos`, `train/neg`, `test/pos`, `test/neg` text dirs, applies NLTK stopword removal and stemming) → `processedData` → `EncodeData_Classification.py` → `EncodedData40000_500` (vocabulary of 40k, length padded to 500, includes `wordDict`) → `script_RNN_Classification.py`.
- Generation: `DataProcessed_Generation.py` (`data` → `processedData`) → `script_RNN_Generation.py`. `LoadModel_Generate_Sentence.py` loads a trained model to sample text.

## Results and reproducibility

- The README results table was produced by re-running the scripts. If a change alters model behavior, re-run the affected script and update the table.
- `Method_GCN_Cora` keeps an unused `self.conv` layer on purpose. Removing it shifts the seeded weight initialization of `conv4` and changes the result.
- `Method_RNN_Classification.rnn_type` selects the encoder (`'lstm'` default, `'gru'`, `'rnn'`). The original variant code wasn't preserved, so the 2-layer bidirectional LSTM was rebuilt to match the archived `result/RNN_result/*_lstm_2stack` run. A plain `nn.RNN` collapses to a constant prediction (the old `..._None` result, 50%), because reviews are post-padded to 500 tokens (median length 92) and the model reads the last timestep. Re-training the committed LSTM on CUDA gave 85.2% test accuracy.
- Pubmed's archived `..._final_trial` result (450 test nodes) came from a different split than the committed loader produces (200 per class, so 600 nodes). Don't compare the two.
- The raw IMDB text directories needed by `DataProcessed_Classification.py` are not in the repo. Only the encoded output (`EncodedData40000_500`) is.
- `result/RNN_result/model.zip` is a `torch.save` checkpoint (a zip archive), not something to unzip. `LoadModel_Generate_Sentence.py` loads it when `result/RNN_result/model` is absent.
