# Task for the agent on the Windows GPU laptop

This file was left by a Claude Code session on the owner's Mac. The owner wants you to do the work below on this Windows machine (NVIDIA RTX 4080). When you finish, **delete this file** in the same commit (step 6). Read `CLAUDE.md` first for how the repo works.

**Goal:** train the IMDB sentiment classifier (stage 4) on the GPU so the README reports a freshly reproduced number. Right now it shows an archived 84.0% from an older run. The code is already done: `code/RNN_code/Method_RNN_Classification.py` has the restored 2-layer bidirectional LSTM (`rnn_type = 'lstm'`). It was smoke-tested on a data slice on the Mac. Your job is setup, one full run, and updating the docs. Don't refactor anything else.

Work on the branch **`portfolio-cleanup`**. Never commit to or push `main`, and don't open or merge a PR. The owner merges.

## 1. Get the code

If the repo isn't cloned yet:

```powershell
git clone https://github.com/morweee/Deep_Learning_Models.git
cd Deep_Learning_Models
git checkout portfolio-cleanup
```

If it's already cloned: `git fetch origin`, `git checkout portfolio-cleanup`, `git pull`.

## 2. Python environment with CUDA

1. Use Python 3.10 or newer. Create a venv in the repo root (`.venv/` is gitignored) and activate it:
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install a **CUDA** build of PyTorch first, together with torchvision. Use the pip command that https://pytorch.org/get-started/locally/ gives for Windows + pip + the newest CUDA version listed (`--index-url https://download.pytorch.org/whl/cuXXX`). If you install torch from plain PyPI on Windows you get the CPU-only build.
3. Then `pip install -r requirements.txt`.
4. Check the GPU and stop if it prints `False`:
   ```powershell
   python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
   If `nvidia-smi` doesn't work either, the NVIDIA driver is missing. Tell the owner.

## 3. Train

Scripts must run from their own folder, with the repo root on `PYTHONPATH`:

```powershell
cd script\RNN_script
$env:PYTHONPATH = "..\.."
python script_RNN_Classification.py *>&1 | Tee-Object -FilePath "$env:TEMP\rnn_lstm_run.log"
cd ..\..
```

What to expect:
- 10 epochs over 25,000 training reviews. This should take only a few minutes on the 4080.
- It prints a line every 10 batches. Each epoch ends with `Epoch: N Train_Accuracy: ... Valid_Accuracy: ...`. Validation uses the last 1,000 training reviews.
- At the end it prints `RNN classification Accuracy: 0.xxxx`, which is accuracy on the full 25k test set.
- It overwrites two files: `result/RNN_result/RNN_Classification_prediction_result_None` (test predictions) and `result/RNN_result/RNN_classification_prediction_result_Train` (training-set predictions). That's intended.

**If it goes wrong:**
- If test accuracy is near 50% (collapsed) or the last epoch's `Valid_Accuracy` is below 0.80, you may run up to **two** more variants. Change one class attribute at a time in `Method_RNN_Classification.py`:
  1. `learning_rate = 5e-4`
  2. `max_epoch = 5`
- Keep the variant with the best **final `Valid_Accuracy`**, not the best test accuracy (choosing by test accuracy would leak the test set). Re-run it last so the result files on disk come from it, and leave its values in the committed code.
- Report its test accuracy honestly, even if it's below 84%.
- If every variant still collapses, stop. Don't touch the README, and report back to the owner.

Confirm the saved file scores the same as the printed number:

```powershell
cd script\RNN_script; $env:PYTHONPATH = "..\.."; python result_load.py; cd ..\..
```

## 4. Update the docs

Let `X` be the test accuracy as a percentage with one decimal (for example 0.8512 becomes `85.1%`).

**`README.md`:**
- In the results table, replace the stage 4 sentiment row's last cell, `**84.0%** (archived²)`, with `**X%** (archived runs²)`.
- Replace footnote `²` (the line that starts with `² Saved predictions`) with:
  > ² Reproduced on an RTX 4080 (CUDA) with the committed 2-layer bidirectional LSTM. Archived predictions from the original experiments are also kept in `result/RNN_result/`: 2-layer LSTM 84.0%, 3-layer LSTM 83.4%, 3-layer GRU 82.0%. A plain `nn.RNN` encoder (`rnn_type = 'rnn'`) stays at 50%.
- In the sentence under `## Results` that ends `(on CPU, or Apple-silicon MPS for the CNNs).`, change the ending to `(on CPU, Apple-silicon MPS for the CNNs, or CUDA for the LSTM).`
- If you kept a non-default variant from step 3, mention its learning rate / epochs in the footnote.

**`CLAUDE.md`:** in the "Results and reproducibility" section, the bullet that starts with `` `Method_RNN_Classification.rnn_type` `` says the LSTM was rebuilt to match the archived run. Append one sentence giving the reproduced test accuracy `X%` (run on CUDA). Don't change anything else.

## 5. Check before committing

- `git status` should show exactly:
  - the two result files from step 3,
  - `README.md` and `CLAUDE.md`,
  - `Method_RNN_Classification.py` if you used a variant,
  - this file, deleted.
- `script/RNN_script/runs/` (TensorBoard logs) and `.venv/` are gitignored. Don't force-add them.
- If Git reports line-ending changes in any other file, don't commit those. `.gitattributes` marks `data/` and `result/` as binary for exactly this reason.

## 6. Commit and push

```powershell
git rm WINDOWS_AGENT_TASK.md
git add README.md CLAUDE.md result/RNN_result/RNN_Classification_prediction_result_None result/RNN_result/RNN_classification_prediction_result_Train
# plus code/RNN_code/Method_RNN_Classification.py if you changed it
git commit -m "Re-train LSTM sentiment classifier on GPU and report reproduced accuracy"
git push origin portfolio-cleanup
```

Tell the owner:
- the test accuracy,
- the final `Valid_Accuracy`,
- the run time,
- whether you used a variant,
- that the branch is pushed and is ready for them to merge into `main`.
