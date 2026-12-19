# Deep Learning assignment 4A: variational auto-encoders

Group repo for assignment 4A. The full team plan (paths, shared rules, report tips) is in our plan doc.

## Who owns what

| Path | Files | Questions |
| --- | --- | --- |
| A, the model | `vae/decoder.py`, `vae/encoder.py`, `vae/model.py`, `q1_untrained_samples.py`, `q7_train.py` | Q1, Q2, Q5, Q7 |
| B, the math and the loss | `vae/data.py`, `vae/functions.py`, `vae/loss.py`, `vae/train.py`, `q4_check_functions.py`, `q6_check_loss.py` | Q3, Q4, Q6 |
| C, the latent space | `vae/plots.py`, `vae/prior.py`, `q8_latent2d.py`, `q9_prior.py` | Q8, Q9 |

`helpers_4a.py` is the professor's file from the gist in the assignment, with his file name and unchanged. It has no data loading, so `vae/data.py` loads MNIST for all paths.

## How to run

Run everything from this top folder, so the imports work the same for everyone.

```
py -m pip install -r requirements.txt
py q4_check_functions.py
py q6_check_loss.py
```

Training a model in a q script:

```python
from vae.data import get_loaders
from vae.train import train

train_loader, val_loader = get_loaders()
history = train(model, train_loader, val_loader, epochs=30, log_path='results/logs/q7_bernoulli_z20.csv')
```

Files that start with `q` are the ones you run. Each one makes the figures or numbers for one question.
The files in `vae/` only hold classes and functions.

## Rules

1. Only the owner edits a file. Need a change in someone else's file? Ask in the chat.
2. Pull before you start a task, push when it is done.
3. Every figure goes to `results/figures/`, every log to `results/logs/`.
4. Every number and figure in the report comes from the `results/` folder.
5. Write what you ran and what you saw in your own file in `notes/`.

## Folders

```
vae/               classes and functions
results/figures/   every figure of the report
results/logs/      one log file per run
results/models/    saved weights (not in git)
notes/             one notes file per path
data/              downloaded, not in git
```
