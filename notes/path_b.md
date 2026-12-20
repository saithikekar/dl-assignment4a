# notes path b (q3, q4, q6)

- 19 dec: wrote sample and kl in vae/functions.py. ran `py q4_check_functions.py`, all 4 checks ok. kl against torch.distributions: max difference 3.8e-06
- read the helper file from the assignment before writing the loss. things we noticed:
  - the functions return log probabilities, so the loss needs a minus sign
  - reduction='sum' without dim also sums over the batch, so we pass dim=(1, 2, 3)
  - reduction='avg' averages over the pixels, we do not use it
  - log_categorical does x.long(), so the target has to be integers from 0 to 255 first, and the 256 classes have to be in the last dim
  - log_normal_diag and log_standard_normal add the constant for all D dims to every element, so we use the closed form kl
  - the file has no data loading, so vae/data.py loads mnist (50,000 train, 10,000 validation, seed 0)
- wrote the elbo loss and the training loop. ran `py q6_check_loss.py` with a small stand-in vae because the real one was not pushed yet. one batch, 200 steps: loss from 550.9 to 70.8
- kept the professor's file name for the helpers (helpers_4a.py)
- 20 dec: pulled the real vae and ran `py q6_check_loss.py` again. same result, 550.9 to 70.8 (rec 40.9, kl 29.9). untrained vae on the validation set: 550.2 per image, random guessing would give 543.4
