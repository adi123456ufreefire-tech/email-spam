BAYESIAN SPAM FILTER (FROM SCRATCH)
===================================

Files
-----
- spam_filter.py : Naive Bayes classifier, training, evaluation and CLI.
- data/emails.csv: labeled demo email dataset (ham/spam).
- README.txt     : setup and explanation.

Run in VS Code (Windows)
------------------------
1. Extract the ZIP.
2. Open the extracted `spam_filter_bayesian` folder in VS Code.
3. Open Terminal > New Terminal.
4. Confirm `spam_filter.py` and `data` appear with `dir`.
5. Run:
       python spam_filter.py
6. Read the accuracy and confusion matrix printed first.
7. Type an email message and press Enter to classify it.
8. Type `quit` to exit.

No pip installation is required. The project uses only Python standard-library
modules (csv, math, re, collections, pathlib, random).

Implementation
--------------
- Tokenization: lowercase text and extract word tokens with a regular expression.
- Priors: number of training emails in each class / total training emails.
- Likelihoods: multinomial word likelihood with Laplace smoothing (alpha=1):
      P(word | class) = (count(word, class) + 1) /
                        (total words in class + vocabulary size)
- Posterior: calculate log prior + sum of log likelihoods for email tokens;
  normalize the two class scores to probabilities for display.
- Evaluation: stratified 75/25 train/test split, accuracy and confusion matrix.
- The Naive Bayes implementation is written from scratch; no ML classifier library.

Dataset
-------
The included small synthetic dataset contains labeled ham and spam examples.
It is suitable for demonstrating the assignment workflow, not for production use.
For a stronger evaluation, use a larger, diverse, permissioned email dataset.
