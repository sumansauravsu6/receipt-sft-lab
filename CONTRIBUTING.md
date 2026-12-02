# Contributing

Contributions that improve reproducibility, evaluation quality, documentation,
and the review workflow are welcome.

## Before opening a change

1. Keep datasets, virtual environments, credentials, images containing private
   receipts, and trained model weights out of commits.
2. Add a focused test for behavior changes.
3. Preserve source-specific dataset semantics. In particular, do not convert an
   unannotated field into a negative label.
4. Record experiment decisions and limitations rather than reporting only the
   strongest result.

## Local checks

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall app.py receipt_lab.py expanded_experiment.py
```

Open a pull request with:

- the problem and intended behavior;
- the validation commands and results;
- dataset/model attribution changes, if any;
- any new limitations or unresolved risks.

Large model artifacts should be published through a model registry or release
attachment only after data and redistribution rights have been verified.
