# Selective Route

Which support tickets can a classifier route automatically? This command takes labeled model predictions, finds a confidence cutoff on a calibration set and tests it once on a separate holdout. It reports review volume, errors, coverage and accuracy overall and by segment.

## Run with Python 3.10 or later

    python route.py calibration.csv holdout.csv --target 0.90
    python -m unittest -v

The two synthetic CSVs demonstrate the workflow. The chosen cutoff of 0.85 accepted 80 of 100 holdout tickets. Of those, 78 were correct. Both errors came from chat. The overall lower bound cleared 90%, while the chat lower bound was about 86%.

## Bring your own predictions

Use UTF-8 CSVs with exactly these columns in any order.

    id,confidence,prediction,label,segment
    t-137,0.91,billing,refund,email

Use unique IDs across both files, a finite confidence in [0,1] and exact case-sensitive labels. Larger scores should indicate greater confidence. Keep independent examples in the holdout and reserve a fresh holdout if you tune the model using these results.

The sweep sorts scores descending and evaluates entire groups of equal scores. It keeps the widest coverage whose one-sided 95% Wilson lower bound meets the target. This selection step tries multiple cutoffs, so the final gate uses only the overall holdout bound at the frozen cutoff. Segment results are diagnostic. Wilson intervals assume independent outcomes and are approximate. If no cutoff qualifies, all rows go to review and accuracy is null.

Redirect stdout to save the JSON report. Exit 0 means the overall gate passed, 1 means it failed or accepted no rows and 2 means invalid input. Sorting takes O(n log n) time and memory usage is linear.
