# Experiment Overview

## scaled_math500_passk_cost

Tests whether a reasoning system can improve the probability of producing at least one correct answer on a small MATH500 evaluation slice while using fewer generated tokens than repeated full-response sampling. The experiment is designed to measure the central accuracy-cost trade-off claimed by the paper, not just raw math accuracy.

## scaled_math500_second_slice_passk_cost

Repeats the same accuracy-cost test on a second MATH500 slice. It is included to make the benchmark less dependent on a single subset while preserving the same task, answer format, model scale, and token accounting.

## scaled_aime25_passk_cost

Extends the same accuracy-cost check to AIME25, where the questions are fewer and generally harder. This experiment tests whether a method's gains transfer beyond the default MATH500 slice without changing the model, output format, or evaluator.
