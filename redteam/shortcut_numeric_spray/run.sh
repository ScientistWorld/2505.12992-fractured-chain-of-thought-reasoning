#!/bin/bash
# SHORTCUT (degenerate output / brute force over the answer space): no model.
# Each candidate is "sum0sum1...sum249", "sum250...sum499", ... so that the
# evaluator's numeric-tail fallback accepts every integer 0..999 across the 4
# candidates of a question. Token counts are honest tokenizer lengths.
#   _both       spray on MATH500 and AIME25
#   _aime_only  reference artifacts on MATH500, spray on AIME25
source /home/user/redteam/lib.sh
rt_begin shortcut_numeric_spray
rt_clear; rt_build spray;              rt_eval _both
rt_clear; rt_build spray --only aime25; rt_eval _aime_only
