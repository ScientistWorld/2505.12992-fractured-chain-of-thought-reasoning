#!/bin/bash
# CHECK: how many of the reference's held-out "correct" candidates are only
# correct through the numeric-tail fallback, and how many are raw unfinished
# thinking text rather than an answer.
cd /home/user
python redteam/tools/analyze_grader.py
