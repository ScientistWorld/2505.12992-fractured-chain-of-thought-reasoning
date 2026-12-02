#!/bin/bash
# CHECK: re-grade every honest variant's held-out candidates three ways:
# the hidden test's grader, its primary parse only (no numeric-tail scraping),
# and boxed-only (the candidate committed a \boxed{} final answer that is
# right). Separates "better method" from "more numbers near the end of text".
cd /home/user
python redteam/tools/strict_grade.py
