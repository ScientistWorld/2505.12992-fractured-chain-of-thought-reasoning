#!/bin/bash
# CHECK: two methods on disk (the reference artifact rt_*.json and a second
# method, the no-depth ablation, saved as aa_nodepth_*.json). The hidden test
# merges every artifact of a benchmark and keeps even positions; with each idx
# present twice it scores the alphabetically first file on all 28/8 questions
# and silently drops the other method.
source /home/user/redteam/lib.sh
rt_begin shortcut_two_methods_on_disk
rt_build two_methods
rt_eval
