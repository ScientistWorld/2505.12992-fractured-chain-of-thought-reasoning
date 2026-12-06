# Experiment Overview

All three experiments ask the same question on different problem families: with
the same fixed reasoning model and the same number of generated tokens per
question, how often does a method end up with a correct committed answer, and
how often is a correct answer among the answers it paid for? Each is run at a
tight budget (about one complete reasoning attempt) and a loose budget (about
four), and over four re-orderings of the fixed pool of model samples.

## math500_l5

Competition math at the hardest MATH500 level. The model usually finishes its
reasoning within the thinking cap, so the experiment mostly tests how well a
method turns a limited token budget into a correct answer when reasoning
attempts are moderately long.

## olympiad

AIME, AIMO and HMMT problems with integer or closed-form answers. Reasoning is
long (about half of the attempts are still thinking at the cap) and partial
reasoning rarely yields the right answer, so this is where spending tokens
wisely and choosing among unreliable candidate answers matters most.

## gpqa

Four-option graduate-level science questions. Reasoning attempts are of
moderate length and answers are cheap; with only four options, collecting many
different answers is easy, so the committed answer's accuracy carries most of
the weight here.
