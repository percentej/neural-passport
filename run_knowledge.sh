#!/bin/zsh
# H9/H10 (PREREG.md): H10 first, then H9, then the report. Phases resume (finished seeds are skipped); up to 3 tries each.
source ~/np/bin/activate; cd ~/neural-passport
run() { for i in 1 2 3; do echo "=== $1 $2 try $i $(date)"; NP_DONOR=$1 NP_STEPS=800 python knowledge_test.py $2 && { echo "=== $1 $2 OK $(date)"; return 0; }; sleep 20; done; echo "=== $1 $2 FAILED $(date)"; return 1; }
run qwen donor && run qwen receiver
run smollm17 donor && run smollm17 receiver
echo "=== report $(date)"; python knowledge_test.py report; echo "=== ALL DONE $(date)"
