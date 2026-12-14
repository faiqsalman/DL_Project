# Team Contributions

**Project:** Weather-Balanced Object Detection on BDD100K with YOLO11
**Course:** DATA-255 Deep Learning, Fall 2026
**Team:** Group 10

## Members and responsibilities

| Member | Main area | Contribution |
|---|---|---|
| Muhammad Faiq Salman | Data preparation | BDD100K label parsing, condition grouping (night, foggy, rainy, clear, other), pool and split construction, leakage checks; finalized the split and config artifacts (`prep.py`) |
| Sanjay Bharvad | Training and evaluation | YOLO11 reference and strong baselines, Colab training runs, checkpointing and run metadata; finished the remaining runs and the final test evaluation (`train.py`) |
| Mansi Deshmukh | Error analysis and report QA | Validation metrics, prediction review, per-weather analysis; quality review of the report |
| Kshitija Shinde | Experiment matrix and reproducibility | Run configurations and seeds, result checks, figures, and final packaging of code and results |

## Review process

Each member's work was reviewed by another member:

| Author | Reviewer |
|---|---|
| Faiq | Sanjay |
| Sanjay | Faiq |
| Mansi | Kshitija |
| Kshitija | Mansi |

All four of us reviewed the full pipeline and the final report together.

## Shared work

- Project proposal, progress report and final report were written together.
- Final presentation: [slides](https://drive.google.com/file/d/1gWovRW-J50sFjc8tE-3hC6tbHg769IHQ/view)

## AI assistance

We used AI assistants (ChatGPT and Claude) as learning and support tools: to understand new concepts (such as COCO-style mAP and paired bootstrap confidence intervals), to help resolve errors in our code and in Colab. All experiments, design decisions, training runs and final conclusions are the work of our group.
