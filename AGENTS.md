# AGENTS.md

Scripts that build and refine YOLOE grounding/detection training data; not a package.

## Core Principles (CRITICAL)

**Less is more. The simplest solution is the best solution.** The action hierarchy for every change: **Delete > Replace > Add**.

1. **Solve at the owner**: Put behavior in the code path that owns or observes it. For fixes, never guard a symptom with a staleness check, initialization flag, skip-first-call branch, or `try/except` around broken logic; relocate the trigger and delete the wrong path. For features, extend the existing owner rather than creating a parallel abstraction.
2. **Search and reuse first**: Search the whole repository before creating a feature, component, helper, workflow, or utility. Reuse or adapt what exists, consolidate in-scope duplication in the shared owner, and delete duplicate paths. Three similar lines beat a helper nobody else calls.
3. **Delete and modify existing code before creating new code**: Bugfixes are net-negative by default unless deletion and relocation are demonstrably impossible. A new file must first prove it cannot fit cleanly in an existing owner.
4. **Keep scope minimal**: Implement only the simplest complete solution. Avoid impossible-state handling, speculative flags, compatibility shims, policy scaffolding, and unrelated cleanup. Tests are out of scope by default — rely on existing coverage and focused validation; only an uncovered, high-risk regression path justifies minimal new test code.
5. **Ship zero-regression, production-ready changes**: Understand what you remove instead of retaining broken code as insurance. Remove unused imports, functions, types, files, and comments; run relevant cleanup checks; and thoroughly debug and validate the changed owner. Do not break existing features or workflows unless the PR intentionally removes them with evidence.

**Review gate:** for every addition, the reviewer decides whether deleting or changing existing code would have fixed the problem instead — if it would, that is a blocking finding. A missing or thin PR description is never itself a finding.

NEVER push to `main`. NEVER force push. Always start work in a new git worktree (`git worktree add`) on a feature branch and open a PR — never edit the primary checkout directly, it may hold in-flight work.

## PR Workflow

After opening a PR:

1. Wait for the automated PR review and auto-format commit from Ultralytics Actions (`format.yml`), then pull and address every finding.
2. Review the full diff in-session against the Core Principles, performance, and the review gate above, then batch the fixes into one commit and push. After each round of bot or human commits, pull and resume the same reviewer on `<last-reviewed-sha>..HEAD` plus anything that delta could have invalidated. Repeat until the local head matches the live head.
3. Hand off or merge only on a clean final pass: one cold full-diff review returning LGTM with no findings, on a head that is still live at merge time.
4. Never fight other commits: Ultralytics Actions pushes auto-format and header commits, and multiple users may work on the same PR. `git pull --rebase` before pushing; never reset or revert commits you did not author.
5. After the PR merges, clean up: remove local worktrees and branches for it, then `git checkout main && git pull`.

## Commands

```bash
pip install ultralytics matplotlib                    # no requirements.txt; CUDA GPU needed for prediction
bash yoloe_data_engine/do_flickr.sh                   # run the do_*.sh flows from the checkout's PARENT dir
python3 refine_text.py --img_path ... --json_file ... # the only script with CLI args
```

There are no tests and no CI beyond `format.yml` (Ultralytics Actions) and `cla.yml`; validate a change by running the affected script on a small slice of data. The default branch is `master`, so PRs target `master`.

## Where to look

- Single-process core (load `.cache` labels, YOLOE predict, merge, save cache) → `data_engine.py` (`DataEngine`).
- Multi-GPU version communicating through per-image JSON files in a buffer dir → `data_engine_agent.py` (`DataEngineAgent`, `Instance`, `Sample`).
- Text-prompt refinement with YOLOE visual-prompt embeddings → `refine_text.py`.
- Visualizers → `visual_json.py`, `grounding_dataset_visualizer.py`, `data_visual*.py`; mask stripping → `remove_segment.py`.

## Pitfalls

- Every entry point hard-codes dataset, checkpoint, text-embedding and buffer paths (mostly `/root/ultra_louis_work/...`), and the `do_*.sh` scripts activate a `clipenv` conda env; these are expected, not bugs to flag.
- Modules `os.chdir` at import time: most end in the parent of the installed `ultralytics` package (a local Ultralytics checkout), so relative paths such as `../datasets/` in `refine_text.py` resolve from there, not from this repo.
- `YoloBox` exists twice and the copies have diverged: `data_engine.py` (imported by `refine_text.py`) and a larger one in `data_engine_agent.py`. Fix both, or consolidate into `data_engine.py`; don't add a third.
- `log.md` is a scratch record of past runs, not documentation.
