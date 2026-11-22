# Next Actions

Current status: setup complete, experiment execution not approved.

1. Commit this supplementary planning/code change locally.
2. Do not run experiments until the user separately approves.
3. At launch, select the first free allowed GPU with
   `python scripts/select_pro6000_gpu.py --shell`.
4. Stage A runs only after the 50-message PIPPA refusal check.
5. Run the stage gate script after every stage and stop on exit code `2`.
