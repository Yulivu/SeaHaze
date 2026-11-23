# Next Actions

Current status: setup complete, experiment execution not approved.

1. Commit this latest Batch-1 code change locally.
2. Do not run experiments until the user separately approves this revision.
3. At launch, select an allowed GPU with at least 24 GB headroom; sharing GPU0
   or GPU1 is permitted, GPU2/3 are not.
4. Stage A includes the 50-message PIPPA refusal check and the gray-zone rule.
5. Run the stage gate after every stage and stop on exit code `2`.
6. Batch 2 remains blocked until the planning side reviews Batch-1 output.
