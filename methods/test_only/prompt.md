
## Extra development tool — asynchronous test

Build a strong, runnable v0 first. Study the labelled train examples and corpus, design
a task-specific retriever, rank and pack useful evidence, and measure accuracy, errors
and latency on your own labelled development subset. Fix delivery issues before submitting
v0. Keep a recoverable copy (code, settings and required artifacts) outside WORKSPACE
in HOME. Do the same for promising alternatives.

Use "$TASK_DIR/test" to measure complete candidates on a fixed holdout from public
training data with the shared Qwen reader. This holdout is separate from the official
hidden evaluation. Only aggregate metrics are returned. Use your own labelled subset
to diagnose errors. A test score is a proxy and can overfit.

    "$TASK_DIR/test" capacity --cpu 2 --ram-mib 16384 --gpu-mib 8192
    "$TASK_DIR/test" submit v0 --cpu 2 --ram-mib 16384 --gpu-mib 8192
    "$TASK_DIR/test" status
    "$TASK_DIR/test" wait t0001

Choose realistic peak resources per candidate, including startup and reader overhead.
Use --gpu-mib 0 for CPU-only retrieval. The shared Qwen model is already accounted for.
Review capacity and queue reasons to fit several candidates safely. Keep WORKSPACE
stable until submit acknowledges the copy. After that you can edit immediately.
Keep the submission relocatable. Resolve artifacts relative to the service directory.
Include ordinary files and directories only. Symlinks and special files fail the copy.
A waiting test starts automatically when resources fit. Poll status while developing.

Try several rounds of controlled changes. For example, from the same strong version
vary retrieval in one candidate, reranking in another and evidence selection in a third.
Submit each as soon as it is ready, before waiting for earlier results. Compare results,
keep improvements that generalize, combine them, and retest. Budget enough time for a
complete test and final self_check. Do not interrupt self_check, evaluators or gateways.

The shared reader can occasionally vary even on the same evidence. When a small gain
would change your final choice, retest the unchanged finalists if time allows, ideally
with no other tests in flight. Check the same_snapshot score range in status and look
for consistent improvements on your own labelled samples.

You own the final choice. Restore your chosen files yourself in WORKSPACE, verify the
service starts there and run the original self_check on that final version. No test
will update WORKSPACE for you. Pending tests end with the agent or the build deadline.
