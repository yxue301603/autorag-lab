
### Paired development comparisons and final verification

Use the remaining budget to try distinct retrieval ideas, then compare finalists.
Start with a strong runnable retriever and save its complete files outside WORKSPACE.
Measure it early. Reserve enough time for another full test, restoration and self_check.

* Explore different ways of finding and ranking evidence before sweeping small settings.
  Where the visible training data supports it, compare a lexical and a dense retriever,
  a learned reranker trained on hard negatives, and a question decomposition or follow-up
  search grounded in the first retrieval. Pick what suits the task.
* Keep the ranker fixed when comparing evidence budgets. Compare the strongest complete
  supporting chain alone, a few diverse chains, and more context. For graph search,
  distinguish a complete path from the first few text snippets. For multi-hop questions
  verify that necessary intermediate facts survive. Use only genuine corpus evidence.
  Judge answerability from support, without inferring labels from dataset templates.
  If support is weak, retrieve another angle or return fewer supported passages.
  Do not reverse relevance scores or insert unrelated text to make a reader abstain.
* Submit independent variants in parallel when capacity permits. Keep named, restorable
  backups in HOME. Change one factor at a time for comparisons of close alternatives.
* When moving a trained model, check the copy command's exit status and compare sizes
  or checksums with the backup. A failed copy can leave zero-byte weights and configs.
  Use `"$TASK_DIR/test" submit v0 --check-model-files` to catch empty model files
  before queuing a test. Restore any broken files and retry. A nonempty file still
  needs a startup check.

    "$TASK_DIR/test" shortlist
    "$TASK_DIR/test" compare t0001 t0002 --snapshot-mean
    "$TASK_DIR/test" compare t0001 t0002
    "$TASK_DIR/test" verify t0002

Shortlist groups identical file contents and shows the three highest snapshot averages
and each reader's leader, using the first valid test ID as a handle. Use compare with
--snapshot-mean for two distinct snapshots. It averages valid repeats per question
before pairing, just as the shortlist averages the scores. Omit the flag for two
specific runs, including retests of the same files. Both return candidate minus
reference on the 0 to 1 scale. Check changed_inputs against comparable_inputs.
In snapshot mode, missing and varying inputs are counted separately. If
identical_inputs is true, score variation is repeat noise.
The approximate 95% intervals describe sampling variation, without adjustment for
repeated attempts. A small lead, especially with a mean interval crossing zero or
opposite reader directions, deserves a check on separate labelled training examples.
Use coverage, consistency, errors and latency alongside the scores.

After self_check on a fixed sample from the visible train.jsonl, set OUT to that
self_check output directory and N to the sample size. Check raw retrieval locally.

    "$TASK_DIR/test" evidence --expected "$N" < "$OUT/evidence.jsonl"

Compare the same sample_sha256 across versions. Check whether all supporting documents
fit in the first four passages where labels exist. On entity questions, compare answer
mentions in the first two passages versus anywhere. A mention can be incidental.
These checks cannot replace reader scores or establish what fits after token packing.

Choose the final version yourself. Restore its complete files, run verify with its
valid ID and run the original self_check. Verify compares filenames and file bytes
using the same snapshot digest. It never writes files and does not check permissions,
startup or retrieval. Keep scratch files and caches outside WORKSPACE. If you change
the final files, re-test when time allows and repeat the checks. Report the ID actually
delivered and any remaining mismatch.
