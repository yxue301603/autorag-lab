
### Test with both small readers

You can test your retrieval system with two small models, Qwen3.5-4B and
Llama-3.2-1B-Instruct. Each successful test runs both on exactly the same questions
and evidence. They are already loaded. Submit through "$TASK_DIR/test" as above.
You do not need to download or start either model.

Try a strong v0 and multiple targeted changes. Submit different candidates while
earlier tests are running. Compare score (Qwen), weak_score (Llama), mean_score
(their arithmetic mean), n_invalid and weak_n_invalid. Look at both scores when
choosing what to keep. A change that helps a weaker reader find the answer in
the evidence can be valuable. Check for conflicting snippets, missing links,
unclear dates, unsupported yes/no decisions and unanswerable questions using
your own labelled examples. Shorten or reorder evidence when useful, and test again.
Both scores are development proxies. You choose and restore the final WORKSPACE
yourself and run the original self_check before the deadline.
