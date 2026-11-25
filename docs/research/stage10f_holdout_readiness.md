# Stage 10F independent holdout readiness

An independent reviewer compared the seven active holdout entries with their upstream records. All seven registered fix commits and first parents matched. Four private offline probes produced exactly one assertion failure on the registered parent and one pass on the fix. The audit used isolated source snapshots and made zero model calls.

| Candidate | Independent outcome |
| --- | --- |
| Marshmallow IDN | RED/GREEN for the runtime contract. Correct the recorded fix description before freezing the next catalog. |
| Click short help | RED/GREEN for the runtime contract. Correct the registered target file. |
| Marshmallow nested schema | RED/GREEN for the corrected contract. The earlier contract described a different behavior. |
| Click interrupt handling | RED/GREEN for the corrected contract. The earlier contract described a different behavior. |
| Requests Content-Type | Upstream metadata confirms a contract mismatch. A revised grader is pending. |
| Both urllib3 candidates | First-parent and PR metadata verified. Independent runtime grading is pending. |

The private readiness receipt has SHA-256 `9148f91e6d689ee4c855e28f864d2674d2873f37cc62c0528962ca1ddeebabb1`. The separate execution receipt has SHA-256 `e9b2d3982809835b796411ae45f0635631c4697043c50c5b97a70fd9da7f3e68`. Keep the grader source and expected outcomes outside the agent workspace. Freeze the revised catalog, hashes, model inputs, and grading instructions before any holdout inference. The model runner still needs to consume isolated upstream checkouts and invoke the private grader after agent exit.

Seven tasks can exercise the end-to-end holdout procedure. For scale, a conservative one-sided 95% exact binomial bound with zero observed task-level losses would still put the upper bound at 34.8% over seven independent tasks. Under the same assumptions, 59 independent tasks with zero losses would put that bound below 5%. This is a sizing illustration. The confirmatory design should define its paired quality margin, account for task dependence and repetitions, and size for both quality and cost before execution.
