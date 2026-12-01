---
name: pr-review
description: Review or re-review pypto-lib model development and optimization PRs against models.md. Use for /pr-review with a model PR number or URL, model-rule compliance checks, or a fresh look after a model PR update.
---

# Review a pypto-lib model PR

Use the [project working agreements](../../CLAUDE.md) throughout. Keep
findings in the conversation unless the user asks to post them or take
further action.

## Establish the revision

Resolve the PR in its target repository. For a number, use the upstream
pypto-lib repository. For a URL, use its repository. For example:

```sh
gh pr view 1937 -R hw-native-sys/pypto-lib --json title,body,baseRefOid,headRefOid,files
gh pr diff 1937 -R hw-native-sys/pypto-lib
```

Inspect the merge-base-to-head diff and read callers and surrounding code at
that head. On a re-review, recheck earlier findings against the new revision
and inspect subsequent changes. Identify which findings still apply.

## Model development and optimization

Read the [model rules](../../rules/models.md) and each affected model's
`docs/models/<model>/index.md`. Start with the change to the model caller's
path. For an optimization, identify which target configurations benefit and
whether the evidence justifies the added complexity. Check compatibility with
supported configurations and apply linked coding-style guidance.

- Trace a changed argument from its real callers into the kernel. Identify
  which callers need a different computation or schedule and which merely
  forward the value. For a mode selector, follow each choice into its branch.
  Decide whether the caller can handle the requirement locally or needs the
  shared interface to expose it.
  For a new `TaskId`, trace tensor reads and writes through intermediate
  tasks to see whether the ordering already exists.
- Trace the inputs that select the tile, including the configured shape,
  tuning profile, live work or hardware allocation as applicable. Where the
  selection changes, check the reason on both sides of the boundary using
  padded work, tile counts or the resource limit that triggers a fallback.
  For a changed SPMD launch, compare the actual worker count with available
  AICs or AIVs and check how workers cover remaining tiles.
- Compare the measured configurations and timed operations with the claimed
  gain and workload range. Narrow an unsupported claim. Request broader
  timing before approval when the PR's objective or the decision to maintain
  another implementation depends on the broader gain.
- Follow changed imports and wrappers to the operator that owns the work.
  Search for callers that still use a replaced implementation.
- For each new file, identify who uses it, what distinct responsibility it
  owns, and why it belongs outside the existing files. If the split lacks a
  concrete benefit, recommend extending the existing file that owns the work
  or dropping the addition if it has no consumer.
- Trace a caller's input to the output or state the executable entry checks.
  For a coverage finding, identify a concrete failure the existing CI and
  author runs could miss on a supported configuration, such as an incorrect
  output or a hang on the next dispatch. Use a focused local check when it
  would resolve a material uncertainty.
- For CI or golden edits in a model PR, compare the affected job, reference
  or harness behavior with the base revision. Use the
  [validation rules](../../rules/models.md#contracts-and-validation) to judge
  whether the model change needs the edit.

## Report findings

Lead with the conclusion for the reviewed head. In a sentence or two, say
what changed on the caller's path and whether the documented target deployment
uses it. If only the CI configuration is known, identify it as the tested
configuration. Give the trigger for each finding, including issues specific
to other supported deployments. Order findings by impact, link to the
relevant line at that revision, and explain the consequence and smallest
actionable change. State which design issues warrant revision and why. For a
verification gap, weigh the consequence on the affected path and the evidence
already available before recommending that it block approval. Distinguish
such gaps from demonstrated defects and optional cleanup in the initial
verdict. If there are no actionable findings, say so. Summarize evidence
from CI, the author and your own checks, including any material path that
remains unverified.
