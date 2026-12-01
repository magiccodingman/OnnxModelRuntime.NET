# Engineering review implementation status

This change addresses the runtime items from the 30 November 2026 engineering review without changing model-specific tensor contracts or native ABI v1.

| Review item | Implemented behavior | Regression coverage |
|---|---|---|
| R-01: classifier exception strands request | Fault the request with both original exceptions; apply the built-in fallback instance policy without retrying that request; observe worker completion. | Throwing classifier returns a bounded error, retains exception instances, and allows a subsequent request. |
| R-02: permanent faults counted as recovery | Exclude permanent slots from recovering; expose permanent status/count separately. | Fatal slot reports zero recovering and one permanent slot; terminal creation policies are also covered. |
| C-01: cancellation input lifetime | Prompt queued/pre-start cancellation; in-flight completion waits for the adapter to relinquish input. Successful late responses remain caller-owned and are delivered. | Borrowed-array/owned-response fixture, cancellation during adapter finally, channel-wait cancellation, and canceled retry. |
| C-02: concurrent disposal | All callers await one shutdown completion; cancellation-callback errors do not skip cleanup. | Gated in-flight execution plus concurrent/repeated disposal, and a throwing factory shutdown callback. |
| Optional recreation policy | Add opt-in attempt limits and creation classification; retain unlimited retry defaults. | Attempt exhaustion, fatal creation, classifier error, memory-pressure delay, and unchanged default retry behavior. |

## Deliberate ownership decisions

Cancellation is cooperative once execution starts. A caller may safely release a borrowed request after `RunAsync` completes, whether it succeeds, faults or cancels. A successful adapter response is delivered even if its token was canceled during execution, and the caller owns any response cleanup. The runtime does not assume ownership from a disposal interface. A factory/adapter must not retain borrowed data in background work after it returns.

The bounded channel is not a hard limit on all producer-retained memory. Documentation now states that waiting writers and one scheduler-held request exist outside the channel. Hosts should bound outstanding callers for large requests. A rejected-overload/admission API and separate waiting-writer/queue-latency telemetry remain possible follow-up work; this change does not invent new overload semantics.

## Remaining scoped work

- Exposing recovery policy knobs through native ABI v1 requires a versioned options extension. Existing native struct sizes and defaults are intentionally retained.
- Recovery attempt limits cannot interrupt a factory blocked inside native creation. Factories must cooperate with shutdown; an isolated worker process is needed when forced termination is a requirement.
- Performance tuning still needs representative model/provider/sequence-length measurements. This change does not claim that a different thread/concurrency default or scheduler rewrite is faster.
- Higher-level model-generation leases, tokenizer lifetime and artifact leases belong to the embedding/artifact packages; this runtime continues to own only its instances and accepted work.

## Linked implementation review

Embedding integration: [OnnxTextEmbeddings.NET PR #15](https://github.com/magiccodingman/OnnxTextEmbeddings.NET/pull/15). Companion infrastructure: https://github.com/magiccodingman/ModelArtifacts.NET/pull/3.

The embedding PR contains the original audit PDF/evidence and an explicit pinned-package integration path. Release the corrected infrastructure packages before releasing the embedding package; no merge or package publication has been performed by this review.
