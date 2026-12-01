# Concurrency, queueing, and recovery

## Model copies are not request concurrency

`ModelInstanceCount`, `ThreadsPerModel`, and `ConcurrentRequestsPerModel` tune different resources.

A model instance is an independently created executable instance and, with the standard factory, an independent ONNX `InferenceSession`. `ConcurrentRequestsPerModel` is the number of requests permitted to call that instance concurrently. A second concurrent request therefore does not imply a second model copy.

Automatic concurrent requests/model are resolved as:

```text
max(1, min(ThreadsPerModel / 2, 8))
```

Examples:

| Threads/model | Automatic concurrent requests/model |
|---:|---:|
| 1 | 1 |
| 2 | 1 |
| 4 | 2 |
| 8 | 4 |
| 12 | 6 |
| 16 | 8 |
| 24 | 8 |
| 32 | 8 |

The cap is a package default. `ConcurrentRequestsPerModel = 24`, for example, is accepted and honored.

## Bounded global queue

The runtime uses one `BoundedChannel<T>` with `FullMode = Wait`.

That design provides two boundaries:

1. the channel limits requests waiting to be scheduled;
2. each model instance limits active requests already executing against it.

When the queue is full, a producer awaits `WriteAsync`. Waiting writers still retain their requests, and the scheduler may hold one additional request outside the channel while it waits for instance capacity. `QueueCapacity` is not a total retained-memory limit. A producer that starts many calls without awaiting admission/completion must apply its own concurrency or memory limit.

Cancellation can stop a producer waiting to enter the channel. A queued request has a cancellation registration that can complete it without waiting for earlier requests. A per-request state transition arbitrates cancellation against execution: if cancellation wins while waiting, the adapter never receives the input; once execution owns it, only the worker can complete the operation.

## Cancellation and input/response ownership

`RunAsync` completion is the boundary after which a caller can release borrowed request data. It never cancels just the public wait while an adapter still uses that data. During execution the token is supplied to the adapter, which decides whether and how to stop safely.

- An adapter that observes cancellation and throws completes the public task as canceled after its cleanup/finally paths run.
- An adapter that returns successfully despite late cancellation completes the public task successfully. Its response reaches the caller, who retains responsibility for disposing it if appropriate.
- The generic runtime does not inspect `TResponse` for disposal interfaces or silently discard successful responses. Adapters clean up their own partial results before throwing.
- During a recoverable retry, the request returns to the waiting state only after the previous execution has relinquished input. Cancellation can then complete promptly without reexecution.

Adapters must finish using input before returning or throwing; background work retaining a caller buffer after `Execute` completes violates that ownership contract. One executor object is shared across sessions and may be called concurrently, so mutable tensor buffers must be per-request or safely pooled.

## Least-loaded scheduler

For every dispatch the scheduler first finds the smallest active-request count among healthy, non-full instances. It then searches from a rotating cursor for an instance at that minimum.

For two instances with maximum 4 requests each:

```text
request 1 -> A 1/4, B 0/4
request 2 -> A 1/4, B 1/4
request 3 -> A 2/4, B 1/4
request 4 -> A 2/4, B 2/4
```

This spreads work as capacity is added instead of filling A to 4/4 before B receives anything.

## Reservation correctness

A reservation increments `ActiveRequests` before execution begins. Every execution path releases it in `finally`, including:

- successful model execution;
- request cancellation;
- ordinary application exceptions;
- recoverable infrastructure exceptions;
- OOM/memory-pressure exceptions;
- fatal failures.

A canceled or failed call therefore cannot leak a slot.

## Recoverable instance failure

When a failure is classified `RecoverableInstance`:

```text
Healthy
  |
  | failure: remove from scheduler immediately
  v
Draining
  |
  | existing ActiveRequests -> 0
  v
Recovering
  |
  | dispose failed model/session
  | create replacement
  |
  +-- failure --> Faulted --backoff--> Recovering
  |
  +-- success --> Healthy, generation + 1
```

The instance remains unavailable during all recreation failures. Merely waiting for a backoff timer does not make it healthy.

The first recreation attempt after an ordinary recoverable failure has no artificial delay. Subsequent failures use bounded exponential backoff beginning at 250 ms and capped at 10 seconds.

### Optional replacement policy

`MaximumRecoveryAttempts = 0` and `ClassifyRecoveryFailures = false` preserve unlimited retry of replacement creation. These are the defaults. Set a positive attempt limit to permanently retire a slot after that many unsuccessful replacement creations in one recovery cycle. Initial startup is not counted, and a successful replacement starts a new generation/cycle.

With `ClassifyRecoveryFailures = true`, the configured `IInferenceFailureClassifier` also receives creation exceptions:

| Classification | Creation behavior |
|---|---|
| `Fatal` | Permanently fault the slot and wake waiting scheduling decisions. |
| `MemoryPressure` | Retry with the normal backoff, but wait at least one second before the next create. |
| `Application` / `RecoverableInstance` | Retry, subject to the configured attempt limit. |
| Classifier throws | Permanently fault the slot and retain both failures in diagnostics. |

The attempt limit bounds the number of creations, not time spent in an individual `Create`. Factories must cooperate with shutdown cancellation. Other healthy instances continue serving requests. If every slot is permanently faulted, requests receive a fatal unavailable result rather than waiting indefinitely.

### Concurrent failure severity

More than one request can still be active against the generation that has just entered `Draining`. Their failures are combined by severity rather than by arrival order:

```text
Fatal > MemoryPressure > RecoverableInstance
```

A later fatal failure permanently faults the generation even if an earlier request already began ordinary recovery. A later memory-pressure failure upgrades an ordinary recovery to use the pressure-release delay. This makes the final lifecycle decision describe the most severe observed failure from that generation; the first request to report a failure does not accidentally win a race. `Application` failures remain per-request errors and do not participate in the unhealthy transition.

## Request retry

A request that encountered `RecoverableInstance` is re-enqueued through the global scheduler at most once.

This matters because re-enqueueing, rather than directly invoking a different session, preserves all normal behavior:

- least-loaded routing;
- queue bounds;
- cancellation;
- use of another healthy instance when available;
- waiting for a replacement when the failed instance was the only copy.

If the retried request hits another recoverable instance failure, it fails to the caller rather than recursively retrying.

## Memory pressure

`MemoryPressure` still quarantines and rebuilds the failing instance, but the failed request is completed with an error instead of being sent to another loaded copy.

The first memory-pressure rebuild attempt waits one second. This creates a small pressure-release window before allocating another full session/model copy.

This policy is intentionally conservative: if one instance cannot allocate memory, immediately replaying the request against another loaded instance can cause cascading allocation failures.

The runtime can only recover if the process remains alive. An operating-system, container, or cgroup OOM kill is outside an in-process recovery library's control.

## Application failures

`Application` errors are returned to the caller unchanged. They do not mark the model unhealthy and do not recreate a session.

This is important for a generic runtime: invalid model-specific input should not be conflated with broken ONNX infrastructure.

## Failure-classifier errors

If a custom execution classifier throws, the runtime completes the caller with `OnnxModelExecutionException`, containing an inner `AggregateException` with the original adapter exception and classifier exception. It does not retry that request. The built-in classifier supplies only the fallback instance policy for recognized ONNX/OOM failures. Capacity is returned and worker completion is observed, so the failing extension cannot strand the public request.

## Fatal failures

`Fatal` removes the affected model instance from service after its active work drains and disposes it without a rebuild loop. Other healthy instances remain eligible.

Per-instance `PermanentlyFaulted` and aggregate `PermanentlyFaultedModelInstanceCount` identify retired capacity separately. The recovering count includes only draining/recovering/retryable-faulted slots that can still be replaced. Disposed instances are excluded from both aggregate counts.

## Disposal

Disposal follows a deterministic shutdown order:

1. mark the runtime disposed so new work is rejected;
2. complete the channel writer;
3. cancel scheduler/recovery waits;
4. complete pending queued work deterministically;
5. await scheduler termination;
6. await in-flight request tasks;
7. await recovery/fault lifecycle tasks;
8. detach every remaining model and mark every slot `Disposed` under the scheduler lock;
9. dispose the detached models outside the scheduler lock;
10. dispose scheduler synchronization resources.

Synchronous model execution that ignores cancellation is still awaited. This prevents the runtime from disposing an `InferenceSession` while a native `Run()` call is still using it. All concurrent/repeated disposal calls await one shared shutdown task; they observe the same completion or error. Errors thrown by consumer shutdown-token callbacks are reported after cleanup rather than aborting it.
