using Microsoft.ML.OnnxRuntime;

namespace OnnxModelRuntime;

/// <summary>Creates independently hosted executable model instances for the runtime.</summary>
public interface IOnnxModelInstanceFactory<TRequest, TResponse>
{
    IOnnxModelInstance<TRequest, TResponse> Create(
        OnnxModelInstanceCreationContext context,
        CancellationToken cancellationToken = default);
}

/// <summary>An executable model instance owned and disposed by <see cref="OnnxModelRuntime{TRequest,TResponse}"/>.</summary>
/// <remarks>
/// Execute may be called concurrently. It must relinquish borrowed request resources before returning or throwing;
/// it must not keep using them in background work after completion. Cancellation is cooperative. A successful response
/// belongs to the caller, even when cancellation was requested while Execute was running. Clean up partial responses
/// before throwing; the generic runtime does not infer ownership from IDisposable or IAsyncDisposable.
/// </remarks>
public interface IOnnxModelInstance<in TRequest, out TResponse> : IDisposable
{
    TResponse Execute(TRequest request, CancellationToken cancellationToken = default);
}

/// <summary>Model-specific ONNX tensor construction and output interpretation.</summary>
/// <remarks>
/// One executor object is shared across all sessions and concurrent calls. Keep per-request buffers local or safely
/// pooled, and finish using borrowed request resources before Execute returns or throws. A successful response transfers
/// to the caller; observe cancellation inside the adapter when execution can be interrupted safely.
/// </remarks>
public interface IOnnxModelExecutor<in TRequest, out TResponse>
{
    TResponse Execute(InferenceSession session, TRequest request, CancellationToken cancellationToken = default);
}

/// <summary>Context supplied whenever the runtime creates or rebuilds an instance.</summary>
public sealed record OnnxModelInstanceCreationContext(
    int InstanceIndex,
    int Generation,
    int ThreadsPerModel);
