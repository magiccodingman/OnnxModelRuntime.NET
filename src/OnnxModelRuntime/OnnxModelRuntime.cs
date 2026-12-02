using System.Collections.Concurrent;
using System.Threading.Channels;

namespace OnnxModelRuntime;

/// <summary>
/// Generic bounded, least-loaded runtime for independently hosted model instances. It intentionally knows nothing
/// about model tensor names, tokenization, pooling, vector shapes, prompts, or response semantics.
/// </summary>
public sealed partial class OnnxModelRuntime<TRequest, TResponse> : IAsyncDisposable
{
    private sealed class WorkItem(TRequest request, CancellationToken cancellationToken)
    {
        private const int Waiting = 0;
        private const int Executing = 1;
        private const int Completed = 2;
        private int _state = Waiting;
        private readonly TaskCompletionSource<TResponse> _completion = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public TRequest Request { get; } = request;
        public CancellationToken CancellationToken { get; } = cancellationToken;
        public Task<TResponse> Task => _completion.Task;
        public int InfrastructureRetries { get; private set; }

        public void CancelWhileWaiting()
        {
            if (CancellationToken.IsCancellationRequested &&
                Interlocked.CompareExchange(ref _state, Completed, Waiting) == Waiting)
                _completion.TrySetCanceled(CancellationToken);
        }

        public bool TryBeginExecution()
        {
            CancelWhileWaiting();
            // Once an adapter can use borrowed request data, cancellation may not
            // complete the public operation until that adapter has returned.
            return Interlocked.CompareExchange(ref _state, Executing, Waiting) == Waiting;
        }

        public bool PrepareForRetry()
        {
            InfrastructureRetries++;
            Interlocked.CompareExchange(ref _state, Waiting, Executing);
            // Cancellation could have arrived while the previous attempt was still
            // executing, when its callback deliberately could not complete us.
            CancelWhileWaiting();
            return Volatile.Read(ref _state) == Waiting;
        }

        public void CompleteResult(TResponse response)
        {
            Interlocked.Exchange(ref _state, Completed);
            // A successful adapter owns the cancellation decision. Always deliver
            // its response; the caller, not this generic runtime, owns its cleanup.
            _completion.TrySetResult(response);
        }

        public void CompleteException(Exception exception)
        {
            if (Interlocked.Exchange(ref _state, Completed) != Completed)
                _completion.TrySetException(exception);
        }

        public void CompleteCanceled()
        {
            if (Interlocked.Exchange(ref _state, Completed) != Completed)
                _completion.TrySetCanceled(CancellationToken);
        }
    }

    private sealed class ModelInstance(
        int index,
        IOnnxModelInstance<TRequest, TResponse> model,
        int maxConcurrentRequests)
    {
        public int Index { get; } = index;
        public IOnnxModelInstance<TRequest, TResponse>? Model { get; set; } = model;
        public int MaxConcurrentRequests { get; } = maxConcurrentRequests;
        public int ActiveRequests { get; set; }
        public ModelInstanceHealth Health { get; set; } = ModelInstanceHealth.Healthy;
        public int Generation { get; set; } = 1;
        public int TotalRecoveries { get; set; }
        public int RecoveryAttempts { get; set; }
        public string? LastFailure { get; set; }
        public TaskCompletionSource<bool>? Drained { get; set; }
        public Task? RecoveryTask { get; set; }
        public bool PermanentlyFaulted { get; set; }
        public bool MemoryPressureRecovery { get; set; }
    }

    private readonly Channel<WorkItem> _channel;
    private readonly ModelInstance[] _instances;
    private readonly IOnnxModelInstanceFactory<TRequest, TResponse> _factory;
    private readonly IInferenceFailureClassifier _failureClassifier;
    private readonly int _maximumRecoveryAttempts;
    private readonly bool _classifyRecoveryFailures;
    private readonly object _gate = new();
    private readonly SemaphoreSlim _capacitySignal = new(0, 1);
    private readonly ConcurrentDictionary<long, Task> _inflight = new();
    private readonly CancellationTokenSource _shutdown = new();
    private readonly Task _scheduler;
    private long _nextWorkId;
    private int _tieBreakerCursor;
    private int _queuedRequests;
    private int _disposeStarted;
    private Task? _disposeTask;

    public OnnxModelRuntime(
        IOnnxModelInstanceFactory<TRequest, TResponse> factory,
        OnnxModelRuntimeOptions? options = null,
        IInferenceFailureClassifier? failureClassifier = null)
    {
        ArgumentNullException.ThrowIfNull(factory);
        _factory = factory;
        _failureClassifier = failureClassifier ?? OnnxRuntimeFailureClassifier.Default;
        var resolved = (options ?? new OnnxModelRuntimeOptions()).Resolve();
        _maximumRecoveryAttempts = resolved.MaximumRecoveryAttempts;
        _classifyRecoveryFailures = resolved.ClassifyRecoveryFailures;

        ModelInstanceCount = resolved.ModelInstanceCount;
        ThreadsPerModel = resolved.ThreadsPerModel;
        ConcurrentRequestsPerModel = resolved.ConcurrentRequestsPerModel;
        QueueCapacity = resolved.QueueCapacity;

        _channel = Channel.CreateBounded<WorkItem>(new BoundedChannelOptions(resolved.QueueCapacity)
        {
            FullMode = BoundedChannelFullMode.Wait,
            SingleReader = true,
            SingleWriter = false,
            AllowSynchronousContinuations = false
        });

        _instances = new ModelInstance[resolved.ModelInstanceCount];
        try
        {
            for (var i = 0; i < _instances.Length; i++)
            {
                var model = _factory.Create(
                    new OnnxModelInstanceCreationContext(i, 1, resolved.ThreadsPerModel),
                    CancellationToken.None);
                _instances[i] = new ModelInstance(i, model, resolved.ConcurrentRequestsPerModel);
            }
        }
        catch
        {
            foreach (var instance in _instances)
            {
                try { instance?.Model?.Dispose(); }
                catch { }
            }
            throw;
        }

        _scheduler = Task.Run(() => SchedulerLoopAsync(_shutdown.Token));
    }

    /// <summary>Convenience constructor for the common case where this runtime directly owns ONNX sessions.</summary>
    public OnnxModelRuntime(
        string modelPath,
        IOnnxModelExecutor<TRequest, TResponse> executor,
        OnnxModelRuntimeOptions? options = null,
        IInferenceFailureClassifier? failureClassifier = null,
        Action<Microsoft.ML.OnnxRuntime.SessionOptions, OnnxModelInstanceCreationContext>? configureSessionOptions = null)
        : this(
            new OnnxSessionModelInstanceFactory<TRequest, TResponse>(modelPath, executor, configureSessionOptions),
            options,
            failureClassifier)
    {
    }

    public int ModelInstanceCount { get; }
    public int ThreadsPerModel { get; }
    public int ConcurrentRequestsPerModel { get; }
    public int QueueCapacity { get; }
    public int TotalConcurrentRequests => ModelInstanceCount * ConcurrentRequestsPerModel;

    public OnnxModelRuntimeInfo GetRuntimeInfo()
    {
        lock (_gate)
        {
            var instances = _instances.Select(instance => new ModelInstanceRuntimeInfo(
                instance.Index,
                instance.Health,
                instance.ActiveRequests,
                instance.MaxConcurrentRequests,
                instance.Generation,
                instance.TotalRecoveries,
                instance.RecoveryAttempts,
                instance.LastFailure)
            {
                PermanentlyFaulted = instance.PermanentlyFaulted
            }).ToArray();

            return new OnnxModelRuntimeInfo(
                ModelInstanceCount,
                ThreadsPerModel,
                ConcurrentRequestsPerModel,
                QueueCapacity,
                Math.Max(0, Volatile.Read(ref _queuedRequests)),
                instances.Sum(instance => instance.ActiveRequests),
                instances.Count(instance => instance.Health == ModelInstanceHealth.Healthy),
                instances.Count(instance => !instance.PermanentlyFaulted &&
                    instance.Health is ModelInstanceHealth.Draining or ModelInstanceHealth.Recovering or ModelInstanceHealth.Faulted),
                instances);
        }
    }

    /// <summary>
    /// Runs one request. Cancellation before execution prevents the adapter from using the request.
    /// Once execution starts, completion waits until the adapter has returned or thrown, so callers
    /// may safely release borrowed input data after awaiting this method. A successful adapter result
    /// is returned even when cancellation was requested during execution; the caller owns that result.
    /// </summary>
    public async Task<TResponse> RunAsync(TRequest request, CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        cancellationToken.ThrowIfCancellationRequested();
        var work = new WorkItem(request, cancellationToken);
        using var registration = cancellationToken.UnsafeRegister(static state => ((WorkItem)state!).CancelWhileWaiting(), work);
        await EnqueueAsync(work, cancellationToken).ConfigureAwait(false);
        return await work.Task.ConfigureAwait(false);
    }

    private async ValueTask EnqueueAsync(WorkItem work, CancellationToken cancellationToken)
    {
        try
        {
            await _channel.Writer.WriteAsync(work, cancellationToken).ConfigureAwait(false);
            Interlocked.Increment(ref _queuedRequests);
        }
        catch (ChannelClosedException ex)
        {
            throw new ObjectDisposedException(nameof(OnnxModelRuntime<TRequest, TResponse>), ex.Message);
        }
    }
}
