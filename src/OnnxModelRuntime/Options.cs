namespace OnnxModelRuntime;

public static class OnnxModelRuntimeDefaults
{
    public const int ThreadsPerModel = 16;
    public const int MaximumAutoThreadsPerModel = 16;
    public const int AutomaticConcurrentRequestsPerModelCap = 8;
    public const int QueueCapacity = 256;
}

public sealed record ResolvedOnnxModelRuntimeOptions(
    int ModelInstanceCount,
    int ThreadsPerModel,
    int ConcurrentRequestsPerModel,
    int QueueCapacity)
{
    public int TotalConcurrentRequests => ModelInstanceCount * ConcurrentRequestsPerModel;
    public int MaximumRecoveryAttempts { get; init; }
    public bool ClassifyRecoveryFailures { get; init; }
}

public sealed class OnnxModelRuntimeOptions
{
    /// <summary>Number of independent model instances/sessions held in memory.</summary>
    public int ModelInstanceCount { get; set; } = 1;

    /// <summary>ONNX Runtime intra-op threads per model instance. Zero enables hardware-based automatic resolution.</summary>
    public int ThreadsPerModel { get; set; } = OnnxModelRuntimeDefaults.ThreadsPerModel;

    /// <summary>Maximum threads/model used only when <see cref="ThreadsPerModel"/> is zero.</summary>
    public int MaximumAutoThreadsPerModel { get; set; } = OnnxModelRuntimeDefaults.MaximumAutoThreadsPerModel;

    /// <summary>
    /// Simultaneous inference calls allowed per model instance. Zero means automatic:
    /// max(1, min(ThreadsPerModel / 2, 8)). Explicit positive values are honored as-is.
    /// </summary>
    public int ConcurrentRequestsPerModel { get; set; }

    /// <summary>Maximum number of requests held by the global bounded channel before producers asynchronously wait.</summary>
    public int QueueCapacity { get; set; } = OnnxModelRuntimeDefaults.QueueCapacity;

    /// <summary>
    /// Maximum replacement-creation attempts after an instance fails. Zero preserves unlimited retries.
    /// Exhausting a positive limit permanently faults the slot; startup creation is not included.
    /// </summary>
    public int MaximumRecoveryAttempts { get; set; }

    /// <summary>
    /// Apply the configured failure classifier to replacement-creation failures. Fatal failures stop
    /// recovery, and memory pressure delays the next attempt by at least one second. False preserves
    /// the existing retry-all-creation-failures policy. A classifier failure terminates recovery safely.
    /// </summary>
    public bool ClassifyRecoveryFailures { get; set; }

    public ResolvedOnnxModelRuntimeOptions Resolve()
    {
        Validate();
        var threads = ThreadsPerModel > 0
            ? ThreadsPerModel
            : Math.Max(1, Math.Min(MaximumAutoThreadsPerModel, Environment.ProcessorCount / ModelInstanceCount));

        var concurrency = ConcurrentRequestsPerModel > 0
            ? ConcurrentRequestsPerModel
            : Math.Clamp(threads / 2, 1, OnnxModelRuntimeDefaults.AutomaticConcurrentRequestsPerModelCap);

        return new ResolvedOnnxModelRuntimeOptions(ModelInstanceCount, threads, concurrency, QueueCapacity)
        {
            MaximumRecoveryAttempts = MaximumRecoveryAttempts,
            ClassifyRecoveryFailures = ClassifyRecoveryFailures
        };
    }

    private void Validate()
    {
        if (ModelInstanceCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(ModelInstanceCount));
        if (ThreadsPerModel < 0)
            throw new ArgumentOutOfRangeException(nameof(ThreadsPerModel));
        if (MaximumAutoThreadsPerModel <= 0)
            throw new ArgumentOutOfRangeException(nameof(MaximumAutoThreadsPerModel));
        if (ConcurrentRequestsPerModel < 0)
            throw new ArgumentOutOfRangeException(nameof(ConcurrentRequestsPerModel));
        if (QueueCapacity <= 0)
            throw new ArgumentOutOfRangeException(nameof(QueueCapacity));
        if (MaximumRecoveryAttempts < 0)
            throw new ArgumentOutOfRangeException(nameof(MaximumRecoveryAttempts));
    }
}
