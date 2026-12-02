namespace OnnxModelRuntime;

public enum ModelInstanceHealth
{
    Starting = 0,
    Healthy = 1,
    Draining = 2,
    Recovering = 3,
    Faulted = 4,
    Disposed = 5
}

public sealed record ModelInstanceRuntimeInfo(
    int Index,
    ModelInstanceHealth Health,
    int ActiveRequests,
    int MaxConcurrentRequests,
    int Generation,
    int TotalRecoveries,
    int RecoveryAttempts,
    string? LastFailure)
{
    /// <summary>True when this slot has no replacement attempt scheduled, including while it drains.</summary>
    public bool PermanentlyFaulted { get; init; }
}

public sealed record OnnxModelRuntimeInfo(
    int ModelInstanceCount,
    int ThreadsPerModel,
    int ConcurrentRequestsPerModel,
    int QueueCapacity,
    int QueuedRequests,
    int ActiveRequests,
    int HealthyModelInstanceCount,
    int RecoveringModelInstanceCount,
    IReadOnlyList<ModelInstanceRuntimeInfo> Instances)
{
    public int TotalConcurrentRequests => ModelInstanceCount * ConcurrentRequestsPerModel;
    public int PermanentlyFaultedModelInstanceCount => Instances.Count(instance =>
        instance.PermanentlyFaulted && instance.Health != ModelInstanceHealth.Disposed);
}
