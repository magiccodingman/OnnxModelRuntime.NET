using System.Diagnostics;

namespace OnnxModelRuntime.Tests;

public sealed partial class RuntimeTests
{
    [Fact]
    public void RecoveryOptions_DefaultToExistingPolicyAndRejectNegativeAttemptLimit()
    {
        var defaults = new OnnxModelRuntimeOptions().Resolve();
        Assert.Equal(0, defaults.MaximumRecoveryAttempts);
        Assert.False(defaults.ClassifyRecoveryFailures);
        Assert.Throws<ArgumentOutOfRangeException>(() => new OnnxModelRuntimeOptions { MaximumRecoveryAttempts = -1 }.Resolve());
    }

    [Fact]
    public async Task RecoveryAttemptLimit_TerminatesUnavailableRequestsAndPreservesLastFailure()
    {
        var factory = new FakeFactory<int, int>((context, _) => context.Generation == 1
            ? new FakeModel<int, int>(0, (_, _) => throw new RecoverableTestException("execution failure"))
            : throw new InvalidOperationException("replacement unavailable"));
        await using var runtime = new global::OnnxModelRuntime.OnnxModelRuntime<int, int>(factory,
            new OnnxModelRuntimeOptions { ThreadsPerModel = 1, ConcurrentRequestsPerModel = 1, MaximumRecoveryAttempts = 2 },
            TestFailureClassifier.Instance);

        var error = await Assert.ThrowsAsync<OnnxModelExecutionException>(() => runtime.RunAsync(1).WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Equal(InferenceFailureKind.Fatal, error.FailureKind);
        Assert.Equal(3, factory.CreateCount); // Startup plus the two allowed replacements.
        var info = runtime.GetRuntimeInfo();
        Assert.Equal(2, info.Instances[0].RecoveryAttempts);
        Assert.Contains("replacement unavailable", info.Instances[0].LastFailure);
        Assert.Equal(0, info.RecoveringModelInstanceCount);
        Assert.Equal(1, info.PermanentlyFaultedModelInstanceCount);
        await Assert.ThrowsAsync<OnnxModelExecutionException>(() => runtime.RunAsync(2).WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Equal(3, factory.CreateCount);
    }

    [Fact]
    public async Task ClassifiedFatalRecreationFailure_StopsAfterOneReplacementAttempt()
    {
        var factory = new FakeFactory<int, int>((context, _) => context.Generation == 1
            ? new FakeModel<int, int>(0, (_, _) => throw new RecoverableTestException("execution failure"))
            : throw new FatalTestException("invalid replacement model"));
        await using var runtime = new global::OnnxModelRuntime.OnnxModelRuntime<int, int>(factory,
            new OnnxModelRuntimeOptions { ThreadsPerModel = 1, ConcurrentRequestsPerModel = 1, ClassifyRecoveryFailures = true },
            TestFailureClassifier.Instance);

        var error = await Assert.ThrowsAsync<OnnxModelExecutionException>(() => runtime.RunAsync(1).WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Equal(InferenceFailureKind.Fatal, error.FailureKind);
        Assert.Equal(2, factory.CreateCount);
        Assert.True(runtime.GetRuntimeInfo().Instances[0].PermanentlyFaulted);
        Assert.Contains("invalid replacement model", runtime.GetRuntimeInfo().Instances[0].LastFailure);
    }

    [Fact]
    public async Task UnclassifiedRecreationFailure_PreservesExistingRetryPolicy()
    {
        var replacementAttempts = 0;
        var factory = new FakeFactory<int, int>((context, _) =>
        {
            if (context.Generation == 1)
                return new FakeModel<int, int>(0, (_, _) => throw new RecoverableTestException("execution failure"));
            if (Interlocked.Increment(ref replacementAttempts) == 1)
                throw new FatalTestException("ignored by opt-in classification policy");
            return new FakeModel<int, int>(0, (request, _) => request);
        });
        await using var runtime = CreateRuntime(factory, modelCount: 1, concurrency: 1, classifier: TestFailureClassifier.Instance);

        Assert.Equal(7, await runtime.RunAsync(7).WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Equal(3, factory.CreateCount);
        Assert.Equal(0, runtime.GetRuntimeInfo().PermanentlyFaultedModelInstanceCount);
    }

    [Fact]
    public async Task RecoveryClassifierFailure_StopsAndRecordsBothErrors()
    {
        var factory = new FakeFactory<int, int>((context, _) => context.Generation == 1
            ? new FakeModel<int, int>(0, (_, _) => throw new RecoverableTestException("execution failure"))
            : throw new InvalidOperationException("replacement unavailable"));
        var classifier = new DelegateFailureClassifier(error => error is RecoverableTestException
            ? InferenceFailureKind.RecoverableInstance
            : throw new InvalidOperationException("creation policy failed"));
        await using var runtime = new global::OnnxModelRuntime.OnnxModelRuntime<int, int>(factory,
            new OnnxModelRuntimeOptions { ThreadsPerModel = 1, ConcurrentRequestsPerModel = 1, ClassifyRecoveryFailures = true },
            classifier);

        await Assert.ThrowsAsync<OnnxModelExecutionException>(() => runtime.RunAsync(1).WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Equal(2, factory.CreateCount);
        var info = runtime.GetRuntimeInfo().Instances[0];
        Assert.True(info.PermanentlyFaulted);
        Assert.Contains("replacement unavailable", info.LastFailure);
        Assert.Contains("creation policy failed", info.LastFailure);
    }

    [Fact]
    public async Task ClassifiedCreationMemoryPressure_DelaysNextAttemptAndThenRecovers()
    {
        var replacementAttempts = 0;
        var pressureAt = new Stopwatch();
        var delayBeforeNextCreation = TimeSpan.Zero;
        var factory = new FakeFactory<int, int>((context, _) =>
        {
            if (context.Generation == 1)
                return new FakeModel<int, int>(0, (_, _) => throw new RecoverableTestException("execution failure"));
            if (Interlocked.Increment(ref replacementAttempts) == 1)
            {
                pressureAt.Start();
                throw new MemoryPressureTestException("replacement allocation failed");
            }
            delayBeforeNextCreation = pressureAt.Elapsed;
            return new FakeModel<int, int>(0, (request, _) => request);
        });
        await using var runtime = new global::OnnxModelRuntime.OnnxModelRuntime<int, int>(factory,
            new OnnxModelRuntimeOptions { ThreadsPerModel = 1, ConcurrentRequestsPerModel = 1, ClassifyRecoveryFailures = true },
            TestFailureClassifier.Instance);

        Assert.Equal(9, await runtime.RunAsync(9).WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.True(delayBeforeNextCreation >= TimeSpan.FromMilliseconds(900), $"Recreated too soon: {delayBeforeNextCreation}.");
        Assert.Equal(3, factory.CreateCount);
    }
}
