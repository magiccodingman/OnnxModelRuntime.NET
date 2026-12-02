namespace OnnxModelRuntime.Tests;

public sealed partial class RuntimeTests
{
    [Fact]
    public async Task ThrowingFailureClassifier_CompletesRequestPreservesBothErrorsAndReturnsCapacity()
    {
        var inferenceError = new InvalidOperationException("adapter failure");
        var classifierError = new InvalidOperationException("classifier failure");
        var factory = new FakeFactory<int, int>((context, _) => new FakeModel<int, int>(context.InstanceIndex, (request, _) =>
            request == 1 ? throw inferenceError : request));
        var classifier = new DelegateFailureClassifier(_ => throw classifierError);
        var runtime = CreateRuntime(factory, modelCount: 1, concurrency: 1, classifier: classifier);
        try
        {
            var error = await Assert.ThrowsAsync<OnnxModelExecutionException>(() => runtime.RunAsync(1).WaitAsync(TimeSpan.FromSeconds(5)));
            var aggregate = Assert.IsType<AggregateException>(error.InnerException);
            Assert.Collection(aggregate.InnerExceptions,
                original => Assert.Same(inferenceError, original),
                policy => Assert.Same(classifierError, policy));
            Assert.Equal(InferenceFailureKind.Application, error.FailureKind);
            Assert.Equal(2, await runtime.RunAsync(2).WaitAsync(TimeSpan.FromSeconds(5)));
        }
        finally
        {
            await runtime.DisposeAsync();
        }
        Assert.Equal(1, factory.Models[0].DisposeCount);
    }

    [Fact]
    public async Task PermanentlyFaultedSlot_IsNotReportedAsRecovering()
    {
        var factory = new FakeFactory<int, int>((context, _) => new FakeModel<int, int>(context.InstanceIndex, (_, _) => throw new FatalTestException("fatal")));
        await using var runtime = CreateRuntime(factory, modelCount: 1, concurrency: 1, classifier: TestFailureClassifier.Instance);
        await Assert.ThrowsAsync<OnnxModelExecutionException>(() => runtime.RunAsync(1).WaitAsync(TimeSpan.FromSeconds(5)));
        await WaitUntilAsync(() => runtime.GetRuntimeInfo().Instances[0].Health == ModelInstanceHealth.Faulted);

        var info = runtime.GetRuntimeInfo();
        Assert.Equal(0, info.HealthyModelInstanceCount);
        Assert.Equal(0, info.RecoveringModelInstanceCount);
        Assert.Equal(1, info.PermanentlyFaultedModelInstanceCount);
        Assert.True(info.Instances[0].PermanentlyFaulted);
    }

    private sealed class DelegateFailureClassifier(Func<Exception, InferenceFailureKind> classify) : IInferenceFailureClassifier
    {
        public InferenceFailureKind Classify(Exception exception) => classify(exception);
    }
}
