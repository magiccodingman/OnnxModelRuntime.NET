namespace OnnxModelRuntime.Tests;

public sealed partial class RuntimeTests
{
    [Fact]
    public async Task InflightCancellation_WaitsForBorrowedInputAndDeliversSuccessfulOwnedResponse()
    {
        using var entered = new ManualResetEventSlim(false);
        using var release = new ManualResetEventSlim(false);
        using var cancellation = new CancellationTokenSource();
        var response = new OwnedResponse();
        var factory = new FakeFactory<int[], OwnedResponse>((context, _) =>
            new FakeModel<int[], OwnedResponse>(context.InstanceIndex, (input, token) =>
            {
                token.ThrowIfCancellationRequested();
                entered.Set();
                if (!release.Wait(TimeSpan.FromSeconds(5))) throw new TimeoutException("Test execution was not released.");
                response.Value = input[0];
                return response;
            }));
        await using var runtime = CreateRuntime(factory, modelCount: 1, concurrency: 1);
        var input = new[] { 42 };
        var request = runtime.RunAsync(input, cancellation.Token);
        try
        {
            Assert.True(entered.Wait(TimeSpan.FromSeconds(5)));
            cancellation.Cancel();
            await Assert.ThrowsAsync<TimeoutException>(() => request.WaitAsync(TimeSpan.FromMilliseconds(100)));
            Assert.Equal(0, response.DisposeCount);
        }
        finally
        {
            release.Set();
        }

        var delivered = await request.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Same(response, delivered);
        input[0] = -1; // Awaiting the public operation is now a safe input-release boundary.
        Assert.Equal(42, delivered.Value);
        Assert.Equal(0, delivered.DisposeCount);
        delivered.Dispose();
        Assert.Equal(1, delivered.DisposeCount);
    }

    [Fact]
    public async Task ObservedInflightCancellation_WaitsForAdapterFinallyBeforeCompleting()
    {
        using var entered = new ManualResetEventSlim(false);
        using var cleanupEntered = new ManualResetEventSlim(false);
        using var releaseCleanup = new ManualResetEventSlim(false);
        using var cancellation = new CancellationTokenSource();
        var factory = new FakeFactory<int, int>((context, _) => new FakeModel<int, int>(context.InstanceIndex, (request, token) =>
        {
            if (request != 1) return request;
            try
            {
                entered.Set();
                if (!token.WaitHandle.WaitOne(TimeSpan.FromSeconds(5))) throw new TimeoutException("Test request was not canceled.");
                token.ThrowIfCancellationRequested();
                return request;
            }
            finally
            {
                cleanupEntered.Set();
                if (!releaseCleanup.Wait(TimeSpan.FromSeconds(5))) throw new TimeoutException("Test cleanup was not released.");
            }
        }));
        await using var runtime = CreateRuntime(factory, modelCount: 1, concurrency: 1);
        var request = runtime.RunAsync(1, cancellation.Token);
        try
        {
            Assert.True(entered.Wait(TimeSpan.FromSeconds(5)));
            cancellation.Cancel();
            Assert.True(cleanupEntered.Wait(TimeSpan.FromSeconds(5)));
            await Assert.ThrowsAsync<TimeoutException>(() => request.WaitAsync(TimeSpan.FromMilliseconds(100)));
        }
        finally
        {
            releaseCleanup.Set();
        }

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => request.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Equal(2, await runtime.RunAsync(2).WaitAsync(TimeSpan.FromSeconds(5)));
    }

    [Fact]
    public async Task CancellationInsideChannel_CompletesBeforeBusyModelIsReleasedAndNeverExecutes()
    {
        using var entered = new ManualResetEventSlim(false);
        using var release = new ManualResetEventSlim(false);
        using var cancellation = new CancellationTokenSource();
        var executed = new System.Collections.Concurrent.ConcurrentQueue<int>();
        var factory = new FakeFactory<int, int>((context, _) => new FakeModel<int, int>(context.InstanceIndex, (request, _) =>
        {
            executed.Enqueue(request);
            if (request == 1)
            {
                entered.Set();
                if (!release.Wait(TimeSpan.FromSeconds(5))) throw new TimeoutException("Test execution was not released.");
            }
            return request;
        }));
        await using var runtime = CreateRuntime(factory, modelCount: 1, concurrency: 1, queueCapacity: 1);
        var first = runtime.RunAsync(1);
        Task<int>? second = null;
        try
        {
            Assert.True(entered.Wait(TimeSpan.FromSeconds(5)));
            second = runtime.RunAsync(2);
            await WaitUntilAsync(() => runtime.GetRuntimeInfo().QueuedRequests == 0);
            var third = runtime.RunAsync(3, cancellation.Token);
            await WaitUntilAsync(() => runtime.GetRuntimeInfo().QueuedRequests == 1);
            cancellation.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => third.WaitAsync(TimeSpan.FromSeconds(5)));
            Assert.Equal(new[] { 1 }, executed.ToArray());
        }
        finally
        {
            release.Set();
        }

        Assert.Equal(1, await first.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.NotNull(second);
        Assert.Equal(2, await second.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Equal(new[] { 1, 2 }, executed.ToArray());
    }

    [Fact]
    public async Task CancellationWhileRetryWaitsForRecovery_CompletesWithoutReexecuting()
    {
        using var recoveryEntered = new ManualResetEventSlim(false);
        using var releaseRecovery = new ManualResetEventSlim(false);
        using var cancellation = new CancellationTokenSource();
        var factory = new FakeFactory<int, int>((context, token) =>
        {
            if (context.Generation == 1)
                return new FakeModel<int, int>(0, (_, _) => throw new RecoverableTestException("replace this instance"));
            recoveryEntered.Set();
            if (!releaseRecovery.Wait(TimeSpan.FromSeconds(5), token)) throw new TimeoutException("Test recovery was not released.");
            return new FakeModel<int, int>(0, (request, _) => request);
        });
        await using var runtime = CreateRuntime(factory, modelCount: 1, concurrency: 1, classifier: TestFailureClassifier.Instance);
        var request = runtime.RunAsync(1, cancellation.Token);
        try
        {
            Assert.True(recoveryEntered.Wait(TimeSpan.FromSeconds(5)));
            cancellation.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => request.WaitAsync(TimeSpan.FromSeconds(5)));
        }
        finally
        {
            releaseRecovery.Set();
        }

        Assert.Equal(2, await runtime.RunAsync(2).WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Equal(1, factory.Models.Last().RunCount);
    }

    [Fact]
    public async Task ConcurrentDisposal_AllCallersWaitForExecutionAndDisposeModelExactlyOnce()
    {
        using var entered = new ManualResetEventSlim(false);
        using var release = new ManualResetEventSlim(false);
        var factory = new FakeFactory<int, int>((context, _) => new FakeModel<int, int>(context.InstanceIndex, (request, _) =>
        {
            entered.Set();
            if (!release.Wait(TimeSpan.FromSeconds(5))) throw new TimeoutException("Test execution was not released.");
            return request;
        }));
        await using var runtime = CreateRuntime(factory, modelCount: 1, concurrency: 1);
        var request = runtime.RunAsync(1);
        Task? first = null;
        Task? second = null;
        try
        {
            Assert.True(entered.Wait(TimeSpan.FromSeconds(5)));
            first = runtime.DisposeAsync().AsTask();
            second = runtime.DisposeAsync().AsTask();
            await Assert.ThrowsAsync<TimeoutException>(() => second.WaitAsync(TimeSpan.FromMilliseconds(100)));
            Assert.False(first.IsCompleted);
            Assert.Equal(0, factory.Models[0].DisposeCount);
        }
        finally
        {
            release.Set();
        }

        Assert.NotNull(first);
        Assert.NotNull(second);
        await Task.WhenAll(first, second).WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal(1, await request.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Equal(1, factory.Models[0].DisposeCount);
        await runtime.DisposeAsync();
        Assert.Equal(1, factory.Models[0].DisposeCount);
    }

    [Fact]
    public async Task ThrowingShutdownCallback_DoesNotSkipCleanupAndAllDisposalCallersObserveFailure()
    {
        using var recoveryEntered = new ManualResetEventSlim(false);
        using var callbackEntered = new ManualResetEventSlim(false);
        var callbackError = new InvalidOperationException("consumer shutdown callback failed");
        var factory = new FakeFactory<int, int>((context, token) =>
        {
            if (context.Generation == 1)
                return new FakeModel<int, int>(0, (_, _) => throw new RecoverableTestException("rebuild"));
            using var registration = token.Register(() =>
            {
                callbackEntered.Set();
                throw callbackError;
            });
            recoveryEntered.Set();
            if (!callbackEntered.Wait(TimeSpan.FromSeconds(5))) throw new TimeoutException("Recovery was not canceled.");
            token.ThrowIfCancellationRequested();
            return new FakeModel<int, int>(0, (request, _) => request);
        });
        var runtime = CreateRuntime(factory, modelCount: 1, concurrency: 1, classifier: TestFailureClassifier.Instance);
        var request = runtime.RunAsync(1);
        Assert.True(recoveryEntered.Wait(TimeSpan.FromSeconds(5)));
        var first = runtime.DisposeAsync().AsTask();
        var second = runtime.DisposeAsync().AsTask();
        var firstError = await Assert.ThrowsAsync<AggregateException>(() => first.WaitAsync(TimeSpan.FromSeconds(5)));
        var secondError = await Assert.ThrowsAsync<AggregateException>(() => second.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Same(firstError, secondError);
        Assert.Contains(callbackError, firstError.InnerExceptions);
        await Assert.ThrowsAsync<ObjectDisposedException>(() => request.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.All(runtime.GetRuntimeInfo().Instances, instance => Assert.Equal(ModelInstanceHealth.Disposed, instance.Health));
        Assert.All(factory.Models, model => Assert.Equal(1, model.DisposeCount));
    }

    private sealed class OwnedResponse : IDisposable
    {
        public int Value { get; set; }
        public int DisposeCount { get; private set; }
        public void Dispose() => DisposeCount++;
    }
}
