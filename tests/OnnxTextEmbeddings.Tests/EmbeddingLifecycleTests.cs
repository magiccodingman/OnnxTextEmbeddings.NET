using System.Collections.Concurrent;
using Microsoft.ML.OnnxRuntime;
using OnnxModelRuntime;
using EmbeddingRuntime = OnnxModelRuntime.OnnxModelRuntime<OnnxTextEmbeddings.TokenizedModelInput, float[]>;

namespace OnnxTextEmbeddings.Tests;

public sealed class EmbeddingLifecycleTests
{
    [Fact]
    public async Task HotSwap_ServesNewGenerationWhileOldQueryRetainsItsModelAndIdentity()
    {
        using var fixture = new NativeEmbeddingFixture();
        using var gate = new ExecutionGate();
        var runtimes = new ConcurrentBag<EmbeddingRuntime>();
        await using var owned = fixture.CreateService(runtimeFactory: (snapshot, executor) =>
        {
            var runtime = CreateRuntime(snapshot, snapshot.ModelPath.EndsWith("model_a.onnx", StringComparison.Ordinal)
                ? new GatedExecutor(executor, gate)
                : executor);
            runtimes.Add(runtime);
            return runtime;
        });
        await owned.Service.WaitUntilReadyAsync(TestContext.Current.CancellationToken);
        var originalFingerprint = owned.Service.ModelInfo!.EmbeddingSpaceFingerprint;
        var oldQuery = owned.Service.EmbedQueryAsync("alpha beta", TestContext.Current.CancellationToken);
        try
        {
            await gate.Entered.Task.WaitAsync(TimeSpan.FromSeconds(20), TestContext.Current.CancellationToken);
            owned.Options.Model.ModelFile = "model_b.onnx";
            var update = owned.Service.UpdateModelAsync(TestContext.Current.CancellationToken);
            await WaitUntilAsync(() => owned.Service.ModelInfo!.EmbeddingSpaceFingerprint != originalFingerprint);

            // New work can use the published model while retirement still drains the old request.
            Assert.False(update.IsCompleted);
            var newQuery = await owned.Service.EmbedQueryAsync("gamma delta", TestContext.Current.CancellationToken);
            Assert.Equal([0f, 1f], newQuery.Vector.ToFloat32());
            Assert.NotEqual(originalFingerprint, newQuery.Identity.EmbeddingSpaceFingerprint);

            gate.Release();
            var completedOldQuery = await oldQuery.WaitAsync(TimeSpan.FromSeconds(20), TestContext.Current.CancellationToken);
            Assert.Equal([1f, 0f], completedOldQuery.Vector.ToFloat32());
            Assert.Equal(originalFingerprint, completedOldQuery.Identity.EmbeddingSpaceFingerprint);
            Assert.True(await update.WaitAsync(TimeSpan.FromSeconds(20), TestContext.Current.CancellationToken));
            Assert.Equal(1, runtimes.Count(runtime => runtime.GetRuntimeInfo().HealthyModelInstanceCount == 1));
        }
        finally { gate.Release(); }
    }

    [Fact]
    public async Task HotSwap_KeepsEveryChunkOfAnAdmittedDocumentInOneGeneration()
    {
        using var fixture = new NativeEmbeddingFixture();
        using var gate = new ExecutionGate();
        EmbeddingRuntime? originalRuntime = null;
        await using var owned = fixture.CreateService(runtimeFactory: (snapshot, executor) =>
        {
            var isOriginal = snapshot.ModelPath.EndsWith("model_a.onnx", StringComparison.Ordinal);
            var runtime = CreateRuntime(snapshot, isOriginal
                ? new GatedExecutor(executor, gate)
                : executor);
            if (isOriginal) originalRuntime = runtime;
            return runtime;
        });
        await owned.Service.WaitUntilReadyAsync(TestContext.Current.CancellationToken);
        var originalFingerprint = owned.Service.ModelInfo!.EmbeddingSpaceFingerprint;
        const string document = "alpha beta gamma delta epsilon zeta eta theta iota kappa";
        var oldDocument = owned.Service.EmbedDocumentAsync(document,
            new EmbeddingRequestOptions { MaxTokens = 2 }, TestContext.Current.CancellationToken);
        try
        {
            await gate.Entered.Task.WaitAsync(TimeSpan.FromSeconds(20), TestContext.Current.CancellationToken);
            // With its sole inference slot occupied, the document does not flood the runtime queue
            // with the remaining chunks. Their work is admitted as earlier chunks complete.
            Assert.Equal(0, originalRuntime!.GetRuntimeInfo().QueuedRequests);
            owned.Options.Model.ModelFile = "model_b.onnx";
            var update = owned.Service.UpdateModelAsync(TestContext.Current.CancellationToken);
            await WaitUntilAsync(() => owned.Service.ModelInfo!.EmbeddingSpaceFingerprint != originalFingerprint);
            Assert.False(update.IsCompleted);

            gate.Release();
            var chunks = await oldDocument.WaitAsync(TimeSpan.FromSeconds(20), TestContext.Current.CancellationToken);
            Assert.True(chunks.Count > 1);
            Assert.Equal(document, string.Concat(chunks.Select(chunk => chunk.Text)));
            Assert.Equal(Enumerable.Range(0, chunks.Count), chunks.Select(chunk => chunk.Chunk.Index));
            Assert.All(chunks, chunk =>
            {
                Assert.Equal([1f, 0f], chunk.Vector.ToFloat32());
                Assert.Equal(originalFingerprint, chunk.Identity.EmbeddingSpaceFingerprint);
            });
            Assert.True(await update.WaitAsync(TimeSpan.FromSeconds(20), TestContext.Current.CancellationToken));
        }
        finally { gate.Release(); }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ConcurrentDisposal_JoinsAnExecutingAdapterBeforeCompleting(bool completesDespiteCancellation)
    {
        using var fixture = new NativeEmbeddingFixture();
        using var gate = new ExecutionGate();
        EmbeddingRuntime? capturedRuntime = null;
        await using var owned = fixture.CreateService(runtimeFactory: (snapshot, executor) =>
            capturedRuntime = CreateRuntime(snapshot, new GatedExecutor(executor, gate, completesDespiteCancellation)));
        await owned.Service.WaitUntilReadyAsync(TestContext.Current.CancellationToken);
        var originalFingerprint = owned.Service.ModelInfo!.EmbeddingSpaceFingerprint;
        var query = owned.Service.EmbedQueryAsync("alpha beta", TestContext.Current.CancellationToken);
        try
        {
            await gate.Entered.Task.WaitAsync(TimeSpan.FromSeconds(20), TestContext.Current.CancellationToken);
            var disposal = owned.Service.DisposeAsync().AsTask();
            var concurrentDisposal = owned.Service.DisposeAsync().AsTask();

            Assert.Same(disposal, concurrentDisposal);
            Assert.Equal(EmbeddingServiceState.Disposed, owned.Service.Status.State);
            // CancelAsync publishes service disposal before its callbacks reach the linked operation
            // token. Wait for that token itself so this proves ownership *after cancellation*, without
            // relying on whether a fast native inference beats asynchronous callback propagation.
            await gate.CancellationObserved.Task.WaitAsync(TimeSpan.FromSeconds(20), TestContext.Current.CancellationToken);
            Assert.False(gate.Exited.Task.IsCompleted);
            Assert.False(disposal.IsCompleted);
            Assert.False(query.IsCompleted);
            Assert.Equal(1, capturedRuntime!.GetRuntimeInfo().ActiveRequests);
            await Assert.ThrowsAsync<ObjectDisposedException>(() =>
                owned.Service.EmbedQueryAsync("gamma", TestContext.Current.CancellationToken));

            gate.Release();
            if (completesDespiteCancellation)
            {
                // The generic runtime transfers a successful adapter response to its caller even
                // after cancellation. It must still retain the generation until Execute returns.
                var completed = await query.WaitAsync(TimeSpan.FromSeconds(20), TestContext.Current.CancellationToken);
                Assert.Equal([1f, 0f], completed.Vector.ToFloat32());
                Assert.Equal(originalFingerprint, completed.Identity.EmbeddingSpaceFingerprint);
            }
            else
                await Assert.ThrowsAnyAsync<OperationCanceledException>(() => query);
            Assert.True(gate.Exited.Task.IsCompleted);
            await disposal.WaitAsync(TimeSpan.FromSeconds(20), TestContext.Current.CancellationToken);
            Assert.Null(owned.Service.ModelInfo);
            Assert.Equal(0, capturedRuntime.GetRuntimeInfo().HealthyModelInstanceCount);
            Assert.Equal(EmbeddingServiceState.Disposed, owned.Service.Status.State);
        }
        finally { gate.Release(); }
    }

    [Fact]
    public async Task DisposalDuringRuntimeConstruction_PreventsPublicationAndReleasesLateCandidate()
    {
        using var fixture = new NativeEmbeddingFixture();
        using var gate = new ExecutionGate();
        EmbeddingRuntime? capturedRuntime = null;
        await using var owned = fixture.CreateService(runtimeFactory: (snapshot, executor) =>
        {
            gate.EnterAndWait();
            return capturedRuntime = CreateRuntime(snapshot, executor);
        });
        var initialization = Task.Run(() => owned.Service.WaitUntilReadyAsync(TestContext.Current.CancellationToken),
            TestContext.Current.CancellationToken);
        try
        {
            await gate.Entered.Task.WaitAsync(TimeSpan.FromSeconds(20), TestContext.Current.CancellationToken);
            var disposal = owned.Service.DisposeAsync().AsTask();
            Assert.Same(disposal, owned.Service.DisposeAsync().AsTask());
            Assert.False(disposal.IsCompleted);
            Assert.Equal(EmbeddingServiceState.Disposed, owned.Service.Status.State);

            gate.Release();
            var failure = await Record.ExceptionAsync(() => initialization);
            if (failure is OperationCanceledException canceled)
                Assert.True(canceled.CancellationToken.IsCancellationRequested);
            else
            {
                // If linked-token callbacks lose the race to validation, the service's disposed
                // publication guard rejects the candidate instead. Accept only that specific guard,
                // not an unrelated disposed tokenizer/runtime. Both paths must retire the candidate.
                var disposed = Assert.IsType<ObjectDisposedException>(failure);
                Assert.Equal(typeof(TextEmbeddingService).FullName, disposed.ObjectName);
            }
            await disposal.WaitAsync(TimeSpan.FromSeconds(20), TestContext.Current.CancellationToken);
            Assert.NotNull(capturedRuntime);
            Assert.Equal(0, capturedRuntime.GetRuntimeInfo().HealthyModelInstanceCount);
            Assert.Null(owned.Service.ModelInfo);
            Assert.Equal(EmbeddingServiceState.Disposed, owned.Service.Status.State);
        }
        finally { gate.Release(); }
    }

    [Fact]
    public async Task FailedCandidateValidation_PreservesTheServingGeneration()
    {
        using var fixture = new NativeEmbeddingFixture();
        await using var owned = fixture.CreateService();
        var initial = await owned.Service.EmbedQueryAsync("alpha beta", TestContext.Current.CancellationToken);
        await File.WriteAllTextAsync(fixture.TokenizerPath, "not a tokenizer", TestContext.Current.CancellationToken);

        await Assert.ThrowsAsync<TokenizerCompatibilityException>(() =>
            owned.Service.UpdateModelAsync(TestContext.Current.CancellationToken));
        var next = await owned.Service.EmbedQueryAsync("gamma delta", TestContext.Current.CancellationToken);
        Assert.Equal(EmbeddingServiceState.Ready, owned.Service.Status.State);
        Assert.Equal(initial.Identity, next.Identity);
        Assert.Equal([1f, 0f], next.Vector.ToFloat32());
    }

    private static EmbeddingRuntime CreateRuntime(ModelSnapshot snapshot, IOnnxModelExecutor<TokenizedModelInput, float[]> executor) =>
        new(snapshot.ModelPath, executor, new OnnxModelRuntimeOptions
        {
            ModelInstanceCount = 1,
            ThreadsPerModel = 1,
            ConcurrentRequestsPerModel = 1
        });

    private static async Task WaitUntilAsync(Func<bool> condition)
    {
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(TestContext.Current.CancellationToken);
        timeout.CancelAfter(TimeSpan.FromSeconds(20));
        while (!condition())
            await Task.Delay(10, timeout.Token);
    }

    private sealed class GatedExecutor(
        EmbeddingOnnxExecutor inner,
        ExecutionGate gate,
        bool completesDespiteCancellation = false) : IOnnxModelExecutor<TokenizedModelInput, float[]>
    {
        public float[] Execute(InferenceSession session, TokenizedModelInput input, CancellationToken cancellationToken = default)
        {
            // Initialization uses the known single-token validation input. All user work uses the real
            // native session after a deterministic gate; deliberately do not abandon a borrowed input.
            if (input.InputIds.Length == 1 && input.InputIds[0] == 11)
                return inner.Execute(session, input, cancellationToken);

            using var cancellationRegistration = cancellationToken.Register(gate.ObserveCancellation);
            try
            {
                gate.EnterAndWait();
                return inner.Execute(session, input,
                    completesDespiteCancellation ? CancellationToken.None : cancellationToken);
            }
            finally { gate.Exit(); }
        }
    }

    private sealed class ExecutionGate : IDisposable
    {
        private readonly ManualResetEventSlim release = new();
        public TaskCompletionSource Entered { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public TaskCompletionSource CancellationObserved { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public TaskCompletionSource Exited { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public void EnterAndWait()
        {
            Entered.TrySetResult();
            if (!release.Wait(TimeSpan.FromSeconds(30)))
                throw new TimeoutException("The test did not release the controlled native execution gate.");
        }
        public void ObserveCancellation() => CancellationObserved.TrySetResult();
        public void Exit() => Exited.TrySetResult();
        public void Release() => release.Set();
        public void Dispose() => release.Dispose();
    }
}
