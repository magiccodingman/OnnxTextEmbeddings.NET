using ModelArtifacts;
using EmbeddingRuntime = OnnxModelRuntime.OnnxModelRuntime<OnnxTextEmbeddings.TokenizedModelInput, float[]>;

namespace OnnxTextEmbeddings;

/// <summary>
/// One immutable model generation. An operation leases the complete tokenizer/model/identity tuple;
/// retiring the generation prevents new leases and drains existing operations before releasing files.
/// </summary>
internal sealed class EmbeddingModelGeneration(
    ModelSnapshot snapshot,
    HuggingFaceEmbeddingTokenizer tokenizer,
    StructuredTextChunker chunker,
    EmbeddingRuntime runtime,
    EmbeddingOnnxExecutor executor,
    ArtifactSnapshotLease artifactLease)
{
    private readonly object _gate = new();
    private readonly TaskCompletionSource _drained = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private int _operations;
    private Task? _retirement;

    public ModelSnapshot Snapshot { get; } = snapshot;
    public HuggingFaceEmbeddingTokenizer Tokenizer { get; } = tokenizer;
    public StructuredTextChunker Chunker { get; } = chunker;
    public EmbeddingRuntime Runtime { get; } = runtime;
    public EmbeddingOnnxExecutor Executor { get; } = executor;

    public Lease Acquire()
    {
        lock (_gate)
        {
            if (_retirement is not null)
                throw new ObjectDisposedException(nameof(EmbeddingModelGeneration));
            _operations++;
            return new Lease(this);
        }
    }

    public Task RetireAsync()
    {
        TaskCompletionSource completion;
        lock (_gate)
        {
            if (_retirement is not null)
                return _retirement;
            completion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            _retirement = completion.Task;
            if (_operations == 0)
                _drained.TrySetResult();
        }

        _ = CompleteRetirementAsync(completion);
        return completion.Task;
    }

    private async Task CompleteRetirementAsync(TaskCompletionSource completion)
    {
        try
        {
            await _drained.Task.ConfigureAwait(false);
            try
            {
                // Runtime disposal also joins native calls whose cancellation is still unwinding.
                await Runtime.DisposeAsync().ConfigureAwait(false);
            }
            finally
            {
                try { Tokenizer.Dispose(); }
                finally { artifactLease.Dispose(); }
            }
            completion.TrySetResult();
        }
        catch (Exception ex)
        {
            completion.TrySetException(ex);
        }
    }

    private void Release()
    {
        lock (_gate)
        {
            _operations--;
            if (_operations == 0 && _retirement is not null)
                _drained.TrySetResult();
        }
    }

    internal sealed class Lease(EmbeddingModelGeneration generation) : IDisposable
    {
        private EmbeddingModelGeneration? _owner = generation;
        public EmbeddingModelGeneration Generation { get; } = generation;

        public void Dispose() => Interlocked.Exchange(ref _owner, null)?.Release();
    }
}
