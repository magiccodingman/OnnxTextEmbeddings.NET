using Microsoft.Extensions.Logging;
using Microsoft.ML.OnnxRuntime;
using OnnxModelRuntime;
using EmbeddingRuntime = OnnxModelRuntime.OnnxModelRuntime<OnnxTextEmbeddings.TokenizedModelInput, float[]>;

namespace OnnxTextEmbeddings;

public enum EmbeddingServiceState
{
    Uninitialized = 0,
    ResolvingModel = 1,
    Downloading = 2,
    Validating = 3,
    Loading = 4,
    Ready = 5,
    Faulted = 6,
    Disposed = 7
}

public sealed record ModelRuntimeInfo(
    string ModelId,
    string SourceRevision,
    string EmbeddingSpaceFingerprint,
    int? ModelMaxTokens,
    int? Dimensions,
    int WorkerCount)
{
    /// <summary>The semantic identity contract used for newly generated vectors.</summary>
    public int EmbeddingSpaceIdentityVersion { get; init; }
    /// <summary>
    /// Historical directory digest for migration inventory only. Matching this value does not prove
    /// old vectors used the selected graph or tokenizer and never authorizes relabeling them as v2.
    /// </summary>
    public string? LegacyEmbeddingSpaceFingerprint { get; init; }
    public int ModelInstanceCount => WorkerCount;
    public int ThreadsPerModel { get; init; }
    public int ConcurrentRequestsPerModel { get; init; }
    public int TotalConcurrentRequests => ModelInstanceCount * ConcurrentRequestsPerModel;
    public int HealthyModelInstanceCount { get; init; }
    public int RecoveringModelInstanceCount { get; init; }
    public int ActiveRequests { get; init; }
    public IReadOnlyList<ModelInstanceRuntimeInfo> Instances { get; init; } = Array.Empty<ModelInstanceRuntimeInfo>();
}

public sealed record EmbeddingServiceStatus(
    EmbeddingServiceState State,
    string? Message = null,
    Exception? LastError = null);

public interface ITextEmbeddingService : IAsyncDisposable
{
    EmbeddingServiceStatus Status { get; }
    ModelRuntimeInfo? ModelInfo { get; }
    Task WaitUntilReadyAsync(CancellationToken cancellationToken = default);
    Task<bool> UpdateModelAsync(CancellationToken cancellationToken = default);
    Task<int> CountTokensAsync(string text, CancellationToken cancellationToken = default);
    Task<QueryTokenCount> CountQueryTokensAsync(string query, CancellationToken cancellationToken = default);
    Task<IReadOnlyList<TextEmbedding>> EmbedAsync(string text, CancellationToken cancellationToken = default);
    Task<IReadOnlyList<TextEmbedding>> EmbedDocumentAsync(string text, CancellationToken cancellationToken = default);
    Task<QueryEmbedding> EmbedQueryAsync(string query, CancellationToken cancellationToken = default);

    async Task<QueryTokenCount> CountQueryTokensAsync(
        string query,
        QueryEmbeddingRequestOptions requestOptions,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(requestOptions);
        var count = await CountQueryTokensAsync(query, cancellationToken).ConfigureAwait(false);
        if (requestOptions.MaxTokens is null)
            return count;
        if (requestOptions.MaxTokens <= 0)
            throw new ArgumentOutOfRangeException(nameof(requestOptions), "MaxTokens must be greater than zero.");
        return count with { QueryMaxTokens = requestOptions.MaxTokens.Value };
    }

    async Task<IReadOnlyList<TextEmbedding>> EmbedAsync(
        string text,
        EmbeddingVectorFormat format,
        CancellationToken cancellationToken = default)
    {
        var embeddings = await EmbedAsync(text, cancellationToken).ConfigureAwait(false);
        return embeddings.Select(item => item with { Vector = item.Vector.ConvertTo(format) }).ToArray();
    }

    async Task<IReadOnlyList<TextEmbedding>> EmbedDocumentAsync(
        string text,
        EmbeddingVectorFormat format,
        CancellationToken cancellationToken = default)
    {
        var embeddings = await EmbedDocumentAsync(text, cancellationToken).ConfigureAwait(false);
        return embeddings.Select(item => item with { Vector = item.Vector.ConvertTo(format) }).ToArray();
    }

    async Task<QueryEmbedding> EmbedQueryAsync(
        string query,
        EmbeddingVectorFormat format,
        CancellationToken cancellationToken = default)
    {
        var embedding = await EmbedQueryAsync(query, cancellationToken).ConfigureAwait(false);
        return embedding with { Vector = embedding.Vector.ConvertTo(format) };
    }

    async Task<IReadOnlyList<TextEmbedding>> EmbedAsync(
        string text,
        EmbeddingRequestOptions requestOptions,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(requestOptions);
        if (requestOptions.MaxTokens is not null)
            throw new NotSupportedException("This ITextEmbeddingService implementation does not support per-call document token limits.");
        return requestOptions.VectorFormat is { } format
            ? await EmbedAsync(text, format, cancellationToken).ConfigureAwait(false)
            : await EmbedAsync(text, cancellationToken).ConfigureAwait(false);
    }

    async Task<IReadOnlyList<TextEmbedding>> EmbedDocumentAsync(
        string text,
        EmbeddingRequestOptions requestOptions,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(requestOptions);
        if (requestOptions.MaxTokens is not null)
            throw new NotSupportedException("This ITextEmbeddingService implementation does not support per-call document token limits.");
        return requestOptions.VectorFormat is { } format
            ? await EmbedDocumentAsync(text, format, cancellationToken).ConfigureAwait(false)
            : await EmbedDocumentAsync(text, cancellationToken).ConfigureAwait(false);
    }

    async Task<QueryEmbedding> EmbedQueryAsync(
        string query,
        QueryEmbeddingRequestOptions requestOptions,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(requestOptions);
        if (requestOptions.MaxTokens is not null)
            throw new NotSupportedException("This ITextEmbeddingService implementation does not support per-call query token limits.");
        return requestOptions.VectorFormat is { } format
            ? await EmbedQueryAsync(query, format, cancellationToken).ConfigureAwait(false)
            : await EmbedQueryAsync(query, cancellationToken).ConfigureAwait(false);
    }
}

internal sealed class TextEmbeddingService : ITextEmbeddingService
{
    private readonly OnnxTextEmbeddingsOptions options;
    private readonly EmbeddingArtifactManager modelArtifacts;
    private readonly ILogger<TextEmbeddingService> logger;
    private readonly Func<ModelSnapshot, EmbeddingOnnxExecutor, EmbeddingRuntime> createRuntime;
    private readonly Func<ModelCandidate, CancellationToken, Task> promoteCandidate;
    private readonly SemaphoreSlim _initializationLock = new(1, 1);
    private readonly object _lifecycleGate = new();
    private readonly CancellationTokenSource _lifetime = new();
    private volatile EmbeddingServiceStatus _status = new(EmbeddingServiceState.Uninitialized);
    private EmbeddingModelGeneration? _generation;
    private bool _disposeStarted;
    private Task? _disposal;

    public TextEmbeddingService(
        OnnxTextEmbeddingsOptions options,
        EmbeddingArtifactManager modelArtifacts,
        ILogger<TextEmbeddingService> logger)
        : this(options, modelArtifacts, logger, null)
    {
    }

    internal TextEmbeddingService(
        OnnxTextEmbeddingsOptions options,
        EmbeddingArtifactManager modelArtifacts,
        ILogger<TextEmbeddingService> logger,
        Func<ModelSnapshot, EmbeddingOnnxExecutor, EmbeddingRuntime>? createRuntime,
        Func<ModelCandidate, CancellationToken, Task>? promoteCandidate = null)
    {
        this.options = options;
        this.modelArtifacts = modelArtifacts;
        this.logger = logger;
        this.promoteCandidate = promoteCandidate ?? modelArtifacts.PromoteAsync;
        this.createRuntime = createRuntime ?? ((snapshot, executor) =>
            new EmbeddingRuntime(snapshot.ModelPath, executor, options.Inference.ToRuntimeOptions()));
    }

    public EmbeddingServiceStatus Status => _status;

    public ModelRuntimeInfo? ModelInfo
    {
        get
        {
            EmbeddingModelGeneration? generation;
            lock (_lifecycleGate)
                generation = _generation;
            if (generation is null)
                return null;

            var snapshot = generation.Snapshot;
            var runtimeInfo = generation.Runtime.GetRuntimeInfo();
            return new ModelRuntimeInfo(
                snapshot.ModelId,
                snapshot.SourceRevision,
                snapshot.EmbeddingSpaceFingerprint,
                snapshot.ModelMaxTokens,
                generation.Executor.EmbeddingDimensions,
                runtimeInfo.ModelInstanceCount)
            {
                EmbeddingSpaceIdentityVersion = EmbeddingSpaceIdentity.Version,
                LegacyEmbeddingSpaceFingerprint = snapshot.LegacyEmbeddingSpaceFingerprint,
                ThreadsPerModel = runtimeInfo.ThreadsPerModel,
                ConcurrentRequestsPerModel = runtimeInfo.ConcurrentRequestsPerModel,
                HealthyModelInstanceCount = runtimeInfo.HealthyModelInstanceCount,
                RecoveringModelInstanceCount = runtimeInfo.RecoveringModelInstanceCount,
                ActiveRequests = runtimeInfo.ActiveRequests,
                Instances = runtimeInfo.Instances.Select(MapInstance).ToArray()
            };
        }
    }

    public Task WaitUntilReadyAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        lock (_lifecycleGate)
        {
            ThrowIfDisposed();
            // A validated current generation remains available while an update is being prepared.
            if (_generation is not null)
                return Task.CompletedTask;
        }
        return InitializeAsync(forceRemoteCheck: false, cancellationToken);
    }

    public async Task<bool> UpdateModelAsync(CancellationToken cancellationToken = default)
    {
        await WaitUntilReadyAsync(cancellationToken).ConfigureAwait(false);
        return await InitializeAsync(forceRemoteCheck: true, cancellationToken).ConfigureAwait(false);
    }

    private async Task<bool> InitializeAsync(bool forceRemoteCheck, CancellationToken cancellationToken)
    {
        using var initialization = CreateLifetimeCancellation(cancellationToken);
        var token = initialization.Token;
        await _initializationLock.WaitAsync(token).ConfigureAwait(false);
        ModelCandidate? candidate = null;
        HuggingFaceEmbeddingTokenizer? candidateTokenizer = null;
        EmbeddingRuntime? candidateRuntime = null;
        ModelArtifacts.ArtifactSnapshotLease? candidateLease = null;
        EmbeddingModelGeneration? candidateGeneration = null;
        try
        {
            EmbeddingModelGeneration? previous;
            lock (_lifecycleGate)
            {
                ThrowIfDisposed();
                previous = _generation;
                if (!forceRemoteCheck && previous is not null)
                    return false;
            }

            SetStatus(new EmbeddingServiceStatus(EmbeddingServiceState.ResolvingModel));
            candidate = await modelArtifacts.ResolveCandidateAsync(token, forceRemoteCheck).ConfigureAwait(false);
            if (candidate.IsOfflineFallback)
                logger.LogWarning("Unable to resolve the configured remote model. Continuing with the known-good cached artifact snapshot.");

            if (previous is not null && !candidate.RequiresPromotion &&
                previous.Snapshot.EmbeddingSpaceFingerprint.Equals(candidate.Snapshot.EmbeddingSpaceFingerprint, StringComparison.Ordinal) &&
                previous.Snapshot.SourceRevision.Equals(candidate.Snapshot.SourceRevision, StringComparison.Ordinal))
            {
                SetStatus(new EmbeddingServiceStatus(EmbeddingServiceState.Ready));
                return false;
            }

            ValidateTokenLimits(candidate.Snapshot);
            token.ThrowIfCancellationRequested();
            // Acquire the exact candidate's independent read lease before promotion releases its candidate lease.
            candidateLease = await modelArtifacts.AcquireSnapshotLeaseAsync(candidate, token).ConfigureAwait(false);
            SetStatus(new EmbeddingServiceStatus(EmbeddingServiceState.Loading));
            candidateTokenizer = new HuggingFaceEmbeddingTokenizer(candidate.Snapshot.TokenizerPath);
            var executor = new EmbeddingOnnxExecutor();
            candidateRuntime = createRuntime(candidate.Snapshot, executor);
            candidateGeneration = new EmbeddingModelGeneration(
                candidate.Snapshot,
                candidateTokenizer,
                new StructuredTextChunker(candidateTokenizer, options),
                candidateRuntime,
                executor,
                candidateLease);
            candidateTokenizer = null;
            candidateRuntime = null;
            candidateLease = null;

            SetStatus(new EmbeddingServiceStatus(EmbeddingServiceState.Validating));
            var validationInput = candidateGeneration.Tokenizer.EncodeModelInput("validation");
            _ = await RunInferenceAsync(candidateGeneration.Runtime, validationInput, token).ConfigureAwait(false);
            token.ThrowIfCancellationRequested();
            var commitsArtifactPointer = candidate.RequiresPromotion;
            await promoteCandidate(candidate, token).ConfigureAwait(false);

            EmbeddingModelGeneration activated;
            lock (_lifecycleGate)
            {
                ThrowIfDisposed();
                // A successful remote promotion has already committed the cache pointer.
                // Publish the matching serving generation even if the caller canceled after that point.
                if (!commitsArtifactPointer)
                    token.ThrowIfCancellationRequested();
                previous = _generation;
                activated = candidateGeneration;
                _generation = activated;
                candidateGeneration = null;
                _status = new EmbeddingServiceStatus(EmbeddingServiceState.Ready);
            }

            if (previous is not null)
            {
                try { await previous.RetireAsync().ConfigureAwait(false); }
                catch (Exception ex) { logger.LogWarning(ex, "Unable to cleanly retire the previous embedding generation after a model swap."); }
            }

            try { await modelArtifacts.CleanupAsync(token).ConfigureAwait(false); }
            catch (Exception ex)
            {
                logger.LogWarning(ex, "The new model is active, but an older cached artifact snapshot could not be deleted. It will be retried on a future cleanup.");
            }

            logger.LogInformation(
                "ONNX text embedding service is ready with model {ModelId} ({Revision}), {ModelInstances} model instance(s), {ThreadsPerModel} threads/model, and {ConcurrentRequestsPerModel} concurrent requests/model.",
                activated.Snapshot.ModelId,
                activated.Snapshot.SourceRevision,
                activated.Runtime.ModelInstanceCount,
                activated.Runtime.ThreadsPerModel,
                activated.Runtime.ConcurrentRequestsPerModel);
            return true;
        }
        catch (Exception ex)
        {
            if (candidateGeneration is not null)
            {
                try { await candidateGeneration.RetireAsync().ConfigureAwait(false); }
                catch (Exception cleanupError) { logger.LogDebug(cleanupError, "Unable to dispose a failed embedding generation."); }
            }
            if (candidateRuntime is not null)
            {
                try { await candidateRuntime.DisposeAsync().ConfigureAwait(false); }
                catch (Exception cleanupError) { logger.LogDebug(cleanupError, "Unable to dispose a failed candidate ONNX runtime."); }
            }
            try { candidateTokenizer?.Dispose(); }
            catch (Exception cleanupError) { logger.LogDebug(cleanupError, "Unable to dispose a failed candidate tokenizer."); }
            try { candidateLease?.Dispose(); }
            catch (Exception cleanupError) { logger.LogDebug(cleanupError, "Unable to release a failed candidate artifact lease."); }

            if (candidate is { RequiresPromotion: true })
            {
                try { await modelArtifacts.DiscardAsync(candidate, CancellationToken.None).ConfigureAwait(false); }
                catch (Exception cleanupError) { logger.LogWarning(cleanupError, "Unable to remove a failed model candidate artifact snapshot."); }
            }

            lock (_lifecycleGate)
            {
                if (!_disposeStarted)
                {
                    _status = _generation is not null
                        ? new EmbeddingServiceStatus(EmbeddingServiceState.Ready, $"Model update failed; continuing to use the existing runtime. {ex.Message}", ex)
                        : new EmbeddingServiceStatus(EmbeddingServiceState.Faulted, ex.Message, ex);
                }
            }
            throw;
        }
        finally
        {
            try { candidate?.Dispose(); }
            finally { _initializationLock.Release(); }
        }
    }

    public async Task<int> CountTokensAsync(string text, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(text);
        using var operation = await AcquireOperationAsync(cancellationToken).ConfigureAwait(false);
        operation.Token.ThrowIfCancellationRequested();
        var count = operation.Generation.Tokenizer.CountSourceTokens(text);
        operation.Token.ThrowIfCancellationRequested();
        return count;
    }

    public Task<QueryTokenCount> CountQueryTokensAsync(string query, CancellationToken cancellationToken = default) =>
        CountQueryTokensAsync(query, new QueryEmbeddingRequestOptions(), cancellationToken);

    public async Task<QueryTokenCount> CountQueryTokensAsync(
        string query,
        QueryEmbeddingRequestOptions requestOptions,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(query);
        ArgumentNullException.ThrowIfNull(requestOptions);
        using var operation = await AcquireOperationAsync(cancellationToken).ConfigureAwait(false);
        var count = CreateQueryTokenCount(operation.Generation, query, ResolveQueryMaxTokens(requestOptions), out _);
        operation.Token.ThrowIfCancellationRequested();
        return count;
    }

    public Task<IReadOnlyList<TextEmbedding>> EmbedDocumentAsync(string text, CancellationToken cancellationToken = default) =>
        EmbedAsync(text, new EmbeddingRequestOptions(), cancellationToken);

    public Task<IReadOnlyList<TextEmbedding>> EmbedDocumentAsync(string text, EmbeddingVectorFormat format, CancellationToken cancellationToken = default) =>
        EmbedAsync(text, new EmbeddingRequestOptions { VectorFormat = format }, cancellationToken);

    public Task<IReadOnlyList<TextEmbedding>> EmbedDocumentAsync(string text, EmbeddingRequestOptions requestOptions, CancellationToken cancellationToken = default) =>
        EmbedAsync(text, requestOptions, cancellationToken);

    public Task<IReadOnlyList<TextEmbedding>> EmbedAsync(string text, CancellationToken cancellationToken = default) =>
        EmbedAsync(text, new EmbeddingRequestOptions(), cancellationToken);

    public Task<IReadOnlyList<TextEmbedding>> EmbedAsync(string text, EmbeddingVectorFormat format, CancellationToken cancellationToken = default) =>
        EmbedAsync(text, new EmbeddingRequestOptions { VectorFormat = format }, cancellationToken);

    public async Task<IReadOnlyList<TextEmbedding>> EmbedAsync(
        string text,
        EmbeddingRequestOptions requestOptions,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(text);
        ArgumentNullException.ThrowIfNull(requestOptions);
        using var operation = await AcquireOperationAsync(cancellationToken).ConfigureAwait(false);
        if (text.Length == 0) return Array.Empty<TextEmbedding>();

        var generation = operation.Generation;
        var maxTokens = ResolveDocumentMaxTokens(generation.Snapshot, requestOptions);
        var format = requestOptions.VectorFormat ?? options.Vectors.DocumentFormat;
        var chunks = generation.Chunker.Chunk(text, maxTokens, operation.Token);
        var identity = CreateIdentity(generation.Snapshot);
        var result = new TextEmbedding[chunks.Count];

        // A bounded runtime channel does not bound tasks waiting to write to that channel.
        // Keep at most one document worker per inference slot, rather than one task per chunk.
        await Parallel.ForEachAsync(
            Enumerable.Range(0, chunks.Count),
            new ParallelOptions
            {
                MaxDegreeOfParallelism = generation.Runtime.TotalConcurrentRequests,
                CancellationToken = operation.Token
            },
            async (index, token) =>
            {
                var chunk = chunks[index];
                var values = await RunInferenceAsync(generation.Runtime, chunk.ModelInput, token).ConfigureAwait(false);
                result[index] = new TextEmbedding
                {
                    Vector = EmbeddingVector.FromFloat32(values, format),
                    Identity = identity,
                    Source = new EmbeddingSource
                    {
                        DocumentTokenCount = chunk.DocumentTokenCount,
                        CharacterRange = chunk.CharacterRange,
                        TokenRange = chunk.TokenRange,
                        TokenCount = chunk.SourceTokenCount,
                        TokenCapacity = chunk.SourceTokenCapacity
                    },
                    Chunk = new EmbeddingChunkInfo
                    {
                        Index = index,
                        Count = chunks.Count,
                        BoundaryKind = chunk.BoundaryKind,
                        HeadingPath = chunk.HeadingPath,
                        ContextTokenCount = chunk.ContextTokenCount,
                        ModelPrefixTokenCount = 0,
                        SpecialTokenCount = chunk.SpecialTokenCount,
                        InputTokenCount = chunk.ModelInput.TokenCount
                    },
                    Text = options.Chunking.IncludeChunkText ? chunk.SourceText : null,
                    Context = chunk.Context
                };
            }).ConfigureAwait(false);
        return result;
    }

    public Task<QueryEmbedding> EmbedQueryAsync(string query, CancellationToken cancellationToken = default) =>
        EmbedQueryAsync(query, new QueryEmbeddingRequestOptions(), cancellationToken);

    public Task<QueryEmbedding> EmbedQueryAsync(string query, EmbeddingVectorFormat format, CancellationToken cancellationToken = default) =>
        EmbedQueryAsync(query, new QueryEmbeddingRequestOptions { VectorFormat = format }, cancellationToken);

    public async Task<QueryEmbedding> EmbedQueryAsync(
        string query,
        QueryEmbeddingRequestOptions requestOptions,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(query);
        ArgumentNullException.ThrowIfNull(requestOptions);
        using var operation = await AcquireOperationAsync(cancellationToken).ConfigureAwait(false);
        var generation = operation.Generation;
        var count = CreateQueryTokenCount(generation, query, ResolveQueryMaxTokens(requestOptions), out var input);
        if (!count.Fits)
            throw new QueryTokenLimitExceededException(count.SourceTokenCount, count.InputTokenCount, count.QueryMaxTokens, count.ModelMaxTokens);

        var values = await RunInferenceAsync(generation.Runtime, input, operation.Token).ConfigureAwait(false);
        return new QueryEmbedding
        {
            Vector = EmbeddingVector.FromFloat32(values, requestOptions.VectorFormat ?? options.Vectors.QueryFormat),
            Identity = CreateIdentity(generation.Snapshot),
            SourceTokenCount = count.SourceTokenCount,
            InputTokenCount = count.InputTokenCount
        };
    }

    private async Task<Operation> AcquireOperationAsync(CancellationToken cancellationToken)
    {
        var lifetime = CreateLifetimeCancellation(cancellationToken);
        try
        {
            await WaitUntilReadyAsync(lifetime.Token).ConfigureAwait(false);
            lock (_lifecycleGate)
            {
                ThrowIfDisposed();
                lifetime.Token.ThrowIfCancellationRequested();
                return new Operation(_generation!.Acquire(), lifetime);
            }
        }
        catch
        {
            lifetime.Dispose();
            throw;
        }
    }

    private CancellationTokenSource CreateLifetimeCancellation(CancellationToken caller)
    {
        lock (_lifecycleGate)
        {
            ThrowIfDisposed();
            return CancellationTokenSource.CreateLinkedTokenSource(caller, _lifetime.Token);
        }
    }

    private static async Task<float[]> RunInferenceAsync(EmbeddingRuntime runtime, TokenizedModelInput input, CancellationToken cancellationToken)
    {
        try { return await runtime.RunAsync(input, cancellationToken).ConfigureAwait(false); }
        catch (OnnxModelExecutionException ex) { throw new InferenceException(ex.Message, ex); }
        catch (OnnxRuntimeException ex) { throw new InferenceException("ONNX embedding inference failed.", ex); }
    }

    private int ResolveDocumentMaxTokens(ModelSnapshot snapshot, EmbeddingRequestOptions requestOptions)
    {
        var maxTokens = requestOptions.MaxTokens ?? options.DocumentChunkMaxTokens;
        if (maxTokens <= 0)
            throw new ArgumentOutOfRangeException(nameof(requestOptions), "MaxTokens must be greater than zero.");
        if (snapshot.ModelMaxTokens is { } hardLimit && maxTokens > hardLimit)
            throw new ArgumentOutOfRangeException(nameof(requestOptions), $"MaxTokens ({maxTokens}) exceeds the model maximum ({hardLimit}).");
        return maxTokens;
    }

    private int ResolveQueryMaxTokens(QueryEmbeddingRequestOptions requestOptions)
    {
        var maxTokens = requestOptions.MaxTokens ?? options.QueryMaxTokens;
        if (maxTokens <= 0)
            throw new ArgumentOutOfRangeException(nameof(requestOptions), "MaxTokens must be greater than zero.");
        return maxTokens;
    }

    private static QueryTokenCount CreateQueryTokenCount(EmbeddingModelGeneration generation, string query, int queryMaxTokens, out TokenizedModelInput input)
    {
        var sourceTokens = generation.Tokenizer.CountSourceTokens(query);
        input = generation.Tokenizer.EncodeModelInput(query);
        return new QueryTokenCount(sourceTokens, input.TokenCount, queryMaxTokens, generation.Snapshot.ModelMaxTokens);
    }

    private static EmbeddingIdentity CreateIdentity(ModelSnapshot snapshot) => new()
    {
        ModelId = snapshot.ModelId,
        SourceRevision = snapshot.SourceRevision,
        EmbeddingSpaceFingerprint = snapshot.EmbeddingSpaceFingerprint,
        EmbeddingSpaceIdentityVersion = EmbeddingSpaceIdentity.Version,
        IsNormalized = true
    };

    private void ValidateTokenLimits(ModelSnapshot snapshot)
    {
        if (snapshot.ModelMaxTokens is not { } max) return;
        if (options.DocumentChunkMaxTokens > max)
            throw new ModelValidationException($"DocumentChunkMaxTokens ({options.DocumentChunkMaxTokens}) exceeds model maximum ({max}).");
        if (options.QueryMaxTokens > max)
            throw new ModelValidationException($"QueryMaxTokens ({options.QueryMaxTokens}) exceeds model maximum ({max}).");
    }

    private static ModelInstanceRuntimeInfo MapInstance(global::OnnxModelRuntime.ModelInstanceRuntimeInfo instance) => new(
        instance.Index,
        (ModelInstanceHealth)(int)instance.Health,
        instance.ActiveRequests,
        instance.MaxConcurrentRequests,
        instance.Generation,
        instance.TotalRecoveries,
        instance.RecoveryAttempts,
        instance.LastFailure);

    private void SetStatus(EmbeddingServiceStatus status)
    {
        lock (_lifecycleGate)
        {
            if (!_disposeStarted)
                _status = status;
        }
    }

    // Called while holding _lifecycleGate, so no new operation can race disposal admission.
    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposeStarted, this);

    public ValueTask DisposeAsync()
    {
        TaskCompletionSource completion;
        lock (_lifecycleGate)
        {
            if (_disposal is not null)
                return new ValueTask(_disposal);
            _disposeStarted = true;
            _status = new EmbeddingServiceStatus(EmbeddingServiceState.Disposed);
            completion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            _disposal = completion.Task;
        }
        _ = CompleteDisposalAsync(completion);
        return new ValueTask(completion.Task);
    }

    private async Task CompleteDisposalAsync(TaskCompletionSource completion)
    {
        Exception? failure = null;
        try { await _lifetime.CancelAsync().ConfigureAwait(false); }
        catch (Exception ex) { failure = ex; }

        try
        {
            // Join candidate preparation/publication and any preceding generation's retirement.
            await _initializationLock.WaitAsync().ConfigureAwait(false);
            EmbeddingModelGeneration? generation;
            try
            {
                lock (_lifecycleGate)
                {
                    generation = _generation;
                    _generation = null;
                }
            }
            finally { _initializationLock.Release(); }

            if (generation is not null)
                await generation.RetireAsync().ConfigureAwait(false);
        }
        catch (Exception ex) { failure ??= ex; }
        finally
        {
            _lifetime.Dispose();
            // No WaitHandle is created for this managed semaphore. Leave it to GC so a canceled
            // initializer that was already waiting can finish unwinding without a Dispose race.
        }

        if (failure is null) completion.TrySetResult();
        else completion.TrySetException(failure);
    }

    private sealed class Operation(EmbeddingModelGeneration.Lease lease, CancellationTokenSource lifetime) : IDisposable
    {
        public EmbeddingModelGeneration Generation => lease.Generation;
        public CancellationToken Token => lifetime.Token;
        public void Dispose()
        {
            lifetime.Dispose();
            lease.Dispose();
        }
    }
}
