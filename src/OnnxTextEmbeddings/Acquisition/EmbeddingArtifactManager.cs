using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using ModelArtifacts;

namespace OnnxTextEmbeddings;

internal sealed record ModelSnapshot(
    string ModelId,
    string SourceRevision,
    string EmbeddingSpaceFingerprint,
    string Directory,
    string ModelPath,
    string TokenizerPath,
    int? ModelMaxTokens,
    bool NormalizeOutput)
{
    public string LegacyEmbeddingSpaceFingerprint { get; init; } = string.Empty;
}

internal sealed record ModelCandidate(ArtifactCandidate ArtifactCandidate, ModelSnapshot Snapshot) : IDisposable
{
    public bool RequiresPromotion => ArtifactCandidate.RequiresPromotion;
    public bool IsOfflineFallback => ArtifactCandidate.IsOfflineFallback;
    public void Dispose() => ArtifactCandidate.Dispose();
}

/// <summary>
/// Embedding-specific policy over ModelArtifacts.NET. The dependency owns acquisition/cache mechanics; this type owns
/// which runtime assets matter and how an acquired artifact snapshot becomes an embedding-model snapshot.
/// </summary>
internal sealed class EmbeddingArtifactManager : IDisposable
{
    private static readonly ArtifactSelection RuntimeSelection = ArtifactSelection.Patterns(
        "onnx-text-embeddings-runtime-v1",
        "*.onnx",
        "*.json",
        "*.txt",
        "*.model",
        "*.data",
        "*.onnx_data");

    private readonly OnnxTextEmbeddingsOptions options;
    private readonly ArtifactManager manager;

    public EmbeddingArtifactManager(
        HttpClient httpClient,
        OnnxTextEmbeddingsOptions options)
    {
        ArgumentNullException.ThrowIfNull(httpClient);
        ArgumentNullException.ThrowIfNull(options);
        this.options = options;
        manager = new ArtifactManager(
            CreateSource(options.Model),
            CreateManagerOptions(options),
            httpClient);
    }

    public async Task<ModelCandidate> ResolveCandidateAsync(
        CancellationToken cancellationToken,
        bool forceRemoteCheck = false)
    {
        try
        {
            var candidate = await manager.ResolveCandidateAsync(forceRemoteCheck, cancellationToken).ConfigureAwait(false);
            try
            {
                var snapshot = await LoadSnapshotAsync(candidate.Snapshot, cancellationToken).ConfigureAwait(false);
                return new ModelCandidate(candidate, snapshot);
            }
            catch (Exception failure)
            {
                try
                {
                    if (candidate.RequiresPromotion)
                        await manager.DiscardAsync(candidate, CancellationToken.None).ConfigureAwait(false);
                }
                catch (Exception cleanupError)
                {
                    // Preserve the actionable tokenizer/model validation error; cleanup failure must
                    // not turn it into a misleading download/discard error.
                    failure.Data["ArtifactCandidateCleanupError"] = cleanupError;
                }
                finally { candidate.Dispose(); }
                throw;
            }
        }
        catch (ArtifactSourceException ex)
        {
            throw new ModelSourceException(ex.Message, ex);
        }
        catch (ArtifactDownloadException ex)
        {
            throw new ModelDownloadException(ex.Message, ex);
        }
        catch (ArtifactException ex)
        {
            throw new ModelDownloadException(ex.Message, ex);
        }
    }

    public Task<ArtifactSnapshotLease> AcquireSnapshotLeaseAsync(ModelCandidate candidate, CancellationToken cancellationToken) =>
        manager.AcquireSnapshotLeaseAsync(candidate.ArtifactCandidate, cancellationToken);

    public async Task PromoteAsync(ModelCandidate candidate, CancellationToken cancellationToken)
    {
        try
        {
            await manager.PromoteAsync(
                candidate.ArtifactCandidate,
                cleanupObsoleteSnapshots: false,
                cancellationToken).ConfigureAwait(false);
        }
        catch (ArtifactException ex)
        {
            throw new ModelDownloadException(ex.Message, ex);
        }
    }

    public async Task DiscardAsync(ModelCandidate candidate, CancellationToken cancellationToken)
    {
        try
        {
            await manager.DiscardAsync(candidate.ArtifactCandidate, cancellationToken).ConfigureAwait(false);
        }
        catch (ArtifactException ex)
        {
            throw new ModelDownloadException(ex.Message, ex);
        }
    }

    public async Task CleanupAsync(CancellationToken cancellationToken)
    {
        try
        {
            await manager.CleanupAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (ArtifactException ex)
        {
            throw new ModelDownloadException(ex.Message, ex);
        }
    }

    private async Task<ModelSnapshot> LoadSnapshotAsync(ArtifactSnapshot snapshot, CancellationToken cancellationToken)
    {
        var directory = snapshot.DirectoryPath;
        var onnxFiles = snapshot.AssetPaths
            .Where(path => path.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase))
            .Select(snapshot.GetAssetPath)
            .ToArray();

        string modelPath;
        if (!string.IsNullOrWhiteSpace(options.Model.ModelFile))
        {
            modelPath = snapshot.GetAssetPath(options.Model.ModelFile);
            if (!File.Exists(modelPath))
                throw new ModelValidationException($"Configured ONNX model '{options.Model.ModelFile}' does not exist in the snapshot.");
        }
        else
        {
            var defaultModels = onnxFiles.Where(path => Path.GetFileName(path).Equals("model.onnx", StringComparison.OrdinalIgnoreCase)).ToArray();
            modelPath = defaultModels.Length == 1
                ? defaultModels[0]
                : onnxFiles.Length == 1
                    ? onnxFiles[0]
                    : throw new ModelValidationException(onnxFiles.Length == 0
                        ? "The model snapshot does not contain an ONNX model."
                        : "The model snapshot contains multiple ONNX files. Configure Model.ModelFile explicitly.");
        }

        var tokenizers = snapshot.AssetPaths.Where(path =>
            Path.GetFileName(path).Equals("tokenizer.json", StringComparison.OrdinalIgnoreCase)).ToArray();
        var tokenizerRelative = tokenizers.Length == 1 ? tokenizers[0] : throw new ModelValidationException(
            tokenizers.Length == 0
                ? "The model snapshot does not contain tokenizer.json."
                : "The model snapshot contains multiple tokenizer.json files. Provide an unambiguous source with the tokenizer required by the selected ONNX graph.");
        var tokenizerPath = snapshot.GetAssetPath(tokenizerRelative);
        var (manifestModelId, maxTokens, normalize) = ReadModelMetadata(directory);

        // v1 identified only a directory, so two selected graphs could falsely share one space.
        // v2 includes selection and the effective inference/tokenizer contract. The historical digest
        // is inventory metadata only: it must never authorize silently relabeling old stored vectors.
        var fingerprints = await ComputeEmbeddingSpaceFingerprintsAsync(snapshot, modelPath, tokenizerPath, cancellationToken).ConfigureAwait(false);

        return new ModelSnapshot(
            manifestModelId ?? snapshot.ArtifactSetId,
            snapshot.SourceRevision,
            fingerprints.Current,
            directory,
            modelPath,
            tokenizerPath,
            maxTokens,
            normalize)
        {
            LegacyEmbeddingSpaceFingerprint = fingerprints.Legacy
        };
    }

    private static IModelArtifactSource CreateSource(ModelOptions model) => model.SourceKind switch
    {
        ModelSourceKind.HuggingFace => new HuggingFaceArtifactSource(
            model.RepositoryId,
            RuntimeSelection,
            model.Revision,
            model.AccessToken),
        ModelSourceKind.LocalDirectory => new LocalDirectoryArtifactSource(
            model.LocalDirectory ?? throw new ModelSourceException("No local model directory was configured.")),
        ModelSourceKind.HttpManifest => new HttpManifestArtifactSource(
            model.ManifestUri ?? throw new ModelSourceException("No HTTP model manifest URI was configured.")),
        _ => throw new ModelSourceException($"Unsupported model source: {model.SourceKind}.")
    };

    private static ArtifactManagerOptions CreateManagerOptions(OnnxTextEmbeddingsOptions options)
    {
        var cacheRoot = options.Cache.Directory;
        if (string.IsNullOrWhiteSpace(cacheRoot))
            cacheRoot = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "OnnxTextEmbeddings",
                "models");

        return new ArtifactManagerOptions
        {
            CacheDirectory = cacheRoot,
            UpdatePolicy = options.Model.UpdatePolicy switch
            {
                ModelUpdatePolicy.OnStartup => ArtifactUpdatePolicy.OnStartup,
                ModelUpdatePolicy.Manual => ArtifactUpdatePolicy.Manual,
                ModelUpdatePolicy.Never => ArtifactUpdatePolicy.Never,
                _ => throw new ArgumentOutOfRangeException(nameof(options.Model.UpdatePolicy))
            },
            DownloadRetries = 3,
            LockRetryDelay = options.Cache.LockRetryDelay,
            LockedFileDeleteRetries = options.Cache.LockedFileDeleteRetries,
            LockedFileDeleteRetryDelay = options.Cache.LockedFileDeleteRetryDelay
        };
    }

    private static async Task<(string Current, string Legacy)> ComputeEmbeddingSpaceFingerprintsAsync(
        ArtifactSnapshot snapshot,
        string modelPath,
        string tokenizerPath,
        CancellationToken cancellationToken)
    {
        var directory = snapshot.DirectoryPath;
        var legacyFiles = Directory.EnumerateFiles(directory, "*", SearchOption.AllDirectories)
            .Where(IsEmbeddingFingerprintAsset)
            .OrderBy(path => Path.GetRelativePath(directory, path), StringComparer.Ordinal)
            .ToArray();
        // Explicit manifests and local model directories can contain external tensors with arbitrary names.
        // Keep their full snapshot in v2 while retaining the historical suffix filter for v1 inventory.
        var relativeAssets = snapshot.AssetPaths
            .Select(path => path.Replace('\\', '/'))
            .OrderBy(path => path, StringComparer.Ordinal)
            .ToArray();
        var currentFiles = relativeAssets.Select(snapshot.GetAssetPath);
        var hashes = new Dictionary<string, byte[]>(StringComparer.Ordinal);

        foreach (var file in legacyFiles.Concat(currentFiles).Distinct(StringComparer.Ordinal))
        {
            cancellationToken.ThrowIfCancellationRequested();
            await using var stream = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.Read, 128 * 1024, useAsync: true);
            hashes[file] = await SHA256.HashDataAsync(stream, cancellationToken).ConfigureAwait(false);
        }

        using var legacy = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (var file in legacyFiles)
        {
            legacy.AppendData(Encoding.UTF8.GetBytes(Path.GetRelativePath(directory, file).Replace('\\', '/')));
            legacy.AppendData([0]);
            legacy.AppendData(hashes[file]);
        }

        // Canonical relative paths are sorted after separator normalization for OS-independent identity.
        var assets = relativeAssets.Select(relative => (relative, hashes[snapshot.GetAssetPath(relative)]));
        return (
            EmbeddingSpaceIdentity.Create(
                Path.GetRelativePath(directory, modelPath).Replace('\\', '/'),
                Path.GetRelativePath(directory, tokenizerPath).Replace('\\', '/'),
                assets),
            Convert.ToHexStringLower(legacy.GetHashAndReset()));
    }

    private static bool IsEmbeddingFingerprintAsset(string path)
    {
        var extension = Path.GetExtension(path);
        return extension.Equals(".onnx", StringComparison.OrdinalIgnoreCase)
            || extension.Equals(".json", StringComparison.OrdinalIgnoreCase)
            || extension.Equals(".txt", StringComparison.OrdinalIgnoreCase)
            || extension.Equals(".model", StringComparison.OrdinalIgnoreCase)
            || extension.Equals(".data", StringComparison.OrdinalIgnoreCase)
            || extension.Equals(".onnx_data", StringComparison.OrdinalIgnoreCase);
    }

    private static (string? ModelId, int? MaxTokens, bool Normalize) ReadModelMetadata(string directory)
    {
        var manifest = Path.Combine(directory, "onnx-text-embeddings.json");
        if (File.Exists(manifest))
        {
            using var document = JsonDocument.Parse(File.ReadAllText(manifest));
            var root = document.RootElement;
            string? id = root.TryGetProperty("modelId", out var idElement) ? idElement.GetString() : null;
            int? max = null;
            if (root.TryGetProperty("model", out var model) && model.ValueKind == JsonValueKind.Object)
            {
                if (model.TryGetProperty("maxSequenceLength", out var maxElement) && maxElement.TryGetInt32(out var parsed))
                    max = parsed;
                var normalize = true;
                if (model.TryGetProperty("output", out var output) && output.ValueKind == JsonValueKind.Object &&
                    output.TryGetProperty("normalize", out var normalizeElement) && normalizeElement.ValueKind is JsonValueKind.True or JsonValueKind.False)
                    normalize = normalizeElement.GetBoolean();
                return (id, max, normalize);
            }
            return (id, max, true);
        }

        foreach (var filename in new[] { "tokenizer_config.json", "config.json" })
        {
            var path = Directory.EnumerateFiles(directory, filename, SearchOption.AllDirectories).FirstOrDefault();
            if (path is null)
                continue;
            try
            {
                using var document = JsonDocument.Parse(File.ReadAllText(path));
                foreach (var property in new[] { "model_max_length", "max_position_embeddings", "max_seq_length" })
                {
                    if (document.RootElement.TryGetProperty(property, out var value) &&
                        value.TryGetInt64(out var max) && max is > 0 and <= 1_000_000)
                        return (null, (int)max, true);
                }
            }
            catch (JsonException)
            {
            }
        }

        return (null, null, true);
    }

    public void Dispose() => manager.Dispose();
}
