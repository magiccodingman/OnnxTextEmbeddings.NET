using System.Text;
using System.Text.Json;
using Tokenizers.HuggingFace.Tokenizer;

namespace OnnxTextEmbeddings;

internal readonly record struct TokenOffset(int Start, int End);

internal sealed class TokenizedSource
{
    private readonly bool _monotonicOffsets;

    public TokenizedSource(uint[] ids, TokenOffset[] offsets)
    {
        if (ids.Length != offsets.Length)
            throw new TokenizerCompatibilityException("Tokenizer returned a different number of IDs and source offsets.");
        Ids = ids;
        Offsets = offsets;
        _monotonicOffsets = true;
        for (var i = 1; i < offsets.Length; i++)
        {
            if (offsets[i].Start < offsets[i - 1].Start || offsets[i].End < offsets[i - 1].End)
            {
                _monotonicOffsets = false;
                break;
            }
        }
    }

    public uint[] Ids { get; }
    public TokenOffset[] Offsets { get; }
    public int Count => Ids.Length;

    public TokenRange GetTokenRange(Utf16TextRange range)
    {
        if (range.Length == 0 || Offsets.Length == 0)
            return new TokenRange(0, 0);
        if (_monotonicOffsets)
        {
            var firstIndex = LowerBoundEndAfter(range.Start);
            var lastIndex = LowerBoundStartAtOrAfter(range.End, firstIndex);
            return new TokenRange(firstIndex, lastIndex - firstIndex);
        }

        // Some normalization/custom tokenizers can produce unusual overlapping offsets.
        // Retain the original scan for non-monotonic sequences rather than guessing their ordering.
        var first = 0;
        while (first < Offsets.Length && Offsets[first].End <= range.Start)
            first++;
        var last = first;
        while (last < Offsets.Length && Offsets[last].Start < range.End)
            last++;
        return new TokenRange(first, Math.Max(0, last - first));
    }

    private int LowerBoundEndAfter(int position)
    {
        var low = 0;
        var high = Offsets.Length;
        while (low < high)
        {
            var middle = low + (high - low) / 2;
            if (Offsets[middle].End <= position) low = middle + 1;
            else high = middle;
        }
        return low;
    }

    private int LowerBoundStartAtOrAfter(int position, int first)
    {
        var low = first;
        var high = Offsets.Length;
        while (low < high)
        {
            var middle = low + (high - low) / 2;
            if (Offsets[middle].Start < position) low = middle + 1;
            else high = middle;
        }
        return low;
    }

    public int CharacterEndForTokenCount(int tokenStart, int tokenCount, int fallbackEnd)
    {
        if (tokenCount <= 0 || tokenStart >= Offsets.Length)
            return fallbackEnd;
        var index = Math.Min(Offsets.Length - 1, tokenStart + tokenCount - 1);
        return Offsets[index].End;
    }
}

internal sealed record TokenizedModelInput(
    long[] InputIds,
    long[] AttentionMask,
    long[]? TokenTypeIds)
{
    public int TokenCount => InputIds.Length;
}

internal interface IEmbeddingTokenizer : IDisposable
{
    TokenizedSource TokenizeSource(string text);
    TokenizedModelInput EncodeModelInput(string text);
    int CountSourceTokens(string text);
    int CountModelInputTokens(string text);
}

internal sealed class HuggingFaceEmbeddingTokenizer : IEmbeddingTokenizer
{
    internal const string InputPolicyVersion = "full-text-no-truncation-or-padding-v1";
    private readonly Tokenizer _tokenizer;
    private readonly object _sync = new();
    private bool _disposed;

    public HuggingFaceEmbeddingTokenizer(string tokenizerPath)
    {
        try
        {
            _tokenizer = LoadTokenizer(tokenizerPath);
        }
        catch (Exception ex)
        {
            throw new TokenizerCompatibilityException($"Unable to load Hugging Face tokenizer '{tokenizerPath}'.", ex);
        }
    }

    public TokenizedSource TokenizeSource(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var encoding = _tokenizer.Encode(
                text,
                addSpecialTokens: false,
                includeOffsets: true,
                charOffsets: false).First();
            var byteToUtf16 = BuildUtf8ByteToUtf16Map(text);
            var offsets = encoding.Offsets.Select(offset => new TokenOffset(
                MapByteOffset(byteToUtf16, checked((int)offset.Start)),
                MapByteOffset(byteToUtf16, checked((int)offset.End)))).ToArray();
            return new TokenizedSource(encoding.Ids.ToArray(), offsets);
        }
    }

    public TokenizedModelInput EncodeModelInput(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var encoding = _tokenizer.Encode(
                text,
                addSpecialTokens: true,
                includeTypeIds: true,
                includeAttentionMask: true).First();
            return new TokenizedModelInput(
                encoding.Ids.Select(x => (long)x).ToArray(),
                encoding.AttentionMask.Count == 0
                    ? Enumerable.Repeat(1L, encoding.Ids.Count).ToArray()
                    : encoding.AttentionMask.Select(x => (long)x).ToArray(),
                encoding.TypeIds.Count == 0 ? null : encoding.TypeIds.Select(x => (long)x).ToArray());
        }
    }

    public int CountSourceTokens(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            return _tokenizer.Encode(text, addSpecialTokens: false).First().Ids.Count;
        }
    }

    public int CountModelInputTokens(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            return _tokenizer.Encode(text, addSpecialTokens: true).First().Ids.Count;
        }
    }

    public void Dispose()
    {
        lock (_sync)
        {
            if (_disposed) return;
            _disposed = true;
            _tokenizer.Dispose();
        }
    }

    private static Tokenizer LoadTokenizer(string tokenizerPath)
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(tokenizerPath));
        var root = document.RootElement;
        if (root.ValueKind != JsonValueKind.Object)
            throw new TokenizerCompatibilityException("tokenizer.json must contain a tokenizer object.");

        var truncates = root.TryGetProperty("truncation", out var truncation) && truncation.ValueKind != JsonValueKind.Null;
        var pads = root.TryGetProperty("padding", out var padding) && padding.ValueKind != JsonValueKind.Null;
        if (!truncates && !pads)
            return Tokenizer.FromFile(tokenizerPath);

        // The binding currently exposes FromFile but no runtime truncation/padding override.
        // Load a private normalized copy, then remove it. Never modify the caller's tokenizer artifact.
        var temporary = Directory.CreateTempSubdirectory("onnx-text-embeddings-tokenizer-");
        try
        {
            var path = Path.Combine(temporary.FullName, "tokenizer.json");
            using (var stream = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            using (var writer = new Utf8JsonWriter(stream))
            {
                writer.WriteStartObject();
                foreach (var property in root.EnumerateObject())
                {
                    if (property.Name is "truncation" or "padding")
                        writer.WriteNull(property.Name);
                    else
                        property.WriteTo(writer);
                }
                writer.WriteEndObject();
            }
            return Tokenizer.FromFile(path);
        }
        finally
        {
            try { temporary.Delete(recursive: true); }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }
    }

    private static int[] BuildUtf8ByteToUtf16Map(string text)
    {
        var byteCount = System.Text.Encoding.UTF8.GetByteCount(text);
        var map = new int[byteCount + 1];
        var utf16 = 0;
        var utf8 = 0;
        while (utf16 < text.Length)
        {
            var status = Rune.DecodeFromUtf16(text.AsSpan(utf16), out var rune, out var consumed);
            if (status != System.Buffers.OperationStatus.Done)
                throw new TokenizerCompatibilityException("Input contains invalid UTF-16 data.");
            var bytes = rune.Utf8SequenceLength;
            for (var i = 0; i < bytes; i++)
                map[utf8 + i] = utf16;
            utf8 += bytes;
            utf16 += consumed;
            map[utf8] = utf16;
        }
        return map;
    }

    private static int MapByteOffset(int[] map, int byteOffset)
    {
        if (byteOffset < 0 || byteOffset >= map.Length)
            throw new TokenizerCompatibilityException($"Tokenizer returned invalid byte offset {byteOffset}.");
        return map[byteOffset];
    }
}
