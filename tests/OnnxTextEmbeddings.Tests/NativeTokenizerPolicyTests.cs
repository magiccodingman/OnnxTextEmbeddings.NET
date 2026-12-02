namespace OnnxTextEmbeddings.Tests;

public sealed class NativeTokenizerPolicyTests
{
    private const string Words = "alpha beta gamma delta epsilon zeta eta theta iota kappa";
    private const string Truncation = "{\"direction\":\"Right\",\"max_length\":4,\"strategy\":\"LongestFirst\",\"stride\":0}";

    [Theory]
    [InlineData(false, "Right")]
    [InlineData(true, "Right")]
    [InlineData(false, "Left")]
    [InlineData(true, "Left")]
    public void NativeTruncationAndPadding_NeverChangeSourceCoverage(bool specialTokens, string paddingDirection)
    {
        var padding = $$"""{"strategy":{"Fixed":16},"direction":"{{paddingDirection}}","pad_to_multiple_of":null,"pad_id":0,"pad_type_id":0,"pad_token":"[UNK]"}""";
        using var fixture = new NativeEmbeddingFixture(Truncation, padding, specialTokens);
        var original = File.ReadAllText(fixture.TokenizerPath);
        using var tokenizer = new HuggingFaceEmbeddingTokenizer(fixture.TokenizerPath);
        var overhead = specialTokens ? 2 : 0;

        Assert.Equal(10, tokenizer.CountSourceTokens(Words));
        Assert.Equal(1, tokenizer.CountSourceTokens("alpha"));
        Assert.Equal(0, tokenizer.CountSourceTokens(string.Empty));
        Assert.Equal(overhead, tokenizer.CountModelInputTokens(string.Empty));
        Assert.Equal(10 + overhead, tokenizer.CountModelInputTokens(Words));

        var chunker = new StructuredTextChunker(tokenizer, new OnnxTextEmbeddingsOptions());
        var chunks = chunker.Chunk(Words, 6, TestContext.Current.CancellationToken);
        Assert.True(chunks.Count > 1);
        Assert.Equal(Words, string.Concat(chunks.Select(chunk => chunk.SourceText)));
        Assert.All(chunks, chunk =>
        {
            Assert.InRange(chunk.ModelInput.TokenCount, 1, 6);
            Assert.Equal(10, chunk.DocumentTokenCount);
            Assert.Equal(overhead, chunk.SpecialTokenCount);
        });
        Assert.Equal(original, File.ReadAllText(fixture.TokenizerPath));
    }

    [Fact]
    public async Task NativeTokenizerTruncation_CannotBypassPublicQueryLimit()
    {
        using var fixture = new NativeEmbeddingFixture(truncation: Truncation);
        await using var owned = fixture.CreateService();
        var request = new QueryEmbeddingRequestOptions { MaxTokens = 6 };
        var count = await owned.Service.CountQueryTokensAsync(Words, request, TestContext.Current.CancellationToken);

        Assert.Equal(10, count.SourceTokenCount);
        Assert.Equal(10, count.InputTokenCount);
        Assert.False(count.Fits);
        await Assert.ThrowsAsync<QueryTokenLimitExceededException>(() =>
            owned.Service.EmbedQueryAsync(Words, request, TestContext.Current.CancellationToken));

        var chunks = await owned.Service.EmbedDocumentAsync(
            Words,
            new EmbeddingRequestOptions { MaxTokens = 6 },
            TestContext.Current.CancellationToken);
        Assert.Equal(Words, string.Concat(chunks.Select(chunk => chunk.Text)));
        Assert.True(chunks.Count > 1);
        Assert.All(chunks, chunk => Assert.Equal(10, chunk.Source.DocumentTokenCount));
    }

    [Fact]
    public void NativeUnicodeOffsets_PreserveUtf16TextThroughChunking()
    {
        using var fixture = new NativeEmbeddingFixture();
        using var tokenizer = new HuggingFaceEmbeddingTokenizer(fixture.TokenizerPath);
        const string text = "alpha 🐕 café 台灣 beta 🧑🏽‍💻 gamma";
        var source = tokenizer.TokenizeSource(text);
        var chunker = new StructuredTextChunker(tokenizer, new OnnxTextEmbeddingsOptions());
        var chunks = chunker.Chunk(text, 3, TestContext.Current.CancellationToken);

        Assert.Equal(text, string.Concat(chunks.Select(chunk => chunk.SourceText)));
        Assert.All(chunks, chunk =>
        {
            Assert.Equal(chunk.SourceText, text.Substring(chunk.CharacterRange.Start, chunk.CharacterRange.Length));
            Assert.InRange(chunk.ModelInput.TokenCount, 1, 3);
            Assert.Equal(source.Count, chunk.DocumentTokenCount);
        });
    }

    [Fact]
    public void SourceRangeLookup_PreservesDuplicateAndNonMonotonicOffsetSemantics()
    {
        var duplicate = new TokenizedSource([1, 2, 3, 4], [new(0, 2), new(0, 2), new(2, 4), new(5, 6)]);
        Assert.Equal(new TokenRange(0, 2), duplicate.GetTokenRange(new Utf16TextRange(0, 2)));
        Assert.Equal(new TokenRange(2, 1), duplicate.GetTokenRange(new Utf16TextRange(2, 2)));
        Assert.Equal(new TokenRange(3, 0), duplicate.GetTokenRange(new Utf16TextRange(4, 1)));

        // Non-monotonic offsets retain the original ordered-token scan.
        var unusual = new TokenizedSource([1, 2, 3], [new(0, 1), new(4, 5), new(2, 3)]);
        Assert.Equal(new TokenRange(1, 0), unusual.GetTokenRange(new Utf16TextRange(2, 1)));
        Assert.Equal(new TokenRange(1, 2), unusual.GetTokenRange(new Utf16TextRange(4, 1)));
    }
}
