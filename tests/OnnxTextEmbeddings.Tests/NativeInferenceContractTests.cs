using Microsoft.ML.OnnxRuntime;

namespace OnnxTextEmbeddings.Tests;

public sealed class NativeInferenceContractTests
{
    [Fact]
    public void TokenPooling_UsesAttentionMaskAndNormalizesTheSelectedRows()
    {
        using var session = CreateSession(NativeEmbeddingFixture.TokenStates);
        var executor = new EmbeddingOnnxExecutor();
        var vector = executor.Execute(session, new TokenizedModelInput([1, 2, 3], [1, 0, 1], null),
            TestContext.Current.CancellationToken);

        Assert.Equal(2, executor.EmbeddingDimensions);
        Assert.Equal(1f / MathF.Sqrt(5), vector[0], 6);
        Assert.Equal(2f / MathF.Sqrt(5), vector[1], 6);
    }

    [Fact]
    public void TokenPooling_RejectsSequenceShapeThatCannotMatchInputMask()
    {
        using var session = CreateSession(NativeEmbeddingFixture.TokenStates);
        var executor = new EmbeddingOnnxExecutor();

        Assert.Throws<ModelValidationException>(() => executor.Execute(session,
            new TokenizedModelInput([1, 2], [1, 1], null), TestContext.Current.CancellationToken));
    }

    [Fact]
    public void TokenPooling_RejectsAnEntirelyMaskedOutput()
    {
        using var session = CreateSession(NativeEmbeddingFixture.TokenStates);
        var executor = new EmbeddingOnnxExecutor();

        Assert.Throws<ModelValidationException>(() => executor.Execute(session,
            new TokenizedModelInput([1, 2, 3], [0, 0, 0], null), TestContext.Current.CancellationToken));
    }

    [Fact]
    public void SentenceEmbedding_RejectsMultipleRowsInsteadOfFlatteningThem()
    {
        using var session = CreateSession(NativeEmbeddingFixture.BadBatch);
        var executor = new EmbeddingOnnxExecutor();

        Assert.Throws<ModelValidationException>(() => executor.Execute(session,
            new TokenizedModelInput([1, 2], [1, 1], null), TestContext.Current.CancellationToken));
    }

    private static InferenceSession CreateSession(string model)
    {
        using var options = new SessionOptions { IntraOpNumThreads = 1, InterOpNumThreads = 1 };
        return new InferenceSession(Convert.FromBase64String(model), options);
    }
}
