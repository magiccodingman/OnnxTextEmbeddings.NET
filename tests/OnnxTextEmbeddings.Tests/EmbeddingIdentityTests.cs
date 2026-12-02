namespace OnnxTextEmbeddings.Tests;

public sealed class EmbeddingIdentityTests
{
    [Fact]
    public async Task SelectedGraphsHaveDistinctV2Spaces_DespiteEqualLegacyDirectoryDigest()
    {
        using var fixture = new NativeEmbeddingFixture();
        await using var a = fixture.CreateService("model_a.onnx");
        await using var b = fixture.CreateService("model_b.onnx");
        var queryA = await a.Service.EmbedQueryAsync("alpha beta", TestContext.Current.CancellationToken);
        var queryB = await b.Service.EmbedQueryAsync("alpha beta", TestContext.Current.CancellationToken);

        Assert.Equal([1f, 0f], queryA.Vector.ToFloat32());
        Assert.Equal([0f, 1f], queryB.Vector.ToFloat32());
        Assert.NotEqual(queryA.Identity.EmbeddingSpaceFingerprint, queryB.Identity.EmbeddingSpaceFingerprint);
        Assert.StartsWith(EmbeddingSpaceIdentity.Prefix, queryA.Identity.EmbeddingSpaceFingerprint, StringComparison.Ordinal);
        Assert.Equal(2, queryA.Identity.EmbeddingSpaceIdentityVersion);
        Assert.Equal(2, a.Service.ModelInfo!.EmbeddingSpaceIdentityVersion);
        Assert.Equal(a.Service.ModelInfo.LegacyEmbeddingSpaceFingerprint, b.Service.ModelInfo!.LegacyEmbeddingSpaceFingerprint);
        Assert.NotEqual(a.Service.ModelInfo.LegacyEmbeddingSpaceFingerprint, queryA.Identity.EmbeddingSpaceFingerprint);
    }

    [Fact]
    public async Task LocalExternalTensorWeightsParticipateInEmbeddingIdentity()
    {
        // ONNX Identity reads a 1x2 FP32 initializer from external.weights.
        const string externalModel = "CAg6vwEKJwoHd2VpZ2h0cxISc2VudGVuY2VfZW1iZWRkaW5nIghJZGVudGl0eRIYZml4ZWRfZXh0ZXJuYWxfZW1iZWRkaW5nKi8IAQgCEAFCB3dlaWdodHNqHAoIbG9jYXRpb24SEGV4dGVybmFsLndlaWdodHNwAVojCglpbnB1dF9pZHMSFgoUCAcSEAoCCAEKChIIc2VxdWVuY2ViJAoSc2VudGVuY2VfZW1iZWRkaW5nEg4KDAgBEggKAggBCgIIAkICEA0=";
        using var one = new NativeEmbeddingFixture();
        using var two = new NativeEmbeddingFixture();
        var graphBytes = Convert.FromBase64String(externalModel);
        File.WriteAllBytes(Path.Combine(one.Directory, "model_a.onnx"), graphBytes);
        File.WriteAllBytes(Path.Combine(two.Directory, "model_a.onnx"), graphBytes);
        File.WriteAllBytes(Path.Combine(one.Directory, "external.weights"), [0, 0, 128, 63, 0, 0, 0, 0]);
        File.WriteAllBytes(Path.Combine(two.Directory, "external.weights"), [0, 0, 0, 0, 0, 0, 128, 63]);

        await using var a = one.CreateService();
        await using var b = two.CreateService();
        var queryA = await a.Service.EmbedQueryAsync("alpha", TestContext.Current.CancellationToken);
        var queryB = await b.Service.EmbedQueryAsync("alpha", TestContext.Current.CancellationToken);

        Assert.Equal([1f, 0f], queryA.Vector.ToFloat32());
        Assert.Equal([0f, 1f], queryB.Vector.ToFloat32());
        Assert.Equal(a.Service.ModelInfo!.LegacyEmbeddingSpaceFingerprint, b.Service.ModelInfo!.LegacyEmbeddingSpaceFingerprint);
        Assert.NotEqual(queryA.Identity.EmbeddingSpaceFingerprint, queryB.Identity.EmbeddingSpaceFingerprint);
    }

    [Fact]
    public async Task ChangingOnlySelectedGraphActivatesNewGeneration()
    {
        using var fixture = new NativeEmbeddingFixture();
        await using var owned = fixture.CreateService();
        var first = await owned.Service.EmbedQueryAsync("alpha beta", TestContext.Current.CancellationToken);
        owned.Options.Model.ModelFile = "model_b.onnx";

        Assert.True(await owned.Service.UpdateModelAsync(TestContext.Current.CancellationToken));
        var next = await owned.Service.EmbedQueryAsync("alpha beta", TestContext.Current.CancellationToken);
        Assert.Equal([0f, 1f], next.Vector.ToFloat32());
        Assert.NotEqual(first.Identity.EmbeddingSpaceFingerprint, next.Identity.EmbeddingSpaceFingerprint);
        Assert.False(await owned.Service.UpdateModelAsync(TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task IdenticalSelectedAssetsHaveSameIdentityInDifferentRoots()
    {
        using var one = new NativeEmbeddingFixture();
        using var two = new NativeEmbeddingFixture();
        await using var a = one.CreateService();
        await using var b = two.CreateService();
        await a.Service.WaitUntilReadyAsync(TestContext.Current.CancellationToken);
        await b.Service.WaitUntilReadyAsync(TestContext.Current.CancellationToken);

        Assert.Equal(a.Service.ModelInfo!.EmbeddingSpaceFingerprint, b.Service.ModelInfo!.EmbeddingSpaceFingerprint);
    }

    [Fact]
    public async Task AmbiguousTokenizerSelectionFailsBeforeModelActivation()
    {
        using var fixture = new NativeEmbeddingFixture();
        var nested = Path.Combine(fixture.Directory, "another-model");
        Directory.CreateDirectory(nested);
        File.Copy(fixture.TokenizerPath, Path.Combine(nested, "tokenizer.json"));
        await using var owned = fixture.CreateService();

        var failure = await Assert.ThrowsAsync<ModelValidationException>(() => owned.Service.WaitUntilReadyAsync(TestContext.Current.CancellationToken));
        Assert.Contains("multiple tokenizer.json", failure.Message, StringComparison.Ordinal);
        Assert.Null(owned.Service.ModelInfo);
    }
}
