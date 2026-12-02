namespace OnnxTextEmbeddings.Tests;

public sealed class SrhtPlanCacheTests
{
    [Theory]
    [InlineData(2, 1)]
    [InlineData(3, 2)]
    [InlineData(37, 13)]
    [InlineData(384, 128)]
    [InlineData(768, 256)]
    [InlineData(1024, 512)]
    [InlineData(2048, 512)]
    [InlineData(2048, 1024)]
    public void CachedPlan_PreservesEveryFloatBitFromSrhtV1(int sourceDimensions, int outputDimensions)
    {
        var random = new Random(77392);
        for (var sample = 0; sample < 8; sample++)
        {
            var input = Enumerable.Range(0, sourceDimensions)
                .Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
            AssertSameBits(SrhtV1UncachedReference.Reduce(input, outputDimensions),
                EmbeddingDimensionReduction.Reduce(input, outputDimensions, EmbeddingDimensionReductionStrategy.SrhtV1));
        }
    }

    [Fact]
    public void InvalidZeroVector_IsRejectedByTheNumericBoundary()
    {
        Assert.Throws<EmbeddingVectorFormatException>(() =>
            EmbeddingDimensionReduction.Reduce(new float[384], 128, EmbeddingDimensionReductionStrategy.SrhtV1));
    }

    [Fact]
    public async Task SharedPlan_RemainsDeterministicAcrossConcurrentRequestsAndTargetDimensions()
    {
        var input = Enumerable.Range(0, 257).Select(index => MathF.Sin(index * 0.3f)).ToArray();
        var expectedSmall = SrhtV1UncachedReference.Reduce(input, 64);
        var expectedLarge = SrhtV1UncachedReference.Reduce(input, 128);

        var tasks = Enumerable.Range(0, 64).Select(index => Task.Run(() =>
        {
            var target = index % 2 == 0 ? 64 : 128;
            var expected = target == 64 ? expectedSmall : expectedLarge;
            var actual = EmbeddingDimensionReduction.Reduce(input, target, EmbeddingDimensionReductionStrategy.SrhtV1);
            AssertSameBits(expected, actual);
        }, TestContext.Current.CancellationToken));
        await Task.WhenAll(tasks);
    }

    [Fact]
    public void Cache_RemainsBoundedWhenManySourceDimensionsAreUsed()
    {
        for (var dimensions = 90; dimensions < 130; dimensions++)
        {
            var input = Enumerable.Repeat(0.25f, dimensions).ToArray();
            EmbeddingDimensionReduction.Reduce(input, 16, EmbeddingDimensionReductionStrategy.SrhtV1);
            var info = EmbeddingDimensionReduction.GetPlanCacheInfo();
            Assert.InRange(info.Count, 1, 16);
            Assert.InRange(info.Bytes, 1, 1024 * 1024);
        }

        // This plan alone exceeds the retained-byte budget and must remain usable without caching.
        var large = new float[131073];
        large[0] = 1;
        var reduced = EmbeddingDimensionReduction.Reduce(large, 2, EmbeddingDimensionReductionStrategy.SrhtV1);
        Assert.Equal(2, reduced.Length);
        var final = EmbeddingDimensionReduction.GetPlanCacheInfo();
        Assert.InRange(final.Count, 1, 16);
        Assert.InRange(final.Bytes, 1, 1024 * 1024);
    }

    [Fact]
    public void DerivedIdentity_RetainsTheBaseIdentityVersion()
    {
        var identity = new EmbeddingIdentity
        {
            ModelId = "test/model",
            SourceRevision = "r1",
            EmbeddingSpaceFingerprint = "ote-space-v2:fixture",
            EmbeddingSpaceIdentityVersion = 2,
            IsNormalized = true
        };
        var derived = EmbeddingDimensionReduction.CreateReducedIdentity(identity, 2048, 512,
            EmbeddingDimensionReductionProfiles.SrhtV1);

        Assert.Equal(2, derived.EmbeddingSpaceIdentityVersion);
        Assert.NotEqual(identity.EmbeddingSpaceFingerprint, derived.EmbeddingSpaceFingerprint);
    }

    private static void AssertSameBits(float[] expected, float[] actual) =>
        Assert.Equal(expected.Select(BitConverter.SingleToInt32Bits), actual.Select(BitConverter.SingleToInt32Bits));
}
