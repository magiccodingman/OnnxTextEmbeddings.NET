using System.Buffers.Binary;

namespace OnnxTextEmbeddings.Tests;

public sealed class VectorValidationRegressionTests
{
    [Theory]
    [InlineData(EmbeddingVectorFormat.Int8)]
    [InlineData(EmbeddingVectorFormat.Int4)]
    public void FalseInverseNormCannotBePersistedOrScored(EmbeddingVectorFormat format)
    {
        var valid = EmbeddingVector.FromFloat32([1f, 0f], format);
        var invalid = valid with { Quantization = valid.Quantization! with { InverseIntegerNorm = 1f } };
        Assert.Throws<EmbeddingVectorFormatException>(() => EmbeddingSerializer.SerializeVector(invalid));
        Assert.Throws<EmbeddingVectorFormatException>(() => EmbeddingVectorMath.CosineSimilarity(invalid, invalid));
        var bytes = EmbeddingSerializer.SerializeVector(valid);
        BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(24, 4), 1f);
        Assert.Throws<EmbeddingVectorFormatException>(() => EmbeddingSerializer.DeserializeVector(bytes));
    }

    [Theory]
    [InlineData(float.NaN)]
    [InlineData(float.PositiveInfinity)]
    [InlineData(float.NegativeInfinity)]
    public void NonfiniteFloatingPayloadIsRejectedAtEveryBoundary(float value)
    {
        var vector = EmbeddingVector.FromFloat32([1f, 0f]);
        var bytes = EmbeddingSerializer.SerializeVector(vector);
        BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(20, 4), value);
        Assert.Throws<EmbeddingVectorFormatException>(() => EmbeddingSerializer.DeserializeVector(bytes));
        BinaryPrimitives.WriteSingleLittleEndian(vector.Data.AsSpan(0, 4), value);
        Assert.Throws<EmbeddingVectorFormatException>(() => vector.ToFloat32());
        Assert.Throws<EmbeddingVectorFormatException>(() => EmbeddingSerializer.SerializeVector(vector));
        Assert.Throws<EmbeddingVectorFormatException>(() => EmbeddingVectorMath.CosineSimilarity(vector, vector));
    }

    [Theory]
    [InlineData(0f)]
    [InlineData(-1f)]
    [InlineData(float.NaN)]
    [InlineData(float.PositiveInfinity)]
    public void InvalidScaleIsRejected(float scale)
    {
        var vector = EmbeddingVector.FromFloat32([1f, 0f], EmbeddingVectorFormat.Int8);
        var invalid = vector with { Quantization = vector.Quantization! with { Scale = scale } };
        Assert.Throws<EmbeddingVectorFormatException>(() => EmbeddingVectorMath.Validate(invalid));
        Assert.Throws<EmbeddingVectorFormatException>(() => invalid.ToFloat32());
    }

    [Fact]
    public void Float16OverflowIsRejectedInsteadOfWritingInfinity()
    {
        Assert.Throws<EmbeddingVectorFormatException>(() => EmbeddingVector.FromFloat32([70000f, 1f], EmbeddingVectorFormat.Float16));
        var finite = EmbeddingVector.FromFloat32([65504f, -65504f], EmbeddingVectorFormat.Float16);
        Assert.All(finite.ToFloat32(), value => Assert.True(float.IsFinite(value)));
        Assert.InRange(EmbeddingVectorMath.CosineSimilarity(finite, finite), .999999f, 1f);
    }

    [Fact]
    public void SchemeAndPaddingMustAgreeWithEncoding()
    {
        var vector = EmbeddingVector.FromFloat32([1f], EmbeddingVectorFormat.Int4);
        vector.Data[0] |= 0x70;
        Assert.Throws<EmbeddingVectorFormatException>(() => EmbeddingVectorMath.Validate(vector));
        var floating = EmbeddingVector.FromFloat32([1f]) with { Quantization = new EmbeddingQuantizationInfo { Scheme = EmbeddingQuantizationScheme.SymmetricPerVectorInt8V1, Scale = 1, InverseIntegerNorm = 1 } };
        Assert.Throws<EmbeddingVectorFormatException>(() => EmbeddingVectorMath.Validate(floating));
    }

    [Fact]
    public void BinaryLengthArithmeticCannotOverflow()
    {
        var bytes = EmbeddingSerializer.SerializeVector(EmbeddingVector.FromFloat32([1f]));
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(12, 4), int.MaxValue);
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(16, 4), int.MaxValue);
        Assert.Throws<EmbeddingSerializationException>(() => EmbeddingSerializer.DeserializeVector(bytes));
    }

    [Fact]
    public void ExtremeFiniteVectorsNormalizeAndScoreWithoutOverflow()
    {
        var values = new[] { float.MaxValue, float.MaxValue };
        var vector = EmbeddingVector.FromFloat32(values);
        Assert.InRange(EmbeddingVectorMath.CosineSimilarity(vector, vector), .999999f, 1f);
        EmbeddingVectorMath.NormalizeInPlace(values);
        Assert.All(values, value => Assert.InRange(value, .70f, .72f));
        var tiny = new[] { float.Epsilon, float.Epsilon };
        EmbeddingVectorMath.NormalizeInPlace(tiny);
        Assert.All(tiny, value => Assert.InRange(value, .70f, .72f));
    }

    [Theory]
    [InlineData(EmbeddingVectorFormat.Int8)]
    [InlineData(EmbeddingVectorFormat.Int4)]
    public void MalformedIntegerPayloadsAreRejectedForBothIntegerAndMixedScoring(EmbeddingVectorFormat format)
    {
        var valid = EmbeddingVector.FromFloat32([1f, -.5f, .25f], format);
        var invalidRange = valid with { Data = valid.Data.ToArray() };
        invalidRange.Data[0] = format == EmbeddingVectorFormat.Int8
            ? (byte)0x80
            : (byte)((invalidRange.Data[0] & 0xf0) | 0x08);
        var malformed = new[]
        {
            valid with { Quantization = valid.Quantization! with { InverseIntegerNorm = 1f } },
            valid with { Quantization = valid.Quantization! with { Scale = float.MaxValue } },
            valid with { Data = new byte[valid.Data.Length] },
            invalidRange
        };
        var floating = EmbeddingVector.FromFloat32([1f, -.5f, .25f]);
        foreach (var invalid in malformed)
        {
            Assert.Throws<EmbeddingVectorFormatException>(() => EmbeddingVectorMath.Validate(invalid));
            Assert.Throws<EmbeddingVectorFormatException>(() => invalid.ToFloat32());
            Assert.Throws<EmbeddingVectorFormatException>(() => invalid.ConvertTo(format));
            Assert.Throws<EmbeddingVectorFormatException>(() => EmbeddingSerializer.SerializeVector(invalid));
            Assert.Throws<EmbeddingVectorFormatException>(() => EmbeddingVectorMath.CosineSimilarity(invalid, valid));
            Assert.Throws<EmbeddingVectorFormatException>(() => EmbeddingVectorMath.CosineSimilarity(valid, invalid));
            Assert.Throws<EmbeddingVectorFormatException>(() => EmbeddingVectorMath.CosineSimilarity(invalid, floating));
            Assert.Throws<EmbeddingVectorFormatException>(() => EmbeddingVectorMath.CosineSimilarity(floating, invalid));

            // Modify an ordinary v1 wire payload as an external producer could.
            var bytes = EmbeddingSerializer.SerializeVector(valid);
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(20, 4), invalid.Quantization!.Scale);
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(24, 4), invalid.Quantization.InverseIntegerNorm);
            invalid.Data.CopyTo(bytes.AsSpan(28));
            Assert.Throws<EmbeddingVectorFormatException>(() => EmbeddingSerializer.DeserializeVector(bytes));
        }
    }

    [Theory]
    [InlineData(EmbeddingVectorFormat.Int8)]
    [InlineData(EmbeddingVectorFormat.Int4)]
    public void MaximumFiniteComponentsRemainFiniteAfterIntegerQuantization(EmbeddingVectorFormat format)
    {
        var vector = EmbeddingVector.FromFloat32([float.MaxValue, -float.MaxValue], format);
        EmbeddingVectorMath.Validate(vector);
        var decoded = EmbeddingSerializer.DeserializeVector(EmbeddingSerializer.SerializeVector(vector)).ToFloat32();
        Assert.All(decoded, value => Assert.True(float.IsFinite(value)));
        Assert.InRange(decoded[0] / float.MaxValue, .999999f, 1f);
        Assert.InRange(decoded[1] / -float.MaxValue, .999999f, 1f);
        Assert.InRange(EmbeddingVectorMath.CosineSimilarity(vector, vector), .999999f, 1f);
        Assert.InRange(EmbeddingVectorMath.CosineSimilarity(vector, EmbeddingVector.FromFloat32([1f, -1f])), .999999f, 1f);
    }
}
