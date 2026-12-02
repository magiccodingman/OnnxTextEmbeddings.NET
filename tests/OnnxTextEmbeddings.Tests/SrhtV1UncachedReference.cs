using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;

namespace OnnxTextEmbeddings.Tests;

/// <summary>
/// Frozen pre-cache SRHT-v1 numerical contract from 7d8082b81a053323d20166d9030a773c8ebc7707.
/// Kept independent of production plans and normalization so compatibility tests catch arithmetic drift.
/// </summary>
internal static class SrhtV1UncachedReference
{
    internal static float[] Reduce(ReadOnlySpan<float> source, int outputDimensions)
    {
        var dimensions = source.Length;
        var paddedDimensions = 1;
        while (paddedDimensions < dimensions)
            paddedDimensions <<= 1;
        var work = new double[paddedDimensions];
        for (var i = 0; i < dimensions; i++)
            work[i] = source[i] * ((Hash("sign", dimensions, i) & 1UL) == 0 ? 1 : -1);

        for (var width = 1; width < work.Length; width <<= 1)
        {
            var block = width << 1;
            for (var start = 0; start < work.Length; start += block)
            {
                for (var offset = 0; offset < width; offset++)
                {
                    var left = work[start + offset];
                    var right = work[start + offset + width];
                    work[start + offset] = left + right;
                    work[start + offset + width] = left - right;
                }
            }
        }

        var normalization = 1.0 / Math.Sqrt(paddedDimensions);
        for (var i = 0; i < work.Length; i++)
            work[i] *= normalization;
        var coordinates = Enumerable.Range(0, paddedDimensions)
            .Select(index => new Coordinate(index, Hash("coordinate", dimensions, index)))
            .OrderBy(x => x.Key)
            .ThenBy(x => x.Index)
            .Take(outputDimensions)
            .ToArray();
        var result = new float[outputDimensions];
        for (var i = 0; i < result.Length; i++)
            result[i] = (float)work[coordinates[i].Index];

        double sum = 0;
        foreach (var value in result)
            sum += value * value;
        if (sum <= 0)
            throw new EmbeddingVectorFormatException("Cannot normalize a zero vector.");
        var inverse = (float)(1.0 / Math.Sqrt(sum));
        for (var i = 0; i < result.Length; i++)
            result[i] *= inverse;
        return result;
    }

    private static ulong Hash(string domain, int dimensions, int index) =>
        BinaryPrimitives.ReadUInt64LittleEndian(SHA256.HashData(
            Encoding.UTF8.GetBytes($"OnnxTextEmbeddings|SRHT-v1|{domain}|{dimensions}|{index}")));

    private readonly record struct Coordinate(int Index, ulong Key);
}
