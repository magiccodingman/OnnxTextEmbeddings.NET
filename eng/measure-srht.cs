// .NET 10 file-based app. Run from the repository root:
// dotnet run --file eng/measure-srht.cs -c Release -p:UseLocalStackDependencies=true
// The friend assembly name permits measuring the numeric transform without the public serialization wrapper.
#:property AssemblyName=OnnxTextEmbeddings.Tests
#:property TieredCompilation=false
#:project ../src/OnnxTextEmbeddings/OnnxTextEmbeddings.csproj

using System.Buffers.Binary;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using OnnxTextEmbeddings;

var cases = new[] { (384, 128), (768, 256), (1024, 512), (2048, 512), (2048, 1024) };
var random = new Random(77392);
var results = new List<ProbeResult>();
var comparisons = 0;
foreach (var (sourceDimensions, outputDimensions) in cases)
{
    var inputs = Enumerable.Range(0, 64).Select(_ => Enumerable.Range(0, sourceDimensions)
        .Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray()).ToArray();
    var setup = Stopwatch.StartNew();
    Cached(inputs[0], outputDimensions);
    setup.Stop();
    foreach (var input in inputs)
    {
        if (!Uncached(input, outputDimensions).Select(BitConverter.SingleToInt32Bits)
            .SequenceEqual(Cached(input, outputDimensions).Select(BitConverter.SingleToInt32Bits)))
            throw new InvalidOperationException($"SRHT-v1 bit mismatch for {sourceDimensions}->{outputDimensions}.");
        comparisons++;
    }
    for (var i = 0; i < 128; i++)
    {
        GC.KeepAlive(Uncached(inputs[i % inputs.Length], outputDimensions));
        GC.KeepAlive(Cached(inputs[i % inputs.Length], outputDimensions));
    }
    var baseline = new List<Measurement>();
    var cached = new List<Measurement>();
    for (var batch = 0; batch < 5; batch++)
    {
        if (batch % 2 == 0)
        {
            baseline.Add(Measure(inputs, outputDimensions, useCache: false));
            cached.Add(Measure(inputs, outputDimensions, useCache: true));
        }
        else
        {
            cached.Add(Measure(inputs, outputDimensions, useCache: true));
            baseline.Add(Measure(inputs, outputDimensions, useCache: false));
        }
    }
    var oldMedian = baseline.Select(value => value.MicrosecondsPerCall).Order().ElementAt(2);
    var newMedian = cached.Select(value => value.MicrosecondsPerCall).Order().ElementAt(2);
    results.Add(new ProbeResult(sourceDimensions, outputDimensions, setup.Elapsed.TotalMilliseconds,
        inputs.Length, oldMedian, newMedian, baseline, cached));
}
// Write the small, explicit report schema without reflection-based serialization so this helper
// remains compatible with the repository's trimming and native-AOT analyzers. Reporting happens
// after every measurement and does not contribute to the recorded per-call allocation or timing.
using var report = new MemoryStream();
using (var writer = new Utf8JsonWriter(report, new JsonWriterOptions { Indented = true }))
{
    writer.WriteStartObject();
    writer.WriteString("description", "Warm numeric SRHT-v1 only: frozen pre-cache algorithm versus production bounded plan cache, including cache lookup. No ONNX inference, public serialization wrapper, or retrieval quality measured. First-call time includes JIT/setup and may reuse an already cached source dimension.");
    writer.WriteString("runtime", RuntimeInformation.FrameworkDescription);
    writer.WriteString("os", RuntimeInformation.OSDescription);
    writer.WriteString("architecture", RuntimeInformation.ProcessArchitecture.ToString());
    writer.WriteNumber("processor_count", Environment.ProcessorCount);
    writer.WriteString("measured_utc", DateTimeOffset.UtcNow);
    writer.WriteString("baseline_commit", "7d8082b81a053323d20166d9030a773c8ebc7707");
    writer.WriteString("production_assembly_version", typeof(EmbeddingDimensionReduction).Assembly.GetName().Version?.ToString());
    writer.WriteNumber("exact_comparisons", comparisons);
    writer.WriteStartArray("results");
    foreach (var result in results)
    {
        writer.WriteStartObject();
        writer.WriteNumber("source_dimensions", result.SourceDimensions);
        writer.WriteNumber("output_dimensions", result.OutputDimensions);
        writer.WriteNumber("first_production_call_ms", result.FirstProductionCallMilliseconds);
        writer.WriteNumber("exact_equal_vectors", result.ExactEqualVectors);
        writer.WriteNumber("calls_per_batch", 200);
        writer.WriteNumber("batches", result.Baseline.Count);
        writer.WriteNumber("uncached_median_us", result.UncachedMedianMicroseconds);
        writer.WriteNumber("production_cache_median_us", result.CachedMedianMicroseconds);
        writer.WriteNumber("relative_speedup", result.UncachedMedianMicroseconds / result.CachedMedianMicroseconds);
        writer.WriteNumber("uncached_bytes_per_call", result.Baseline[0].AllocatedBytesPerCall);
        writer.WriteNumber("production_cache_bytes_per_call", result.Production[0].AllocatedBytesPerCall);
        WriteMeasurements(writer, "baseline_batches", result.Baseline);
        WriteMeasurements(writer, "production_batches", result.Production);
        writer.WriteEndObject();
    }
    writer.WriteEndArray();
    writer.WriteEndObject();
}
Console.WriteLine(Encoding.UTF8.GetString(report.ToArray()));

static void WriteMeasurements(Utf8JsonWriter writer, string name, IReadOnlyList<Measurement> measurements)
{
    writer.WriteStartArray(name);
    foreach (var measurement in measurements)
    {
        writer.WriteStartObject();
        writer.WriteNumber("MicrosecondsPerCall", measurement.MicrosecondsPerCall);
        writer.WriteNumber("AllocatedBytesPerCall", measurement.AllocatedBytesPerCall);
        writer.WriteEndObject();
    }
    writer.WriteEndArray();
}

static float[] Cached(float[] input, int outputDimensions) =>
    EmbeddingDimensionReduction.Reduce(input, outputDimensions, EmbeddingDimensionReductionStrategy.SrhtV1);

static Measurement Measure(float[][] inputs, int outputDimensions, bool useCache)
{
    GC.Collect();
    GC.WaitForPendingFinalizers();
    GC.Collect();
    const int count = 200;
    var before = GC.GetAllocatedBytesForCurrentThread();
    var timer = Stopwatch.StartNew();
    float checksum = 0;
    for (var i = 0; i < count; i++)
    {
        var output = useCache ? Cached(inputs[i % inputs.Length], outputDimensions) : Uncached(inputs[i % inputs.Length], outputDimensions);
        checksum += output[0];
    }
    timer.Stop();
    GC.KeepAlive(checksum);
    return new Measurement(timer.Elapsed.TotalMicroseconds / count,
        (GC.GetAllocatedBytesForCurrentThread() - before) / (double)count);
}

// Numerical baseline frozen from 7d8082b81a053323d20166d9030a773c8ebc7707.
static float[] Uncached(float[] source, int outputDimensions)
{
    var dimensions = source.Length;
    var paddedDimensions = 1;
    while (paddedDimensions < dimensions) paddedDimensions <<= 1;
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
    for (var i = 0; i < work.Length; i++) work[i] *= normalization;
    var coordinates = Enumerable.Range(0, paddedDimensions)
        .Select(index => new Coordinate(index, Hash("coordinate", dimensions, index)))
        .OrderBy(value => value.Key).ThenBy(value => value.Index).Take(outputDimensions).ToArray();
    var output = new float[outputDimensions];
    for (var i = 0; i < output.Length; i++) output[i] = (float)work[coordinates[i].Index];
    double sum = 0;
    foreach (var value in output) sum += value * value;
    if (sum <= 0) throw new InvalidOperationException("Cannot normalize a zero vector.");
    var inverse = (float)(1.0 / Math.Sqrt(sum));
    for (var i = 0; i < output.Length; i++) output[i] *= inverse;
    return output;
}

static ulong Hash(string domain, int dimensions, int index) =>
    BinaryPrimitives.ReadUInt64LittleEndian(SHA256.HashData(
        Encoding.UTF8.GetBytes($"OnnxTextEmbeddings|SRHT-v1|{domain}|{dimensions}|{index}")));

readonly record struct Coordinate(int Index, ulong Key);
readonly record struct Measurement(double MicrosecondsPerCall, double AllocatedBytesPerCall);
readonly record struct ProbeResult(
    int SourceDimensions,
    int OutputDimensions,
    double FirstProductionCallMilliseconds,
    int ExactEqualVectors,
    double UncachedMedianMicroseconds,
    double CachedMedianMicroseconds,
    IReadOnlyList<Measurement> Baseline,
    IReadOnlyList<Measurement> Production);
