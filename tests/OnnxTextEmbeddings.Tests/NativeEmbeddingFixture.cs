using Microsoft.Extensions.Logging.Abstractions;
using OnnxModelRuntime;
using EmbeddingRuntime = OnnxModelRuntime.OnnxModelRuntime<OnnxTextEmbeddings.TokenizedModelInput, float[]>;

namespace OnnxTextEmbeddings.Tests;

/// <summary>Valid tiny ONNX constants and native tokenizer files; no model download or Python is needed by tests.</summary>
internal sealed class NativeEmbeddingFixture : IDisposable
{
    public const string ModelA = "CAg6kwEKQxISc2VudGVuY2VfZW1iZWRkaW5nIghDb25zdGFudCojCgV2YWx1ZSoXCAEIAhABIggAAIA/AAAAAEIFdmFsdWWgAQQSAUFaIwoJaW5wdXRfaWRzEhYKFAgHEhAKAggBCgoSCHNlcXVlbmNlYiQKEnNlbnRlbmNlX2VtYmVkZGluZxIOCgwIARIICgIIAQoCCAJCBAoAEA0=";
    public const string ModelB = "CAg6kwEKQxISc2VudGVuY2VfZW1iZWRkaW5nIghDb25zdGFudCojCgV2YWx1ZSoXCAEIAhABIggAAAAAAACAP0IFdmFsdWWgAQQSAUJaIwoJaW5wdXRfaWRzEhYKFAgHEhAKAggBCgoSCHNlcXVlbmNlYiQKEnNlbnRlbmNlX2VtYmVkZGluZxIOCgwIARIICgIIAQoCCAJCBAoAEA0=";
    public const string TokenStates = "CAg6swEKVRISc2VudGVuY2VfZW1iZWRkaW5nIghDb25zdGFudCo1CgV2YWx1ZSopCAEIAwgCEAEiGAAAgD8AAAAAAAAgQQAAIEEAAAAAAAAAQEIFdmFsdWWgAQQSC1Rva2VuU3RhdGVzWiMKCWlucHV0X2lkcxIWChQIBxIQCgIIAQoKEghzZXF1ZW5jZWIoChJzZW50ZW5jZV9lbWJlZGRpbmcSEgoQCAESDAoCCAEKAggDCgIIAkIECgAQDQ==";
    public const string BadBatch = "CAg6ogEKSxISc2VudGVuY2VfZW1iZWRkaW5nIghDb25zdGFudCorCgV2YWx1ZSofCAIIAhABIhAAAIA/AAAAAAAAAAAAAIA/QgV2YWx1ZaABBBIIQmFkQmF0Y2haIwoJaW5wdXRfaWRzEhYKFAgHEhAKAggBCgoSCHNlcXVlbmNlYiQKEnNlbnRlbmNlX2VtYmVkZGluZxIOCgwIARIICgIIAgoCCAJCBAoAEA0=";

    public NativeEmbeddingFixture(string truncation = "null", string padding = "null", bool specialTokens = false)
    {
        Root = System.IO.Directory.CreateTempSubdirectory("ote-native-regression-").FullName;
        Directory = System.IO.Path.Combine(Root, "model");
        System.IO.Directory.CreateDirectory(Directory);
        File.WriteAllBytes(System.IO.Path.Combine(Directory, "model_a.onnx"), Convert.FromBase64String(ModelA));
        File.WriteAllBytes(System.IO.Path.Combine(Directory, "model_b.onnx"), Convert.FromBase64String(ModelB));
        File.WriteAllText(TokenizerPath, CreateTokenizer(truncation, padding, specialTokens));
        File.WriteAllText(System.IO.Path.Combine(Directory, "config.json"), "{\"max_position_embeddings\":128}");
    }

    public string Root { get; }
    public string Directory { get; }
    public string TokenizerPath => System.IO.Path.Combine(Directory, "tokenizer.json");

    public OwnedService CreateService(
        string model = "model_a.onnx",
        Func<ModelSnapshot, EmbeddingOnnxExecutor, EmbeddingRuntime>? runtimeFactory = null) =>
        new(this, model, runtimeFactory);

    public void Dispose() => System.IO.Directory.Delete(Root, recursive: true);

    public static string CreateTokenizer(string truncation, string padding, bool specialTokens)
    {
        var processor = specialTokens
            ? "{\"type\":\"BertProcessing\",\"sep\":[\"[SEP]\",13],\"cls\":[\"[CLS]\",12]}"
            : "null";
        return $$"""
            {
              "version":"1.0","truncation":{{truncation}},"padding":{{padding}},
              "added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},
              "post_processor":{{processor}},"decoder":null,
              "model":{"type":"WordLevel","vocab":{
                "[UNK]":0,"alpha":1,"beta":2,"gamma":3,"delta":4,"epsilon":5,"zeta":6,
                "eta":7,"theta":8,"iota":9,"kappa":10,"validation":11,"[CLS]":12,"[SEP]":13
              },"unk_token":"[UNK]"}
            }
            """;
    }

    internal sealed class OwnedService : IAsyncDisposable
    {
        private readonly HttpClient http = new();
        private readonly EmbeddingArtifactManager artifacts;

        public OwnedService(NativeEmbeddingFixture fixture, string model, Func<ModelSnapshot, EmbeddingOnnxExecutor, EmbeddingRuntime>? runtimeFactory)
        {
            Options = new OnnxTextEmbeddingsOptions { DocumentChunkMaxTokens = 64, QueryMaxTokens = 64 };
            Options.Model.UseLocalDirectory(fixture.Directory);
            Options.Model.ModelFile = model;
            Options.Cache.Directory = System.IO.Path.Combine(fixture.Root, "cache");
            Options.Inference.ThreadsPerModel = 1;
            Options.Inference.ConcurrentRequestsPerModel = 1;
            artifacts = new EmbeddingArtifactManager(http, Options);
            Service = new TextEmbeddingService(Options, artifacts, NullLogger<TextEmbeddingService>.Instance, runtimeFactory);
        }

        public OnnxTextEmbeddingsOptions Options { get; }
        public TextEmbeddingService Service { get; }

        public async ValueTask DisposeAsync()
        {
            try { await Service.DisposeAsync(); }
            finally { artifacts.Dispose(); http.Dispose(); }
        }
    }
}
