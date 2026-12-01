using Microsoft.Data.Sqlite;
using OnnxTextEmbeddings.SqliteVec;

namespace OnnxTextEmbeddings.Tests;

public sealed class SqliteFieldSelectionRegressionTests
{
    [Theory]
    [InlineData(SqliteVecStorageKind.Float32)]
    [InlineData(SqliteVecStorageKind.Int8)]
    public async Task EmptyAndDisabledFieldsNeverBecomeUnrestrictedCandidates(SqliteVecStorageKind storage)
    {
        var token = TestContext.Current.CancellationToken;
        await using var connection = new SqliteConnection("Data Source=:memory:");
        connection.LoadOnnxTextEmbeddingsSqliteVec();
        await connection.OpenAsync(token);
        var stub = new NoEmbeddingService();
        var semantic = new SqliteVecSemanticSearch(new SemanticSearchService(stub, new OnnxTextEmbeddingsOptions()));
        var lexical = new SqliteFts5LexicalSearch();
        var advanced = new SqliteVecAdvancedSearch(stub, semantic, lexical);
        var vectorType = storage == SqliteVecStorageKind.Int8 ? "int8[2]" : "float[2]";
        await ExecuteAsync(connection, $"CREATE VIRTUAL TABLE candidates USING vec0(item_id text, field_name text, fingerprint text, embedding {vectorType} distance_metric=cosine, +record_json text, tenant_id integer)", token);
        await ExecuteAsync(connection, "CREATE VIRTUAL TABLE lexical USING fts5(item_id UNINDEXED, tenant_id UNINDEXED, body)", token);
        foreach (var (item, tenant) in new[] { ("first", 1), ("second", 1), ("private", 2) })
        {
            var embedding = Embedding();
            await using var insert = connection.CreateCommand();
            var constructor = storage == SqliteVecStorageKind.Int8 ? "vec_int8" : "vec_f32";
            insert.CommandText = $"INSERT INTO candidates(item_id, field_name, fingerprint, embedding, record_json, tenant_id) VALUES(@item, 'content', 'test-space', {constructor}(@vector), @json, @tenant); INSERT INTO lexical(item_id, tenant_id, body) VALUES(@item, @tenant, 'hello world')";
            insert.Parameters.AddWithValue("@item", item);
            insert.Parameters.AddWithValue("@tenant", tenant);
            insert.Parameters.AddWithValue("@json", EmbeddingSerializer.SerializeJson(embedding));
            insert.Parameters.Add("@vector", SqliteType.Blob).Value = embedding.Vector.ConvertTo(storage == SqliteVecStorageKind.Int8 ? EmbeddingVectorFormat.Int8 : EmbeddingVectorFormat.Float32).Data;
            await insert.ExecuteNonQueryAsync(token);
        }
        var mapping = new SqliteVecCandidateQuery
        {
            Table = "candidates", ItemKeyColumn = "item_id", FieldNameColumn = "field_name",
            FingerprintColumn = "fingerprint", VectorColumn = "embedding", RecordJsonColumn = "record_json",
            StorageKind = storage, Filter = SearchFilter.Equal("tenant", 1),
            FilterColumns = new Dictionary<string, string> { ["tenant"] = "tenant_id" }
        };
        var lexicalMapping = new SqliteFts5Query
        {
            Table = "lexical", ItemKeyColumn = "item_id", ColumnOrder = ["item_id", "tenant_id", "body"],
            Fields = [new SqliteFts5Field("body", "body")], Filter = SearchFilter.Equal("tenant", 1),
            FilterColumns = new Dictionary<string, string> { ["tenant"] = "tenant_id" }
        };
        var query = new QueryEmbedding { Vector = EmbeddingVector.FromFloat32([1f, 0f]), Identity = Identity(), SourceTokenCount = 1, InputTokenCount = 1 };
        var options = new DatabaseSemanticSearchOptions { Top = 5, CandidateCount = 10 };
        var normal = await semantic.SearchAsync<string>(connection, query, mapping, options, cancellationToken: token);
        Assert.Equal(2, normal.Results.Count);
        Assert.DoesNotContain(normal.Results, item => item.Item == "private");

        foreach (var where in new string?[] { null, "1 = 1" })
        {
            var empty = await semantic.SearchAsync<string>(connection, query, mapping with { IncludeFields = [], AdditionalWhereSql = where }, options, cancellationToken: token);
            Assert.Empty(empty.Results);
        }
        var plan = new SqliteVecSearchPlan { Semantic = mapping, Lexical = lexicalMapping };
        var disabled = SearchQuery.Create("hello").Semantic(SearchFieldWeight.Create("content", 0));
        Assert.Empty(await advanced.SearchAsync<string>(connection, disabled, plan, cancellationToken: token));
        var defaultFields = SearchQuery.Create("hello").Semantic();
        Assert.Empty(await advanced.SearchAsync<string>(connection, defaultFields, plan with { Semantic = mapping with { IncludeFields = [] } }, query, cancellationToken: token));

        var noLexical = await lexical.SearchAsync<string>(connection, "hello", lexicalMapping, [SearchFieldWeight.Create("body", 0)], cancellationToken: token);
        Assert.Empty(noLexical.Results);
        var mixed = SearchQuery.Create("hello").Semantic(SearchFieldWeight.Create("content", 0)).Lexical(SearchFieldWeight.Create("body", 1));
        var mixedResults = await advanced.SearchAsync<string>(connection, mixed, plan, cancellationToken: token);
        Assert.Equal(2, mixedResults.Count);
        Assert.All(mixedResults, item => Assert.Equal(SearchRetrievalKind.Lexical, Assert.Single(item.Contributions).Kind));
        Assert.DoesNotContain(mixedResults, item => item.Item == "private");
        Assert.Equal(0, stub.Calls);
    }

    private static async Task ExecuteAsync(SqliteConnection connection, string sql, CancellationToken token)
    {
        await using var command = connection.CreateCommand();
        command.CommandText = sql;
        await command.ExecuteNonQueryAsync(token);
    }

    private static EmbeddingIdentity Identity() => new() { ModelId = "test", SourceRevision = "1", EmbeddingSpaceFingerprint = "test-space", IsNormalized = true };
    private static TextEmbedding Embedding() => new()
    {
        Identity = Identity(), Vector = EmbeddingVector.FromFloat32([1f, 0f]), Text = "hi",
        Source = new EmbeddingSource { DocumentTokenCount = 1, CharacterRange = new Utf16TextRange(0, 2), TokenRange = new TokenRange(0, 1), TokenCount = 1, TokenCapacity = 8 },
        Chunk = new EmbeddingChunkInfo { Index = 0, Count = 1, BoundaryKind = ChunkBoundaryKind.WholeDocument, InputTokenCount = 1 }
    };

    private sealed class NoEmbeddingService : ITextEmbeddingService
    {
        public int Calls { get; private set; }
        public EmbeddingServiceStatus Status => new(EmbeddingServiceState.Ready);
        public ModelRuntimeInfo? ModelInfo => null;
        public Task WaitUntilReadyAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public Task<bool> UpdateModelAsync(CancellationToken cancellationToken = default) => Task.FromResult(false);
        public Task<int> CountTokensAsync(string text, CancellationToken cancellationToken = default) => throw new NotSupportedException();
        public Task<QueryTokenCount> CountQueryTokensAsync(string query, CancellationToken cancellationToken = default) => throw new NotSupportedException();
        public Task<IReadOnlyList<TextEmbedding>> EmbedAsync(string text, CancellationToken cancellationToken = default) => throw new NotSupportedException();
        public Task<IReadOnlyList<TextEmbedding>> EmbedDocumentAsync(string text, CancellationToken cancellationToken = default) => throw new NotSupportedException();
        public Task<QueryEmbedding> EmbedQueryAsync(string query, CancellationToken cancellationToken = default)
        {
            Calls++;
            throw new InvalidOperationException("Disabled semantic fields must not load or invoke a model.");
        }
        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }
}
