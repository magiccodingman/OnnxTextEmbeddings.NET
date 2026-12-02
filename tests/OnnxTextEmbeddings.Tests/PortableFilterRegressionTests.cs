using Microsoft.Data.Sqlite;
using OnnxTextEmbeddings.Testing;

namespace OnnxTextEmbeddings.Tests;

public sealed class PortableFilterRegressionTests
{
    [Fact]
    public async Task SqliteAndMemoryShareLiteralTextNumericAndNullSemantics()
    {
        await using var connection = new SqliteConnection("Data Source=:memory:");
        await connection.OpenAsync(TestContext.Current.CancellationToken);
        Assert.Equal(37, await PortableFilterConformance.VerifyAsync(connection, SearchFilterSqlDialect.Sqlite, TestContext.Current.CancellationToken));
    }

    [Theory]
    [InlineData(SearchFilterSqlDialect.Sqlite)]
    [InlineData(SearchFilterSqlDialect.PostgreSql)]
    [InlineData(SearchFilterSqlDialect.SqlServer)]
    public void LiteralWildcardsAreParametersNotPatternSyntax(SearchFilterSqlDialect dialect)
    {
        var compiled = SearchFilterSqlCompiler.Compile(SearchFilter.Contains("Title", "[ab]%_\\"), _ => "title", dialect);
        Assert.Equal("[ab]%_\\", Assert.Single(compiled.Parameters).Value);
        Assert.DoesNotContain(" LIKE ", compiled.Sql, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("[ab]", compiled.Sql, StringComparison.Ordinal);
    }

    [Fact]
    public void UnspecifiedDialectCannotSilentlyInheritTextCollation()
    {
        Assert.Throws<NotSupportedException>(() => SearchFilterSqlCompiler.Compile(SearchFilter.Equal("Title", "value"), _ => "title"));
        Assert.Throws<NotSupportedException>(() => SearchFilterSqlCompiler.Compile(SearchFilter.GreaterThan("Title", "value"), _ => "title", SearchFilterSqlDialect.Sqlite));
        Assert.Throws<NotSupportedException>(() => SearchFilterEvaluator.Matches(SearchFilter.GreaterThan("Title", "value"), new Dictionary<string, object?> { ["Title"] = "word" }));
    }
}
