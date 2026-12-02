using System.Data;
using System.Data.Common;

namespace OnnxTextEmbeddings.Testing;

/// <summary>The same observable fixture is executed in SQLite, PostgreSQL and SQL Server integration jobs.</summary>
public static class PortableFilterConformance
{
    public static async Task<int> VerifyAsync(DbConnection connection, SearchFilterSqlDialect dialect, CancellationToken cancellationToken = default)
    {
        (SearchFilter Filter, object? Actual, bool Expected)[] cases =
        [
            (SearchFilter.Equal("value", "ALPHA"), "alpha", false),
            (SearchFilter.Equal("value", "alpha"), "alpha", true),
            (SearchFilter.Equal("value", "Ä"), "ä", false),
            (SearchFilter.Equal("value", "x"), "x ", false),
            (SearchFilter.NotEqual("value", "x"), "x ", true),
            (SearchFilter.Equal("value", 1), 1L, true),
            (SearchFilter.Equal("value", 1L), 1, true),
            (SearchFilter.GreaterThan("value", 1), 2L, true),
            (SearchFilter.LessThanOrEqual("value", 2L), 2, true),
            (SearchFilter.Contains("value", "Ä"), "ä", false),
            (SearchFilter.Contains("value", "[ab]"), "literal [ab] value", true),
            (SearchFilter.Contains("value", "[ab]"), "a", false),
            (SearchFilter.Contains("value", "%_\\"), "literal %_\\ value", true),
            (SearchFilter.StartsWith("value", "%_"), "%_literal", true),
            (SearchFilter.StartsWith("value", "%_"), "anything", false),
            (SearchFilter.EndsWith("value", "\\"), "path\\", true),
            (SearchFilter.EndsWith("value", " "), "trailing ", true),
            (SearchFilter.EndsWith("value", "x"), "x ", false),
            (SearchFilter.Contains("value", "😀"), "a😀b", true),
            (SearchFilter.StartsWith("value", "😀"), "😀b", true),
            (SearchFilter.EndsWith("value", "😀"), "b😀", true),
            (SearchFilter.Contains("value", ""), "", true),
            (SearchFilter.StartsWith("value", ""), "hello", true),
            (SearchFilter.EndsWith("value", ""), "hello", true),
            (SearchFilter.Contains("value", ""), null, false),
            (SearchFilter.Not(SearchFilter.Contains("value", "x")), null, true),
            (SearchFilter.Equal("value", null), null, true),
            (SearchFilter.Equal("value", "x"), null, false),
            (SearchFilter.NotEqual("value", "x"), null, true),
            (SearchFilter.IsNotNull("value"), "", true),
            (SearchFilter.In("value", new string?[] { "x", null }), null, true),
            (SearchFilter.NotIn("value", new string?[] { "x", null }), null, false),
            (SearchFilter.In("value", new[] { "x" }), "x ", false),
            (SearchFilter.NotIn("value", new[] { "x" }), "x ", true),
            (SearchFilter.In("value", Array.Empty<string>()), null, false),
            (SearchFilter.NotIn("value", Array.Empty<string>()), null, true),
            (SearchFilter.Not(SearchFilter.Or(SearchFilter.Equal("value", "x"), SearchFilter.IsNull("value"))), "y", true)
        ];

        for (var index = 0; index < cases.Length; index++)
        {
            var (filter, actual, expected) = cases[index];
            var inMemory = SearchFilterEvaluator.Matches(filter, new Dictionary<string, object?> { ["value"] = actual });
            var column = dialect == SearchFilterSqlDialect.SqlServer ? "[value]" : "\"value\"";
            var compiled = SearchFilterSqlCompiler.Compile(filter, _ => column, dialect);
            var actualExpression = "@actual";
            if (actual is string)
                actualExpression += dialect switch
                {
                    SearchFilterSqlDialect.Sqlite => " COLLATE NOCASE",
                    SearchFilterSqlDialect.SqlServer => " COLLATE Latin1_General_100_CI_AS",
                    _ => string.Empty
                };
            await using var command = connection.CreateCommand();
            command.CommandText = $"SELECT CASE WHEN {compiled.Sql} THEN 1 ELSE 0 END FROM (SELECT {actualExpression} AS {column}) AS fixture";
            Add(command, "actual", actual);
            foreach (var parameter in compiled.Parameters) Add(command, parameter.Name, parameter.Value);
            var database = Convert.ToInt32(await command.ExecuteScalarAsync(cancellationToken).ConfigureAwait(false)) == 1;
            if (inMemory != expected || database != expected)
                throw new InvalidOperationException($"Filter conformance case {index} failed for {dialect}: {filter}; actual={actual ?? "NULL"}; expected={expected}; in-memory={inMemory}; database={database}.");
        }
        return cases.Length;
    }

    private static void Add(DbCommand command, string name, object? value)
    {
        var parameter = command.CreateParameter();
        parameter.ParameterName = "@" + name;
        parameter.Value = value ?? DBNull.Value;
        parameter.DbType = value switch
        {
            int => DbType.Int32,
            long => DbType.Int64,
            _ => DbType.String
        };
        command.Parameters.Add(parameter);
    }
}
