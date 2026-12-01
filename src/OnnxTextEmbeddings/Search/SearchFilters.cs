using System.Globalization;

namespace OnnxTextEmbeddings;

public enum SearchComparisonOperator
{
    Equal = 1,
    NotEqual = 2,
    GreaterThan = 3,
    GreaterThanOrEqual = 4,
    LessThan = 5,
    LessThanOrEqual = 6
}

public enum SearchSetOperator
{
    In = 1,
    NotIn = 2
}

public enum SearchNullOperator
{
    IsNull = 1,
    IsNotNull = 2
}

public enum SearchStringOperator
{
    Contains = 1,
    StartsWith = 2,
    EndsWith = 3
}

public enum SearchLogicalOperator
{
    And = 1,
    Or = 2
}

/// <summary>
/// Portable pre/post-filter expression understood by the in-memory engine and translated into parameterized SQL by
/// database providers. Provider-specific escape hatches remain available for predicates outside this common subset.
/// </summary>
public abstract record SearchFilter
{
    public static SearchFilter Equal(string field, object? value) => new SearchComparisonFilter(field, SearchComparisonOperator.Equal, value);
    public static SearchFilter NotEqual(string field, object? value) => new SearchComparisonFilter(field, SearchComparisonOperator.NotEqual, value);
    public static SearchFilter GreaterThan(string field, object value) => new SearchComparisonFilter(field, SearchComparisonOperator.GreaterThan, value);
    public static SearchFilter GreaterThanOrEqual(string field, object value) => new SearchComparisonFilter(field, SearchComparisonOperator.GreaterThanOrEqual, value);
    public static SearchFilter LessThan(string field, object value) => new SearchComparisonFilter(field, SearchComparisonOperator.LessThan, value);
    public static SearchFilter LessThanOrEqual(string field, object value) => new SearchComparisonFilter(field, SearchComparisonOperator.LessThanOrEqual, value);
    public static SearchFilter In<T>(string field, IEnumerable<T> values) => new SearchSetFilter(field, SearchSetOperator.In, values.Cast<object?>().ToArray());
    public static SearchFilter NotIn<T>(string field, IEnumerable<T> values) => new SearchSetFilter(field, SearchSetOperator.NotIn, values.Cast<object?>().ToArray());
    public static SearchFilter IsNull(string field) => new SearchNullFilter(field, SearchNullOperator.IsNull);
    public static SearchFilter IsNotNull(string field) => new SearchNullFilter(field, SearchNullOperator.IsNotNull);
    public static SearchFilter Contains(string field, string value) => new SearchStringFilter(field, SearchStringOperator.Contains, value);
    public static SearchFilter StartsWith(string field, string value) => new SearchStringFilter(field, SearchStringOperator.StartsWith, value);
    public static SearchFilter EndsWith(string field, string value) => new SearchStringFilter(field, SearchStringOperator.EndsWith, value);

    public static SearchFilter And(params SearchFilter[] filters) => Logical(SearchLogicalOperator.And, filters);
    public static SearchFilter Or(params SearchFilter[] filters) => Logical(SearchLogicalOperator.Or, filters);
    public static SearchFilter Not(SearchFilter filter) => new SearchNotFilter(filter ?? throw new ArgumentNullException(nameof(filter)));

    public static SearchFilter? CombineAnd(SearchFilter? left, SearchFilter? right)
    {
        if (left is null) return right;
        if (right is null) return left;
        return And(left, right);
    }

    private static SearchFilter Logical(SearchLogicalOperator @operator, IReadOnlyList<SearchFilter> filters)
    {
        ArgumentNullException.ThrowIfNull(filters);
        if (filters.Count == 0)
            throw new ArgumentException("At least one filter is required.", nameof(filters));
        if (filters.Any(filter => filter is null))
            throw new ArgumentException("Filters cannot contain null values.", nameof(filters));
        return filters.Count == 1 ? filters[0] : new SearchLogicalFilter(@operator, filters.ToArray());
    }
}

public sealed record SearchComparisonFilter(string Field, SearchComparisonOperator Operator, object? Value) : SearchFilter;
public sealed record SearchSetFilter(string Field, SearchSetOperator Operator, IReadOnlyList<object?> Values) : SearchFilter;
public sealed record SearchNullFilter(string Field, SearchNullOperator Operator) : SearchFilter;
public sealed record SearchStringFilter(string Field, SearchStringOperator Operator, string Value) : SearchFilter;
public sealed record SearchLogicalFilter(SearchLogicalOperator Operator, IReadOnlyList<SearchFilter> Filters) : SearchFilter;
public sealed record SearchNotFilter(SearchFilter Inner) : SearchFilter;

public static class SearchFilterEvaluator
{
    public static bool Matches(SearchFilter? filter, IReadOnlyDictionary<string, object?> values)
    {
        ArgumentNullException.ThrowIfNull(values);
        return filter is null || Evaluate(filter, values);
    }

    private static bool Evaluate(SearchFilter filter, IReadOnlyDictionary<string, object?> values) => filter switch
    {
        SearchComparisonFilter comparison => Compare(comparison, Resolve(values, comparison.Field)),
        SearchSetFilter set => Set(set, Resolve(values, set.Field)),
        SearchNullFilter nullFilter => nullFilter.Operator == SearchNullOperator.IsNull
            ? Resolve(values, nullFilter.Field) is null
            : Resolve(values, nullFilter.Field) is not null,
        SearchStringFilter text => Text(text, Resolve(values, text.Field)),
        SearchLogicalFilter logical => logical.Operator == SearchLogicalOperator.And
            ? logical.Filters.All(item => Evaluate(item, values))
            : logical.Filters.Any(item => Evaluate(item, values)),
        SearchNotFilter not => !Evaluate(not.Inner, values),
        _ => throw new NotSupportedException($"Unsupported search filter type '{filter.GetType().Name}'.")
    };

    private static object? Resolve(IReadOnlyDictionary<string, object?> values, string field)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(field);
        if (!values.TryGetValue(field, out var value))
            throw new ArgumentException($"Search document does not define filter field '{field}'.", nameof(values));
        return value;
    }

    private static bool Compare(SearchComparisonFilter filter, object? actual)
    {
        if (filter.Operator == SearchComparisonOperator.Equal)
            return Equal(actual, filter.Value);
        if (filter.Operator == SearchComparisonOperator.NotEqual)
            return !Equal(actual, filter.Value);
        if (actual is null || filter.Value is null)
            return false;

        var comparison = CompareValues(actual, filter.Value);
        return filter.Operator switch
        {
            SearchComparisonOperator.GreaterThan => comparison > 0,
            SearchComparisonOperator.GreaterThanOrEqual => comparison >= 0,
            SearchComparisonOperator.LessThan => comparison < 0,
            SearchComparisonOperator.LessThanOrEqual => comparison <= 0,
            _ => throw new ArgumentOutOfRangeException(nameof(filter.Operator))
        };
    }

    private static bool Set(SearchSetFilter filter, object? actual)
    {
        var contains = filter.Values.Any(value => Equal(actual, value));
        return filter.Operator == SearchSetOperator.In ? contains : !contains;
    }

    private static bool Text(SearchStringFilter filter, object? actual)
    {
        if (actual is not string text)
            return false;
        return filter.Operator switch
        {
            SearchStringOperator.Contains => text.Contains(filter.Value, StringComparison.Ordinal),
            SearchStringOperator.StartsWith => text.StartsWith(filter.Value, StringComparison.Ordinal),
            SearchStringOperator.EndsWith => text.EndsWith(filter.Value, StringComparison.Ordinal),
            _ => throw new ArgumentOutOfRangeException(nameof(filter.Operator))
        };
    }

    private static bool Equal(object? left, object? right)
    {
        if (left is string leftText && right is string rightText)
            return string.Equals(leftText, rightText, StringComparison.Ordinal);
        if (left is not null && right is not null && IsNumber(left) && IsNumber(right))
            return CompareNumbers(left, right) == 0;
        return Equals(left, right);
    }

    private static int CompareValues(object left, object right)
    {
        if (left is string || right is string)
            throw new NotSupportedException("Portable filters do not define culture-independent string ordering. Use a provider-specific predicate for string ranges.");
        if (IsNumber(left) && IsNumber(right))
            return CompareNumbers(left, right);
        if (left.GetType() == right.GetType() && left is IComparable comparable)
            return comparable.CompareTo(right);
        throw new ArgumentException($"Search filter values '{left.GetType().Name}' and '{right.GetType().Name}' are not compatible.");
    }

    private static bool IsNumber(object value) => value is byte or sbyte or short or ushort or int or uint or long or ulong or decimal or float or double;

    private static int CompareNumbers(object left, object right)
    {
        // Integral/decimal values compare without narrowing to the CLR type on one side. Floating values retain
        // floating semantics; mapped database columns must use the corresponding numeric kind/precision.
        if (left is float or double || right is float or double)
        {
            var a = Convert.ToDouble(left, CultureInfo.InvariantCulture);
            var b = Convert.ToDouble(right, CultureInfo.InvariantCulture);
            if (!double.IsFinite(a) || !double.IsFinite(b))
                throw new ArgumentException("Portable numeric filter values must be finite.");
            return a.CompareTo(b);
        }
        return Convert.ToDecimal(left, CultureInfo.InvariantCulture).CompareTo(Convert.ToDecimal(right, CultureInfo.InvariantCulture));
    }
}

public sealed record SearchFilterSqlParameter(string Name, object? Value);
public sealed record CompiledSearchFilter(string Sql, IReadOnlyList<SearchFilterSqlParameter> Parameters);

/// <summary>SQL syntax needed to preserve portable literal-text semantics.</summary>
public enum SearchFilterSqlDialect
{
    /// <summary>Only numeric/null predicates. Text requires an explicit supported dialect.</summary>
    Unspecified = 0,
    Sqlite = 1,
    PostgreSql = 2,
    SqlServer = 3
}

/// <summary>
/// Parameterized predicate compiler. Text equality and literal substring operations are ordinal and case-sensitive;
/// providers explicitly select binary comparisons instead of inheriting database collation or LIKE wildcard rules.
/// Atomic predicates are two-valued, including under NOT. Map each logical field to the same data type in memory and
/// the database. String ordering and culture-aware matching belong in a provider-specific predicate.
/// </summary>
public static class SearchFilterSqlCompiler
{
    public static CompiledSearchFilter Compile(SearchFilter? filter, Func<string, string> resolveField) =>
        Compile(filter, resolveField, SearchFilterSqlDialect.Unspecified);

    public static CompiledSearchFilter Compile(SearchFilter? filter, Func<string, string> resolveField, SearchFilterSqlDialect dialect)
    {
        ArgumentNullException.ThrowIfNull(resolveField);
        if (!Enum.IsDefined(dialect)) throw new ArgumentOutOfRangeException(nameof(dialect));
        if (filter is null)
            return new CompiledSearchFilter(string.Empty, Array.Empty<SearchFilterSqlParameter>());
        var parameters = new List<SearchFilterSqlParameter>();
        return new CompiledSearchFilter(CompileCore(filter, resolveField, parameters, dialect), parameters);
    }

    private static string CompileCore(SearchFilter filter, Func<string, string> resolveField,
        List<SearchFilterSqlParameter> parameters, SearchFilterSqlDialect dialect) => filter switch
    {
        SearchComparisonFilter comparison => CompileComparison(comparison, resolveField, parameters, dialect),
        SearchSetFilter set => CompileSet(set, resolveField, parameters, dialect),
        SearchNullFilter nullFilter => $"{resolveField(nullFilter.Field)} IS {(nullFilter.Operator == SearchNullOperator.IsNull ? "NULL" : "NOT NULL")}",
        SearchStringFilter text => CompileString(text, resolveField, parameters, dialect),
        SearchLogicalFilter logical => "(" + string.Join(logical.Operator == SearchLogicalOperator.And ? " AND " : " OR ",
            logical.Filters.Select(item => CompileCore(item, resolveField, parameters, dialect))) + ")",
        SearchNotFilter not => $"NOT ({CompileCore(not.Inner, resolveField, parameters, dialect)})",
        _ => throw new NotSupportedException($"Unsupported search filter type '{filter.GetType().Name}'.")
    };

    private static string CompileComparison(SearchComparisonFilter filter, Func<string, string> resolveField,
        List<SearchFilterSqlParameter> parameters, SearchFilterSqlDialect dialect)
    {
        var field = resolveField(filter.Field);
        if (filter.Value is null)
            return filter.Operator switch
            {
                SearchComparisonOperator.Equal => $"{field} IS NULL",
                SearchComparisonOperator.NotEqual => $"{field} IS NOT NULL",
                _ => "1 = 0"
            };
        var parameter = "@" + Add(parameters, filter.Value);
        if (filter.Value is string)
        {
            if (filter.Operator is not (SearchComparisonOperator.Equal or SearchComparisonOperator.NotEqual))
                throw new NotSupportedException("Portable filters do not define string ordering. Use a provider-specific predicate for string ranges.");
            var equality = TextEquals(TextExpression(field, dialect), parameter, dialect);
            return filter.Operator == SearchComparisonOperator.Equal
                ? $"({field} IS NOT NULL AND {equality})"
                : $"({field} IS NULL OR NOT ({equality}))";
        }
        return filter.Operator switch
        {
            SearchComparisonOperator.Equal => $"({field} IS NOT NULL AND {field} = {parameter})",
            SearchComparisonOperator.NotEqual => $"({field} IS NULL OR {field} <> {parameter})",
            SearchComparisonOperator.GreaterThan => $"({field} IS NOT NULL AND {field} > {parameter})",
            SearchComparisonOperator.GreaterThanOrEqual => $"({field} IS NOT NULL AND {field} >= {parameter})",
            SearchComparisonOperator.LessThan => $"({field} IS NOT NULL AND {field} < {parameter})",
            SearchComparisonOperator.LessThanOrEqual => $"({field} IS NOT NULL AND {field} <= {parameter})",
            _ => throw new ArgumentOutOfRangeException(nameof(filter.Operator))
        };
    }

    private static string CompileSet(SearchSetFilter filter, Func<string, string> resolveField,
        List<SearchFilterSqlParameter> parameters, SearchFilterSqlDialect dialect)
    {
        ArgumentNullException.ThrowIfNull(filter.Values);
        if (filter.Values.Count == 0)
            return filter.Operator == SearchSetOperator.In ? "1 = 0" : "1 = 1";
        var matches = filter.Values.Select(value => CompileComparison(
            new SearchComparisonFilter(filter.Field, SearchComparisonOperator.Equal, value), resolveField, parameters, dialect));
        var sql = "(" + string.Join(" OR ", matches) + ")";
        return filter.Operator == SearchSetOperator.In ? sql : $"NOT {sql}";
    }

    private static string CompileString(SearchStringFilter filter, Func<string, string> resolveField,
        List<SearchFilterSqlParameter> parameters, SearchFilterSqlDialect dialect)
    {
        var field = resolveField(filter.Field);
        var text = TextExpression(field, dialect);
        var parameter = "@" + Add(parameters, filter.Value);
        if (filter.Value.Length == 0) return $"{field} IS NOT NULL";
        var predicate = (dialect, filter.Operator) switch
        {
            (SearchFilterSqlDialect.Sqlite, SearchStringOperator.Contains) => $"instr({text}, {parameter}) > 0",
            (SearchFilterSqlDialect.Sqlite, SearchStringOperator.StartsWith) => TextEquals($"substr({text}, 1, length({parameter})) COLLATE BINARY", parameter, dialect),
            (SearchFilterSqlDialect.Sqlite, SearchStringOperator.EndsWith) => TextEquals($"substr({text}, -length({parameter})) COLLATE BINARY", parameter, dialect),
            (SearchFilterSqlDialect.PostgreSql, SearchStringOperator.Contains) => $"strpos({text}, {parameter}) > 0",
            (SearchFilterSqlDialect.PostgreSql, SearchStringOperator.StartsWith) => TextEquals($"left({text}, char_length({parameter})) COLLATE \"C\"", parameter, dialect),
            (SearchFilterSqlDialect.PostgreSql, SearchStringOperator.EndsWith) => TextEquals($"right({text}, char_length({parameter})) COLLATE \"C\"", parameter, dialect),
            (SearchFilterSqlDialect.SqlServer, SearchStringOperator.Contains) => $"CHARINDEX(CONVERT(nvarchar(max), {parameter}) COLLATE Latin1_General_100_BIN2, {text}) > 0",
            (SearchFilterSqlDialect.SqlServer, SearchStringOperator.StartsWith) => TextEquals($"LEFT({text}, DATALENGTH(CONVERT(nvarchar(max), {parameter})) / 2)", parameter, dialect),
            (SearchFilterSqlDialect.SqlServer, SearchStringOperator.EndsWith) => TextEquals($"RIGHT({text}, DATALENGTH(CONVERT(nvarchar(max), {parameter})) / 2)", parameter, dialect),
            _ => throw new ArgumentOutOfRangeException(nameof(filter.Operator))
        };
        return $"({field} IS NOT NULL AND {predicate})";
    }

    private static string TextExpression(string field, SearchFilterSqlDialect dialect) => dialect switch
    {
        SearchFilterSqlDialect.Sqlite => $"CAST({field} AS TEXT) COLLATE BINARY",
        SearchFilterSqlDialect.PostgreSql => $"CAST({field} AS text) COLLATE \"C\"",
        SearchFilterSqlDialect.SqlServer => $"CONVERT(nvarchar(max), {field}) COLLATE Latin1_General_100_BIN2",
        _ => throw new NotSupportedException("Compiling a portable text filter requires an explicit SQL dialect.")
    };

    private static string TextEquals(string text, string parameter, SearchFilterSqlDialect dialect) => dialect == SearchFilterSqlDialect.SqlServer
        ? $"({text} = CONVERT(nvarchar(max), {parameter}) COLLATE Latin1_General_100_BIN2 AND DATALENGTH({text}) = DATALENGTH(CONVERT(nvarchar(max), {parameter})))"
        : $"{text} = {parameter}";

    private static string Add(List<SearchFilterSqlParameter> parameters, object? value)
    {
        if (value is float f && !float.IsFinite(f) || value is double d && !double.IsFinite(d))
            throw new ArgumentException("Portable numeric filter values must be finite.");
        if (value is string text && text.Contains('\0'))
            throw new ArgumentException("Portable text filter values cannot contain NUL.");
        var name = $"ote_filter_{parameters.Count}";
        parameters.Add(new SearchFilterSqlParameter(name, value));
        return name;
    }
}
