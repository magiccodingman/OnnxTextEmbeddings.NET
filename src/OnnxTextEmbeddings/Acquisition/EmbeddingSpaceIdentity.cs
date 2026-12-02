using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;

namespace OnnxTextEmbeddings;

internal static class EmbeddingSpaceIdentity
{
    public const int Version = 2;
    public const string Prefix = "ote-space-v2:";

    public static string Create(
        string selectedModel,
        string selectedTokenizer,
        IEnumerable<(string Path, byte[] Sha256)> assets)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Append(hash, "OnnxTextEmbeddings|EmbeddingSpace|v2");
        Append(hash, selectedModel);
        Append(hash, selectedTokenizer);
        Append(hash, EmbeddingOnnxExecutor.ContractVersion);
        Append(hash, HuggingFaceEmbeddingTokenizer.InputPolicyVersion);
        foreach (var (path, contentHash) in assets)
        {
            Append(hash, path);
            hash.AppendData(contentHash);
        }
        return Prefix + Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    private static void Append(IncrementalHash hash, string value)
    {
        var bytes = Encoding.UTF8.GetBytes(value);
        Span<byte> length = stackalloc byte[sizeof(int)];
        BinaryPrimitives.WriteInt32LittleEndian(length, bytes.Length);
        hash.AppendData(length);
        hash.AppendData(bytes);
    }
}
