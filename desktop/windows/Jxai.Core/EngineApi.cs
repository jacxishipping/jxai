using System.Net.Http.Headers;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;

namespace Jxai.Core;

public sealed class EngineApi : IDisposable
{
    private readonly HttpClient client;
    public Uri Endpoint { get; }
    private readonly string apiKey;
    public EngineApi(string endpoint, string apiKey = "", HttpMessageHandler? handler = null)
    {
        Endpoint = NormalizeEndpoint(endpoint);
        this.apiKey = apiKey;
        client = new HttpClient(handler ?? new HttpClientHandler { AllowAutoRedirect = false })
        { BaseAddress = Endpoint, Timeout = Timeout.InfiniteTimeSpan };
    }

    public static Uri NormalizeEndpoint(string value)
    {
        if (!Uri.TryCreate(value.Trim(), UriKind.Absolute, out var uri) ||
            (uri.Scheme != "https" && uri.Scheme != "http") ||
            !string.IsNullOrEmpty(uri.UserInfo) || !string.IsNullOrEmpty(uri.Query) ||
            !string.IsNullOrEmpty(uri.Fragment) ||
            (uri.AbsolutePath.TrimEnd('/') is not "" and not "/v1"))
            throw new ArgumentException("Enter an engine URL such as http://127.0.0.1:8001 (no credentials, query, or custom path).");
        if (uri.Scheme == "http" && !uri.IsLoopback)
            throw new ArgumentException("Remote engines require HTTPS. Plain HTTP is allowed only on loopback.");
        return new Uri(uri.GetLeftPart(UriPartial.Authority) + "/");
    }

    private HttpRequestMessage Request(HttpMethod method, string path, object? body = null)
    {
        var request = new HttpRequestMessage(method, path);
        if (!string.IsNullOrWhiteSpace(apiKey))
            request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);
        if (body is not null) request.Content = new StringContent(JsonSerializer.Serialize(body), Encoding.UTF8, "application/json");
        return request;
    }

    private static async Task EnsureSuccessAsync(HttpResponseMessage response, CancellationToken cancellationToken)
    {
        if (response.IsSuccessStatusCode) return;
        var text = await response.Content.ReadAsStringAsync(cancellationToken);
        if (text.Length > 1200) text = text[..1200];
        throw new HttpRequestException($"Engine returned {(int)response.StatusCode}: {text}", null, response.StatusCode);
    }

    public async Task<HealthSnapshot> GetHealthAsync(CancellationToken cancellationToken)
    {
        using var request = Request(HttpMethod.Get, "health");
        using var response = await client.SendAsync(request, cancellationToken);
        await EnsureSuccessAsync(response, cancellationToken);
        var raw = await response.Content.ReadAsStringAsync(cancellationToken);
        using var document = JsonDocument.Parse(raw);
        var root = document.RootElement;
        if (root.ValueKind != JsonValueKind.Object || string.IsNullOrWhiteSpace(Text(root, "architecture")) || root.TryGetProperty("ollama_connected", out _))
            throw new InvalidDataException("The health endpoint does not identify a native JXAI engine. Check the server URL and port.");
        var hardware = Object(root, "hardware");
        var tiers = Object(root, "tiers");
        var hits = Number(tiers, "cache_hits");
        var misses = Number(tiers, "cache_misses");
        return new HealthSnapshot(Text(root, "model_name", Text(root, "model", "Connected engine")),
            Text(root, "architecture", "Unknown"), Text(hardware, "cpu_brand", "Not reported"),
            Text(hardware, "simd_backend", "Not reported"), (int)Number(hardware, "logical_cores"),
            Number(hardware, "total_ram_bytes") / (1024 * 1024 * 1024.0),
            Number(hardware, "avail_ram_bytes") / (1024 * 1024 * 1024.0),
            (int)Number(root, "active_slots"), (int)Number(root, "queued_requests"),
            (int)Number(tiers, "ram_experts"), (int)Number(tiers, "disk_experts"),
            hits + misses > 0 ? hits * 100 / (hits + misses) : 0,
            hardware.ValueKind == JsonValueKind.Object && hardware.TryGetProperty("gpu_compute", out var gpu) && gpu.ValueKind == JsonValueKind.True,
            raw);
    }

    public async Task<IReadOnlyList<ModelInfo>> GetModelsAsync(CancellationToken cancellationToken)
    {
        using var request = Request(HttpMethod.Get, "v1/models");
        using var response = await client.SendAsync(request, cancellationToken);
        await EnsureSuccessAsync(response, cancellationToken);
        using var document = JsonDocument.Parse(await response.Content.ReadAsStringAsync(cancellationToken));
        if (!document.RootElement.TryGetProperty("data", out var models) || models.ValueKind != JsonValueKind.Array)
            throw new JsonException("The engine model list is missing its data array.");
        return models.EnumerateArray().Select(model => new ModelInfo(Text(model, "id"),
            Text(model, "path"), Object(model, "active").ValueKind == JsonValueKind.True ||
            Object(model, "loaded").ValueKind == JsonValueKind.True)).ToArray();
    }

    public async Task LoadModelAsync(string path, CancellationToken cancellationToken)
    {
        if (string.IsNullOrWhiteSpace(path) || Path.IsPathRooted(path) || path.Split('/', '\\').Contains(".."))
            throw new ArgumentException("Hot-loading requires a model path inside the engine directory. For external files, stop and restart the local engine with Browse GGUF.");
        using var request = Request(HttpMethod.Post, "v1/models/load", new { model_path = path });
        using var response = await client.SendAsync(request, cancellationToken);
        await EnsureSuccessAsync(response, cancellationToken);
    }

    public async IAsyncEnumerable<StreamDelta> StreamAsync(IEnumerable<ChatMessage> messages,
        StudioSettings settings, string model, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var conversation = new List<object>();
        if (!string.IsNullOrWhiteSpace(settings.SystemPrompt))
            conversation.Add(new { role = "system", content = settings.SystemPrompt });
        conversation.AddRange(messages.Where(message => !string.IsNullOrWhiteSpace(message.Content))
            .Select(message => (object)new { role = message.Role, content = message.Content }));
        using var request = Request(HttpMethod.Post, "v1/chat/completions", new
        { model, messages = conversation, stream = true, temperature = settings.Temperature, max_tokens = settings.MaxTokens });
        request.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("text/event-stream"));
        using var response = await client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancellationToken);
        await EnsureSuccessAsync(response, cancellationToken);
        if (!string.Equals(response.Content.Headers.ContentType?.MediaType, "text/event-stream", StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("The engine did not return an SSE stream.");
        using var stream = await response.Content.ReadAsStreamAsync(cancellationToken);
        using var reader = new StreamReader(stream, Encoding.UTF8);
        var eventData = new StringBuilder();
        var completed = false;
        while (await reader.ReadLineAsync(cancellationToken) is { } line)
        {
            if (line.Length != 0)
            {
                if (line.StartsWith("data:", StringComparison.Ordinal))
                {
                    if (eventData.Length != 0) eventData.Append('\n');
                    eventData.Append(line[5..].TrimStart(' '));
                    if (eventData.Length > 4 * 1024 * 1024) throw new InvalidDataException("An engine event exceeded 4 MB.");
                }
                continue;
            }
            if (eventData.Length == 0) continue;
            var data = eventData.ToString();
            eventData.Clear();
            if (data == "[DONE]") { completed = true; break; }
            using var document = JsonDocument.Parse(data);
            var root = document.RootElement;
            if (root.TryGetProperty("error", out var error)) throw new InvalidDataException(error.ToString());
            int? tokens = null;
            var usage = Object(root, "usage");
            if (usage.ValueKind == JsonValueKind.Object && usage.TryGetProperty("completion_tokens", out var count) && count.TryGetInt32(out var number))
                tokens = number;
            if (root.TryGetProperty("choices", out var choices) && choices.ValueKind == JsonValueKind.Array && choices.GetArrayLength() > 0)
            {
                var delta = Object(choices[0], "delta");
                yield return new StreamDelta(Text(delta, "content"), Text(delta, "reasoning_content"), tokens);
            }
            else if (tokens.HasValue) yield return new StreamDelta("", "", tokens);
        }
        if (!completed) throw new EndOfStreamException("The engine disconnected before completing its response. Partial text has been kept.");
    }

    private static JsonElement Object(JsonElement element, string name) =>
        element.ValueKind == JsonValueKind.Object && element.TryGetProperty(name, out var value) ? value : default;
    private static string Text(JsonElement element, string name, string fallback = "") =>
        element.ValueKind == JsonValueKind.Object && element.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.String
            ? value.GetString() ?? fallback : fallback;
    private static double Number(JsonElement element, string name) =>
        element.ValueKind == JsonValueKind.Object && element.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.Number && value.TryGetDouble(out var number) ? number : 0;
    public void Dispose() => client.Dispose();
}
