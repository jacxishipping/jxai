using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using Jxai.Core;

var tests = new List<(string Name, Func<Task> Run)>();
void Check(bool value, string message = "Assertion failed") { if (!value) throw new Exception(message); }
async Task ThrowsAsync<TException>(Func<Task> action) where TException : Exception
{
    try { await action(); } catch (TException) { return; }
    throw new Exception("Expected " + typeof(TException).Name);
}
HttpResponseMessage Json(string body) => new(HttpStatusCode.OK) { Content = new StringContent(body, Encoding.UTF8, "application/json") };
HttpResponseMessage Events(string body) => new(HttpStatusCode.OK)
{
    Content = new StreamContent(new FragmentedStream(Encoding.UTF8.GetBytes(body)))
    { Headers = { ContentType = new MediaTypeHeaderValue("text/event-stream") } }
};
async Task<List<StreamDelta>> CollectAsync(EngineApi api, CancellationToken token = default)
{
    var result = new List<StreamDelta>();
    await foreach (var delta in api.StreamAsync([new ChatMessage { Content = "Hello" }], new StudioSettings(), "test", token)) result.Add(delta);
    return result;
}

tests.Add(("Normalize loopback and /v1 suffix", () =>
{
    Check(EngineApi.NormalizeEndpoint(" http://127.0.0.1:8001/v1/ ").ToString() == "http://127.0.0.1:8001/");
    Check(EngineApi.NormalizeEndpoint("https://engine.example.com/").Scheme == "https");
    Check(EngineApi.NormalizeEndpoint("http://[::1]:8001").IsLoopback);
    return Task.CompletedTask;
}));
foreach (var endpoint in new[] { "http://example.com", "http://127.0.0.1.evil.test", "file:///C:/", "https://user:password@example.com", "https://example.com?secret=x", "https://example.com#fragment", "https://example.com/other", "not a url" })
    tests.Add(("Reject unsafe endpoint " + endpoint, () => ThrowsAsync<ArgumentException>(() => { EngineApi.NormalizeEndpoint(endpoint); return Task.CompletedTask; })));

tests.Add(("Stream fragmented UTF-8, reasoning, multiline SSE, usage and DONE", async () =>
{
    var payload = ": keepalive\r\nevent: message\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\r\n\r\n" +
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Think\"}}]}\n\n" +
        "data: {\"choices\":\n" + "data: [{\"delta\":{\"content\":\"\\u4e16\\u754c\"}}]}\n\n" +
        "data: {\"usage\":{\"completion_tokens\":12}}\n\ndata: [DONE]\n\n";
    using var api = new EngineApi("http://127.0.0.1:8001", handler: new FakeHandler((_, _) => Task.FromResult(Events(payload))));
    var deltas = await CollectAsync(api);
    Check(string.Concat(deltas.Select(delta => delta.Content)) == "Hello \u4e16\u754c");
    Check(string.Concat(deltas.Select(delta => delta.Reasoning)) == "Think");
    Check(deltas.Last().CompletionTokens == 12);
}));
tests.Add(("Send conversation, system prompt, model, sampler and Bearer auth", async () =>
{
    var observed = false;
    using var api = new EngineApi("https://engine.example.com/v1", "secret-test", new FakeHandler(async (request, token) =>
    {
        Check(request.RequestUri?.AbsoluteUri == "https://engine.example.com/v1/chat/completions");
        Check(request.Headers.Authorization?.ToString() == "Bearer secret-test");
        Check(request.Content?.Headers.ContentLength > 0, "The native engine requires Content-Length, not chunked request bodies.");
        using var document = JsonDocument.Parse(await request.Content!.ReadAsStringAsync(token));
        var root = document.RootElement;
        Check(root.GetProperty("model").GetString() == "chosen");
        Check(root.GetProperty("max_tokens").GetInt32() == 42);
        Check(root.GetProperty("temperature").GetDouble() == 0.3);
        var messages = root.GetProperty("messages");
        Check(messages.GetArrayLength() == 3);
        Check(messages[0].GetProperty("role").GetString() == "system");
        Check(messages[1].GetProperty("role").GetString() == "user");
        Check(messages[2].GetProperty("content").GetString() == "Previous answer");
        observed = true;
        return Events("data: [DONE]\n\n");
    }));
    await foreach (var _ in api.StreamAsync([new ChatMessage { Content = "Question" }, new ChatMessage { Role = "assistant", Content = "Previous answer" }, new ChatMessage { Role = "assistant" }],
        new StudioSettings { SystemPrompt = "Be helpful", MaxTokens = 42, Temperature = 0.3 }, "chosen", default)) { }
    Check(observed);
}));
tests.Add(("Surface HTTP authentication error", async () =>
{
    using var api = new EngineApi("http://127.0.0.1", handler: new FakeHandler((_, _) => Task.FromResult(new HttpResponseMessage(HttpStatusCode.Unauthorized) { Content = new StringContent("key required") })));
    await ThrowsAsync<HttpRequestException>(() => CollectAsync(api));
}));
tests.Add(("Reject JSON masquerading as a stream", async () =>
{
    using var api = new EngineApi("http://127.0.0.1", handler: new FakeHandler((_, _) => Task.FromResult(Json("{}"))));
    await ThrowsAsync<InvalidDataException>(() => CollectAsync(api));
}));
tests.Add(("Detect truncated stream instead of claiming completion", async () =>
{
    using var api = new EngineApi("http://127.0.0.1", handler: new FakeHandler((_, _) => Task.FromResult(Events("data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n"))));
    await ThrowsAsync<EndOfStreamException>(() => CollectAsync(api));
}));
tests.Add(("Surface malformed SSE JSON", async () =>
{
    using var api = new EngineApi("http://127.0.0.1", handler: new FakeHandler((_, _) => Task.FromResult(Events("data: not-json\n\n"))));
    await ThrowsAsync<JsonException>(() => CollectAsync(api));
}));
tests.Add(("Surface engine error events", async () =>
{
    using var api = new EngineApi("http://127.0.0.1", handler: new FakeHandler((_, _) => Task.FromResult(Events("data: {\"error\":\"model unavailable\"}\n\n"))));
    await ThrowsAsync<InvalidDataException>(() => CollectAsync(api));
}));
tests.Add(("Propagate cancellation", async () =>
{
    using var cancellation = new CancellationTokenSource();
    cancellation.Cancel();
    using var api = new EngineApi("http://127.0.0.1", handler: new FakeHandler(async (_, token) => { await Task.Delay(100, token); return Events(""); }));
    await ThrowsAsync<OperationCanceledException>(() => CollectAsync(api, cancellation.Token));
}));
tests.Add(("Read native health and actual cache statistics", async () =>
{
    using var api = new EngineApi("http://127.0.0.1", handler: new FakeHandler((_, _) => Task.FromResult(Json("""
        {"status":"ok","model_name":"Qwen","architecture":"qwen2","active_slots":2,"queued_requests":3,
        "hardware":{"cpu_brand":"Test CPU","logical_cores":16,"simd_backend":"avx2","total_ram_bytes":8589934592,"avail_ram_bytes":4294967296,"gpu_compute":false},
        "tiers":{"cache_hits":75,"cache_misses":25,"ram_experts":12,"disk_experts":6}}
        """))));
    var health = await api.GetHealthAsync(default);
    Check(health.Model == "Qwen" && health.Cores == 16 && health.TotalRamGb == 8 && health.AvailableRamGb == 4);
    Check(health.CacheHitPercent == 75 && health.ActiveSlots == 2 && health.QueuedRequests == 3 && !health.GpuCompute);
}));
tests.Add(("Handle optional health telemetry without invented numbers", async () =>
{
    using var api = new EngineApi("http://127.0.0.1", handler: new FakeHandler((_, _) => Task.FromResult(Json("{\"status\":\"ok\",\"architecture\":\"test\",\"hardware\":{\"total_ram_bytes\":\"unavailable\"}}"))));
    var health = await api.GetHealthAsync(default);
    Check(health.TotalRamGb == 0 && health.Cpu == "Not reported" && !health.GpuCompute);
}));
tests.Add(("Reject unrelated health endpoints and the optional Ollama gateway", async () =>
{
    foreach (var response in new[] { "{}", "{\"architecture\":\"proxy\",\"ollama_connected\":true}" })
    {
        using var api = new EngineApi("http://127.0.0.1", handler: new FakeHandler((_, _) => Task.FromResult(Json(response))));
        await ThrowsAsync<InvalidDataException>(() => api.GetHealthAsync(default));
    }
}));
tests.Add(("Recognize native active and external loaded models", async () =>
{
    using var api = new EngineApi("http://127.0.0.1", handler: new FakeHandler((_, _) => Task.FromResult(Json("{\"data\":[{\"id\":\"native\",\"active\":true},{\"id\":\"other\",\"loaded\":true},{\"id\":\"unloaded\",\"path\":\"models/test.gguf\"}]}"))));
    var models = await api.GetModelsAsync(default);
    Check(models.Count == 3 && models[0].Loaded && models[1].Loaded && !models[2].Loaded);
}));
tests.Add(("Hot-load only contained model paths", async () =>
{
    var sent = false;
    using var api = new EngineApi("http://127.0.0.1", handler: new FakeHandler(async (request, token) =>
    {
        Check(request.RequestUri!.AbsolutePath == "/v1/models/load");
        Check((await request.Content!.ReadAsStringAsync(token)).Contains("models/model.gguf"));
        sent = true;
        return Json("{}");
    }));
    await api.LoadModelAsync("models/model.gguf", default);
    Check(sent);
    await ThrowsAsync<ArgumentException>(() => api.LoadModelAsync("../outside.gguf", default));
    await ThrowsAsync<ArgumentException>(() => api.LoadModelAsync("/outside.gguf", default));
}));
tests.Add(("Round-trip state atomically and export Markdown", async () =>
{
    var directory = Path.Combine(Path.GetTempPath(), "jxai-test-" + Guid.NewGuid().ToString("N"));
    try
    {
        var store = new StateStore(directory);
        var state = new StudioState { Settings = new StudioSettings { Theme = "Dark", MaxTokens = 512 } };
        var session = new ChatSession { Title = "Test conversation" };
        session.Messages.Add(new ChatMessage { Content = "A question" });
        session.Messages.Add(new ChatMessage { Role = "assistant", Content = "An answer", Reasoning = "Some reasoning" });
        state.Sessions.Add(session);
        state.ActiveSessionId = session.Id;
        await Task.WhenAll(Enumerable.Range(0, 5).Select(_ => store.SaveAsync(state)));
        var restored = await store.LoadAsync();
        Check(restored.Settings.Theme == "Dark" && restored.Sessions[0].Messages[1].Reasoning == "Some reasoning");
        Check(restored.ActiveSessionId == session.Id && !File.Exists(Path.Combine(directory, "studio.json.tmp")));
        var markdown = StateStore.ExportMarkdown(restored.Sessions[0]);
        Check(markdown.Contains("## You") && markdown.Contains("## JXAI") && markdown.Contains("Some reasoning"));
        using var saved = JsonDocument.Parse(await File.ReadAllTextAsync(Path.Combine(directory, "studio.json")));
        Check(!saved.RootElement.GetProperty("Settings").TryGetProperty("ApiKey", out _));
    }
    finally { Directory.Delete(directory, true); }
}));
tests.Add(("Preserve corrupt settings in recovery backup", async () =>
{
    var directory = Path.Combine(Path.GetTempPath(), "jxai-test-" + Guid.NewGuid().ToString("N"));
    Directory.CreateDirectory(directory);
    try
    {
        await File.WriteAllTextAsync(Path.Combine(directory, "studio.json"), "{broken");
        var store = new StateStore(directory);
        var state = await store.LoadAsync();
        Check(state.Sessions.Count == 0 && store.RecoveryNotice is not null);
        Check(Directory.GetFiles(directory, "studio.json.recovery-*").Length == 1);
    }
    finally { Directory.Delete(directory, true); }
}));
tests.Add(("Import legacy conversations without altering the source", async () =>
{
    var directory = Path.Combine(Path.GetTempPath(), "jxai-test-" + Guid.NewGuid().ToString("N"));
    Directory.CreateDirectory(directory);
    try
    {
        var legacy = Path.Combine(directory, "legacy.json");
        const string original = "{\"slots\":{\"0\":[{\"role\":\"user\",\"content\":\"Preserve me\"},{\"role\":\"assistant\",\"content\":\"Saved answer\",\"reasoning\":\"Saved thought\"}]}}";
        await File.WriteAllTextAsync(legacy, original);
        var state = await new StateStore(Path.Combine(directory, "new")).LoadAsync(legacy);
        Check(state.Sessions[0].Messages[1].Reasoning == "Saved thought");
        Check(await File.ReadAllTextAsync(legacy) == original);
    }
    finally { Directory.Delete(directory, true); }
}));

var failures = 0;
foreach (var test in tests)
{
    try { await test.Run(); Console.WriteLine("PASS " + test.Name); }
    catch (Exception error) { failures++; Console.Error.WriteLine("FAIL " + test.Name + ": " + error); }
}
Console.WriteLine($"{tests.Count - failures}/{tests.Count} Studio core tests passed.");
return failures == 0 ? 0 : 1;

sealed class FakeHandler(Func<HttpRequestMessage, CancellationToken, Task<HttpResponseMessage>> respond) : HttpMessageHandler
{
    protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken) => respond(request, cancellationToken);
}

sealed class FragmentedStream(byte[] bytes) : Stream
{
    private int position;
    public override bool CanRead => true;
    public override bool CanSeek => false;
    public override bool CanWrite => false;
    public override long Length => bytes.Length;
    public override long Position { get => position; set => throw new NotSupportedException(); }
    public override int Read(byte[] buffer, int offset, int count)
    {
        if (position == bytes.Length || count == 0) return 0;
        buffer[offset] = bytes[position++];
        return 1;
    }
    public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (position == bytes.Length || buffer.Length == 0) return ValueTask.FromResult(0);
        buffer.Span[0] = bytes[position++];
        return ValueTask.FromResult(1);
    }
    public override void Flush() { }
    public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
    public override void SetLength(long value) => throw new NotSupportedException();
    public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
}
