using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Runtime.CompilerServices;
using System.Text.Json.Serialization;

namespace Jxai.Core;

public abstract class ObservableModel : INotifyPropertyChanged
{
    public event PropertyChangedEventHandler? PropertyChanged;
    protected void Changed([CallerMemberName] string? name = null) =>
        PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));
    protected void Set<T>(ref T field, T value, [CallerMemberName] string? name = null)
    {
        if (EqualityComparer<T>.Default.Equals(field, value)) return;
        field = value;
        Changed(name);
    }
}

public sealed class ChatMessage : ObservableModel
{
    private string content = "";
    private string reasoning = "";
    public string Role { get; set; } = "user";
    public string Content { get => content; set => Set(ref content, value); }
    public string Reasoning { get => reasoning; set => Set(ref reasoning, value); }
    [JsonIgnore] public string Label => Role == "user" ? "YOU" : "JXAI";
}

public sealed class ChatSession : ObservableModel
{
    private string title = "New conversation";
    public Guid Id { get; set; } = Guid.NewGuid();
    public string Title { get => title; set => Set(ref title, value); }
    public DateTimeOffset UpdatedAt { get; set; } = DateTimeOffset.UtcNow;
    public ObservableCollection<ChatMessage> Messages { get; set; } = [];
}

public sealed class StudioSettings
{
    public string Endpoint { get; set; } = "http://127.0.0.1:8001";
    public string Theme { get; set; } = "Default";
    public string ModelPath { get; set; } = "";
    public string SystemPrompt { get; set; } = "You are a helpful, precise assistant.";
    public double Temperature { get; set; } = 0.7;
    public int MaxTokens { get; set; } = 1024;
    public int Threads { get; set; }
    public bool RememberApiKey { get; set; }
    public bool StopEngineOnExit { get; set; } = true;
    public int WindowWidth { get; set; } = 1280;
    public int WindowHeight { get; set; } = 860;
}

public sealed class StudioState
{
    public int Version { get; set; } = 1;
    public StudioSettings Settings { get; set; } = new();
    public Guid? ActiveSessionId { get; set; }
    public ObservableCollection<ChatSession> Sessions { get; set; } = [];
}

public sealed record ModelInfo(string Id, string Path, bool Loaded);
public sealed record StreamDelta(string Content, string Reasoning, int? CompletionTokens = null);
public sealed record HealthSnapshot(string Model, string Architecture, string Cpu, string Simd,
    int Cores, double TotalRamGb, double AvailableRamGb, int ActiveSlots, int QueuedRequests,
    int RamExperts, int DiskExperts, double CacheHitPercent, bool GpuCompute, string RawJson);
