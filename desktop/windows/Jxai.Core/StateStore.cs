using System.Text;
using System.Text.Json;

namespace Jxai.Core;

public sealed class StateStore(string directory)
{
    private readonly SemaphoreSlim gate = new(1, 1);
    private readonly string path = Path.Combine(directory, "studio.json");
    private static readonly JsonSerializerOptions Options = new() { WriteIndented = true, PropertyNameCaseInsensitive = true };
    public string? RecoveryNotice { get; private set; }

    public async Task<StudioState> LoadAsync(string? legacyPath = null)
    {
        if (File.Exists(path))
        {
            try
            {
                var state = JsonSerializer.Deserialize<StudioState>(await File.ReadAllTextAsync(path), Options)
                    ?? throw new JsonException("Empty settings.");
                if (state.Version != 1 || state.Settings is null || state.Sessions is null)
                    throw new JsonException("Unsupported settings format.");
                return state;
            }
            catch (Exception error) when (error is JsonException or IOException)
            {
                var backup = path + ".recovery-" + DateTime.UtcNow.ToString("yyyyMMddHHmmssfff");
                File.Copy(path, backup, false);
                RecoveryNotice = "Unreadable settings were preserved in " + backup;
            }
        }
        var fresh = new StudioState();
        if (legacyPath is not null && File.Exists(legacyPath))
        {
            try
            {
                using var document = JsonDocument.Parse(await File.ReadAllTextAsync(legacyPath));
                if (document.RootElement.TryGetProperty("slots", out var slots))
                    foreach (var slot in slots.EnumerateObject())
                    {
                        var session = new ChatSession { Title = "Imported conversation " + slot.Name };
                        foreach (var message in slot.Value.EnumerateArray())
                        {
                            var role = message.GetProperty("role").GetString() ?? "assistant";
                            if (role is not "user" and not "assistant") continue;
                            session.Messages.Add(new ChatMessage { Role = role,
                                Content = message.GetProperty("content").GetString() ?? "",
                                Reasoning = message.TryGetProperty("reasoning", out var reasoning) ? reasoning.GetString() ?? "" : "" });
                        }
                        if (session.Messages.Count > 0) fresh.Sessions.Add(session);
                    }
                RecoveryNotice ??= "Legacy conversations were imported. The original file was not changed.";
            }
            catch (Exception error) when (error is JsonException or IOException or InvalidOperationException or KeyNotFoundException)
            { RecoveryNotice = "Legacy conversations could not be imported; the original file was left untouched."; }
        }
        return fresh;
    }

    public async Task SaveAsync(StudioState state)
    {
        var json = JsonSerializer.Serialize(state, Options);
        await gate.WaitAsync();
        try
        {
            Directory.CreateDirectory(directory);
            var temporary = path + ".tmp";
            await File.WriteAllTextAsync(temporary, json, new UTF8Encoding(false));
            File.Move(temporary, path, true);
        }
        finally { gate.Release(); }
    }

    public static string ExportMarkdown(ChatSession session)
    {
        var result = new StringBuilder("# " + session.Title.Replace("\r", " ").Replace("\n", " ") + "\n\n");
        foreach (var message in session.Messages)
        {
            result.Append("## ").Append(message.Role == "user" ? "You" : "JXAI").Append("\n\n");
            if (!string.IsNullOrWhiteSpace(message.Reasoning))
                result.Append("<details><summary>Reasoning</summary>\n\n").Append(message.Reasoning).Append("\n\n</details>\n\n");
            result.Append(message.Content).Append("\n\n");
        }
        return result.ToString();
    }
}
