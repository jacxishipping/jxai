using System.Diagnostics;

namespace Jxai.Core;

public sealed class EngineProcess : IDisposable
{
    private Process? process;
    public event Action<string>? LogReceived;
    public bool IsRunning => process is { HasExited: false };
    public string? ExecutablePath { get; } = FindExecutable();
    public string RootDirectory => ExecutablePath is null ? AppContext.BaseDirectory : FindRoot(Path.GetDirectoryName(ExecutablePath)!);

    public static string? FindExecutable()
    {
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        for (var depth = 0; directory is not null && depth < 8; depth++, directory = directory.Parent)
            foreach (var candidate in new[] { "moe_engine.exe", "build/Release/moe_engine.exe", "build/moe_engine.exe" })
            {
                var path = Path.Combine(directory.FullName, candidate);
                if (File.Exists(path)) return Path.GetFullPath(path);
            }
        return null;
    }

    private static string FindRoot(string path)
    {
        var directory = new DirectoryInfo(path);
        for (var depth = 0; directory is not null && depth < 5; depth++, directory = directory.Parent)
            if (Directory.Exists(Path.Combine(directory.FullName, "models")) || File.Exists(Path.Combine(directory.FullName, "CMakeLists.txt")))
                return directory.FullName;
        return path;
    }

    public void Start(string modelPath, StudioSettings settings, string apiKey)
    {
        if (IsRunning) throw new InvalidOperationException("Stop the engine before loading another model.");
        if (ExecutablePath is null) throw new FileNotFoundException("moe_engine.exe was not found. Build the engine or use the complete release package.");
        var endpoint = EngineApi.NormalizeEndpoint(settings.Endpoint);
        if (!endpoint.IsLoopback || endpoint.Scheme != "http")
            throw new InvalidOperationException("Managed engines require a loopback HTTP endpoint. Remote engines must be started on their host.");
        if (!File.Exists(modelPath) || !Path.GetExtension(modelPath).Equals(".gguf", StringComparison.OrdinalIgnoreCase))
            throw new FileNotFoundException("Choose an existing GGUF model first.", modelPath);
        using (var reader = new BinaryReader(File.OpenRead(modelPath)))
            if (reader.BaseStream.Length < 24 || reader.ReadUInt32() != 0x46554747)
                throw new InvalidDataException("This file does not contain a valid GGUF header.");
        var start = new ProcessStartInfo(ExecutablePath)
        {
            WorkingDirectory = RootDirectory, UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardOutput = true, RedirectStandardError = true
        };
        foreach (var argument in new[] { "serve", "--model", Path.GetFullPath(modelPath), "--host", endpoint.Host,
                     "--port", endpoint.Port.ToString(), "--web-dir", Path.Combine(RootDirectory, "web", "dist") })
            start.ArgumentList.Add(argument);
        if (settings.Threads > 0) start.Environment["OMP_NUM_THREADS"] = settings.Threads.ToString();
        if (!string.IsNullOrEmpty(apiKey)) start.Environment["MOE_API_KEY"] = apiKey;
        process?.Dispose();
        process = new Process { StartInfo = start, EnableRaisingEvents = true };
        process.OutputDataReceived += (_, eventArgs) => { if (eventArgs.Data is { } text) LogReceived?.Invoke(text); };
        process.ErrorDataReceived += (_, eventArgs) => { if (eventArgs.Data is { } text) LogReceived?.Invoke(text); };
        try
        {
            process.Start();
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
        }
        catch
        {
            process.Dispose();
            process = null;
            throw;
        }
    }

    public void Stop()
    {
        if (process is { HasExited: false }) process.Kill(true);
        process?.Dispose();
        process = null;
    }
    public void Dispose() => Stop();
}
