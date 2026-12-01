using Microsoft.UI.Xaml;
using Microsoft.Windows.AppLifecycle;

namespace Jxai.Studio;

public partial class App : Application
{
    private MainWindow? window;
    private AppInstance? instance;
    public App()
    {
        UnhandledException += (_, args) =>
        {
            LogStartup(args.Exception.ToString());
        };
        InitializeComponent();
    }

    protected override async void OnLaunched(LaunchActivatedEventArgs args)
    {
        try
        {
            var key = "JXAI.Studio.Windows11";
            if (Environment.GetEnvironmentVariable("JXAI_STUDIO_DATA") is { } profile)
                key += Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(profile)))[..16];
            instance = AppInstance.FindOrRegisterForKey(key);
            if (!instance.IsCurrent)
            {
                await instance.RedirectActivationToAsync(AppInstance.GetCurrent().GetActivatedEventArgs());
                Environment.Exit(0);
                return;
            }
            window = new MainWindow();
            instance.Activated += (_, _) => window.DispatcherQueue.TryEnqueue(() => window.Activate());
            window.Activate();
        }
        catch (Exception error)
        {
            LogStartup(error.ToString());
            foreach (System.Collections.DictionaryEntry detail in error.Data) LogStartup($"{detail.Key}: {detail.Value}");
            throw;
        }
    }

    private static void LogStartup(string message)
    {
        var directory = Environment.GetEnvironmentVariable("JXAI_STUDIO_DATA") ??
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "JXAI", "Studio");
        Directory.CreateDirectory(directory);
        File.AppendAllText(Path.Combine(directory, "crash.log"), $"{DateTimeOffset.Now:O} {message}\n");
    }
}
