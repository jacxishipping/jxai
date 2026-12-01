using System.Diagnostics;
using System.Text;
using Jxai.Core;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Windowing;
using Windows.ApplicationModel.DataTransfer;
using Windows.Foundation;
using Windows.Graphics;
using Windows.Security.Credentials;
using Windows.Storage;
using Windows.Storage.Pickers;
using Windows.System;

namespace Jxai.Studio;

public sealed partial class MainWindow : Window
{
    private readonly EngineProcess engine = new();
    private readonly StateStore store;
    private readonly DispatcherTimer healthTimer = new() { Interval = TimeSpan.FromSeconds(4) };
    private readonly CancellationTokenSource lifetime = new();
    private readonly StringBuilder log = new();
    private StudioState state = new();
    private EngineApi? api;
    private ChatSession? activeSession;
    private HealthSnapshot? health;
    private CancellationTokenSource? generationCancellation;
    private Task? generationTask;
    private bool initialized;
    private bool polling;
    private bool connected;
    private bool closing;
    private bool canClose;
    private bool modelLoading;
    private bool followTranscript = true;
    private string selectedModel = "default";
    private string apiKey = "";
    private const string CredentialResource = "JXAI.Studio.Engine";

    public MainWindow()
    {
        InitializeComponent();
        ExtendsContentIntoTitleBar = true;
        SetTitleBar(TitleBar);
        AppWindow.TitleBar.PreferredHeightOption = TitleBarHeightOption.Tall;
        AppWindow.Closing += AppWindow_Closing;
        var dataDirectory = Environment.GetEnvironmentVariable("JXAI_STUDIO_DATA") ??
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "JXAI", "Studio");
        store = new StateStore(dataDirectory);
        healthTimer.Tick += async (_, _) => await PollHealthAsync();
        engine.LogReceived += text => DispatcherQueue.TryEnqueue(() =>
        {
            if (closing) return;
            var safe = string.IsNullOrEmpty(apiKey) ? text : text.Replace(apiKey, "[redacted]", StringComparison.Ordinal);
            log.AppendLine(safe);
            if (log.Length > 64000) log.Remove(0, log.Length - 48000);
            EngineLog.Text = log.ToString();
        });
        Root.ActualThemeChanged += (_, _) => UpdateCaptionColors();
    }

    private async void Root_Loaded(object sender, RoutedEventArgs args)
    {
        if (initialized) return;
        try
        {
            var legacy = Environment.GetEnvironmentVariable("JXAI_STUDIO_SMOKE_REPORT") is null ? Path.Combine(engine.RootDirectory, "moe_studio_sessions.json") : null;
            state = await store.LoadAsync(legacy);
            ApplyLaunchArguments();
            if (state.Settings.RememberApiKey)
            {
                try
                {
                    var credential = new PasswordVault().Retrieve(CredentialResource, state.Settings.Endpoint);
                    credential.RetrievePassword();
                    apiKey = credential.Password;
                }
                catch (Exception) { apiKey = ""; }
            }
            apiKey = Environment.GetEnvironmentVariable("MOE_API_KEY") ?? apiKey;
            ApplySettingsToControls();
            var workArea = DisplayArea.GetFromWindowId(AppWindow.Id, DisplayAreaFallback.Primary).WorkArea;
            AppWindow.Resize(new SizeInt32(Math.Clamp(state.Settings.WindowWidth, Math.Min(900, workArea.Width), workArea.Width),
                Math.Clamp(state.Settings.WindowHeight, Math.Min(650, workArea.Height), workArea.Height)));
            SessionList.ItemsSource = state.Sessions;
            initialized = true;
            if (state.Sessions.Count == 0) CreateSession();
            else SessionList.SelectedItem = state.Sessions.FirstOrDefault(session => session.Id == state.ActiveSessionId) ?? state.Sessions[0];
            EnginePathLabel.Text = "Engine executable: " + (engine.ExecutablePath ?? "not found");
            RebuildConnection();
            if (store.RecoveryNotice is { } notice) ShowNotice("Conversations", notice, InfoBarSeverity.Informational);
            await SaveAsync();
            await PollHealthAsync();
            healthTimer.Start();
            if (Environment.GetEnvironmentVariable("JXAI_STUDIO_SMOKE_REPORT") is { } report)
                await RunSmokeTestAsync(report);
        }
        catch (Exception error)
        {
            initialized = true;
            ShowNotice("Startup needs attention", error.Message, InfoBarSeverity.Error);
        }
    }

    private void ApplyLaunchArguments()
    {
        var arguments = Environment.GetCommandLineArgs();
        for (var index = 1; index < arguments.Length - 1; index++)
        {
            if (arguments[index] == "--model") state.Settings.ModelPath = Path.GetFullPath(arguments[++index]);
            else if (arguments[index] == "--port" && int.TryParse(arguments[++index], out var port) && port is > 0 and <= 65535)
                state.Settings.Endpoint = "http://127.0.0.1:" + port;
            else if (arguments[index] == "--endpoint") state.Settings.Endpoint = EngineApi.NormalizeEndpoint(arguments[++index]).ToString().TrimEnd('/');
        }
        var model = Environment.GetEnvironmentVariable("MOE_MODEL");
        if (string.IsNullOrWhiteSpace(state.Settings.ModelPath) && !string.IsNullOrWhiteSpace(model))
            state.Settings.ModelPath = Path.GetFullPath(model);
    }

    private void ApplySettingsToControls()
    {
        var settings = state.Settings;
        EndpointBox.Text = settings.Endpoint;
        ApiKeyBox.Password = apiKey;
        RememberKeyBox.IsChecked = settings.RememberApiKey;
        ModelPathBox.Text = settings.ModelPath;
        SystemPromptBox.Text = settings.SystemPrompt;
        TemperatureBox.Value = Math.Clamp(settings.Temperature, 0, 5);
        MaxTokensBox.Value = Math.Clamp(settings.MaxTokens, 1, 32768);
        ThreadsBox.Value = Math.Clamp(settings.Threads, 0, 1024);
        StopOnExitBox.IsChecked = settings.StopEngineOnExit;
        foreach (ComboBoxItem item in ThemePicker.Items)
            if (item.Tag?.ToString() == settings.Theme) ThemePicker.SelectedItem = item;
        ThemePicker.SelectedIndex = Math.Max(0, ThemePicker.SelectedIndex);
        Root.RequestedTheme = Enum.TryParse<ElementTheme>(settings.Theme, out var theme) ? theme : ElementTheme.Default;
        UpdateCaptionColors();
    }

    private void UpdateCaptionColors()
    {
        AppWindow.TitleBar.ButtonBackgroundColor = Microsoft.UI.Colors.Transparent;
        AppWindow.TitleBar.ButtonInactiveBackgroundColor = Microsoft.UI.Colors.Transparent;
        AppWindow.TitleBar.ButtonForegroundColor = Root.ActualTheme == ElementTheme.Dark ? Microsoft.UI.Colors.White : Microsoft.UI.Colors.Black;
    }

    private void RebuildConnection()
    {
        api?.Dispose();
        api = new EngineApi(state.Settings.Endpoint, apiKey);
        connected = false;
        health = null;
        selectedModel = "default";
        ModelPicker.ItemsSource = null;
        ConnectionText.Text = "Connecting to " + state.Settings.Endpoint;
    }

    private async Task PollHealthAsync()
    {
        if (polling || closing || api is null) return;
        polling = true;
        ConnectionProgress.IsActive = true;
        var connection = api;
        try
        {
            using var timeout = CancellationTokenSource.CreateLinkedTokenSource(lifetime.Token);
            timeout.CancelAfter(TimeSpan.FromSeconds(5));
            var snapshot = await connection.GetHealthAsync(timeout.Token);
            if (connection != api || closing) return;
            var wasConnected = connected;
            health = snapshot;
            connected = true;
            ConnectionText.Text = $"Connected / {snapshot.Model} / {state.Settings.Endpoint}";
            HardwareText.Text = $"{snapshot.Cpu}\n{snapshot.Cores} logical cores / {snapshot.Simd}\nModel: {snapshot.Model} / {snapshot.Architecture}\n" +
                (snapshot.GpuCompute ? "Backend reports GPU compute enabled" : "CPU inference / GPU compute not enabled");
            MemoryText.Text = snapshot.TotalRamGb > 0 ? $"System RAM: {snapshot.TotalRamGb - snapshot.AvailableRamGb:F1} / {snapshot.TotalRamGb:F1} GiB in use" : "Memory: not reported";
            MemoryBar.Value = snapshot.TotalRamGb > 0 ? Math.Clamp(100 * (1 - snapshot.AvailableRamGb / snapshot.TotalRamGb), 0, 100) : 0;
            TelemetryText.Text = $"{snapshot.ActiveSlots} active slots / {snapshot.QueuedRequests} queued requests\n" +
                $"Experts: {snapshot.RamExperts} in RAM / {snapshot.DiskExperts} on disk\nCache hit rate: {snapshot.CacheHitPercent:F1}%";
            if (!wasConnected) await RefreshModelsAsync();
        }
        catch (Exception error) when (error is HttpRequestException or OperationCanceledException or System.Text.Json.JsonException or ObjectDisposedException or InvalidDataException)
        {
            if (connection != api || closing) return;
            connected = false;
            health = null;
            ConnectionText.Text = engine.IsRunning ? "Engine is loading / check Diagnostics for progress" : "Offline / start a model or check connection settings";
            HardwareText.Text = "Engine unavailable. " + (error is OperationCanceledException ? "Health check timed out." : error.Message);
            MemoryText.Text = "Memory: not reported";
            MemoryBar.Value = 0;
            TelemetryText.Text = "No live telemetry available.";
        }
        finally
        {
            polling = false;
            ConnectionProgress.IsActive = false;
            UpdateActions();
        }
    }

    private async Task RefreshModelsAsync()
    {
        if (api is null) return;
        var connection = api;
        try
        {
            using var timeout = CancellationTokenSource.CreateLinkedTokenSource(lifetime.Token);
            timeout.CancelAfter(TimeSpan.FromSeconds(8));
            var models = await connection.GetModelsAsync(timeout.Token);
            if (connection != api || closing) return;
            var previous = selectedModel;
            ModelPicker.ItemsSource = models;
            ModelPicker.SelectedItem = models.FirstOrDefault(model => model.Id == previous) ?? models.FirstOrDefault(model => model.Loaded) ?? models.FirstOrDefault();
            ModelListHint.Text = models.Count == 0 ? "The connected engine returned no models." : $"{models.Count} model(s) reported by the connected engine.";
        }
        catch (Exception error) when (error is HttpRequestException or OperationCanceledException or System.Text.Json.JsonException or ObjectDisposedException)
        { ModelListHint.Text = "Could not refresh models: " + error.Message; }
    }

    private void UpdateActions()
    {
        var generating = generationCancellation is not null;
        var selected = ModelPicker.SelectedItem as ModelInfo;
        var needsLoad = selected is { Loaded: false } && !string.IsNullOrEmpty(selected.Path);
        SendButton.IsEnabled = initialized && connected && !generating && !closing && !needsLoad && !modelLoading;
        StopButton.IsEnabled = generating;
        StartEngineButton.IsEnabled = !engine.IsRunning && !connected && !generating;
        StopEngineButton.IsEnabled = engine.IsRunning;
        BrowseButton.IsEnabled = !engine.IsRunning;
        SaveSettingsButton.IsEnabled = !generating && !modelLoading;
        ModelPicker.IsEnabled = !generating && !modelLoading;
        LoadModelButton.IsEnabled = connected && !generating && needsLoad && !modelLoading;
        SessionList.IsEnabled = !generating;
        EmptyState.Visibility = activeSession?.Messages.Count > 0 ? Visibility.Collapsed : Visibility.Visible;
    }

    private void ShowNotice(string title, string message, InfoBarSeverity severity)
    {
        Notice.Title = title;
        Notice.Message = message;
        Notice.Severity = severity;
        Notice.IsOpen = true;
    }

    private async Task SaveAsync()
    {
        try { await store.SaveAsync(state); }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        { ShowNotice("Could not save locally", error.Message, InfoBarSeverity.Error); }
    }

    private void ShowPage(string page)
    {
        ChatPage.Visibility = page == "chat" ? Visibility.Visible : Visibility.Collapsed;
        ModelsPage.Visibility = page == "models" ? Visibility.Visible : Visibility.Collapsed;
        DiagnosticsPage.Visibility = page == "diagnostics" ? Visibility.Visible : Visibility.Collapsed;
        SettingsPage.Visibility = page == "settings" ? Visibility.Visible : Visibility.Collapsed;
    }

    private void Nav_SelectionChanged(NavigationView sender, NavigationViewSelectionChangedEventArgs args)
    {
        if (!initialized) return;
        ShowPage(args.IsSettingsSelected ? "settings" : (args.SelectedItem as NavigationViewItem)?.Tag?.ToString() ?? "chat");
    }

    private void OpenModels_Click(object sender, RoutedEventArgs args) => Nav.SelectedItem = Nav.MenuItems[1];
    private void ModelPicker_SelectionChanged(object sender, SelectionChangedEventArgs args)
    { if (ModelPicker.SelectedItem is ModelInfo model) selectedModel = model.Id; if (initialized) UpdateActions(); }
    private async void RefreshModels_Click(object sender, RoutedEventArgs args) => await RefreshModelsAsync();
    private async void Reconnect_Click(object sender, RoutedEventArgs args) => await PollHealthAsync();

    private async void LoadModel_Click(object sender, RoutedEventArgs args)
    {
        if (api is null || ModelPicker.SelectedItem is not ModelInfo model || generationCancellation is not null) return;
        var dialog = new ContentDialog
        {
            XamlRoot = Root.XamlRoot, Title = "Switch engine model?", Content = "Loading " + model.Id + " changes the active model for every client connected to this engine.",
            PrimaryButtonText = "Load model", CloseButtonText = "Cancel", DefaultButton = ContentDialogButton.Close, RequestedTheme = Root.ActualTheme
        };
        if (await dialog.ShowAsync() != ContentDialogResult.Primary) return;
        modelLoading = true;
        UpdateActions();
        try
        {
            using var timeout = CancellationTokenSource.CreateLinkedTokenSource(lifetime.Token);
            timeout.CancelAfter(TimeSpan.FromMinutes(5));
            await api.LoadModelAsync(model.Path, timeout.Token);
            await RefreshModelsAsync();
            await PollHealthAsync();
            ShowNotice("Model loaded", model.Id, InfoBarSeverity.Success);
        }
        catch (Exception error) { ShowNotice("Could not load model", error.Message, InfoBarSeverity.Error); }
        finally { modelLoading = false; UpdateActions(); }
    }

    private async void BrowseModel_Click(object sender, RoutedEventArgs args)
    {
        try
        {
            var picker = new FileOpenPicker();
            picker.FileTypeFilter.Add(".gguf");
            WinRT.Interop.InitializeWithWindow.Initialize(picker, WinRT.Interop.WindowNative.GetWindowHandle(this));
            var file = await picker.PickSingleFileAsync();
            if (file is null) return;
            state.Settings.ModelPath = file.Path;
            ModelPathBox.Text = file.Path;
            await SaveAsync();
        }
        catch (Exception error) { ShowNotice("Could not select model", error.Message, InfoBarSeverity.Error); }
    }

    private async void StartEngine_Click(object sender, RoutedEventArgs args)
    {
        try
        {
            engine.Start(state.Settings.ModelPath, state.Settings, apiKey);
            Notice.IsOpen = false;
            ConnectionText.Text = "Starting local engine / model loading can take a while";
            UpdateActions();
            await PollHealthAsync();
        }
        catch (Exception error) { ShowNotice("Could not start engine", error.Message, InfoBarSeverity.Error); }
    }

    private void StopEngine_Click(object sender, RoutedEventArgs args)
    {
        generationCancellation?.Cancel();
        try
        {
            engine.Stop();
            connected = false;
            ConnectionText.Text = "Local engine stopped";
            UpdateActions();
        }
        catch (Exception error) { ShowNotice("Could not stop engine", error.Message, InfoBarSeverity.Error); }
    }

    private async void SaveSettings_Click(object sender, RoutedEventArgs args)
    {
        try
        {
            var endpoint = EngineApi.NormalizeEndpoint(EndpointBox.Text).ToString().TrimEnd('/');
            if (engine.IsRunning && (endpoint != state.Settings.Endpoint || ApiKeyBox.Password != apiKey || (int)ThreadsBox.Value != state.Settings.Threads))
                throw new InvalidOperationException("Stop the managed engine before changing its endpoint, key, or CPU thread count.");
            if (!double.IsFinite(TemperatureBox.Value) || !double.IsFinite(MaxTokensBox.Value) || !double.IsFinite(ThreadsBox.Value))
                throw new ArgumentException("Enter valid numbers for temperature, response tokens, and CPU threads.");
            var vault = new PasswordVault();
            foreach (var credential in vault.RetrieveAll().Where(item => item.Resource == CredentialResource)) vault.Remove(credential);
            var remember = RememberKeyBox.IsChecked == true;
            if (remember && !string.IsNullOrEmpty(ApiKeyBox.Password))
                vault.Add(new PasswordCredential(CredentialResource, endpoint, ApiKeyBox.Password));
            apiKey = ApiKeyBox.Password;
            state.Settings.Endpoint = endpoint;
            state.Settings.RememberApiKey = remember;
            state.Settings.SystemPrompt = SystemPromptBox.Text;
            state.Settings.Temperature = Math.Clamp(TemperatureBox.Value, 0, 5);
            state.Settings.MaxTokens = Math.Clamp((int)MaxTokensBox.Value, 1, 32768);
            state.Settings.Threads = Math.Clamp((int)ThreadsBox.Value, 0, 1024);
            state.Settings.Theme = (ThemePicker.SelectedItem as ComboBoxItem)?.Tag?.ToString() ?? "Default";
            state.Settings.StopEngineOnExit = StopOnExitBox.IsChecked == true;
            ApplySettingsToControls();
            RebuildConnection();
            await SaveAsync();
            ShowNotice("Settings saved", "Connection and appearance preferences were applied.", InfoBarSeverity.Success);
            await PollHealthAsync();
        }
        catch (Exception error) { ShowNotice("Settings were not applied", error.Message, InfoBarSeverity.Error); }
    }

    private void CopyDiagnostics_Click(object sender, RoutedEventArgs args)
    {
        var data = new DataPackage();
        data.SetText(health?.RawJson ?? "Engine offline. No live diagnostics.");
        Clipboard.SetContent(data);
    }

    private async void AppWindow_Closing(AppWindow sender, AppWindowClosingEventArgs args)
    {
        if (canClose) return;
        args.Cancel = true;
        if (closing) return;
        closing = true;
        Root.IsHitTestVisible = false;
        healthTimer.Stop();
        lifetime.Cancel();
        generationCancellation?.Cancel();
        try
        {
            if (generationTask is not null) await generationTask.WaitAsync(TimeSpan.FromSeconds(4));
            state.Settings.WindowWidth = AppWindow.Size.Width;
            state.Settings.WindowHeight = AppWindow.Size.Height;
            await SaveAsync();
            if (state.Settings.StopEngineOnExit) engine.Dispose();
        }
        catch (Exception error) { Debug.WriteLine(error); }
        finally
        {
            api?.Dispose();
            canClose = true;
            Close();
        }
    }
}
