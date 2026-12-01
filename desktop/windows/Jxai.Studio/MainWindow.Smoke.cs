using System.Text.Json;
using Jxai.Core;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;

namespace Jxai.Studio;

public sealed partial class MainWindow
{
    private async Task RunSmokeTestAsync(string reportPath)
    {
        var checks = new List<string>();
        string? failure = null;
        var fixtureOnly = Environment.GetEnvironmentVariable("JXAI_STUDIO_SMOKE_FIXTURE") == "1";
        var testPrompt = Environment.GetEnvironmentVariable("JXAI_STUDIO_SMOKE_PROMPT") ?? "MoE Architecture";
        string? testResponse = null;
        try
        {
            if (Environment.GetEnvironmentVariable("JXAI_STUDIO_DATA") is null)
                throw new InvalidOperationException("Smoke testing requires an isolated JXAI_STUDIO_DATA directory.");
            if (connected) throw new InvalidOperationException("Smoke test endpoint is already occupied; refusing to use somebody else's engine.");
            foreach (var page in new[] { "chat", "models", "diagnostics", "settings" })
            {
                Nav.SelectedItem = page == "settings" ? Nav.SettingsItem : Nav.MenuItems[page == "chat" ? 0 : page == "models" ? 1 : 2];
                var expected = page == "chat" ? (FrameworkElement)ChatPage : page == "models" ? ModelsPage : page == "diagnostics" ? DiagnosticsPage : SettingsPage;
                if (expected.Visibility != Visibility.Visible) throw new InvalidOperationException("Navigation failed: " + page);
            }
            checks.Add("All native XAML pages load and navigate");
            foreach (var theme in new[] { ElementTheme.Dark, ElementTheme.Light })
            {
                Root.RequestedTheme = theme;
                if (Root.ActualTheme != theme) throw new InvalidOperationException("Theme did not apply: " + theme);
            }
            checks.Add("Native light and dark theme switching");
            state.Settings.StopEngineOnExit = true;
            state.Settings.MaxTokens = fixtureOnly ? 24 : 96;
            state.Settings.Temperature = 0;
            state.Settings.SystemPrompt = "";
            engine.Start(state.Settings.ModelPath, state.Settings, apiKey);
            var deadline = DateTimeOffset.UtcNow.AddSeconds(35);
            while (!connected && engine.IsRunning && DateTimeOffset.UtcNow < deadline)
            {
                await PollHealthAsync();
                if (!connected) await Task.Delay(150);
            }
            if (!connected || health is null) throw new InvalidOperationException("The managed test engine failed to become healthy. " + EngineLog.Text);
            checks.Add("Managed native engine starts and exposes real health telemetry");
            if (ModelPicker.Items.Count == 0) throw new InvalidOperationException("Native model discovery failed.");
            checks.Add("Native model catalog discovery");
            CreateSession();
            Prompt.Text = testPrompt;
            generationTask = GenerateAsync();
            await generationTask;
            if (activeSession?.Messages.Count != 2 ||
                string.IsNullOrEmpty(activeSession.Messages[1].Content) && string.IsNullOrEmpty(activeSession.Messages[1].Reasoning) ||
                Notice.Severity == InfoBarSeverity.Error && Notice.IsOpen)
                throw new InvalidOperationException("Live HTTP/SSE chat failed: " + Notice.Message);
            checks.Add("Live native-engine streaming produces a saved assistant response");
            await Task.Delay(150);
            Transcript.UpdateLayout();
            var response = string.IsNullOrEmpty(activeSession.Messages[1].Content) ? activeSession.Messages[1].Reasoning : activeSession.Messages[1].Content;
            testResponse = response;
            var expectedResponse = Environment.GetEnvironmentVariable("JXAI_STUDIO_SMOKE_EXPECTED");
            if (!string.IsNullOrWhiteSpace(expectedResponse))
            {
                if (!response.Contains(expectedResponse, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidOperationException("The real-model response did not contain the expected answer: " + response);
                checks.Add("Real-model response contains the expected factual answer");
            }
            void ExpandReasoning(DependencyObject node)
            {
                if (node is Expander expander) expander.IsExpanded = true;
                for (var index = 0; index < VisualTreeHelper.GetChildrenCount(node); index++) ExpandReasoning(VisualTreeHelper.GetChild(node, index));
            }
            ExpandReasoning(Transcript);
            Transcript.UpdateLayout();
            bool HasResponse(DependencyObject node)
            {
                if (node is TextBlock text && text.Text == response) return true;
                for (var index = 0; index < VisualTreeHelper.GetChildrenCount(node); index++)
                    if (HasResponse(VisualTreeHelper.GetChild(node, index))) return true;
                return false;
            }
            if (!HasResponse(Transcript)) throw new InvalidOperationException("The assistant response did not reach the native text control.");
            checks.Add("Compiled XAML bindings display the streamed response");
            Nav.SelectedItem = Nav.MenuItems[2];
            if (!HardwareText.Text.Contains(health.Model)) throw new InvalidOperationException("Live diagnostics were not bound.");
            checks.Add("Diagnostics display the actual engine model");
            var markdown = StateStore.ExportMarkdown(activeSession);
            if (!markdown.Contains(response)) throw new InvalidOperationException("Conversation export lost response text.");
            checks.Add("Markdown export retains generated text");
            await SaveAsync();
            var restored = await store.LoadAsync();
            if (!restored.Sessions.Any(session => session.Id == activeSession.Id && session.Messages.Count == 2))
                throw new InvalidOperationException("Conversation persistence failed.");
            checks.Add("Conversation state round-trips to isolated local storage");
        }
        catch (Exception error) { failure = error.ToString(); }
        finally
        {
            engine.Stop();
            checks.Add("Only the app-owned test engine is stopped");
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(reportPath))!);
            await File.WriteAllTextAsync(reportPath, JsonSerializer.Serialize(new
            {
                passed = failure is null, checks, error = failure,
                os = Environment.OSVersion.Version.ToString(), runtime = Environment.Version.ToString(),
                model = health?.Model, architecture = health?.Architecture,
                modelPath = state.Settings.ModelPath, fixtureOnly,
                prompt = testPrompt, response = testResponse,
                visualReview = "Native control binding verified; screenshot review is separate."
            }, new JsonSerializerOptions { WriteIndented = true }));
            Close();
        }
    }
}
