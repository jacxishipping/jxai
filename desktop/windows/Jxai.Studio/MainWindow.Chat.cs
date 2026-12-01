using System.ComponentModel;
using System.Diagnostics;
using System.Text;
using Jxai.Core;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Windows.ApplicationModel.DataTransfer;
using Windows.Storage;
using Windows.Storage.Pickers;
using Windows.System;

namespace Jxai.Studio;

public sealed partial class MainWindow
{
    private void CreateSession()
    {
        if (!initialized || generationCancellation is not null) return;
        var session = new ChatSession();
        state.Sessions.Insert(0, session);
        SessionList.SelectedItem = session;
        Nav.SelectedItem = Nav.MenuItems[0];
        Prompt.Focus(FocusState.Programmatic);
    }

    private async void NewChat_Click(object sender, RoutedEventArgs args)
    { CreateSession(); await SaveAsync(); }

    private async void SessionList_SelectionChanged(object sender, SelectionChangedEventArgs args)
    {
        if (!initialized || SessionList.SelectedItem is not ChatSession session) return;
        activeSession = session;
        state.ActiveSessionId = session.Id;
        Transcript.ItemsSource = session.Messages;
        followTranscript = true;
        ScrollTranscript();
        UpdateActions();
        await SaveAsync();
    }

    private async void Rename_Click(object sender, RoutedEventArgs args)
    {
        if (activeSession is null || generationCancellation is not null) return;
        var title = new TextBox { Text = activeSession.Title, MaxLength = 100, Header = "Conversation name" };
        var dialog = new ContentDialog
        {
            XamlRoot = Root.XamlRoot, Title = "Rename conversation", Content = title,
            PrimaryButtonText = "Save", CloseButtonText = "Cancel", DefaultButton = ContentDialogButton.Primary,
            RequestedTheme = Root.ActualTheme
        };
        if (await dialog.ShowAsync() != ContentDialogResult.Primary || string.IsNullOrWhiteSpace(title.Text)) return;
        activeSession.Title = title.Text.Trim();
        await SaveAsync();
    }

    private async void Delete_Click(object sender, RoutedEventArgs args)
    {
        if (activeSession is null || generationCancellation is not null) return;
        var session = activeSession;
        var dialog = new ContentDialog
        {
            XamlRoot = Root.XamlRoot, Title = "Delete conversation?", Content = "This removes the saved conversation from this device. Export it first if you want to keep a copy.",
            PrimaryButtonText = "Delete", CloseButtonText = "Cancel", DefaultButton = ContentDialogButton.Close,
            RequestedTheme = Root.ActualTheme
        };
        if (await dialog.ShowAsync() != ContentDialogResult.Primary) return;
        state.Sessions.Remove(session);
        if (state.Sessions.Count == 0) CreateSession();
        else SessionList.SelectedItem = state.Sessions[0];
        await SaveAsync();
    }

    private async void Export_Click(object sender, RoutedEventArgs args) => await ExportAsync();
    private async Task ExportAsync()
    {
        if (activeSession is null) return;
        try
        {
            var session = activeSession;
            var picker = new FileSavePicker { SuggestedFileName = "JXAI-conversation" };
            picker.FileTypeChoices.Add("Markdown", new List<string> { ".md" });
            WinRT.Interop.InitializeWithWindow.Initialize(picker, WinRT.Interop.WindowNative.GetWindowHandle(this));
            var file = await picker.PickSaveFileAsync();
            if (file is null) return;
            await FileIO.WriteTextAsync(file, StateStore.ExportMarkdown(session));
            ShowNotice("Conversation exported", file.Path, InfoBarSeverity.Success);
        }
        catch (Exception error) { ShowNotice("Export failed", error.Message, InfoBarSeverity.Error); }
    }

    private void CopyMessage_Click(object sender, RoutedEventArgs args)
    {
        if ((sender as Button)?.Tag is not ChatMessage message) return;
        var data = new DataPackage();
        data.SetText(string.IsNullOrEmpty(message.Content) ? message.Reasoning : message.Content);
        Clipboard.SetContent(data);
    }

    private void Reasoning_Loaded(object sender, RoutedEventArgs args)
    {
        if (sender is not Expander expander || expander.Tag is not ChatMessage message) return;
        void Refresh() => expander.Visibility = string.IsNullOrEmpty(message.Reasoning) ? Visibility.Collapsed : Visibility.Visible;
        PropertyChangedEventHandler changed = (_, eventArgs) => { if (eventArgs.PropertyName == nameof(ChatMessage.Reasoning)) Refresh(); };
        RoutedEventHandler? unloaded = null;
        unloaded = (_, _) => { message.PropertyChanged -= changed; expander.Unloaded -= unloaded; };
        message.PropertyChanged += changed;
        expander.Unloaded += unloaded;
        Refresh();
    }

    private async void Send_Click(object sender, RoutedEventArgs args)
    {
        if (!SendButton.IsEnabled || generationCancellation is not null || !connected || api is null || activeSession is null || string.IsNullOrWhiteSpace(Prompt.Text)) return;
        generationTask = GenerateAsync();
        await generationTask;
    }

    private async Task GenerateAsync()
    {
        if (activeSession is null || api is null) return;
        var session = activeSession;
        var connection = api;
        var prompt = Prompt.Text.Trim();
        var answer = new ChatMessage { Role = "assistant" };
        session.Messages.Add(new ChatMessage { Role = "user", Content = prompt });
        var history = session.Messages.ToArray();
        session.Messages.Add(answer);
        if (session.Title == "New conversation") session.Title = prompt.Length > 48 ? prompt[..48] + "..." : prompt;
        session.UpdatedAt = DateTimeOffset.UtcNow;
        Prompt.Text = "";
        followTranscript = true;
        Notice.IsOpen = false;
        generationCancellation = CancellationTokenSource.CreateLinkedTokenSource(lifetime.Token);
        generationCancellation.CancelAfter(TimeSpan.FromMinutes(30));
        var token = generationCancellation.Token;
        var stopwatch = Stopwatch.StartNew();
        var lastPaint = TimeSpan.Zero;
        var content = new StringBuilder();
        var reasoning = new StringBuilder();
        int? tokens = null;
        var status = "Completed";
        UpdateActions();
        GenerationStatus.Text = "Waiting for the first token...";
        ScrollTranscript();
        await SaveAsync();
        try
        {
            await foreach (var delta in connection.StreamAsync(history, state.Settings, selectedModel, token))
            {
                content.Append(delta.Content);
                reasoning.Append(delta.Reasoning);
                tokens = delta.CompletionTokens ?? tokens;
                if (stopwatch.Elapsed - lastPaint < TimeSpan.FromMilliseconds(40)) continue;
                answer.Content = content.ToString();
                answer.Reasoning = reasoning.ToString();
                lastPaint = stopwatch.Elapsed;
                GenerationStatus.Text = $"Receiving response / {stopwatch.Elapsed.TotalSeconds:F1}s";
                ScrollTranscript();
            }
        }
        catch (OperationCanceledException) { status = "Stopped (partial response kept)"; }
        catch (Exception error)
        {
            status = "Response interrupted";
            ShowNotice("Generation failed", error.Message, InfoBarSeverity.Error);
        }
        finally
        {
            answer.Content = content.ToString();
            answer.Reasoning = reasoning.ToString();
            if (answer.Content.Length == 0 && answer.Reasoning.Length == 0)
            {
                session.Messages.Remove(answer);
                if (status == "Completed")
                {
                    status = "No text returned";
                    ShowNotice("Empty response", "The engine completed without producing text. Try another prompt or check the loaded model.", InfoBarSeverity.Warning);
                }
            }
            generationCancellation.Dispose();
            generationCancellation = null;
            GenerationStatus.Text = $"{status} / {stopwatch.Elapsed.TotalSeconds:F1}s" + (tokens.HasValue ? $" / {tokens} output tokens" : "");
            UpdateActions();
            ScrollTranscript();
            await SaveAsync();
        }
    }

    private void ScrollTranscript()
    {
        if (!followTranscript) return;
        DispatcherQueue.TryEnqueue(Microsoft.UI.Dispatching.DispatcherQueuePriority.Low, () =>
        {
            if (followTranscript) TranscriptScroll.ChangeView(null, TranscriptScroll.ScrollableHeight, null, true);
        });
    }

    private void TranscriptScroll_ViewChanged(object? sender, ScrollViewerViewChangedEventArgs args)
    {
        if (!args.IsIntermediate) followTranscript = TranscriptScroll.ScrollableHeight - TranscriptScroll.VerticalOffset < 100;
    }

    private void Stop_Click(object sender, RoutedEventArgs args) => generationCancellation?.Cancel();
    private void ExamplePrompt_Click(object sender, RoutedEventArgs args)
    {
        Prompt.Text = "Help me break a complex project into a clear, practical plan.";
        Prompt.Focus(FocusState.Programmatic);
    }

    private void Prompt_KeyDown(object sender, KeyRoutedEventArgs args)
    {
        var control = Microsoft.UI.Input.InputKeyboardSource.GetKeyStateForCurrentThread(VirtualKey.Control);
        if (args.Key != VirtualKey.Enter || !control.HasFlag(Windows.UI.Core.CoreVirtualKeyStates.Down)) return;
        args.Handled = true;
        Send_Click(sender, args);
    }

    private void NewChat_Accelerator(KeyboardAccelerator sender, KeyboardAcceleratorInvokedEventArgs args)
    { args.Handled = true; NewChat_Click(sender, new RoutedEventArgs()); }
    private void FocusPrompt_Accelerator(KeyboardAccelerator sender, KeyboardAcceleratorInvokedEventArgs args)
    { args.Handled = true; Nav.SelectedItem = Nav.MenuItems[0]; Prompt.Focus(FocusState.Programmatic); }
    private async void Export_Accelerator(KeyboardAccelerator sender, KeyboardAcceleratorInvokedEventArgs args)
    { args.Handled = true; await ExportAsync(); }
    private void Stop_Accelerator(KeyboardAccelerator sender, KeyboardAcceleratorInvokedEventArgs args)
    { if (generationCancellation is null) return; args.Handled = true; generationCancellation.Cancel(); }

    private void Prompt_DragOver(object sender, DragEventArgs args)
    {
        args.AcceptedOperation = args.DataView.Contains(StandardDataFormats.StorageItems) ? DataPackageOperation.Copy : DataPackageOperation.None;
        args.DragUIOverride.Caption = "Add text file as context";
    }

    private async void Prompt_Drop(object sender, DragEventArgs args)
    {
        var deferral = args.GetDeferral();
        try
        {
            var items = await args.DataView.GetStorageItemsAsync();
            if (items.Count != 1 || items[0] is not StorageFile file) throw new ArgumentException("Drop one text file at a time.");
            var allowed = new[] { ".txt", ".md", ".json", ".cs", ".cpp", ".h", ".py", ".js", ".ts", ".tsx", ".csv", ".log" };
            if (!allowed.Contains(file.FileType, StringComparer.OrdinalIgnoreCase)) throw new ArgumentException("Use a text, Markdown, source code, JSON, CSV, or log file.");
            var properties = await file.GetBasicPropertiesAsync();
            if (properties.Size > 256 * 1024) throw new ArgumentException("Context files must be smaller than 256 KB.");
            var text = await FileIO.ReadTextAsync(file);
            if (text.Contains('\0')) throw new ArgumentException("This file appears to contain binary data.");
            Prompt.Text += $"\n\nFile: {file.Name}\n```\n{text}\n```\n";
        }
        catch (Exception error) { ShowNotice("Could not add context", error.Message, InfoBarSeverity.Warning); }
        finally { deferral.Complete(); }
    }
}
