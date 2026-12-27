import AVFoundation
import Observation
import Speech

/// Push-to-talk prompt dictation using on-device `SFSpeechRecognizer`.
/// Audio comes from the glasses' mic over Bluetooth HFP when connected,
/// otherwise from the phone's mic.
@Observable
@MainActor
final class DictationService {
    enum DictationError: LocalizedError {
        case speechPermissionDenied
        case micPermissionDenied
        case recognizerUnavailable

        var errorDescription: String? {
            switch self {
            case .speechPermissionDenied: "Speech recognition permission was denied. Enable it in Settings."
            case .micPermissionDenied: "Microphone permission was denied. Enable it in Settings."
            case .recognizerUnavailable: "Speech recognition isn't available right now."
            }
        }
    }

    private(set) var isListening = false
    private(set) var transcript = ""

    @ObservationIgnored private let recognizer = SFSpeechRecognizer(locale: Locale.current)
    @ObservationIgnored private var audioEngine: AVAudioEngine?
    @ObservationIgnored private var request: SFSpeechAudioBufferRecognitionRequest?
    @ObservationIgnored private var task: SFSpeechRecognitionTask?
    @ObservationIgnored private var lastSpeechAt: ContinuousClock.Instant = .now

    /// Hands-free capture of one spoken question: listens until the user pauses
    /// for `silence` after speaking, or until `maxDuration` passes.
    /// Returns the transcript (may be empty if nothing was said).
    func listenForQuestion(
        maxDuration: Duration = .seconds(8),
        silence: Duration = .milliseconds(1400)
    ) async throws -> String {
        try await start()
        let startedAt = ContinuousClock.now
        lastSpeechAt = startedAt

        while isListening, !Task.isCancelled {
            try? await Task.sleep(for: .milliseconds(200))
            let now = ContinuousClock.now
            let heardSomething = !transcript.isEmpty
            if heardSomething, now - lastSpeechAt >= silence { break }
            if now - startedAt >= maxDuration { break }
        }
        return stop().trimmingCharacters(in: .whitespacesAndNewlines)
    }

    func start() async throws {
        guard !isListening else { return }
        try await Self.requestPermissions()
        guard let recognizer, recognizer.isAvailable else { throw DictationError.recognizerUnavailable }

        try AudioRouting.configureForListening()

        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        if recognizer.supportsOnDeviceRecognition {
            request.requiresOnDeviceRecognition = true
        }

        let engine = AVAudioEngine()
        Self.installTap(on: engine.inputNode, feeding: request)

        engine.prepare()
        do {
            try engine.start()
        } catch {
            engine.inputNode.removeTap(onBus: 0)
            AudioRouting.deactivate()
            throw error
        }

        transcript = ""
        self.request = request
        self.audioEngine = engine
        isListening = true

        task = Self.startRecognition(recognizer: recognizer, request: request) { [weak self] text, isDone in
            Task { @MainActor in
                guard let self else { return }
                if let text, text != self.transcript {
                    self.transcript = text
                    self.lastSpeechAt = .now
                }
                if isDone { self.finish() }
            }
        }
    }

    // These callbacks fire on background threads. Building the closures in
    // `nonisolated` functions keeps them from inheriting MainActor isolation
    // (which would trap at runtime under Swift 6).

    nonisolated private static func installTap(
        on input: AVAudioInputNode,
        feeding request: SFSpeechAudioBufferRecognitionRequest
    ) {
        let format = input.outputFormat(forBus: 0)
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
            request.append(buffer)
        }
    }

    nonisolated private static func startRecognition(
        recognizer: SFSpeechRecognizer,
        request: SFSpeechAudioBufferRecognitionRequest,
        onUpdate: @escaping @Sendable (_ text: String?, _ isDone: Bool) -> Void
    ) -> SFSpeechRecognitionTask {
        recognizer.recognitionTask(with: request) { result, error in
            onUpdate(result?.bestTranscription.formattedString, (result?.isFinal ?? false) || error != nil)
        }
    }

    nonisolated private static func requestSpeechAuthorization() async -> SFSpeechRecognizerAuthorizationStatus {
        await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { continuation.resume(returning: $0) }
        }
    }

    /// Stops listening and returns the final transcript.
    @discardableResult
    func stop() -> String {
        request?.endAudio()
        finish()
        return transcript
    }

    private func finish() {
        guard isListening else { return }
        audioEngine?.stop()
        audioEngine?.inputNode.removeTap(onBus: 0)
        audioEngine = nil
        request = nil
        task?.finish()
        task = nil
        isListening = false
        AudioRouting.deactivate()
    }

    static func requestPermissions() async throws {
        let speechStatus = await Self.requestSpeechAuthorization()
        guard speechStatus == .authorized else { throw DictationError.speechPermissionDenied }

        guard await AVAudioApplication.requestRecordPermission() else {
            throw DictationError.micPermissionDenied
        }
    }
}
