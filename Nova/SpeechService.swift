import AVFoundation
import Observation

// MARK: - Audio routing

/// Central place for `AVAudioSession` configuration so playback and
/// dictation don't fight over the route.
///
/// - Playback uses `.playback`, which the system routes to Bluetooth A2DP
///   automatically — the highest-quality path to the glasses' open-ear speakers.
/// - Dictation uses `.playAndRecord` + `.allowBluetoothHFP` so the glasses'
///   microphone (Bluetooth HFP) can be used as the input.
///   (If both HFP and A2DP are allowed, iOS prefers HFP for output too, which
///   sounds like a phone call — so we only enable HFP while listening.)
enum AudioRouting {
    /// True while the "Nova" wake word is on. The mic session must stay active
    /// (iOS won't let a backgrounded app restart the mic), so speaking reuses the
    /// listening session — answers play over the glasses' HFP route — and
    /// `deactivate()` is skipped.
    static var holdsMicrophone = false

    static func configureForSpeaking() throws {
        guard !holdsMicrophone else { return }
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playback, mode: .spokenAudio, options: [.duckOthers])
        try session.setActive(true)
    }

    static func configureForListening() throws {
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(
            .playAndRecord,
            mode: .measurement,
            options: [.allowBluetoothHFP, .defaultToSpeaker, .duckOthers]
        )
        try session.setActive(true)

        // Prefer the glasses' mic if it's connected over HFP.
        if let glassesMic = session.availableInputs?.first(where: { $0.portType == .bluetoothHFP }) {
            try? session.setPreferredInput(glassesMic)
        }
    }

    static func deactivate() {
        guard !holdsMicrophone else { return }
        try? AVAudioSession.sharedInstance()
            .setActive(false, options: .notifyOthersOnDeactivation)
    }

    /// Human-readable name of the current output, e.g. "Ray-Ban Meta" or "Speaker".
    static var currentOutputName: String {
        AVAudioSession.sharedInstance().currentRoute.outputs.first?.portName ?? "—"
    }
}

// MARK: - Text to speech

/// Speaks answers aloud through whatever Bluetooth output is active
/// (the glasses, when connected).
@Observable
@MainActor
final class SpeechService: NSObject {
    private(set) var isSpeaking = false
    private(set) var outputRouteName = "—"
    private(set) var lastSpokenText: String?

    @ObservationIgnored private let synthesizer = AVSpeechSynthesizer()
    /// Identity of the utterance currently playing, so late callbacks from a
    /// cancelled utterance can't end a newer one.
    @ObservationIgnored private var currentUtterance: ObjectIdentifier?
    @ObservationIgnored private var finishContinuation: CheckedContinuation<Void, Never>?

    override init() {
        super.init()
        synthesizer.delegate = self
        // Use our configured AVAudioSession (Bluetooth A2DP) instead of a private one.
        synthesizer.usesApplicationAudioSession = true
    }

    func speak(_ text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }

        stop()
        do {
            try AudioRouting.configureForSpeaking()
        } catch {
            // Still try to speak; the system falls back to the default route.
            print("SpeechService: audio session error: \(error)")
        }
        outputRouteName = AudioRouting.currentOutputName

        let utterance = AVSpeechUtterance(string: trimmed)
        utterance.voice = AVSpeechSynthesisVoice(language: Locale.current.language.languageCode?.identifier)
        utterance.rate = AVSpeechUtteranceDefaultSpeechRate
        utterance.prefersAssistiveTechnologySettings = true

        lastSpokenText = trimmed
        currentUtterance = ObjectIdentifier(utterance)
        isSpeaking = true
        synthesizer.speak(utterance)
    }

    /// Speaks and suspends until the utterance finishes (or is stopped).
    /// Used before listening so Nova doesn't transcribe its own voice.
    func speakAndWait(_ text: String) async {
        speak(text)
        guard isSpeaking else { return }
        await withCheckedContinuation { continuation in
            finishContinuation = continuation
        }
    }

    /// Suspends until the current utterance (if any) finishes.
    func waitUntilFinished() async {
        guard isSpeaking else { return }
        finishContinuation?.resume()
        await withCheckedContinuation { continuation in
            finishContinuation = continuation
        }
    }

    func replay() {
        guard let lastSpokenText else { return }
        speak(lastSpokenText)
    }

    func stop() {
        if synthesizer.isSpeaking || synthesizer.isPaused {
            synthesizer.stopSpeaking(at: .immediate)
        }
        // Treat a manual stop as the end of the current utterance.
        if let currentUtterance { finished(currentUtterance) }
    }

    fileprivate func finished(_ utterance: ObjectIdentifier) {
        // The delegate may hand back a different object than we queued, so also
        // accept the callback whenever the synthesizer has gone quiet.
        guard utterance == currentUtterance || !synthesizer.isSpeaking else { return }
        guard currentUtterance != nil else { return }
        currentUtterance = nil
        isSpeaking = false
        finishContinuation?.resume()
        finishContinuation = nil
        AudioRouting.deactivate()
    }
}

extension SpeechService: AVSpeechSynthesizerDelegate {
    // Delegate callbacks aren't guaranteed to arrive on the main thread,
    // so hop back to the main actor before touching state.
    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        let id = ObjectIdentifier(utterance)
        Task { @MainActor in self.finished(id) }
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        let id = ObjectIdentifier(utterance)
        Task { @MainActor in self.finished(id) }
    }
}
