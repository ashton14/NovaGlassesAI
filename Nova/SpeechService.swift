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
        utterance.voice = Self.preferredVoice
        // A touch slower than default with a tiny lead-in sounds more conversational,
        // and the short pause keeps Bluetooth from clipping the first syllable.
        utterance.rate = AVSpeechUtteranceDefaultSpeechRate * 0.96
        utterance.pitchMultiplier = 1.0
        utterance.preUtteranceDelay = 0.1
        // Don't let VoiceOver/Spoken Content settings swap our chosen voice back out.
        utterance.prefersAssistiveTechnologySettings = false

        lastSpokenText = trimmed
        currentUtterance = ObjectIdentifier(utterance)
        isSpeaking = true
        synthesizer.speak(utterance)
    }

    // MARK: Capture chime

    /// A short two-note "got it" chime, played through the same route as speech
    /// (the glasses when connected) the moment the photo is captured.
    func playCaptureChime() {
        do {
            try AudioRouting.configureForSpeaking()
        } catch {
            print("SpeechService: audio session error: \(error)")
        }
        // Off the main actor: creating the first player can block while audio starts up.
        Task.detached(priority: .userInitiated) {
            do {
                let player = try AVAudioPlayer(data: Self.chimeWAV)
                player.volume = 0.6
                player.play()
                // Keep the player alive until it finishes.
                try? await Task.sleep(for: .seconds(player.duration + 0.1))
            } catch {
                print("SpeechService: couldn't play the capture chime: \(error)")
            }
        }
    }

    /// 16-bit mono WAV of two quick rising sine notes (E6 → A6), each with a soft fade
    /// so they don't click. Generated once in memory; no bundled sound file needed.
    nonisolated private static let chimeWAV: Data = {
        let sampleRate = 44_100
        let notes: [(frequency: Double, seconds: Double)] = [(1318.5, 0.07), (1760.0, 0.11)]
        var samples: [Int16] = []
        for note in notes {
            let count = Int(note.seconds * Double(sampleRate))
            for i in 0..<count {
                let t = Double(i) / Double(sampleRate)
                // 5 ms attack, exponential decay.
                let envelope = min(1, t / 0.005) * exp(-t / (note.seconds * 0.45))
                let value = sin(2 * .pi * note.frequency * t) * envelope * 0.8
                samples.append(Int16(value * Double(Int16.max)))
            }
        }

        var data = Data()
        func append<T: FixedWidthInteger>(_ value: T) { withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) } }
        let byteCount = samples.count * 2
        data.append(contentsOf: Array("RIFF".utf8)); append(UInt32(36 + byteCount))
        data.append(contentsOf: Array("WAVEfmt ".utf8)); append(UInt32(16))
        append(UInt16(1)); append(UInt16(1))                       // PCM, mono
        append(UInt32(sampleRate)); append(UInt32(sampleRate * 2)) // sample rate, byte rate
        append(UInt16(2)); append(UInt16(16))                      // block align, bits per sample
        data.append(contentsOf: Array("data".utf8)); append(UInt32(byteCount))
        for sample in samples { append(sample) }
        return data
    }()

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

    // MARK: Voice selection

    /// The most natural-sounding installed voice for the user's language.
    /// Premium (neural) voices beat Enhanced, which beat the built-in compact
    /// voices. Novelty voices (Bells, Zarvox…) are skipped. Premium/Enhanced
    /// voices only exist once downloaded in Settings › Accessibility ›
    /// Spoken Content › Voices.
    static var preferredVoice: AVSpeechSynthesisVoice? {
        let current = Locale.current
        let languageCode = current.language.languageCode?.identifier ?? "en"
        let fullCode = AVSpeechSynthesisVoice.currentLanguageCode()

        let candidates = AVSpeechSynthesisVoice.speechVoices().filter { voice in
            voice.language.hasPrefix(languageCode)
                && !voice.voiceTraits.contains(.isNoveltyVoice)
        }

        func rank(_ voice: AVSpeechSynthesisVoice) -> Int {
            let quality: Int = switch voice.quality {
            case .premium: 300
            case .enhanced: 200
            default: 100
            }
            // Prefer the user's own region (en-US vs en-GB) at equal quality.
            return quality + (voice.language == fullCode ? 10 : 0)
        }

        return candidates.max { rank($0) < rank($1) }
            ?? AVSpeechSynthesisVoice(language: fullCode)
    }

    /// Display name and quality of the voice Nova will use, e.g. "Ava (Premium)".
    static var preferredVoiceDescription: String {
        guard let voice = preferredVoice else { return "System default" }
        let quality = switch voice.quality {
        case .premium: "Premium"
        case .enhanced: "Enhanced"
        default: "Standard"
        }
        return "\(voice.name) (\(quality))"
    }

    /// True when only the robotic compact voices are installed.
    static var hasNaturalVoiceInstalled: Bool {
        guard let voice = preferredVoice else { return false }
        return voice.quality == .premium || voice.quality == .enhanced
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
