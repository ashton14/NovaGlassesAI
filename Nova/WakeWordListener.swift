import AVFoundation
import Observation
import Speech

/// Always-on "Nova, …" wake word.
///
/// Runs only while switched on in the app. Listens through the glasses' mic
/// (Bluetooth HFP) with on-device speech recognition, and keeps running in the
/// background (the `audio` background mode) as long as the mic stays active —
/// so the audio engine is never stopped between questions, only muted.
///
/// Flow: hears "Nova" → captures the words after it → after a short pause,
/// hands the question to `onQuestion` and mutes itself until `resume()`.
@Observable
@MainActor
final class WakeWordListener {
    enum State: Equatable {
        case off
        /// Listening for "Nova".
        case waiting
        /// Heard "Nova"; capturing the question.
        case hearing
        /// Busy answering; the mic is muted so Nova doesn't hear itself.
        case paused
    }

    private(set) var state: State = .off
    /// Live text heard after the wake word.
    private(set) var heardText = ""

    /// Called with each question spoken after "Nova". Call `resume()` when done answering.
    @ObservationIgnored var onQuestion: ((String) -> Void)?
    /// Called the moment "Nova" is heard (before the question is finished).
    @ObservationIgnored var onWakeHeard: (() -> Void)?

    /// How long a pause ends the question.
    private let endOfQuestionSilence: Duration = .milliseconds(1300)
    /// Give up if nothing follows "Nova" for this long.
    private let wakeTimeout: Duration = .seconds(8)
    /// Recycle the recognition task periodically so transcripts stay short.
    private let recycleInterval: Duration = .seconds(50)

    @ObservationIgnored private let recognizer = SFSpeechRecognizer(locale: Locale.current)
    @ObservationIgnored private var engine: AVAudioEngine?
    @ObservationIgnored private let feed = AudioFeed()
    @ObservationIgnored private var task: SFSpeechRecognitionTask?
    @ObservationIgnored private var generation = 0
    @ObservationIgnored private var taskStartedAt = ContinuousClock.now
    @ObservationIgnored private var commandChangedAt = ContinuousClock.now
    @ObservationIgnored private var wakeHeardAt = ContinuousClock.now
    @ObservationIgnored private var pollTask: Task<Void, Never>?
    @ObservationIgnored private var observers: [any NSObjectProtocol] = []
    /// Number of words up to and including "Nova" in the current transcript —
    /// used if the recognizer later rewrites "Nova" into something else.
    @ObservationIgnored private var wordsThroughWake = 0
    /// After "Nova" the recognizer started a fresh transcript, so everything
    /// it hears now is the question (no wake word needed).
    @ObservationIgnored private var capturingFreshQuestion = false
    @ObservationIgnored private let chimePlayer = AVAudioPlayerNode()
    @ObservationIgnored private let chime = WakeWordListener.makeChime()

    var isOn: Bool { state != .off }

    // MARK: Lifecycle

    func start() async throws {
        guard state == .off else { return }
        try await DictationService.requestPermissions()
        guard let recognizer, recognizer.isAvailable else {
            throw DictationService.DictationError.recognizerUnavailable
        }

        // Keep the mic session alive while speaking answers (see AudioRouting).
        AudioRouting.holdsMicrophone = true
        let engine = AVAudioEngine()
        do {
            try AudioRouting.configureForListening()
            Self.installTap(on: engine.inputNode, feed: feed)
            attachChime(to: engine)
            engine.prepare()
            try engine.start()
        } catch {
            engine.inputNode.removeTap(onBus: 0)
            AudioRouting.holdsMicrophone = false
            AudioRouting.deactivate()
            throw error
        }
        self.engine = engine
        state = .waiting
        restartRecognition()
        observeAudioChanges()

        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(250))
                self?.tick()
            }
        }
    }

    func stop() {
        guard state != .off else { return }
        state = .off
        heardText = ""
        pollTask?.cancel()
        pollTask = nil
        observers.forEach { NotificationCenter.default.removeObserver($0) }
        observers = []
        task?.cancel()
        task = nil
        feed.setRequest(nil)
        chimePlayer.stop()
        engine?.stop()
        engine?.inputNode.removeTap(onBus: 0)
        if let engine, chimePlayer.engine != nil { engine.detach(chimePlayer) }
        engine = nil
        AudioRouting.holdsMicrophone = false
        AudioRouting.deactivate()
    }

    /// Unmutes and starts listening for "Nova" again after an answer.
    func resume() {
        guard state == .paused else { return }
        feed.setMuted(false)
        restartRecognition()
    }

    // MARK: Recognition

    /// Starts a fresh recognition task. With `keepHearing`, Nova already heard its
    /// name and is waiting for the question, so the new transcript is the question.
    private func restartRecognition(keepHearing: Bool = false) {
        task?.cancel()
        task = nil
        guard state != .off, let recognizer else { return }

        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        request.contextualStrings = ["Nova"]
        if recognizer.supportsOnDeviceRecognition {
            request.requiresOnDeviceRecognition = true
        }
        feed.setRequest(request)

        generation += 1
        let current = generation
        taskStartedAt = .now
        heardText = ""
        capturingFreshQuestion = keepHearing
        state = keepHearing ? .hearing : .waiting
        task = Self.startRecognition(recognizer: recognizer, request: request) { [weak self] text, isDone in
            Task { @MainActor in self?.handle(text: text, isDone: isDone, generation: current) }
        }
    }

    private func handle(text: String?, isDone: Bool, generation: Int) {
        // Ignore late callbacks from a recycled task.
        guard generation == self.generation, state == .waiting || state == .hearing else { return }

        if let text {
            #if DEBUG
            print("Nova heard [\(state)]: \(text)")
            #endif
            var command: String?
            if state == .waiting {
                if let found = Self.command(after: text) {
                    state = .hearing
                    wakeHeardAt = .now
                    commandChangedAt = .now
                    wordsThroughWake = Self.wordCount(text) - Self.wordCount(found)
                    playChime()
                    onWakeHeard?()
                    command = found
                }
            } else if capturingFreshQuestion {
                command = Self.command(after: text) ?? Self.trimmed(text)
            } else {
                // Prefer the text after "Nova"; if the recognizer rewrote "Nova",
                // fall back to skipping the same number of words.
                command = Self.command(after: text)
                    ?? Self.trimmed(Self.words(text).dropFirst(wordsThroughWake).joined(separator: " "))
            }
            if let command, command != heardText {
                heardText = command
                commandChangedAt = .now
            }
        }

        if isDone {
            if state == .hearing, !heardText.isEmpty {
                deliver()
            } else if state == .hearing {
                // Said just "Nova" and paused — keep waiting for the question.
                restartRecognition(keepHearing: true)
            } else if ContinuousClock.now - taskStartedAt < .seconds(1) {
                // Failing instantly (e.g. recognizer busy) — back off instead of spinning.
                let current = self.generation
                Task { [weak self] in
                    try? await Task.sleep(for: .seconds(1))
                    guard let self, self.generation == current, self.state == .waiting else { return }
                    self.restartRecognition()
                }
            } else {
                restartRecognition()
            }
        }
    }

    private func tick() {
        let now = ContinuousClock.now
        switch state {
        case .hearing:
            if !heardText.isEmpty, now - commandChangedAt >= endOfQuestionSilence {
                deliver()
            } else if heardText.isEmpty, now - wakeHeardAt >= wakeTimeout {
                restartRecognition()
            }
        case .waiting:
            if now - taskStartedAt >= recycleInterval { restartRecognition() }
        case .off, .paused:
            break
        }
    }

    private func deliver() {
        let question = heardText
        state = .paused
        feed.setMuted(true)
        task?.cancel()
        task = nil
        feed.setRequest(nil)
        onQuestion?(question)
    }

    /// The words after the last "Nova" in `text`, or `nil` if the wake word wasn't said.
    static func command(after text: String) -> String? {
        let wake = /\b(nova|no va)\b/.ignoresCase()
        guard let match = text.matches(of: wake).last else { return nil }
        return trimmed(String(text[match.range.upperBound...]))
    }

    private static func trimmed(_ text: String) -> String {
        text.trimmingCharacters(in: CharacterSet(charactersIn: " ,.:;!?-").union(.whitespacesAndNewlines))
    }

    private static func words(_ text: String) -> [Substring] {
        text.split(whereSeparator: \.isWhitespace)
    }

    private static func wordCount(_ text: String) -> Int { words(text).count }

    // MARK: Activation chime

    private func attachChime(to engine: AVAudioEngine) {
        guard let chime else { return }
        if chimePlayer.engine == nil { engine.attach(chimePlayer) }
        engine.connect(chimePlayer, to: engine.mainMixerNode, format: chime.format)
    }

    /// A short rising two-note chime, played through the glasses when "Nova" is heard.
    private func playChime() {
        guard let chime, let engine, engine.isRunning, chimePlayer.engine != nil else { return }
        chimePlayer.scheduleBuffer(chime, at: nil, options: .interrupts)
        if !chimePlayer.isPlaying { chimePlayer.play() }
    }

    private static func makeChime() -> AVAudioPCMBuffer? {
        let sampleRate = 44_100.0
        let notes: [(frequency: Double, seconds: Double)] = [(880, 0.09), (1320, 0.14)]
        let totalFrames = AVAudioFrameCount(notes.reduce(0) { $0 + $1.seconds } * sampleRate) + 16
        guard
            let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1),
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: totalFrames),
            let samples = buffer.floatChannelData?[0]
        else { return nil }

        var frame = 0
        for note in notes {
            let count = Int(note.seconds * sampleRate)
            for i in 0..<count {
                let t = Double(i) / sampleRate
                // Quick fade in/out so the tone doesn't click.
                let envelope = min(1, Double(i) / 200) * min(1, Double(count - i) / 800)
                samples[frame] = Float(sin(2 * .pi * note.frequency * t) * 0.35 * envelope)
                frame += 1
            }
        }
        buffer.frameLength = AVAudioFrameCount(frame)
        return buffer
    }

    // MARK: Audio interruptions / route changes

    private func observeAudioChanges() {
        let center = NotificationCenter.default
        // Phone calls, Siri, etc. — restart once they end.
        observers.append(center.addObserver(
            forName: AVAudioSession.interruptionNotification, object: nil, queue: .main
        ) { [weak self] note in
            let type = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
            guard type == AVAudioSession.InterruptionType.ended.rawValue else { return }
            Task { @MainActor in self?.restartEngine() }
        })
        // Glasses connect/disconnect changes the input; the engine stops itself.
        observers.append(center.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: nil, queue: .main
        ) { [weak self] _ in
            Task { @MainActor in self?.restartEngine() }
        })
    }

    private func restartEngine() {
        guard state != .off, let engine else { return }
        engine.stop()
        engine.inputNode.removeTap(onBus: 0)
        try? AudioRouting.configureForListening()
        Self.installTap(on: engine.inputNode, feed: feed)
        attachChime(to: engine)
        engine.prepare()
        do {
            try engine.start()
        } catch {
            print("WakeWordListener: couldn't restart audio: \(error)")
            return
        }
        if state != .paused { restartRecognition() }
    }

    // MARK: Background-thread callbacks
    //
    // Built in `nonisolated` functions so the closures don't inherit MainActor
    // isolation (they run on audio / recognition threads).

    nonisolated private static func installTap(on input: AVAudioInputNode, feed: AudioFeed) {
        let format = input.outputFormat(forBus: 0)
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
            feed.append(buffer)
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
}

/// Routes mic buffers from the audio thread to the current recognition request.
/// Swapping requests (or muting) never touches the running audio engine.
nonisolated private final class AudioFeed: @unchecked Sendable {
    private let lock = NSLock()
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var muted = false

    func setRequest(_ newRequest: SFSpeechAudioBufferRecognitionRequest?) {
        lock.withLock {
            request?.endAudio()
            request = newRequest
        }
    }

    func setMuted(_ isMuted: Bool) {
        lock.withLock { muted = isMuted }
    }

    func append(_ buffer: AVAudioPCMBuffer) {
        let target = lock.withLock { muted ? nil : request }
        target?.append(buffer)
    }
}
