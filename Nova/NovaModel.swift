import Foundation
import MWDATCore
import Observation
import UIKit

/// One answered question, kept for the result card and history list.
struct NovaResult: Identifiable {
    let id = UUID()
    let question: String
    let intent: QueryIntent
    let answer: SpatialAnswer
    let spokenText: String
    let image: UIImage?
    let date: Date
    /// Answered by the practice model (made-up numbers), not the real one.
    let isPractice: Bool
    /// Question → answer ready (just before speaking).
    var elapsed: Duration?
}

/// Nova's brain: wires "Hey Meta, open Nova" → "Yes?" → listen → photo →
/// spatial model → spoken answer. Also powers the in-app Measure button.
@Observable
@MainActor
final class NovaModel {
    enum Phase: Equatable {
        case idle, listening, findingPhoto, capturing, measuring, wakingServer

        var label: String {
            switch self {
            case .idle: "Ready"
            case .listening: "Listening…"
            case .findingPhoto: "Finding photo…"
            case .capturing: "Taking photo…"
            case .measuring: "Measuring…"
            case .wakingServer: "Waking up the server…"
            }
        }
    }

    static let exampleQuestion = "How far away is that ladder?"
    private static let historyLimit = 10

    // MARK: Settings (persisted)

    var units: MeasurementUnits = MeasurementUnits(rawValue: UserDefaults.standard.string(forKey: Keys.units) ?? "") ?? .imperial {
        didSet { UserDefaults.standard.set(units.rawValue, forKey: Keys.units) }
    }

    var useMockServer: Bool = UserDefaults.standard.object(forKey: Keys.useMock) as? Bool ?? false {
        didSet { UserDefaults.standard.set(useMockServer, forKey: Keys.useMock) }
    }

    var photoSource: PhotoSource = PhotoSource(rawValue: UserDefaults.standard.string(forKey: Keys.photoSource) ?? "") ?? .latestPhoto {
        didSet {
            UserDefaults.standard.set(photoSource.rawValue, forKey: Keys.photoSource)
            glasses.liveStreamEnabled = photoSource == .glassesCamera
        }
    }

    var serverURL: String = NovaModel.storedServerURL() {
        didSet { UserDefaults.standard.set(serverURL, forKey: Keys.serverURL) }
    }
    // MARK: State

    var question = ""
    private(set) var phase: Phase = .idle
    private(set) var lastResult: NovaResult?
    private(set) var history: [NovaResult] = []
    var errorMessage: String?

    /// Optional photo picked from the library. When set, Nova measures this photo
    /// instead of capturing from the glasses — handy for testing the model.
    private(set) var testPhoto: UIImage?
    @ObservationIgnored private var testPhotoData: Data?
    /// Lens FOV across the long side, only for photos from Nova's own iPhone camera.
    @ObservationIgnored private var testPhotoLensFOV: Double?
    var usesTestPhoto: Bool { testPhotoData != nil }

    let glasses: GlassesManager
    let speech: SpeechService
    let dictation: DictationService
    /// "Nova, …" wake word — only runs after the user switches it on.
    let wakeWord = WakeWordListener()

    @ObservationIgnored private var launchTask: Task<Void, Never>?

    // Test seams — production code leaves these at their defaults.
    /// Overrides the practice/real analyzer choice.
    @ObservationIgnored var analyzerOverride: (any SpatialAnalyzing)?
    /// Supplies the "latest photo" (defaults to the photo library).
    @ObservationIgnored var latestPhotoProvider: @Sendable () async throws -> Data = {
        try await PhotoLibrarySource.latestPhoto()
    }
    /// How long a request runs before Nova announces the server is waking up.
    /// Supplies a fresh live glasses frame, or `nil` to use the photo flow.
    @ObservationIgnored lazy var liveFrameProvider: () async -> Data? = { [weak self] in
        await self?.glasses.liveFrameJPEG(maxAge: .seconds(1))
    }
    @ObservationIgnored var wakeNoticeDelay: Duration = .seconds(3)
    @ObservationIgnored private var lastWarmUp: ContinuousClock.Instant?

    init(glasses: GlassesManager, speech: SpeechService = SpeechService(), dictation: DictationService = DictationService()) {
        self.glasses = glasses
        self.speech = speech
        self.dictation = dictation

        wakeWord.onQuestion = { [weak self] question in
            Task { await self?.handleWakeQuestion(question) }
        }
        // Live camera: start when the glasses connect (via the camera), when "Nova"
        // is heard, or on any question; warm the server whenever it starts.
        glasses.liveStreamEnabled = photoSource == .glassesCamera
        glasses.onLiveStreamStarted = { [weak self] in self?.warmUpServer() }
        wakeWord.onWakeHeard = { [weak self] in self?.glasses.startLiveStream() }

        // React to every "Hey Meta, open Nova".
        launchTask = Task { [weak self, launches = glasses.launchRequests] in
            for await launch in launches {
                await self?.handleVoiceLaunch(launch)
            }
        }
    }

    isolated deinit {
        launchTask?.cancel()
        wakeWord.stop()
    }

    // MARK: Wake word ("Nova, how far away is that ladder?")

    var isWakeWordOn: Bool { wakeWord.isOn }

    func setWakeWord(_ on: Bool) async {
        if on {
            guard !wakeWord.isOn else { return }
            if dictation.isListening { dictation.stop() }
            speech.stop()
            errorMessage = nil
            glasses.startLiveStream()
            do {
                try await wakeWord.start()
            } catch {
                errorMessage = error.localizedDescription
            }
        } else {
            wakeWord.stop()
        }
    }

    // MARK: App open

    /// Runs each time the app becomes active: wakes the server, reconnects the
    /// glasses, and starts listening for "Nova".
    ///
    /// Connecting brings up the glasses camera; with the glasses camera as the photo
    /// source the live stream then starts, which joins the glasses' Wi-Fi.
    /// Never starts registration (it would bounce to the Meta AI app on every
    /// launch) — the first-time "Connect" still has to be tapped once.
    func autoStart() async {
        warmUpServer()
        glasses.autoConnect()
        print("Nova: auto-start (already listening: \(wakeWord.isOn))")
        // "Listen for Nova" always turns on when the app opens.
        if !wakeWord.isOn {
            await setWakeWord(true)
            print(wakeWord.isOn ? "Nova: listening for “Nova”" : "Nova: couldn't start listening: \(errorMessage ?? "unknown")")
        } else if wakeWord.isOn {
            // Already listening: make sure the live camera (glasses Wi-Fi) is up.
            glasses.startLiveStream()
        }
    }

    /// Answers a question heard after "Nova", then goes back to listening.
    private func handleWakeQuestion(_ text: String) async {
        defer { wakeWord.resume() }
        let cleaned = QueryText.clean(text)
        guard phase == .idle, !cleaned.isEmpty else { return }
        question = cleaned
        await ask(cleaned)
        // Stay muted until Nova finishes talking so it doesn't hear itself
        // (capped, so a missed "finished" callback can never leave it stuck).
        let deadline = ContinuousClock.now + .seconds(20)
        while speech.isSpeaking, ContinuousClock.now < deadline {
            try? await Task.sleep(for: .milliseconds(200))
        }
        try? await Task.sleep(for: .milliseconds(300))
    }

    var canMeasure: Bool {
        guard phase == .idle else { return false }
        return usesTestPhoto || photoSource == .latestPhoto || (glasses.isCameraReady && !glasses.isCapturing)
    }

    /// Sets (or clears, with `nil`) the photo used instead of the glasses camera.
    /// - Parameter lensFOVDegrees: The camera's FOV across the photo's long side —
    ///   pass it only for iPhone camera photos (`PhoneCamera`). Library photos leave
    ///   it `nil`; their EXIF Make/Model decides instead (`CameraFOV.libraryPhotoDegrees`).
    func setTestPhoto(_ data: Data?, lensFOVDegrees: Double? = nil) {
        guard let data, let image = UIImage(data: data) else {
            if data != nil { errorMessage = "That photo couldn't be opened. Try another one." }
            testPhotoData = nil
            testPhotoLensFOV = nil
            testPhoto = nil
            return
        }
        testPhotoData = data
        testPhotoLensFOV = lensFOVDegrees
        testPhoto = image
    }

    // MARK: Hands-free flow

    private func handleVoiceLaunch(_ launch: LaunchApp) async {
        // Answer Meta right away so the glasses don't hang waiting on us.
        let delivered = await launch.responseHandle.sendSuccess(actionOutput: "Nova is listening.")
        print("Nova: “Hey Meta, start Nova” received (reply delivered: \(delivered))")
        // "Hey Meta, start Nova" = turn on "Listen for Nova". (Avoid saying "Nova"
        // out loud here — the wake word would hear it.)
        if !wakeWord.isOn {
            await setWakeWord(true)
        }
        guard phase == .idle else { return }
        if wakeWord.isOn {
            speech.speak("I'm listening. Ask me anything.")
        } else {
            speech.speak("Open the app to allow the microphone.")
        }
    }

    /// Says "Yes?", listens for one question through the glasses mic, then answers it.
    /// Also used by the in-app "Try hands-free" button to simulate "Hey Meta, open Nova".
    func listenAndAnswer() async {
        guard phase == .idle else { return }
        // The wake word already owns the mic; just tell the user how to ask.
        guard !wakeWord.isOn else {
            speech.speak("Just say Nova, then your question.")
            return
        }
        errorMessage = nil
        if dictation.isListening { dictation.stop() }

        await speech.speakAndWait("Yes?")

        phase = .listening
        let heard: String
        do {
            heard = try await dictation.listenForQuestion()
        } catch {
            phase = .idle
            errorMessage = error.localizedDescription
            speech.speak("I can't hear you right now. Check the microphone permission.")
            return
        }
        phase = .idle

        let cleaned = QueryText.clean(heard)
        guard !cleaned.isEmpty else {
            speech.speak("I didn't catch that.")
            return
        }
        question = cleaned
        await ask(cleaned)
    }

    // MARK: Core pipeline

    /// Photo → model → spoken answer for one question.
    func ask(_ rawQuestion: String) async {
        guard phase == .idle else { return }
        errorMessage = nil
        speech.stop()
        if dictation.isListening { dictation.stop() }

        let cleaned = QueryText.clean(rawQuestion)
        guard !cleaned.isEmpty else {
            errorMessage = "Ask a question first, like “\(Self.exampleQuestion)”"
            return
        }
        let intent = QueryIntent.parse(cleaned)
        let askedAt = ContinuousClock.now
        // Keeps the live camera running (or restarts it for next time).
        glasses.startLiveStream()
        let isPracticeRun = analyzerOverride == nil && useMockServer

        let analyzer: any SpatialAnalyzing
        do {
            analyzer = try analyzerOverride
                ?? (useMockServer ? MockSpatialService() : NovaServerClient(baseURLString: serverURL))
        } catch {
            errorMessage = error.localizedDescription
            return
        }

        defer { phase = .idle }
        do {
            let rawJPEG: Data
            var maxLongEdge = isPracticeRun ? 1024 : NovaServerClient.maxImageLongEdge
            // Glasses photos send no fov_deg so the server uses its calibrated,
            // orientation-aware Ray-Ban Meta default. iPhone camera photos send the
            // lens FOV; library photos send one only if their EXIF says iPhone.
            var lensFOV: Double?
            var isLibraryPhoto = false
            if let testPhotoData {
                rawJPEG = testPhotoData
                lensFOV = testPhotoLensFOV
                isLibraryPhoto = lensFOV == nil
            } else if photoSource == .glassesCamera, let frame = await liveFrameProvider() {
                // What the glasses see right now (≤ 1 s old) — already 1280 px JPEG 0.8.
                rawJPEG = frame
                maxLongEdge = min(maxLongEdge, LiveFrameEncoder.maxLongEdge)
                print("Nova: using live frame (\(frame.count / 1024) KB)")
            } else {
                switch photoSource {
                case .latestPhoto:
                    phase = .findingPhoto
                    rawJPEG = try await latestPhotoProvider()
                    isLibraryPhoto = true
                    print("Nova: using latest library photo (\(rawJPEG.count / 1024) KB)")
                case .glassesCamera:
                    phase = .capturing
                    rawJPEG = try await glasses.capturePhoto()
                    print("Nova: got \(rawJPEG.count / 1024) KB photo from the glasses")
                }
            }
            // Let the user know the picture's taken and they can move their head.
            speech.playCaptureChime()
            let prepared = try await ImagePreparer.prepareForUpload(
                rawJPEG,
                maxLongEdge: maxLongEdge
            )
            let imageReadyAt = ContinuousClock.now
            // Resizing doesn't change the FOV; orientation does (portrait = short side).
            // EXIF is read from the original — the upload has none.
            let fov: Double? = if let lensFOV {
                CameraFOV.horizontalDegrees(longSideDegrees: lensFOV, width: prepared.width, height: prepared.height)
            } else if isLibraryPhoto {
                CameraFOV.libraryPhotoDegrees(imageData: rawJPEG, width: prepared.width, height: prepared.height)
            } else {
                nil
            }
            print("Nova: fov_deg \(fov.map { "\($0)°" } ?? "not sent (server uses its calibrated default)")")

            phase = .measuring
            // The server scales to zero; if it's slow, it's probably starting a GPU.
            let wakeNotice = Task { [weak self, wakeNoticeDelay] in
                try? await Task.sleep(for: wakeNoticeDelay)
                guard !Task.isCancelled, let self, self.phase == .measuring else { return }
                self.phase = .wakingServer
                self.speech.speak("One moment...")
            }
            defer { wakeNotice.cancel() }
            let answer = try await analyzer.analyze(SpatialQuery(
                imageJPEG: prepared.data,
                question: cleaned,
                intent: intent,
                units: units,
                imageWidth: prepared.width,
                imageHeight: prepared.height,
                fovDegrees: fov
            ))

            let answeredAt = ContinuousClock.now
            // Trust the server's reading of the question; the keyword guess is for older servers.
            let answeredIntent = answer.askedIntent ?? intent
            let sentence = MeasurementSpeaker.sentence(for: answer, intent: answeredIntent, units: units)
            let result = NovaResult(
                question: cleaned,
                intent: answeredIntent,
                answer: answer,
                spokenText: sentence,
                image: UIImage(data: prepared.data).map { ImagePreparer.outlining(
                    answer.measuredRegions.isEmpty
                        ? [answer.measuredBox].compactMap { $0 }.map { MeasuredRegion(box: $0, label: nil) }
                        : answer.measuredRegions,
                    on: $0
                ) },
                date: .now,
                isPractice: isPracticeRun,
                elapsed: .now - askedAt
            )
            lastResult = result
            history.insert(result, at: 0)
            if history.count > Self.historyLimit { history.removeLast(history.count - Self.historyLimit) }

            speech.speak(sentence)
            print("Nova timing: image \(Self.seconds(imageReadyAt - askedAt)), server \(Self.seconds(answeredAt - imageReadyAt)), question → speaking \(Self.seconds(.now - askedAt))")
        } catch is CancellationError {
            // Nothing to report.
        } catch {
            print("Nova: couldn't answer “\(cleaned)”: \(error)")
            let message: String = if let urlError = error as? URLError {
                "Network error: \(urlError.localizedDescription)"
            } else {
                (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
            }
            errorMessage = message
            // Hands-free users can't see the screen, so say it too.
            if let sourceError = error as? PhotoLibrarySource.SourceError {
                speech.speak(sourceError.spokenText)
            } else if let serverError = error as? NovaServerError {
                speech.speak(serverError.spokenText)
            } else {
                speech.speak("Sorry, I couldn't measure that.")
            }
        }
    }

    private static func seconds(_ duration: Duration) -> String {
        duration.formatted(.units(allowed: [.seconds], fractionalPart: .show(length: 2)))
    }

    // MARK: Server warm-up

    /// Fire-and-forget `GET /health` so a sleeping server starts before the first
    /// real question. Called on app open / foreground and when the glasses connect.
    func warmUpServer() {
        guard !useMockServer else { return }
        // At most once a minute.
        if let lastWarmUp, ContinuousClock.now - lastWarmUp < .seconds(60) { return }
        lastWarmUp = .now
        let url = serverURL
        Task.detached {
            do {
                let health = try await NovaServerClient(baseURLString: url).health()
                print("Nova server: warm (\(health.status), \(health.depthModel ?? "?") on \(health.device ?? "?"))")
            } catch {
                print("Nova server: warm-up failed: \(error.localizedDescription)")
            }
        }
    }

    // MARK: In-app dictation (mic button)

    func toggleDictation() async {
        guard !wakeWord.isOn else {
            errorMessage = "Turn off “Listen for Nova” to use the mic button."
            return
        }
        if dictation.isListening {
            let text = dictation.stop().trimmingCharacters(in: .whitespacesAndNewlines)
            if !text.isEmpty { question = QueryText.clean(text) }
            return
        }
        speech.stop()
        do {
            try await dictation.start()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    /// Saved server URL, replacing the old placeholder with the Nova server.
    private static func storedServerURL() -> String {
        guard let saved = UserDefaults.standard.string(forKey: Keys.serverURL),
              !saved.isEmpty, !saved.contains("YOUR_SERVER_URL") else {
            return NovaServerClient.defaultBaseURL
        }
        return saved
    }

    private enum Keys {
        static let units = "units"
        static let useMock = "useMockServer"
        static let serverURL = "serverURL"
        static let photoSource = "photoSource"
    }
}

// MARK: - Image preparation

nonisolated enum ImagePreparer {
    static let jpegQuality: CGFloat = 0.8

    struct PreparedImage: Sendable {
        let data: Data
        let width: Int
        let height: Int
    }

    enum PreparationError: LocalizedError {
        case unreadableImage
        var errorDescription: String? { "The captured photo couldn't be decoded." }
    }

    /// Downscales so the long edge is ≤ `maxLongEdge` px and re-encodes as ~80% JPEG.
    /// Runs off the main actor.
    @concurrent
    static func prepareForUpload(_ data: Data, maxLongEdge: CGFloat = 2048) async throws -> PreparedImage {
        guard let image = UIImage(data: data) else { throw PreparationError.unreadableImage }

        let pixelWidth = image.size.width * image.scale
        let pixelHeight = image.size.height * image.scale
        let ratio = min(1, maxLongEdge / max(pixelWidth, pixelHeight))
        let target = CGSize(width: (pixelWidth * ratio).rounded(), height: (pixelHeight * ratio).rounded())

        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = true
        let renderer = UIGraphicsImageRenderer(size: target, format: format)
        // Drawing through UIImage also bakes in the EXIF orientation.
        let jpeg = renderer.jpegData(withCompressionQuality: jpegQuality) { _ in
            image.draw(in: CGRect(origin: .zero, size: target))
        }
        return PreparedImage(data: jpeg, width: Int(target.width), height: Int(target.height))
    }

    /// Draws the server's measured regions (pixels of the uploaded photo) on it,
    /// so the result card shows what was measured. The first is yellow, any others cyan.
    /// With several objects, each gets its label in a small tag on its outline.
    static func outlining(_ regions: [MeasuredRegion], on image: UIImage) -> UIImage {
        let size = CGSize(width: image.size.width * image.scale, height: image.size.height * image.scale)
        let bounds = CGRect(origin: .zero, size: size)
        let visible = regions.enumerated().filter { $0.element.box.intersects(bounds) }
        guard !visible.isEmpty else { return image }
        let showsLabels = regions.count > 1
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        return UIGraphicsImageRenderer(size: size, format: format).image { context in
            image.draw(in: bounds)
            let line = max(3, min(size.width, size.height) / 150)
            context.cgContext.setLineWidth(line)
            for (index, region) in visible {
                let color = index == 0 ? UIColor.systemYellow : UIColor.systemCyan
                color.setStroke()
                context.cgContext.stroke(region.box.insetBy(dx: line / 2, dy: line / 2))
                if showsLabels, let label = region.label, !label.isEmpty {
                    drawTag(label, color: color, above: region.box.intersection(bounds), in: bounds, line: line)
                }
            }
        }
    }

    /// A filled tag with dark text, just above the box (or inside its top if there's no room).
    private static func drawTag(_ text: String, color: UIColor, above box: CGRect, in bounds: CGRect, line: CGFloat) {
        let fontSize = max(14, min(bounds.width, bounds.height) / 26)
        let attributes: [NSAttributedString.Key: Any] = [
            .font: UIFont.systemFont(ofSize: fontSize, weight: .semibold),
            .foregroundColor: UIColor.black,
        ]
        let string = NSAttributedString(string: text, attributes: attributes)
        let padding = fontSize * 0.3
        let textSize = string.size()
        var tag = CGRect(x: box.minX, y: box.minY - textSize.height - padding * 2,
                         width: min(textSize.width + padding * 2, bounds.width), height: textSize.height + padding * 2)
        if tag.minY < bounds.minY { tag.origin.y = box.minY + line }
        tag.origin.x = min(max(tag.minX, bounds.minX), bounds.maxX - tag.width)
        color.setFill()
        UIBezierPath(roundedRect: tag, cornerRadius: padding).fill()
        string.draw(with: tag.insetBy(dx: padding, dy: padding), options: [.usesLineFragmentOrigin, .truncatesLastVisibleLine], context: nil)
    }
}
