import Foundation
import MWDATCamera
import MWDATCore
import Observation
import Synchronization
import UIKit

// MARK: - Errors

nonisolated enum GlassesError: LocalizedError, Equatable {
    case notRegistered
    case cameraPermissionDenied
    case cameraUnavailable
    case cameraNotReady
    case captureInProgress
    case captureRejected
    case captureTimedOut
    case captureFailed
    case localNetworkDenied

    var errorDescription: String? {
        switch self {
        case .notRegistered: "Glasses aren't connected yet. Tap “Connect Glasses”."
        case .cameraPermissionDenied: "Camera permission was denied in the Meta AI app."
        case .cameraUnavailable: "Couldn't attach the glasses camera. Make sure the glasses are on and worn."
        case .cameraNotReady: "The glasses camera isn't streaming yet. Wait for “Camera ready”."
        case .captureInProgress: "A photo is already being captured."
        case .captureRejected: "The glasses rejected the photo request."
        case .captureTimedOut: "Timed out waiting for the photo from the glasses."
        case .captureFailed: "Couldn't get an image from the glasses."
        case .localNetworkDenied: "Local Network access is required to receive camera data. Enable it in Settings → Privacy → Local Network."
        }
    }
}

// MARK: - Video streaming hook

/// Receives every decoded camera frame **off the main actor**.
///
/// TODO(video): To add continuous video analysis later, call
/// `glassesManager.setVideoFrameHandler { image in ... }` — e.g. throttle to 1 fps
/// and push frames to a streaming endpoint. Nothing else in the app needs to change:
/// the camera stream is already running whenever `isCameraReady` is true.
typealias VideoFrameHandler = @Sendable (UIImage) -> Void

/// Thread-safe tap on `Stream.videoFramePublisher`.
/// Frames are only converted to `UIImage` when someone actually wants one.
nonisolated final class FrameTap: Sendable {
    private struct State {
        var waiter: (id: UInt64, continuation: CheckedContinuation<UIImage?, Never>)?
        var nextID: UInt64 = 0
        var handler: VideoFrameHandler?
        /// Live mode: decode every frame and keep only the newest one.
        var keepsLatest = false
        var latest: (image: UIImage, at: ContinuousClock.Instant)?
    }

    private let state = Mutex(State())
    private let decoder = HEVCFrameDecoder()

    func setHandler(_ handler: VideoFrameHandler?) {
        decoder.reset()
        state.withLock { $0.handler = handler }
    }

    /// Called on the SDK's frame thread.
    func deliver(_ frame: VideoFrame) {
        let wantsFrame = state.withLock { $0.keepsLatest || $0.waiter != nil || $0.handler != nil }
        guard wantsFrame else { return }

        // Compressed frames can't be decoded until a keyframe arrives; keep the
        // waiter in place until one decodes successfully.
        guard let image = decoder.image(from: frame.sampleBuffer) else { return }

        let (waiter, handler) = state.withLock { state in
            defer { state.waiter = nil }
            if state.keepsLatest { state.latest = (image, .now) }
            return (state.waiter?.continuation, state.handler)
        }
        waiter?.resume(returning: image)
        handler?(image)
    }

    /// Turns live mode on/off. Off also forgets the stored frame.
    func setKeepsLatest(_ on: Bool) {
        state.withLock { state in
            if on != state.keepsLatest, state.handler == nil { decoder.reset() }
            state.keepsLatest = on
            if !on { state.latest = nil }
        }
    }

    /// The newest live frame, if it's no older than `maxAge`.
    func latestFrame(maxAge: Duration) -> UIImage? {
        state.withLock { state in
            guard let latest = state.latest, ContinuousClock.now - latest.at <= maxAge else { return nil }
            return latest.image
        }
    }

    /// Waits for the next decodable frame, or returns `nil` after `timeout`.
    func nextFrame(timeout: Duration) async -> UIImage? {
        // Start from a clean decoder so stale reference frames can't corrupt output
        // (unless frames are already flowing continuously).
        if state.withLock({ $0.handler == nil && !$0.keepsLatest }) { decoder.reset() }
        return await withCheckedContinuation { continuation in
            let (id, previous) = state.withLock { state in
                state.nextID += 1
                let previous = state.waiter?.continuation
                state.waiter = (state.nextID, continuation)
                return (state.nextID, previous)
            }
            previous?.resume(returning: nil)

            Task { [weak self] in
                try? await Task.sleep(for: timeout)
                self?.expireWaiter(id: id)
            }
        }
    }

    func cancelWaiter() {
        let waiter = state.withLock { state in
            defer { state.waiter = nil }
            return state.waiter?.continuation
        }
        waiter?.resume(returning: nil)
    }

    private func expireWaiter(id: UInt64) {
        let waiter = state.withLock { state -> CheckedContinuation<UIImage?, Never>? in
            guard state.waiter?.id == id else { return nil }
            defer { state.waiter = nil }
            return state.waiter?.continuation
        }
        waiter?.resume(returning: nil)
    }
}

// MARK: - Glasses manager

/// Owns everything related to the Meta glasses: registration, the `DeviceSession`
/// lifecycle, the `Camera` capability, and photo capture.
@Observable
@MainActor
final class GlassesManager {
    // MARK: Observable state

    private(set) var registrationState: RegistrationState
    private(set) var connectedDeviceCount = 0
    /// `.idle`, `.starting`, `.started`, `.paused`, `.stopping`, `.stopped`
    private(set) var sessionState: DeviceSessionState = .idle
    private(set) var streamState: StreamState = .stopped
    /// Photo-only camera mode (no video): `.started` means stills can be captured.
    private(set) var photoState: PhotoState = .stopped
    private(set) var isCapturing = false
    /// True while the live camera stream is delivering frames.
    private(set) var isLiveStreaming = false

    /// Set by `NovaModel`. When on, the camera keeps a low-rate live stream running
    /// so a question can use what the glasses see right now (no photo round-trip).
    /// Needs a paid Apple developer team (Hotspot Configuration); on a free team the
    /// stream just fails quietly and Nova uses the normal photo flow.
    var liveStreamEnabled = false {
        didSet {
            guard liveStreamEnabled != oldValue else { return }
            if liveStreamEnabled { startLiveStream() } else { stopLiveStream() }
        }
    }
    /// Called each time the live stream starts delivering frames (used to warm the server).
    @ObservationIgnored var onLiveStreamStarted: (() -> Void)?
    /// What the SDK currently sees for each linked pair of glasses (for troubleshooting).
    private(set) var deviceDiagnostics: String?
    var lastError: String?

    var isRegistered: Bool { registrationState == .registered }
    var isRegistering: Bool { registrationState == .registering }
    var isSessionStarting: Bool { sessionState == .starting }
    var hasSession: Bool { session != nil }
    /// Ready for a capture: either stills (photo mode) or live frames (live mode).
    var isCameraReady: Bool { photoState == .started || (liveStreamWanted && streamState == .streaming) }

    /// Simple connection summary for the UI (independent of the camera).
    enum Connection { case notConnected, connecting, connected }
    var connection: Connection {
        if sessionState == .started || sessionState == .paused { return .connected }
        if isRegistering || isSessionStarting || hasSession { return .connecting }
        return .notConnected
    }

    /// The glasses' Wi-Fi link (used by the live camera), for the toolbar pill.
    enum WiFiLink { case off, pairing, joining, connected }
    var wiFiLink: WiFiLink {
        if pendingWiFiAwarePairing != nil { return .pairing }
        if isLiveStreaming { return .connected }
        if liveStreamWanted, streamState == .starting || streamState == .waitingForDevice { return .joining }
        // Photo mode asks for the same Wi-Fi link while it starts.
        if photoState == .starting || cameraSwitch != nil { return .joining }
        return .off
    }

    var statusText: String {
        if registrationState == .registering { return "Registering in Meta AI…" }
        guard isRegistered else { return "Not connected" }
        if isCameraReady { return "Camera ready" }
        switch sessionState {
        case .starting: return "Starting session…"
        case .started:
            return photoState == .starting ? "Starting camera…" : "Waiting for camera permission…"
        case .paused: return "Session paused"
        case .stopping: return "Stopping…"
        default:
            return connectedDeviceCount == 0 ? "Registered · no glasses nearby" : "Registered · tap Connect"
        }
    }

    // MARK: Private

    @ObservationIgnored private let wearables: any WearablesInterface
    @ObservationIgnored private let deviceSelector: AutoDeviceSelector
    @ObservationIgnored private var session: DeviceSession?
    @ObservationIgnored private var camera: MWDATCamera.Camera?
    /// Whether the video-frame fallback's stream listeners are attached to `camera`.
    @ObservationIgnored private var videoTapAttached = false
    /// The live stream should be running (see `liveStreamEnabled`). Observed because
    /// `isCameraReady` depends on it.
    private var liveStreamWanted = false
    /// Stream and Photo can't use the camera at the same time, so switching modes
    /// means stopping one and starting the other once it has fully stopped.
    private enum CameraSwitch { case toStream, toPhoto }
    @ObservationIgnored private var cameraSwitch: CameraSwitch?
    /// Start the live stream as soon as photo mode is up (i.e. right after connecting).
    @ObservationIgnored private var startLiveWhenCameraReady = false
    @ObservationIgnored private var liveIdleTask: Task<Void, Never>?

    /// Lowest preset that's at least 720p (720x1280), at a low frame rate.
    /// HEVC keeps flowing while the app is in the background; `FrameTap` decodes it.
    static let streamConfiguration = StreamConfiguration(videoCodec: .hvc1, resolution: .high, frameRate: 7)
    /// The live stream stops after this long without a question.
    static let liveIdleTimeout: Duration = .seconds(60)

    // Dropping a token cancels its listener; `clear()` on these bags tears listeners down.
    @ObservationIgnored private let sessionTokens = ListenerTokenBag()
    @ObservationIgnored private let streamTokens = ListenerTokenBag()

    @ObservationIgnored private let frameTap = FrameTap()
    @ObservationIgnored private var pendingPhoto: CheckedContinuation<Data, any Error>?
    @ObservationIgnored private var pendingPhotoID = 0
    @ObservationIgnored fileprivate var lastPhotoProgressAt = ContinuousClock.now
    /// Live stream start retries (the glasses' Wi-Fi link can lag the handover from Photo).
    @ObservationIgnored private var liveRetries = 0
    @ObservationIgnored private var liveRetryPending = false
    @ObservationIgnored private var connectWhenRegistered = false
    /// Set when a session couldn't start because no glasses were connected yet;
    /// the session starts automatically once a device's link becomes `.connected`.
    @ObservationIgnored private var connectWhenDeviceLinks = false
    @ObservationIgnored private var eligibilityRetries = 0
    @ObservationIgnored private var eligibilityRetryTask: Task<Void, Never>?
    @ObservationIgnored private var linkTokens: [DeviceIdentifier: any AnyListenerToken] = [:]
    @ObservationIgnored private var observerTasks: [Task<Void, Never>] = []

    // "Hey Meta, open Nova" — delivered by the SDK's (experimental) voice invocations.
    @ObservationIgnored private var voiceInvocations: VoiceInvocationsStream?
    @ObservationIgnored private let voiceTokens = ListenerTokenBag()
    @ObservationIgnored private let launchContinuation: AsyncStream<LaunchApp>.Continuation

    /// Emits each "Hey Meta, open Nova" request. Consumed by `NovaModel`.
    let launchRequests: AsyncStream<LaunchApp>
    /// True once Meta can hand "Hey Meta, open Nova" to this app.
    private(set) var isVoiceTriggerReady = false

    /// A one-time Wi-Fi Aware pairing waiting for the user. Once paired, the camera
    /// streams over Wi-Fi Aware and iOS stops asking to join the glasses' hotspot.
    private(set) var pendingWiFiAwarePairing: WiFiAwarePairingHandle?

    /// `Wearables.configure()` must have been called before this initializer runs.
    init(wearables: any WearablesInterface = Wearables.shared) {
        self.wearables = wearables
        self.deviceSelector = AutoDeviceSelector(wearables: wearables)
        (launchRequests, launchContinuation) = AsyncStream.makeStream(
            of: LaunchApp.self,
            bufferingPolicy: .bufferingNewest(1)
        )
        self.registrationState = wearables.registrationState
        self.connectedDeviceCount = wearables.devices.count

        observerTasks.append(Task { [weak self, wearables] in
            for await state in wearables.registrationStateStream() {
                self?.handleRegistrationState(state)
            }
        })
        observerTasks.append(Task { [weak self, wearables] in
            for await devices in wearables.devicesStream() {
                self?.connectedDeviceCount = devices.count
                self?.observeLinkStates(of: devices)
                self?.refreshDeviceDiagnostics()
                // "Hey Meta, start Nova" doesn't need a session — listen as soon as
                // a pair of glasses is known, so a cold launch from Meta is answered.
                self?.startVoiceTriggerIfNeeded()
            }
        })
        observerTasks.append(Task { [weak self, wearables] in
            for await update in wearables.wiFiAwarePairingUpdates {
                self?.handleWiFiAwarePairing(update)
            }
        })
    }

    // MARK: Wi-Fi Aware pairing (no more "Join Wi-Fi" prompts)

    private func handleWiFiAwarePairing(_ update: WiFiAwarePairingState) {
        switch update {
        case .awaitingConfirmation(let handle):
            print("Nova: Wi-Fi Aware pairing requested (code \(handle.pairingCode))")
            pendingWiFiAwarePairing = handle
        case .finished(let result):
            print("Nova: Wi-Fi Aware pairing \(result)")
            pendingWiFiAwarePairing = nil
            if case .failed = result {
                lastError = "Couldn't pair with the glasses over Wi-Fi. Nova will use the glasses' hotspot for now."
            }
        @unknown default:
            break
        }
    }

    /// Starts the system pairing flow for the pending pairing.
    func confirmWiFiAwarePairing() {
        pendingWiFiAwarePairing?.confirm()
        pendingWiFiAwarePairing = nil
    }

    /// Skips pairing; this stream falls back to the glasses' hotspot.
    func declineWiFiAwarePairing() {
        pendingWiFiAwarePairing?.cancel()
        pendingWiFiAwarePairing = nil
    }

    isolated deinit {
        observerTasks.forEach { $0.cancel() }
        liveIdleTask?.cancel()
        eligibilityRetryTask?.cancel()
        voiceInvocations?.stop()
        launchContinuation.finish()
        failPendingPhoto(GlassesError.cameraNotReady)
        frameTap.cancelWaiter()
        session?.stop()
    }

    // MARK: Public API

    /// Registers with Meta AI if needed, then starts a session and attaches the camera.
    func connect() async {
        print("Nova: Connect tapped (registration: \(registrationState), session: \(sessionState), devices: \(wearables.devices.count))")
        lastError = nil
        refreshDeviceDiagnostics()
        guard isRegistered else {
            connectWhenRegistered = true
            do {
                // Opens the Meta AI app; the result comes back via `Wearables.handleUrl`
                // and is observed in `registrationStateStream()`.
                try await wearables.startRegistration()
            } catch {
                connectWhenRegistered = false
                report(error)
            }
            return
        }
        startSession()
    }

    /// Connects on app open without ever opening Meta AI. The SDK reports
    /// `.unavailable` for a moment at launch, so if registration hasn't loaded yet
    /// the session starts as soon as it reports `.registered`.
    func autoConnect() {
        guard connection == .notConnected else { return }
        print("Nova: auto-connect (registration: \(registrationState), devices: \(wearables.devices.count))")
        if isRegistered {
            startSession()
        } else {
            connectWhenRegistered = true
        }
    }

    /// Ends the device session. `DeviceSession.stop()` cascades to the camera.
    func disconnect() {
        connectWhenRegistered = false
        connectWhenDeviceLinks = false
        eligibilityRetryTask?.cancel()
        guard let session else { return }
        sessionState = .stopping
        session.stop()
    }

    /// Unregisters this app from the Meta AI app.
    func unregister() async {
        print("Nova: removing from Meta AI")
        disconnect()
        do {
            try await wearables.startUnregistration()
        } catch {
            report(error)
        }
    }

    /// Captures a single still photo from the glasses and returns its JPEG data.
    ///
    /// Uses `Stream.capturePhoto(format: .jpeg)`; if the glasses reject or don't
    /// deliver the still, falls back to encoding the next live video frame.
    func capturePhoto() async throws -> Data {
        guard isRegistered else { throw GlassesError.notRegistered }
        // Camera may still be starting (or was dropped) — bring it up and wait briefly.
        if !isCameraReady { await waitForCamera(timeout: .seconds(8)) }
        guard let camera, isCameraReady else { throw GlassesError.cameraNotReady }
        guard pendingPhoto == nil, !isCapturing else { throw GlassesError.captureInProgress }

        isCapturing = true
        defer { isCapturing = false }

        if liveStreamWanted {
            // Live mode: the photo camera is off, so use the next video frame.
            guard
                let frame = await frameTap.nextFrame(timeout: .seconds(3)),
                let jpeg = await LiveFrameEncoder.jpeg(from: frame)
            else { throw GlassesError.captureTimedOut }
            print("Nova: used the next live frame")
            return jpeg
        }
        return try await requestStill(from: camera.photo)
    }

    private func attachVideoTapIfNeeded(to camera: MWDATCamera.Camera) {
        guard !videoTapAttached else { return }
        Self.observe(stream: camera.stream, owner: self, frameTap: frameTap, tokens: streamTokens)
        videoTapAttached = true
    }

    // MARK: Live camera stream

    /// Starts (or keeps alive) the live stream. Call on glasses connect, when the
    /// wake word is heard, or from a button. Safe to call repeatedly.
    func startLiveStream() {
        guard liveStreamEnabled else { return }
        keepLiveStreamAlive()
        // No camera yet: it starts automatically once the camera is attached.
        guard let camera else { startLiveWhenCameraReady = true; return }
        attachVideoTapIfNeeded(to: camera)
        liveStreamWanted = true
        frameTap.setKeepsLatest(true)
        guard cameraSwitch == nil else {
            cameraSwitch = .toStream // a switch is in flight; make sure it lands on the stream
            return
        }
        if photoState == .started || photoState == .starting {
            // Photo must fully stop first; `handlePhotoState(.stopped)` starts the stream.
            liveRetries = 0
            print("Nova: switching glasses camera to live video")
            cameraSwitch = .toStream
            camera.photo.stop()
            return
        }
        guard streamState == .stopped || streamState == .stopping else { return }
        print("Nova: starting live camera (720x1280, 7 fps)")
        camera.stream.start()
    }

    func stopLiveStream() {
        liveIdleTask?.cancel()
        liveIdleTask = nil
        guard liveStreamWanted else { return }
        print("Nova: stopping live camera")
        liveStreamWanted = false
        isLiveStreaming = false
        frameTap.setKeepsLatest(false)
        frameTap.cancelWaiter()
        guard let camera else { return }
        if cameraSwitch != nil {
            cameraSwitch = .toPhoto
        } else if streamState == .stopped {
            resumePhotoMode()
        } else {
            // `handleStreamState(.stopped)` brings photo mode back.
            cameraSwitch = .toPhoto
            camera.stream.stop()
        }
    }

    /// Back to stills once the stream is off.
    private func resumePhotoMode() {
        guard let camera, !liveStreamWanted, photoState == .stopped else { return }
        print("Nova: glasses camera back in photo mode")
        photoState = .starting
        camera.photo.start()
    }

    /// Restarts the idle countdown. Called on every question.
    func keepLiveStreamAlive() {
        liveIdleTask?.cancel()
        guard liveStreamEnabled else { return }
        liveIdleTask = Task { [weak self] in
            try? await Task.sleep(for: Self.liveIdleTimeout)
            guard !Task.isCancelled else { return }
            print("Nova: no questions for a minute")
            self?.stopLiveStream()
        }
    }

    /// The newest live frame as an upload-ready JPEG, or `nil` if there's no frame
    /// younger than `maxAge` (then the caller falls back to taking a photo).
    func liveFrameJPEG(maxAge: Duration = .seconds(1)) async -> Data? {
        guard liveStreamWanted, let image = frameTap.latestFrame(maxAge: maxAge) else { return nil }
        return await LiveFrameEncoder.jpeg(from: image)
    }

    /// Starts the session/camera if needed and waits until stills can be captured.
    private func waitForCamera(timeout: Duration) async {
        if session == nil {
            await connect()
        } else if sessionState == .started, camera == nil {
            await attachCameraIfNeeded()
        }
        let deadline = ContinuousClock.now + timeout
        while !isCameraReady, ContinuousClock.now < deadline, !Task.isCancelled {
            try? await Task.sleep(for: .milliseconds(200))
        }
    }

    /// See `VideoFrameHandler` — the extension point for continuous video.
    func setVideoFrameHandler(_ handler: VideoFrameHandler?) {
        frameTap.setHandler(handler)
    }

    func report(_ error: any Error) {
        lastError = (error as? LocalizedError)?.errorDescription ?? String(describing: error)
    }

    // MARK: Registration

    private func handleRegistrationState(_ state: RegistrationState) {
        print("Nova: Meta AI registration → \(state)")
        registrationState = state
        if state == .registered { startVoiceTriggerIfNeeded() }
        if state == .registered, connectWhenRegistered {
            connectWhenRegistered = false
            startSession()
        }
    }

    // MARK: Session lifecycle

    private func startSession() {
        if session != nil {
            // Already have a session; just make sure the camera is attached.
            if sessionState == .started { Task { await attachCameraIfNeeded() } }
            return
        }
        do {
            let newSession = try wearables.createSession(deviceSelector: deviceSelector)
            session = newSession
            // Subscribe before start() so no early transitions are missed.
            Self.observe(session: newSession, owner: self, tokens: sessionTokens)
            sessionState = .starting
            try newSession.start()
        } catch {
            print("Nova: couldn't start glasses session: \(error)")
            cleanupSession()
            sessionState = .idle
            if error == .noEligibleDevice {
                waitForDeviceLink()
            } else {
                report(error)
            }
        }
    }

    fileprivate func handleSessionState(_ state: DeviceSessionState, sessionID: ObjectIdentifier) {
        guard let session, ObjectIdentifier(session) == sessionID else { return }
        sessionState = state
        switch state {
        case .started:
            eligibilityRetries = 0
            if connectWhenDeviceLinks || lastError?.hasPrefix("Waiting for your glasses") == true { lastError = nil }
            connectWhenDeviceLinks = false
            startVoiceTriggerIfNeeded()
            Task { await attachCameraIfNeeded() }
        case .stopped:
            teardownCamera()
            cleanupSession()
        default:
            break // .paused: the SDK pauses/resumes the stream for us.
        }
    }

    fileprivate func handleSessionError(_ error: DeviceSessionError) {
        if error == .noEligibleDevice {
            waitForDeviceLink()
        } else {
            report(error)
        }
    }

    private func waitForDeviceLink() {
        connectWhenDeviceLinks = true
        refreshDeviceDiagnostics()
        lastError = "Waiting for your glasses to connect… Put them on and open the Meta AI app. This app will continue automatically."
        scheduleEligibilityRetry()
    }

    /// The link can report `.connected` a moment before `AutoDeviceSelector` treats
    /// the glasses as eligible, and the link state won't change again after that —
    /// so while a link is up, keep retrying the session for a little while.
    private func scheduleEligibilityRetry() {
        let anyLinked = wearables.devices.contains { wearables.deviceForIdentifier($0)?.linkState == .connected }
        guard anyLinked, eligibilityRetries < 15 else {
            if !anyLinked { eligibilityRetries = 0 }
            return
        }
        eligibilityRetries += 1
        eligibilityRetryTask?.cancel()
        eligibilityRetryTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(1))
            guard !Task.isCancelled, let self, self.connectWhenDeviceLinks, self.isRegistered, self.session == nil else { return }
            print("Nova: glasses linked; retrying session (\(self.eligibilityRetries)/15)")
            self.connectWhenDeviceLinks = false
            self.startSession()
        }
    }

    // MARK: Device link monitoring

    private func observeLinkStates(of identifiers: [DeviceIdentifier]) {
        let current = Set(identifiers)
        linkTokens = linkTokens.filter { current.contains($0.key) }
        for identifier in identifiers where linkTokens[identifier] == nil {
            guard let device = wearables.deviceForIdentifier(identifier) else { continue }
            linkTokens[identifier] = Self.observeLink(of: device, owner: self)
        }
    }

    fileprivate func handleLinkState(_ state: LinkState) {
        refreshDeviceDiagnostics()
        if state == .connected { startVoiceTriggerIfNeeded() }
        guard state == .connected, connectWhenDeviceLinks, isRegistered else { return }
        connectWhenDeviceLinks = false
        lastError = nil
        startSession()
    }

    /// Builds a one-line-per-device summary of link state and compatibility —
    /// `AutoDeviceSelector` only picks glasses that are connected AND compatible.
    func refreshDeviceDiagnostics() {
        let identifiers = wearables.devices
        guard !identifiers.isEmpty else {
            deviceDiagnostics = "The SDK sees no glasses. Check they're paired in the Meta AI app."
            return
        }
        deviceDiagnostics = identifiers.map { identifier in
            guard let device = wearables.deviceForIdentifier(identifier) else {
                return "\(identifier): not found"
            }
            let link = switch device.linkState {
            case .connected: "connected"
            case .connecting: "connecting…"
            case .disconnected: "NOT connected"
            }
            let compatibility: String = switch device.compatibility() {
            case .undefined: "compatibility not known until connected"
            case .compatible: "compatible"
            case .deviceUpdateRequired: "glasses need a software update"
            case .sdkUpdateRequired: "app needs a newer SDK"
            default: "unknown compatibility"
            }
            return "\(device.nameOrId()): \(link), \(compatibility)"
        }.joined(separator: "\n")
    }

    /// Opens Meta AI so the user can update the glasses' firmware.
    func openFirmwareUpdate() async {
        do {
            try await wearables.openFirmwareUpdate()
        } catch {
            report(error)
        }
    }

    private func cleanupSession() {
        // The voice trigger keeps running without a session.
        sessionTokens.clear()
        session = nil
    }

    // MARK: Voice trigger ("Hey Meta, open Nova")

    private func startVoiceTriggerIfNeeded() {
        guard voiceInvocations == nil, isRegistered else { return }
        guard let deviceID = session?.device?.identifier ?? deviceSelector.activeDevice ?? wearables.devices.first else { return }
        do {
            let stream = try VoiceInvocationsStream(wearables: wearables)
            Self.observe(voice: stream, owner: self, launches: launchContinuation, tokens: voiceTokens)
            try stream.start(deviceIdentifier: deviceID)
            voiceInvocations = stream
            isVoiceTriggerReady = true
            print("Nova: listening for “Hey Meta, start Nova”")
        } catch {
            // Usually the glasses aren't linked yet; retried when they connect.
            voiceTokens.clear()
            isVoiceTriggerReady = false
            print("Nova: voice trigger not ready yet: \(error)")
        }
    }

    private func stopVoiceTrigger() {
        voiceInvocations?.stop()
        voiceInvocations = nil
        voiceTokens.clear()
        isVoiceTriggerReady = false
    }

    fileprivate func handleVoiceError(_ error: VoiceInvocationError) {
        report(error)
    }

    // MARK: Camera

    private func attachCameraIfNeeded() async {
        guard let session, session.state == .started, camera == nil else { return }

        do {
            if try await wearables.checkPermissionStatus(.camera) != .granted {
                // Switches to the Meta AI app; resumes when the user returns.
                guard try await wearables.requestPermission(.camera) == .granted else {
                    throw GlassesError.cameraPermissionDenied
                }
            }
        } catch {
            report(error)
            return
        }

        // State may have changed while we were awaiting permissions.
        guard let session = self.session, session.state == .started, camera == nil else { return }

        // Photo-only mode: Nova only needs stills, so the video stream is never
        // started — just the camera's standalone photo capture.
        do {
            guard let newCamera = try session.addCamera(config: Self.streamConfiguration) else {
                throw GlassesError.cameraUnavailable
            }
            camera = newCamera
            if liveStreamEnabled { startLiveWhenCameraReady = true }
            Self.observe(photo: newCamera.photo, owner: self, tokens: streamTokens)
            photoState = .starting
            newCamera.photo.start()
        } catch {
            camera = nil
            report(error)
        }
    }

    fileprivate func handlePhotoState(_ state: PhotoState) {
        print("Nova: photo state \(state)")
        photoState = state
        switch state {
        case .stopped where cameraSwitch != nil:
            // We stopped Photo on purpose to hand the camera to the stream.
            let target = cameraSwitch
            cameraSwitch = nil
            if target == .toStream, liveStreamWanted, let camera {
                print("Nova: starting live camera (720x1280, 7 fps)")
                camera.stream.start()
            } else {
                resumePhotoMode()
            }
        case .stopped:
            teardownCamera()
        case .started where startLiveWhenCameraReady:
            startLiveWhenCameraReady = false
            startLiveStream()
        default:
            break
        }
    }

    fileprivate func handlePhotoError(_ error: PhotoError) {
        print("Nova: photo error: \(error)")
        report(error)
        failPendingPhoto(error)
    }

    fileprivate func handleStreamState(_ state: StreamState) {
        // The stream only runs briefly for the frame fallback; stopping it must
        // not tear down the camera (photo capture still uses it).
        let previous = streamState
        streamState = state
        if state != previous { print("Nova: live camera state \(state)") }
        if state == .stopped, previous != .stopped {
            if cameraSwitch == .toPhoto || !liveStreamWanted {
                cameraSwitch = nil
                resumePhotoMode()
            } else if liveRetryPending {
                // A retry is coming; stay in live mode.
            } else if cameraSwitch == nil {
                // The stream ended on its own (glasses folded, error…): fall back to stills.
                print("Nova: live camera stopped unexpectedly")
                liveStreamWanted = false
                isLiveStreaming = false
                frameTap.setKeepsLatest(false)
                resumePhotoMode()
                return
            }
        }
        guard liveStreamWanted else { return }
        let streaming = state == .streaming
        if streaming, !isLiveStreaming {
            liveRetries = 0
            print("Nova: live camera streaming")
            onLiveStreamStarted?()
        }
        isLiveStreaming = streaming
    }

    fileprivate func handleStreamError(_ error: StreamError) {
        // A live-stream failure with no capture waiting isn't worth an error banner:
        // questions simply fall back to the photo flow.
        if liveStreamWanted, !isLiveStreaming, liveRetries < 2, error != .localNetworkPermissionDenied, error != .permissionDenied {
            liveRetries += 1
            liveRetryPending = true
            print("Nova: live camera error: \(error); retrying (\(liveRetries)/2)")
            Task { [weak self] in
                try? await Task.sleep(for: .seconds(2))
                guard let self else { return }
                self.liveRetryPending = false
                guard self.liveStreamWanted, let camera = self.camera else { return }
                camera.stream.start()
            }
            return
        }
        if liveStreamWanted, pendingPhoto == nil, !isCapturing, error != .localNetworkPermissionDenied {
            print("Nova: live camera error: \(error); using photos instead")
            stopLiveStream()
            return
        }
        if error == .localNetworkPermissionDenied {
            report(GlassesError.localNetworkDenied)
        } else {
            report(error)
        }
        failPendingPhoto(error)
    }

    /// Single convergence point for camera teardown (user stop, session end, or stream error).
    private func teardownCamera() {
        streamTokens.clear()
        failPendingPhoto(GlassesError.cameraNotReady)
        frameTap.cancelWaiter()
        camera?.stop() // idempotent; detaches so a later addCamera() works
        camera = nil
        videoTapAttached = false
        cameraSwitch = nil
        startLiveWhenCameraReady = false
        liveStreamWanted = false
        isLiveStreaming = false
        frameTap.setKeepsLatest(false)
        streamState = .stopped
        photoState = .stopped
    }

    // MARK: Photo capture plumbing

    /// Fires `Photo.capturePhoto` and suspends until `photoDataPublisher` delivers.
    private func requestStill(from photo: MWDATCamera.Photo) async throws -> Data {
        pendingPhotoID += 1
        let id = pendingPhotoID

        return try await withCheckedThrowingContinuation { continuation in
            pendingPhoto = continuation
            lastPhotoProgressAt = .now
            photo.capturePhoto(resolution: .medium, quality: .high)
            Task { [weak self] in
                // The still crawls over Bluetooth after capture, so keep waiting while
                // it's still arriving: fail after 10 s without progress, or 45 s total.
                let start = ContinuousClock.now
                while true {
                    try? await Task.sleep(for: .seconds(1))
                    guard let self, id == self.pendingPhotoID, self.pendingPhoto != nil else { return }
                    let now = ContinuousClock.now
                    if now - self.lastPhotoProgressAt > .seconds(10) || now - start > .seconds(45) {
                        self.finishPendingPhoto(id: id, with: .failure(GlassesError.captureTimedOut))
                        return
                    }
                }
            }
        }
    }

    fileprivate func handlePhotoData(_ data: Data) {
        finishPendingPhoto(id: pendingPhotoID, with: .success(data))
    }

    private func failPendingPhoto(_ error: any Error) {
        finishPendingPhoto(id: pendingPhotoID, with: .failure(error))
    }

    private func finishPendingPhoto(id: Int, with result: Result<Data, any Error>) {
        guard id == pendingPhotoID, let continuation = pendingPhoto else { return }
        pendingPhoto = nil
        continuation.resume(with: result)
    }

    // MARK: Listener wiring
    //
    // SDK publishers call back on background threads. These helpers are `nonisolated`
    // so the closures they create don't inherit MainActor isolation (which would trap
    // at runtime under Swift 6); each callback hops to the main actor explicitly.

    /// MainActor because `VoiceInvocationsStream` is; the `listen` closures are
    /// `@Sendable` (nonisolated), so they're safe on the SDK's callback threads.
    private static func observe(
        voice stream: VoiceInvocationsStream,
        owner: GlassesManager,
        launches: AsyncStream<LaunchApp>.Continuation,
        tokens: ListenerTokenBag
    ) {
        stream.invocationsPublisher.listen { invocation in
            // Only "launch app" exists today; other invocation types are ignored.
            if let launch = invocation as? LaunchApp {
                launches.yield(launch)
            }
        }.store(in: tokens)
        stream.errorPublisher.listen { [weak owner] error in
            Task { @MainActor in owner?.handleVoiceError(error) }
        }.store(in: tokens)
    }

    nonisolated private static func observeLink(
        of device: Device,
        owner: GlassesManager
    ) -> any AnyListenerToken {
        device.addLinkStateListener { [weak owner] state in
            Task { @MainActor in owner?.handleLinkState(state) }
        }
    }

    nonisolated private static func observe(
        session: DeviceSession,
        owner: GlassesManager,
        tokens: ListenerTokenBag
    ) {
        let sessionID = ObjectIdentifier(session)
        session.statePublisher.listen { [weak owner] state in
            Task { @MainActor in owner?.handleSessionState(state, sessionID: sessionID) }
        }.store(in: tokens)
        session.errorPublisher.listen { [weak owner] error in
            Task { @MainActor in owner?.handleSessionError(error) }
        }.store(in: tokens)
    }

    nonisolated private static func observe(
        photo: MWDATCamera.Photo,
        owner: GlassesManager,
        tokens: ListenerTokenBag
    ) {
        photo.statePublisher.listen { [weak owner] state in
            Task { @MainActor in owner?.handlePhotoState(state) }
        }.store(in: tokens)
        photo.errorPublisher.listen { [weak owner] error in
            Task { @MainActor in owner?.handlePhotoError(error) }
        }.store(in: tokens)
        photo.transferProgressPublisher.listen { [weak owner] progress in
            print("Nova: photo transfer \(Int(progress.fraction * 100))%")
            Task { @MainActor in owner?.lastPhotoProgressAt = .now }
        }.store(in: tokens)
        photo.photoDataPublisher.listen { [weak owner] capture in
            let bytes = capture.imageData
            Task { @MainActor in owner?.handlePhotoData(bytes) }
        }.store(in: tokens)
    }

    nonisolated private static func observe(
        stream: MWDATCamera.Stream,
        owner: GlassesManager,
        frameTap: FrameTap,
        tokens: ListenerTokenBag
    ) {
        stream.statePublisher.listen { [weak owner] state in
            Task { @MainActor in owner?.handleStreamState(state) }
        }.store(in: tokens)
        stream.errorPublisher.listen { [weak owner] error in
            Task { @MainActor in owner?.handleStreamError(error) }
        }.store(in: tokens)
        stream.photoDataPublisher.listen { [weak owner] photo in
            let bytes = photo.data
            Task { @MainActor in owner?.handlePhotoData(bytes) }
        }.store(in: tokens)
        // Frames are handled right here on the SDK thread — never on the main actor.
        stream.videoFramePublisher.listen { frame in
            frameTap.deliver(frame)
        }.store(in: tokens)
    }
}


// MARK: - Live frame encoding

/// Turns a live frame into the upload format: JPEG at 0.8, long side ≤ 1280 px.
nonisolated enum LiveFrameEncoder {
    static let maxLongEdge: CGFloat = 1280
    static let quality: CGFloat = 0.8

    @concurrent static func jpeg(from image: UIImage) async -> Data? {
        let pixelWidth = image.size.width * image.scale
        let pixelHeight = image.size.height * image.scale
        let longEdge = max(pixelWidth, pixelHeight)
        guard longEdge > 0 else { return nil }
        guard longEdge > maxLongEdge else { return image.jpegData(compressionQuality: quality) }

        let ratio = maxLongEdge / longEdge
        let target = CGSize(width: (pixelWidth * ratio).rounded(), height: (pixelHeight * ratio).rounded())
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        return UIGraphicsImageRenderer(size: target, format: format).jpegData(withCompressionQuality: quality) { _ in
            image.draw(in: CGRect(origin: .zero, size: target))
        }
    }
}
