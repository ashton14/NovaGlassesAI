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
    }

    private let state = Mutex(State())
    private let decoder = HEVCFrameDecoder()

    func setHandler(_ handler: VideoFrameHandler?) {
        decoder.reset()
        state.withLock { $0.handler = handler }
    }

    /// Called on the SDK's frame thread.
    func deliver(_ frame: VideoFrame) {
        let wantsFrame = state.withLock { $0.waiter != nil || $0.handler != nil }
        guard wantsFrame else { return }

        // Compressed frames can't be decoded until a keyframe arrives; keep the
        // waiter in place until one decodes successfully.
        guard let image = decoder.image(from: frame.sampleBuffer) else { return }

        let (waiter, handler) = state.withLock { state in
            defer { state.waiter = nil }
            return (state.waiter?.continuation, state.handler)
        }
        waiter?.resume(returning: image)
        handler?(image)
    }

    /// Waits for the next decodable frame, or returns `nil` after `timeout`.
    func nextFrame(timeout: Duration) async -> UIImage? {
        // Start from a clean decoder so stale reference frames can't corrupt output.
        if state.withLock({ $0.handler == nil }) { decoder.reset() }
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
    /// What the SDK currently sees for each linked pair of glasses (for troubleshooting).
    private(set) var deviceDiagnostics: String?
    var lastError: String?

    var isRegistered: Bool { registrationState == .registered }
    var isRegistering: Bool { registrationState == .registering }
    var isSessionStarting: Bool { sessionState == .starting }
    var hasSession: Bool { session != nil }
    var isCameraReady: Bool { photoState == .started }

    /// Simple connection summary for the UI (independent of the camera).
    enum Connection { case notConnected, connecting, connected }
    var connection: Connection {
        if sessionState == .started || sessionState == .paused { return .connected }
        if isRegistering || isSessionStarting || hasSession { return .connecting }
        return .notConnected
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

    // Dropping a token cancels its listener; `clear()` on these bags tears listeners down.
    @ObservationIgnored private let sessionTokens = ListenerTokenBag()
    @ObservationIgnored private let streamTokens = ListenerTokenBag()

    @ObservationIgnored private let frameTap = FrameTap()
    @ObservationIgnored private var pendingPhoto: CheckedContinuation<Data, any Error>?
    @ObservationIgnored private var pendingPhotoID = 0
    @ObservationIgnored private var connectWhenRegistered = false
    /// Set when a session couldn't start because no glasses were connected yet;
    /// the session starts automatically once a device's link becomes `.connected`.
    @ObservationIgnored private var connectWhenDeviceLinks = false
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
            }
        })
    }

    isolated deinit {
        observerTasks.forEach { $0.cancel() }
        voiceInvocations?.stop()
        launchContinuation.finish()
        failPendingPhoto(GlassesError.cameraNotReady)
        frameTap.cancelWaiter()
        session?.stop()
    }

    // MARK: Public API

    /// Registers with Meta AI if needed, then starts a session and attaches the camera.
    func connect() async {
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

    /// Ends the device session. `DeviceSession.stop()` cascades to the camera.
    func disconnect() {
        connectWhenRegistered = false
        connectWhenDeviceLinks = false
        guard let session else { return }
        sessionState = .stopping
        session.stop()
    }

    /// Unregisters this app from the Meta AI app.
    func unregister() async {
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

        do {
            return try await requestStill(from: camera.photo)
        } catch {
            // Standalone photo didn't arrive — grab a frame from a short video burst instead.
            print("Nova: photo capture failed (\(error)); trying a video frame")
            return try await grabVideoFrame(from: camera)
        }
    }

    /// Briefly starts the camera's video stream, takes one decoded frame as JPEG, then stops it.
    private func grabVideoFrame(from camera: MWDATCamera.Camera) async throws -> Data {
        if !videoTapAttached {
            Self.observe(stream: camera.stream, owner: self, frameTap: frameTap, tokens: streamTokens)
            videoTapAttached = true
        }
        camera.stream.start()
        defer { camera.stream.stop() }
        guard
            let frame = await frameTap.nextFrame(timeout: .seconds(8)),
            let jpeg = frame.jpegData(compressionQuality: 0.9)
        else {
            print("Nova: no video frame arrived either (stream state: \(streamState))")
            throw GlassesError.captureTimedOut
        }
        print("Nova: used a video frame from the glasses")
        return jpeg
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
        registrationState = state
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
        stopVoiceTrigger()
        sessionTokens.clear()
        session = nil
    }

    // MARK: Voice trigger ("Hey Meta, open Nova")

    private func startVoiceTriggerIfNeeded() {
        guard voiceInvocations == nil else { return }
        guard let deviceID = session?.device?.identifier ?? deviceSelector.activeDevice else { return }
        do {
            let stream = try VoiceInvocationsStream(wearables: wearables)
            Self.observe(voice: stream, owner: self, launches: launchContinuation, tokens: voiceTokens)
            try stream.start(deviceIdentifier: deviceID)
            voiceInvocations = stream
            isVoiceTriggerReady = true
        } catch {
            voiceTokens.clear()
            isVoiceTriggerReady = false
            report(error)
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
            guard let newCamera = try session.addCamera() else {
                throw GlassesError.cameraUnavailable
            }
            camera = newCamera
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
        if state == .stopped { teardownCamera() }
    }

    fileprivate func handlePhotoError(_ error: PhotoError) {
        print("Nova: photo error: \(error)")
        report(error)
        failPendingPhoto(error)
    }

    fileprivate func handleStreamState(_ state: StreamState) {
        // The stream only runs briefly for the frame fallback; stopping it must
        // not tear down the camera (photo capture still uses it).
        streamState = state
    }

    fileprivate func handleStreamError(_ error: StreamError) {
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
            photo.capturePhoto(resolution: .medium, quality: .high)
            Task { [weak self] in
                // Generous: the still transfers from the glasses after capture.
                try? await Task.sleep(for: .seconds(10))
                self?.finishPendingPhoto(id: id, with: .failure(GlassesError.captureTimedOut))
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
        photo.transferProgressPublisher.listen { progress in
            print("Nova: photo transfer \(Int(progress.fraction * 100))%")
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
