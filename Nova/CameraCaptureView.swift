import AVFoundation
import SwiftUI
import UIKit

/// A photo from the iPhone's own camera.
nonisolated struct PhoneCameraPhoto: Sendable {
    let jpeg: Data
    /// Lens field of view across the photo's long side, in degrees, from
    /// `AVCaptureDevice.activeFormat.videoFieldOfView` (adjusted for any zoom or
    /// crop). `nil` when the camera didn't report it.
    let longSideFOVDegrees: Double?
}

/// Full-screen iPhone camera. Uses AVFoundation directly (not the system picker)
/// so Nova knows exactly which lens and format took the photo, and can send the
/// server its real field of view. Returns `nil` if the user cancels.
struct CameraCaptureView: View {
    let onFinish: (PhoneCameraPhoto?) -> Void

    /// False on the Simulator and devices without a back camera.
    static var isAvailable: Bool {
        PhoneCamera.findDevice() != nil
    }

    @State private var camera = PhoneCamera()
    @State private var rotation: AVCaptureDevice.RotationCoordinator?
    @State private var isCapturing = false
    @State private var errorText: String?

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            CameraPreview(session: camera.session, device: camera.device) { rotation = $0 }
                .ignoresSafeArea()

            VStack {
                HStack {
                    Button("Cancel") { onFinish(nil) }
                        .buttonStyle(.glass)
                    Spacer()
                }
                Spacer()
                if let errorText {
                    Text(errorText)
                        .font(.callout)
                        .multilineTextAlignment(.center)
                        .padding(12)
                        .glassEffect(in: .rect(cornerRadius: 14))
                }
                Button(action: capture) {
                    Circle()
                        .fill(.white)
                        .frame(width: 66, height: 66)
                        .padding(6)
                        .overlay(Circle().stroke(.white, lineWidth: 3))
                }
                .disabled(isCapturing || errorText != nil)
                .accessibilityLabel("Take photo")
            }
            .padding()
        }
        .task {
            do {
                try await camera.start()
            } catch {
                errorText = error.localizedDescription
            }
        }
        .onDisappear { camera.stop() }
    }

    private func capture() {
        isCapturing = true
        // Upright for however the phone is held.
        let angle = rotation?.videoRotationAngleForHorizonLevelCapture ?? 90
        Task {
            defer { isCapturing = false }
            do {
                onFinish(try await camera.capture(rotationAngle: angle))
            } catch {
                errorText = error.localizedDescription
            }
        }
    }
}

// MARK: - Capture session

/// The main (1×, wide) back camera at full frame, no zoom and no crop, so the
/// format's field of view matches the photo.
nonisolated final class PhoneCamera: @unchecked Sendable {
    enum CameraError: LocalizedError {
        case unavailable, accessDenied, captureFailed

        var errorDescription: String? {
            switch self {
            case .unavailable: "The camera isn't available."
            case .accessDenied: "Nova needs camera access. Allow it in Settings → Nova → Camera."
            case .captureFailed: "The photo couldn't be taken. Try again."
            }
        }
    }

    let session = AVCaptureSession()
    let device: AVCaptureDevice?
    // `output`, `isConfigured` and `inFlight` are only touched on `queue`.
    private let output = AVCapturePhotoOutput()
    private let queue = DispatchQueue(label: "Nova.PhoneCamera")
    private var isConfigured = false
    private var inFlight: PhotoDelegate?

    init() {
        device = Self.findDevice()
    }

    static func findDevice() -> AVCaptureDevice? {
        AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
    }

    func start() async throws {
        if AVCaptureDevice.authorizationStatus(for: .video) != .authorized {
            guard await AVCaptureDevice.requestAccess(for: .video) else { throw CameraError.accessDenied }
        }
        try await onQueue { [self] in
            try configureIfNeeded()
            if !session.isRunning { session.startRunning() }
        }
    }

    func stop() {
        queue.async { [self] in
            if session.isRunning { session.stopRunning() }
        }
    }

    func capture(rotationAngle: CGFloat) async throws -> PhoneCameraPhoto {
        try await withCheckedThrowingContinuation { continuation in
            queue.async { [self] in
                guard session.isRunning, inFlight == nil, let device else {
                    continuation.resume(throwing: CameraError.captureFailed)
                    return
                }
                if let connection = output.connection(with: .video),
                   connection.isVideoRotationAngleSupported(rotationAngle) {
                    connection.videoRotationAngle = rotationAngle
                }
                let format = device.activeFormat
                let lens = Lens(
                    longSideDegrees: Double(device.isGeometricDistortionCorrectionEnabled
                        ? format.geometricDistortionCorrectedVideoFieldOfView
                        : format.videoFieldOfView),
                    zoom: Double(device.videoZoomFactor),
                    formatDimensions: CMVideoFormatDescriptionGetDimensions(format.formatDescription)
                )
                let settings = AVCapturePhotoSettings(format: [AVVideoCodecKey: AVVideoCodecType.jpeg])
                settings.maxPhotoDimensions = output.maxPhotoDimensions
                let delegate = PhotoDelegate(lens: lens) { [self] result in
                    queue.async { self.inFlight = nil }
                    continuation.resume(with: result)
                }
                inFlight = delegate
                output.capturePhoto(with: settings, delegate: delegate)
            }
        }
    }

    private func configureIfNeeded() throws {
        guard !isConfigured else { return }
        guard let device, let input = try? AVCaptureDeviceInput(device: device) else { throw CameraError.unavailable }
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        session.sessionPreset = .photo
        guard session.canAddInput(input), session.canAddOutput(output) else { throw CameraError.unavailable }
        session.addInput(input)
        session.addOutput(output)
        // Full sensor frame, capped near 12 MP (uploads are downscaled anyway).
        let sizes = device.activeFormat.supportedMaxPhotoDimensions
        if let size = sizes.filter({ $0.width <= 4032 }).max(by: { $0.width < $1.width }) ?? sizes.first {
            output.maxPhotoDimensions = size
        }
        isConfigured = true
    }

    private func onQueue(_ work: @escaping @Sendable () throws -> Void) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
            queue.async {
                continuation.resume(with: Result { try work() })
            }
        }
    }
}

/// What the camera was set to when the shutter was pressed.
nonisolated private struct Lens: Sendable {
    let longSideDegrees: Double
    let zoom: Double
    let formatDimensions: CMVideoDimensions

    /// FOV across the long side of a photo with these pixel dimensions: narrowed
    /// for digital zoom, and for a crop if the photo's shape differs from the
    /// format's (assumes a centered crop). `nil` if the format's FOV is unknown.
    func longSideFOV(photo: CMVideoDimensions) -> Double? {
        guard longSideDegrees > 0 else { return nil }
        var kept = 1 / max(zoom, 1)
        let formatAspect = Self.aspect(formatDimensions)
        let photoAspect = Self.aspect(photo)
        if formatAspect > 0, photoAspect > 0, photoAspect < formatAspect * 0.99 {
            // Less elongated than the sensor format: the long side was trimmed.
            kept *= photoAspect / formatAspect
        }
        return CameraFOV.cropped(longSideDegrees, keptFraction: kept)
    }

    private static func aspect(_ d: CMVideoDimensions) -> Double {
        let long = Double(max(d.width, d.height)), short = Double(min(d.width, d.height))
        return short > 0 ? long / short : 0
    }
}

nonisolated private final class PhotoDelegate: NSObject, AVCapturePhotoCaptureDelegate, @unchecked Sendable {
    private let lens: Lens
    private let completion: @Sendable (Result<PhoneCameraPhoto, any Error>) -> Void

    init(lens: Lens, completion: @escaping @Sendable (Result<PhoneCameraPhoto, any Error>) -> Void) {
        self.lens = lens
        self.completion = completion
    }

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: (any Error)?) {
        guard error == nil, let data = photo.fileDataRepresentation() else {
            completion(.failure(PhoneCamera.CameraError.captureFailed))
            return
        }
        let fov = lens.longSideFOV(photo: photo.resolvedSettings.photoDimensions)
        print("Nova: phone camera photo \(photo.resolvedSettings.photoDimensions.width)×\(photo.resolvedSettings.photoDimensions.height), lens FOV \(fov.map { "\($0)°" } ?? "unknown")")
        completion(.success(PhoneCameraPhoto(jpeg: data, longSideFOVDegrees: fov)))
    }
}

// MARK: - Preview

private struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession
    let device: AVCaptureDevice?
    let onRotationCoordinator: (AVCaptureDevice.RotationCoordinator) -> Void

    func makeUIView(context: Context) -> PreviewView {
        let view = PreviewView()
        view.previewLayer?.session = session
        // Show the whole frame that will be captured.
        view.previewLayer?.videoGravity = .resizeAspect
        if let device, let layer = view.previewLayer {
            let coordinator = AVCaptureDevice.RotationCoordinator(device: device, previewLayer: layer)
            context.coordinator.observe(coordinator, layer: layer)
            onRotationCoordinator(coordinator)
        }
        return view
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {}

    func makeCoordinator() -> Coordinator { Coordinator() }

    final class Coordinator {
        private var observation: NSKeyValueObservation?
        private weak var layer: AVCaptureVideoPreviewLayer?

        /// Keeps the preview upright as the phone rotates.
        func observe(_ rotation: AVCaptureDevice.RotationCoordinator, layer: AVCaptureVideoPreviewLayer) {
            self.layer = layer
            observation = rotation.observe(\.videoRotationAngleForHorizonLevelPreview, options: [.initial, .new]) { [weak self] rotation, _ in
                let angle = rotation.videoRotationAngleForHorizonLevelPreview
                Task { @MainActor in self?.applyPreviewAngle(angle) }
            }
        }

        private func applyPreviewAngle(_ angle: CGFloat) {
            guard let connection = layer?.connection, connection.isVideoRotationAngleSupported(angle) else { return }
            connection.videoRotationAngle = angle
        }
    }

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer? { layer as? AVCaptureVideoPreviewLayer }
    }
}
