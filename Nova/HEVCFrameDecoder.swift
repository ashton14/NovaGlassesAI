import CoreImage
import CoreMedia
import Foundation
import UIKit
import VideoToolbox

/// Turns camera `CMSampleBuffer`s into `UIImage`s.
///
/// Nova streams compressed HEVC (`.hvc1`) because the SDK keeps compressed streams
/// running while the app is in the background (raw streams pause). Compressed frames
/// need decoding before they can become images, which this does with VideoToolbox.
/// Raw (already-decoded) buffers are converted directly.
///
/// Note: an HEVC delta frame can only be decoded after its keyframe, so the first
/// few calls may return `nil` until a keyframe arrives.
nonisolated final class HEVCFrameDecoder: @unchecked Sendable {
    // All mutable state is guarded by `lock`.
    private let lock = NSLock()
    private var session: VTDecompressionSession?
    private var formatDescription: CMFormatDescription?
    private let ciContext = CIContext()

    func image(from sampleBuffer: CMSampleBuffer) -> UIImage? {
        // Raw frames already carry a pixel buffer.
        if let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) {
            return makeImage(pixelBuffer)
        }
        guard let pixelBuffer = decode(sampleBuffer) else { return nil }
        return makeImage(pixelBuffer)
    }

    func reset() {
        lock.withLock { invalidateSession() }
    }

    // MARK: Private

    private func decode(_ sampleBuffer: CMSampleBuffer) -> CVPixelBuffer? {
        lock.withLock {
            guard let format = CMSampleBufferGetFormatDescription(sampleBuffer) else { return nil }
            if session == nil || formatDescription.map({ !CMFormatDescriptionEqual($0, otherFormatDescription: format) }) ?? true {
                createSession(for: format)
            }
            guard let session else { return nil }

            let output = DecodedFrameBox()
            // Without the asynchronous-decompression flag, the output handler runs
            // before this call returns, so `output` is filled synchronously.
            let status = VTDecompressionSessionDecodeFrame(
                session,
                sampleBuffer: sampleBuffer,
                flags: [],
                infoFlagsOut: nil
            ) { status, _, imageBuffer, _, _ in
                if status == noErr { output.pixelBuffer = imageBuffer }
            }
            if status == kVTInvalidSessionErr { invalidateSession() }
            return output.pixelBuffer
        }
    }

    private func createSession(for format: CMFormatDescription) {
        invalidateSession()
        let attributes: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA,
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any],
        ]
        var newSession: VTDecompressionSession?
        let status = VTDecompressionSessionCreate(
            allocator: kCFAllocatorDefault,
            formatDescription: format,
            decoderSpecification: nil,
            imageBufferAttributes: attributes as CFDictionary,
            outputCallback: nil,
            decompressionSessionOut: &newSession
        )
        guard status == noErr, let newSession else { return }
        session = newSession
        formatDescription = format
    }

    private func invalidateSession() {
        if let session { VTDecompressionSessionInvalidate(session) }
        session = nil
        formatDescription = nil
    }

    private func makeImage(_ pixelBuffer: CVPixelBuffer) -> UIImage? {
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        guard let cgImage = ciContext.createCGImage(ciImage, from: ciImage.extent) else { return nil }
        return UIImage(cgImage: cgImage)
    }

    deinit {
        if let session { VTDecompressionSessionInvalidate(session) }
    }
}

/// Mutable holder the decode callback writes into (it runs synchronously).
private nonisolated final class DecodedFrameBox: @unchecked Sendable {
    var pixelBuffer: CVPixelBuffer?
}
