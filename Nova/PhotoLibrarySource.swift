import Foundation
import Photos

/// Where Nova gets the picture for a question.
nonisolated enum PhotoSource: String, CaseIterable, Identifiable, Sendable {
    /// Newest photo in the phone's library — e.g. one taken with
    /// "Hey Meta, take a photo" and auto-imported by the Meta AI app.
    case latestPhoto
    /// Captured directly from the glasses (needs the paid Apple account's
    /// Wi-Fi permissions to transfer the image).
    case glassesCamera

    var id: String { rawValue }

    var label: String {
        switch self {
        case .latestPhoto: "Latest Meta AI photo"
        case .glassesCamera: "Glasses camera"
        }
    }
}

/// Free workaround for glasses photos: reads the newest image from the photo
/// library, which the Meta AI app fills when "Import automatically" is on.
nonisolated enum PhotoLibrarySource {
    enum SourceError: LocalizedError {
        case accessDenied
        case noRecentPhoto
        case unreadable

        var errorDescription: String? {
            switch self {
            case .accessDenied:
                "Nova needs access to your photos. Allow it in Settings → Nova → Photos."
            case .noRecentPhoto:
                "No new photo found. Say “Hey Meta, take a photo” first, and turn on auto-import in the Meta AI app."
            case .unreadable:
                "The latest photo couldn't be loaded."
            }
        }

        /// Short version for speaking through the glasses.
        var spokenText: String {
            switch self {
            case .accessDenied: "I can't see your photos. Allow photo access for Nova."
            case .noRecentPhoto: "I didn't find a new photo. Say, Hey Meta, take a photo, then ask me again."
            case .unreadable: "I couldn't open the latest photo."
            }
        }
    }

    /// Returns the newest photo taken within `maxAge` seconds. If there isn't one yet,
    /// keeps checking for up to `wait` — Meta AI can take a few seconds to import.
    static func latestPhoto(
        maxAge: TimeInterval = 120,
        wait: Duration = .seconds(15)
    ) async throws -> Data {
        let status = await PHPhotoLibrary.requestAuthorization(for: .readWrite)
        guard status == .authorized || status == .limited else { throw SourceError.accessDenied }

        let deadline = ContinuousClock.now + wait
        while true {
            if let asset = newestImage(),
               let created = asset.creationDate,
               Date.now.timeIntervalSince(created) <= maxAge {
                return try await imageData(for: asset)
            }
            guard ContinuousClock.now < deadline else { throw SourceError.noRecentPhoto }
            try await Task.sleep(for: .seconds(1))
        }
    }

    private static func newestImage() -> PHAsset? {
        let options = PHFetchOptions()
        options.sortDescriptors = [NSSortDescriptor(key: "creationDate", ascending: false)]
        options.fetchLimit = 1
        return PHAsset.fetchAssets(with: .image, options: options).firstObject
    }

    private static func imageData(for asset: PHAsset) async throws -> Data {
        let options = PHImageRequestOptions()
        options.isNetworkAccessAllowed = true // in case it's only in iCloud
        options.deliveryMode = .highQualityFormat
        options.version = .current
        return try await withCheckedThrowingContinuation { continuation in
            PHImageManager.default().requestImageDataAndOrientation(for: asset, options: options) { data, _, _, _ in
                if let data {
                    continuation.resume(returning: data)
                } else {
                    continuation.resume(throwing: SourceError.unreadable)
                }
            }
        }
    }
}
