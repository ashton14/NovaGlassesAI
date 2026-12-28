import Foundation
import ImageIO

/// Field-of-view math for the `fov_deg` upload field (horizontal degrees across the
/// uploaded photo's width).
///
/// Sent only for iPhone photos: Nova's own camera (`PhoneCamera`), or library photos
/// whose EXIF says iPhone. Glasses photos and live frames send nothing, so the server
/// applies its calibrated Ray-Ban Meta default (72° across the short side). Never use
/// the glasses' EXIF: its "13 mm" works out to ~90°, making answers ~25–30% too short.
nonisolated enum CameraFOV {
    /// Horizontal FOV across an upright photo, given the lens FOV across the
    /// sensor's long side (capture formats report it that way, since sensors are
    /// landscape). Portrait photos get the narrower angle across their short side.
    static func horizontalDegrees(longSideDegrees: Double, width: Int, height: Int) -> Double? {
        guard longSideDegrees > 0, longSideDegrees < 180, width > 0, height > 0 else { return nil }
        let long = Double(max(width, height)), short = Double(min(width, height))
        let degrees = width >= height
            ? longSideDegrees
            : angle(halfTangent: halfTangent(longSideDegrees) * short / long)
        // Ignore nonsense values.
        return (10...150).contains(degrees) ? (degrees * 10).rounded() / 10 : nil
    }

    /// Diagonal of a full-frame 35 mm sensor (36 × 24 mm), which "35 mm-equivalent"
    /// focal lengths are defined against.
    private static let fullFrameDiagonal = (36.0 * 36.0 + 24.0 * 24.0).squareRoot()

    /// `fov_deg` for a photo from the library, decided by its EXIF Make/Model:
    /// iPhone → from the 35 mm-equivalent focal length; Meta / Ray-Ban, unknown or
    /// no EXIF → `nil` (send nothing). `width`/`height` are the upright pixel size
    /// of the image as uploaded.
    static func libraryPhotoDegrees(imageData: Data, width: Int, height: Int) -> Double? {
        guard
            let source = CGImageSourceCreateWithData(imageData as CFData, nil),
            let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
            let tiff = properties[kCGImagePropertyTIFFDictionary] as? [CFString: Any]
        else { return nil }
        let make = (tiff[kCGImagePropertyTIFFMake] as? String ?? "").lowercased()
        let model = (tiff[kCGImagePropertyTIFFModel] as? String ?? "").lowercased()
        let maker = make + " " + model
        if maker.contains("meta") || maker.contains("ray-ban") || maker.contains("rayban") { return nil }
        guard
            make.contains("apple"), model.contains("iphone"),
            let exif = properties[kCGImagePropertyExifDictionary] as? [CFString: Any],
            let focal35 = (exif[kCGImagePropertyExifFocalLenIn35mmFilm] as? NSNumber)?.doubleValue
        else { return nil }
        return horizontalDegrees(focalLength35mm: focal35, width: width, height: height)
    }

    /// FOV across the image width for a 35 mm-equivalent focal length:
    /// `2·atan(side / 2f)`, where `side` is the full-frame diagonal (43.27 mm) split
    /// in the image's own aspect ratio (34.6 mm landscape / 26.0 mm portrait at 4:3).
    static func horizontalDegrees(focalLength35mm focal: Double, width: Int, height: Int) -> Double? {
        guard focal > 0, width > 0, height > 0 else { return nil }
        let w = Double(width), h = Double(height)
        let side = fullFrameDiagonal * w / (w * w + h * h).squareRoot()
        let degrees = angle(halfTangent: side / (2 * focal))
        return (10...150).contains(degrees) ? (degrees * 10).rounded() / 10 : nil
    }

    /// FOV after keeping only `keptFraction` (0–1] of the frame's width (a centered
    /// crop or a digital zoom of `1 / keptFraction`).
    static func cropped(_ degrees: Double, keptFraction: Double) -> Double {
        guard keptFraction > 0, keptFraction < 1 else { return degrees }
        return angle(halfTangent: halfTangent(degrees) * keptFraction)
    }

    private static func halfTangent(_ degrees: Double) -> Double {
        tan(degrees * .pi / 360)
    }

    private static func angle(halfTangent t: Double) -> Double {
        2 * atan(t) * 180 / .pi
    }
}
