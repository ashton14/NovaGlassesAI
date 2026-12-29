import CoreGraphics
import Foundation

// MARK: - Units

nonisolated enum MeasurementUnits: String, CaseIterable, Codable, Sendable, Identifiable {
    case imperial
    case metric

    var id: String { rawValue }

    var label: String {
        switch self {
        case .imperial: "Feet & inches"
        case .metric: "Meters"
        }
    }
}

// MARK: - Intent

/// What kind of spatial question the user asked. Sent to the model as a hint
/// and used to phrase the spoken answer.
nonisolated enum QueryIntent: String, Codable, Sendable {
    case distance
    case height
    case dimensions
    case general

    var displayName: String {
        switch self {
        case .distance: "Distance"
        case .height: "Height"
        case .dimensions: "Dimensions"
        case .general: "Question"
        }
    }

    var systemImage: String {
        switch self {
        case .distance: "arrow.left.and.right"
        case .height: "arrow.up.and.down"
        case .dimensions: "cube"
        case .general: "questionmark.circle"
        }
    }

    /// Keyword-based classification. Order matters: distance phrases are checked
    /// first so "how far away is that tall tree" counts as a distance question.
    static func parse(_ question: String) -> QueryIntent {
        let text = question.lowercased()
        let distance = ["how far", "distance", "away", "from me", "from here"]
        let height = ["how tall", "how high", "height", "tall is", "high is"]
        let dimensions = ["dimension", "how big", "size", "measure", "how wide", "how long",
                          "how deep", "width", "length", "depth", "how large"]

        if distance.contains(where: text.contains) { return .distance }
        if height.contains(where: text.contains) { return .height }
        if dimensions.contains(where: text.contains) { return .dimensions }
        return .general
    }
}

nonisolated enum QueryText {
    /// Removes a leading wake phrase ("Nova, …", "ask Nova …", "tell Nova to …")
    /// and trims punctuation, so the model only sees the actual question.
    static func clean(_ raw: String) -> String {
        var text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let prefixes = ["hey nova", "ok nova", "okay nova", "ask nova", "tell nova to", "tell nova", "nova"]
        let lower = text.lowercased()
        if let prefix = prefixes.first(where: { lower.hasPrefix($0) }) {
            text = String(text.dropFirst(prefix.count))
        }
        return text
            .trimmingCharacters(in: CharacterSet(charactersIn: " ,.:;!?-").union(.whitespacesAndNewlines))
    }
}

// MARK: - Model output

nonisolated enum MeasurementKind: String, Codable, Sendable {
    case distance, height, width, depth, length

    /// Label shown next to the number, e.g. "Distance".
    var displayName: String {
        switch self {
        case .distance: "Distance"
        case .height: "Height"
        case .width: "Width"
        case .depth: "Depth"
        case .length: "Length"
        }
    }

    /// Word that follows a value in compact text, e.g. "12 ft away", "5′ tall".
    var suffix: String {
        switch self {
        case .distance: "away"
        case .height: "tall"
        case .width: "wide"
        case .depth: "deep"
        case .length: "long"
        }
    }

    var systemImage: String {
        switch self {
        case .distance: "arrow.forward.to.line"
        case .height: "arrow.up.and.down"
        case .width: "arrow.left.and.right"
        case .depth: "arrow.up.left.and.arrow.down.right"
        case .length: "ruler"
        }
    }
}

nonisolated struct SpatialMeasurement: Sendable, Equatable {
    /// What was measured, e.g. "ladder". Optional.
    var label: String?
    var kind: MeasurementKind
    /// Always meters on the wire; converted for speech/display.
    var meters: Double
    /// 0…1, if the model provides it.
    var confidence: Double?
}

nonisolated struct SpatialAnswer: Sendable, Equatable {
    /// If the model returns its own sentence, Nova speaks it as-is.
    var spokenText: String?
    var measurements: [SpatialMeasurement]
    /// Longer written answer to show on screen (falls back to the spoken text).
    var displayText: String? = nil
    /// The model's caveat about accuracy, if any.
    var confidenceNote: String? = nil
    /// Region that was measured, in the uploaded photo's pixels.
    var measuredBox: CGRect? = nil
    /// Every measured object's region, when the question asked about several (first = `measuredBox`).
    var measuredBoxes: [CGRect] = []
    /// How the region was chosen: "detection", "roi", "center_object" or "center".
    var measured: String? = nil
    /// Horizontal FOV the server used, and whether it was its calibrated
    /// "default" or our "request" value.
    var fovDegreesUsed: Double? = nil
    var fovSource: String? = nil
}

// MARK: - Spoken / display formatting

nonisolated enum MeasurementSpeaker {
    /// Natural spoken length, e.g. "12 feet", "5 feet 3 inches", "3.7 meters".
    static func spokenLength(_ meters: Double, units: MeasurementUnits) -> String {
        switch units {
        case .imperial:
            let totalInches = meters / 0.0254
            let feet = totalInches / 12
            if feet >= 1000 {
                return "\(oneDecimal(feet / 5280)) miles"
            }
            if feet >= 10 {
                return plural(Int(feet.rounded()), "foot", "feet")
            }
            let inches = Int(totalInches.rounded())
            if inches < 12 {
                return plural(max(inches, 1), "inch", "inches")
            }
            let wholeFeet = inches / 12
            let remainder = inches % 12
            let feetText = plural(wholeFeet, "foot", "feet")
            return remainder == 0 ? feetText : "\(feetText) \(plural(remainder, "inch", "inches"))"

        case .metric:
            if meters >= 1000 {
                return "\(oneDecimal(meters / 1000)) kilometers"
            }
            if meters >= 10 {
                return plural(Int(meters.rounded()), "meter", "meters")
            }
            if meters >= 1 {
                return "\(oneDecimal(meters)) meters"
            }
            return plural(max(Int((meters * 100).rounded()), 1), "centimeter", "centimeters")
        }
    }

    /// Compact on-screen value, e.g. "12 ft", "5′ 3″", "3.7 m", "45 cm".
    static func shortLength(_ meters: Double, units: MeasurementUnits) -> String {
        switch units {
        case .imperial:
            let totalInches = meters / 0.0254
            let feet = totalInches / 12
            if feet >= 1000 { return "\(oneDecimal(feet / 5280)) mi" }
            if feet >= 10 { return "\(Int(feet.rounded())) ft" }
            let inches = Int(totalInches.rounded())
            if inches < 12 { return "\(max(inches, 1))″" }
            return inches % 12 == 0 ? "\(inches / 12)′" : "\(inches / 12)′ \(inches % 12)″"
        case .metric:
            if meters >= 1000 { return "\(oneDecimal(meters / 1000)) km" }
            if meters >= 10 { return "\(Int(meters.rounded())) m" }
            if meters >= 1 { return "\(oneDecimal(meters)) m" }
            return "\(max(Int((meters * 100).rounded()), 1)) cm"
        }
    }

    /// Short headline for the result card, e.g. "12 ft" or "4′ × 2′ × 3′".
    /// Size answers show only W × H (× D); their distance stays in the tiles and text.
    static func headline(for answer: SpatialAnswer, units: MeasurementUnits) -> String? {
        let hasSize = answer.measurements.contains { $0.kind != .distance }
        let shown = hasSize ? answer.measurements.filter { $0.kind != .distance } : answer.measurements
        guard !shown.isEmpty else { return nil }
        return shown.map { shortLength($0.meters, units: units) }.joined(separator: " × ")
    }

    /// Compact labeled summary for lists, e.g. "12 ft away · 5′ 3″ tall".
    static func labeledSummary(for answer: SpatialAnswer, units: MeasurementUnits) -> String? {
        guard !answer.measurements.isEmpty else { return nil }
        return answer.measurements
            .map { "\(shortLength($0.meters, units: units)) \($0.kind.suffix)" }
            .joined(separator: " · ")
    }

    /// Summary for the Recent list: "W × H" or "W × H × D" for sizes (no distance),
    /// otherwise the labeled summary ("12 ft away", "6′ tall · 8 ft away").
    static func listSummary(for answer: SpatialAnswer, units: MeasurementUnits) -> String? {
        let isSize = answer.measurements.contains { $0.kind == .width || $0.kind == .depth }
        return isSize ? headline(for: answer, units: units) : labeledSummary(for: answer, units: units)
    }

    /// The sentence Nova speaks.
    static func sentence(for answer: SpatialAnswer, intent: QueryIntent, units: MeasurementUnits) -> String {
        if let text = answer.spokenText?.trimmingCharacters(in: .whitespacesAndNewlines), !text.isEmpty {
            return text
        }
        let measurements = answer.measurements
        guard let first = measurements.first else {
            return "I couldn't measure that. Try looking straight at it from a bit closer."
        }
        let subject = subjectPhrase(first.label)

        if measurements.count >= 2 {
            // Name each number so it's clear which is which: "12 feet away, 5 feet tall and 3 feet wide".
            let parts = measurements.map { "\(spokenLength($0.meters, units: units)) \($0.kind.suffix)" }
            let list = parts.count == 2
                ? parts.joined(separator: " and ")
                : parts.dropLast().joined(separator: ", ") + " and " + (parts.last ?? "")
            return "\(subject) is about \(list)."
        }

        let value = spokenLength(first.meters, units: units)
        switch first.kind {
        case .distance: return "\(subject) is about \(value) away."
        case .height: return "\(subject) is about \(value) tall."
        case .width: return "\(subject) is about \(value) wide."
        case .depth: return "\(subject) is about \(value) deep."
        case .length: return "\(subject) is about \(value) long."
        }
    }

    // MARK: Helpers

    private static func subjectPhrase(_ label: String?) -> String {
        guard let label = label?.trimmingCharacters(in: .whitespaces), !label.isEmpty else { return "It" }
        let lower = label.lowercased()
        if lower.hasPrefix("the ") || lower.hasPrefix("that ") || lower.hasPrefix("this ") {
            return label.prefix(1).uppercased() + label.dropFirst()
        }
        return "The \(label)"
    }

    private static func plural(_ value: Int, _ singular: String, _ pluralForm: String) -> String {
        "\(value) \(value == 1 ? singular : pluralForm)"
    }

    private static func oneDecimal(_ value: Double) -> String {
        value.formatted(.number.precision(.fractionLength(0...1)))
    }
}
