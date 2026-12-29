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
    /// How high the bottom of an object is above the floor.
    case elevation
    /// Closest distance between two objects ("how far apart").
    case gap

    /// Label shown next to the number, e.g. "Distance".
    var displayName: String {
        switch self {
        case .distance: "Distance"
        case .height: "Height"
        case .width: "Width"
        case .depth: "Depth"
        case .length: "Length"
        case .elevation: "Off the floor"
        case .gap: "Apart"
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
        case .elevation: "off the floor"
        case .gap: "apart"
        }
    }

    var systemImage: String {
        switch self {
        case .distance: "arrow.forward.to.line"
        case .height: "arrow.up.and.down"
        case .width: "arrow.left.and.right"
        case .depth: "arrow.up.left.and.arrow.down.right"
        case .length: "ruler"
        case .elevation: "arrow.up.to.line"
        case .gap: "arrow.left.and.line.vertical.and.arrow.right"
        }
    }
}

/// One outlined object on the result photo.
nonisolated struct MeasuredRegion: Sendable, Equatable {
    /// In the uploaded photo's pixels.
    var box: CGRect
    /// What the answer calls it, e.g. "cat on the left"; `nil` for an unnamed object.
    var label: String?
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
    /// Every measured object's region and label, in the order asked (first = `measuredBox`).
    var measuredRegions: [MeasuredRegion] = []
    /// How the region was chosen: "detection", "roi", "center_object" or "center".
    var measured: String? = nil
    /// Horizontal FOV the server used, and whether it was its calibrated
    /// "default" or our "request" value.
    var fovDegreesUsed: Double? = nil
    var fovSource: String? = nil
    /// What a multi-object question asked: "compare_distance", "compare_size", "gap" or "fit".
    var relation: String? = nil
    /// Closest distance between the first two objects (for "how far apart").
    var gapMeters: Double? = nil
    /// Set when depth was rescaled using a standard-size object (door, stop sign…).
    var depthScale: Double? = nil
    /// What the server says the question asked for, in order ("distance", "height",
    /// "width", "length", "size", "elevation"). Empty for older servers.
    var asked: [String] = []

    var measuredBoxes: [CGRect] { measuredRegions.map(\.box) }

    /// The server's reading of the question as the app's intent (for icons);
    /// `nil` for older servers, which then fall back to the app's keyword guess.
    var askedIntent: QueryIntent? {
        switch asked.first {
        case "distance": .distance
        case "height", "elevation": .height
        case "width", "length", "size": .dimensions
        default: nil
        }
    }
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
        if let objects = objectSummary(for: answer, units: units) { return objects }
        let sizeKinds: Set<MeasurementKind> = [.width, .height, .depth, .length]
        let hasSize = answer.measurements.contains { sizeKinds.contains($0.kind) }
        // Sizes always read W × H × D, even when the tiles lead with the height.
        let sizeOrder: [MeasurementKind] = [.width, .length, .height, .depth]
        let shown = hasSize
            ? answer.measurements.filter { sizeKinds.contains($0.kind) }
                .sorted { (sizeOrder.firstIndex(of: $0.kind) ?? 0) < (sizeOrder.firstIndex(of: $1.kind) ?? 0) }
            : answer.measurements
        guard !shown.isEmpty else { return nil }
        return shown.map { shortLength($0.meters, units: units) }.joined(separator: " × ")
    }

    /// Compact labeled summary for lists, e.g. "12 ft away · 5′ 3″ tall".
    static func labeledSummary(for answer: SpatialAnswer, units: MeasurementUnits) -> String? {
        if let objects = objectSummary(for: answer, units: units) { return objects }
        guard !answer.measurements.isEmpty else { return nil }
        return answer.measurements
            .map { "\(shortLength($0.meters, units: units)) \($0.kind.suffix)" }
            .joined(separator: " · ")
    }

    /// Several named objects, one entry each: "Cat 5 ft · Dog 9 ft",
    /// "Chair 1′ 8″ × 3′ · Table 4′ × 2′ 6″", "Couch 6 ft · Table 8 ft · 3 ft apart".
    /// `nil` when no measurement carries a label (single-object answers).
    static func objectSummary(for answer: SpatialAnswer, units: MeasurementUnits) -> String? {
        let measurements = answer.measurements
        guard measurements.contains(where: { $0.label != nil }) else { return nil }

        // Consecutive measurements of the same object (e.g. its width and height) form one entry.
        var groups: [[SpatialMeasurement]] = []
        for measurement in measurements {
            if let last = groups.last?.last, last.label != nil, last.label == measurement.label {
                groups[groups.count - 1].append(measurement)
            } else {
                groups.append([measurement])
            }
        }
        return groups.map { group in
            let values = group.map { shortLength($0.meters, units: units) }.joined(separator: " × ")
            let first = group[0]
            guard let label = first.label, !label.isEmpty else { return "\(values) \(first.kind.suffix)" }
            // Distances read best bare ("Cat 5 ft"); a lone height etc. keeps its word ("Shelf 3′ off the floor").
            let suffix = group.count == 1 && first.kind != .distance ? " \(first.kind.suffix)" : ""
            return "\(label.prefix(1).uppercased() + label.dropFirst()) \(values)\(suffix)"
        }
        .joined(separator: " · ")
    }

    /// Summary for the Recent list: several objects as "Cat 5 ft · Dog 9 ft"; sizes as
    /// "W × H" or "W × H × D" (no distance); otherwise "12 ft away", "6′ tall · 8 ft away".
    static func listSummary(for answer: SpatialAnswer, units: MeasurementUnits) -> String? {
        if let objects = objectSummary(for: answer, units: units) { return objects }
        // "How high off the floor…": that's the answer, not the object's size.
        if let elevation = answer.measurements.first(where: { $0.kind == .elevation }) {
            return "\(shortLength(elevation.meters, units: units)) \(elevation.kind.suffix)"
        }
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
        case .elevation: return "\(subject) is about \(value) off the floor."
        case .gap: return "They're about \(value) apart."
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
