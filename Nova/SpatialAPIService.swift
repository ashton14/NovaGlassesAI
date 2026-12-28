import Foundation

// MARK: - Request

/// Everything Nova sends to the spatial model for one question.
nonisolated struct SpatialQuery: Sendable {
    var imageJPEG: Data
    var question: String
    var intent: QueryIntent
    var units: MeasurementUnits
    var imageWidth: Int?
    var imageHeight: Int?
    /// Horizontal field of view of the image, in degrees, when known.
    var fovDegrees: Double? = nil
}

// MARK: - Protocol

/// The plug-in point for your distance / size model.
/// Implemented by the live HTTP client and by `MockSpatialService`.
nonisolated protocol SpatialAnalyzing: Sendable {
    func analyze(_ query: SpatialQuery) async throws -> SpatialAnswer
}

// MARK: - Errors

nonisolated enum SpatialAPIError: LocalizedError {
    case invalidURL(String)
    case badStatus(Int, body: String)
    case emptyAnswer
    case decoding(any Error)

    var errorDescription: String? {
        switch self {
        case .invalidURL(let url):
            "The server URL “\(url)” isn't valid."
        case .badStatus(let code, let body):
            "Server returned HTTP \(code). \(body.prefix(200))"
        case .emptyAnswer:
            "The model returned no answer or measurements."
        case .decoding(let error):
            "Couldn't read the model response: \(error.localizedDescription)"
        }
    }
}

// MARK: - Live HTTP client

/// POSTs JSON:
/// ```json
/// { "image_base64": "...", "question": "how far away is that ladder",
///   "intent": "distance", "units": "imperial", "image_width": 1024, "image_height": 768 }
/// ```
/// and expects:
/// ```json
/// { "answer": "optional sentence to speak",
///   "measurements": [ { "label": "ladder", "kind": "distance", "value_m": 3.66, "confidence": 0.8 } ] }
/// ```
/// `kind` is one of: distance, height, width, depth, length. Values are always meters.
nonisolated struct SpatialAPIService: SpatialAnalyzing {
    /// Replace with your deployed model endpoint (or set it in the app's Settings).
    static let defaultBaseURL = "https://YOUR_SERVER_URL/analyze"

    let endpoint: URL
    var timeout: TimeInterval = 30
    var session: URLSession = .shared

    init(endpoint: URL) {
        self.endpoint = endpoint
    }

    init(urlString: String) throws {
        guard
            let url = URL(string: urlString.trimmingCharacters(in: .whitespacesAndNewlines)),
            let scheme = url.scheme?.lowercased(),
            ["http", "https"].contains(scheme),
            url.host() != nil
        else {
            throw SpatialAPIError.invalidURL(urlString)
        }
        self.endpoint = url
    }

    private struct RequestBody: Encodable {
        let image_base64: String
        let question: String
        let intent: String
        let units: String
        let image_width: Int?
        let image_height: Int?
    }

    private struct ResponseBody: Decodable {
        struct Measurement: Decodable {
            let label: String?
            let kind: String?
            let value_m: Double
            let confidence: Double?
        }
        let answer: String?
        let measurements: [Measurement]?
    }

    func analyze(_ query: SpatialQuery) async throws -> SpatialAnswer {
        var request = URLRequest(url: endpoint, timeoutInterval: timeout)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        // TODO: Add auth here if your server needs it, e.g.
        // request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        request.httpBody = try JSONEncoder().encode(RequestBody(
            image_base64: query.imageJPEG.base64EncodedString(),
            question: query.question,
            intent: query.intent.rawValue,
            units: query.units.rawValue,
            image_width: query.imageWidth,
            image_height: query.imageHeight
        ))

        let (data, response) = try await session.data(for: request)

        if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            throw SpatialAPIError.badStatus(http.statusCode, body: String(decoding: data, as: UTF8.self))
        }

        let decoded: ResponseBody
        do {
            decoded = try JSONDecoder().decode(ResponseBody.self, from: data)
        } catch {
            throw SpatialAPIError.decoding(error)
        }

        let measurements = (decoded.measurements ?? []).map { item in
            SpatialMeasurement(
                label: item.label,
                kind: item.kind.flatMap(MeasurementKind.init(rawValue:)) ?? Self.defaultKind(for: query.intent),
                meters: item.value_m,
                confidence: item.confidence
            )
        }
        let spoken = decoded.answer?.trimmingCharacters(in: .whitespacesAndNewlines)

        guard !measurements.isEmpty || !(spoken ?? "").isEmpty else {
            throw SpatialAPIError.emptyAnswer
        }
        return SpatialAnswer(spokenText: spoken, measurements: measurements)
    }

    private static func defaultKind(for intent: QueryIntent) -> MeasurementKind {
        switch intent {
        case .height: .height
        case .dimensions: .length
        case .distance, .general: .distance
        }
    }
}

// MARK: - Mock

/// Offline stand-in that returns plausible measurements so the full
/// "Hey Meta, open Nova" → question → photo → spoken answer loop can be tested
/// before the real model exists.
nonisolated struct MockSpatialService: SpatialAnalyzing {
    var latency: Duration = .milliseconds(900)

    func analyze(_ query: SpatialQuery) async throws -> SpatialAnswer {
        try await Task.sleep(for: latency)
        let label = Self.subject(in: query.question)

        let measurements: [SpatialMeasurement] = switch query.intent {
        case .distance:
            [SpatialMeasurement(label: label, kind: .distance, meters: .random(in: 1.5...15), confidence: 0.8)]
        case .height:
            [SpatialMeasurement(label: label, kind: .height, meters: .random(in: 0.5...4), confidence: 0.75)]
        case .dimensions:
            [
                SpatialMeasurement(label: label, kind: .width, meters: .random(in: 0.3...2.5), confidence: 0.7),
                SpatialMeasurement(label: label, kind: .depth, meters: .random(in: 0.2...1.5), confidence: 0.7),
                SpatialMeasurement(label: label, kind: .height, meters: .random(in: 0.3...2.5), confidence: 0.7),
            ]
        case .general:
            [SpatialMeasurement(label: label, kind: .distance, meters: .random(in: 1...10), confidence: 0.6)]
        }
        return SpatialAnswer(spokenText: nil, measurements: measurements)
    }

    /// Picks the noun after "that/this/the", e.g. "how far is that ladder" → "ladder".
    static func subject(in question: String) -> String? {
        let words = question.lowercased()
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { !$0.isEmpty }
        guard let index = words.lastIndex(where: { ["that", "this", "the", "those", "these"].contains($0) }),
              index + 1 < words.count
        else { return nil }
        let stop: Set<String> = ["is", "are", "from", "away", "to", "in", "of", "me", "here"]
        let adjectives: Set<String> = ["tall", "high", "big", "wide", "long", "deep", "large"]
        var tail = Array(words[(index + 1)...].prefix { !stop.contains($0) })
        // "that tree tall" → "tree", but keep "tall tree" intact.
        while let last = tail.last, adjectives.contains(last), tail.count > 1 { tail.removeLast() }
        return tail.isEmpty ? nil : tail.joined(separator: " ")
    }
}
