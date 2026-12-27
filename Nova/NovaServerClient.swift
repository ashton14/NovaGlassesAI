import Foundation

/// Client for the NovaGlassesAI depth server.
///
/// - `GET /health` — no auth.
/// - `POST /analyze` — multipart (`image`, `prompt`, optional `fov_deg`, `roi_json`),
///   `Authorization: Bearer <key>`.
///
/// The server scales to zero, so the first request after idle can take 30–90 s
/// while a GPU spins up; requests allow 120 s.
nonisolated struct NovaServerClient: SpatialAnalyzing {
    static let defaultBaseURL = "https://ashton14--nova-glasses-server-fastapi-app.us-east.modal.run"
    static let requestTimeout: TimeInterval = 120

    let baseURL: URL
    let apiKey: String
    private let session: URLSession

    init(baseURLString: String, apiKey: String = Secrets.novaAPIKey) throws(NovaServerError) {
        // Accept a pasted ".../analyze" URL too.
        var trimmed = baseURLString.trimmingCharacters(in: .whitespacesAndNewlines)
        for suffix in ["/analyze", "/health", "/"] where trimmed.hasSuffix(suffix) {
            trimmed.removeLast(suffix.count)
        }
        guard let url = URL(string: trimmed), url.scheme == "https" || url.scheme == "http", url.host() != nil else {
            throw .invalidURL
        }
        self.baseURL = url
        self.apiKey = apiKey

        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = Self.requestTimeout
        config.timeoutIntervalForResource = Self.requestTimeout + 30
        config.waitsForConnectivity = false
        self.session = URLSession(configuration: config)
    }

    // MARK: Models

    struct Health: Decodable, Sendable {
        let status: String
        let depthModel: String?
        let device: String?
        let detectorsEnabled: Bool?

        enum CodingKeys: String, CodingKey {
            case status
            case depthModel = "depth_model"
            case device
            case detectorsEnabled = "detectors_enabled"
        }
    }

    struct Dimensions: Decodable, Sendable {
        let width: Double?
        let height: Double?
    }

    struct Pipeline: Decodable, Sendable {
        let depthModel: String?
        let detectorModel: String?
        let latencyMs: Double?

        enum CodingKeys: String, CodingKey {
            case depthModel = "depth_model"
            case detectorModel = "detector_model"
            case latencyMs = "latency_ms"
        }
    }

    struct AnalyzeResponse: Decodable, Sendable {
        let answer: String
        let spokenAnswer: String
        let distanceMeters: Double?
        let distanceFeet: Double?
        let estimatedDimensionsMeters: Dimensions?
        let confidenceNote: String?
        let pipeline: Pipeline?

        enum CodingKeys: String, CodingKey {
            case answer
            case spokenAnswer = "spoken_answer"
            case distanceMeters = "distance_meters"
            case distanceFeet = "distance_feet"
            case estimatedDimensionsMeters = "estimated_dimensions_meters"
            case confidenceNote = "confidence_note"
            case pipeline
        }
    }

    /// Normalized (0–1) region of interest, top-left origin.
    struct ROI: Encodable, Sendable {
        let x: Double
        let y: Double
        let w: Double
        let h: Double
    }

    private struct ErrorBody: Decodable {
        let detail: String?
    }

    // MARK: Endpoints

    func health() async throws(NovaServerError) -> Health {
        var request = URLRequest(url: baseURL.appending(path: "health"))
        request.timeoutInterval = Self.requestTimeout
        let data = try await send(request)
        do {
            return try JSONDecoder().decode(Health.self, from: data)
        } catch {
            throw .unreadableResponse
        }
    }

    func analyze(image jpeg: Data, prompt: String, fovDeg: Double? = nil, roi: ROI? = nil) async throws(NovaServerError) -> AnalyzeResponse {
        guard !apiKey.isEmpty, apiKey != Secrets.placeholder else { throw .missingAPIKey }

        var form = MultipartForm()
        form.addFile(name: "image", filename: "photo.jpg", contentType: "image/jpeg", data: jpeg)
        form.addField(name: "prompt", value: prompt)
        if let fovDeg {
            form.addField(name: "fov_deg", value: String(fovDeg))
        }
        if let roi, let json = try? JSONEncoder().encode(roi), let string = String(data: json, encoding: .utf8) {
            form.addField(name: "roi_json", value: string)
        }

        var request = URLRequest(url: baseURL.appending(path: "analyze"))
        request.httpMethod = "POST"
        request.timeoutInterval = Self.requestTimeout
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        request.setValue(form.contentType, forHTTPHeaderField: "Content-Type")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        request.httpBody = form.finalize()

        let data = try await send(request)
        do {
            return try JSONDecoder().decode(AnalyzeResponse.self, from: data)
        } catch {
            throw .unreadableResponse
        }
    }

    // MARK: SpatialAnalyzing

    func analyze(_ query: SpatialQuery) async throws -> SpatialAnswer {
        let response = try await analyze(image: query.imageJPEG, prompt: query.question)

        var measurements: [SpatialMeasurement] = []
        if let meters = response.distanceMeters ?? response.distanceFeet.map({ $0 * 0.3048 }) {
            measurements.append(SpatialMeasurement(label: nil, kind: .distance, meters: meters, confidence: nil))
        }
        if let dims = response.estimatedDimensionsMeters {
            if let width = dims.width {
                measurements.append(SpatialMeasurement(label: nil, kind: .width, meters: width, confidence: nil))
            }
            if let height = dims.height {
                measurements.append(SpatialMeasurement(label: nil, kind: .height, meters: height, confidence: nil))
            }
        }
        // Lead with what the user asked about.
        if query.intent == .height || query.intent == .dimensions {
            measurements.sort { ($0.kind == .distance ? 1 : 0) < ($1.kind == .distance ? 1 : 0) }
        }

        let spoken = response.spokenAnswer.trimmingCharacters(in: .whitespacesAndNewlines)
        return SpatialAnswer(
            spokenText: spoken.isEmpty ? response.answer : spoken,
            measurements: measurements,
            displayText: response.answer,
            confidenceNote: response.confidenceNote
        )
    }

    // MARK: Transport

    private func send(_ request: URLRequest) async throws(NovaServerError) -> Data {
        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await session.data(for: request)
        } catch let error as URLError {
            switch error.code {
            case .timedOut: throw .timedOut
            case .notConnectedToInternet, .networkConnectionLost, .dataNotAllowed: throw .offline
            case .cancelled: throw .cancelled
            default: throw .network(error.localizedDescription)
            }
        } catch {
            throw .network(error.localizedDescription)
        }

        guard let http = response as? HTTPURLResponse else { throw .unreadableResponse }
        guard (200..<300).contains(http.statusCode) else {
            let detail = (try? JSONDecoder().decode(ErrorBody.self, from: data))?.detail
            throw NovaServerError(status: http.statusCode, detail: detail)
        }
        return data
    }
}

// MARK: - Errors

nonisolated enum NovaServerError: LocalizedError, Sendable {
    case invalidURL
    case missingAPIKey
    case badRequest(String?)       // 400
    case unauthorized              // 401
    case tooLarge                  // 413
    case unsupportedImage          // 415
    case invalidParameters(String?) // 422
    case modelUnavailable          // 503
    case http(Int, String?)
    case timedOut
    case offline
    case cancelled
    case network(String)
    case unreadableResponse

    init(status: Int, detail: String?) {
        switch status {
        case 400: self = .badRequest(detail)
        case 401: self = .unauthorized
        case 413: self = .tooLarge
        case 415: self = .unsupportedImage
        case 422: self = .invalidParameters(detail)
        case 503: self = .modelUnavailable
        default: self = .http(status, detail)
        }
    }

    /// Shown on screen.
    var errorDescription: String? {
        switch self {
        case .invalidURL: "The server address in Settings isn't valid."
        case .missingAPIKey: "No server API key. Add it to Secrets.swift."
        case .badRequest(let detail): "The server couldn't read that request." + Self.suffix(detail)
        case .unauthorized: "The server rejected Nova's API key."
        case .tooLarge: "That photo is too large for the server (max 15 MB)."
        case .unsupportedImage: "The server only accepts JPEG or PNG photos."
        case .invalidParameters(let detail): "The server didn't accept the photo settings." + Self.suffix(detail)
        case .modelUnavailable: "The depth model is unavailable right now. Try again in a minute."
        case .http(let code, let detail): "Server error (\(code))." + Self.suffix(detail)
        case .timedOut: "The server took too long to answer. Try again."
        case .offline: "No internet connection."
        case .cancelled: "The request was cancelled."
        case .network(let message): "Network problem: \(message)"
        case .unreadableResponse: "The server sent an answer Nova couldn't read."
        }
    }

    /// Short version spoken through the glasses.
    var spokenText: String {
        switch self {
        case .invalidURL, .missingAPIKey: "Nova isn't set up to reach the server yet."
        case .unauthorized: "The server rejected my key."
        case .tooLarge: "That photo was too large."
        case .unsupportedImage: "The server couldn't use that photo."
        case .badRequest, .invalidParameters, .unreadableResponse: "Something went wrong reading that photo."
        case .modelUnavailable: "The depth model isn't available right now. Try again in a minute."
        case .http: "The server had a problem. Try again."
        case .timedOut: "The server took too long. Try again."
        case .offline: "I'm offline right now."
        case .cancelled: "Cancelled."
        case .network: "I couldn't reach the server."
        }
    }

    private static func suffix(_ detail: String?) -> String {
        guard let detail, !detail.isEmpty else { return "" }
        return " (\(detail.prefix(160)))"
    }
}

// MARK: - Multipart body

nonisolated private struct MultipartForm {
    private let boundary = "Nova-\(UUID().uuidString)"
    private var body = Data()

    var contentType: String { "multipart/form-data; boundary=\(boundary)" }

    mutating func addField(name: String, value: String) {
        append("--\(boundary)\r\n")
        append("Content-Disposition: form-data; name=\"\(name)\"\r\n\r\n")
        append("\(value)\r\n")
    }

    mutating func addFile(name: String, filename: String, contentType: String, data: Data) {
        append("--\(boundary)\r\n")
        append("Content-Disposition: form-data; name=\"\(name)\"; filename=\"\(filename)\"\r\n")
        append("Content-Type: \(contentType)\r\n\r\n")
        body.append(data)
        append("\r\n")
    }

    func finalize() -> Data {
        var result = body
        result.append(Data("--\(boundary)--\r\n".utf8))
        return result
    }

    private mutating func append(_ string: String) {
        body.append(Data(string.utf8))
    }
}
