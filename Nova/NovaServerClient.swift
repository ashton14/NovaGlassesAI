import CoreGraphics
import Foundation

/// Client for the NovaGlassesAI depth server.
///
/// - `GET /health` — no auth.
/// - `POST /analyze` — multipart (`image`, `prompt`, optional `fov_deg`, `roi_json`),
///   `Authorization: Bearer <key>`.
///
/// The server scales to zero, so the first request after ~5 min idle can take
/// 15–60 s while it starts (then ~1 s). Requests allow 90 s and retry once on timeout.
/// Call `health()` early (app open / glasses connect) to wake it up.
nonisolated struct NovaServerClient: SpatialAnalyzing {
    static let defaultBaseURL = "https://ashton14--nova-glasses-server-fastapi-app.us-east.modal.run"
    static let requestTimeout: TimeInterval = 90
    /// Longest side of uploaded photos — the depth model works at low resolution anyway.
    static let maxImageLongEdge: CGFloat = 1600

    let baseURL: URL
    let apiKey: String
    private let session: URLSession

    /// - Parameter session: Inject a custom session (e.g. a stubbed one in tests).
    init(baseURLString: String, apiKey: String = Secrets.novaAPIKey, session: URLSession? = nil) throws(NovaServerError) {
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

        if let session {
            self.session = session
        } else {
            let config = URLSessionConfiguration.default
            config.timeoutIntervalForRequest = Self.requestTimeout
            config.timeoutIntervalForResource = Self.requestTimeout + 30
            config.waitsForConnectivity = false
            self.session = URLSession(configuration: config)
        }
    }

    // MARK: Models

    struct Health: Decodable, Sendable {
        let status: String
        let depthModel: String?
        let device: String?
        /// Names of enabled object detectors (empty when none).
        let detectorsEnabled: [String]

        enum CodingKeys: String, CodingKey {
            case status
            case depthModel = "depth_model"
            case device
            case detectorsEnabled = "detectors_enabled"
        }

        init(from decoder: any Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            status = try c.decode(String.self, forKey: .status)
            depthModel = try c.decodeIfPresent(String.self, forKey: .depthModel)
            device = try c.decodeIfPresent(String.self, forKey: .device)
            // Tolerate an older boolean form of this field.
            if let names = try? c.decodeIfPresent([String].self, forKey: .detectorsEnabled) {
                detectorsEnabled = names
            } else {
                detectorsEnabled = []
            }
        }
    }

    struct Dimensions: Decodable, Sendable {
        let width: Double?
        let height: Double?
        /// Front to back. `nil` (missing or null) when depth couldn't be measured.
        let depth: Double?
    }

    struct Pipeline: Decodable, Sendable {
        let depthModel: String?
        let detectorModel: String?
        let latencyMs: Double?
        /// Horizontal FOV the server actually used.
        let fovDeg: Double?
        /// "default" (server's calibrated value) or "request" (our `fov_deg`).
        let fovSource: String?

        enum CodingKeys: String, CodingKey {
            case depthModel = "depth_model"
            case detectorModel = "detector_model"
            case latencyMs = "latency_ms"
            case fovDeg = "fov_deg"
            case fovSource = "fov_source"
        }
    }

    /// One measured object; the response's top-level fields repeat the first.
    struct ObjectMeasurement: Decodable, Sendable {
        let label: String?
        let distanceMeters: Double?
        let estimatedDimensionsMeters: Dimensions?
        /// Bottom of the object above the floor, when the question asked.
        let elevationMeters: Double?
        let bbox: [Double]?

        enum CodingKeys: String, CodingKey {
            case label
            case distanceMeters = "distance_meters"
            case estimatedDimensionsMeters = "estimated_dimensions_meters"
            case elevationMeters = "elevation_meters"
            case bbox
        }

        // Field by field, so one odd value never drops the whole object.
        init(from decoder: any Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            label = (try? c.decodeIfPresent(String.self, forKey: .label))?.trimmingCharacters(in: .whitespaces)
            distanceMeters = try? c.decodeIfPresent(Double.self, forKey: .distanceMeters)
            estimatedDimensionsMeters = try? c.decodeIfPresent(Dimensions.self, forKey: .estimatedDimensionsMeters)
            elevationMeters = try? c.decodeIfPresent(Double.self, forKey: .elevationMeters)
            bbox = try? c.decodeIfPresent([Double].self, forKey: .bbox)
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
        /// Measured region, [x0, y0, x1, y1] in the uploaded photo's pixels.
        let bbox: [Double]?
        /// "detection", "roi", "center_object" or "center".
        let measured: String?
        /// Every measured object in the order asked (first = the top-level fields). Empty on old servers.
        let objects: [ObjectMeasurement]
        /// "compare_distance", "compare_size", "gap" or "fit" — only for multi-object questions.
        let relation: String?
        /// Closest distance between the first two objects, for "how far apart".
        let gapMeters: Double?
        /// Depth correction factor from a standard-size object (door, stop sign…).
        let depthScale: Double?
        /// What the question asked for, in order; the answer leads with the first. Empty on old servers.
        let asked: [String]

        enum CodingKeys: String, CodingKey {
            case answer
            case spokenAnswer = "spoken_answer"
            case distanceMeters = "distance_meters"
            case distanceFeet = "distance_feet"
            case estimatedDimensionsMeters = "estimated_dimensions_meters"
            case confidenceNote = "confidence_note"
            case pipeline
            case bbox
            case measured
            case objects
            case relation
            case gapMeters = "gap_meters"
            case depthScale = "depth_scale"
            case asked
        }

        init(from decoder: any Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            answer = try c.decode(String.self, forKey: .answer)
            spokenAnswer = try c.decode(String.self, forKey: .spokenAnswer)
            distanceMeters = try c.decodeIfPresent(Double.self, forKey: .distanceMeters)
            distanceFeet = try c.decodeIfPresent(Double.self, forKey: .distanceFeet)
            estimatedDimensionsMeters = try c.decodeIfPresent(Dimensions.self, forKey: .estimatedDimensionsMeters)
            confidenceNote = try c.decodeIfPresent(String.self, forKey: .confidenceNote)
            // Optional extras: never fail the answer over them.
            pipeline = try? c.decodeIfPresent(Pipeline.self, forKey: .pipeline)
            bbox = try? c.decodeIfPresent([Double].self, forKey: .bbox)
            measured = try? c.decodeIfPresent(String.self, forKey: .measured)
            objects = (try? c.decodeIfPresent([ObjectMeasurement].self, forKey: .objects)) ?? []
            relation = try? c.decodeIfPresent(String.self, forKey: .relation)
            gapMeters = try? c.decodeIfPresent(Double.self, forKey: .gapMeters)
            depthScale = try? c.decodeIfPresent(Double.self, forKey: .depthScale)
            asked = (try? c.decodeIfPresent([String].self, forKey: .asked)) ?? []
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

    func analyze(image jpeg: Data, prompt: String, roi: ROI? = nil, fovDeg: Double? = nil) async throws(NovaServerError) -> AnalyzeResponse {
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

        // Cold starts can exceed the timeout; one retry usually lands on a warm server.
        let data: Data
        do {
            data = try await send(request)
        } catch .timedOut {
            print("Nova server: /analyze timed out, retrying once")
            data = try await send(request)
        }
        do {
            return try JSONDecoder().decode(AnalyzeResponse.self, from: data)
        } catch {
            throw .unreadableResponse
        }
    }

    // MARK: SpatialAnalyzing

    func analyze(_ query: SpatialQuery) async throws -> SpatialAnswer {
        // The server answers in metric when the prompt mentions meters.
        var prompt = query.question
        let lower = prompt.lowercased()
        if query.units == .metric, !lower.contains("meter"), !lower.contains("metre"), !lower.contains("cm") {
            prompt += " (in meters)"
        }
        let response = try await analyze(image: query.imageJPEG, prompt: prompt, fovDeg: query.fovDegrees)
        print("Nova server: used fov \(response.pipeline?.fovDeg.map { "\($0)°" } ?? "?") (source: \(response.pipeline?.fovSource ?? "?")), measured \(response.measured ?? "?")")

        print("Nova server: \(response.objects.count) object(s) \(response.objects.map { $0.label ?? "–" }), relation \(response.relation ?? "none"), gap \(response.gapMeters.map { "\($0) m" } ?? "–"), depth scale \(response.depthScale.map { "\($0)" } ?? "–") · \(response.answer)")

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
            // After width and height, so the headline reads "W × H × D".
            if let depth = dims.depth {
                measurements.append(SpatialMeasurement(label: nil, kind: .depth, meters: depth, confidence: nil))
            }
        }
        // "How high off the floor is the shelf?" — the height above the floor leads.
        if response.objects.count == 1, let elevation = response.objects[0].elevationMeters {
            measurements.insert(SpatialMeasurement(label: nil, kind: .elevation, meters: elevation, confidence: nil), at: 0)
        }
        // Lead with what the user asked about: the server's `asked`, else the app's guess.
        if !response.asked.isEmpty {
            measurements = Self.ordered(measurements, by: response.asked)
        } else if query.intent == .height || query.intent == .dimensions {
            measurements.sort { ($0.kind == .distance ? 1 : 0) < ($1.kind == .distance ? 1 : 0) }
        }
        // Several objects: labeled tiles per object for what the server measured.
        if response.objects.count > 1 {
            measurements = Self.perObjectMeasurements(
                response.objects, relation: response.relation, asked: response.asked, intent: query.intent
            )
        }
        if response.relation == "gap", let gap = response.gapMeters {
            measurements.append(SpatialMeasurement(label: nil, kind: .gap, meters: gap, confidence: nil))
        }

        let spoken = response.spokenAnswer.trimmingCharacters(in: .whitespacesAndNewlines)
        return SpatialAnswer(
            spokenText: spoken.isEmpty ? response.answer : spoken,
            measurements: measurements,
            displayText: response.answer,
            confidenceNote: response.confidenceNote,
            measuredBox: response.bbox.flatMap(Self.rect(fromBBox:)),
            measuredRegions: response.objects.compactMap { object in
                object.bbox.flatMap(Self.rect(fromBBox:)).map { MeasuredRegion(box: $0, label: object.label) }
            },
            measured: response.measured,
            fovDegreesUsed: response.pipeline?.fovDeg,
            fovSource: response.pipeline?.fovSource,
            relation: response.relation,
            gapMeters: response.gapMeters,
            depthScale: response.depthScale,
            asked: response.asked
        )
    }

    /// Tile kinds for one `asked` entry ("distance", "height", "width", "length", "size", "elevation").
    static func kinds(forAsked asked: String) -> [MeasurementKind] {
        switch asked {
        case "distance": [.distance]
        case "height": [.height]
        case "width", "length": [.width, .length]
        case "size": [.width, .length, .height, .depth]
        case "elevation": [.elevation]
        default: []
        }
    }

    /// Stable reorder: tiles for `asked[0]` first, then `asked[1]`…, then the rest as they were,
    /// with an unasked distance last (it's context, not the answer).
    static func ordered(_ measurements: [SpatialMeasurement], by asked: [String]) -> [SpatialMeasurement] {
        func rank(_ kind: MeasurementKind) -> Int {
            asked.firstIndex { kinds(forAsked: $0).contains(kind) } ?? (kind == .distance ? asked.count + 1 : asked.count)
        }
        return measurements.enumerated()
            .sorted { (rank($0.element.kind), $0.offset) < (rank($1.element.kind), $1.offset) }
            .map(\.element)
    }

    /// Tiles for a multi-object answer. The server decides what was asked (`relation`,
    /// then `asked`); the app's own keyword guess (`intent`) is only for older servers
    /// that send neither, e.g. "how tall are both chairs".
    static func perObjectMeasurements(
        _ objects: [ObjectMeasurement], relation: String?, asked: [String] = [], intent: QueryIntent
    ) -> [SpatialMeasurement] {
        let lead = asked.first
        let wantsElevation = lead == "elevation" || (lead == nil && objects.contains { $0.elevationMeters != nil })
        let wantsSize = relation == "compare_size" || relation == "fit" || lead == "size"
        let wantsWidth = relation == nil && (lead == "width" || lead == "length")
        let wantsHeight = relation == nil && (lead == "height" || (lead == nil && intent == .height))

        return objects.enumerated().flatMap { index, object -> [SpatialMeasurement] in
            func tile(_ kind: MeasurementKind, _ meters: Double?) -> SpatialMeasurement? {
                meters.map { SpatialMeasurement(label: object.label, kind: kind, meters: $0, confidence: nil) }
            }
            let dims = object.estimatedDimensionsMeters
            // Fit compares the two smallest sides, so the first object's depth matters too.
            let showsDepth = relation == "fit" ? index == 0 : lead == "size"
            let chosen: [SpatialMeasurement] = if wantsElevation {
                [tile(.elevation, object.elevationMeters)].compactMap { $0 }
            } else if wantsSize {
                [tile(.width, dims?.width), tile(.height, dims?.height), showsDepth ? tile(.depth, dims?.depth) : nil]
                    .compactMap { $0 }
            } else if wantsWidth {
                [tile(.width, dims?.width)].compactMap { $0 }
            } else if wantsHeight {
                [tile(.height, dims?.height)].compactMap { $0 }
            } else {
                []
            }
            // Nothing for the asked measurement: fall back to how far away it is.
            return chosen.isEmpty ? [tile(.distance, object.distanceMeters)].compactMap { $0 } : chosen
        }
    }

    /// `[x0, y0, x1, y1]` → rect, or `nil` if malformed.
    static func rect(fromBBox box: [Double]) -> CGRect? {
        guard box.count == 4, box[2] > box[0], box[3] > box[1] else { return nil }
        return CGRect(x: box[0], y: box[1], width: box[2] - box[0], height: box[3] - box[1])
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
            print("Nova server: HTTP \(http.statusCode) from \(request.url?.path() ?? "?"): \(detail ?? "no detail")")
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

    /// Spoken through the glasses — kept short; details go to the screen and log.
    var spokenText: String {
        switch self {
        case .offline: "Sorry, I'm offline right now."
        default: "Sorry, I couldn't measure that."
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
