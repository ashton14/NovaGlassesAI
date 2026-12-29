import Foundation
import ImageIO
import Testing
import UIKit
@testable import Nova

// End-to-end checks for Nova's pipeline without a live server:
// latest photo → resize → multipart POST /analyze (stubbed) → decode → spoken answer.

// MARK: - Stub server

/// Intercepts every request made through `StubServer.session` and answers it
/// with the current `handler`. Tests using it are serialized.
final class StubServer: URLProtocol, @unchecked Sendable {
    struct Reply: Sendable {
        var status = 200
        var json = "{}"
        var delay: Duration = .zero
    }

    nonisolated(unsafe) static var reply = Reply()
    nonisolated(unsafe) static var lastRequest: URLRequest?
    nonisolated(unsafe) static var lastBody = Data()
    nonisolated(unsafe) static var requestCount = 0
    nonisolated(unsafe) static var failFirstWithTimeout = false

    static var session: URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [StubServer.self]
        return URLSession(configuration: config)
    }

    static func reset(_ reply: Reply = Reply()) {
        self.reply = reply
        lastRequest = nil
        lastBody = Data()
        requestCount = 0
        failFirstWithTimeout = false
    }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        Self.lastRequest = request
        Self.lastBody = Self.readBody(of: request)
        Self.requestCount += 1
        if Self.failFirstWithTimeout, Self.requestCount == 1 {
            client?.urlProtocol(self, didFailWithError: URLError(.timedOut))
            return
        }
        let reply = Self.reply
        let seconds = Double(reply.delay.components.seconds) + Double(reply.delay.components.attoseconds) / 1e18
        DispatchQueue.global().asyncAfter(deadline: .now() + seconds) { [self] in
            let response = HTTPURLResponse(
                url: request.url!, statusCode: reply.status, httpVersion: "HTTP/1.1",
                headerFields: ["Content-Type": "application/json"]
            )!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: Data(reply.json.utf8))
            client?.urlProtocolDidFinishLoading(self)
        }
    }

    override func stopLoading() {}

    /// URLSession moves `httpBody` into a stream before it reaches a URLProtocol.
    private static func readBody(of request: URLRequest) -> Data {
        if let body = request.httpBody { return body }
        guard let stream = request.httpBodyStream else { return Data() }
        stream.open()
        defer { stream.close() }
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 64 * 1024)
        while stream.hasBytesAvailable {
            let count = stream.read(&buffer, maxLength: buffer.count)
            guard count > 0 else { break }
            data.append(buffer, count: count)
        }
        return data
    }
}

// MARK: - Fixtures

enum Fixtures {
    static let baseURL = "https://nova.example.test"
    static let apiKey = "test-key-123"

    static let ladderJSON = """
    {
      "answer": "The ladder is about 3.7 m (12 ft) away.",
      "spoken_answer": "The ladder is about twelve feet away.",
      "distance_meters": 3.66,
      "distance_feet": 12.0,
      "estimated_dimensions_meters": {"width": 0.5, "height": 2.4},
      "confidence_note": "Estimate is within about 10 percent.",
      "pipeline": {"depth_model": "depth-pro", "detector_model": "owlv2", "latency_ms": 840,
                   "fov_deg": 72, "fov_source": "default"},
      "bbox": [10, 8, 40, 30],
      "measured": "detection"
    }
    """

    /// A large JPEG, like a full-resolution phone photo.
    static func photo(width: CGFloat = 4032, height: CGFloat = 3024) -> Data {
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        return UIGraphicsImageRenderer(size: CGSize(width: width, height: height), format: format)
            .jpegData(withCompressionQuality: 0.9) { context in
                UIColor.systemTeal.setFill()
                context.fill(CGRect(x: 0, y: 0, width: width, height: height))
            }
    }

    /// A photo carrying camera EXIF. Defaults to a Ray-Ban Meta photo, whose 13 mm
    /// (35 mm-equivalent) would work out to ~90°, not the calibrated 72°.
    static func photoWithLens(
        focal35mm: Int = 13, make: String? = "Meta", model: String? = "Ray-Ban Meta Smart Glasses",
        width: CGFloat = 3024, height: CGFloat = 4032
    ) -> Data {
        let plain = photo(width: width, height: height)
        guard
            let source = CGImageSourceCreateWithData(plain as CFData, nil),
            let output = CFDataCreateMutable(nil, 0),
            let destination = CGImageDestinationCreateWithData(output, "public.jpeg" as CFString, 1, nil)
        else { return plain }
        let exif: [CFString: Any] = [kCGImagePropertyExifFocalLenIn35mmFilm: focal35mm]
        var tiff: [CFString: Any] = [:]
        if let make { tiff[kCGImagePropertyTIFFMake] = make }
        if let model { tiff[kCGImagePropertyTIFFModel] = model }
        let properties: [CFString: Any] = [kCGImagePropertyExifDictionary: exif, kCGImagePropertyTIFFDictionary: tiff]
        CGImageDestinationAddImageFromSource(destination, source, 0, properties as CFDictionary)
        CGImageDestinationFinalize(destination)
        return output as Data
    }

    static func client() throws -> NovaServerClient {
        try NovaServerClient(baseURLString: baseURL + "/analyze", apiKey: apiKey, session: StubServer.session)
    }
}

/// Every suite that talks to `StubServer` is nested here so they never run in
/// parallel (they share the stub's canned reply).
@Suite("Stubbed server", .serialized)
struct StubbedServerTests {}

// MARK: - Server client

extension StubbedServerTests {
@Suite("Nova server client")
struct NovaServerClientTests {

    @Test("Upload is multipart with the photo, prompt and Bearer key")
    func requestFormat() async throws {
        StubServer.reset(.init(json: Fixtures.ladderJSON))
        let jpeg = Fixtures.photo(width: 64, height: 48)

        _ = try await Fixtures.client().analyze(image: jpeg, prompt: "how far is that ladder")

        let request = try #require(StubServer.lastRequest)
        #expect(request.httpMethod == "POST")
        #expect(request.url?.absoluteString == "https://nova.example.test/analyze")
        #expect(request.value(forHTTPHeaderField: "Authorization") == "Bearer \(Fixtures.apiKey)")
        let contentType = try #require(request.value(forHTTPHeaderField: "Content-Type"))
        #expect(contentType.hasPrefix("multipart/form-data; boundary="))

        let body = String(decoding: StubServer.lastBody, as: UTF8.self)
        #expect(body.contains(#"name="image"; filename="photo.jpg""#))
        #expect(body.contains("Content-Type: image/jpeg"))
        #expect(body.contains(#"name="prompt""#))
        #expect(body.contains("how far is that ladder"))
        #expect(!body.contains("fov_deg"), "fov_deg is omitted when unknown")
        #expect(StubServer.lastBody.count > jpeg.count, "Photo bytes are in the body")
    }

    @Test("Response decodes into a spoken answer and measurements")
    func decodesResponse() async throws {
        StubServer.reset(.init(json: Fixtures.ladderJSON))
        let query = SpatialQuery(imageJPEG: Fixtures.photo(width: 64, height: 48), question: "how far is that ladder",
                                 intent: .distance, units: .imperial, imageWidth: 64, imageHeight: 48)

        let answer = try await Fixtures.client().analyze(query)

        #expect(answer.spokenText == "The ladder is about twelve feet away.")
        #expect(answer.displayText == "The ladder is about 3.7 m (12 ft) away.")
        #expect(answer.confidenceNote == "Estimate is within about 10 percent.")
        #expect(answer.measurements.first?.kind == .distance)
        #expect(answer.measurements.first?.meters == 3.66)
        #expect(answer.measurements.contains { $0.kind == .height && $0.meters == 2.4 })
        #expect(answer.fovSource == "default")
        #expect(answer.fovDegreesUsed == 72)
        #expect(answer.measured == "detection")
        #expect(answer.measuredBox == CGRect(x: 10, y: 8, width: 30, height: 22))
    }

    /// The server's final size-answer wording: `answer` names depth when it's
    /// measured, `spoken_answer` never does.
    struct DepthCase: Sendable, CustomTestStringConvertible {
        let name: String
        let dimensions: String
        let answer: String
        let spoken: String
        let confidenceNote: String
        let depth: Double?
        let summary: String
        var testDescription: String { name }
    }

    @Test("Dimensions decode depth when present, null or missing; sizes show W × H (× D)", arguments: [
        DepthCase(
            name: "depth measured",
            dimensions: #"{"width": 0.37, "height": 0.12, "depth": 0.28}"#,
            answer: "The pillow is roughly 37 by 12 by 28 centimeters (width by height by depth). It's about 2 meters away.",
            spoken: "The pillow is roughly thirty seven by twelve centimeters. It's about two meters away.",
            confidenceNote: "Single-image metric depth estimate. Object depth (front to back) is what's visible and may be low.",
            depth: 0.28, summary: "37 cm × 12 cm × 28 cm"),
        DepthCase(
            name: "depth null",
            dimensions: #"{"width": 0.26, "height": 0.05, "depth": null}"#,
            answer: "The sandal is roughly 26 by 5 centimeters. It's about 2 meters away.",
            spoken: "The sandal is roughly twenty six by five centimeters. It's about two meters away.",
            confidenceNote: "Single-image metric depth estimate.",
            depth: nil, summary: "26 cm × 5 cm"),
        DepthCase(
            name: "depth missing",
            dimensions: #"{"width": 0.9, "height": 1.8}"#,
            answer: "The fridge is roughly 90 centimeters by 1.8 meters. It's about 2 meters away.",
            spoken: "The fridge is roughly ninety centimeters by one point eight meters. It's about two meters away.",
            confidenceNote: "Single-image metric depth estimate.",
            depth: nil, summary: "90 cm × 1.8 m"),
    ])
    func decodesDepth(_ c: DepthCase) async throws {
        // Size answers also carry a distance; it must stay out of the size summary.
        let json = """
        {"answer": "\(c.answer)", "spoken_answer": "\(c.spoken)", "confidence_note": "\(c.confidenceNote)",
         "distance_meters": 2.0, "distance_feet": 6.6, "estimated_dimensions_meters": \(c.dimensions)}
        """
        StubServer.reset(.init(json: json))
        let query = SpatialQuery(imageJPEG: Fixtures.photo(width: 64, height: 48), question: "how big is that",
                                 intent: .dimensions, units: .metric, imageWidth: 64, imageHeight: 48)

        let answer = try await Fixtures.client().analyze(query)

        #expect(answer.measurements.first { $0.kind == .depth }?.meters == c.depth)
        #expect(answer.measurements.map(\.kind) == (c.depth == nil ? [.width, .height, .distance] : [.width, .height, .depth, .distance]))
        #expect(MeasurementSpeaker.listSummary(for: answer, units: .metric) == c.summary)
        // The server's text is used unchanged; Nova never says a depth.
        #expect(answer.displayText == c.answer)
        #expect(answer.spokenText == c.spoken)
        #expect(answer.confidenceNote == c.confidenceNote)
    }

    @Test("Several objects give one labeled tile and one outline each")
    func decodesSeveralObjects() async throws {
        StubServer.reset(.init(json: #"""
        {"answer": "The cat is closer.", "spoken_answer": "The cat is closer.", "distance_meters": 2.0,
         "bbox": [10, 8, 40, 30], "measured": "detection",
         "objects": [
           {"label": "cat", "measured": "detection", "distance_meters": 2.0, "bbox": [10, 8, 40, 30]},
           {"label": "dog", "measured": "detection", "distance_meters": 3.5, "bbox": [50, 8, 60, 30]}
         ]}
        """#))
        let query = SpatialQuery(imageJPEG: Fixtures.photo(width: 64, height: 48), question: "is the cat closer than the dog",
                                 intent: .distance, units: .metric, imageWidth: 64, imageHeight: 48)

        let answer = try await Fixtures.client().analyze(query)

        #expect(answer.measurements.map(\.label) == ["cat", "dog"])
        #expect(answer.measurements.map(\.meters) == [2.0, 3.5])
        #expect(answer.measuredBoxes == [CGRect(x: 10, y: 8, width: 30, height: 22), CGRect(x: 50, y: 8, width: 10, height: 22)])
        #expect(answer.measuredRegions.map(\.label) == ["cat", "dog"])
        #expect(MeasurementSpeaker.listSummary(for: answer, units: .metric) == "Cat 2 m · Dog 3.5 m")
    }

    @Test("`asked` puts the asked measurement first, whatever the app guessed", arguments: [
        (["height"], [MeasurementKind.height, .width, .depth, .distance]),
        (["distance"], [.distance, .width, .height, .depth]),
        (["size"], [.width, .height, .depth, .distance]),
        (["distance", "height"], [.distance, .height, .width, .depth]),
    ])
    func askedOrdersTiles(asked: [String], kinds: [MeasurementKind]) async throws {
        let askedJSON = asked.map { "\"\($0)\"" }.joined(separator: ", ")
        let answer = try await analyzeMulti("""
        {"answer": "a", "spoken_answer": "a", "distance_meters": 2.0, "asked": [\(askedJSON)],
         "estimated_dimensions_meters": {"width": 0.5, "height": 0.9, "depth": 0.4}}
        """, intent: .general)

        #expect(answer.asked == asked)
        #expect(answer.measurements.map(\.kind) == kinds)
        // Sizes always read W × H × D, even when height leads.
        #expect(MeasurementSpeaker.headline(for: answer, units: .metric) == "50 cm × 90 cm × 40 cm")
    }

    @Test("`asked` maps to the history icon intent; old servers leave it to the app")
    func askedIntent() {
        func intent(_ asked: [String]) -> QueryIntent? {
            SpatialAnswer(spokenText: "", measurements: [], asked: asked).askedIntent
        }
        #expect(intent(["distance"]) == .distance)
        #expect(intent(["height"]) == .height)
        #expect(intent(["elevation"]) == .height)
        #expect(intent(["size"]) == .dimensions)
        #expect(intent(["length", "distance"]) == .dimensions)
        #expect(intent([]) == nil)
    }

    @Test("Several objects: `asked` picks the tiles when there's no relation")
    func askedPicksMultiObjectTiles() async throws {
        let objects = #"""
        "objects": [
          {"label": "chair", "distance_meters": 2.0, "estimated_dimensions_meters": {"width": 0.5, "height": 0.9}},
          {"label": "table", "distance_meters": 3.0, "estimated_dimensions_meters": {"width": 1.2, "height": 0.75}}
        ]
        """#
        // The app guessed distance, but the server says height was asked.
        let height = try await analyzeMulti(#"{"answer": "a", "spoken_answer": "a", "asked": ["height"], "# + objects + "}")
        #expect(height.measurements.map(\.kind) == [.height, .height])
        #expect(height.measurements.map(\.meters) == [0.9, 0.75])

        let width = try await analyzeMulti(#"{"answer": "a", "spoken_answer": "a", "asked": ["width"], "# + objects + "}",
                                           intent: .height)
        #expect(width.measurements.map(\.kind) == [.width, .width])

        let distance = try await analyzeMulti(#"{"answer": "a", "spoken_answer": "a", "asked": ["distance"], "# + objects + "}",
                                              intent: .height)
        #expect(distance.measurements.map(\.kind) == [.distance, .distance])
    }

    @Test("Fit also shows the first object's depth")
    func fitShowsFirstDepth() async throws {
        let answer = try await analyzeMulti(#"""
        {"answer": "It fits.", "spoken_answer": "It fits.", "relation": "fit", "asked": ["size"],
         "objects": [
           {"label": "box", "distance_meters": 1.0, "estimated_dimensions_meters": {"width": 0.4, "height": 0.3, "depth": 0.2}},
           {"label": "shelf", "distance_meters": 1.5, "estimated_dimensions_meters": {"width": 0.8, "height": 0.35, "depth": 0.3}}
         ]}
        """#)

        #expect(answer.measurements.map(\.label) == ["box", "box", "box", "shelf", "shelf"])
        #expect(answer.measurements.map(\.kind) == [.width, .height, .depth, .width, .height])
    }

    /// Runs one multi-object response through the client (metric, distance intent).
    private func analyzeMulti(_ json: String, intent: QueryIntent = .distance) async throws -> SpatialAnswer {
        StubServer.reset(.init(json: json))
        let query = SpatialQuery(imageJPEG: Fixtures.photo(width: 64, height: 48), question: "question",
                                 intent: intent, units: .metric, imageWidth: 64, imageHeight: 48)
        return try await Fixtures.client().analyze(query)
    }

    @Test("“How far apart” adds an Apart tile from gap_meters")
    func gapRelation() async throws {
        let answer = try await analyzeMulti(#"""
        {"answer": "The couch and the table are about 90 cm apart.", "spoken_answer": "About ninety centimeters apart.",
         "distance_meters": 2.1, "relation": "gap", "gap_meters": 0.9,
         "objects": [
           {"label": "couch", "measured": "detection", "distance_meters": 2.1},
           {"label": "table", "measured": "detection", "distance_meters": 3.0}
         ]}
        """#)

        #expect(answer.relation == "gap")
        #expect(answer.gapMeters == 0.9)
        #expect(answer.measurements.map(\.kind) == [.distance, .distance, .gap])
        #expect(answer.measurements.last?.label == nil)
        #expect(MeasurementSpeaker.listSummary(for: answer, units: .metric) == "Couch 2.1 m · Table 3 m · 90 cm apart")
        #expect(answer.spokenText == "About ninety centimeters apart.")
    }

    @Test("Size comparisons show width and height per object, whatever the app guessed")
    func compareSize() async throws {
        // The app's keyword guess says "distance"; the server's relation wins.
        let answer = try await analyzeMulti(#"""
        {"answer": "The table is bigger.", "spoken_answer": "The table is bigger.", "distance_meters": 2.0, "relation": "compare_size",
         "objects": [
           {"label": "chair", "measured": "detection", "distance_meters": 2.0, "estimated_dimensions_meters": {"width": 0.5, "height": 0.9}},
           {"label": "table", "measured": "detection", "distance_meters": 3.0, "estimated_dimensions_meters": {"width": 1.4, "height": 0.75, "depth": null}}
         ]}
        """#, intent: .distance)

        #expect(answer.measurements.map(\.kind) == [.width, .height, .width, .height])
        #expect(answer.measurements.map(\.label) == ["chair", "chair", "table", "table"])
        #expect(MeasurementSpeaker.listSummary(for: answer, units: .metric) == "Chair 50 cm × 90 cm · Table 1.4 m × 75 cm")
    }

    @Test("“How high off the floor” leads with an Off the floor tile")
    func elevation() async throws {
        let answer = try await analyzeMulti(#"""
        {"answer": "The shelf is about 1.2 m off the floor.", "spoken_answer": "About one point two meters off the floor.",
         "distance_meters": 2.5, "estimated_dimensions_meters": {"width": 0.8, "height": 0.3},
         "objects": [{"label": "shelf", "measured": "detection", "distance_meters": 2.5,
                      "estimated_dimensions_meters": {"width": 0.8, "height": 0.3}, "elevation_meters": 1.2}]}
        """#)

        #expect(answer.measurements.first?.kind == .elevation)
        #expect(answer.measurements.first?.meters == 1.2)
        #expect(answer.measurements.first?.label == nil, "A single object keeps plain tiles")
        #expect(MeasurementSpeaker.listSummary(for: answer, units: .metric) == "1.2 m off the floor")
    }

    @Test("Several shelves: each gets its off-the-floor height")
    func elevationSeveral() async throws {
        let answer = try await analyzeMulti(#"""
        {"answer": "a", "spoken_answer": "b", "distance_meters": 2.5,
         "objects": [
           {"label": "top shelf", "measured": "detection", "distance_meters": 2.5, "elevation_meters": 1.6},
           {"label": "bottom shelf", "measured": "detection", "distance_meters": 2.4, "elevation_meters": 0.4}
         ]}
        """#)

        #expect(answer.measurements.map(\.kind) == [.elevation, .elevation])
        #expect(MeasurementSpeaker.listSummary(for: answer, units: .metric) == "Top shelf 1.6 m off the floor · Bottom shelf 40 cm off the floor")
    }

    @Test("depth_scale is kept; one malformed object field doesn't drop the others")
    func depthScaleAndLenientObjects() async throws {
        let answer = try await analyzeMulti(#"""
        {"answer": "a", "spoken_answer": "b", "distance_meters": 3.0, "depth_scale": 0.92, "relation": "compare_distance",
         "objects": [
           {"label": "door", "measured": "detection", "distance_meters": 3.0, "bbox": "bad"},
           {"label": "chair", "measured": "detection", "distance_meters": 2.0, "bbox": [1, 2, 11, 22]}
         ]}
        """#)

        #expect(answer.depthScale == 0.92)
        #expect(answer.relation == "compare_distance")
        #expect(answer.measurements.map(\.label) == ["door", "chair"])
        #expect(answer.measuredRegions == [MeasuredRegion(box: CGRect(x: 1, y: 2, width: 10, height: 20), label: "chair")])
    }

    @Test("Older responses without pipeline FOV, bbox or measured still decode")
    func optionalFieldsMayBeMissing() async throws {
        StubServer.reset(.init(json: #"{"answer": "About 2 m.", "spoken_answer": "About two meters.", "bbox": "bad", "pipeline": {"fov_deg": "x"}}"#))
        let query = SpatialQuery(imageJPEG: Fixtures.photo(width: 64, height: 48), question: "how far",
                                 intent: .distance, units: .metric, imageWidth: 64, imageHeight: 48)

        let answer = try await Fixtures.client().analyze(query)

        #expect(answer.spokenText == "About two meters.")
        #expect(answer.measuredBox == nil)
        #expect(answer.fovSource == nil)
        // No multi-object fields on old servers.
        #expect(answer.measuredRegions.isEmpty)
        #expect(answer.relation == nil)
        #expect(answer.gapMeters == nil)
        #expect(answer.depthScale == nil)
    }

    @Test("fov_deg is sent as a plain number string when given")
    func sendsFOVField() async throws {
        StubServer.reset(.init(json: Fixtures.ladderJSON))
        _ = try await Fixtures.client().analyze(image: Fixtures.photo(width: 64, height: 48), prompt: "how far", fovDeg: 53.1)
        let body = String(decoding: StubServer.lastBody, as: UTF8.self)
        #expect(body.contains("name=\"fov_deg\"\r\n\r\n53.1\r\n"))
    }

    @Test("Health check decodes", arguments: [
        (#"[]"#, [String]()),
        (#"["owlv2"]"#, ["owlv2"]),
        ("false", [String]()),   // older boolean form is tolerated
    ])
    func health(detectorsJSON: String, expected: [String]) async throws {
        StubServer.reset(.init(json: #"{"status":"ok","depth_model":"depth-pro","device":"cuda","detectors_enabled":\#(detectorsJSON)}"#))
        let health = try await Fixtures.client().health()
        #expect(health.status == "ok")
        #expect(health.depthModel == "depth-pro")
        #expect(health.detectorsEnabled == expected)
        #expect(StubServer.lastRequest?.value(forHTTPHeaderField: "Authorization") == nil, "/health needs no auth")
    }

    @Test("Server errors map to friendly messages", arguments: [
        (400, "couldn't read that request"),
        (401, "rejected Nova's API key"),
        (413, "too large"),
        (415, "JPEG or PNG"),
        (422, "photo settings"),
        (503, "unavailable right now"),
        (500, "Server error (500)"),
    ])
    func errorMapping(status: Int, expected: String) async throws {
        StubServer.reset(.init(status: status, json: #"{"detail":"nope"}"#))
        do {
            _ = try await Fixtures.client().analyze(image: Data([0xFF, 0xD8]), prompt: "x")
            Issue.record("Expected an error for HTTP \(status)")
        } catch {
            let serverError = try #require(error as? NovaServerError)
            let message = try #require(serverError.errorDescription)
            #expect(message.contains(expected), "\(status): \(message)")
            #expect(!serverError.spokenText.isEmpty)
        }
    }

    @Test("Metric units ask the server for meters")
    func metricPrompt() async throws {
        StubServer.reset(.init(json: Fixtures.ladderJSON))
        let query = SpatialQuery(imageJPEG: Data([0xFF, 0xD8]), question: "how far is that",
                                 intent: .distance, units: .metric, imageWidth: nil, imageHeight: nil)
        _ = try await Fixtures.client().analyze(query)
        let body = String(decoding: StubServer.lastBody, as: UTF8.self)
        #expect(body.contains("how far is that (in meters)"))
    }

    @Test("A timed-out request is retried once")
    func retriesTimeout() async throws {
        StubServer.reset(.init(json: Fixtures.ladderJSON))
        StubServer.failFirstWithTimeout = true
        let response = try await Fixtures.client().analyze(image: Data([0xFF, 0xD8]), prompt: "x")
        #expect(response.distanceMeters == 3.66)
        #expect(StubServer.requestCount == 2)
    }

    @Test("Missing API key fails before any network call")
    func missingKey() async throws {
        StubServer.reset()
        let client = try NovaServerClient(baseURLString: Fixtures.baseURL, apiKey: Secrets.placeholder, session: StubServer.session)
        await #expect(throws: NovaServerError.self) {
            _ = try await client.analyze(image: Data(), prompt: "x")
        }
        #expect(StubServer.lastRequest == nil)
    }

    @Test("Server address accepts pasted /analyze and trailing slashes")
    func urlNormalization() throws {
        for input in ["https://a.example/analyze", "https://a.example/", " https://a.example ", "https://a.example/health"] {
            let client = try NovaServerClient(baseURLString: input, apiKey: "k")
            #expect(client.baseURL.absoluteString == "https://a.example", "\(input)")
        }
        #expect(throws: NovaServerError.self) { try NovaServerClient(baseURLString: "not a url", apiKey: "k") }
    }
}

}

// MARK: - Image preparation

@Suite("Image preparation")
struct ImagePreparerTests {
    @Test("Full-size photos are downscaled to a 1600 px long side")
    func downscales() async throws {
        let prepared = try await ImagePreparer.prepareForUpload(Fixtures.photo(), maxLongEdge: NovaServerClient.maxImageLongEdge)
        #expect(max(prepared.width, prepared.height) == 1600)
        #expect(prepared.width == 1600 && prepared.height == 1200)
        #expect(UIImage(data: prepared.data) != nil)
    }

    @Test("Small photos are not upscaled")
    func keepsSmall() async throws {
        let prepared = try await ImagePreparer.prepareForUpload(Fixtures.photo(width: 800, height: 600), maxLongEdge: 2048)
        #expect(prepared.width == 800 && prepared.height == 600)
    }
}

// MARK: - Full pipeline

extension StubbedServerTests {
@Suite("Nova end to end")
@MainActor
struct NovaPipelineTests {
    /// A model wired to the stub server and a fake "latest camera photo".
    private func makeModel() throws -> NovaModel {
        let model = NovaModel(glasses: GlassesManager())
        model.analyzerOverride = try Fixtures.client()
        model.latestPhotoProvider = { Fixtures.photo() }
        model.photoSource = .latestPhoto
        model.setTestPhoto(nil)
        return model
    }

    @Test("Latest photo → server → answer is shown and spoken")
    func latestPhotoToSpokenAnswer() async throws {
        StubServer.reset(.init(json: Fixtures.ladderJSON))
        let model = try makeModel()

        await model.ask("Nova, how far away is that ladder?")

        // Upload: the resized photo and the cleaned-up question reached the server.
        let body = String(decoding: StubServer.lastBody, as: UTF8.self)
        #expect(body.contains("how far away is that ladder"))
        #expect(body.contains(#"filename="photo.jpg""#))

        // Result on screen.
        let result = try #require(model.lastResult)
        #expect(model.errorMessage == nil)
        #expect(result.isPractice == false)
        #expect(result.answer.displayText == "The ladder is about 3.7 m (12 ft) away.")
        #expect(result.image.map { max($0.size.width, $0.size.height) } == 1600)
        #expect(model.history.count == 1)
        #expect(model.phase == .idle)

        // Spoken answer (through whatever audio route is active — the glasses when connected).
        #expect(result.spokenText == "The ladder is about twelve feet away.")
        #expect(model.speech.lastSpokenText == "The ladder is about twelve feet away.")
        model.speech.stop()
    }

    @Test("Glasses camera: a fresh live frame is sent instead of taking a photo")
    func liveFrameIsUsed() async throws {
        StubServer.reset(.init(json: Fixtures.ladderJSON))
        let model = try makeModel()
        model.photoSource = .glassesCamera
        defer { model.photoSource = .latestPhoto }
        let glassesFrame = try #require(UIImage(data: Fixtures.photo(width: 720, height: 1280)))
        let frame = try #require(await LiveFrameEncoder.jpeg(from: glassesFrame))
        model.liveFrameProvider = { frame }
        model.latestPhotoProvider = { Issue.record("photo flow should not run"); return Fixtures.photo() }

        await model.ask("how far away is that ladder")

        let result = try #require(model.lastResult)
        #expect(model.errorMessage == nil)
        #expect(StubServer.requestCount == 1)
        #expect(result.image.map { max($0.size.width, $0.size.height) } == 1280)
        #expect(result.elapsed != nil)
        model.speech.stop()
    }

    @Test("Glasses photos never send fov_deg, even when EXIF says 13 mm")
    func glassesPhotoOmitsFieldOfView() async throws {
        StubServer.reset(.init(json: Fixtures.ladderJSON))
        let model = try makeModel()
        model.latestPhotoProvider = { Fixtures.photoWithLens(focal35mm: 13) }

        await model.ask("how far away is that ladder")

        let body = String(decoding: StubServer.lastBody, as: UTF8.self)
        #expect(StubServer.requestCount == 1)
        #expect(!body.contains("fov_deg"), "Server must apply its calibrated 72°")
        #expect(model.lastResult?.answer.fovSource == "default")
        model.speech.stop()
    }

    @Test("Latest library photo from an iPhone sends fov_deg from its EXIF")
    func iPhoneLibraryPhotoSendsFieldOfView() async throws {
        StubServer.reset(.init(json: Fixtures.ladderJSON))
        let model = try makeModel()
        model.latestPhotoProvider = {
            Fixtures.photoWithLens(focal35mm: 26, make: "Apple", model: "iPhone 17 Pro")
        }

        await model.ask("how far away is that ladder")

        let body = String(decoding: StubServer.lastBody, as: UTF8.self)
        #expect(body.contains("name=\"fov_deg\"\r\n\r\n53.1\r\n"), "26 mm, portrait 4:3 → 53.1°")
        model.speech.stop()
    }

    @Test("Glasses library photos don't send fov_deg; iPhone camera photos do")
    func phoneCameraSendsFieldOfView() async throws {
        StubServer.reset(.init(json: Fixtures.ladderJSON))
        let model = try makeModel()
        defer { model.setTestPhoto(nil) }

        model.setTestPhoto(Fixtures.photoWithLens(focal35mm: 13))
        await model.ask("how far away is that ladder")
        #expect(!String(decoding: StubServer.lastBody, as: UTF8.self).contains("fov_deg"))

        // Portrait iPhone photo from a lens that's 69.4° across its long side.
        model.setTestPhoto(Fixtures.photo(width: 3024, height: 4032), lensFOVDegrees: 69.4)
        await model.ask("how far away is that ladder")
        let body = String(decoding: StubServer.lastBody, as: UTF8.self)
        let expected = try #require(CameraFOV.horizontalDegrees(longSideDegrees: 69.4, width: 1200, height: 1600))
        #expect(body.contains("name=\"fov_deg\"\r\n\r\n\(expected)\r\n"))
        model.speech.stop()
    }

    @Test("Glasses camera: no fresh frame falls back to the photo flow")
    func noLiveFrameFallsBack() async throws {
        StubServer.reset(.init(json: Fixtures.ladderJSON))
        let model = try makeModel()
        model.photoSource = .glassesCamera
        defer { model.photoSource = .latestPhoto }
        model.liveFrameProvider = { nil }

        await model.ask("how far away is that ladder")

        // The photo flow ran: with no glasses in tests it reports "not connected"
        // and never reaches the server.
        #expect(StubServer.requestCount == 0)
        #expect(model.errorMessage == GlassesError.notRegistered.errorDescription)
        model.speech.stop()
    }

    @Test("Live frames are shrunk to 1280 px on the long side")
    func liveFrameEncoderResizes() async throws {
        let big = try #require(UIImage(data: Fixtures.photo()))
        let data = try #require(await LiveFrameEncoder.jpeg(from: big))
        let encoded = try #require(UIImage(data: data))
        #expect(max(encoded.size.width, encoded.size.height) == 1280)
    }

    @Test("Slow (cold-start) server shows “Waking up the server…”")
    func wakingServerNotice() async throws {
        StubServer.reset(.init(json: Fixtures.ladderJSON, delay: .seconds(2)))
        let model = try makeModel()
        model.wakeNoticeDelay = .milliseconds(500)

        let ask = Task { await model.ask("how tall is that door") }
        try await Task.sleep(for: .seconds(1))
        #expect(model.phase == .wakingServer)
        #expect(model.phase.label == "Waking up the server…")
        #expect(model.speech.lastSpokenText == "One moment...")

        await ask.value
        #expect(model.phase == .idle)
        #expect(model.lastResult != nil)
        model.speech.stop()
    }

    @Test("Server errors are shown and spoken")
    func serverErrorIsSpoken() async throws {
        StubServer.reset(.init(status: 503, json: #"{"detail":"model loading"}"#))
        let model = try makeModel()

        await model.ask("how far is that tree")

        #expect(model.lastResult == nil)
        #expect(model.errorMessage?.contains("unavailable") == true)
        #expect(model.speech.lastSpokenText == "Sorry, I couldn't measure that.")
        model.speech.stop()
    }

    @Test("No recent photo tells the user to take one")
    func noRecentPhoto() async throws {
        StubServer.reset(.init(json: Fixtures.ladderJSON))
        let model = try makeModel()
        model.latestPhotoProvider = { throw PhotoLibrarySource.SourceError.noRecentPhoto }

        await model.ask("how far is that")

        #expect(StubServer.lastRequest == nil, "Nothing is uploaded without a photo")
        #expect(model.speech.lastSpokenText == PhotoLibrarySource.SourceError.noRecentPhoto.spokenText)
        model.speech.stop()
    }
}
}


// MARK: - Field of view

struct CameraFOVTests {
    @Test("Library photos: only iPhone EXIF gives a FOV, by orientation")
    func libraryPhotos() {
        let iPhone = Fixtures.photoWithLens(focal35mm: 26, make: "Apple", model: "iPhone 17 Pro")
        #expect(CameraFOV.libraryPhotoDegrees(imageData: iPhone, width: 1600, height: 1200) == 67.3)
        #expect(CameraFOV.libraryPhotoDegrees(imageData: iPhone, width: 1200, height: 1600) == 53.1)
        #expect(CameraFOV.libraryPhotoDegrees(imageData: Fixtures.photoWithLens(), width: 1200, height: 1600) == nil)
        let rayBan = Fixtures.photoWithLens(make: "Ray-Ban", model: "Stories")
        #expect(CameraFOV.libraryPhotoDegrees(imageData: rayBan, width: 1200, height: 1600) == nil)
        let unknown = Fixtures.photoWithLens(focal35mm: 26, make: nil, model: nil)
        #expect(CameraFOV.libraryPhotoDegrees(imageData: unknown, width: 1600, height: 1200) == nil)
        #expect(CameraFOV.libraryPhotoDegrees(imageData: Fixtures.photo(), width: 1600, height: 1200) == nil)
    }

    @Test("Lens FOV (long side) → horizontal FOV of the upright photo")
    func orientation() throws {
        #expect(CameraFOV.horizontalDegrees(longSideDegrees: 69.4, width: 1600, height: 1200) == 69.4)
        let portrait = try #require(CameraFOV.horizontalDegrees(longSideDegrees: 69.4, width: 1200, height: 1600))
        #expect(portrait == 54.9)
        #expect(CameraFOV.horizontalDegrees(longSideDegrees: 0, width: 1600, height: 1200) == nil)
    }

    @Test("Crops and digital zoom narrow the FOV; no crop leaves it alone")
    func cropping() {
        #expect(CameraFOV.cropped(72, keptFraction: 1) == 72)
        // 2× zoom halves the half-angle tangent.
        let zoomed = CameraFOV.cropped(90, keptFraction: 0.5)
        #expect(abs(zoomed - 53.13) < 0.01)
    }
}
