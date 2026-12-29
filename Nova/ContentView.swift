import MWDATCore
import PhotosUI
import SwiftUI

/// Nova's main screen: latest answer, recent questions, and an ask bar.
/// Glasses connection and settings live in sheets to keep this screen focused.
struct ContentView: View {
    @Bindable var model: NovaModel

    @State private var showingGlasses = false
    @State private var showingSettings = false
    @State private var pickedPhoto: PhotosPickerItem?
    @State private var showingCamera = false
    @FocusState private var questionFocused: Bool
    @Environment(\.scenePhase) private var scenePhase

    private var glasses: GlassesManager { model.glasses }
    private var dictation: DictationService { model.dictation }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 20) {
                    WakeWordCard(model: model)

                    if let result = model.lastResult {
                        ResultCard(result: result, units: model.units, speech: model.speech)
                    } else {
                        EmptyStateView()
                    }

                    if model.history.count > 1 {
                        RecentList(results: Array(model.history.dropFirst()), units: model.units)
                    }
                }
                .padding(.horizontal)
                .padding(.top, 8)
                .padding(.bottom, 24)
                .animation(.smooth, value: model.lastResult?.id)
                .animation(.smooth, value: model.history.count)
            }
            .sensoryFeedback(.success, trigger: model.lastResult?.id)
            .sensoryFeedback(.impact(weight: .light), trigger: model.wakeWord.state == .hearing)
            .task(id: currentError) {
                // Errors fade away on their own after a few seconds.
                guard currentError != nil else { return }
                try? await Task.sleep(for: .seconds(6))
                withAnimation(.smooth) {
                    model.errorMessage = nil
                    glasses.lastError = nil
                }
            }
            .scrollDismissesKeyboard(.interactively)
            .navigationTitle("Nova")
            .toolbar {
                // One item holding both pills, so iOS can't tuck the Wi-Fi pill
                // into the toolbar's overflow menu.
                ToolbarItem(placement: .topBarLeading) {
                    Button { showingGlasses = true } label: {
                        HStack(spacing: 12) {
                            StatusPill(status: GlassesStatus(glasses: glasses))
                            StatusPill(status: WiFiStatus(glasses: glasses))
                        }
                        .fixedSize()
                    }
                    .accessibilityLabel("Glasses: \(GlassesStatus(glasses: glasses).title). \(WiFiStatus(glasses: glasses).title)")
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Button { showingSettings = true } label: {
                        Image(systemName: "gearshape")
                    }
                    .accessibilityLabel("Settings")
                }
            }
            .safeAreaInset(edge: .top) { errorBanner }
            .safeAreaInset(edge: .bottom) { askBar }
            .sheet(isPresented: $showingGlasses) {
                GlassesSheet(model: model)
            }
            .sheet(isPresented: $showingSettings) {
                SettingsSheet(model: model)
            }
            .onChange(of: scenePhase, initial: true) { _, phase in
                if phase == .active { Task { await model.autoStart() } }
            }
            .alert(
                "Pair Nova with your glasses",
                isPresented: Binding(
                    get: { glasses.pendingWiFiAwarePairing != nil },
                    set: { if !$0 && glasses.pendingWiFiAwarePairing != nil { glasses.declineWiFiAwarePairing() } }
                ),
                presenting: glasses.pendingWiFiAwarePairing
            ) { _ in
                Button("Pair") { glasses.confirmWiFiAwarePairing() }
                Button("Not Now", role: .cancel) { glasses.declineWiFiAwarePairing() }
            } message: { pairing in
                Text("Pairing code: \(pairing.pairingCode)\n\nPair once and Nova will connect to your glasses' camera without asking to join their Wi-Fi each time.")
            }
            .onChange(of: glasses.connection) { _, connection in
                if connection == .connected { model.warmUpServer() }
            }
            .fullScreenCover(isPresented: $showingCamera) {
                CameraCaptureView { photo in
                    showingCamera = false
                    if let photo {
                        pickedPhoto = nil
                        model.setTestPhoto(photo.jpeg, lensFOVDegrees: photo.longSideFOVDegrees)
                    }
                }
                .ignoresSafeArea()
            }
            .onChange(of: pickedPhoto) { _, item in
                Task { await loadPickedPhoto(item) }
            }
            .onChange(of: dictation.transcript) { _, newValue in
                // Live-fill the field only for the in-app mic, not the hands-free flow.
                if dictation.isListening, model.phase == .idle, !newValue.isEmpty {
                    model.question = QueryText.clean(newValue)
                }
            }
        }
    }

    // MARK: Ask bar

    private var isMicActive: Bool { dictation.isListening && model.phase == .idle }

    private var phaseIcon: String {
        switch model.phase {
        case .listening: "waveform"
        case .findingPhoto: "photo.on.rectangle"
        case .capturing: "camera"
        case .wakingServer: "server.rack"
        case .measuring, .idle: "ruler"
        }
    }

    private var askBar: some View {
        VStack(spacing: 10) {
            if model.phase != .idle {
                Label(model.phase.label, systemImage: phaseIcon)
                    .symbolEffect(.variableColor.iterative, isActive: true)
                    .font(.subheadline.weight(.semibold))
                    .padding(.horizontal, 14)
                    .padding(.vertical, 8)
                    .glassEffect()
                    .transition(.move(edge: .bottom).combined(with: .opacity))
            }

            if let photo = model.testPhoto {
                TestPhotoChip(image: photo) {
                    pickedPhoto = nil
                    model.setTestPhoto(nil)
                }
            }

            GlassEffectContainer(spacing: 10) {
                HStack(spacing: 10) {
                    if CameraCaptureView.isAvailable {
                        Button {
                            showingCamera = true
                        } label: {
                            Image(systemName: "camera")
                                .frame(width: 44, height: 44)
                        }
                        .buttonStyle(.plain)
                        .glassEffect(.regular.interactive(), in: .circle)
                        .disabled(model.phase != .idle)
                        .accessibilityLabel("Take a photo")
                    }

                    let pickerIcon = model.usesTestPhoto ? "photo.fill" : "photo"
                    PhotosPicker(selection: $pickedPhoto, matching: .images) {
                        Image(systemName: pickerIcon)
                            .frame(width: 44, height: 44)
                    }
                    .glassEffect(.regular.interactive(), in: .circle)
                    .accessibilityLabel("Choose a photo")

                    HStack(spacing: 4) {
                        TextField("Ask Nova…", text: $model.question, axis: .vertical)
                            .lineLimit(1...3)
                            .focused($questionFocused)
                            .submitLabel(.go)
                            .onSubmit(measure)

                        Button {
                            Task { await model.toggleDictation() }
                        } label: {
                            Image(systemName: isMicActive ? "stop.circle.fill" : "mic")
                                .foregroundStyle(isMicActive ? .red : .secondary)
                                .contentTransition(.symbolEffect(.replace))
                                .frame(width: 32, height: 32)
                        }
                        .buttonStyle(.plain)
                        .disabled(model.phase != .idle || model.isWakeWordOn)
                        .accessibilityLabel(isMicActive ? "Stop listening" : "Speak question")
                    }
                    .padding(.leading, 16)
                    .padding(.trailing, 6)
                    .frame(minHeight: 44)
                    .glassEffect(.regular, in: .rect(cornerRadius: 22))

                    Button(action: measure) {
                        Image(systemName: "ruler.fill")
                            .font(.headline)
                            .frame(width: 44, height: 44)
                    }
                    .buttonStyle(.glassProminent)
                    .buttonBorderShape(.circle)
                    .disabled(!model.canMeasure)
                    .accessibilityLabel("Measure")
                }
            }

            if !model.canMeasure, model.phase == .idle {
                Text("The glasses camera isn't available. Take or choose a photo, or change Photo Source in Settings.")
                    .multilineTextAlignment(.center)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal)
        .padding(.bottom, 8)
        .animation(.smooth, value: model.phase)
        .animation(.smooth, value: model.usesTestPhoto)
    }

    private func measure() {
        questionFocused = false
        let question = model.question.isEmpty ? NovaModel.exampleQuestion : model.question
        Task { await model.ask(question) }
    }

    private func loadPickedPhoto(_ item: PhotosPickerItem?) async {
        guard let item else { return }
        do {
            model.setTestPhoto(try await item.loadTransferable(type: Data.self))
        } catch {
            model.errorMessage = "Couldn't load that photo: \(error.localizedDescription)"
        }
    }

    // MARK: Error banner

    private var currentError: String? {
        model.errorMessage ?? glasses.lastError
    }

    @ViewBuilder
    private var errorBanner: some View {
        if let message = currentError {
            HStack(alignment: .top, spacing: 12) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .accessibilityHidden(true)
                Text(message)
                    .font(.subheadline.weight(.medium))
                    .frame(maxWidth: .infinity, alignment: .leading)
                Button {
                    model.errorMessage = nil
                    glasses.lastError = nil
                } label: {
                    Image(systemName: "xmark")
                        .font(.subheadline.weight(.bold))
                }
                .accessibilityLabel("Dismiss error")
            }
            .foregroundStyle(.white)
            .padding(14)
            .background(.red.gradient, in: .rect(cornerRadius: 16))
            .padding(.horizontal)
            .transition(.move(edge: .top).combined(with: .opacity))
        }
    }
}

// MARK: - Components

/// Compact glasses status shown in the toolbar.
private struct StatusPill: View {
    let title: String
    let color: Color
    var systemImage: String?

    init(status: GlassesStatus) {
        self.init(title: status.shortTitle, color: status.color)
    }

    init(status: WiFiStatus) {
        self.init(title: status.shortTitle, color: status.color, systemImage: "wifi")
    }

    init(title: String, color: Color, systemImage: String? = nil) {
        self.title = title
        self.color = color
        self.systemImage = systemImage
    }

    var body: some View {
        HStack(spacing: 6) {
            if let systemImage {
                Image(systemName: systemImage)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(color)
            } else {
                Circle()
                    .fill(color)
                    .frame(width: 8, height: 8)
            }
            Text(title)
                .font(.subheadline.weight(.medium))
                .contentTransition(.opacity)
        }
        .animation(.smooth, value: title)
    }
}

/// The on/off switch for the "Nova" wake word, with live status.
private struct WakeWordCard: View {
    let model: NovaModel

    private var listener: WakeWordListener { model.wakeWord }

    private var subtitle: String {
        switch listener.state {
        case .off: "Off. Turn on to ask hands-free."
        case .waiting:
            model.photoSource == .latestPhoto && !model.usesTestPhoto
                ? "Take a photo, then say “Nova, how far is that?”"
                : "Say “Nova, how far away is that ladder?”"
        case .hearing: listener.heardText.isEmpty ? "Listening…" : "“\(listener.heardText)”"
        case .paused: "Answering…"
        }
    }

    var body: some View {
        HStack(spacing: 14) {
            Image(systemName: listener.isOn ? "waveform" : "mic.slash")
                .font(.title2)
                .foregroundStyle(listener.isOn ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
                .symbolEffect(.variableColor.iterative, isActive: listener.state == .hearing)
                .frame(width: 32)
                .accessibilityHidden(true)

            VStack(alignment: .leading, spacing: 2) {
                Text("Listen for “Nova”")
                    .font(.headline)
                Text(subtitle)
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
                    .contentTransition(.opacity)
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            Toggle("Listen for Nova", isOn: Binding(
                get: { listener.isOn },
                set: { isOn in Task { await model.setWakeWord(isOn) } }
            ))
            .labelsHidden()
        }
        .padding(16)
        .glassEffect(.regular, in: .rect(cornerRadius: 20))
        .animation(.smooth, value: listener.state)
    }
}

/// Shown before the first answer: how to talk to Nova.
private struct EmptyStateView: View {
    private let examples = [
        ("arrow.left.and.right", "How far away is that ladder?"),
        ("arrow.up.and.down", "How tall is that door?"),
        ("cube", "What are the dimensions of this box?"),
    ]

    var body: some View {
        VStack(spacing: 24) {
            VStack(spacing: 12) {
                Image(systemName: "eyeglasses")
                    .font(.system(size: 44, weight: .light))
                    .foregroundStyle(.tint)
                    .accessibilityHidden(true)
                Text("“Nova, how far is that?”")
                    .font(.title2.bold())
                    .multilineTextAlignment(.center)
                Text("Turn on Listen for Nova, then say “Nova” and ask about anything you can see.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
            }
            .padding(.top, 32)

            VStack(alignment: .leading, spacing: 14) {
                ForEach(examples, id: \.1) { icon, text in
                    Label {
                        Text(text)
                    } icon: {
                        Image(systemName: icon)
                            .foregroundStyle(.tint)
                            .frame(width: 24)
                    }
                    .font(.callout)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(20)
            .background(.background.secondary, in: .rect(cornerRadius: 20))
        }
    }
}

/// The latest answer, with the measurement front and center.
private struct ResultCard: View {
    let result: NovaResult
    let units: MeasurementUnits
    let speech: SpeechService
    @State private var showsPhoto = false

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                Label(result.intent.displayName, systemImage: result.intent.systemImage)
                    .font(.footnote.weight(.semibold))
                    .foregroundStyle(.tint)
                if result.isPractice {
                    Text("Practice")
                        .font(.caption2.weight(.bold))
                        .textCase(.uppercase)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(.orange.opacity(0.18), in: .capsule)
                        .foregroundStyle(.orange)
                        .accessibilityLabel("Practice model, made-up numbers")
                }
                Spacer()
                if let elapsed = result.elapsed {
                    Label(elapsed.formatted(.units(allowed: [.seconds], fractionalPart: .show(length: 1))), systemImage: "timer")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                        .accessibilityLabel("Answered in \(elapsed.formatted(.units(allowed: [.seconds], fractionalPart: .show(length: 1))))")
                }
                Text(result.date, style: .time)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }

            if !result.answer.measurements.isEmpty {
                MeasurementTiles(measurements: result.answer.measurements, units: units)
            }
            VStack(alignment: .leading, spacing: 6) {
                Text(result.answer.displayText ?? result.spokenText)
                    .font(.body)
                if result.answer.depthScale != nil {
                    // The confidence note below has the details (which object, by how much).
                    Label("Scale corrected using a standard-size object", systemImage: "ruler")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
                if let note = result.answer.confidenceNote, !note.isEmpty {
                    Label(note, systemImage: "info.circle")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
                Text("“\(result.question)”")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
            .textSelection(.enabled)

            if let image = result.image {
                Image(uiImage: image)
                    .resizable()
                    // Fit, not fill, so the outlined measured region is never cropped off.
                    .scaledToFit()
                    .clipShape(.rect(cornerRadius: 14))
                    .frame(maxWidth: .infinity, maxHeight: 260)
                    .overlay(alignment: .bottomTrailing) {
                        Image(systemName: "arrow.up.left.and.arrow.down.right")
                            .font(.caption.weight(.semibold))
                            .padding(8)
                            .background(.ultraThinMaterial, in: .circle)
                            .padding(8)
                    }
                    .contentShape(.rect)
                    .onTapGesture { showsPhoto = true }
                    .accessibilityLabel("Photo Nova measured")
                    .accessibilityHint("Opens the photo full screen so you can zoom in")
                    .accessibilityAddTraits(.isButton)
                    .fullScreenCover(isPresented: $showsPhoto) {
                        PhotoViewer(image: image)
                    }
            }

            Button {
                speech.isSpeaking ? speech.stop() : speech.speak(result.spokenText)
            } label: {
                Label(speech.isSpeaking ? "Stop" : "Replay",
                      systemImage: speech.isSpeaking ? "stop.fill" : "speaker.wave.2.fill")
                    .contentTransition(.symbolEffect(.replace))
            }
            .buttonStyle(.glass)
        }
        .padding(20)
        .background(.background.secondary, in: .rect(cornerRadius: 24))
    }
}

/// One labeled tile per measurement ("DISTANCE 12 ft", "HEIGHT 5′ 3″"), so it's
/// always clear which number is which. A single measurement gets a large tile.
private struct MeasurementTiles: View {
    let measurements: [SpatialMeasurement]
    let units: MeasurementUnits

    /// Named objects or 4+ tiles: a two-column grid so long labels stay readable.
    private var usesGrid: Bool {
        measurements.count > 3 || (measurements.count > 1 && measurements.contains { $0.label != nil })
    }

    var body: some View {
        if usesGrid {
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10)], spacing: 10) {
                tiles
            }
        } else {
            HStack(spacing: 10) {
                tiles
            }
        }
    }

    private var tiles: some View {
        ForEach(Array(measurements.enumerated()), id: \.offset) { _, measurement in
            tile(for: measurement)
        }
    }

    private func tile(for measurement: SpatialMeasurement) -> some View {
        let value = MeasurementSpeaker.shortLength(measurement.meters, units: units)
        let isSingle = measurements.count == 1
        let title = measurement.label.map { $0.prefix(1).uppercased() + $0.dropFirst() } ?? measurement.kind.displayName
        // A named tile says what it measured too ("Chair, Width: …") for VoiceOver.
        let spokenTitle = measurement.label == nil ? title : "\(title), \(measurement.kind.displayName)"

        return VStack(alignment: .leading, spacing: 4) {
            Label(title, systemImage: measurement.kind.systemImage)
                .font(.caption.weight(.semibold))
                .textCase(.uppercase)
                .foregroundStyle(.tint)
                .lineLimit(measurement.label == nil ? 1 : 2)
                .minimumScaleFactor(0.7)
                .fixedSize(horizontal: false, vertical: true)
            // Numbers line up across a row even when one label wraps.
            Spacer(minLength: 0)
            Text(value)
                .font(.system(size: isSingle ? 56 : 30, weight: .bold, design: .rounded))
                .monospacedDigit()
                .minimumScaleFactor(0.4)
                .lineLimit(1)
                .contentTransition(.numericText())
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .padding(12)
        .background(.tint.opacity(0.1), in: .rect(cornerRadius: 14))
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(spokenTitle): \(MeasurementSpeaker.spokenLength(measurement.meters, units: units))")
    }
}

private struct RecentList: View {
    let results: [NovaResult]
    let units: MeasurementUnits

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Recent")
                .font(.headline)
                .padding(.leading, 4)

            VStack(spacing: 0) {
                ForEach(results) { item in
                    HStack(spacing: 12) {
                        Image(systemName: item.intent.systemImage)
                            .foregroundStyle(.secondary)
                            .frame(width: 24)
                            .accessibilityHidden(true)
                        Text(item.question)
                            .font(.subheadline)
                            .lineLimit(1)
                        Spacer()
                        if let summary = MeasurementSpeaker.listSummary(for: item.answer, units: units) {
                            Text(summary)
                                .font(.subheadline.weight(.semibold).monospacedDigit())
                        }
                    }
                    .padding(.vertical, 12)
                    .padding(.horizontal, 16)
                    .accessibilityElement(children: .combine)

                    if item.id != results.last?.id {
                        Divider().padding(.leading, 52)
                    }
                }
            }
            .background(.background.secondary, in: .rect(cornerRadius: 20))
        }
    }
}

private struct TestPhotoChip: View {
    let image: UIImage
    let onRemove: () -> Void

    var body: some View {
        HStack(spacing: 10) {
            Image(uiImage: image)
                .resizable()
                .scaledToFill()
                .frame(width: 32, height: 32)
                .clipShape(.rect(cornerRadius: 8))
                .accessibilityHidden(true)
            Text("Using this photo")
                .font(.subheadline.weight(.medium))
            Button(action: onRemove) {
                Image(systemName: "xmark.circle.fill")
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Remove photo")
        }
        .padding(.leading, 6)
        .padding(.trailing, 12)
        .padding(.vertical, 6)
        .glassEffect()
        .transition(.scale.combined(with: .opacity))
    }
}
