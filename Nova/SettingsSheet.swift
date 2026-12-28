import SwiftUI

/// Units and model endpoint settings.
struct SettingsSheet: View {
    @Bindable var model: NovaModel
    @Environment(\.dismiss) private var dismiss
    @State private var isCheckingServer = false
    @State private var serverStatus: String?

    var body: some View {
        NavigationStack {
            Form {
                Section("Measurements") {
                    Picker("Units", selection: $model.units) {
                        ForEach(MeasurementUnits.allCases) { unit in
                            Text(unit.label).tag(unit)
                        }
                    }
                    .pickerStyle(.segmented)
                    .listRowBackground(Color.clear)
                    .listRowInsets(EdgeInsets())
                }

                Section {
                    LabeledContent("Nova's voice", value: SpeechService.preferredVoiceDescription)
                } header: {
                    Text("Voice")
                } footer: {
                    Text(SpeechService.hasNaturalVoiceInstalled
                         ? "Nova uses the most natural voice installed on this iPhone."
                         : "For a more natural voice, go to Settings › Accessibility › Spoken Content › Voices, choose your language and download a Premium or Enhanced voice. Nova uses it automatically.")
                }

                Section {
                    Picker("Photo", selection: $model.photoSource) {
                        ForEach(PhotoSource.allCases) { source in
                            Text(source.label).tag(source)
                        }
                    }
                } header: {
                    Text("Photo Source")
                } footer: {
                    Text(model.photoSource == .latestPhoto
                         ? "Say “Hey Meta, take a photo”, then ask Nova. Nova uses the newest photo from the last 2 minutes. In the Meta AI app, turn on automatic import to your camera roll."
                         : "Takes the photo directly from the glasses. Requires a paid Apple developer account.")
                }

                Section {
                    Toggle("Practice Model", isOn: $model.useMockServer)
                    if !model.useMockServer {
                        TextField("Server address", text: $model.serverURL)
                            .keyboardType(.URL)
                            .textContentType(.URL)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                            .font(.footnote.monospaced())
                        Button {
                            Task { await checkServer() }
                        } label: {
                            HStack {
                                Label("Check Server", systemImage: "antenna.radiowaves.left.and.right")
                                Spacer()
                                if isCheckingServer {
                                    ProgressView()
                                } else if let serverStatus {
                                    Text(serverStatus)
                                        .font(.footnote)
                                        .foregroundStyle(.secondary)
                                        .multilineTextAlignment(.trailing)
                                }
                            }
                        }
                        .disabled(isCheckingServer)
                    }
                } header: {
                    Text("Depth Model")
                } footer: {
                    Text(model.useMockServer
                         ? "Returns made-up measurements so you can test Nova end to end. Turn off to use the Nova depth server."
                         : "The first request after the server has been idle can take up to a minute while it starts.")
                }
            }
            .navigationTitle("Settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
        .presentationDetents([.medium, .large])
    }

    /// Pings `GET /health` (no auth) — wakes the server if it's asleep.
    private func checkServer() async {
        isCheckingServer = true
        defer { isCheckingServer = false }
        do {
            let client = try NovaServerClient(baseURLString: model.serverURL)
            let health = try await client.health()
            let keyNote = Secrets.novaAPIKey == Secrets.placeholder ? " · API key missing" : ""
            serverStatus = "\(health.status.capitalized) · \(health.depthModel ?? "model")\(keyNote)"
        } catch {
            serverStatus = error.localizedDescription
        }
    }
}
