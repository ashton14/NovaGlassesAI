import SwiftUI

/// Shared wording and colors for the glasses connection, so the toolbar pill
/// and the Glasses sheet always agree.
struct GlassesStatus {
    let glasses: GlassesManager

    var title: String {
        switch glasses.connection {
        case .connected: "Connected"
        case .connecting: glasses.isRegistering ? "Approving in Meta AI…" : "Connecting…"
        case .notConnected: glasses.isRegistered ? "Not connected" : "Not set up"
        }
    }

    var shortTitle: String {
        switch glasses.connection {
        case .connected: "Connected"
        case .connecting: "Connecting"
        case .notConnected: "Connect"
        }
    }

    var color: Color {
        switch glasses.connection {
        case .connected: .green
        case .connecting: .orange
        case .notConnected: .secondary
        }
    }
}

/// Wording and colors for the glasses' Wi-Fi link (the live camera's connection).
struct WiFiStatus {
    let glasses: GlassesManager

    var title: String {
        switch glasses.wiFiLink {
        case .connected: "Wi-Fi connected"
        case .joining: "Joining glasses Wi-Fi…"
        case .pairing: "Waiting for Wi-Fi pairing"
        case .off: "Wi-Fi off"
        }
    }

    var shortTitle: String {
        switch glasses.wiFiLink {
        case .connected: "Wi-Fi"
        case .joining: "Joining"
        case .pairing: "Pair"
        case .off: "Wi-Fi off"
        }
    }

    var color: Color {
        switch glasses.wiFiLink {
        case .connected: .green
        case .joining, .pairing: .orange
        case .off: .secondary
        }
    }
}

/// Glasses connection: status, connect/disconnect, and troubleshooting.
struct GlassesSheet: View {
    let model: NovaModel
    @Environment(\.dismiss) private var dismiss

    private var glasses: GlassesManager { model.glasses }
    private var status: GlassesStatus { GlassesStatus(glasses: glasses) }

    private var detail: String {
        switch glasses.connection {
        case .connected:
            "Nova speaks answers through your glasses and hears you through their mic."
        case .connecting:
            "Keep your glasses on and nearby."
        case .notConnected:
            glasses.isRegistered
                ? "Tap Connect while wearing your glasses."
                : "Tap Connect to approve Nova in the Meta AI app."
        }
    }

    var body: some View {
        NavigationStack {
            List {
                Section {
                    HStack(spacing: 14) {
                        Image(systemName: "eyeglasses")
                            .font(.title)
                            .foregroundStyle(status.color)
                            .symbolEffect(.pulse, isActive: glasses.connection == .connecting)
                            .frame(width: 40)
                            .accessibilityHidden(true)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(status.title)
                                .font(.headline)
                                .contentTransition(.opacity)
                            Text(detail)
                                .font(.subheadline)
                                .foregroundStyle(.secondary)
                        }
                    }
                    .padding(.vertical, 4)
                    .accessibilityElement(children: .combine)

                    if glasses.hasSession {
                        Button("Disconnect", role: .destructive) {
                            glasses.disconnect()
                        }
                    } else {
                        Button {
                            Task { await glasses.connect() }
                        } label: {
                            Label("Connect", systemImage: "link")
                        }
                        .disabled(glasses.isRegistering)
                    }

                    if glasses.isRegistered {
                        LabeledContent("“Hey Meta, start Nova”", value: glasses.isVoiceTriggerReady ? "Ready" : "Not ready")
                        // Re-registering picks up Developer Center changes, e.g. Voice Invocation.
                        Button("Remove from Meta AI", role: .destructive) {
                            Task { await glasses.unregister() }
                        }
                    }
                }

                Section {
                    LabeledContent("Photo source", value: model.photoSource.label)
                    if model.photoSource == .glassesCamera {
                        LabeledContent("Glasses camera", value: glasses.isCameraReady ? "Ready" : "Not available")
                    }
                } header: {
                    Text("Photos")
                } footer: {
                    Text(model.photoSource == .latestPhoto
                         ? "Nova uses the newest photo on your phone from the last 2 minutes. Change this in Settings."
                         : "Taking photos directly from the glasses requires a paid Apple developer account.")
                }

                if glasses.connection != .connected, let diagnostics = glasses.deviceDiagnostics {
                    Section {
                        Text(diagnostics)
                            .font(.footnote.monospaced())
                            .foregroundStyle(.secondary)
                        Button("Refresh") { glasses.refreshDeviceDiagnostics() }
                        if diagnostics.contains("software update") {
                            Button("Update Glasses") {
                                Task { await glasses.openFirmwareUpdate() }
                            }
                        }
                    } header: {
                        Text("Troubleshooting")
                    } footer: {
                        Text("Glasses must be on, worn, and connected in the Meta AI app with Developer Mode turned on.")
                    }
                }
            }
            .navigationTitle("Glasses")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
            .animation(.smooth, value: glasses.connection)
        }
        .presentationDetents([.medium, .large])
    }
}
