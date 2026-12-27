import MWDATCore
import SwiftUI

@main
struct NovaApp: App {
    @State private var model: NovaModel

    init() {
        // Must run before anything touches `Wearables.shared`.
        do {
            try Wearables.configure()
        } catch {
            assertionFailure("Failed to configure Wearables SDK: \(error)")
        }
        _model = State(initialValue: NovaModel(glasses: GlassesManager()))
    }

    var body: some Scene {
        WindowGroup {
            ContentView(model: model)
                .onOpenURL { url in
                    // Only forward Meta AI callbacks (registration / permission results).
                    guard
                        let components = URLComponents(url: url, resolvingAgainstBaseURL: false),
                        components.queryItems?.contains(where: { $0.name == "metaWearablesAction" }) == true
                    else { return }

                    Task {
                        do {
                            _ = try await Wearables.shared.handleUrl(url)
                        } catch {
                            model.glasses.report(error)
                        }
                    }
                }
        }
    }
}
