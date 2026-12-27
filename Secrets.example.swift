// Template for Nova/Secrets.swift (which is git-ignored).
// Copy this file to Nova/Secrets.swift and paste your real API key.
// It lives outside the Nova/ folder so it isn't compiled into the app.

nonisolated enum Secrets {
    /// Sent as `Authorization: Bearer <key>` to the Nova depth server.
    static let novaAPIKey = "PASTE_YOUR_API_KEY_HERE"

    /// Value used to detect a key that hasn't been filled in yet.
    static let placeholder = "PASTE_YOUR_API_KEY_HERE"
}
