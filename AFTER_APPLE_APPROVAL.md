# After the Apple Developer Program is approved

1. Xcode → target **Nova** → Signing & Capabilities → Team: pick the new paid team.
2. Same tab → **+ Capability → Hotspot Configuration**
   (or set build setting `CODE_SIGN_ENTITLEMENTS` to `Nova/Nova-Paid.entitlements`, which already has it).
3. Meta Wearables Developer Center → your app → update the **Team ID** to the new team's ID.
4. Run on the iPhone, tap Connect, accept camera permission in Meta AI.
5. In Nova → Settings → Photo Source → **Glasses Camera**.

That's it — the live camera starts on connect / when you say "Nova", answers use the
current view, and each answer shows its time (timer icon). Console logs
`Nova timing: …` for each question.
