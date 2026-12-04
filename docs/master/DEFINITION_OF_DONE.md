# Definition of Done — platform level

The blueprint §29 checklist, scored honestly against today.

| # | Requirement | Status |
|---|---|---|
| 1 | Discover and ingest real data | ✅ yfinance, NSE/BSE, SEC EDGAR, RSS, GDELT — verified live |
| 2 | Preserve source evidence + timestamps | ✅ ProviderResult, Document, event/published/retrieved times, raw payloads |
| 3 | Resolve global entities | 🟡 securities/issuers solid; persons/institutions sparse |
| 4 | Historical + current datasets | ✅ parquet + SQLite; PIT for prices/events/ownership; fundamentals PIT = US only |
| 5 | Extract events and relationships | ✅ events pipeline + corroboration; relationships sparse |
| 6 | Calculate features | ✅ 54 causal features + externals (opt-in) |
| 7 | Run validated models | ✅ chrono_wf OOF, honest holdout metrics, zoo registry |
| 8 | Discover and test strategies | 🟡 registry + screener bridge; autonomous discovery loop absent |
| 9 | Generate calibrated forecasts | 🟡 calibrated on OOF; bucketed calibration absent; edge currently thin (AUC ~0.52) |
| 10 | Quantify risk and uncertainty | ✅ bands, vol, ES-q05, uncertainty decomposition, member spread |
| 11 | Strict recommendation gates | ✅ 10 fail-closed gates |
| 12 | One pick or NO_RECOMMENDATION | ✅ verified live both markets |
| 13 | Publish research briefing | ✅ `/api/briefing` + dashboard + what_changed section |
| 14 | Track forecasts and outcomes | ✅ PredictionOutcome/DirectionEval; scheduled eval partial |
| 15 | Reproduce past decisions | ✅ immutable snapshots + `--from-db` path |
| 16 | Extensible interfaces | 🟡 zoo/worker registries exist; **plugin contract missing** (Phase 0) |

## Phase-gate criteria (what "done" means per phase)

- **Phase 0 done when**: plugin manifests cover all connectors/models/
  workers; market adapter drives session labels; `apex evidence`
  emits the full pack for US+IN.
- **Phase 1 done when**: insider/SAST/pledge events flow daily;
  person registry resolves deal clients; IN fundamentals source
  chosen and PIT-verified or explicitly documented absent.
- **Phase 2 done when**: event-study table published per event type;
  ≥3 strategy families registered with out-of-sample metrics;
  bucketed calibration exists.
- **Phase 3 done when**: intelligence evidence appears in briefing
  thesis (post-event-study); policy_eval runs scheduled with
  abstention-quality numbers; premarket briefing live.

## Anti-goals (never "done" by paperwork)

- A connector is operational only when a live call returns `ok=True`
  and its output lands in the DB.
- A model counts only with holdout-tail metrics, not fit-on-train.
- A strategy counts only with out-of-sample, post-cost results.
- An agent/hypothesis counts only after independent validation.
