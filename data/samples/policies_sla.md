# Support policies & SLA (internal)

## Business hours
- Global support queues are staffed **24×7** for **P1 / Sev-1** incidents only.
- **Standard** and **Premium** customers receive live chat and ticket responses per the SLA table in `sla_targets.csv`.

## Password & access resets
- Agents may trigger a one-time login link after verifying **two factors**: work email match + recent invoice or contract ID on file.
- Never share admin API keys in tickets; rotate keys via the Security tab and send the customer a **key rotation checklist** link only.

## Refunds & billing disputes
- **Pro-rated refunds** are allowed within **14 days** of renewal if usage is under **10%** of plan limits (see `account_tiers.csv`).
- Disputes older than **90 days** require Finance approval (`finance@company.example`); log the ticket ID in the refund memo field.

## Data deletion requests
- GDPR/CCPA deletion requests must be routed to the **Privacy** queue within **24 hours** of receipt.
- Provide the customer a **request ID** and do not delete production data until Legal marks the ticket **approved**.
