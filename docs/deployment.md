# Deployment and verification

The local container stack is the reproducible deployment target. Public hosting
and final external checks require accounts, domain/service URLs and deployment
secrets; a local health check does not establish public availability.

## Container stack

1. Configure the provider in the ignored `.env` and run
   `uv run python scripts/configure_proxy.py` once. It creates a random local
   UI_PROXY_KEY without displaying it or replacing a valid existing value.
2. Start Qdrant/Redis and ingest the two selected PDFs as in the root quickstart.
3. Run `docker compose --profile app up --build -d`.
4. Open http://localhost:8080 and http://localhost:8080/api/docs.
5. Check `docker compose --profile app ps`, then
   `uv run python scripts/check_app.py` for API liveness.
6. `uv run python scripts/check_app.py --live` sends one legal question twice;
   it consumes provider quota on the first request and verifies the cached repeat
   when the first answer is grounded. Inspect actual output; do not assume a hit.

The image preloads CPU models and runs as UID 10001. No PDF, credential file,
local environment or model weight is committed to Git. Model weights are downloaded
during image construction. Avoid `docker compose down -v` when preserving your index.
Ordinary stop/start retains volumes. Model downloads and image construction can
take several minutes on a new machine.

## Trusted visitor identity

The gateway overwrites X-Nyaya-Client-IP using the actual connection peer and adds
a server-side X-Nyaya-Proxy-Key. The UI forwards this identity only after validating
the shared secret. The API validates it again before choosing the rate-limit key.
Unsigned or incorrect forwarding headers do not choose visitor identities. The
normal and streaming endpoints share the same Redis-backed limit.

Keep API and UI backends private or bound to loopback behind this gateway. Do not
publish the shared key, echo request headers, or put it in browser JavaScript.
Direct UI access without the gateway is intentionally conservative and shares
the UI server's API identity. Do not treat Streamlit's reported IP address alone
as trusted security data. If another ingress sits before Caddy, establish a
verified proxy trust configuration before claiming visitor-specific limits.
The gateway must overwrite these headers; merely forwarding client values is unsafe.
Production API startup requires a random UI_PROXY_KEY of at least 32 characters.

The header behavior follows the official
[Caddy reverse-proxy documentation](https://caddyserver.com/docs/caddyfile/directives/reverse_proxy#headers).

## Hosting options

For a private local demo, the supplied Compose profile is sufficient. For public
hosting, use one of these explicit deployments:

- **A Linux host running the complete stack:** keep database ports private, put
  Caddy on the public ingress, set SITE_ADDRESS to the chosen domain, and expose
  its HTTP/HTTPS listeners through the host firewall/load balancer. Persist Caddy,
  Qdrant and Redis volumes and configure backups. The development file binds ports
  to loopback; public listeners require a deliberate production override.
  The supplied override is `compose.production.yml`. After pointing a domain at
  that host, set PUBLIC_DOMAIN in its private environment and run
  `docker compose -f docker-compose.yml -f compose.production.yml --profile app up --build -d`.
  That override removes backend/database listeners and publishes only the gateway
  on HTTP/HTTPS ports. It is not started by the local development command.
- **Render or Railway services:** deploy the Docker `api` and `ui` targets on
  private addresses and a public Caddy gateway. Configure the gateway upstreams for
  those private addresses rather than the local Compose service names. Use Qdrant
  Cloud and a TLS Redis/Upstash URL if persistent database services are external.
  Keep UI_PROXY_KEY identical across gateway, API and UI. API_URL on the UI must
  reference the private API service, not the end user's localhost.
- **Streamlit Community Cloud UI:** the entrypoint is `ui/app.py`; select Python
  3.11 and export dependencies with `uv export --no-dev --no-hashes`. Configure
  API_URL through server-side secrets. The standalone public UI does not establish
  the trusted gateway identity described above; verify that deployment's visitor
  identity/rate policy before exposing a multi-user demo.

Store GROQ_API_KEY, optional GROQ_FALLBACK_API_KEY, QDRANT_API_KEY, REDIS_URL,
UI_PROXY_KEY and optional Langfuse credentials in platform secrets. Never place
them in build arguments or image layers. Keep APP_ENV=production on the API,
configure its `/health` check and allow only actual UI origins in CORS_ORIGINS.
The liveness endpoint does not validate model keys or index readiness. Run a real
cited question after ingesting into the deployment's collection.

`uv run python scripts/deployment_check.py` reports readiness booleans without
printing credentials. No hosted account, public endpoint or trace is implied by
a true local provider-key check.

## Release evidence still required

- Full saved baseline and comparative evaluations with honest coverage and judge
  limitations; generated tables only, no manually inserted scores.
- Green unit checks and a live smoke gate with actual evaluation secrets.
- One grounded/cited answer, IPC/BNS lookup and out-of-scope refusal through the UI.
- Exact-cache repeat timing and a request trace in the configured Langfuse project.
- Public UI loaded through mobile data, including source links and quota errors.
- A short demo recording and final README links/screenshots from that deployment.

Keep these checks open until they have been observed. A running local stack or
unit test pass cannot substitute for public hosting or a completed quality gate.
