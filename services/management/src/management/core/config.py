from functools import lru_cache
from typing import Literal

from cryptography.fernet import Fernet
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from management.core.engine_settings import EngineSettings, PipelineStage, validate_pipelines


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=tuple([f"{chr(46)}env.local"]),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "AI Research Platform API"
    app_env: Literal["local", "test", "staging", "production"] = "local"
    debug: bool = False
    api_prefix: str = "/api/v1"
    workspace_final_review_max_rounds: int = Field(default=3, ge=1)
    database_url: str = "postgresql+asyncpg://platform:platform@localhost:5432/platform"
    # Connections each process keeps open, and how many more it may open under load.
    database_pool_size: int = Field(default=5, ge=1, le=200)
    database_max_overflow: int = Field(default=10, ge=0, le=200)
    cors_allowed_origins: str = (
        "http://localhost:3000,http://localhost:5173,http://localhost:5500,"
        "http://127.0.0.1:3000,http://127.0.0.1:5173,http://127.0.0.1:5500"
    )
    session_cookie_name: str = "platform_session"
    session_signing_secret: SecretStr = SecretStr("local-only-session-secret-change-me-32")
    cookie_secure: bool = False
    cookie_samesite: Literal["lax", "strict", "none"] = "lax"
    session_idle_minutes: int = Field(default=7 * 24 * 60, ge=5, le=30 * 24 * 60)
    session_absolute_days: int = Field(default=30, ge=1, le=30)
    auth_session_rate_limit: int = Field(default=10, ge=1, le=1000)
    auth_session_rate_window_seconds: int = Field(default=60, ge=1, le=3600)
    # The endpoints that take or send a one-time code share their own limit, same window.
    auth_code_rate_limit: int = Field(default=20, ge=1, le=1000)
    # One-time sign-in codes and links emailed to sign in.
    otp_ttl_minutes: int = Field(default=10, ge=1, le=60)
    # How long a sign-in or a re-authentication lets a person take a sensitive action.
    reauth_window_seconds: int = Field(default=300, ge=60, le=3600)
    otp_max_attempts: int = Field(default=5, ge=1, le=10)
    otp_resend_cooldown_seconds: int = Field(default=60, ge=0, le=3600)
    otp_max_sends_per_hour: int = Field(default=5, ge=1, le=20)
    # Wrong codes, counted across reissued codes, before the purpose is locked.
    otp_lock_after_failures: int = Field(default=10, ge=5, le=50)
    otp_lock_minutes: int = Field(default=60, ge=5, le=1440)
    request_max_body_bytes: int = Field(default=1_048_576, ge=1024, le=10_485_760)
    # The longest body of a Skill in the Skill Registry, in characters.
    skill_body_max_chars: int = Field(default=20_000, ge=1000, le=200_000)
    # Uploaded and produced files live in a file store: a local directory or a Cloudflare R2 bucket.
    storage_backend: Literal["local", "r2"] = "local"
    storage_local_root: str = "var/storage"
    # Production refuses the local store unless the operator accepts it: a local volume dies with
    # its host, and only the backup service in deploy/ copies it off the host.
    allow_local_storage: bool = False
    # Readiness answers 503 when the disk holding the local store has less free space than this.
    readiness_min_free_bytes: int = Field(default=1024**3, ge=0)
    r2_account_id: str | None = None
    # Only for buckets with a jurisdiction (EU, FedRAMP), whose endpoint differs from the default.
    r2_endpoint_url: str | None = None
    r2_bucket: str | None = None
    r2_access_key_id: str | None = None
    r2_secret_access_key: SecretStr | None = None
    dataset_max_upload_bytes: int = Field(default=52_428_800, ge=1024, le=1_073_741_824)
    # Aggregate file bytes in a dataset package (multipart framing is allowed separately).
    dataset_package_max_upload_bytes: int = Field(default=268_435_456, ge=1024, le=1_073_741_824)
    artifact_max_upload_bytes: int = Field(default=52_428_800, ge=1024, le=1_073_741_824)
    project_file_max_upload_bytes: int = Field(default=52_428_800, ge=1024, le=1_073_741_824)
    avatar_max_upload_bytes: int = Field(default=4_194_304, ge=65_536, le=5_242_880)
    public_base_url: str = "http://localhost:8080"
    engine_callback_base_url: str | None = None
    # Engines call models through the Platform's gateway with a short-lived lease token, never
    # with the provider key. Off: the key goes in the run request as before.
    model_gateway_enabled: bool = True
    model_gateway_lease_ttl_seconds: int = Field(default=3600, ge=60, le=86_400)
    model_gateway_timeout_seconds: float = Field(default=600.0, gt=0, le=3600)
    model_gateway_max_body_bytes: int = Field(default=20_971_520, ge=1024, le=104_857_600)
    # The gateway asks the provider to stream an answer the engine asked for whole, and hands the
    # engine the whole answer: bytes keep flowing while a model thinks, so a proxy in front of
    # the provider that cuts a silent connection (Cloudflare after 100 s) does not cut the call.
    model_gateway_stream_upstream: bool = True
    # A reasoning model that thinks past the limit of the proxy in front of the provider sends no
    # byte, and the proxy cuts the call (524 or 504). The gateway then asks once more at this
    # effort, so the call ends inside the limit instead of failing every retry the same way.
    # None: no second ask; the cut is passed on.
    model_gateway_effort_after_cut: Literal["minimal", "low", "medium"] | None = "low"
    # How long a reasoning model thinks per call. Engines send it to reasoning models only; a
    # model profile's own ``extra.reasoning_effort`` wins. None: the provider's default applies.
    model_reasoning_effort: Literal["minimal", "low", "medium", "high"] | None = None
    engines: dict[str, EngineSettings] = Field(default_factory=dict)
    pipelines: dict[str, list[PipelineStage]] = Field(default_factory=dict)
    # The AI PI service. A URL cannot be known here, so the code default is none; the deployments
    # turn the PI on, and PI_SERVICE=null opts out (no PI, the pipeline runs without it).
    pi_service: EngineSettings | None = None
    default_pipeline: str = "dataset_first"
    # The pipeline a run with a dataset starts.
    dataset_pipeline: str = "dataset_first"
    # The pipeline a manuscript asked for on a completed run starts, from that run's research
    # package. Not in `pipelines`: no manuscript can be asked for.
    manuscript_pipeline: str = "manuscript"
    # The pipeline a Writing Workspace writes its paper with: the manuscript's stage with the
    # settings of a workspace's writing (one review round, one reader, the sections taken when
    # code recommends them). Falls back to ``manuscript_pipeline`` where it is not configured.
    writing_workspace_pipeline: str = "writing_workspace"
    # The writing bank (a Cloudflare Worker) is the source of truth for journals, their paper
    # templates and writing content; the Platform reads it server to server. Without a URL or a
    # key the admin pages for it answer "not configured".
    writing_bank_url: str | None = "https://writingbank-worker.hyperdatalab.workers.dev"
    writing_bank_key: SecretStr | None = None
    writing_bank_timeout_seconds: float = Field(default=20, ge=1, le=120)
    #: Whether the writing stage waits for the researcher to pick a writing frame (logos spec 11,
    #: WB-106). Unset: it waits whenever a writing bank is configured.
    writing_bank_required: bool | None = None
    # How long the known bank release is trusted before the bank is asked for it again. Bodies
    # read for one release never change, so they are kept until the release moves on.
    writing_bank_release_ttl_seconds: int = Field(default=600, ge=0, le=86_400)
    # Email goes through Resend. Without a key, local and test write each message to the log.
    resend_api_key: SecretStr | None = None
    # Literature sources that need a key to be asked at their own quota (OpenAlex shares one
    # small daily budget among every keyless caller of an address; Semantic Scholar is skipped).
    logos_openalex_api_key: SecretStr | None = None
    logos_semantic_scholar_api_key: SecretStr | None = None
    email_from: str = "AI Research Platform <no-reply@beyond8.io.vn>"
    email_timeout_seconds: float = Field(default=10, ge=1, le=30)
    # Address of the frontend, put in emails as the sign-in link. No link when empty.
    app_url: str | None = None
    # Sign-in with Google. Off unless these three and app_url are all set. The redirect URI
    # is this API's /auth/google/callback, exactly as registered in the Google Cloud console.
    google_oauth_client_id: str | None = None
    google_oauth_client_secret: SecretStr | None = None
    google_oauth_redirect_uri: str | None = None
    # Google Sheets and Drive connections use the same client with a redirect URI of their
    # own: this API's /connections/google/callback. Off unless it, the client, app_url and
    # connection_secret_key are all set.
    google_oauth_connections_redirect_uri: str | None = None
    # Public browser key and Cloud project number for the Google Drive file picker.
    google_picker_api_key: SecretStr | None = None
    google_picker_app_id: str | None = Field(default=None, pattern=r"^\d+$")
    # How long an admin waits before sending a user's sign-in details again.
    invite_resend_cooldown_seconds: int = Field(default=60, ge=0, le=3600)
    # The longest a project invitation can be accepted after it was last sent. Each project
    # picks its own length in its access settings (7 days by default); this caps it.
    project_invite_ttl_hours: int = Field(default=720, ge=1, le=720)
    # A verified Platform Admin created at startup. For development only: whoever reads the
    # local email log signs in as it, so staging and production refuse it.
    default_admin_email: str | None = None
    # Data connections to external databases. Without a key the feature is off: nothing can be
    # stored or tested, but existing rows can still be listed.
    connection_secret_key: SecretStr | None = None
    # Signs audit checkpoints. It must live outside the database, so that whoever can write the
    # database cannot forge a checkpoint. Without it checkpoints are still chained, not signed.
    audit_checkpoint_key: SecretStr | None = None
    # How often the rows appended to the audit chain are sealed by a checkpoint.
    audit_checkpoint_interval_seconds: int = Field(default=3600, ge=60, le=86400)
    # Where the Platform posts one JSON body when a stage stalls, a stage runs out of automatic
    # reruns or the API error rate is high. It holds a token, so it is never logged or returned.
    alert_webhook_url: SecretStr | None = None
    # The explorer service that answers a researcher's question about the exploration rows of a
    # run's table. Empty: the exploration routes answer 503 EXPLORER_OFF.
    explorer_url: str = ""
    # Comma-separated project UUIDs allowed to use Explore Data; empty holds rollout.
    explore_data_project_ids: str = ""
    explorer_timeout_seconds: float = Field(default=180.0, gt=0, le=1800)
    # Both values must be set for the internal paper service to be enabled.
    papers_service_url: str | None = None
    papers_service_token: SecretStr | None = None
    papers_timeout_seconds: float = Field(default=60.0, gt=0, le=600)
    papers_poll_interval_seconds: float = Field(default=5.0, ge=0.5, le=300)
    # How many times the PI may ask the explorer a question at one stage outcome before it must
    # accept or send the stage back. 0 turns the PI's exploring off.
    pi_explore_per_stage: int = Field(default=2, ge=0, le=10)
    # Lets a connection point at a loopback or private address. Local development and tests only.
    connection_allow_private_hosts: bool = False
    connection_connect_timeout_seconds: float = Field(default=10, ge=1, le=60)
    connection_query_timeout_seconds: int = Field(default=60, ge=1, le=600)
    # An import reads a whole table, so it gets longer than one query does.
    connection_import_timeout_seconds: int = Field(default=300, ge=1, le=3600)
    connection_max_concurrent_queries: int = Field(default=4, ge=1, le=32)
    # How many of those one project, and one user, may hold: a slow server cannot take them all.
    connection_max_concurrent_per_owner: int = Field(default=2, ge=1, le=32)
    # Calls to external databases one user may start per auth_session_rate_window_seconds.
    connection_probe_rate_limit: int = Field(default=30, ge=1, le=1000)
    # Reads through a saved connection (browsing, previews) one user may start per window.
    connection_query_rate_limit: int = Field(default=120, ge=1, le=10000)
    connection_preview_max_rows: int = Field(default=100, ge=1, le=1000)
    # The most one BigQuery query may scan, and so be billed for, in bytes. BigQuery bills at
    # least 10 MiB for each table a query reads, so a lower limit would refuse every query.
    connection_bigquery_max_bytes_billed: int = Field(default=1024**3, ge=10 * 1024**2)
    # The key the analysis runner sends with every call. Without one, the runner routes refuse all.
    runner_service_key: SecretStr | None = None
    # How many times the Platform starts one failed stage again by itself before it hands the stage
    # to a person; 0 turns the automatic reruns off. A starting value until calibration.
    stage_max_heals: int = Field(default=3, ge=0, le=10)
    # In a light run the Platform answers an ordinary question of the writing stage with the
    # option the stage recommends and records what it decided; the claim, its wording, the sign-off
    # and the export stay questions. false (default): every question waits for the researcher.
    writing_auto_ordinary_gates: bool = False
    # A claimed job goes back to the queue once its own time limit plus this margin has passed.
    job_claim_margin_seconds: int = Field(default=300, ge=0)
    # A job claimed this many times without a result is finished as a technical failure.
    job_max_claims: int = Field(default=3, ge=1)
    # Commit entries one lock's envelope takes; each commit is confirmed at most once.
    envelope_max_commits: int = Field(default=3, ge=1)
    # How long one claim call waits for a job before it answers that there is none.
    job_long_poll_seconds: int = Field(default=25, ge=0, le=120)
    # The cloud worker that has not called the Platform for this long counts as offline.
    runner_offline_after_seconds: int = Field(default=90, ge=1)
    # Bounded and redacted technical events use a 14-day proposed retention by default.
    monitoring_event_retention_days: int = Field(default=14, ge=1, le=365)
    # The cost ledger is a financial record: kept this long, also after its project is deleted.
    ledger_retention_days: int = Field(default=2555, ge=365)
    # Ended sign-in sessions, settled engine commands and read notices are deleted this long
    # after they ended; they record no research and no money.
    spent_row_retention_days: int = Field(default=90, ge=7)
    monitoring_event_max_bytes: int = Field(default=4096, ge=512, le=16_384)
    monitoring_error_rate_alert_threshold_percent: float | None = Field(default=None, ge=0, le=100)
    monitoring_error_rate_alert_recovery_percent: float | None = Field(default=None, ge=0, le=100)
    monitoring_error_rate_alert_min_samples: int | None = Field(default=None, ge=1, le=100_000)
    monitoring_error_rate_alert_lookback_seconds: int = Field(default=300, ge=60, le=86_400)

    @field_validator("cors_allowed_origins")
    @classmethod
    def validate_origins(cls, value: str) -> str:
        origins = [origin.strip() for origin in value.split(",") if origin.strip()]
        if not origins or any("*" in origin for origin in origins):
            raise ValueError("cors_allowed_origins must contain explicit origins")
        return ",".join(origins)

    @field_validator("session_signing_secret")
    @classmethod
    def validate_secret_length(cls, value: SecretStr) -> SecretStr:
        if len(value.get_secret_value()) < 32:
            raise ValueError("session_signing_secret must be at least 32 characters")
        return value

    @field_validator(
        "r2_account_id",
        "r2_endpoint_url",
        "r2_bucket",
        "r2_access_key_id",
        "r2_secret_access_key",
        "resend_api_key",
        "app_url",
        "google_oauth_client_id",
        "google_oauth_client_secret",
        "google_oauth_redirect_uri",
        "google_oauth_connections_redirect_uri",
        "google_picker_api_key",
        "google_picker_app_id",
        "default_admin_email",
        "connection_secret_key",
        "writing_bank_url",
        "writing_bank_key",
        "audit_checkpoint_key",
        "alert_webhook_url",
        "papers_service_url",
        "papers_service_token",
        "monitoring_error_rate_alert_threshold_percent",
        "monitoring_error_rate_alert_recovery_percent",
        "monitoring_error_rate_alert_min_samples",
        mode="before",
    )
    @classmethod
    def normalize_blank_optional_setting(cls, value: object) -> object:
        if isinstance(value, SecretStr):
            value = value.get_secret_value()
        return None if isinstance(value, str) and not value.strip() else value

    @model_validator(mode="after")
    def validate_deployment_security(self) -> "Settings":
        validate_pipelines(
            self.engines,
            self.pipelines,
            self.default_pipeline,
            self.dataset_pipeline,
            self.engine_callback_base_url or self.public_base_url,
        )
        alert_settings = (
            self.monitoring_error_rate_alert_threshold_percent,
            self.monitoring_error_rate_alert_recovery_percent,
            self.monitoring_error_rate_alert_min_samples,
        )
        if any(value is not None for value in alert_settings) and any(
            value is None for value in alert_settings
        ):
            raise ValueError("Monitoring error-rate alert settings must be configured together")
        if (
            self.monitoring_error_rate_alert_threshold_percent is not None
            and self.monitoring_error_rate_alert_recovery_percent is not None
            and self.monitoring_error_rate_alert_recovery_percent
            >= self.monitoring_error_rate_alert_threshold_percent
        ):
            raise ValueError("Monitoring error-rate recovery must be below its alert threshold")
        if self.storage_backend == "r2" and not (
            self.r2_bucket
            and self.r2_access_key_id
            and self.r2_secret_access_key
            and (self.r2_account_id or self.r2_endpoint_url)
        ):
            raise ValueError(
                "storage_backend=r2 requires r2_bucket, r2_access_key_id, r2_secret_access_key, "
                "and r2_account_id (or r2_endpoint_url)"
            )
        if self.app_env in ("staging", "production") and self.resend_api_key is None:
            raise ValueError("resend_api_key is required in staging and production")
        if self.app_env in ("staging", "production") and not self.app_url:
            raise ValueError("app_url is required in staging and production: sign-in links use it")
        if self.default_admin_email and self.app_env in ("staging", "production"):
            raise ValueError("A default admin account is for local development only")
        if self.connection_secret_key:
            try:
                Fernet(self.connection_secret_key.get_secret_value().encode())
            except ValueError:
                raise ValueError(
                    "connection_secret_key must be a Fernet key (32 url-safe base64 bytes)"
                ) from None
        if self.connection_allow_private_hosts and self.app_env in ("staging", "production"):
            raise ValueError("connection_allow_private_hosts is for local development only")
        if self.cookie_samesite == "none" and not self.cookie_secure:
            raise ValueError("SameSite=None cookies require Secure")
        if self.app_env == "production":
            if not self.cookie_secure:
                raise ValueError("Production requires secure session cookies")
            if self.session_signing_secret.get_secret_value().startswith("local-only-"):
                raise ValueError("Production requires a non-development session signing secret")
            if any(not origin.startswith("https://") for origin in self.allowed_origins):
                raise ValueError("Production CORS origins must use HTTPS")
            if self.app_url and not self.app_url.startswith("https://"):
                raise ValueError("Production app_url must use HTTPS")
            if self.writing_bank_url and not self.writing_bank_url.startswith("https://"):
                raise ValueError("Production writing_bank_url must use HTTPS")
            if self.connection_secret_key is None:
                raise ValueError(
                    "connection_secret_key is required in production: it seals every saved model "
                    "key and connection. Keep it apart from the database backup."
                )
            if self.storage_backend == "local" and not self.allow_local_storage:
                raise ValueError(
                    "Production needs storage_backend=r2, or allow_local_storage=true to keep "
                    "files in a local volume that is backed up off the host"
                )
        return self

    @property
    def r2_endpoint(self) -> str:
        return (
            self.r2_endpoint_url or f"https://{self.r2_account_id}.r2.cloudflarestorage.com"
        ).rstrip("/")

    @property
    def allowed_origins(self) -> list[str]:
        return [origin.strip().rstrip("/") for origin in self.cors_allowed_origins.split(",")]


@lru_cache
def get_settings() -> Settings:
    return Settings()
