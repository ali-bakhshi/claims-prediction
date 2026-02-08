import logging
from datetime import datetime, timedelta, timezone

from azure.identity import DefaultAzureCredential
from langchain_openai import AzureChatOpenAI

logger = logging.getLogger(__name__)


class AzureAuthenticator:
    def __init__(self, azure_config):
        self.azure_config = azure_config
        self._credential = None
        self._token = None
        self._token_expires_at = None
        self._client = None
        self._refresh_buffer_seconds = 120

    def _is_token_expired(self) -> bool:
        """Check if current token is expired or about to expire"""
        if self._token is None or self._token_expires_at is None:
            return True

        # Use UTC time for comparison
        now_utc = datetime.now(timezone.utc)
        buffer_time = now_utc + timedelta(seconds=self._refresh_buffer_seconds)

        # Ensure expires_at is timezone-aware
        if self._token_expires_at.tzinfo is None:
            expires_at = self._token_expires_at.replace(tzinfo=timezone.utc)
        else:
            expires_at = self._token_expires_at

        return buffer_time >= expires_at

    def get_token(self, force_refresh: bool = False) -> str:
        """Get access token with improved timezone handling"""
        if force_refresh or self._is_token_expired():
            try:
                credential = self.get_credential()
                logger.info("Requesting new access token...")

                token_result = credential.get_token("https://cognitiveservices.azure.com/.default")
                self._token = token_result.token

                # Better handling of token expiration time
                if hasattr(token_result, 'expires_on'):
                    # expires_on is typically a Unix timestamp
                    self._token_expires_at = datetime.fromtimestamp(
                        token_result.expires_on, tz=timezone.utc
                    )
                else:
                    # Fallback: assume 50 minutes from now (Azure default is ~55 min)
                    self._token_expires_at = datetime.now(timezone.utc) + timedelta(minutes=50)

                logger.info(f"New token expires at: {self._token_expires_at}")
                self._client = None  # Invalidate client

            except Exception as e:
                logger.error(f"Failed to get access token: {e}")
                self._token = None
                self._token_expires_at = None
                raise

        return self._token

    def get_credential(self) -> DefaultAzureCredential:
        """Get Azure credential using managed identity"""
        if self._credential is None:
            try:
                self._credential = DefaultAzureCredential()
                logger.info("Successfully created Azure credential")
            except Exception as e:
                logger.error(f"Failed to create Azure credential: {e}")
                raise
        return self._credential

    def get_openai_client(self, force_new_client: bool = False) -> AzureChatOpenAI:
        """Create Azure OpenAI client with fresh token"""
        token = self.get_token()

        if force_new_client or self._client is None:
            try:
                logger.info("Creating new Azure OpenAI client...")
                self._client = AzureChatOpenAI(
                    azure_endpoint=self.azure_config.endpoint,
                    openai_api_version=self.azure_config.api_version,
                    deployment_name=self.azure_config.deployment_name,
                    openai_api_key=token,
                    openai_api_type="azure_ad",
                    max_tokens=self.azure_config.max_tokens,
                    temperature=self.azure_config.temperature,
                    # Add timeout and retry settings
                    timeout=60,
                    max_retries=1  # Let our code handle retries
                )
                logger.info("Successfully created Azure OpenAI client")
            except Exception as e:
                logger.error(f"Failed to create OpenAI client: {e}")
                raise

        return self._client

    def refresh_client(self):
        """MISSING METHOD - Force refresh of both token and client"""
        logger.info("Force refreshing Azure client and token")
        try:
            # Force token refresh
            self.get_token(force_refresh=True)
            # Force new client creation
            return self.get_openai_client(force_new_client=True)
        except Exception as e:
            logger.error(f"Failed to refresh client: {e}")
            raise
