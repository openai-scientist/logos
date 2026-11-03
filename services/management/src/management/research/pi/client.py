from logos_contract import (
    ConsultationAccepted,
    ConsultationRequest,
    ConsultationState,
    PICapabilities,
    is_compatible,
    paths,
)

from management.core.service_client import ServiceClient


class PIError(Exception):
    pass


class PIUnavailable(PIError):
    """The PI could not be reached, timed out or failed on its side."""


class PIRejected(PIError):
    """The PI refused the request, or answered with something that is not the contract."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class PIClient(ServiceClient):
    label = "PI"

    def _unavailable(self, message):
        return PIUnavailable(message)

    def _rejected(self, response):
        return PIRejected(f"PI rejected the request ({response.status_code})", response.status_code)

    def _invalid(self):
        return PIRejected("PI returned an invalid contract response")

    async def capabilities(self) -> PICapabilities:
        caps = await self._request("GET", paths.PI_CAPABILITIES, PICapabilities)
        if not is_compatible(caps.contract_version):
            raise PIRejected("PI contract major version does not match")
        return caps

    async def consult(self, request: ConsultationRequest) -> ConsultationAccepted:
        return await self._request(
            "POST", paths.PI_CONSULTATIONS, ConsultationAccepted, json=request.to_wire()
        )

    async def get(self, consultation_id: str) -> ConsultationState:
        return await self._request(
            "GET",
            paths.PI_CONSULTATION.format(consultation_id=consultation_id),
            ConsultationState,
        )

    async def delete(self, consultation_id: str) -> ConsultationState:
        """Delete the stored consultation. An unknown id answers 404 (``PIRejected``)."""
        return await self._request(
            "DELETE",
            paths.PI_CONSULTATION.format(consultation_id=consultation_id),
            ConsultationState,
        )


def build_pi_client(settings) -> PIClient | None:
    return PIClient(settings.pi_service) if settings.pi_service else None
