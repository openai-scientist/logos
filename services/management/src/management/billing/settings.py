"""What the plans give and cost: the `billing` part of the Platform settings.

One credit is one whole study, whatever it uses. Kept below the projects so that making one can
read it; `research/platform_settings.py` holds it with the rest an admin saves."""

import logging
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from management.configuration import store

logger = logging.getLogger(__name__)
#: Its name among the Platform settings.
SETTING = "billing"
Product = Literal["plus", "pro", "topup"]
#: The plans bought by the month, the larger first.
PLANS = ("pro", "plus")
#: The range of a price in dong.
LEAST_VND, MOST_VND = 1_000, 1_000_000_000


class BillingSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # On: a study takes a credit. Off: credits are shown and sold, and stop nothing.
    enabled: bool = False
    free_credits: int = Field(1, ge=0, le=1_000)
    plus_credits: int = Field(3, gt=0, le=1_000)
    plus_vnd: int = Field(550_000, ge=LEAST_VND, le=MOST_VND)
    pro_credits: int = Field(7, gt=0, le=1_000)
    pro_vnd: int = Field(1_250_000, ge=LEAST_VND, le=MOST_VND)
    topup_credits: int = Field(1, gt=0, le=1_000)
    topup_vnd: int = Field(200_000, ge=LEAST_VND, le=MOST_VND)
    topup_months: int = Field(12, ge=1, le=60)
    # Only for the estimated AI cost, which is counted in dollars: no price follows it.
    vnd_per_usd: int = Field(26_200, ge=1_000, le=1_000_000)

    def offer(self, product: Product) -> tuple[int, int]:
        """The credits of a product and its price in dong."""
        return getattr(self, f"{product}_credits"), getattr(self, f"{product}_vnd")


async def load_billing(db: AsyncSession) -> BillingSettings:
    row = await store.head(db, "platform", "platform")
    try:
        return BillingSettings.model_validate((row.values.get(SETTING) if row else None) or {})
    except ValidationError:
        logger.error("saved billing settings are invalid; using the defaults")
        return BillingSettings()
