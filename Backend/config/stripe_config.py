"""Stripe credentials for card donations (Backend/user/donations.py)."""
import os

from config.environment import load_environment

load_environment()


def _read(name: str) -> str:
    return (os.getenv(name) or "").strip().strip('"').strip("'")


def stripe_secret_key() -> str:
    """STRIPE_SECRET_KEY, or a legacy SECRET_KEY entry that holds a Stripe key.

    Older env files stored the Stripe secret as a second ``SECRET_KEY`` line,
    which shadows Flask's own secret when the file is loaded, so that value is
    still accepted while the variable is named STRIPE_SECRET_KEY.
    """
    key = _read("STRIPE_SECRET_KEY")
    if not key:
        legacy = _read("SECRET_KEY")
        key = legacy if legacy.startswith("sk_") else ""
    if not key:
        raise RuntimeError(
            "Stripe is not configured. Add STRIPE_SECRET_KEY to your .env file."
        )
    return key
