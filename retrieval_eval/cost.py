"""Cost of an API call from its billed units and the price table (configs/prices.yaml). A price
that is not published gives an unknown cost (None), never zero."""

from retrieval_eval.interfaces import BilledUnits


class CostError(ValueError):
    pass


def cost_usd(model: str, billed_units: BilledUnits | None, prices: dict) -> float | None:
    """None when the price is not published or the units were not recorded. A model or unit
    missing from the table is an error: skipping it would silently undercount."""
    if model not in prices["models"]:
        raise CostError(f"{model} is not in the price table")
    units = prices["models"][model]["units"]
    if unknown := (billed_units or {}).keys() - units.keys():
        raise CostError(f"{model} billed {sorted(unknown)}, but the price table has {sorted(units)}")
    if not billed_units:
        return None
    total = 0.0
    for unit, n in billed_units.items():
        if units[unit]["usd"] is None:
            return None
        total += n * units[unit]["usd"] / units[unit]["per"]
    return total
