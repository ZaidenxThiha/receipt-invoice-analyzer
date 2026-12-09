"""Multi-lingual currency parsing and receipt arithmetic verification engine."""

from __future__ import annotations

from src.amounts import (  # noqa: F401  (re-exported for existing imports)
    ZERO_DECIMAL_CURRENCIES,
    detect_currency_hint,
    parse_amount,
    parse_percent,
)
from src.schema import ReceiptExtraction, VerificationCheck, VerificationResult


def _is_close(
    a: float,
    b: float,
    abs_tol: float,
    rel_tol: float,
) -> bool:
    return abs(a - b) <= max(abs_tol, rel_tol * max(abs(a), abs(b), 1.0))


def _default_abs_tolerance(currency: str | None, scale: float) -> float:
    if currency and currency.upper() in ZERO_DECIMAL_CURRENCIES:
        return 1.0
    if scale >= 1000.0 and float(scale).is_integer():
        return 1.0
    return 0.02


def verify_receipt(
    extraction: ReceiptExtraction,
    abs_tolerance: float | None = None,
    rel_tolerance: float = 0.005,
) -> VerificationResult:
    """Verify arithmetic consistency between line items, subtotal, tax, discount, and total.

    Returns a ``VerificationResult`` with status ``MATCH``, ``MISMATCH``, or ``INSUFFICIENT_DATA``,
    plus exact delta and equation-by-equation diagnostics.
    """
    currency = detect_currency_hint(
        extraction.total.value or extraction.subtotal.value,
        extraction.currency,
    )

    extracted_subtotal = parse_amount(extraction.subtotal.value, currency, strict=True)
    extracted_tax = parse_amount(extraction.tax.value, currency, strict=True)
    tax_rate = parse_percent(extraction.tax.value)
    discount_amount = (
        parse_amount(extraction.discount.value, currency, strict=True)
        if extraction.discount and extraction.discount.value
        else None
    )
    extracted_discount = abs(discount_amount) if discount_amount is not None else None
    extracted_total = parse_amount(extraction.total.value, currency, strict=True)

    # 1. Sum line items and verify qty * unit_price == total_price where available
    item_totals: list[float] = []
    item_warnings: list[str] = []

    for idx, item in enumerate(extraction.items, start=1):
        computed_line: float | None = None
        if item.qty is not None and item.unit_price is not None:
            computed_line = item.qty * item.unit_price

        if item.total_price is not None:
            item_totals.append(item.total_price)
            if computed_line is not None:
                tol_line = abs_tolerance if abs_tolerance is not None else _default_abs_tolerance(currency, abs(item.total_price))
                if not _is_close(computed_line, item.total_price, tol_line, rel_tolerance):
                    item_warnings.append(
                        f"Item #{idx} ({item.name}): {item.qty:g} × {item.unit_price:g} = {computed_line:g}, "
                        f"but total_price is {item.total_price:g}."
                    )
        elif computed_line is not None:
            item_totals.append(computed_line)

    items_sum = round(sum(item_totals), 4) if item_totals else None

    # A printed rate ("10%") instead of an amount: derive the tax from the pre-tax base.
    if extracted_tax is None and tax_rate is not None:
        base = extracted_subtotal if extracted_subtotal is not None else items_sum
        if base is not None:
            extracted_tax = round(base * tax_rate / 100.0, 4)

    scale = max(
        [abs(v) for v in (items_sum, extracted_subtotal, extracted_total) if v is not None] or [1.0]
    )
    tol = abs_tolerance if abs_tolerance is not None else _default_abs_tolerance(currency, scale)

    tax_val = extracted_tax or 0.0
    disc_val = extracted_discount or 0.0

    checks: list[VerificationCheck] = []

    # Check A: sum(items) vs subtotal (when both exist)
    if items_sum is not None and extracted_subtotal is not None:
        delta_sub = round(items_sum - extracted_subtotal, 4)
        checks.append(
            VerificationCheck(
                name="Items vs Subtotal",
                formula=f"Σ items ({items_sum:g}) == subtotal ({extracted_subtotal:g})",
                expected=items_sum,
                actual=extracted_subtotal,
                delta=delta_sub,
                passed=_is_close(items_sum, extracted_subtotal, tol, rel_tolerance),
            )
        )

    tax_inclusive = False

    # Check B: subtotal + tax - discount vs total (also supports tax-inclusive subtotal == total)
    if extracted_subtotal is not None and extracted_total is not None:
        expected_excl = round(extracted_subtotal + tax_val - disc_val, 4)
        expected_incl = round(extracted_subtotal - disc_val, 4)
        if tax_val > 0 and _is_close(expected_incl, extracted_total, tol, rel_tolerance) and not _is_close(expected_excl, extracted_total, tol, rel_tolerance):
            tax_inclusive = True
            expected_from_sub = expected_incl
            formula = f"subtotal ({extracted_subtotal:g}) - discount ({disc_val:g}) [tax-inclusive] == total ({extracted_total:g})"
        else:
            expected_from_sub = expected_excl
            formula = f"subtotal ({extracted_subtotal:g}) + tax ({tax_val:g}) - discount ({disc_val:g}) == total ({extracted_total:g})"
        delta_tot = round(expected_from_sub - extracted_total, 4)
        checks.append(
            VerificationCheck(
                name="Subtotal + Tax vs Total",
                formula=formula,
                expected=expected_from_sub,
                actual=extracted_total,
                delta=delta_tot,
                passed=_is_close(expected_from_sub, extracted_total, tol, rel_tolerance),
            )
        )

    # Check C: sum(items) + tax - discount vs total (crucial when subtotal isn't printed)
    if items_sum is not None and extracted_total is not None:
        expected_excl = round(items_sum + tax_val - disc_val, 4)
        expected_incl = round(items_sum - disc_val, 4)

        if tax_inclusive or (
            tax_val > 0 and _is_close(expected_incl, extracted_total, tol, rel_tolerance)
            and not _is_close(expected_excl, extracted_total, tol, rel_tolerance)
        ):
            expected_from_items = expected_incl
            formula = f"Σ items ({items_sum:g}) - discount ({disc_val:g}) [tax-inclusive] == total ({extracted_total:g})"
        else:
            expected_from_items = expected_excl
            formula = f"Σ items ({items_sum:g}) + tax ({tax_val:g}) - discount ({disc_val:g}) == total ({extracted_total:g})"

        delta_items_tot = round(expected_from_items - extracted_total, 4)
        checks.append(
            VerificationCheck(
                name="Items + Tax vs Total",
                formula=formula,
                expected=expected_from_items,
                actual=extracted_total,
                delta=delta_items_tot,
                passed=_is_close(expected_from_items, extracted_total, tol, rel_tolerance),
            )
        )

    # Insufficient data if no equation could be formed
    if not checks:
        return VerificationResult(
            status="INSUFFICIENT_DATA",
            items_sum=items_sum,
            extracted_subtotal=extracted_subtotal,
            extracted_tax=extracted_tax,
            extracted_discount=extracted_discount,
            extracted_total=extracted_total,
            expected_total=None,
            delta=None,
            relative_error=None,
            checks=[],
            item_warnings=item_warnings,
            explanation=(
                "Not enough numeric fields (line items, subtotal, or total) were extracted "
                "to run an arithmetic cross-check."
            ),
        )

    # Determine primary expected_total & delta for headline reporting
    primary_check = next(
        (c for c in checks if c.name == "Items + Tax vs Total"),
        next(
            (c for c in checks if c.name == "Subtotal + Tax vs Total"),
            checks[0],
        ),
    )

    all_passed = all(c.passed for c in checks)
    # If subtotal+tax matches total AND items sum matches subtotal, definitely MATCH.
    # If there is a discount not explicitly extracted, report MISMATCH with exact delta.
    status = "MATCH" if all_passed else "MISMATCH"
    delta = primary_check.delta
    denom = max(abs(primary_check.actual), 1e-9)
    rel_err = round(abs(delta) / denom, 6)

    if status == "MATCH":
        explanation = (
            f"Arithmetic verified across {len(checks)} check(s): "
            f"{primary_check.formula} (Δ = {delta:+.2f})."
        )
    else:
        failed = [c for c in checks if not c.passed]
        explanation = (
            f"Arithmetic discrepancy detected ({failed[0].name}): "
            f"expected {failed[0].expected:g} vs printed {failed[0].actual:g} "
            f"(Δ = {failed[0].delta:+.2f})."
        )

    return VerificationResult(
        status=status,
        items_sum=items_sum,
        extracted_subtotal=extracted_subtotal,
        extracted_tax=extracted_tax,
        extracted_discount=extracted_discount,
        extracted_total=extracted_total,
        expected_total=primary_check.expected if extracted_total is not None else None,
        delta=delta,
        relative_error=rel_err,
        checks=checks,
        item_warnings=item_warnings,
        explanation=explanation,
    )
