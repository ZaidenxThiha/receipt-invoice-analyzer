"""Parse Zalo split commands and allocate receipt amounts in whole minor units."""

from collections import defaultdict
from decimal import Decimal, InvalidOperation, ROUND_FLOOR
import re
import unicodedata

from src.schema import ReceiptExtraction
from src.verifier import ZERO_DECIMAL_CURRENCIES, detect_currency_hint, parse_amount


SPLIT_HELP = (
    "Chia hóa đơn: /split 3 (chia đều)\n"
    "/split 3; coffee=1,2 (chỉ người 1 và 2 trả cà phê)\n"
    "/split 3; pizza=1,3; soda=2 (gán từng món)\n"
    "/split 3; percent=50,30,20 (phần chung theo %)\n"
    "/split 3; weights=2,1,1 (phần chung theo tỷ lệ)\n"
    "/split 3; exact=50000,30000,20000 (đúng số tiền, một loại tiền)\n"
    "Người được đánh số từ 1. Ví dụ: split for 3 ppl and one is not drink coffee at all."
)
COFFEE = re.compile(
    r"\b(coffee|ca phe|cafe sua|bac xiu|espresso|americano|latte|cappuccino|"
    r"macchiato|mocha|cold brew|flat white|robusta|arabica|cafe)\b"
)
NON_COFFEE_LATTE = re.compile(r"\b(matcha|chai|hojicha|taro|tea|tra)\s+latte\b")
NATURAL_SPLIT = re.compile(
    r"split (?:the bill )?for (\d{1,2}) (?:ppl|people|persons)"
    r"(?:\s*,?\s*(?:and\s+)?(?:one|1|person (\d{1,2})) "
    r"(?:is not drink|does not drink|doesn't drink|doesnt drink|avoids|no) coffee(?: at all)?)?[.!]?"
)


class SplitError(ValueError):
    pass


def normalized(text: str) -> str:
    return " ".join(
        "".join(
            char for char in unicodedata.normalize("NFKD", text.casefold())
            if not unicodedata.combining(char)
        ).split()
    )


def parse_command(command: str) -> tuple[int, list[Decimal], list[tuple[str, tuple[int, ...]]], list[Decimal] | None]:
    natural = NATURAL_SPLIT.fullmatch(command)
    if natural:
        count = int(natural[1])
        if "coffee" in command:
            person = int(natural[2]) if natural[2] else count
            if not 1 <= person <= count <= 10:
                raise SplitError("Use 2–10 people and a valid person number.")
            payers = ",".join(str(i) for i in range(1, count + 1) if i != person)
            command = f"/split {count}; coffee={payers}"
        else:
            command = f"/split {count}"

    header, *options = (part.strip() for part in command.split(";"))
    match = re.fullmatch(r"/split (\d{1,2})", header)
    if not match or not 2 <= int(match[1]) <= 10:
        raise SplitError(SPLIT_HELP)
    count = int(match[1])
    weights = [Decimal(1)] * count
    rules = []
    exact = None
    shared_rule = None
    for option in options:
        label, separator, raw_values = option.partition("=")
        label = normalized(label)
        values = [value.strip() for value in raw_values.split(",")]
        if not separator or not label or not all(values):
            raise SplitError(SPLIT_HELP)
        if label in {"percent", "weights", "exact"}:
            if shared_rule:
                raise SplitError("Choose only one of percent, weights, or exact.")
            shared_rule = label
            if len(values) != count or not all(re.fullmatch(r"\d{1,12}(?:\.\d{1,4})?", value) for value in values):
                raise SplitError("Enter one nonnegative number per person.")
            amounts = [Decimal(value) for value in values]
            if label == "exact":
                exact = amounts
            elif (label == "percent" and sum(amounts) != 100) or not sum(amounts):
                raise SplitError("Percentages must total 100 and weights must have a positive sum.")
            else:
                weights = amounts
        else:
            if not all(re.fullmatch(r"\d{1,2}", value) and 1 <= int(value) <= count for value in values):
                raise SplitError("Use valid person numbers for each item rule.")
            payers = tuple(sorted({int(value) - 1 for value in values}))
            rules.append((label, payers))
    if exact is not None and rules:
        raise SplitError("Use exact amounts by themselves or assign items and let the bot calculate each share.")
    return count, weights, rules, exact


def allocate(amount: int, weights: list[Decimal]) -> list[int]:
    shares = [Decimal(amount) * weight / sum(weights) for weight in weights]
    rounded = [int(share.to_integral_value(rounding=ROUND_FLOOR)) for share in shares]
    order = sorted(range(len(shares)), key=lambda i: shares[i] - rounded[i], reverse=True)
    for index in order[:amount - sum(rounded)]:
        rounded[index] += 1
    return rounded


def item_matches(label: str, name: str) -> bool:
    if label in {"coffee", "ca phe"}:
        return bool(COFFEE.search(NON_COFFEE_LATTE.sub("", name)))
    return bool(re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", name))


def currency_scale(currency: str) -> int:
    if currency in ZERO_DECIMAL_CURRENCIES:
        return 1
    if currency in {"BHD", "IQD", "JOD", "KWD", "LYD", "OMR", "TND"}:
        return 1000
    return 100


def split_receipts(receipts: list[ReceiptExtraction | None], command: str) -> str:
    count, weights, rules, exact = parse_command(command)
    pools: dict[str, dict[tuple[int, ...], int]] = defaultdict(lambda: defaultdict(int))
    shared = tuple(range(count))
    skipped = []
    matched = set()
    for number, receipt in enumerate(receipts, 1):
        total_text = receipt.total.value if receipt else None
        currency = detect_currency_hint(total_text, receipt.currency if receipt else None) or ""
        total = parse_amount(total_text, currency_hint=currency)
        if total is None or not 0 <= total < 10**14 or not re.fullmatch(r"[A-Z]{3}", currency):
            skipped.append(number)
            continue
        scale = currency_scale(currency)
        total_units = int((Decimal(str(total)) * scale).to_integral_value())
        assigned: dict[tuple[int, ...], int] = defaultdict(int)
        receipt_matches = set()
        valid = not rules or bool(receipt.items)
        for item in receipt.items if rules else ():
            name = normalized(item.name)
            if name in {"", "unnamed item"}:
                valid = False
                break
            matching_rules = [(label, payers) for label, payers in rules if item_matches(label, name)]
            recipients = {payers for _, payers in matching_rules}
            if not recipients:
                continue
            if len(recipients) > 1:
                raise SplitError(f"Conflicting rules for {item.name[:60]}. Assign that item to one group.")
            price = item.total_price
            if price is None and item.qty is not None and item.unit_price is not None:
                price = Decimal(str(item.qty)) * Decimal(str(item.unit_price))
            if price is None or not 0 <= float(price) < 10**14:
                valid = False
                break
            assigned[recipients.pop()] += int((Decimal(str(price)) * scale).to_integral_value())
            receipt_matches.update(label for label, _ in matching_rules)
        assigned_total = sum(assigned.values())
        if not valid or assigned_total > total_units:
            skipped.append(number)
            continue
        matched.update(receipt_matches)
        pools[currency][()] += total_units - assigned_total
        for payers, amount in assigned.items():
            pools[currency][payers] += amount

    if not pools:
        raise SplitError("No receipts had enough readable information to split. Try clearer photos.")
    if exact is not None and (len(pools) != 1 or skipped):
        raise SplitError("Exact amounts require one currency and readable totals on every receipt.")

    lines = [f"Chia {len(receipts) - len(skipped)} hóa đơn cho {count} người"]
    for currency, amounts in sorted(pools.items()):
        scale = currency_scale(currency)
        total = sum(amounts.values())
        shares = [0] * count
        if exact is not None:
            units = [value * scale for value in exact]
            if any(value != value.to_integral_value() for value in units) or sum(units) != total:
                raise SplitError(f"Exact shares must add up to {Decimal(total) / scale:,f} {currency}.")
            shares = [int(value) for value in units]
        else:
            for payers, amount in amounts.items():
                group_weights = [Decimal(int(i in payers)) for i in shared] if payers else weights
                for index, share in enumerate(allocate(amount, group_weights)):
                    shares[index] += share
        lines.append(f"{currency} | Tổng {Decimal(total) / scale:,f}")
        line_items = [f"{i + 1}: {Decimal(amount) / scale:,f}" for i, amount in enumerate(shares)]
        lines.extend(" | ".join(line_items[i:i + 3]) for i in range(0, len(line_items), 3))
    if rules:
        lines.append("Món đã gán tính riêng. Thuế, phí, giảm giá và các món còn lại tính vào phần chung.")
    unmatched = {label for label, _ in rules} - matched
    if unmatched:
        lines.append("Không tìm thấy món: " + ", ".join(sorted(unmatched))[:100])
    if skipped:
        lines.append("Bỏ qua hóa đơn không đủ dữ liệu: " + ", ".join(map(str, skipped)))
    return "\n".join(lines)
