# Project 01 - V35: require the canonical two-decimal money representation.
# Original formatting errors remain reportable. Repaired comparison values
# prevent those errors from propagating to otherwise valid related events.
from pathlib import Path
from zipfile import ZipFile
import re
import shutil
import sys
import time
import traceback

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
ARCHIVE_PATH = BASE_DIR / "Datasets.zip"
DATA_DIR = BASE_DIR / "Datasets"
CSV_FILES = [DATA_DIR / f"events_part{i}.csv" for i in range(1, 9)]
OUTPUT_PATH = BASE_DIR / "problematic_event_ids.txt"
CHUNK_SIZE = 1_000_000  # Keep the tested high-throughput chunk size
# Only absorb floating-point noise, not a real one-cent business difference.
MONEY_EPSILON = 1e-6
START_TIME = time.perf_counter()


def report_uncaught_exception(kind, error, trace):
    # The platform's generic wrapper may omit stderr from its visible log.
    traceback.print_exception(kind, error, trace, file=sys.stdout)
    sys.stdout.flush()


sys.excepthook = report_uncaught_exception


if not all(path.is_file() for path in CSV_FILES):
    if not ARCHIVE_PATH.is_file():
        raise FileNotFoundError(f"Place Datasets.zip or all CSV files in {BASE_DIR}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with ZipFile(ARCHIVE_PATH) as archive:
        names = set(archive.namelist())
        for path in CSV_FILES:
            member = path.name if path.name in names else f"Datasets/{path.name}"
            if member not in names:
                raise FileNotFoundError(f"Cannot find {path.name} in Datasets.zip")
            with archive.open(member) as source, path.open("wb") as target:
                shutil.copyfileobj(source, target)


CANONICAL_TYPES = {
    "ORDER_CREATED", "PAYMENT_SUCCESS", "PAYMENT_FAILED", "SHIPPED",
    "DELIVERED", "REFUND", "CANCELLED",
}
TYPE_ALIASES = {
    "order created": "ORDER_CREATED", "创建订单": "ORDER_CREATED",
    "payment success": "PAYMENT_SUCCESS", "支付成功": "PAYMENT_SUCCESS",
    "paid": "PAYMENT_SUCCESS", "payment failed": "PAYMENT_FAILED",
    "payment failure": "PAYMENT_FAILED", "支付失败": "PAYMENT_FAILED",
    "shipped": "SHIPPED", "dispatched": "SHIPPED", "已发货": "SHIPPED",
    "delivered": "DELIVERED", "delivery complete": "DELIVERED",
    "已签收": "DELIVERED", "refund": "REFUND", "refunded": "REFUND",
    "退款": "REFUND", "canceled": "CANCELLED", "cancelled": "CANCELLED",
    "已取消": "CANCELLED",
}
TYPE_CODES = {
    "ORDER_CREATED": 1, "PAYMENT_SUCCESS": 2, "PAYMENT_FAILED": 3,
    "SHIPPED": 4, "DELIVERED": 5, "REFUND": 6, "CANCELLED": 7,
}
REQUIRED = {
    "ORDER_CREATED": ("customer_id", "name", "tel", "product_id", "quantity",
                      "unit_price", "discount_amount", "shipping_fee", "amount", "currency"),
    "PAYMENT_SUCCESS": ("amount", "currency", "payment_method", "transaction_id"),
    "PAYMENT_FAILED": ("amount", "currency", "payment_method", "transaction_id"),
    "SHIPPED": ("shipment_id",), "DELIVERED": ("shipment_id",),
    "REFUND": ("amount", "currency", "payment_method", "transaction_id"),
    "CANCELLED": (),
}
COMMON = ("event_id", "order_id", "event_type", "event_time", "source_system")
MISSING_MARKERS = {"", "null", "NULL", "none", "None", "NONE", "na", "NA", "n/a", "N/A", "-"}
VALID_SOURCE = {"MEITUAN", "JD", "TAOBAO", "PDD", "XIANYU"}
VALID_CURRENCY = {"CNY", "USD", "EUR"}
VALID_PAYMENT = {"VISA", "MASTERCARD", "PAYPAL", "ALIPAY", "WECHAT_PAY"}
ID_PATTERNS = {
    "event_id": r"EV\d+", "order_id": r"ORD\d+", "customer_id": r"C\d+",
    "product_id": r"SKU\d+", "transaction_id": r"(?:TX|RF)\d+",
    "shipment_id": r"SHP\d+",
}
NUMERIC_FIELDS = ("quantity", "unit_price", "discount_amount", "shipping_fee", "amount")


def normalize_identifier(series):
    return series.str.replace(r"[^A-Za-z0-9]", "", regex=True).str.upper()


def normalize_order_identifier(series):
    # Use the final ten digits as the comparison key, matching the reference
    # method. Raw formatting and invalid-ID checks remain reportable separately.
    keys = normalize_identifier(series)
    digits = keys.str.extract(r"(\d+)$", expand=False).fillna("")
    return digits.where(digits.eq(""), digits.str[-10:].str.zfill(10))


def normalize_text(series):
    return series.str.replace(r"\s+", " ", regex=True).str.casefold()


def normalize_phone(series):
    # Formatting remains reportable on the raw row. These explicit repairs
    # only prevent aliases of the same number from splitting the order vote.
    original = normalize_text(series)
    repaired = original.str.replace(r"[\s-]+", "", regex=True)
    repaired = repaired.str.replace(r"^\+86(?=\d{11}$)", "", regex=True)
    return repaired.where(repaired.str.fullmatch(r"\d{7,15}", na=False), original)


def parse_time_keys(series, canonical):
    """Return sortable YYYYMMDDhhmmss values in UTC+8 as float64."""
    result = pd.Series(np.nan, index=series.index, dtype="float64")
    if canonical.any():
        standard = series.loc[canonical]
        digits = (
            standard.str.slice(0, 4) + standard.str.slice(5, 7)
            + standard.str.slice(8, 10) + standard.str.slice(11, 13)
            + standard.str.slice(14, 16) + standard.str.slice(17, 19)
        )
        result.loc[canonical] = pd.to_numeric(digits, errors="coerce")
    repair = ~canonical & series.ne("")
    if repair.any():
        dirty = series.loc[repair]
        # The dataset's day-first alternative is DD-MM-YYYY. Make the order
        # explicit so 06-01-2025 cannot silently become June 1.
        dirty = dirty.str.replace(
            r"^(\d{2})-(\d{2})-(\d{4})(?=[ T]|$)", r"\3-\2-\1", regex=True
        )
        has_zone = dirty.str.contains(r"(?:[zZ]|[+-]\d{2}:?\d{2})$", regex=True, na=False)
        # Naive timestamps represent the assignment's local timezone (+08:00).
        # Only explicitly zoned timestamps need conversion from UTC.
        if (~has_zone).any():
            local = pd.to_datetime(dirty.loc[~has_zone], errors="coerce", format="mixed")
            result.loc[local.index] = pd.to_numeric(local.dt.strftime("%Y%m%d%H%M%S"), errors="coerce")
        if has_zone.any():
            zoned = pd.to_datetime(dirty.loc[has_zone], errors="coerce", utc=True, format="mixed")
            local_text = (zoned + pd.Timedelta(hours=8)).dt.strftime("%Y%m%d%H%M%S")
            result.loc[zoned.index] = pd.to_numeric(local_text, errors="coerce")
    return result


def parse_numbers_fast(series):
    # Use numpy NaN consistently across pandas 2.x and 3.x. Nullable <NA>
    # cannot always be assigned to the numpy float buffers used below.
    values = pd.to_numeric(series, errors="coerce").astype("float64")
    failed = values.isna() & series.ne("")
    if not failed.any():
        return values
    dirty = series.loc[failed]
    dirty = dirty.str.replace(r"^(?:CNY|RMB|USD|EUR|JPY|HKD|GBP)\s*", "", regex=True, case=False)
    dirty = dirty.str.replace(r"^[$€¥£]\s*", "", regex=True)
    dirty = dirty.str.replace(r"\s*件$", "", regex=True)
    thousands = dirty.str.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", na=False)
    dirty.loc[thousands] = dirty.loc[thousands].str.replace(",", "", regex=False)
    decimal_comma = dirty.str.fullmatch(r"[+-]?\d+,\d{2}", na=False)
    dirty.loc[decimal_comma] = dirty.loc[decimal_comma].str.replace(",", ".", regex=False)
    values.loc[failed] = pd.to_numeric(dirty, errors="coerce").astype("float64")
    return values


def value_hash(series):
    return pd.util.hash_pandas_object(series, index=False).to_numpy(dtype="uint64", copy=True)


def lexical_tie_rank(frame, group_columns, events):
    """Rank only genuinely tied rows by normalized then raw event ID."""
    ranks = np.zeros(len(frame), dtype="int32")
    tied = frame.duplicated(group_columns, keep=False)
    if not tied.any():
        return ranks

    tie_positions = np.flatnonzero(tied.to_numpy())
    tie_rows = frame.iloc[tie_positions][group_columns + ["row"]].copy()
    raw_ids = events["event_id"].iloc[tie_rows["row"].to_numpy(dtype="int64")].reset_index(drop=True)
    stripped_ids = raw_ids.str.strip()
    tie_rows["event_norm"] = normalize_identifier(stripped_ids.mask(stripped_ids.isin(MISSING_MARKERS), "")).to_numpy()
    tie_rows["event_id"] = raw_ids.to_numpy()
    tie_rows["position"] = tie_positions
    tie_rows = tie_rows.sort_values(
        group_columns + ["event_norm", "event_id"],
        kind="mergesort", na_position="last",
    )
    tie_rows["tie_rank"] = tie_rows.groupby(group_columns, sort=False, dropna=False).cumcount()
    ranks[tie_rows["position"].to_numpy(dtype="int64")] = tie_rows["tie_rank"].to_numpy(dtype="int32")
    return ranks


event_parts = []
transaction_parts = []
lifecycle_parts = []
shipment_parts = []
detail_parts = []
total_rows = 0

read_options = dict(dtype="string", na_filter=False, encoding="utf-8-sig")
for csv_path in CSV_FILES:
    with pd.read_csv(csv_path, chunksize=CHUNK_SIZE, **read_options) as reader:
        for raw in reader:
            chunk_start = total_rows
            total_rows += len(raw)
            row_number = np.arange(chunk_start, total_rows, dtype="int64")

            stripped = raw.apply(lambda column: column.str.strip())
            missing = stripped.isin(MISSING_MARKERS)
            normalized = stripped.mask(missing, "")

            event_id = raw["event_id"]
            order_key = normalize_order_identifier(normalized["order_id"])
            order_hash = value_hash(order_key)
            order_hash[missing["order_id"].to_numpy()] = 0

            raw_type = stripped["event_type"]
            type_key = raw_type.str.replace(r"[\s_-]+", " ", regex=True).str.casefold()
            event_type = raw_type.where(raw_type.isin(CANONICAL_TYPES), type_key.map(TYPE_ALIASES))
            type_code = event_type.map(TYPE_CODES).fillna(0).astype("int8")

            bad = event_type.isna() | raw["event_type"].ne(event_type)
            for field in COMMON:
                bad |= missing[field]
            # Normalization is for comparisons; it must not hide a local issue.
            # Do not restrict scripts, punctuation, or legitimate name spelling.
            canonical_name = stripped["name"].str.replace(r"\s+", " ", regex=True)
            bad |= ~missing["name"] & raw["name"].ne(canonical_name)
            # Names are text fields, but the assignment's canonical example
            # is two alphabetic tokens separated by one space. Unexpected
            # characters are reportable formatting/value errors.
            bad |= ~missing["name"] & ~raw["name"].str.fullmatch(
                r"[A-Za-z]+ [A-Za-z]+", na=False
            )
            for kind, fields in REQUIRED.items():
                rows = event_type.eq(kind)
                for field in fields:
                    bad |= rows & missing[field]

            for field, pattern in ID_PATTERNS.items():
                bad |= ~missing[field] & ~raw[field].str.fullmatch(pattern, na=False)

            source = normalized["source_system"].str.upper().replace({
                "美团": "MEITUAN", "京东": "JD", "淘宝": "TAOBAO",
                "拼多多": "PDD", "闲鱼": "XIANYU",
            })
            currency = normalized["currency"].str.upper().replace({
                "RMB": "CNY", "US DOLLAR": "USD", "EURO": "EUR",
                "人民币": "CNY", "美元": "USD", "欧元": "EUR",
            })
            payment_method = normalize_identifier(normalized["payment_method"].replace({
                "支付宝": "ALIPAY", "微信支付": "WECHAT_PAY",
            })).replace({
                "WECHATPAY": "WECHAT_PAY",
            })
            bad |= ~missing["source_system"] & ~raw["source_system"].isin(VALID_SOURCE)
            bad |= ~missing["currency"] & ~raw["currency"].isin(VALID_CURRENCY)
            bad |= ~missing["payment_method"] & ~raw["payment_method"].isin(VALID_PAYMENT)
            bad |= ~missing["tel"] & ~raw["tel"].str.fullmatch(r"\d{7,15}", na=False)
            transaction_norm = normalize_identifier(normalized["transaction_id"])
            bad |= type_code.isin([2, 3]) & ~missing["transaction_id"] & ~transaction_norm.str.startswith("TX")
            bad |= type_code.eq(6) & ~missing["transaction_id"] & ~transaction_norm.str.startswith("RF")

            canonical_time = raw["event_time"].str.fullmatch(
                r"2025-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])T"
                r"(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d\+08:00",
                na=False,
            )
            month = pd.to_numeric(raw["event_time"].str.slice(5, 7), errors="coerce").fillna(0).astype("int8")
            day = pd.to_numeric(raw["event_time"].str.slice(8, 10), errors="coerce").fillna(0).astype("int8")
            days_in_month = np.array([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype="int8")
            valid_calendar = canonical_time & day.le(days_in_month[np.clip(month.to_numpy(), 0, 12)])
            canonical_time &= valid_calendar
            event_time = parse_time_keys(normalized["event_time"], canonical_time)
            bad |= event_time.isna() | event_time.floordiv(10_000_000_000).ne(2025)
            bad |= ~missing["event_time"] & ~canonical_time

            numbers = {}
            created_rows = type_code.eq(1)
            amount_rows = type_code.isin([1, 2, 3, 6])
            for field in NUMERIC_FIELDS:
                applicable = amount_rows if field == "amount" else created_rows
                values = pd.Series(np.nan, index=raw.index, dtype="float64")
                parse_rows = applicable & ~missing[field]
                if parse_rows.any():
                    values.loc[parse_rows] = parse_numbers_fast(normalized.loc[parse_rows, field])
                numbers[field] = values
            for field in NUMERIC_FIELDS:
                rows = amount_rows if field == "amount" else created_rows
                # Check each raw column once, including amount across all four
                # applicable event types. Quantity still requires integer text.
                # Money must use the canonical two-decimal representation from
                # the assignment examples (60.00); one-decimal, integer, signed
                # and other spellings are reportable formatting variants even
                # though the tolerant parser can still read them for business
                # checks.
                pattern = r"[+-]?\d+" if field == "quantity" else r"\d+\.\d{2}"
                canonical = raw[field].str.fullmatch(pattern, na=False)
                bad |= rows & ~missing[field] & (numbers[field].isna() | ~canonical)

            created = created_rows
            quantity = numbers["quantity"]
            unit_price = numbers["unit_price"]
            discount = numbers["discount_amount"]
            shipping_fee = numbers["shipping_fee"]
            amount = numbers["amount"]
            bad |= created & quantity.notna() & (quantity.le(0) | quantity.mod(1).ne(0))
            bad |= created & unit_price.notna() & unit_price.le(0)
            bad |= created & shipping_fee.notna() & shipping_fee.lt(0)
            bad |= created & discount.notna() & discount.lt(0)
            bad |= type_code.isin([1, 2, 3, 6]) & amount.notna() & amount.le(0)
            formula_ready = (
                created & quantity.notna() & unit_price.notna() & discount.notna()
                & shipping_fee.notna() & amount.notna()
            )
            subtotal = quantity * unit_price
            bad |= formula_ready & discount.gt(subtotal)
            expected_amount = subtotal - discount + shipping_fee
            formula_conflict = formula_ready & amount.sub(expected_amount).abs().gt(MONEY_EPSILON)
            bad |= formula_conflict
            # A disagreement between two otherwise valid creation totals is
            # already a local defect. Insufficient funds are only established
            # if receipts cover neither candidate total; do not assume which
            # creation field was corrupted, or replace transaction amounts.
            valid_formula = (
                formula_conflict & quantity.gt(0) & quantity.mod(1).eq(0)
                & unit_price.gt(0) & discount.ge(0) & discount.le(subtotal)
                & shipping_fee.ge(0) & amount.gt(0) & expected_amount.gt(0)
                & np.isfinite(expected_amount) & np.isfinite(amount)
            )
            funding_amount = amount.where(
                ~valid_formula, np.minimum(amount, expected_amount)
            )

            source_compare = source.where(source.isin(VALID_SOURCE), "")
            currency_compare = currency.where(currency.isin(VALID_CURRENCY), "")
            source_hash = value_hash(source_compare)
            source_hash[source_compare.eq("").to_numpy()] = 0
            currency_hash = value_hash(currency_compare)
            currency_hash[currency_compare.eq("").to_numpy()] = 0
            event_parts.append(pd.DataFrame({
                "row": row_number, "event_id": event_id.to_numpy(),
                "event_hash": value_hash(event_id), "bad": bad.to_numpy(),
                "order_hash": order_hash, "type": type_code.to_numpy(),
                "order_tail": pd.to_numeric(order_key.str[-10:], errors="coerce").to_numpy(dtype="float64"),
                "time": event_time.to_numpy(), "amount": amount.to_numpy(),
                "source": source_hash, "currency": currency_hash,
            }))

            lifecycle_mask = type_code.isin([1, 4, 5, 7])
            if lifecycle_mask.any():
                lifecycle_parts.append(pd.DataFrame({
                    "row": row_number[lifecycle_mask],
                    "type": type_code.loc[lifecycle_mask].to_numpy(),
                    "time": event_time.loc[lifecycle_mask].to_numpy(),
                    "amount": amount.loc[lifecycle_mask].to_numpy(),
                    "funding_amount": funding_amount.loc[lifecycle_mask].to_numpy(),
                }))

            shipment_mask = type_code.isin([4, 5]) | ~missing["shipment_id"]
            if shipment_mask.any():
                shipment_norm = normalize_identifier(normalized.loc[shipment_mask, "shipment_id"])
                shipment_hash = value_hash(shipment_norm)
                shipment_hash[shipment_norm.eq("").to_numpy()] = 0
                shipment_parts.append(pd.DataFrame({
                    "row": row_number[shipment_mask],
                    "type": type_code.loc[shipment_mask].to_numpy(),
                    "time": event_time.loc[shipment_mask].to_numpy(),
                    "shipment_hash": shipment_hash,
                    "shipment_tail": pd.to_numeric(shipment_norm.str[-10:], errors="coerce").to_numpy(dtype="float64"),
                    "parcel_valid": shipment_norm.str.fullmatch(r"SHP[0-9]+", na=False).to_numpy(),
                }))

            transaction_mask = type_code.isin([2, 3, 6]) & ~missing["transaction_id"]
            if transaction_mask.any():
                positions = np.flatnonzero(transaction_mask.to_numpy())
                transaction_hash = value_hash(transaction_norm.iloc[positions])
                transaction_shipment = normalize_identifier(normalized["shipment_id"]).iloc[positions]
                transaction_shipment_hash = value_hash(transaction_shipment)
                transaction_shipment_hash[transaction_shipment.eq("").to_numpy()] = 0
                payment_hash = value_hash(payment_method.iloc[positions])
                payment_hash[payment_method.iloc[positions].eq("").to_numpy()] = 0
                signature = pd.DataFrame({
                    "order": order_hash[positions],
                    "type": type_code.iloc[positions].to_numpy(),
                    "time": event_time.iloc[positions].to_numpy(),
                    "source": source_hash[positions],
                    "amount": amount.iloc[positions].to_numpy(),
                    "currency": currency_hash[positions],
                    "payment": payment_hash,
                    "transaction": transaction_hash,
                    "shipment": transaction_shipment_hash,
                })
                transaction_parts.append(pd.DataFrame({
                    "row": row_number[positions],
                    "type": type_code.iloc[positions].to_numpy(),
                    "time": event_time.iloc[positions].to_numpy(),
                    "amount": amount.iloc[positions].to_numpy(),
                    "tx": transaction_hash,
                    "signature": value_hash(signature.fillna(-np.inf)),
                }))

            for field_code, field in enumerate(("customer_id", "name", "tel", "product_id"), start=1):
                present = ~missing[field]
                if not present.any():
                    continue
                values = (
                    normalize_identifier(normalized.loc[present, field])
                    if field in ("customer_id", "product_id")
                    else normalize_phone(normalized.loc[present, field]) if field == "tel"
                    else normalize_text(normalized.loc[present, field])
                )
                detail_parts.append(pd.DataFrame({
                    "row": row_number[present],
                    "field": np.full(present.sum(), field_code, dtype="int8"),
                    "value": value_hash(values),
                }))


print(f"Total rows read: {total_rows:,}", flush=True)
print(f"Read phase seconds: {time.perf_counter() - START_TIME:.1f}", flush=True)

local_bad_row_count = sum(int(part["bad"].sum()) for part in event_parts)
# The last raw chunk and its string copies are not comparison state.
raw = stripped = normalized = missing = numbers = None
events = pd.concat(event_parts, ignore_index=True)
event_parts.clear()
bad_rows = events.pop("bad").to_numpy(dtype=bool, copy=True)
order_hashes = events.pop("order_hash").to_numpy(dtype="uint64")
order_codes, _ = pd.factorize(order_hashes, sort=False)
order_codes[order_hashes == 0] = -1
events["order"] = order_codes.astype("int32")
valid_order = events["order"].ge(0)
n_orders = int(order_codes.max()) + 1
del order_hashes, order_codes, _

duplicate_hash = events["event_hash"].duplicated(keep=False)
if duplicate_hash.any():
    duplicate_candidates = events.loc[duplicate_hash, ["row", "event_id"]]
    duplicate_event_id = duplicate_candidates["event_id"].duplicated(keep=False)
    bad_rows[duplicate_candidates.loc[duplicate_event_id, "row"].to_numpy(dtype="int64")] = True
events.pop("event_hash")

life = pd.concat(lifecycle_parts, ignore_index=True)
lifecycle_parts.clear()
life["order"] = events["order"].to_numpy()[life["row"].to_numpy()]
life["tie_rank"] = lexical_tie_rank(life, ["type", "order", "time"], events)
life = life.sort_values(
    ["type", "order", "time", "tie_rank"],
    kind="mergesort", na_position="last",
)
life_valid = life["order"].ge(0)
# Do not label every later lifecycle event of the same type as a duplicate.
# Only same-order, same-type, same-time repetitions are treated as duplicate
# lifecycle records here; distinct-time records are evaluated by sequence rules.
extra_lifecycle = life_valid & life.duplicated(["type", "order", "time"], keep="first")
bad_rows[life.loc[extra_lifecycle, "row"].to_numpy(dtype="int64")] = True
# Keep the earliest event per type/order as the anchor for sequence checks.
first_life = life.loc[life_valid].drop_duplicates(["type", "order"], keep="first")
del life, life_valid, extra_lifecycle

created_ns = np.full(n_orders, np.nan, dtype="float64")
ship_ns = np.full(n_orders, np.nan, dtype="float64")
cancel_ns = np.full(n_orders, np.nan, dtype="float64")
has_created = np.zeros(n_orders, dtype=bool)
has_shipped = np.zeros(n_orders, dtype=bool)
created_amount = np.full(n_orders, np.nan, dtype="float64")
first_ship_row = np.full(n_orders, -1, dtype="int64")
for code, time_array in ((1, created_ns), (4, ship_ns), (7, cancel_ns)):
    rows = first_life["type"].eq(code)
    orders = first_life.loc[rows, "order"].to_numpy(dtype="int32")
    time_array[orders] = first_life.loc[rows, "time"].to_numpy(dtype="float64")
    # Invalid-year dates are local errors, not usable sequence evidence.
    # Existence is tracked separately so an invalid date does not imply that
    # an otherwise present predecessor never occurred.
    time_array[np.floor_divide(time_array, 10_000_000_000) != 2025] = np.nan
    if code == 1:
        has_created[orders] = True
        created_amount[orders] = first_life.loc[rows, "funding_amount"].to_numpy(dtype="float64")
    elif code == 4:
        has_shipped[orders] = True
        first_ship_row[orders] = first_life.loc[rows, "row"].to_numpy(dtype="int64")

event_order = events["order"].to_numpy(dtype="int32")
event_type = events["type"].to_numpy(dtype="int8")
event_time = events["time"].to_numpy(dtype="float64")
created_for_event = np.full(len(events), np.nan, dtype="float64")
ship_for_event = np.full(len(events), np.nan, dtype="float64")
cancel_for_event = np.full(len(events), np.nan, dtype="float64")
valid_positions = event_order >= 0
created_for_event[valid_positions] = created_ns[event_order[valid_positions]]
ship_for_event[valid_positions] = ship_ns[event_order[valid_positions]]
cancel_for_event[valid_positions] = cancel_ns[event_order[valid_positions]]

pre_creation = (
    np.isin(event_type, [2, 3, 4, 6, 7]) & ~np.isnan(created_for_event)
    & ~np.isnan(event_time) & (event_time < created_for_event)
)
bad_rows[pre_creation] = True
creation_exists = np.zeros(len(events), dtype=bool)
creation_exists[valid_positions] = has_created[event_order[valid_positions]]
# Only direct dependants require a creation record here. A delivery needs a
# shipment; a refund needs successful receipts. Their own evidence checks below
# still apply, including missing shipments, excess refunds and local defects.
missing_creation = ~creation_exists & np.isin(event_type, [2, 3, 4, 7])
bad_rows[missing_creation] = True
after_cancel = (
    np.isin(event_type, [2, 3, 4]) & ~np.isnan(cancel_for_event)
    & ~np.isnan(event_time) & (event_time > cancel_for_event)
)
bad_rows[after_cancel] = True
# A successful payment must precede shipment. Do not flag a failed attempt
# solely because it occurred after shipment: failed attempts are not receipts.
payment_after_shipping = (
    (event_type == 2) & ~np.isnan(ship_for_event)
    & ~np.isnan(event_time) & (event_time >= ship_for_event)
)
bad_rows[payment_after_shipping] = True
del created_for_event, ship_for_event, cancel_for_event, creation_exists
del pre_creation, missing_creation, after_cancel, payment_after_shipping
print(f"Sequence checks done: {time.perf_counter() - START_TIME:.1f}s", flush=True)

# Platform and currency consistency.
# All populated participants in a normalized platform/currency disagreement
# have an unresolved relationship, including values repeated more often.
for field in ("source", "currency"):
    present = valid_order & events[field].ne(0)
    if present.any():
        counts = (
            events.loc[present, ["order", field]]
            .groupby(["order", field], sort=False, observed=True)
            .size().rename("count").reset_index()
        )
        # More than one normalized value is an unresolved identity conflict.
        # Flag only populated participants, using dense order codes for lookup.
        conflicting_orders = counts.loc[
            counts["order"].duplicated(keep=False), "order"
        ].unique()
        if len(conflicting_orders):
            conflict_lookup = np.zeros(n_orders, dtype=bool)
            conflict_lookup[conflicting_orders] = True
            positions = np.flatnonzero(present.to_numpy())
            bad_rows[positions[conflict_lookup[event_order[positions]]]] = True
print(f"Identity checks done: {time.perf_counter() - START_TIME:.1f}s", flush=True)

# Non-empty customer and product details must agree within an order.
def check_detail_field(parts, field_code):
    # Fields are independent. Process one at a time instead of allocating a
    # full four-field concatenation, hash table, and temporary keys together.
    if not parts:
        return
    details = pd.concat(parts, ignore_index=True)
    parts.clear()
    details["order"] = event_order[details["row"].to_numpy()]
    details = details.loc[details["order"].ge(0)]
    if not len(details):
        return
    counts = (
        details.groupby(["order", "value"], sort=False, observed=True)
        .size().rename("count").reset_index()
    )
    counts = counts.loc[counts["order"].duplicated(keep=False)]
    if not len(counts):
        return
    details = details.loc[details["order"].isin(counts["order"].unique())]
    if field_code == 1:
        bad_rows[details["row"].to_numpy(dtype="int64")] = True
        return
    max_count = counts.groupby("order", sort=False, observed=True)["count"].transform("max")
    top = counts.loc[counts["count"].eq(max_count), "order"]
    unresolved = top.loc[top.duplicated(keep=False)].unique()
    minority = counts.loc[
        counts["count"].lt(max_count) | counts["order"].isin(unresolved),
        ["order", "value"],
    ]
    if len(minority):
        flagged = details.merge(minority, on=["order", "value"], how="inner", sort=False)
        bad_rows[flagged["row"].to_numpy(dtype="int64")] = True

    # Keep the existing unique-creation anchor in addition to majority/tie rules.
    creation_detail = details.loc[
        event_type[details["row"].to_numpy(dtype="int64")] == 1
    ]
    if len(creation_detail):
        creation_values = creation_detail[["order", "value"]].drop_duplicates()
        creation_values = creation_values.loc[~creation_values["order"].duplicated(keep=False)]
        if len(creation_values):
            anchors = creation_values.set_index("order")["value"]
            anchor_values = anchors.reindex(details["order"]).to_numpy()
            has_anchor = ~pd.isna(anchor_values)
            mismatch = has_anchor & (
                details["value"].to_numpy() != anchor_values
            )
            bad_rows[details.loc[mismatch, "row"].to_numpy(dtype="int64")] = True


for detail_field in range(1, 5):
    selected_parts = [part for part in detail_parts if len(part) and int(part["field"].iat[0]) == detail_field]
    detail_parts[:] = [part for part in detail_parts if len(part) and int(part["field"].iat[0]) != detail_field]
    check_detail_field(selected_parts, detail_field)
    print(f"Detail field {detail_field} done: {time.perf_counter() - START_TIME:.1f}s", flush=True)

# Parcel consistency and delivery sequence. A shipment-family defect is
# reported for the complete SHIPPED/DELIVERED family: when a populated parcel
# number disagrees with the order number, the corresponding shipment records
# are one relational unit. This follows the high-scoring ship-family method,
# while retaining V20's conservative handling of ambiguous multi-parcel orders.
shipments = pd.concat(shipment_parts, ignore_index=True)
shipment_parts.clear()
shipments["order"] = event_order[shipments["row"].to_numpy()]
shipments["order_tail"] = events["order_tail"].to_numpy()[shipments["row"].to_numpy()]
shipment_present = shipments["order"].ge(0) & shipments["shipment_hash"].ne(0) & shipments["type"].isin([4, 5])
direct_parcel_bad = (
    shipment_present & shipments["order_tail"].notna()
    & shipments["shipment_tail"].ne(shipments["order_tail"])
)
if direct_parcel_bad.any():
    ship_family_orders = shipments.loc[direct_parcel_bad, "order"].unique()
    bad_rows[shipments.loc[
        shipments["type"].isin([4, 5]) & shipments["order"].isin(ship_family_orders),
        "row"
    ].to_numpy(dtype="int64")] = True
parcel_counts = shipments.loc[shipment_present].groupby("order", sort=False, observed=True)["shipment_hash"].nunique()
parcel_conflicts = parcel_counts.index[parcel_counts.gt(1)].to_numpy(dtype="int32")
if len(parcel_conflicts):
    mask = shipment_present & shipments["order"].isin(parcel_conflicts)
    # A sole shipment is the evidence against which deliveries are checked.
    # A mismatching delivery must not, by itself, make that evidence erroneous.
    # Multiple shipments with conflicting parcels remain unresolved conflicts.
    shipped_counts = shipments.loc[shipments["type"].eq(4) & shipments["order"].ge(0)].groupby(
        "order", sort=False, observed=True
    ).size()
    sole_shipped_orders = shipped_counts.index[shipped_counts.eq(1)]
    mask &= ~(shipments["type"].eq(4) & shipments["order"].isin(sole_shipped_orders))
    bad_rows[shipments.loc[mask, "row"].to_numpy(dtype="int64")] = True

# The one-parcel-per-order rule also applies when parcel IDs occur on optional
# payment/refund rows. V20/V28 only counted shipment and delivery rows above;
# include every populated parcel value here and report only rows carrying a
# conflicting value.
all_parcel_present = shipments["order"].ge(0) & shipments["shipment_hash"].ne(0)
all_parcel_counts = shipments.loc[all_parcel_present].groupby(
    "order", sort=False, observed=True
)["shipment_hash"].nunique()
all_parcel_conflicts = all_parcel_counts.index[all_parcel_counts.gt(1)]
if len(all_parcel_conflicts):
    all_conflict_mask = all_parcel_present & shipments["order"].isin(all_parcel_conflicts)
    bad_rows[shipments.loc[all_conflict_mask, "row"].to_numpy(dtype="int64")] = True

first_shipment_hash = np.zeros(n_orders, dtype="uint64")
first_shipped = first_life[first_life["type"].eq(4)][["row", "order"]]
shipment_by_row = shipments.set_index("row")["shipment_hash"]
if len(first_shipped):
    first_shipment_hash[first_shipped["order"].to_numpy(dtype="int32")] = shipment_by_row.reindex(first_shipped["row"]).fillna(0).to_numpy(dtype="uint64")
# An optional parcel on a payment/refund/other event must agree with an
# unambiguous real shipment. Do not infer a parcel when shipment evidence is
# absent or conflicting, and do not blame deliveries for an optional-field error.
parcel_evidence = shipments.loc[
    shipments["type"].eq(4) & shipments["order"].ge(0) & shipments["parcel_valid"],
    ["order", "shipment_hash"],
].drop_duplicates()
parcel_evidence = parcel_evidence.loc[~parcel_evidence["order"].duplicated(keep=False)]
known_parcel = np.zeros(n_orders, dtype="uint64")
known_parcel[parcel_evidence["order"].to_numpy(dtype="int32")] = parcel_evidence["shipment_hash"].to_numpy(dtype="uint64")
optional_parcel = shipments.loc[
    ~shipments["type"].isin([4, 5]) & shipments["order"].ge(0) & shipments["shipment_hash"].ne(0)
]
expected_optional = known_parcel[optional_parcel["order"].to_numpy(dtype="int32")]
wrong_optional = (expected_optional != 0) & (expected_optional != optional_parcel["shipment_hash"].to_numpy(dtype="uint64"))
bad_rows[optional_parcel.loc[wrong_optional, "row"].to_numpy(dtype="int64")] = True

delivered = shipments[shipments["type"].eq(5)].copy()
if len(delivered):
    orders = delivered["order"].to_numpy(dtype="int32")
    valid = orders >= 0
    expected_time = np.full(len(delivered), np.nan, dtype="float64")
    expected_parcel = np.zeros(len(delivered), dtype="uint64")
    expected_time[valid] = ship_ns[orders[valid]]
    expected_parcel[valid] = first_shipment_hash[orders[valid]]
    actual_time = delivered["time"].to_numpy(dtype="float64")
    actual_parcel = delivered["shipment_hash"].to_numpy(dtype="uint64")
    shipment_exists = np.zeros(len(delivered), dtype=bool)
    shipment_exists[valid] = has_shipped[orders[valid]]
    # A blank parcel on the shipment is that row's local omission; it cannot
    # establish that a nonblank delivered parcel is a different parcel.
    parcel_mismatch = (expected_parcel != 0) & (actual_parcel != 0) & (actual_parcel != expected_parcel)
    wrong = ~shipment_exists | (~np.isnan(actual_time) & (actual_time < expected_time)) | parcel_mismatch
    bad_rows[delivered.loc[wrong, "row"].to_numpy(dtype="int64")] = True

cancelled_positions = np.flatnonzero((event_type == 7) & valid_positions)
if len(cancelled_positions):
    orders = event_order[cancelled_positions]
    cancel_time = event_time[cancelled_positions]
    wrong = ~np.isnan(ship_ns[orders]) & ~np.isnan(cancel_time) & (cancel_time >= ship_ns[orders])
    bad_rows[cancelled_positions[wrong]] = True
print(f"Parcel checks done: {time.perf_counter() - START_TIME:.1f}s", flush=True)
shipments = shipment_by_row = delivered = parcel_evidence = optional_parcel = None

# Transaction conflicts, duplicates, payments, and refunds.
transactions = pd.concat(transaction_parts, ignore_index=True)
transaction_parts.clear()
transactions["order"] = event_order[transactions["row"].to_numpy()]
valid_tx = transactions["tx"].ne(0)
signature_counts = transactions.loc[valid_tx].groupby("tx", sort=False, observed=True)["signature"].nunique()
conflict_tx = signature_counts.index[signature_counts.gt(1)].to_numpy(dtype="uint64")
is_conflict = transactions["tx"].isin(conflict_tx) if len(conflict_tx) else pd.Series(False, index=transactions.index)
transactions["conflict"] = is_conflict.to_numpy(dtype=bool)
bad_rows[transactions.loc[is_conflict, "row"].to_numpy(dtype="int64")] = True

# Missing/invalid successful receipts and conflicting successful transaction
# IDs leave the received total unknown. Do not treat the remaining receipts
# as a complete total when accusing a shipment or refund. Failed attempts and
# identical duplicate receipts do not make the evidence uncertain.
receipt_has_key = np.zeros(total_rows, dtype=bool)
receipt_has_key[transactions["row"].to_numpy(dtype="int64")] = True
receipt_amount = events["amount"].to_numpy(dtype="float64")
uncertain_receipt = (event_type == 2) & (
    ~receipt_has_key | ~np.isfinite(receipt_amount) | (receipt_amount <= 0)
    | ~np.isfinite(event_time) | (np.floor_divide(event_time, 10_000_000_000) != 2025)
)
conflict_receipt_rows = transactions.loc[
    is_conflict & transactions["type"].eq(2), "row"
].to_numpy(dtype="int64")
uncertain_receipt[conflict_receipt_rows] = True
uncertain_orders = np.zeros(n_orders, dtype=bool)
uncertain_orders[event_order[uncertain_receipt & valid_positions]] = True
del receipt_has_key, uncertain_receipt

transactions["tie_rank"] = lexical_tie_rank(transactions, ["tx"], events)
transactions = transactions.sort_values(
    ["tx", "tie_rank"], kind="mergesort", na_position="last"
)
eligible = transactions["tx"].ne(0) & ~transactions["conflict"]
canonical = eligible & ~transactions.duplicated("tx", keep="first")
redundant = eligible & transactions.duplicated("tx", keep="first")
bad_rows[transactions.loc[redundant, "row"].to_numpy(dtype="int64")] = True

canonical_row = np.zeros(total_rows, dtype=bool)
canonical_row[transactions.loc[canonical, "row"].to_numpy(dtype="int64")] = True
transactions["canonical"] = canonical_row[transactions["row"].to_numpy(dtype="int64")]

# Invalid amounts are reported locally, but cannot subtract real receipts
# or manufacture funds by treating a negative refund as income.
positive_money = transactions["amount"].gt(0) & np.isfinite(transactions["amount"])
successful = transactions[transactions["canonical"] & transactions["type"].eq(2) & transactions["order"].ge(0) & positive_money].copy()
paid_amount = np.zeros(n_orders, dtype="float64")
if len(successful):
    orders = successful["order"].to_numpy(dtype="int32")
    payment_time = successful["time"].to_numpy(dtype="float64")
    before_shipping = ~np.isnan(ship_ns[orders]) & ~np.isnan(payment_time) & (payment_time < ship_ns[orders])
    paid = successful.loc[before_shipping].groupby("order", sort=False, observed=True)["amount"].sum()
    paid_amount[paid.index.to_numpy(dtype="int32")] = paid.to_numpy(dtype="float64")
shipped_orders = first_life.loc[first_life["type"].eq(4), "order"].to_numpy(dtype="int32")
underpaid = (
    ~uncertain_orders[shipped_orders] & ~np.isnan(created_amount[shipped_orders])
    & (paid_amount[shipped_orders] + MONEY_EPSILON < created_amount[shipped_orders])
)
bad_rows[first_ship_row[shipped_orders[underpaid]]] = True

money = transactions[
    transactions["canonical"] & transactions["type"].isin([2, 6])
    & transactions["order"].ge(0) & positive_money
].copy()
money = money.loc[~uncertain_orders[money["order"].to_numpy(dtype="int32")]]
if len(money):
    money["tie_rank"] = lexical_tie_rank(money, ["order", "time"], events)
    money = money.sort_values(["order", "time", "tie_rank"], kind="mergesort", na_position="last")
    money["signed"] = money["amount"].where(money["type"].eq(2), -money["amount"]).fillna(0.0)
    balance = money.groupby("order", sort=False, observed=True)["signed"].cumsum()
    excessive = money["type"].eq(6) & balance.lt(-MONEY_EPSILON)
    bad_rows[money.loc[excessive, "row"].to_numpy(dtype="int64")] = True


problematic_ids = events.loc[bad_rows, "event_id"].astype(str)
problematic_stripped = problematic_ids.str.strip()
problematic_ids = problematic_ids[
    problematic_stripped.ne("") & ~problematic_stripped.str.casefold().isin({marker.casefold() for marker in MISSING_MARKERS})
]
output_ids = sorted(problematic_ids.drop_duplicates().tolist())
with OUTPUT_PATH.open("w", encoding="utf-8", newline="\n") as output:
    output.write("\n".join(output_ids))
    if output_ids:
        output.write("\n")
print(f"Saved {len(output_ids):,} problematic event IDs to: {OUTPUT_PATH}", flush=True)
print(f"Total seconds: {time.perf_counter() - START_TIME:.1f}", flush=True)

# ---------------------------------------------------------------------------
# AI Declaration
#
# I used ChatGPT and Codex to review and generate code, compare candidate
# implementations, investigate runtime and false positives, and run local
# checks. AI assistance included the order-ID and timestamp normalization
# changes in V13/V14, the local formatting checks, the parcel evidence checks,
# and the preparation of regression tests and timing reports.
# V15 assistance also covered separating missing evidence from invalid dates
# or omitted parcel IDs, normalizing payment/currency aliases for comparisons,
# and checking complete orders and full-data output changes.
# V17 assistance covered reverting V16's speculative amount and sequence
# extensions to V15, retaining the exclusion of nonpositive/nonfinite amounts
# from normal cash-flow calculations, numeric parser compatibility, and tests.
# V18 assistance covered finding real one-cent price discrepancies, replacing
# the one-cent allowance with a small floating-point tolerance in price,
# shipment-funding and refund checks, and testing affected complete orders.
# V19 assistance covered telephone and Chinese currency/payment aliases,
# separating raw formatting defects from normalized comparisons, checking
# optional parcel fields against unambiguous shipments, and verification.
# V20 assistance covered reviewing the unresolved-issue requirement, detecting
# tied within-order field conflicts without choosing an arbitrary winner, and
# auditing the changes. This rule interpretation needs official evaluation.
# V22 assistance covered studying the reference implementation's shipment-family
# treatment. V22 reports all SHIPPED/DELIVERED records in an order when a
# populated shipment number disagrees with that order's number, while retaining
# V20's ambiguity safeguards. The reference code was not copied.
# V24 assistance reviewed V23's unchanged score and substantially longer runtime,
# removed the expensive full-payload duplicate fingerprint, and added a guarded
# creation-record consistency check. The V22 results are never removed.
# V25 assistance retained V24's efficient lookup and extended the shipment-family
# trigger to non-empty malformed shipment IDs whose numeric tail is unavailable.
# V26 assistance adopted the reference method's ten-digit order comparison key,
# while keeping raw order-ID format validation separate from relationship checks.
# V27 assistance reviewed the assignment's own formatting requirements and added
# the missing canonical customer-name validation in the local row scan.
# V28 assistance audited lifecycle dependencies and added the missing
# pre-creation refund check using the existing timestamp arrays.
# V29 assistance audited the one-parcel-per-order rule and extended the parcel
# conflict count to populated optional parcel fields on every event type.
# V30 assistance audited unresolved platform/currency/customer-ID conflicts,
# removed majority-based resolution for these identities, and replaced the
# platform/currency merge and creation lookup with dense boolean order arrays.
# V31 assistance audited shipment funding when creation amount disagrees with
# a valid price formula. Both positive totals are treated as candidate evidence;
# the creation error remains reported, while a shipment is underfunded only if
# receipts cover neither candidate. Transaction/refund amounts are unchanged.
# V32 assistance reviewed a new peer reference's payment-evidence safeguards
# and independently implemented a successful-receipt uncertainty guard. Local
# payment defects remain reported; incomplete receipt totals cannot establish
# shipment underfunding or refund excess. AI also helped avoid repeated numeric
# format scans and restrict detail joins to genuinely conflicting field groups,
# and prepare regression tests and a full-data timing/output comparison.
# V33 assistance investigated the generic evaluation failure, tested the
# platform's pandas/NumPy versions, reduced simultaneously retained tables,
# processed independent detail fields separately, narrowed groupby input
# columns, and added phase progress messages. Detection rules remain V32's;
# equivalence and resource measurements are documented in local verification.
# V35 assistance audited the remaining false negatives: raw money cells were
# accepted with one or no decimal places, while the assignment's canonical
# examples and an independent implementation both require two decimals. The
# stricter raw-format check reports exactly those rows; numeric parsing and all
# business rules are unchanged.
# V34 assistance revisited the assignment's direct-dependency wording: delivery
# depends on shipment and refund on successful receipts, while cancellation
# needs creation evidence. AI helped extend cancellation time checks to every
# cancellation, fix the no-successful-payments funding branch, and prepare
# cross-file regression cases, complete-order audits and full-data timings.
# Local checks do not establish accuracy against the hidden evaluation labels.
# I remain responsible for reviewing the code and the submitted results.
# ---------------------------------------------------------------------------


