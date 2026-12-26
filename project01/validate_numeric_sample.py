
import ast
import pathlib
import re
from decimal import Decimal, InvalidOperation

import pandas as pd


FOLDER = pathlib.Path(r"D:\7201\mini project")
TEST_FILE = FOLDER / "test_event_types.py"
SAMPLE_FILE = FOLDER / "project_01_1pct.csv"


def parse_numeric(raw_value):
    if raw_value is None:
        return None

    value = str(raw_value).strip()
    if not value:
        return None

    # 数量单位
    match = re.fullmatch(r"(\d+)\s*件", value)
    if match:
        return Decimal(match.group(1))

    # 常见货币代码和符号
    value = re.sub(
        r"^(CNY|RMB|USD|EUR)\s*",
        "",
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(r"^\$\s*", "", value)

    # 标准数字，包括负数
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", value):
        try:
            return Decimal(value)
        except InvalidOperation:
            return None

    # 逗号小数，例如 17,99
    if re.fullmatch(r"[+-]?\d+,\d{2}", value):
        try:
            return Decimal(value.replace(",", "."))
        except InvalidOperation:
            return None

    return None


# 从已有测试脚本中读取事件类型标准化函数，
# 避免执行该脚本中其他分析代码。
tree = ast.parse(TEST_FILE.read_text(encoding="utf-8-sig"))
selected_nodes = []

for node in tree.body:
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        selected_nodes.append(node)

    elif isinstance(node, ast.Assign):
        names = {
            target.id
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        if names & {"CANONICAL_EVENT_TYPES", "EVENT_TYPE_ALIASES"}:
            selected_nodes.append(node)

    elif isinstance(node, ast.FunctionDef):
        if node.name == "normalize_event_type":
            selected_nodes.append(node)

namespace = {}
module = ast.Module(body=selected_nodes, type_ignores=[])
exec(compile(module, str(TEST_FILE), "exec"), namespace)
normalize_event_type = namespace["normalize_event_type"]


data = pd.read_csv(
    SAMPLE_FILE,
    dtype="string",
    na_filter=False,
)

normalized = data["event_type"].map(normalize_event_type)

fields_by_type = {
    "ORDER_CREATED": [
        "quantity", "unit_price", "discount_amount",
        "shipping_fee", "amount",
    ],
    "PAYMENT_SUCCESS": ["amount"],
    "PAYMENT_FAILED": ["amount"],
    "REFUND": ["amount"],
}

print("抽样数据行数：", len(data))
print("\n数值解析统计：")

for event_type, fields in fields_by_type.items():
    for field in fields:
        rows = normalized.eq(event_type)
        raw = data[field].str.strip()

        parsed = raw.map(parse_numeric)

        nonempty = raw.ne("")
        unparseable = rows & nonempty & parsed.isna()

        # 格式非标准的记录仍然需要单独报告。
        # 本版先识别可解析的常见非标准格式。
        if field == "quantity":
            noncanonical = rows & raw.str.fullmatch(
                r"\d+\s*件", na=False
            )
        else:
            noncanonical = rows & (
                raw.str.contains(
                   r"^(?:CNY|RMB|USD|EUR)\s+|^\$\s*|,\d{2}$",
                    case=False,
                    regex=True,
                    na=False,
                )
            )

        print(
            f"{event_type:16s} {field:18s} "
            f"无法解析={int(unparseable.sum()):4d}  "
            f"常见非标准格式={int(noncanonical.sum()):4d}"
        )

print("\n注意：以上是格式诊断，不是最终 problematic event IDs。")


print("\n货币标记与 currency 字段不一致的示例：")

currency_aliases = {
    "CNY": "CNY",
    "RMB": "CNY",
    "人民币": "CNY",
    "USD": "USD",
    "US DOLLAR": "USD",
    "美元": "USD",
    "EUR": "EUR",
    "EURO": "EUR",
    "欧元": "EUR",
}

currency_normalized = (
    data["currency"]
    .str.strip()
    .str.upper()
    .map(currency_aliases)
)

for field in [
    "unit_price",
    "discount_amount",
    "shipping_fee",
    "amount",
]:
    raw = data[field].str.strip()

    # 只识别金额开头明确标注的货币代码
    prefix = raw.str.extract(
        r"^(CNY|RMB|USD|EUR)\s+",
        flags=re.IGNORECASE,
        expand=False,
    )

    prefix = prefix.str.upper().map(currency_aliases)

    # 只在 currency 非空、前缀可识别且两者均可标准化时比较
    comparable = (
        prefix.notna()
        & currency_normalized.notna()
    )

    mismatch = comparable & prefix.ne(currency_normalized)

    print(f"\n字段：{field}")
    print("可比较记录数：", int(comparable.sum()))
    print("币种不一致数：", int(mismatch.sum()))

    if mismatch.any():
        print(
            data.loc[
                mismatch,
                ["event_id", "event_type", "currency", field],
            ]
            .head(10)
            .to_string(index=False)
        )


from decimal import Decimal

print("\n========== 数值业务规则检查 ==========")

def get_decimal(value):
    """使用现有解析函数，将原始值转换为 Decimal。"""
    result = parse_numeric(str(value).strip())
    return result

created = normalized.eq("ORDER_CREATED")

quantity = data["quantity"].map(get_decimal)
unit_price = data["unit_price"].map(get_decimal)
discount = data["discount_amount"].map(get_decimal)
shipping = data["shipping_fee"].map(get_decimal)
amount = data["amount"].map(get_decimal)

# 只对 ORDER_CREATED 事件检查订单创建字段
checks = {
    "数量必须为正整数": (
        created
        & quantity.notna()
        & quantity.map(
            lambda x: x is not None and
            (x <= 0 or x != x.to_integral_value())
        )
    ),
    "单价必须大于 0": (
        created & unit_price.notna() & unit_price.le(Decimal("0"))
    ),
    "运费不能小于 0": (
        created & shipping.notna() & shipping.lt(Decimal("0"))
    ),
    "折扣不能小于 0": (
        created & discount.notna() & discount.lt(Decimal("0"))
    ),
}

# 折扣不能超过商品小计 quantity * unit_price
subtotal = quantity * unit_price



valid_discount_check = (
    created
    & quantity.map(
        lambda x: isinstance(x, Decimal)
        and x > 0
        and x == x.to_integral_value()
    )
    & unit_price.map(
        lambda x: isinstance(x, Decimal) and x > 0
    )
    & discount.map(
        lambda x: isinstance(x, Decimal) and x >= 0
    )
)

discount_exceeds_subtotal = pd.Series(False, index=data.index)

for idx in data.index[valid_discount_check]:
    subtotal_value = quantity.at[idx] * unit_price.at[idx]
    discount_value = discount.at[idx]

    discount_exceeds_subtotal.at[idx] = (
        discount_value > subtotal_value
    )

checks["折扣超过商品小计"] = discount_exceeds_subtotal

# 订单金额 = 数量 * 单价 - 折扣 + 运费

valid_amount_check = (
    created
    & quantity.map(lambda x: x is not None and isinstance(x, Decimal))
    & unit_price.map(lambda x: x is not None and isinstance(x, Decimal))
    & discount.map(lambda x: x is not None and isinstance(x, Decimal))
    & shipping.map(lambda x: x is not None and isinstance(x, Decimal))
    & amount.map(lambda x: x is not None and isinstance(x, Decimal))
)

amount_mismatch = pd.Series(False, index=data.index)

for idx in data.index[valid_amount_check]:
    expected = (
        quantity.at[idx] * unit_price.at[idx]
        - discount.at[idx]
        + shipping.at[idx]
    )

    amount_mismatch.at[idx] = (
        abs(amount.at[idx] - expected) > Decimal("0.01")
    )

checks["订单金额计算不一致"] = amount_mismatch

for label, mask in checks.items():
    print(f"{label}：{int(mask.sum())} 条")

    if mask.any():
        columns = [
            "event_id", "order_id", "event_type",
            "quantity", "unit_price", "discount_amount",
            "shipping_fee", "amount", "currency"
        ]
        print(data.loc[mask, columns].head(5).to_string(index=False))
        print()
