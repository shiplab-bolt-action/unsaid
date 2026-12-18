"""業務ドメインの定義。

各ドメインは「属性の型付きスキーマ」と「自然文への言い回し」を持つ。
型付きスキーマがあることで、境界値分析 (BVA) や同値分割を
プログラムから機械的に生成できる。言い回しを分離してあることで、
同じ形式規則から複数の自然文表現を作れる（テンプレート過学習の抑制）。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

FieldType = Literal["int", "bool", "enum"]


class FieldSpec(BaseModel):
    """業務ドメインの 1 属性。"""

    name: str
    type: FieldType
    label: dict[str, str]  # lang -> 属性名
    minimum: int | None = None
    maximum: int | None = None
    values: list[str] | None = None
    value_labels: dict[str, dict[str, str]] | None = None
    # lang -> 条件キー -> テンプレート。条件キーは "lte" などの演算子、
    # bool は "eq:true"/"eq:false"、enum は "eq"/"ne"。
    phrases: dict[str, dict[str, str]]


class ActionSpec(BaseModel):
    """業務アクション（＝適用範囲 scope）。"""

    key: str
    noun: dict[str, str]  # 返品 / return


class DomainSpec(BaseModel):
    key: str
    document: str
    label: dict[str, str]
    fields: list[FieldSpec]
    actions: list[ActionSpec]

    def field(self, name: str) -> FieldSpec:
        for f in self.fields:
            if f.name == name:
                return f
        raise KeyError(f"unknown field {name!r} in domain {self.key!r}")

    def action(self, key: str) -> ActionSpec:
        for a in self.actions:
            if a.key == key:
                return a
        raise KeyError(f"unknown action {key!r} in domain {self.key!r}")


DECISION_PHRASES: dict[str, dict[str, str]] = {
    "ja": {
        "allow": "{noun}を認める",
        "deny": "{noun}を認めない",
        "require_approval": "{noun}は承認を得たうえで行う",
        "escalate": "{noun}は上長にエスカレーションする",
    },
    "en": {
        "allow": "{noun} is approved",
        "deny": "{noun} is not approved",
        "require_approval": "{noun} requires prior approval",
        "escalate": "{noun} must be escalated to a manager",
    },
}

EC_RETURN = DomainSpec(
    key="ec_return",
    document="return-policy.md",
    label={"ja": "EC 返品・返金", "en": "E-commerce returns and refunds"},
    actions=[
        ActionSpec(key="return", noun={"ja": "返品", "en": "the return"}),
        ActionSpec(key="refund", noun={"ja": "返金", "en": "the refund"}),
        ActionSpec(key="exchange", noun={"ja": "交換", "en": "the exchange"}),
    ],
    fields=[
        FieldSpec(
            name="days_since_purchase",
            type="int",
            label={"ja": "購入からの経過日数", "en": "days since purchase"},
            minimum=0,
            maximum=120,
            phrases={
                "ja": {
                    "lte": "購入から{value}日以内",
                    "lt": "購入から{value}日未満",
                    "gt": "購入から{value}日を超える",
                    "gte": "購入から{value}日以上経過",
                },
                "en": {
                    "lte": "within {value} days of purchase",
                    "lt": "less than {value} days after purchase",
                    "gt": "more than {value} days after purchase",
                    "gte": "at least {value} days after purchase",
                },
            },
        ),
        FieldSpec(
            name="opened",
            type="bool",
            label={"ja": "開封状態", "en": "whether the item was opened"},
            phrases={
                "ja": {"eq:true": "開封済みの商品", "eq:false": "未開封の商品"},
                "en": {"eq:true": "an opened item", "eq:false": "an unopened item"},
            },
        ),
        FieldSpec(
            name="payment_method",
            type="enum",
            label={"ja": "支払方法", "en": "payment method"},
            values=["credit_card", "bank_transfer", "convenience_store", "gift_card"],
            value_labels={
                "ja": {
                    "credit_card": "クレジットカード",
                    "bank_transfer": "銀行振込",
                    "convenience_store": "コンビニ払い",
                    "gift_card": "ギフトカード",
                },
                "en": {
                    "credit_card": "credit card",
                    "bank_transfer": "bank transfer",
                    "convenience_store": "convenience store payment",
                    "gift_card": "gift card",
                },
            },
            phrases={
                "ja": {
                    "eq": "{value_label}で購入した商品",
                    "ne": "{value_label}以外で購入した商品",
                },
                "en": {
                    "eq": "an item paid for by {value_label}",
                    "ne": "an item not paid for by {value_label}",
                },
            },
        ),
        FieldSpec(
            name="product_condition",
            type="enum",
            label={"ja": "商品状態", "en": "item condition"},
            values=["new", "used", "damaged", "missing_parts"],
            value_labels={
                "ja": {
                    "new": "新品",
                    "used": "中古",
                    "damaged": "破損",
                    "missing_parts": "付属品欠品",
                },
                "en": {
                    "new": "new",
                    "used": "used",
                    "damaged": "damaged",
                    "missing_parts": "with missing parts",
                },
            },
            phrases={
                "ja": {
                    "eq": "商品状態が{value_label}のもの",
                    "ne": "商品状態が{value_label}以外のもの",
                },
                "en": {
                    "eq": "an item in {value_label} condition",
                    "ne": "an item not in {value_label} condition",
                },
            },
        ),
        FieldSpec(
            name="customer_rank",
            type="enum",
            label={"ja": "会員区分", "en": "membership tier"},
            values=["regular", "premium"],
            value_labels={
                "ja": {"regular": "通常会員", "premium": "プレミアム会員"},
                "en": {"regular": "regular", "premium": "premium"},
            },
            phrases={
                "ja": {"eq": "{value_label}である", "ne": "{value_label}ではない"},
                "en": {"eq": "for a {value_label} member", "ne": "for a non-{value_label} member"},
            },
        ),
    ],
)

EVENT_REGISTRATION = DomainSpec(
    key="event_registration",
    document="event-policy.md",
    label={"ja": "イベント参加・キャンセル", "en": "Event registration and cancellation"},
    actions=[
        ActionSpec(key="cancel", noun={"ja": "キャンセル", "en": "the cancellation"}),
        ActionSpec(key="register", noun={"ja": "参加申し込み", "en": "the registration"}),
        ActionSpec(key="transfer", noun={"ja": "参加枠の譲渡", "en": "the ticket transfer"}),
    ],
    fields=[
        FieldSpec(
            name="days_before_event",
            type="int",
            label={"ja": "開催までの日数", "en": "days until the event"},
            minimum=0,
            maximum=60,
            phrases={
                "ja": {
                    "gte": "開催まで{value}日以上ある",
                    "gt": "開催まで{value}日を超える",
                    "lte": "開催まで{value}日以内",
                    "lt": "開催まで{value}日未満",
                },
                "en": {
                    "gte": "at least {value} days before the event",
                    "gt": "more than {value} days before the event",
                    "lte": "within {value} days of the event",
                    "lt": "less than {value} days before the event",
                },
            },
        ),
        FieldSpec(
            name="is_member",
            type="bool",
            label={"ja": "会員登録の有無", "en": "membership status"},
            phrases={
                "ja": {"eq:true": "会員登録済み", "eq:false": "未入会"},
                "en": {"eq:true": "a registered member", "eq:false": "not a registered member"},
            },
        ),
        FieldSpec(
            name="ticket_type",
            type="enum",
            label={"ja": "チケット種別", "en": "ticket type"},
            values=["general", "student", "vip", "press"],
            value_labels={
                "ja": {"general": "一般", "student": "学生", "vip": "VIP", "press": "プレス"},
                "en": {"general": "general", "student": "student", "vip": "VIP", "press": "press"},
            },
            phrases={
                "ja": {"eq": "{value_label}チケット", "ne": "{value_label}以外のチケット"},
                "en": {"eq": "a {value_label} ticket", "ne": "a non-{value_label} ticket"},
            },
        ),
        FieldSpec(
            name="seats_remaining",
            type="int",
            label={"ja": "残席数", "en": "seats remaining"},
            minimum=0,
            maximum=200,
            phrases={
                "ja": {
                    "gt": "残席が{value}席を超える",
                    "lt": "残席が{value}席未満",
                    "lte": "残席が{value}席以下",
                    "gte": "残席が{value}席以上",
                },
                "en": {
                    "gt": "more than {value} seats remaining",
                    "lt": "fewer than {value} seats remaining",
                    "lte": "{value} or fewer seats remaining",
                    "gte": "at least {value} seats remaining",
                },
            },
        ),
        FieldSpec(
            name="payment_status",
            type="enum",
            label={"ja": "支払状況", "en": "payment status"},
            values=["paid", "unpaid", "refunded"],
            value_labels={
                "ja": {"paid": "支払済み", "unpaid": "未払い", "refunded": "返金済み"},
                "en": {"paid": "paid", "unpaid": "unpaid", "refunded": "already refunded"},
            },
            phrases={
                "ja": {
                    "eq": "支払状況が{value_label}の参加",
                    "ne": "支払状況が{value_label}以外の参加",
                },
                "en": {
                    "eq": "a registration that is {value_label}",
                    "ne": "a registration that is not {value_label}",
                },
            },
        ),
    ],
)

IT_SUPPORT = DomainSpec(
    key="it_support",
    document="it-support-policy.md",
    label={"ja": "社内 IT サポート", "en": "Internal IT support"},
    actions=[
        ActionSpec(key="replace", noun={"ja": "端末交換", "en": "the device replacement"}),
        ActionSpec(key="access", noun={"ja": "権限付与", "en": "the access grant"}),
        ActionSpec(key="restore", noun={"ja": "データ復旧", "en": "the data restore"}),
    ],
    fields=[
        FieldSpec(
            name="asset_owner",
            type="bool",
            label={"ja": "端末の支給元", "en": "who owns the device"},
            phrases={
                "ja": {"eq:true": "会社支給端末", "eq:false": "私物端末"},
                "en": {"eq:true": "a company-issued device", "eq:false": "a personal device"},
            },
        ),
        FieldSpec(
            name="failure_type",
            type="enum",
            label={"ja": "障害種別", "en": "failure type"},
            values=["hardware", "software", "account", "network"],
            value_labels={
                "ja": {
                    "hardware": "ハードウェア障害",
                    "software": "ソフトウェア障害",
                    "account": "アカウント障害",
                    "network": "ネットワーク障害",
                },
                "en": {
                    "hardware": "hardware failure",
                    "software": "software failure",
                    "account": "account failure",
                    "network": "network failure",
                },
            },
            phrases={
                "ja": {"eq": "{value_label}", "ne": "{value_label}以外"},
                "en": {"eq": "a {value_label}", "ne": "a failure other than {value_label}"},
            },
        ),
        FieldSpec(
            name="business_hours",
            type="bool",
            label={"ja": "営業時間内か", "en": "within business hours"},
            phrases={
                "ja": {"eq:true": "営業時間内", "eq:false": "営業時間外"},
                "en": {"eq:true": "during business hours", "eq:false": "outside business hours"},
            },
        ),
        FieldSpec(
            name="attempts",
            type="int",
            label={"ja": "自己解決の試行回数", "en": "self-service attempts"},
            minimum=0,
            maximum=5,
            phrases={
                "ja": {
                    "gte": "自己解決を{value}回以上試している",
                    "gt": "自己解決の試行が{value}回を超える",
                    "lte": "自己解決の試行が{value}回以下",
                    "lt": "自己解決の試行が{value}回未満",
                },
                "en": {
                    "gte": "at least {value} self-service attempts",
                    "gt": "more than {value} self-service attempts",
                    "lte": "at most {value} self-service attempts",
                    "lt": "fewer than {value} self-service attempts",
                },
            },
        ),
        FieldSpec(
            name="data_sensitivity",
            type="enum",
            label={"ja": "データ機密度", "en": "data sensitivity"},
            values=["public", "internal", "confidential"],
            value_labels={
                "ja": {"public": "公開", "internal": "社内限定", "confidential": "機密"},
                "en": {"public": "public", "internal": "internal", "confidential": "confidential"},
            },
            phrases={
                "ja": {
                    "eq": "機密度が{value_label}のデータ",
                    "ne": "機密度が{value_label}以外のデータ",
                },
                "en": {
                    "eq": "data classified as {value_label}",
                    "ne": "data not classified as {value_label}",
                },
            },
        ),
    ],
)

FACILITY_BOOKING = DomainSpec(
    key="facility_booking",
    document="facility-policy.md",
    label={"ja": "施設予約", "en": "Facility booking"},
    actions=[
        ActionSpec(key="book", noun={"ja": "予約", "en": "the booking"}),
        ActionSpec(key="cancel", noun={"ja": "予約取消", "en": "the cancellation"}),
        ActionSpec(key="extend", noun={"ja": "利用延長", "en": "the extension"}),
    ],
    fields=[
        FieldSpec(
            name="days_ahead",
            type="int",
            label={"ja": "利用日までの日数", "en": "days until the requested date"},
            minimum=0,
            maximum=90,
            phrases={
                "ja": {
                    "gte": "{value}日以上先の利用",
                    "gt": "{value}日を超える先の利用",
                    "lte": "{value}日以内の利用",
                    "lt": "{value}日未満の先の利用",
                },
                "en": {
                    "gte": "a booking at least {value} days ahead",
                    "gt": "a booking more than {value} days ahead",
                    "lte": "a booking within {value} days",
                    "lt": "a booking less than {value} days ahead",
                },
            },
        ),
        FieldSpec(
            name="room_type",
            type="enum",
            label={"ja": "施設種別", "en": "room type"},
            values=["meeting", "hall", "gym", "studio"],
            value_labels={
                "ja": {
                    "meeting": "会議室",
                    "hall": "ホール",
                    "gym": "体育館",
                    "studio": "スタジオ",
                },
                "en": {"meeting": "meeting room", "hall": "hall", "gym": "gym", "studio": "studio"},
            },
            phrases={
                "ja": {"eq": "{value_label}の利用", "ne": "{value_label}以外の利用"},
                "en": {
                    "eq": "use of the {value_label}",
                    "ne": "use of a facility other than the {value_label}",
                },
            },
        ),
        FieldSpec(
            name="expected_attendees",
            type="int",
            label={"ja": "想定参加人数", "en": "expected attendees"},
            minimum=1,
            maximum=300,
            phrases={
                "ja": {
                    "lte": "参加予定者が{value}人以下",
                    "lt": "参加予定者が{value}人未満",
                    "gte": "参加予定者が{value}人以上",
                    "gt": "参加予定者が{value}人を超え",
                },
                "en": {
                    "lte": "{value} or fewer attendees",
                    "lt": "fewer than {value} attendees",
                    "gte": "{value} or more attendees",
                    "gt": "more than {value} attendees",
                },
            },
        ),
        FieldSpec(
            name="is_affiliated",
            type="bool",
            label={"ja": "所属の有無", "en": "affiliation"},
            phrases={
                "ja": {"eq:true": "所属者による利用", "eq:false": "所属外の利用"},
                "en": {
                    "eq:true": "use by an affiliated member",
                    "eq:false": "use by a non-affiliated person",
                },
            },
        ),
        FieldSpec(
            name="has_permit",
            type="bool",
            label={"ja": "利用許可証の有無", "en": "permit status"},
            phrases={
                "ja": {
                    "eq:true": "利用許可証を所持している",
                    "eq:false": "利用許可証を所持していない",
                },
                "en": {"eq:true": "holding a use permit", "eq:false": "not holding a use permit"},
            },
        ),
    ],
)

SCHOOL_ATTENDANCE = DomainSpec(
    key="school_attendance",
    document="attendance-policy.md",
    label={"ja": "教育機関の出席・欠席", "en": "School attendance"},
    actions=[
        ActionSpec(key="excuse", noun={"ja": "欠席の公認", "en": "the excused absence"}),
        ActionSpec(key="makeup", noun={"ja": "補講の受講", "en": "the makeup class"}),
        ActionSpec(key="promote", noun={"ja": "進級", "en": "the grade promotion"}),
    ],
    fields=[
        FieldSpec(
            name="absence_days",
            type="int",
            label={"ja": "連続欠席日数", "en": "consecutive absence days"},
            minimum=0,
            maximum=30,
            phrases={
                "ja": {
                    "lte": "連続欠席が{value}日以内",
                    "lt": "連続欠席が{value}日未満",
                    "gt": "連続欠席が{value}日を超える",
                    "gte": "連続欠席が{value}日以上",
                },
                "en": {
                    "lte": "an absence of {value} days or fewer",
                    "lt": "an absence of fewer than {value} days",
                    "gt": "an absence of more than {value} days",
                    "gte": "an absence of at least {value} days",
                },
            },
        ),
        FieldSpec(
            name="has_medical_note",
            type="bool",
            label={"ja": "診断書の有無", "en": "medical note"},
            phrases={
                "ja": {"eq:true": "診断書がある", "eq:false": "診断書がない"},
                "en": {"eq:true": "with a medical note", "eq:false": "without a medical note"},
            },
        ),
        FieldSpec(
            name="reason",
            type="enum",
            label={"ja": "欠席理由", "en": "absence reason"},
            values=["illness", "family", "club", "other"],
            value_labels={
                "ja": {
                    "illness": "病気",
                    "family": "家庭の事情",
                    "club": "部活動",
                    "other": "その他",
                },
                "en": {
                    "illness": "illness",
                    "family": "family circumstances",
                    "club": "club activities",
                    "other": "other",
                },
            },
            phrases={
                "ja": {"eq": "理由が{value_label}", "ne": "理由が{value_label}以外"},
                "en": {
                    "eq": "an absence due to {value_label}",
                    "ne": "an absence not due to {value_label}",
                },
            },
        ),
        FieldSpec(
            name="grade",
            type="enum",
            label={"ja": "学年", "en": "grade"},
            values=["first", "second", "third"],
            value_labels={
                "ja": {"first": "1年", "second": "2年", "third": "3年"},
                "en": {"first": "first-year", "second": "second-year", "third": "third-year"},
            },
            phrases={
                "ja": {"eq": "{value_label}生", "ne": "{value_label}生以外"},
                "en": {"eq": "a {value_label} student", "ne": "a student other than {value_label}"},
            },
        ),
    ],
)

CUSTOMER_SUPPORT = DomainSpec(
    key="customer_support",
    document="support-policy.md",
    label={"ja": "顧客サポート", "en": "Customer support"},
    actions=[
        ActionSpec(key="escalate", noun={"ja": "エスカレーション", "en": "the escalation"}),
        ActionSpec(key="compensate", noun={"ja": "補償", "en": "the compensation"}),
        ActionSpec(key="close", noun={"ja": "チケットのクローズ", "en": "closing the ticket"}),
    ],
    fields=[
        FieldSpec(
            name="hours_since_ticket",
            type="int",
            label={"ja": "受付からの経過時間", "en": "hours since the ticket was opened"},
            minimum=0,
            maximum=72,
            phrases={
                "ja": {
                    "gte": "受付から{value}時間以上経過",
                    "lte": "受付から{value}時間以内",
                    "lt": "受付から{value}時間未満",
                    "gt": "受付から{value}時間を超える",
                },
                "en": {
                    "gte": "at least {value} hours since the ticket was opened",
                    "lte": "within {value} hours of the ticket",
                    "lt": "less than {value} hours since the ticket was opened",
                    "gt": "more than {value} hours since the ticket was opened",
                },
            },
        ),
        FieldSpec(
            name="plan",
            type="enum",
            label={"ja": "契約プラン", "en": "plan"},
            values=["free", "standard", "enterprise"],
            value_labels={
                "ja": {
                    "free": "無料",
                    "standard": "スタンダード",
                    "enterprise": "エンタープライズ",
                },
                "en": {"free": "free", "standard": "standard", "enterprise": "enterprise"},
            },
            phrases={
                "ja": {
                    "eq": "{value_label}プランの契約者",
                    "ne": "{value_label}プラン以外の契約者",
                },
                "en": {
                    "eq": "a {value_label} plan customer",
                    "ne": "a customer not on the {value_label} plan",
                },
            },
        ),
        FieldSpec(
            name="severity",
            type="enum",
            label={"ja": "重要度", "en": "severity"},
            values=["low", "medium", "high", "critical"],
            value_labels={
                "ja": {"low": "低", "medium": "中", "high": "高", "critical": "重大"},
                "en": {"low": "low", "medium": "medium", "high": "high", "critical": "critical"},
            },
            phrases={
                "ja": {
                    "eq": "重要度が{value_label}の問題",
                    "ne": "重要度が{value_label}以外の問題",
                },
                "en": {
                    "eq": "a {value_label}-severity issue",
                    "ne": "an issue below {value_label} severity",
                },
            },
        ),
        FieldSpec(
            name="is_repeat",
            type="bool",
            label={"ja": "再問い合わせか", "en": "repeat contact"},
            phrases={
                "ja": {"eq:true": "再問い合わせ", "eq:false": "初回の問い合わせ"},
                "en": {"eq:true": "a repeat contact", "eq:false": "a first contact"},
            },
        ),
    ],
)

DOMAINS: dict[str, DomainSpec] = {
    d.key: d
    for d in [
        EC_RETURN,
        EVENT_REGISTRATION,
        IT_SUPPORT,
        FACILITY_BOOKING,
        SCHOOL_ATTENDANCE,
        CUSTOMER_SUPPORT,
    ]
}

DOMAIN_KEYS: list[str] = list(DOMAINS)


def get_domain(key: str) -> DomainSpec:
    try:
        return DOMAINS[key]
    except KeyError as exc:  # pragma: no cover - 設定ミス時のみ
        raise KeyError(f"unknown domain {key!r}") from exc


def numeric_fields(domain: DomainSpec) -> list[FieldSpec]:
    return [f for f in domain.fields if f.type == "int"]


def categorical_fields(domain: DomainSpec) -> list[FieldSpec]:
    return [f for f in domain.fields if f.type in ("bool", "enum")]
