from management.explore.suggested_questions import for_table

ORDERS = [
    "order_id",
    "customer_id",
    "order_status",
    "order_purchase_timestamp",
    "order_approved_at",
    "customer_zip_code_prefix",
    "customer_state",
]


def test_the_questions_are_about_what_the_columns_say_not_their_ids():
    asked = for_table(ORDERS)
    assert asked == [
        "How many rows are there for each order_status?",
        "How does order_status differ across customer_state?",
        "How does the number of rows change over order_purchase_timestamp?",
    ]


def test_a_measure_is_compared_between_groups_first():
    assert for_table(["orderId", "Payment Type", "paymentValue"])[0] == (
        "How does paymentValue differ by Payment Type?"
    )


def test_plain_columns_are_still_asked_about_and_identifiers_alone_are_not():
    assert for_table(["id", "comment", "mood"], " in Survey") == [
        "How is comment distributed in Survey?",
        "How is mood distributed in Survey?",
    ]
    assert for_table(["order_id", "customer_id"]) == []
