from management.explore.suggested_questions import for_document, for_table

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


def test_a_single_document_is_not_named_and_its_topic_reads_as_a_sentence():
    assert for_document(None, "Sleep duration")[0] == (
        "What does this document report about sleep duration?"
    )
    assert for_document(None, "RNA folding")[0].endswith("RNA folding?")


def test_documents_are_told_apart_by_name_without_the_extension():
    assert for_document("Sleep v1.2.pdf", None) == [
        "What are the main findings of “Sleep v1.2”?",
        "What methods does “Sleep v1.2” use?",
        "What limitations does “Sleep v1.2” describe?",
    ]
