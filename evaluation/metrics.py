
def recall_at_k(retrieved, relevant, k=5):

    relevant = set(relevant)

    if not relevant:
        return None

    retrieved = set(retrieved[:k])

    return len(retrieved & relevant) / len(relevant)


def precision_at_k(retrieved, relevant, k=5):

    if k <= 0:
        raise ValueError("k must be positive")

    relevant = set(relevant)

    if not relevant:
        return None

    retrieved = set(retrieved[:k])

    return len(retrieved & relevant) / k


def reciprocal_rank(retrieved, relevant):

    relevant = set(relevant)

    if not relevant:
        return None

    for rank, source in enumerate(
        retrieved, start=1
    ):

        if source in relevant:
            return 1 / rank

    return 0.0


def status_accuracy(actual, expected):

    return int(actual == expected)


def tool_accuracy(tool_calls, expected_tools):

    actual_tools = {
        call["tool"]
        for call in tool_calls
    }

    return int(
        actual_tools == set(expected_tools)
    )


def code_accuracy(actual_codes, expected_codes):

    return int(
        set(actual_codes) == set(expected_codes)
    )


def review_accuracy(actual, expected):

    return int(actual == expected)


def citation_recall(citations, relevant):

    relevant = set(relevant)

    if not relevant:
        return None

    return len(
        set(citations) & relevant
    ) / len(relevant)


def mean(values):

    valid_values = [
        value
        for value in values
        if value is not None
    ]

    if not valid_values:
        return None

    return sum(valid_values) / len(valid_values)
