"""One shared evaluation measure: percentage of correctly classified images."""


def accuracy_percent(correct: int, total: int) -> float:
    """Return accuracy in [0, 100]; refuse empty test sets."""
    if total <= 0:
        raise ValueError("Cannot calculate accuracy on an empty dataset")
    if not 0 <= correct <= total:
        raise ValueError("Correct predictions must be between zero and total")
    return 100.0 * correct / total
