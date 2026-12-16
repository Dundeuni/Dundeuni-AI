"""Cover every input token and weight overlaps once, matching the research code."""
import math


def windows(token_ids, capacity, overlap=96):
    if capacity <= 0 or not 0 <= overlap < capacity or not token_ids:
        raise ValueError("Invalid token sequence or window parameters")
    size = len(token_ids)
    starts = [0] if size <= capacity else list(range(0, size - capacity + 1, capacity - overlap))
    if size > capacity and starts[-1] != size - capacity:
        starts.append(size - capacity)
    coverage = [0] * size
    spans = [(start, min(size, start + capacity)) for start in starts]
    for start, end in spans:
        for index in range(start, end):
            coverage[index] += 1
    if min(coverage) < 1:
        raise ValueError("Incomplete token coverage")
    result = [dict(start=start, end=end, token_ids=token_ids[start:end],
                   coverage_weight=sum(1 / coverage[index] for index in range(start, end)))
              for start, end in spans]
    if not math.isclose(sum(item["coverage_weight"] for item in result), size, rel_tol=1e-10):
        raise ValueError("Invalid overlap weights")
    return result


def combine(margins, weights):
    if not margins or len(margins) != len(weights):
        raise ValueError("Missing window scores")
    if any(not math.isfinite(x) for x in [*margins, *weights]) or min(weights) <= 0:
        raise ValueError("Nonfinite score or invalid weight")
    if len(margins) == 1:
        return margins[0]
    return sum(value * weight for value, weight in zip(margins, weights)) / sum(weights)


def sigmoid(value):
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1 + exp)
