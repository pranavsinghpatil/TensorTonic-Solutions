def jaccard_similarity(set_a: list, set_b: list) -> float:
    """
    Returns the Jaccard similarity of the two item collections.
    """
    # Write code here
    set_a  = set(set_a)
    set_b = set(set_b)
    n = len(set_a.union(set_b))
    if not n:
        return 0.0
    return len(set_a.intersection(set_b)) / n