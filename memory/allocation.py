

def allocate_capacity(classes, capacity):
    classes = list(classes)
    if capacity < 0:
        raise ValueError("Memory capacity cannot be negative")
    if not classes:
        return {}
    quotient, remainder = divmod(capacity, len(classes))
    return {cls: quotient + int(i < remainder) for i, cls in enumerate(classes)}
