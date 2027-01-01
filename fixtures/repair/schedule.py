def merge(windows):
    """Combine overlapping booking windows."""
    windows.sort()
    result = []
    for start, stop in windows:
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], stop)
        else:
            result.append((start, stop))
    return result
