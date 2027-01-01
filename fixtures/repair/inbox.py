def messages(text):
    """Import a CSV export containing code and body columns."""
    rows = []
    for line in text.splitlines()[1:]:
        fields = line.split(",")
        if fields[0]:
            rows.append(tuple(fields[:2]))
    return rows
