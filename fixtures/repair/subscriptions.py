def active_plans(db):
    """events(account TEXT, stamp INTEGER, seq INTEGER PRIMARY KEY, state TEXT, plan TEXT)"""
    return db.execute("""
        SELECT account, plan FROM events
        WHERE state = 'active'
        GROUP BY account
        ORDER BY account
    """).fetchall()
