
PROMPT_TEMPLATE = "Q: What month is {} months after {}?\nA:"
MONTHS = [
    'January', 
    'February', 
    'March', 
    'April', 
    'May', 
    'June', 
    'July', 
    'August', 
    'September', 
    'October', 
    'November', 
    'December'
]

OFFSETS = [
    'one',
    'two',
    'three',
    'four',
    'five',
    'six',
    'seven'
]

def get_months_dataset():
    texts = []
    ans = []

    for j, month in enumerate(MONTHS):
        for i, offset in enumerate(OFFSETS):
            texts.append(PROMPT_TEMPLATE.format(offset, month))
            ans.append(MONTHS[(i+j+1)%12])

    return texts, ans

def get_task():
    """The months task for run_steering: 12 concepts on a ring, answers scored by ' <Month>'."""
    import numpy as np
    from tasks import Task, circular_distance

    texts, ans = get_months_dataset()
    n = len(MONTHS)
    ring = np.zeros((n, n), dtype=np.uint8)
    for i in range(n):
        ring[i, (i + 1) % n] = ring[(i + 1) % n, i] = 1
    ang = 2 * np.pi * np.arange(n) / n
    return Task(
        name="months",
        labels=list(MONTHS),
        short_labels=[m[:3] for m in MONTHS],
        answer_strings=[" " + m for m in MONTHS],
        texts=texts,
        answers=[MONTHS.index(a) for a in ans],
        graph=ring,
        graph_name="ring",
        layout=np.stack([np.sin(ang), np.cos(ang)], 1),   # Jan at top, clockwise
        positions=np.arange(n),
        distance=circular_distance(n),
        periodic=True,
        period=n,
        k=2,
    )
