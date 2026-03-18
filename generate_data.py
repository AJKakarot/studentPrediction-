"""Generate synthetic student performance dataset."""
import csv
import random

random.seed(42)
rows = [["study_time", "attendance_pct", "prev_marks", "passed"]]

def add_sample(st, att, pm, passed, noise=0.08):
    if random.random() < noise:
        passed = 1 - passed
    rows.append([st, round(att, 2), round(pm, 2), passed])

# Score formula: higher = more likely to pass. Threshold ~35 for pass.
def would_pass(st, att, pm):
    score = st * 4 + att * 0.2 + pm * 1.2
    return score > 35

# 1. Add explicit low-value samples so model learns edge cases (study_time=1, low attendance, low marks = FAIL)
for _ in range(80):
    st = 1
    att = random.uniform(5, 50)
    pm = random.uniform(0, 8)
    add_sample(st, att, pm, 0, 0.05)  # Almost always Fail

for _ in range(50):
    st = 1
    att = random.uniform(50, 90)
    pm = random.uniform(0, 5)
    add_sample(st, att, pm, 0, 0.05)  # Low marks + low study time = Fail

# 2. Add high-value samples (should Pass)
for _ in range(100):
    st = random.randint(3, 4)
    att = random.uniform(75, 100)
    pm = random.uniform(12, 20)
    add_sample(st, att, pm, 1, 0.05)

# 3. General random samples for balance
for _ in range(270):
    st = random.randint(1, 4)
    att = max(0, min(100, random.gauss(75, 25)))
    pm = max(0, min(20, random.gauss(10, 5)))
    passed = 1 if would_pass(st, att, pm) else 0
    add_sample(st, att, pm, passed)

with open("data/student_data.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)
print(f"Generated {len(rows)-1} samples")
