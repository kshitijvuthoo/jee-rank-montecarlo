import sys
sys.path.insert(0, "final_model")

import model

MAX_MARKS = 360
AIR1_MARKS = 332
AIR100_MARKS = 272.5  # coaching range 270-275

# anchor guess
guess = {
    "m1": 100 * AIR1_MARKS / MAX_MARKS,
    "m101": 100 * AIR100_MARKS / MAX_MARKS,
    "sd": 2.0,
}

df = model.load_data("data/jee_advanced_marks_vs_rank_2014_2024.csv")
marks = float(input(f"Enter your JEE Advanced 2025 marks (out of {MAX_MARKS}): "))
if not 0 <= marks <= MAX_MARKS:
    sys.exit(f"Marks must be between 0 and {MAX_MARKS}.")

# predict
ranks = model.simulate_ranks(100 * marks / MAX_MARKS, df, anchor_guess=guess)
s = model.summarise(ranks)

if s["p5"] > 500:
    print("Predicted rank is above 500, outside what this model covers.")
else:
    print(f"Predicted rank: {s['median']:.0f}  (90% confidence: {s['p5']:.0f} - {s['p95']:.0f})")
