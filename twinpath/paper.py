"""Numbers of the CTPD paper (Tables 1 to 3, AAAI 2026), in the order hellaswag, arc, mmlu, truthfulqa, winogrande,
gsm8k. Every table of this repository prints them next to our own."""

TASKS = ["hellaswag", "arc_challenge", "mmlu", "truthfulqa_mc2", "winogrande", "gsm8k"]
NAMES = {"hellaswag": "HellaSwag", "arc_challenge": "ARC", "mmlu": "MMLU", "truthfulqa_mc2": "TruthfulQA",
         "winogrande": "Winogrande", "gsm8k": "GSM8K", "average": "Average", "ifeval": "IFEval"}

TABLE1 = {
    "14b8b": {
        "Teacher": [84.34, 67.06, 79.74, 58.51, 80.58, 84.23],
        "Student": [81.99, 57.59, 65.48, 45.19, 77.43, 50.27],
        "SFT": [80.94, 60.92, 65.58, 51.72, 77.42, 50.64],
        "DPO": [82.42, 60.84, 65.26, 52.16, 78.31, 54.87],
        "TIS-DPO": [81.08, 61.92, 66.73, 53.86, 79.05, 54.31],
        "DSKD": [79.24, 58.19, 64.82, 51.77, 74.82, 50.11],
        "ULD": [79.36, 57.69, 64.96, 50.31, 77.66, 50.16],
        "Multi-Level OT": [80.87, 60.93, 65.39, 51.99, 77.35, 50.95],
        "CTPD": [82.25, 63.92, 66.65, 55.22, 79.29, 57.47],
    },
    "7b1b": {
        "Teacher": [80.34, 63.57, 74.28, 56.37, 75.77, 81.34],
        "Student": [65.59, 39.33, 31.86, 37.66, 62.75, 6.82],
        "SFT": [65.95, 39.59, 31.73, 41.17, 62.87, 6.78],
        "DPO": [66.35, 40.10, 31.13, 41.79, 63.30, 7.43],
        "TIS-DPO": [66.23, 40.92, 31.43, 43.49, 64.34, 9.13],
        "DSKD": [65.05, 40.16, 31.11, 40.72, 62.89, 6.77],
        "ULD": [65.09, 40.02, 31.15, 41.20, 62.77, 5.77],
        "Multi-Level OT": [65.46, 39.76, 31.19, 41.73, 63.14, 7.12],
        "CTPD": [67.30, 40.61, 31.08, 46.34, 64.50, 9.72],
    },
}

# Table 2, importance weight estimation, reported for Qwen2.5-14B -> Llama-3.1-8B.
TABLE2 = {
    "Origin": [82.25, 63.92, 66.65, 55.22, 79.29, 57.47],
    "Random": [72.13, 50.45, 52.11, 39.26, 69.58, 45.28],
    "Average": [81.34, 59.78, 65.35, 53.49, 77.29, 55.58],
    "Student est.": [81.93, 59.93, 64.67, 54.89, 78.53, 55.34],
    "Teacher-student est.": [79.03, 58.70, 65.05, 53.54, 77.90, 52.83],
}

# Table 3, the reference model, reported for Qwen2.5-14B -> Llama-3.1-8B.
TABLE3 = {
    "Teacher reference (origin)": [82.25, 63.92, 66.65, 55.22, 79.29, 57.47],
    "Student reference": [81.16, 59.76, 65.24, 54.70, 78.06, 52.69],
}


def row(values):
    """{task: value} with the six-task mean."""
    return dict(zip(TASKS, values, strict=True)) | {"average": sum(values)/len(values)}
