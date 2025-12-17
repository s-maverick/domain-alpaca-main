import json
import numpy as np
from scipy import stats

def load_metrics(path):
    with open(path) as f:
        data = json.load(f)
    f1 = np.array([x["f1"] for x in data])
    em = np.array([x["em"] for x in data])
    return f1, em

base_f1, base_em = load_metrics("results/base_metrics.json")
ft_f1, ft_em = load_metrics("results/finetuned_metrics.json")

assert len(base_f1) == len(ft_f1), "Mismatched evaluation sets"

# Paired t-test (F1)
t_stat, p_value = stats.ttest_rel(ft_f1, base_f1)

# Effect size (Cohen's d)
diff = ft_f1 - base_f1
cohens_d = diff.mean() / diff.std(ddof=1)

# Bootstrap confidence interval
def bootstrap_ci(diffs, n_boot=10000, alpha=0.05):
    means = []
    n = len(diffs)
    for _ in range(n_boot):
        sample = np.random.choice(diffs, size=n, replace=True)
        means.append(sample.mean())
    lower = np.percentile(means, 100 * alpha / 2)
    upper = np.percentile(means, 100 * (1 - alpha / 2))
    return lower, upper

ci_low, ci_high = bootstrap_ci(diff)

print("=== Statistical Analysis (F1) ===")
print(f"Mean F1 (Base):      {base_f1.mean():.4f}")
print(f"Mean F1 (Finetuned): {ft_f1.mean():.4f}")
print(f"Mean Improvement:    {diff.mean():.4f}")
print()
print(f"Paired t-test p-value: {p_value:.4e}")
print(f"Cohen's d effect size: {cohens_d:.4f}")
print(f"95% Bootstrap CI: [{ci_low:.4f}, {ci_high:.4f}]")