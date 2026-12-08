from math import isclose, sqrt
from statistics import NormalDist

from scipy.stats import chi2_contingency, t, ttest_rel


def main():
    alpha = 0.05
    before = [50, 60, 58, 55, 62, 56]
    after = [55, 65, 59, 58, 63, 59]
    paired = ttest_rel(after, before, alternative="greater")
    contingency = chi2_contingency([[30, 20], [10, 40]], correction=False)
    complaint_t = (12 - 10) / (3 / sqrt(9))
    complaint_p = 2 * t.sf(abs(complaint_t), df=8)

    z = (104 - 100) / (12 / sqrt(36))
    normal = NormalDist()
    z_p = 2 * normal.cdf(-abs(z))
    tests = [
        ("z test, known population SD", z, z_p),
        ("Q5 complaint resolution, two-sided t test", complaint_t, complaint_p),
        ("Q7 productivity improvement, one-sided paired t test", paired.statistic, paired.pvalue),
        ("Q8 product preference, Pearson chi-square", contingency.statistic, contingency.pvalue),
    ]
    for name, statistic, p_value in tests:
        decision = "reject H0" if p_value < alpha else "fail to reject H0"
        print(f"{name}: statistic={statistic:.4f}, p={p_value:.4f}, {decision}")

    assert isclose(z, 2)
    assert 0.045 < z_p < 0.046
    assert complaint_p > alpha
    assert paired.pvalue < alpha
    assert isclose(contingency.statistic, 50 / 3)
    assert contingency.pvalue < alpha


if __name__ == "__main__":
    main()
