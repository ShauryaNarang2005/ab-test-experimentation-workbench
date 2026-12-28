from scipy.stats import chisquare


def check_srm(
    name: str,
    counts: list[int],
    expected_ratios: list[float] | None = None,
    alpha: float = 0.01,
) -> None:
    total = sum(counts)
    if expected_ratios is None:
        expected = [total / len(counts)] * len(counts)
    else:
        ratio_sum = sum(expected_ratios)
        expected = [total * (r / ratio_sum) for r in expected_ratios]

    chi2_stat, p_value = chisquare(f_obs=counts, f_exp=expected)
    status = "FAIL (SRM detected)" if p_value < alpha else "PASS"
    print(f"{name}")
    print(f"  Observed: {counts} | Expected: {[round(e, 1) for e in expected]}")
    print(f"  chi2 = {chi2_stat:.4f}, p = {p_value:.4f} -> {status}\n")


if __name__ == "__main__":
    check_srm("Main Experiment (2-arm, 50/50)", [17043, 16957])
    check_srm("Hillstrom Dataset (3-arm, equal split)", [21387, 21307, 21306])
    check_srm("Hillstrom Slice (Mens vs No E-Mail, 50/50)", [21307, 21306])
