import math

def american_to_prob(odds: float) -> float:
    """
    Convert American odds to implied probability.
    """
    if odds < 0:
        return (-odds) / ((-odds) + 100)
    else:
        return 100 / (odds + 100)

def normal_cdf(z: float) -> float:
    """
    Standard Normal CDF.
    """
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))

def prob_over(pred_mean: float, pred_std: float, line: float) -> float:
    """
    Probability the stat goes OVER the line.
    """
    z = (line - pred_mean) / pred_std
    return 1 - normal_cdf(z)

def prob_under(pred_mean: float, pred_std: float, line: float) -> float:
    """
    Probability the stat goes UNDER the line.
    """
    z = (line - pred_mean) / pred_std
    return normal_cdf(z)

def expected_value(prob_win: float, odds: float, stake: float = 100.0) -> float:
    """
    Expected value for a $100 bet.
    """
    if odds < 0:
        win_amount = stake * (100 / -odds)   # How much you win
        lose_amount = stake                  # How much you risk
    else:
        win_amount = stake * (odds / 100)
        lose_amount = stake

    EV = prob_win * win_amount - (1 - prob_win) * lose_amount
    return EV

def main():
    print("=== EV Calculator for a Single Player Prop ===\n")

    pred_mean = float(input("Model projection (example 24.7): "))
    pred_std  = float(input("Std dev estimate (example 5): "))
    line      = float(input("Sportsbook line (example 23.5): "))

    odds_over  = float(input("Odds for OVER (example -110): "))
    odds_under = float(input("Odds for UNDER (example -110): "))

    p_over  = prob_over(pred_mean, pred_std, line)
    p_under = prob_under(pred_mean, pred_std, line)

    ev_over  = expected_value(p_over, odds_over)
    ev_under = expected_value(p_under, odds_under)

    print("\n=== RESULTS ===")
    print(f"Model Projection: {pred_mean:.2f}")
    print(f"Line: {line:.2f}")
    print(f"Std Dev: {pred_std:.2f}\n")

    print(f"P(Over):  {p_over:.3f}   = {p_over*100:.1f}%")
    print(f"P(Under): {p_under:.3f}   = {p_under*100:.1f}%\n")

    print(f"EV Over  ({odds_over:+.0f}):  {ev_over:.2f} per $100")
    print(f"EV Under ({odds_under:+.0f}): {ev_under:.2f} per $100\n")

    if ev_over > ev_under:
        print(">>> BEST BET: OVER")
    elif ev_under > ev_over:
        print(">>> BEST BET: UNDER")
    else:
        print(">>> Both sides equal EV")

if __name__ == "__main__":
    main()