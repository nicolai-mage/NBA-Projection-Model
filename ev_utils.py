import math

def normal_cdf(x, mean, sigma):
    z = (x - mean) / (sigma + 1e-9)
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))

def prob_over(mean, sigma, line):
    return 1 - normal_cdf(line, mean, sigma)

def prob_under(mean, sigma, line):
    return normal_cdf(line, mean, sigma)

def american_odds_to_profit_per_unit(odds: float) -> float:
    if odds > 0:
        return odds / 100.0
    else:
        return 100.0 / abs(odds)

def ev_per_unit(prob_win, odds):
    profit = american_odds_to_profit_per_unit(odds)
    prob_loss = 1 - prob_win
    return prob_win * profit - prob_loss * 1.0