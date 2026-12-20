import numpy as np

SIGMA = 5
WINDOW_LENGTH = 101
BIN_COUNT = 1000
BLS_PERIOD = np.exp(np.linspace(np.log(0.5), np.log(45), 5000))
BLS_DURATION = [0.1, 0.3]

class Preprocess_error(Exception):
    pass


def bin_fold_helper(lightcurve, period, bin_count =BIN_COUNT):
    folded = lightcurve.fold(period)
    phase = np.asarray(folded.time.value, dtype=float)
    raw = np.asarray(folded.flux.value, dtype=float)
    
    good = np.isfinite(phase) & np.isfinite(raw)
    phase, raw = phase[good], raw[good]
    if len(phase) < bin_count // 10 or phase.max() == phase.min():
        return None, "Too few valid points"

    pos = (phase - phase.min()) / (phase.max() - phase.min())
    index = np.minimum((pos * bin_count).astype(int), bin_count - 1)
    counts = np.bincount(index, minlength=bin_count)
    sums = np.bincount(index, weights=raw, minlength=bin_count)
    flux = np.full(bin_count, np.nan)
    filled = counts > 0
    flux[filled] = sums[filled] / counts[filled]

    if not filled.any():
        return None, "all invalid"
    flux[~filled] = np.interp(np.flatnonzero(~filled), np.flatnonzero(filled), flux[filled])

    deviation = np.std(flux)
    if deviation == 0:
        return None, "Zero variance"
    flux = (flux - np.mean(flux)) / deviation
    if flux.shape != (bin_count,):
        return None, f"bad shape {flux.shape}"
    return flux, None

def preprocess_lightcurve(lightcurve, bin_count=BIN_COUNT):
    lightcurve = lightcurve.remove_nans()
    amount_before_clean = len(lightcurve)
    if amount_before_clean == 0:
        raise Preprocess_error("no valid points after removing NaNs")

    old_fraction = 1 - len(lightcurve.remove_outliers(sigma=SIGMA)) / amount_before_clean
    lightcurve = lightcurve.remove_outliers(sigma=SIGMA, sigma_lower=np.inf).flatten(WINDOW_LENGTH)
    fraction_removed = 1 - len(lightcurve) / amount_before_clean

    lombscargle_period = float(lightcurve.to_periodogram(method="lombscargle").period_at_max_power.value)
    boxed_period = float(lightcurve.to_periodogram(method="bls", period=BLS_PERIOD, duration=BLS_DURATION).period_at_max_power.value)

    channels = []
    for period in (lombscargle_period, 2 * lombscargle_period, 2 * boxed_period):
        flux, reason = bin_fold_helper(lightcurve, period, bin_count)
        if flux is None:
            raise Preprocess_error(reason)
        channels.append(flux)

    info = {
        "ls_period": lombscargle_period,
        "bls_period": boxed_period,
        "fraction_removed": fraction_removed,
        "fraction_removed_old_model": old_fraction,
    }
    return np.stack(channels), info
    
    