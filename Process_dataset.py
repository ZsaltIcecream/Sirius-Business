import signal
from concurrent.futures import ProcessPoolExecutor, as_completed
import lightkurve as lk
import numpy as np
import pandas as pd

SIGMA = 5
WINDOW_LENGTH = 101
TIMEOUT_S = 180  # per star limit
BLS_PERIOD = np.exp(np.linspace(np.log(0.5), np.log(45), 5000)) #log spaces the days
BLS_DURATION = [0.1, 0.3]

class StarTimeout(Exception):
    pass

def _on_alarm(signum, frame):
    raise StarTimeout()

def bin_fold_helper(lightcurve, period, bin_count=1000):
        folded = lightcurve.fold(period)
        phase = np.asarray(folded.time.value, dtype=float)
        raw = np.asarray(folded.flux.value, dtype=float)

        good = np.isfinite(phase) & np.isfinite(raw)
        phase, raw = phase[good], raw[good]
        if len(phase) < bin_count // 10 or phase.max() == phase.min():
            return None, "Too few valid points"

        pos = (phase - phase.min()) / (phase.max() - phase.min())
        idx = np.minimum((pos * bin_count).astype(int), bin_count - 1)
        counts = np.bincount(idx, minlength=bin_count)
        sums = np.bincount(idx, weights=raw, minlength=bin_count)
        flux = np.full(bin_count, np.nan)
        filled = counts > 0
        flux[filled] = sums[filled] / counts[filled]

        if not filled.any():
            return None, "all NaN"
        flux[~filled] = np.interp(np.flatnonzero(~filled), np.flatnonzero(filled), flux[filled])

        std = np.std(flux)
        if std == 0:
            return None, "Zero variance"
        flux = (flux - np.mean(flux)) / std
        if flux.shape != (bin_count,):
            return None, f"bad shape {flux.shape}"
        return flux, None

def process_star(args, bin_count=1000):
    kic_id, label = args
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(TIMEOUT_S)
    try:
        search = lk.search_lightcurve(f"KIC {kic_id}", mission="Kepler", author="Kepler")
        if len(search) == 0:
            return ("skip", kic_id, "no data")

        lc = search[0].download()
        if lc is None:
            return ("skip", kic_id, "download failed")
        kepmag = lc.meta.get("KEPMAG")

        #lc = lc.remove_nans().remove_outliers(sigma=SIGMA).flatten(WINDOW_LENGTH)
        lc = lc.remove_nans()
        amount_before_clean = len(lc)
        old_clean_comparison = 1 - len(lc.remove_outliers(sigma=SIGMA)) / amount_before_clean
        lc = lc.remove_outliers(sigma=SIGMA, sigma_lower=np.inf).flatten(WINDOW_LENGTH)
        new_clean_comparison = 1 - len(lc) / amount_before_clean
        
        lombscargle_period = lc.to_periodogram(method="lombscargle").period_at_max_power.value
        bls_period = lc.to_periodogram(method="bls", period=BLS_PERIOD, duration=BLS_DURATION).period_at_max_power.value
        
        channels = []
        for period in (lombscargle_period, 2 * lombscargle_period, 2 * bls_period):
            flux, error_reason = bin_fold_helper(lc, period, bin_count)
            if flux is None:
                return ("skip", kic_id, error_reason)
            channels.append(flux)
        return ("ok", kic_id, label, np.stack(channels), kepmag, lombscargle_period, bls_period, new_clean_comparison, old_clean_comparison)
    except StarTimeout:
        return ("skip", kic_id, f"timeout after {TIMEOUT_S}s")
    except Exception as e:
        return ("skip", kic_id, f"{type(e).__name__}: {e}")
    finally:
        signal.alarm(0)

def process_stars_into_npy(csv_path="data/ids_with_label.csv", max_workers=4):
    stars = pd.read_csv(csv_path)
    print(f"{len(stars)} stars from file {csv_path}", flush=True)
    jobs = [(int(r.kic_id), int(r.label)) for r in stars.itertuples()]

    x_list, y_list, id_list, mag_list, diag_list = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(process_star, j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            r = f.result()
            if r[0] == "ok":
                _, kic_id, label, flux, kepmag, *diag = r
                x_list.append(flux); y_list.append(label)
                id_list.append(kic_id); mag_list.append(kepmag); diag_list.append(diag)
                print(f"[{i}/{len(jobs)}] ok   KIC {kic_id}", flush=True)
            else:
                print(f"[{i}/{len(jobs)}] skip KIC {r[1]}: {r[2]}", flush=True)

    order = np.argsort(id_list) #helps reproducibility
    x = np.array(x_list)[order]
    y = np.array(y_list)[order]
    np.save("data/X_lightcurves.npy", x)
    np.save("data/y_labels.npy", y)

    meta = pd.DataFrame({"kic_id": np.array(id_list)[order], "label": y, "kepmag": np.array(mag_list)[order]})
    diag = pd.DataFrame(np.array(diag_list)[order], columns=["ls_period", "bls_period", "fraction_removed", "fraction_removed_old_model"])
    meta = pd.concat([meta, diag], axis=1)
    meta.to_csv("data/meta.csv", index=False)
    print(f"loaded {len(y)} / {len(stars)} stars; X {x.shape}, y {y.shape}")
    print(meta.groupby("label")[["kepmag", "fraction_removed_old_model", "fraction_removed"]].mean())

if __name__ == "__main__":
    process_stars_into_npy()
    #process_stars_into_npy(csv_path="data/ids_small.csv")