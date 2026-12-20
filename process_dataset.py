import signal
from concurrent.futures import ProcessPoolExecutor, as_completed
import lightkurve as lk
import numpy as np
import pandas as pd
from preprocess import Preprocess_error, preprocess_lightcurve

TIMEOUT_S = 180  # per star limit

class StarTimeout(Exception):
    pass

def _on_alarm(signum, frame):
    raise StarTimeout()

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
 
        x, info = preprocess_lightcurve(lc, bin_count)
        return ("ok", kic_id, label, x, kepmag, info["ls_period"], info["bls_period"],
                info["fraction_removed"], info["fraction_removed_old_model"])
    except Preprocess_error as error:
        return ("skip", kic_id, str(error))
    except StarTimeout:
        return ("skip", kic_id, f"timeout after {TIMEOUT_S}s")
    except Exception as error:
        return ("skip", kic_id, f"{type(error).__name__}: {error}")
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
