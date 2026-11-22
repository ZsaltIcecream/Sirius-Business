from astroquery.vizier import Vizier as viz
import os
import pandas as pd

STAR_PRESAMPLE_SIZE: int = 2000
ECLIPSE_BINARY_FILTER = "Per < 45"
PULSATOR_FILTER = "dSct == 1"
QUIET_FILTER = "`log(g)` >= 3.5 and `log(g)` <= 5" 


def catalog_cache(vizier, catalog_name, cache_directory="data/catalog_cache") -> pd.DataFrame:
    os.makedirs(cache_directory, exist_ok=True)
    path = os.path.join(cache_directory, catalog_name.replace("/", "_") + ".csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    catalog = vizier.get_catalogs(catalog_name)[0].to_pandas()
    catalog.to_csv(path, index=False)
    return catalog

def data_filter(data, filter_query, name="name not specified"):
    filtered = data.query(filter_query) if filter_query else data
    print(f"{name} : {len(data)} -> {len(filtered)} after")
    return filtered

def sample_ids(data, number, seed=None):
    data_local = data[["KIC"]].dropna().drop_duplicates()
    return data_local.sample(n=min(number, len(data)), random_state=seed)

def get_data_3_types(sample_size_per=50):
    v = viz(row_limit=-1, timeout=60)
    #IN CASE OF A FRENCH COLLAPSE
    #v.VIZIER_SERVER = "vizier.cfa.harvard.edu"
    print("Getting Eclipse Binaries")
    #J/AJ/151/68/catalog, kepler eclipsing binary catalog
    try:
        eclipse_binary: pd.DataFrame = catalog_cache(v, "J/AJ/151/68/catalog")
    except Exception as error:
        print(f"French catalog not reachable, using mirror, Error code: {error}\nnext fetch in progress...")
        v.VIZIER_SERVER = "vizier.cfa.harvard.edu"
        eclipse_binary = catalog_cache(v, "J/AJ/151/68/catalog")
    
    data_eclipse_binary = sample_ids(data_filter(eclipse_binary, ECLIPSE_BINARY_FILTER, "EB"), sample_size_per)
    data_eclipse_binary["label"] = 0

    print("Getting pulsating stars")   

    #J/MNRAS/485/2380 pulsating star catalog mixed with other stars, recheck the catalogs to make sure data is good TODO
    pulsators : pd.DataFrame = catalog_cache(v, "J/MNRAS/485/2380")
    data_pulsators = sample_ids(data_filter(pulsators, PULSATOR_FILTER, "Pulse"), sample_size_per)
    data_pulsators["label"] = 2

    print("Getting quiet stars")

    #J/ApJS/211/2 general quiet stars catalog TODO type declarations
    quiets : pd.DataFrame = catalog_cache(v, "J/ApJS/211/2")
    already_combed = set(eclipse_binary["KIC"]) | set(pulsators["KIC"])
    quiets = quiets[~quiets["KIC"].isin(already_combed)]
    data_quiets = sample_ids(data_filter(quiets, QUIET_FILTER, "Quiets"), sample_size_per * 2)
    data_quiets["label"] = 1

    full_data = pd.concat([data_eclipse_binary, data_quiets, data_pulsators], ignore_index=True)
    full_data = full_data.rename(columns={"KIC": "kic_id"})
    full_data["kic_id"] = full_data["kic_id"].astype(int)
    #set random_state= if you want reproducable results
    return full_data.sample(frac=1.0).reset_index(drop=True)


data = get_data_3_types(STAR_PRESAMPLE_SIZE)
print(f"total data points: {len(data)}")
print(data["label"].value_counts())
filename = "data/ids_with_label.csv"
data.to_csv(filename, index=False)