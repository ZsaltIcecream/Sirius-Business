from astroquery.vizier import Vizier as viz
import pandas as pd

def sample_ids(data, number, seed=None):
    data_local = data[["KIC"]].dropna().drop_duplicates()
    return data_local.sample(n=min(number, len(data)), random_state=seed)

def get_data_3_types(sample_size_per=50):
    v = viz(row_limit=-1)
    
    print("Getting Eclipse Binaries")
    #J/AJ/151/68/catalog, kepler eclipsing binary catalog
    eclipse_binary = v.get_catalogs("J/AJ/151/68/catalog")[0].to_pandas()
    data_eclipse_binary = sample_ids(eclipse_binary, sample_size_per)
    data_eclipse_binary["label"] = 0

    print("Getting pulsating stars")   

    #J/ApJS/211/2, pulsating start catalog, added other one since I was getting empty table issue
    pulsator_table = v.get_catalogs("J/AJ/149/68")
    pulsators = pulsator_table[0].to_pandas()
    data_pulsators = sample_ids(pulsators, sample_size_per)
    data_pulsators["label"] = 2

    print("Getting quiet stars")

    #general stars catalog
    quiets = v.get_catalogs("J/ApJS/211/2")[0].to_pandas()
    already_combed = set(eclipse_binary["KIC"]) | set(pulsators["KIC"])
    quiets = quiets[~quiets["KIC"].isin(already_combed)]
    data_quiets = sample_ids(quiets, sample_size_per * 4)
    data_quiets["label"] = 1

    full_data = pd.concat([data_eclipse_binary, data_quiets, data_pulsators], ignore_index=True)
    full_data = full_data.rename(columns={"KIC": "kic_id"})
    full_data["kic_id"] = full_data["kic_id"].astype(int)
    #set random_state= if you want reproducable results
    return full_data.sample(frac=1.0).reset_index(drop=True)


data = get_data_3_types(50)
print(f"total data points: {len(data)}")
print(data["label"].value_counts())
filename = "data/ids_with_label.csv"
data.to_csv(filename, index=False)