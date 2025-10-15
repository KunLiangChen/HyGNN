import pandas as pd
from collections import defaultdict
from datetime import timedelta
import os
import numpy as np
import scipy.sparse as sp

def build_monthly_meeting_graph(file_path, tau_hours=2, save_dir=None, num_users=None):
    df = pd.read_csv(
        file_path,
        sep="\t",
        header=None,
        names=["user", "time", "lat", "lon", "poi"]
    )
    df["time"] = pd.to_datetime(df["time"])
    df["month"] = df["time"].dt.to_period("M").astype(str)

    if num_users is None:
        num_users = df["user"].max() + 1

    monthly_graphs = defaultdict(set)
    tau = timedelta(hours=tau_hours)

    for (month, poi), group in df.groupby(["month", "poi"]):
        group = group.sort_values("time")
        users = group["user"].values
        times = group["time"].tolist()

        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                if times[j] - times[i] <= tau:
                    u, v = users[i], users[j]
                    if u != v:
                        edge = tuple(sorted((u, v)))
                        monthly_graphs[month].add(edge)
                else:
                    break

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

        for month, edges in monthly_graphs.items():
            txt_file = os.path.join(save_dir, f"meeting_edges_{month}.txt")
            with open(txt_file, "w") as f:
                for u, v in sorted(edges):
                    f.write(f"{u}\t{v}\n")

            if edges:
                rows, cols = zip(*edges)
                data = np.ones(len(rows), dtype=np.int8)
                adj = sp.coo_matrix(
                    (data, (rows, cols)), shape=(num_users, num_users)
                )
                adj = adj + adj.T
            else:
                adj = sp.coo_matrix((num_users, num_users))

            npz_file = os.path.join(save_dir, f"meeting_adj_{month}.npz")
            sp.save_npz(npz_file, adj)

    return monthly_graphs


if __name__ == "__main__":
    graphs = build_monthly_meeting_graph(
        "data/nyc/checkins_index.txt",
        tau_hours=2,
        save_dir="data/nyc/monthly_meeting_graphs"
    )

    for month, edges in graphs.items():
        print(f"{month}: {len(edges)} edges")
