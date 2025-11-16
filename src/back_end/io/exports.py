from pathlib import Path
import numpy as np


def enregistrer_deplacement_csv(t: np.ndarray, U: np.ndarray, savepath: str) -> None:
    # Fonction utilitaire : enregistre t et U dans un CSV 'savepath' (format ASCII)
    """Minimal ASCII-only CSV writer for backend use.

    Writes a CSV with columns: t,u_0,u_1,...,u_{n_nodes-1}.
    """
    out = Path(savepath)
    out.parent.mkdir(parents=True, exist_ok=True)

    if not isinstance(t, np.ndarray) or t.ndim != 1:
        raise ValueError("t must be a 1D numpy.ndarray of time instants")
    if not isinstance(U, np.ndarray) or U.ndim != 2:
        raise ValueError("U must be a 2D numpy.ndarray with shape (n_nodes, n_steps)")

    n_nodes, n_steps = int(U.shape[0]), int(U.shape[1])
    if t.shape[0] != n_steps:
        raise ValueError("t and U must have matching time dimension")

    data = np.empty((n_steps, 1 + n_nodes), dtype=float)
    data[:, 0] = t
    data[:, 1:] = U.T

    header = "t," + ",".join(f"u_{i}" for i in range(n_nodes))
    np.savetxt(out, data, delimiter=",", header=header, comments="", fmt="%.10e")


def append_deplacement_csv_block(t: np.ndarray, U: np.ndarray, savepath: str) -> None:
    """Append a block of time instants and displacements to a CSV file.

    If the file does not exist, a header is written. Otherwise the block is
    appended without a header. t must be 1D (n_steps,), U must be 2D
    (n_nodes, n_steps).
    """
    out = Path(savepath)
    out.parent.mkdir(parents=True, exist_ok=True)

    if not isinstance(t, np.ndarray) or t.ndim != 1:
        raise ValueError("t must be a 1D numpy.ndarray of time instants")
    if not isinstance(U, np.ndarray) or U.ndim != 2:
        raise ValueError("U must be a 2D numpy.ndarray with shape (n_nodes, n_steps)")

    n_nodes, n_steps = int(U.shape[0]), int(U.shape[1])
    if t.shape[0] != n_steps:
        raise ValueError("t and U must have matching time dimension")

    # prepare data block (rows = time steps)
    data = np.empty((n_steps, 1 + n_nodes), dtype=float)
    data[:, 0] = t
    data[:, 1:] = U.T

    header = "t," + ",".join(f"u_{i}" for i in range(n_nodes))

    # open in text mode and append (write header only if file missing)
    write_header = not out.exists()
    mode = "w" if write_header else "a"
    with open(out, mode, encoding="utf-8", newline="") as fh:
        if write_header:
            fh.write(header + "\n")
        # np.savetxt will write rows from the provided array
        # use fmt consistent with enregistrer_deplacement_csv
        np.savetxt(fh, data, delimiter=",", fmt="%.10e")
