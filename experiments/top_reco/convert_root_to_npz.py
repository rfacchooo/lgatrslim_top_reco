import argparse
import os
import numpy as np
import uproot
from tqdm import tqdm

NUM_SCALARS = 6  # [is_jet, is_electron, is_muon, is_neutrino, charge, b_tag]


def convert_root_to_npz(
    root_file_path,
    output_npz_path,
    tree_name="reco",
    train_frac=0.70,
    val_frac=0.15,
    seed=42,
    max_events=None,
):
    """
    Converts dileptonic ttbar ROOT events directly to .npz format containing:
    - Node kinematics [E, px, py, pz] in GeV (Cartesian Minkowski four-momenta)
    - Node scalar features (is_jet, is_electron, is_muon, is_neutrino, charge, b_tag)
    - Truth top kinematics [E, px, py, pz] in GeV as the regression target label
    - Auxiliary truth kinematics (nu, nubar, top, tbar) in [E, px, py, pz]
    """
    print(f"Opening ROOT file: {root_file_path}")
    file = uproot.open(root_file_path)
    if tree_name not in file:
        raise KeyError(f"Tree '{tree_name}' not found. Available keys: {file.keys()}")
    tree = file[tree_name]

    # Determine the number of events to process; defaults to all entries
    # in the tree unless capped by the optional max_events argument.
    total_entries = tree.num_entries
    if max_events is not None and max_events > 0:
        n_events = min(total_entries, max_events)
    else:
        n_events = total_entries
    print(f"Total entries in tree: {total_entries}, Processing: {n_events}")

    branches = [
        # Jets
        "jet_pt_NOSYS",
        "jet_eta",
        "jet_phi",
        "jet_e_NOSYS",
        "jet_GN2v01_pb",
        # Electrons
        "el_pt_NOSYS",
        "el_eta",
        "el_phi",
        "el_e_NOSYS",
        "el_charge",
        # Muons
        "mu_pt_NOSYS",
        "mu_eta",
        "mu_phi",
        "mu_e_NOSYS",
        "mu_charge",
        # Truth neutrinos from W decay
        "Ttbar_MC_Wdecay2_afterFSR_from_t_pt",
        "Ttbar_MC_Wdecay2_afterFSR_from_t_eta",
        "Ttbar_MC_Wdecay2_afterFSR_from_t_phi",
        "Ttbar_MC_Wdecay2_afterFSR_from_t_m",
        "Ttbar_MC_Wdecay2_afterFSR_from_tbar_pt",
        "Ttbar_MC_Wdecay2_afterFSR_from_tbar_eta",
        "Ttbar_MC_Wdecay2_afterFSR_from_tbar_phi",
        "Ttbar_MC_Wdecay2_afterFSR_from_tbar_m",
        # Truth tops
        "Ttbar_MC_t_afterFSR_pt",
        "Ttbar_MC_t_afterFSR_eta",
        "Ttbar_MC_t_afterFSR_phi",
        "Ttbar_MC_t_afterFSR_m",
        "Ttbar_MC_tbar_afterFSR_pt",
        "Ttbar_MC_tbar_afterFSR_eta",
        "Ttbar_MC_tbar_afterFSR_phi",
        "Ttbar_MC_tbar_afterFSR_m",
    ]

    print("Loading branch arrays...")
    data = tree.arrays(branches, entry_stop=n_events, library="np")

    event_kinematics = []
    event_scalars = []
    event_labels = []

    aux_nu = []
    aux_nubar = []
    aux_top = []
    aux_tbar = []

    print("Parsing physics objects and truth targets...")
    for i in tqdm(range(n_events)):
        p4_list = []
        scalar_list = []

        # 1. Reconstructed Jets
        n_jets = len(data["jet_pt_NOSYS"][i])
        for j in range(n_jets):
            pt = float(data["jet_pt_NOSYS"][i][j]) / 1000.0  # GeV
            eta = float(data["jet_eta"][i][j])
            phi = float(data["jet_phi"][i][j])
            e = float(data["jet_e_NOSYS"][i][j]) / 1000.0  # GeV
            px = pt * np.cos(phi)
            py = pt * np.sin(phi)
            pz = pt * np.sinh(eta)
            p4_list.append([e, px, py, pz])

            btag = (
                float(data["jet_GN2v01_pb"][i][j])
                if len(data["jet_GN2v01_pb"][i]) > j
                else 0.0
            )
            # [is_jet, is_electron, is_muon, is_neutrino, charge, b_tag]
            scalar_list.append([1.0, 0.0, 0.0, 0.0, 0.0, btag])

        # 2. Reconstructed Electrons
        n_els = len(data["el_pt_NOSYS"][i])
        for e_idx in range(n_els):
            pt = float(data["el_pt_NOSYS"][i][e_idx]) / 1000.0  # GeV
            eta = float(data["el_eta"][i][e_idx])
            phi = float(data["el_phi"][i][e_idx])
            e = float(data["el_e_NOSYS"][i][e_idx]) / 1000.0  # GeV
            px = pt * np.cos(phi)
            py = pt * np.sin(phi)
            pz = pt * np.sinh(eta)
            p4_list.append([e, px, py, pz])

            charge = float(data["el_charge"][i][e_idx])
            scalar_list.append([0.0, 1.0, 0.0, 0.0, charge, 0.0])

        # 3. Reconstructed Muons
        n_mus = len(data["mu_pt_NOSYS"][i])
        for m_idx in range(n_mus):
            pt = float(data["mu_pt_NOSYS"][i][m_idx]) / 1000.0  # GeV
            eta = float(data["mu_eta"][i][m_idx])
            phi = float(data["mu_phi"][i][m_idx])
            e = float(data["mu_e_NOSYS"][i][m_idx]) / 1000.0  # GeV
            px = pt * np.cos(phi)
            py = pt * np.sin(phi)
            pz = pt * np.sinh(eta)
            p4_list.append([e, px, py, pz])

            charge = float(data["mu_charge"][i][m_idx])
            scalar_list.append([0.0, 0.0, 1.0, 0.0, charge, 0.0])

        # 4. MC Truth Neutrino from top
        nu_pt = float(data["Ttbar_MC_Wdecay2_afterFSR_from_t_pt"][i]) / 1000.0
        nu_eta = float(data["Ttbar_MC_Wdecay2_afterFSR_from_t_eta"][i])
        nu_phi = float(data["Ttbar_MC_Wdecay2_afterFSR_from_t_phi"][i])
        nu_m = float(data["Ttbar_MC_Wdecay2_afterFSR_from_t_m"][i]) / 1000.0
        nu_e = np.sqrt((nu_pt * np.cosh(nu_eta)) ** 2 + nu_m**2)
        nu_px = nu_pt * np.cos(nu_phi)
        nu_py = nu_pt * np.sin(nu_phi)
        nu_pz = nu_pt * np.sinh(nu_eta)
        p4_list.append([nu_e, nu_px, nu_py, nu_pz])
        scalar_list.append([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        aux_nu.append([nu_e, nu_px, nu_py, nu_pz])

        # 5. MC Truth Anti-neutrino from anti-top
        nubar_pt = float(data["Ttbar_MC_Wdecay2_afterFSR_from_tbar_pt"][i]) / 1000.0
        nubar_eta = float(data["Ttbar_MC_Wdecay2_afterFSR_from_tbar_eta"][i])
        nubar_phi = float(data["Ttbar_MC_Wdecay2_afterFSR_from_tbar_phi"][i])
        nubar_m = float(data["Ttbar_MC_Wdecay2_afterFSR_from_tbar_m"][i]) / 1000.0
        nubar_e = np.sqrt((nubar_pt * np.cosh(nubar_eta)) ** 2 + nubar_m**2)
        nubar_px = nubar_pt * np.cos(nubar_phi)
        nubar_py = nubar_pt * np.sin(nubar_phi)
        nubar_pz = nubar_pt * np.sinh(nubar_eta)
        p4_list.append([nubar_e, nubar_px, nubar_py, nubar_pz])
        scalar_list.append([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        aux_nubar.append([nubar_e, nubar_px, nubar_py, nubar_pz])

        # 6. Truth Tops
        top_pt = float(data["Ttbar_MC_t_afterFSR_pt"][i]) / 1000.0
        top_eta = float(data["Ttbar_MC_t_afterFSR_eta"][i])
        top_phi = float(data["Ttbar_MC_t_afterFSR_phi"][i])
        top_m = float(data["Ttbar_MC_t_afterFSR_m"][i]) / 1000.0
        top_e = np.sqrt((top_pt * np.cosh(top_eta)) ** 2 + top_m**2)
        top_px = top_pt * np.cos(top_phi)
        top_py = top_pt * np.sin(top_phi)
        top_pz = top_pt * np.sinh(top_eta)
        aux_top.append([top_e, top_px, top_py, top_pz])

        tbar_pt = float(data["Ttbar_MC_tbar_afterFSR_pt"][i]) / 1000.0
        tbar_eta = float(data["Ttbar_MC_tbar_afterFSR_eta"][i])
        tbar_phi = float(data["Ttbar_MC_tbar_afterFSR_phi"][i])
        tbar_m = float(data["Ttbar_MC_tbar_afterFSR_m"][i]) / 1000.0
        tbar_e = np.sqrt((tbar_pt * np.cosh(tbar_eta)) ** 2 + tbar_m**2)
        tbar_px = tbar_pt * np.cos(tbar_phi)
        tbar_py = tbar_pt * np.sin(tbar_phi)
        tbar_pz = tbar_pt * np.sinh(tbar_eta)
        aux_tbar.append([tbar_e, tbar_px, tbar_py, tbar_pz])

        # Target label: Cartesian Minkowski four-momenta [E, px, py, pz] in GeV
        event_labels.append([top_e, top_px, top_py, top_pz])
        event_kinematics.append(np.array(p4_list, dtype=np.float32))
        event_scalars.append(np.array(scalar_list, dtype=np.float32))

    # Pad kinematics and scalars into dense arrays
    max_particles = max(len(k) for k in event_kinematics)
    print(f"Max particles per event: {max_particles}")

    kinematics_array = np.zeros((n_events, max_particles, 4), dtype=np.float32)
    scalars_array = np.zeros((n_events, max_particles, NUM_SCALARS), dtype=np.float32)
    labels_array = np.array(event_labels, dtype=np.float32)

    for i in range(n_events):
        n_p = len(event_kinematics[i])
        kinematics_array[i, :n_p, :] = event_kinematics[i]
        scalars_array[i, :n_p, :] = event_scalars[i]

    aux_nu = np.array(aux_nu, dtype=np.float32)
    aux_nubar = np.array(aux_nubar, dtype=np.float32)
    aux_top = np.array(aux_top, dtype=np.float32)
    aux_tbar = np.array(aux_tbar, dtype=np.float32)

    # Train / Val / Test split
    np.random.seed(seed)
    indices = np.random.permutation(n_events)
    n_train = int(train_frac * n_events)
    n_val = int(val_frac * n_events)

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    print(
        f"Split counts -> Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}"
    )

    out_dict = {
        "kinematics_train": kinematics_array[train_idx],
        "scalars_train": scalars_array[train_idx],
        "labels_train": labels_array[train_idx],
        "aux_nu_train": aux_nu[train_idx],
        "aux_nubar_train": aux_nubar[train_idx],
        "aux_top_train": aux_top[train_idx],
        "aux_tbar_train": aux_tbar[train_idx],
        "kinematics_val": kinematics_array[val_idx],
        "scalars_val": scalars_array[val_idx],
        "labels_val": labels_array[val_idx],
        "aux_nu_val": aux_nu[val_idx],
        "aux_nubar_val": aux_nubar[val_idx],
        "aux_top_val": aux_top[val_idx],
        "aux_tbar_val": aux_tbar[val_idx],
        "kinematics_test": kinematics_array[test_idx],
        "scalars_test": scalars_array[test_idx],
        "labels_test": labels_array[test_idx],
        "aux_nu_test": aux_nu[test_idx],
        "aux_nubar_test": aux_nubar[test_idx],
        "aux_top_test": aux_top[test_idx],
        "aux_tbar_test": aux_tbar[test_idx],
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_npz_path)), exist_ok=True)
    print(f"Saving compressed npz file to: {output_npz_path}")
    np.savez_compressed(output_npz_path, **out_dict)
    print("Done! Conversion finished successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert dileptonic ttbar ROOT ntuples directly to .npz dataset"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="/eos/home-h/haque/Ex1/run_140926.root",
        help="Path to input .root file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/topreco_run_140926.npz",
        help="Path to output .npz file",
    )
    parser.add_argument(
        "--tree",
        type=str,
        default="reco",
        help="ROOT TTree name",
    )
    parser.add_argument(
        "--train-frac",
        type=float,
        default=0.70,
        help="Fraction of events for training",
    )
    parser.add_argument(
        "--val-frac",
        type=float,
        default=0.15,
        help="Fraction of events for validation",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for splitting",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=None,
        help="Maximum events to convert (optional)",
    )

    args = parser.parse_args()
    convert_root_to_npz(
        root_file_path=args.input,
        output_npz_path=args.output,
        tree_name=args.tree,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        seed=args.seed,
        max_events=args.max_events,
    )
