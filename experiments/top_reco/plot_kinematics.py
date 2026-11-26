import argparse
import glob
import os
import matplotlib
matplotlib.use("Agg")  # Headless mode for remote server execution (prevents X11 hang)
import matplotlib.pyplot as plt
import numpy as np

FONTSIZE = 14
FONTSIZE_LEGEND = 12
FONTSIZE_TICK = 11


def cartesian_to_collider(p4, eps=1e-8):
    """
    Convert Cartesian four-momenta (E, px, py, pz) to collider coordinates (pt, eta, phi, e).
    Supports array shapes (N, 4) or individual arrays.
    """
    e = p4[..., 0]
    px = p4[..., 1]
    py = p4[..., 2]
    pz = p4[..., 3]
    pt = np.sqrt(px**2 + py**2)
    phi = np.arctan2(py, px)
    eta = np.arcsinh(pz / (pt + eps))
    return pt, eta, phi, e


def cartesian_to_mass(e, px, py, pz):
    """
    Calculate invariant mass: m = sqrt(max(0, E^2 - (px^2 + py^2 + pz^2))).
    """
    p_sq = px**2 + py**2 + pz**2
    return np.sqrt(np.maximum(0.0, e**2 - p_sq))


def plot_mass_spectrum(m_true, m_reco, output_path, title=None, xrange=[120, 220], bins=80, dpi=300):
    fig, ax = plt.subplots(figsize=(7.5, 5.5))

    mask = np.isfinite(m_true) & np.isfinite(m_reco)
    mt = m_true[mask]
    mr = m_reco[mask]

    # Dynamically expand xrange if reconstructed mass distribution extends beyond [120, 220]
    if xrange == [120, 220] and len(mr) > 0:
        p_min = float(np.percentile(mr, 0.5))
        p_max = float(np.percentile(mr, 99.5))
        if p_min < 115 or p_max > 225:
            xrange = [max(0.0, min(100.0, p_min * 0.9)), max(250.0, p_max * 1.1)]

    mean_true = float(np.mean(mt))
    std_true = float(np.std(mt))
    mean_reco = float(np.mean(mr))
    std_reco = float(np.std(mr))
    mae = float(np.mean(np.abs(mr - mt)))
    rmse = float(np.sqrt(np.mean((mr - mt) ** 2)))

    counts_true, _, _ = ax.hist(
        mt,
        bins=bins,
        range=xrange,
        histtype="step",
        linewidth=2,
        color="black",
        label="Truth Top",
    )
    counts_reco, _, _ = ax.hist(
        mr,
        bins=bins,
        range=xrange,
        alpha=0.6,
        color="#0343DE",
        label="Reconstructed",
    )

    # 1. Title at the top above canvas
    plot_title = title if title else "Top Quark Reconstruction (LGATrSlim)"
    ax.set_title(plot_title, fontsize=FONTSIZE + 1, fontweight="bold", pad=15)

    # 2. Generous headroom so peak never collides with table/legend
    max_count = max(np.max(counts_true), np.max(counts_reco)) if len(counts_true) > 0 else 1.0
    ax.set_ylim(0, max_count * 1.45)
    ax.set_xlim(xrange)
    ax.set_xlabel("Top Mass [GeV]", fontsize=FONTSIZE)
    ax.set_ylabel("Events", fontsize=FONTSIZE)

    # 3. Legend on the upper left
    ax.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.95,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=FONTSIZE_LEGEND,
    )

    # 4. Separate table on the top right side for values and errors (includes mean for mass)
    col_labels = ["Metric", "Truth Top", "Reco Top"]
    table_data = [
        ["Mean", f"{mean_true:.2f} GeV", f"{mean_reco:.2f} GeV"],
        ["Std Dev", f"{std_true:.2f} GeV", f"{std_reco:.2f} GeV"],
        ["MAE", "—", f"{mae:.2f} GeV"],
        ["RMSE", "—", f"{rmse:.2f} GeV"],
    ]
    tab = ax.table(
        cellText=table_data,
        colLabels=col_labels,
        colLoc="center",
        cellLoc="center",
        loc="upper right",
        bbox=[0.55, 0.65, 0.43, 0.30],
    )
    tab.auto_set_font_size(False)
    tab.set_fontsize(FONTSIZE_TICK - 1)

    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor("#bbbbbb")
        cell.set_linewidth(1.0)
        if r == 0:
            cell.set_text_props(weight="bold", color="black")
            if c == 1:
                cell.set_facecolor("#f0f0f0")
            elif c == 2:
                cell.set_facecolor("#d6e4ff")
            else:
                cell.set_facecolor("#e8e8e8")
        else:
            cell.set_facecolor("white")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", dpi=dpi)
    print(f"Saved mass spectrum plot: {output_path}")

    # Also save PDF version if output_path is PNG
    if output_path.endswith(".png"):
        pdf_path = output_path[:-4] + ".pdf"
        fig.savefig(pdf_path, bbox_inches="tight")
        print(f"Saved mass spectrum PDF: {pdf_path}")

    plt.close(fig)


def plot_four_momenta_grid(
    e_true, e_reco,
    pt_true, pt_reco,
    phi_true, phi_reco,
    eta_true, eta_reco,
    output_path,
    title=None,
    dpi=300,
):
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))

    components = [
        (axes[0, 0], "Top Energy E", "Top E [GeV]", e_true, e_reco, "E"),
        (axes[0, 1], "Top Transverse Momentum pT", "Top pT [GeV]", pt_true, pt_reco, "pt"),
        (axes[1, 0], "Top Azimuthal Angle phi", "Top phi [rad]", phi_true, phi_reco, "phi"),
        (axes[1, 1], "Top Pseudorapidity eta", "Top eta", eta_true, eta_reco, "eta"),
    ]

    for ax, sub_title, xlabel, val_true, val_reco, comp_type in components:
        mask = np.isfinite(val_true) & np.isfinite(val_reco)
        vt = val_true[mask]
        vr = val_reco[mask]

        std_t = float(np.std(vt))
        std_r = float(np.std(vr))

        if comp_type == "E":
            mae = float(np.mean(np.abs(vr - vt)))
            rmse = float(np.sqrt(np.mean((vr - vt) ** 2)))
            x_min = max(0.0, min(float(np.percentile(vt, 0.5)), float(np.percentile(vr, 0.5))) * 0.9)
            x_max = max(float(np.percentile(vt, 99.5)), float(np.percentile(vr, 99.5))) * 1.1
            xrange = [x_min, x_max]
            table_data = [
                ["Std Dev", f"{std_t:.1f} GeV", f"{std_r:.1f} GeV"],
                ["MAE", "—", f"{mae:.2f} GeV"],
                ["RMSE", "—", f"{rmse:.2f} GeV"],
            ]
        elif comp_type == "pt":
            mae = float(np.mean(np.abs(vr - vt)))
            rmse = float(np.sqrt(np.mean((vr - vt) ** 2)))
            pt_max = max(float(np.percentile(vt, 99.5)), float(np.percentile(vr, 99.5))) * 1.15
            xrange = [0, max(pt_max, 300.0)]
            table_data = [
                ["Std Dev", f"{std_t:.1f} GeV", f"{std_r:.1f} GeV"],
                ["MAE", "—", f"{mae:.2f} GeV"],
                ["RMSE", "—", f"{rmse:.2f} GeV"],
            ]
        elif comp_type == "phi":
            diff_phi = np.arctan2(np.sin(vr - vt), np.cos(vr - vt))
            mae = float(np.mean(np.abs(diff_phi)))
            rmse = float(np.sqrt(np.mean(diff_phi ** 2)))
            xrange = [-3.15, 3.15]
            table_data = [
                ["Std Dev", f"{std_t:.2f} rad", f"{std_r:.2f} rad"],
                ["MAE", "—", f"{mae:.3f} rad"],
                ["RMSE", "—", f"{rmse:.3f} rad"],
            ]
        elif comp_type == "eta":
            diff_eta = vr - vt
            mae = float(np.mean(np.abs(diff_eta)))
            rmse = float(np.sqrt(np.mean(diff_eta ** 2)))
            xrange = [-4.0, 4.0]
            table_data = [
                ["Std Dev", f"{std_t:.2f}", f"{std_r:.2f}"],
                ["MAE", "—", f"{mae:.3f}"],
                ["RMSE", "—", f"{rmse:.3f}"],
            ]

        counts_t, _, _ = ax.hist(
            vt,
            bins=50,
            range=xrange,
            histtype="step",
            linewidth=2,
            color="black",
            label="Truth Top",
        )
        counts_r, _, _ = ax.hist(
            vr,
            bins=50,
            range=xrange,
            alpha=0.6,
            color="#0343DE",
            label="Reconstructed",
        )

        # 1. Subplot Title at the top
        ax.set_title(sub_title, fontsize=FONTSIZE - 1, fontweight="bold", pad=10)

        # 2. Ample headroom so peak never collides with table/legend
        max_c = max(np.max(counts_t), np.max(counts_r)) if len(counts_t) > 0 else 1.0
        ax.set_ylim(0, max_c * 1.48)
        ax.set_xlabel(xlabel, fontsize=FONTSIZE)
        ax.set_ylabel("Events", fontsize=FONTSIZE)
        ax.set_xlim(xrange)

        # 3. Legend on the upper left (no mean)
        ax.legend(
            loc="upper left",
            frameon=True,
            framealpha=0.95,
            facecolor="white",
            edgecolor="#cccccc",
            fontsize=FONTSIZE_TICK,
        )

        # 4. Separate table of statistics on the top right (no mean)
        col_labels = ["Metric", "Truth", "Reco"]
        tab = ax.table(
            cellText=table_data,
            colLabels=col_labels,
            colLoc="center",
            cellLoc="center",
            loc="upper right",
            bbox=[0.52, 0.64, 0.46, 0.30],
        )
        tab.auto_set_font_size(False)
        tab.set_fontsize(FONTSIZE_TICK - 2)

        for (r, c), cell in tab.get_celld().items():
            cell.set_edgecolor("#bbbbbb")
            cell.set_linewidth(1.0)
            if r == 0:
                cell.set_text_props(weight="bold", color="black")
                if c == 1:
                    cell.set_facecolor("#f0f0f0")
                elif c == 2:
                    cell.set_facecolor("#d6e4ff")
                else:
                    cell.set_facecolor("#e8e8e8")
            else:
                cell.set_facecolor("white")

    main_title = title if title else "Top Quark 4-Momentum Kinematics in Collider Coordinates (E, pT, phi, eta)"
    fig.suptitle(main_title, fontsize=FONTSIZE + 2, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, bbox_inches="tight", dpi=dpi)
    print(f"Saved four-momenta grid plot: {output_path}")

    # Also save PDF version if output_path is PNG
    if output_path.endswith(".png"):
        pdf_path = output_path[:-4] + ".pdf"
        fig.savefig(pdf_path, bbox_inches="tight")
        print(f"Saved four-momenta grid PDF: {pdf_path}")

    plt.close(fig)


def extract_kinematics(data, mode="auto"):
    """
    Extract kinematics from npz data dictionary.
    Handles Cartesian four-momenta (E, px, py, pz) and converts them to
    collider coordinates (E, pt, phi, eta) and invariant mass.

    Returns:
        dict with keys:
            e_true, e_reco,
            pt_true, pt_reco,
            phi_true, phi_reco,
            eta_true, eta_reco,
            m_true, m_reco,
            px_true, px_reco (optional),
            py_true, py_reco (optional),
            pz_true, pz_reco (optional)
    """
    keys = list(data.keys())
    print(f"Discovered keys in npz: {keys}")

    # Case 1: Explicit Cartesian components are present in data
    has_cartesian_components = all(k in data for k in ["px_true", "py_true", "pz_true", "e_true"])
    has_reco_cartesian = (
        all(k in data for k in ["px_reco", "py_reco", "pz_reco", "e_reco"]) or
        all(k in data for k in ["px_pred", "py_pred", "pz_pred", "e_pred"])
    )

    if has_cartesian_components and has_reco_cartesian and mode != "collider":
        print("-> Found explicit Cartesian components (E, px, py, pz). Converting to collider coordinates...")
        e_true = np.asarray(data["e_true"])
        px_true = np.asarray(data["px_true"])
        py_true = np.asarray(data["py_true"])
        pz_true = np.asarray(data["pz_true"])

        e_reco = np.asarray(data["e_reco"] if "e_reco" in data else data["e_pred"])
        px_reco = np.asarray(data["px_reco"] if "px_reco" in data else data["px_pred"])
        py_reco = np.asarray(data["py_reco"] if "py_reco" in data else data["py_pred"])
        pz_reco = np.asarray(data["pz_reco"] if "pz_reco" in data else data["pz_pred"])

        pt_true = np.sqrt(px_true**2 + py_true**2)
        pt_reco = np.sqrt(px_reco**2 + py_reco**2)
        phi_true = np.arctan2(py_true, px_true)
        phi_reco = np.arctan2(py_reco, px_reco)
        eta_true = np.arcsinh(pz_true / (pt_true + 1e-8))
        eta_reco = np.arcsinh(pz_reco / (pt_reco + 1e-8))

        m_true = cartesian_to_mass(e_true, px_true, py_true, pz_true)
        m_reco = cartesian_to_mass(e_reco, px_reco, py_reco, pz_reco)

        return {
            "e_true": e_true, "e_reco": e_reco,
            "pt_true": pt_true, "pt_reco": pt_reco,
            "phi_true": phi_true, "phi_reco": phi_reco,
            "eta_true": eta_true, "eta_reco": eta_reco,
            "m_true": m_true, "m_reco": m_reco,
            "px_true": px_true, "px_reco": px_reco,
            "py_true": py_true, "py_reco": py_reco,
            "pz_true": pz_true, "pz_reco": pz_reco,
        }

    # Case 2: 4-momentum array is present (p4_true / p4_reco or labels_true / labels_predict)
    p4_true = None
    p4_reco = None
    for k_t, k_r in [
        ("p4_true", "p4_reco"),
        ("p4_true", "p4_pred"),
        ("labels_true", "labels_predict"),
        ("y_true", "y_pred"),
        ("targets", "predictions"),
    ]:
        if k_t in data and k_r in data:
            p4_true = np.asarray(data[k_t])
            p4_reco = np.asarray(data[k_r])
            print(f"-> Found 4-momentum arrays: '{k_t}' and '{k_r}' with shape {p4_true.shape}")
            break

    if p4_true is not None and p4_reco is not None:
        if p4_true.ndim == 1 and len(p4_true) == 4:
            p4_true = p4_true.reshape(1, 4)
            p4_reco = p4_reco.reshape(1, 4)

        # Determine whether 4-vector is Cartesian (E, px, py, pz) or Collider (pt, eta, phi, e)
        is_cartesian = True
        if mode == "cartesian":
            is_cartesian = True
        elif mode == "collider":
            is_cartesian = False
        else:
            # Auto-detect: In collider coordinates, phi is bounded in [-pi, pi] (~[-3.15, 3.15])
            # and eta is bounded typically in [-5, 5]. In Cartesian, px and py exceed 10-100 GeV.
            max_col1 = float(np.percentile(np.abs(p4_true[:, 1]), 95))
            max_col2 = float(np.percentile(np.abs(p4_true[:, 2]), 95))
            if max_col2 > 3.5 or max_col1 > 10.0:
                is_cartesian = True
            elif (p4_true[:, 0] >= 0).all() and max_col2 <= 3.2 and max_col1 <= 6.0:
                is_cartesian = False

        if is_cartesian:
            print("-> Detected Cartesian four-momenta (E, px, py, pz). Converting to collider coordinates...")
            e_true, px_true, py_true, pz_true = p4_true[:, 0], p4_true[:, 1], p4_true[:, 2], p4_true[:, 3]
            e_reco, px_reco, py_reco, pz_reco = p4_reco[:, 0], p4_reco[:, 1], p4_reco[:, 2], p4_reco[:, 3]

            pt_true, eta_true, phi_true, e_true = cartesian_to_collider(p4_true)
            pt_reco, eta_reco, phi_reco, e_reco = cartesian_to_collider(p4_reco)

            m_true = cartesian_to_mass(e_true, px_true, py_true, pz_true)
            m_reco = cartesian_to_mass(e_reco, px_reco, py_reco, pz_reco)

            return {
                "e_true": e_true, "e_reco": e_reco,
                "pt_true": pt_true, "pt_reco": pt_reco,
                "phi_true": phi_true, "phi_reco": phi_reco,
                "eta_true": eta_true, "eta_reco": eta_reco,
                "m_true": m_true, "m_reco": m_reco,
                "px_true": px_true, "px_reco": px_reco,
                "py_true": py_true, "py_reco": py_reco,
                "pz_true": pz_true, "pz_reco": pz_reco,
            }
        else:
            print("-> Detected collider coordinates (pt, eta, phi, e). Extracting components...")
            pt_true, eta_true, phi_true = p4_true[:, 0], p4_true[:, 1], p4_true[:, 2]
            pt_reco, eta_reco, phi_reco = p4_reco[:, 0], p4_reco[:, 1], p4_reco[:, 2]
            if p4_true.shape[1] > 3:
                e_true = p4_true[:, 3]
                e_reco = p4_reco[:, 3]
            else:
                px_t = pt_true * np.cos(phi_true)
                py_t = pt_true * np.sin(phi_true)
                pz_t = pt_true * np.sinh(eta_true)
                e_true = np.sqrt(px_t**2 + py_t**2 + pz_t**2 + 172.5**2)
                px_r = pt_reco * np.cos(phi_reco)
                py_r = pt_reco * np.sin(phi_reco)
                pz_r = pt_reco * np.sinh(eta_reco)
                e_reco = np.sqrt(px_r**2 + py_r**2 + pz_r**2 + 172.5**2)

            p_sq_true = pt_true**2 * np.cosh(eta_true)**2
            m_true = np.sqrt(np.maximum(0.0, e_true**2 - p_sq_true))
            p_sq_reco = pt_reco**2 * np.cosh(eta_reco)**2
            m_reco = np.sqrt(np.maximum(0.0, e_reco**2 - p_sq_reco))

            return {
                "e_true": e_true, "e_reco": e_reco,
                "pt_true": pt_true, "pt_reco": pt_reco,
                "phi_true": phi_true, "phi_reco": phi_reco,
                "eta_true": eta_true, "eta_reco": eta_reco,
                "m_true": m_true, "m_reco": m_reco,
            }

    # Case 3: Explicit collider components are already in file
    has_collider = all(k in data for k in ["e_true", "e_reco", "pt_true", "pt_reco", "phi_true", "phi_reco", "eta_true", "eta_reco"])
    if has_collider:
        print("-> Found pre-existing collider components in npz. Extracting...")
        e_true = np.asarray(data["e_true"])
        e_reco = np.asarray(data["e_reco"])
        pt_true = np.asarray(data["pt_true"])
        pt_reco = np.asarray(data["pt_reco"])
        phi_true = np.asarray(data["phi_true"])
        phi_reco = np.asarray(data["phi_reco"])
        eta_true = np.asarray(data["eta_true"])
        eta_reco = np.asarray(data["eta_reco"])

        if "m_true" in data and "m_reco" in data:
            m_true = np.asarray(data["m_true"])
            m_reco = np.asarray(data["m_reco"])
        else:
            p_sq_true = pt_true**2 * np.cosh(eta_true)**2
            m_true = np.sqrt(np.maximum(0.0, e_true**2 - p_sq_true))
            p_sq_reco = pt_reco**2 * np.cosh(eta_reco)**2
            m_reco = np.sqrt(np.maximum(0.0, e_reco**2 - p_sq_reco))

        return {
            "e_true": e_true, "e_reco": e_reco,
            "pt_true": pt_true, "pt_reco": pt_reco,
            "phi_true": phi_true, "phi_reco": phi_reco,
            "eta_true": eta_true, "eta_reco": eta_reco,
            "m_true": m_true, "m_reco": m_reco,
        }

    raise KeyError(
        f"Could not identify four-momenta kinematics in file keys: {keys}. "
        "Expected Cartesian components (e, px, py, pz) or arrays (p4_true, p4_reco, labels_true, labels_predict)."
    )


def print_summary_table(kin):
    """
    Print a summary table of MAE and RMSE metrics for all kinematics.
    """
    print("\n" + "=" * 65)
    print(" TOP RECONSTRUCTION EVALUATION METRICS (COLLIDER & INVARIANT MASS)")
    print("=" * 65)
    print(f" {'Variable':<18} | {'Truth Mean':<12} | {'Reco Mean':<12} | {'MAE':<10} | {'RMSE':<10}")
    print("-" * 65)

    def calc_metrics(vt, vr, is_angular=False):
        mask = np.isfinite(vt) & np.isfinite(vr)
        t, r = vt[mask], vr[mask]
        mean_t = np.mean(t)
        mean_r = np.mean(r)
        if is_angular:
            diff = np.arctan2(np.sin(r - t), np.cos(r - t))
        else:
            diff = r - t
        mae = np.mean(np.abs(diff))
        rmse = np.sqrt(np.mean(diff**2))
        return mean_t, mean_r, mae, rmse

    # Mass
    mt_mean, mr_mean, m_mae, m_rmse = calc_metrics(kin["m_true"], kin["m_reco"])
    print(f" {'Top Mass [GeV]':<18} | {mt_mean:<12.2f} | {mr_mean:<12.2f} | {m_mae:<10.2f} | {m_rmse:<10.2f}")

    # Energy
    et_mean, er_mean, e_mae, e_rmse = calc_metrics(kin["e_true"], kin["e_reco"])
    print(f" {'Energy E [GeV]':<18} | {et_mean:<12.2f} | {er_mean:<12.2f} | {e_mae:<10.2f} | {e_rmse:<10.2f}")

    # pT
    pt_t_mean, pt_r_mean, pt_mae, pt_rmse = calc_metrics(kin["pt_true"], kin["pt_reco"])
    print(f" {'pT [GeV]':<18} | {pt_t_mean:<12.2f} | {pt_r_mean:<12.2f} | {pt_mae:<10.2f} | {pt_rmse:<10.2f}")

    # phi
    phi_t_mean, phi_r_mean, phi_mae, phi_rmse = calc_metrics(kin["phi_true"], kin["phi_reco"], is_angular=True)
    print(f" {'phi [rad]':<18} | {phi_t_mean:<12.3f} | {phi_r_mean:<12.3f} | {phi_mae:<10.3f} | {phi_rmse:<10.3f}")

    # eta
    eta_t_mean, eta_r_mean, eta_mae, eta_rmse = calc_metrics(kin["eta_true"], kin["eta_reco"])
    print(f" {'eta':<18} | {eta_t_mean:<12.3f} | {eta_r_mean:<12.3f} | {eta_mae:<10.3f} | {eta_rmse:<10.3f}")

    # Cartesian if available
    if "px_true" in kin:
        print("-" * 65)
        for comp, name in [("px", "px [GeV]"), ("py", "py [GeV]"), ("pz", "pz [GeV]")]:
            ct_mean, cr_mean, c_mae, c_rmse = calc_metrics(kin[f"{comp}_true"], kin[f"{comp}_reco"])
            print(f" {name:<18} | {ct_mean:<12.2f} | {cr_mean:<12.2f} | {c_mae:<10.2f} | {c_rmse:<10.2f}")

    print("=" * 65 + "\n")


def find_all_npz():
    patterns = [
        "runs/**/plots_*/reconstructed_masses.npz",
        "runs/**/plots_*/reconstructed_kinematics.npz",
        "runs/**/reconstructed_masses.npz",
        "runs/**/reconstructed_kinematics.npz",
        "plots/**/reconstructed_masses.npz",
        "plots/**/reconstructed_kinematics.npz",
    ]
    candidates = []
    seen = set()
    for pat in patterns:
        for p in glob.glob(pat, recursive=True):
            norm = os.path.normpath(p)
            if norm not in seen and os.path.isfile(norm):
                seen.add(norm)
                candidates.append(norm)
    candidates.sort(key=os.path.getmtime, reverse=True)
    return candidates


def main():
    parser = argparse.ArgumentParser(
        description="Load Cartesian four-momenta results, convert to collider coordinates (E, pT, phi, eta) and plot them"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to a specific reconstructed_masses.npz or reconstructed_kinematics.npz file.",
    )
    parser.add_argument(
        "--run",
        type=str,
        default=None,
        help="Specific run name or ID to plot (e.g. --run 4149 or --run LGATrSlim_4149).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all available runs that have a saved reconstructed kinematics npz file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory where plots will be saved. Defaults to input file's directory.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help="Optional main plot title",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="DPI for exported PNG images",
    )
    parser.add_argument(
        "--cartesian",
        action="store_true",
        help="Force interpreting inputs as Cartesian four-momenta (E, px, py, pz) and convert to collider.",
    )
    parser.add_argument(
        "--collider",
        action="store_true",
        help="Force interpreting inputs as collider coordinates (pt, eta, phi, e).",
    )
    args = parser.parse_args()

    candidates = find_all_npz()

    if args.list:
        print("\nAvailable runs with saved reconstructed kinematics:")
        if not candidates:
            print("  (No reconstructed_masses.npz or reconstructed_kinematics.npz files found in runs/)")
        else:
            for i, c in enumerate(candidates):
                print(f"  [{i}] {c}")
        return

    npz_path = args.input

    if npz_path is None and args.run is not None:
        matches = [c for c in candidates if args.run in c]
        if not matches:
            raise FileNotFoundError(
                f"No runs matching '{args.run}' found in {len(candidates)} available files. "
                f"Run with --list to see available runs."
            )
        npz_path = matches[0]
        print(f"Matched run '{args.run}': {npz_path}")

    if npz_path is None:
        if not candidates:
            raise FileNotFoundError(
                "Could not find any 'reconstructed_masses.npz' or 'reconstructed_kinematics.npz' in runs/. "
                "Please specify path with --input <path_to_npz>."
            )
        print(f"\nFound {len(candidates)} run(s) with saved data:")
        for i, c in enumerate(candidates[:5]):
            print(f"  {'-> (Latest)' if i == 0 else '   '} {c}")
        if len(candidates) > 5:
            print(f"   ... and {len(candidates) - 5} older run(s)")
        npz_path = candidates[0]
        print(f"\nAuto-selected latest run: {npz_path}")
        print("(To pick a different run, pass: --run <run_id> or --input <path>)\n")

    if not os.path.isfile(npz_path):
        raise FileNotFoundError(f"Input file not found: {npz_path}")

    out_dir = args.output_dir
    if out_dir is None:
        out_dir = os.path.dirname(os.path.abspath(npz_path))
    os.makedirs(out_dir, exist_ok=True)

    print(f"Loading data from: {npz_path}")
    data = np.load(npz_path)

    mode = "cartesian" if args.cartesian else ("collider" if args.collider else "auto")
    kin = extract_kinematics(data, mode=mode)

    # Print clean evaluation table to terminal
    print_summary_table(kin)

    # Save converted collider kinematics to an npz file in output directory
    converted_npz = os.path.join(out_dir, "reconstructed_collider_kinematics.npz")
    np.savez(
        converted_npz,
        e_true=kin["e_true"], e_reco=kin["e_reco"],
        pt_true=kin["pt_true"], pt_reco=kin["pt_reco"],
        phi_true=kin["phi_true"], phi_reco=kin["phi_reco"],
        eta_true=kin["eta_true"], eta_reco=kin["eta_reco"],
        m_true=kin["m_true"], m_reco=kin["m_reco"],
    )
    print(f"Saved converted collider kinematics array: {converted_npz}")

    # Plot 1: Mass spectrum
    mass_png = os.path.join(out_dir, "mass_spectrum.png")
    mass_title = args.title if args.title else "Top Quark Invariant Mass Spectrum"
    plot_mass_spectrum(
        kin["m_true"],
        kin["m_reco"],
        output_path=mass_png,
        title=mass_title,
        dpi=args.dpi,
    )

    # Plot 2: 4-Momenta Collider Kinematics Grid (E, pT, phi, eta)
    four_momenta_png = os.path.join(out_dir, "four_momenta_spectrum.png")
    kin_title = args.title if args.title else "Top Quark 4-Momentum Kinematics in Collider Coordinates (E, pT, phi, eta)"
    plot_four_momenta_grid(
        kin["e_true"], kin["e_reco"],
        kin["pt_true"], kin["pt_reco"],
        kin["phi_true"], kin["phi_reco"],
        kin["eta_true"], kin["eta_reco"],
        output_path=four_momenta_png,
        title=kin_title,
        dpi=args.dpi,
    )

    print(f"\nAll plots generated successfully in: {out_dir}")


if __name__ == "__main__":
    main()
