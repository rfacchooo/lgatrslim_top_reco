import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from experiments.base_plots import plot_loss, plot_metric

FONTSIZE = 14
FONTSIZE_LEGEND = 13
FONTSIZE_TICK = 12

colors = ["black", "#0343DE", "#A52A2A", "darkorange"]


def plot_mixer(cfg, plot_path, title, plot_dict):
    if cfg.plotting.loss and cfg.train:
        file = f"{plot_path}/training.pdf"
        with PdfPages(file) as out:
            losses = [plot_dict["train_loss"], plot_dict["val_loss"]]
            labels = ["train loss", "val loss"]
            if "val_loss_quantized" in plot_dict and len(plot_dict["val_loss_quantized"]) > 0:
                losses.append(plot_dict["val_loss_quantized"])
                labels.append("val loss (quantized)")
            plot_loss(
                out,
                losses,
                plot_dict["train_lr"],
                labels=labels,
                logy=True,
            )
            plot_metric(
                out,
                [plot_dict["grad_norm"]],
                "Gradient norm",
                logy=True,
            )
            plot_metric(
                out,
                [plot_dict["grad_norm_frames"]],
                "Gradient norm framesnet",
                logy=True,
            )
            plot_metric(
                out,
                [plot_dict["grad_norm_net"]],
                "Gradient norm main network",
                logy=True,
            )
            plot_metric(
                out,
                [
                    plot_dict["reg_collinear"],
                    plot_dict["reg_coplanar"],
                    plot_dict["reg_lightlike"],
                ],
                "Number of regularized particles",
                labels=["collinear", "coplanar", "lightlike"],
            )
            plot_metric(
                out,
                [
                    np.cumsum(plot_dict["reg_collinear"]),
                    np.cumsum(plot_dict["reg_coplanar"]),
                    np.cumsum(plot_dict["reg_lightlike"]),
                ],
                "Cumsum of regularized particles",
                labels=["collinear", "coplanar", "lightlike"],
            )

            for key in ["reg_gammamax", "gamma_mean", "gamma_max"]:
                plot_metric(
                    out,
                    [
                        plot_dict[key],
                    ],
                    key,
                )

    # Top reconstruction kinematics plots (Collider coordinates: pT, eta, phi, E and mass)
    if cfg.plotting.get("mass_spectrum", True) and cfg.evaluate and "results_test" in plot_dict:
        file_four_momenta_pdf = f"{plot_path}/four_momenta_spectrum.pdf"
        file_four_momenta_png = f"{plot_path}/four_momenta_spectrum.png"
        file_mass_png = f"{plot_path}/mass_spectrum.png"
        file_mass_pdf = f"{plot_path}/mass_spectrum.pdf"
        
        # Read Cartesian 4-momenta: [E, px, py, pz]
        p4_true = plot_dict["results_test"]["labels_true"].numpy()
        p4_pred = plot_dict["results_test"]["labels_predict"].numpy()

        e_true, px_true, py_true, pz_true = p4_true[:, 0], p4_true[:, 1], p4_true[:, 2], p4_true[:, 3]
        e_reco, px_reco, py_reco, pz_reco = p4_pred[:, 0], p4_pred[:, 1], p4_pred[:, 2], p4_pred[:, 3]

        # Convert to collider coordinates: (pT, eta, phi, E)
        pt_true = np.sqrt(px_true**2 + py_true**2)
        pt_reco = np.sqrt(px_reco**2 + py_reco**2)
        phi_true = np.arctan2(py_true, px_true)
        phi_reco = np.arctan2(py_reco, px_reco)
        eta_true = np.arcsinh(pz_true / (pt_true + 1e-8))
        eta_reco = np.arcsinh(pz_reco / (pt_reco + 1e-8))

        # Calculate invariant mass directly from collider coordinates (E, pT, eta):
        # p^2 = pT^2 * cosh^2(eta), m = sqrt(max(0, E^2 - pT^2 * cosh^2(eta)))
        p_sq_true_col = (pt_true * np.cosh(eta_true))**2
        m_true = np.sqrt(np.maximum(0.0, e_true**2 - p_sq_true_col))
        p_sq_reco_col = (pt_reco * np.cosh(eta_reco))**2
        m_reco = np.sqrt(np.maximum(0.0, e_reco**2 - p_sq_reco_col))

        with PdfPages(file_four_momenta_pdf) as out:
            plot_four_momenta_grid(
                e_true, e_reco,
                pt_true, pt_reco,
                phi_true, phi_reco,
                eta_true, eta_reco,
                title=title,
                png_path=file_four_momenta_png,
                out=out,
            )

        with PdfPages(file_mass_pdf) as out_mass:
            plot_mass_spectrum(out_mass, m_true, m_reco, title=title, png_path=file_mass_png)

        # Save exact numerical arrays to npz for physics analysis
        np.savez(
            f"{plot_path}/reconstructed_kinematics.npz", 
            p4_true=p4_true,
            p4_reco=p4_pred,
            e_true=e_true,
            e_reco=e_reco,
            px_true=px_true,
            px_reco=px_reco,
            py_true=py_true,
            py_reco=py_reco,
            pz_true=pz_true,
            pz_reco=pz_reco,
            pt_true=pt_true,
            pt_reco=pt_reco,
            phi_true=phi_true,
            phi_reco=phi_reco,
            eta_true=eta_true,
            eta_reco=eta_reco,
            m_true=m_true,
            m_reco=m_reco,
        )
        np.savez(
            f"{plot_path}/reconstructed_masses.npz", 
            p4_true=p4_true,
            p4_reco=p4_pred,
            e_true=e_true,
            e_reco=e_reco,
            px_true=px_true,
            px_reco=px_reco,
            py_true=py_true,
            py_reco=py_reco,
            pz_true=pz_true,
            pz_reco=pz_reco,
            pt_true=pt_true,
            pt_reco=pt_reco,
            phi_true=phi_true,
            phi_reco=phi_reco,
            eta_true=eta_true,
            eta_reco=eta_reco,
            m_true=m_true,
            m_reco=m_reco,
        )


def plot_four_momenta_grid(
    e_true, e_reco,
    pt_true, pt_reco,
    phi_true, phi_reco,
    eta_true, eta_reco,
    title=None,
    png_path=None,
    out=None,
):
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))

    components = [
        (axes[0, 0], "Top Energy E", "Top E [GeV]", e_true, e_reco, "E", "GeV"),
        (axes[0, 1], "Transverse Momentum pT", "Top pT [GeV]", pt_true, pt_reco, "pt", "GeV"),
        (axes[1, 0], "Azimuthal Angle phi", "Top phi [rad]", phi_true, phi_reco, "phi", "rad"),
        (axes[1, 1], "Pseudorapidity eta", "Top eta", eta_true, eta_reco, "eta", ""),
    ]

    for ax, sub_title, xlabel, val_true, val_reco, comp_type, unit in components:
        mask = np.isfinite(val_true) & np.isfinite(val_reco)
        vt = val_true[mask]
        vr = val_reco[mask]

        std_t = np.std(vt)
        std_r = np.std(vr)
        mae = np.mean(np.abs(vr - vt))
        rmse = np.sqrt(np.mean((vr - vt) ** 2))

        unit_str = f" {unit}".rstrip()
        table_data = [
            ["Std Dev", f"{std_t:.2f}{unit_str}", f"{std_r:.2f}{unit_str}"],
            ["MAE", "—", f"{mae:.2f}{unit_str}"],
            ["RMSE", "—", f"{rmse:.2f}{unit_str}"],
        ]

        if comp_type == "E":
            x_min = max(0.0, min(float(np.percentile(vt, 0.5)), float(np.percentile(vr, 0.5))) * 0.9)
            x_max = max(float(np.percentile(vt, 99.5)), float(np.percentile(vr, 99.5))) * 1.1
            xrange = [x_min, x_max]
        elif comp_type == "pt":
            x_min = max(0.0, min(float(np.percentile(vt, 0.5)), float(np.percentile(vr, 0.5))) * 0.9)
            x_max = max(float(np.percentile(vt, 99.5)), float(np.percentile(vr, 99.5))) * 1.1
            xrange = [x_min, x_max]
        elif comp_type == "phi":
            xrange = [-np.pi, np.pi]
        elif comp_type == "eta":
            eta_max = max(float(np.percentile(np.abs(vt), 99.5)), float(np.percentile(np.abs(vr), 99.5))) * 1.2
            eta_max = max(eta_max, 2.5)
            xrange = [-eta_max, eta_max]
        else:
            p_abs = max(
                float(np.percentile(np.abs(vt), 99.5)),
                float(np.percentile(np.abs(vr), 99.5)),
            ) * 1.15
            p_abs = max(p_abs, 50.0)
            xrange = [-p_abs, p_abs]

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
        max_c = max(np.max(counts_t), np.max(counts_r))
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

    if out is not None:
        fig.savefig(out, bbox_inches="tight", format="pdf")
    if png_path is not None:
        fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close()


def plot_mass_spectrum(out, m_true, m_reco, title=None, xrange=[120, 220], bins=80, png_path=None):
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

    mean_true = np.mean(mt)
    std_true = np.std(mt)
    mean_reco = np.mean(mr)
    std_reco = np.std(mr)
    mae = np.mean(np.abs(mr - mt))
    rmse = np.sqrt(np.mean((mr - mt) ** 2))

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

    plot_title = title if title else "Top Quark Reconstruction (LGATrSlim)"
    ax.set_title(plot_title, fontsize=FONTSIZE + 1, fontweight="bold", pad=15)

    max_count = max(np.max(counts_true), np.max(counts_reco))
    ax.set_ylim(0, max_count * 1.45)
    ax.set_xlim(xrange)
    ax.set_xlabel("Top Mass [GeV]", fontsize=FONTSIZE)
    ax.set_ylabel("Events", fontsize=FONTSIZE)

    ax.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.95,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=FONTSIZE_LEGEND,
    )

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

    fig.tight_layout()

    if out is not None:
        fig.savefig(out, bbox_inches="tight", format="pdf")
    if png_path is not None:
        fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close()



def plot_roc(out, fpr, tpr, auc, title=None):
    color = colors[2]
    rnd = np.linspace(1e-3, 1, 100)

    # usual roc
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.set_xlabel(r"$\epsilon_B$", fontsize=FONTSIZE)
    ax.set_ylabel(r"$\epsilon_S$", fontsize=FONTSIZE)
    ax.plot(rnd, rnd, "k--")
    ax.plot(fpr, tpr, color=color)
    ax.text(
        0.95,
        0.05,
        s=f"AUC = {auc:.4f}",
        horizontalalignment="right",
        verticalalignment="bottom",
        transform=ax.transAxes,
        fontsize=FONTSIZE,
    )
    ax.text(
        0.05,
        0.95,
        s=title,
        horizontalalignment="left",
        verticalalignment="top",
        transform=ax.transAxes,
        fontsize=FONTSIZE,
    )
    fig.savefig(out, bbox_inches="tight", format="pdf")
    plt.close()

    # physicists roc
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.set_xlabel(r"$\epsilon_S$", fontsize=FONTSIZE)
    ax.set_ylabel(r"$1 / \epsilon_B$", fontsize=FONTSIZE)
    ax.set_yscale("log")
    ax.plot(rnd, 1 / rnd, "k--")
    ax.plot(tpr, 1 / fpr, color=color)
    ax.text(
        0.05,
        0.05,
        s=f"AUC = {auc:.4f}",
        horizontalalignment="left",
        verticalalignment="bottom",
        transform=ax.transAxes,
        fontsize=FONTSIZE,
    )
    ax.text(
        0.95,
        0.95,
        s=title,
        horizontalalignment="right",
        verticalalignment="top",
        transform=ax.transAxes,
        fontsize=FONTSIZE,
    )
    fig.savefig(out, bbox_inches="tight", format="pdf")
    plt.close()

    # sic
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.set_xlabel(r"$\epsilon_S$", fontsize=FONTSIZE)
    ax.set_ylabel(r"$\epsilon_S / \sqrt{\epsilon_B}$", fontsize=FONTSIZE)
    ax.plot(rnd, rnd**0.5, "k--")
    ax.plot(tpr, tpr / fpr**0.5, color=color)
    ax.text(
        0.95,
        0.05,
        s=f"AUC = {auc:.4f}",
        horizontalalignment="right",
        verticalalignment="bottom",
        transform=ax.transAxes,
        fontsize=FONTSIZE,
    )
    ax.text(
        0.05,
        0.95,
        s=title,
        horizontalalignment="left",
        verticalalignment="top",
        transform=ax.transAxes,
        fontsize=FONTSIZE,
    )
    fig.savefig(out, bbox_inches="tight", format="pdf")
    plt.close()


def plot_score(out, labels_true, labels_predicted, title=None, xrange=[0, 1], bins=100, logy=False):
    cols = [colors[1], colors[2]]

    fig, ax = plt.subplots(figsize=(5, 4))
    if logy:
        ax.set_yscale("log")
    ax.set_ylabel("Normalized", fontsize=FONTSIZE)
    ax.set_xlabel("Classifier score (0=QCD, 1=top)", fontsize=FONTSIZE)
    _, bins, _ = ax.hist(
        labels_predicted[labels_true == 0],
        range=xrange,
        bins=bins,
        alpha=0.5,
        label="QCD",
        density=True,
        color=cols[0],
    )
    ax.hist(
        labels_predicted[labels_true == 1],
        bins=bins,
        label="Top",
        alpha=0.5,
        density=True,
        color=cols[1],
    )
    ax.set_xlim(xrange)
    ax.legend(frameon=False, fontsize=FONTSIZE, loc="upper left")
    ax.text(
        0.95,
        0.95,
        s=title,
        horizontalalignment="right",
        verticalalignment="top",
        transform=ax.transAxes,
        fontsize=FONTSIZE,
    )

    fig.savefig(out, bbox_inches="tight", format="pdf")
    plt.close()
