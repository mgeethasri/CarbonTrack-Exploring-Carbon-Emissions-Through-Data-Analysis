import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Consistent dark theme for all Matplotlib charts
plt.rcParams.update({
    "figure.facecolor": "#17231f",
    "axes.facecolor": "#202e28",
    "axes.edgecolor": "#52665b",
    "axes.labelcolor": "#e4eee8",
    "text.color": "#f0f6f2",
    "xtick.color": "#c4d2ca",
    "ytick.color": "#c4d2ca",
    "grid.color": "#52665b",
    "grid.alpha": 0.35,
    "legend.facecolor": "#26372f",
    "legend.edgecolor": "#52665b",
    "savefig.facecolor": "#17231f",
})

try:
    from PIL import Image, ImageTk
except ImportError:
    Image = None
    ImageTk = None


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "GCB2024v18_MtCO2_flat.csv"
INDIA_MAP_FILE = BASE_DIR / "R_CO2emindia.png"

COUNTRIES = ["China", "United States", "India", "Russia", "Japan"]
SECTORS = ["coal", "oil", "gas", "cement", "flaring", "other"]


def load_dataset():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{DATA_FILE}\n\n"
            "Place GCB2024v18_MtCO2_flat.csv in the same folder as this program."
        )

    data = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
    data.columns = [
        str(column).strip().lower().replace("\ufeff", "")
        for column in data.columns
    ]

    required = {"country", "year", "total"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(
            "The dataset is missing required columns: "
            + ", ".join(sorted(missing))
        )

    data["country"] = data["country"].astype(str).str.strip()
    data["year"] = pd.to_numeric(data["year"], errors="coerce")
    data["total"] = pd.to_numeric(data["total"], errors="coerce")
    data = data.dropna(subset=["country", "year", "total"])
    data["year"] = data["year"].astype(int)

    data["country"] = data["country"].replace({
        "USA": "United States",
        "United States of America": "United States"
    })

    for sector in SECTORS:
        if sector in data.columns:
            data[sector] = pd.to_numeric(data[sector], errors="coerce")

    return data


try:
    df = load_dataset()
except Exception as error:
    startup_error = str(error)
    df = pd.DataFrame()
else:
    startup_error = None


def show_error(title, error):
    messagebox.showerror(title, str(error), parent=root)


def show_line_graph():
    try:
        selected = df[df["country"].isin(COUNTRIES)]
        pivot = selected.pivot_table(
            index="year", columns="country", values="total", aggfunc="sum"
        ).sort_index()

        if pivot.empty:
            raise ValueError("No matching country data was found.")

        ax = pivot.plot(figsize=(10, 6), marker="o")
        ax.set_title("Carbon Emissions Over Time")
        ax.set_xlabel("Year")
        ax.set_ylabel("Total Emissions (MtCO₂)")
        ax.grid(True, alpha=0.3)
        ax.legend(title="Country")
        plt.tight_layout()
        plt.show()
    except Exception as error:
        show_error("Line Graph Error", error)


def show_trend():
    try:
        selected = df[df["country"].isin(COUNTRIES)]
        if selected.empty:
            raise ValueError("No matching country data was found.")

        plt.figure(figsize=(10, 6))
        for country in COUNTRIES:
            country_data = selected[selected["country"] == country].sort_values("year")
            if not country_data.empty:
                plt.plot(
                    country_data["year"],
                    country_data["total"],
                    label=country
                )

        plt.title("Emission Trends of Selected Industrial Countries")
        plt.xlabel("Year")
        plt.ylabel("CO₂ Emissions (Mt)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    except Exception as error:
        show_error("Emission Trend Error", error)


def show_geo_india():
    try:
        india = df[df["country"] == "India"].sort_values("year")
        if india.empty:
            raise ValueError("India was not found in the dataset.")

        plt.figure(figsize=(10, 6))
        plt.plot(india["year"], india["total"], marker="o")
        plt.title("India - CO₂ Emissions Over Time")
        plt.xlabel("Year")
        plt.ylabel("Emissions (Mt)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    except Exception as error:
        show_error("India Emission Error", error)


def show_state_wise_distribution():
    if not INDIA_MAP_FILE.exists():
        messagebox.showerror(
            "Image Not Found",
            f"Could not find {INDIA_MAP_FILE.name}.\n"
            "Place the image in the same folder as this Python file.",
            parent=root
        )
        return

    if Image is None or ImageTk is None:
        messagebox.showerror(
            "Missing Pillow",
            "Install Pillow using: python3 -m pip install pillow",
            parent=root
        )
        return

    try:
        image_window = tk.Toplevel(root)
        image_window.title("India - State-wise CO₂ Distribution")
        image_window.configure(bg="#eef5f1")

        image = Image.open(INDIA_MAP_FILE)
        image.thumbnail((850, 650), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(image)

        image_label = tk.Label(image_window, image=photo, bg="#eef5f1")
        image_label.image = photo
        image_label.pack(padx=15, pady=15)
    except Exception as error:
        show_error("Image Error", error)


def predict_next_year():
    try:
        india = df[df["country"] == "India"][["year", "total"]].dropna()
        india = india.sort_values("year")

        if len(india) < 2:
            raise ValueError("Not enough Indian data to calculate a trend.")

        x = india["year"].to_numpy(dtype=float)
        y = india["total"].to_numpy(dtype=float)

        slope, intercept = np.polyfit(x, y, 1)
        next_year = int(x.max()) + 1
        prediction = slope * next_year + intercept

        plt.figure(figsize=(10, 6))
        plt.plot(x, y, label="Historical emissions")
        plt.scatter(
            [next_year], [prediction],
            color="red", label=f"Estimated {next_year} value"
        )
        plt.title("Estimated Next-Year CO₂ Emissions - India")
        plt.xlabel("Year")
        plt.ylabel("Emissions (Mt)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

        messagebox.showinfo(
            "Next-Year Estimate",
            f"Estimated Indian emissions for {next_year}: "
            f"{prediction:,.2f} MtCO₂\n\n"
            "This is a simple linear-trend estimate, not a guaranteed forecast.",
            parent=root
        )
    except Exception as error:
        show_error("Prediction Error", error)


def show_sector_contribution():
    try:
        available_sectors = [sector for sector in SECTORS if sector in df.columns]
        if not available_sectors:
            raise ValueError("The dataset does not contain sector columns.")

        latest_year = int(df["year"].max())
        latest = df[
            (df["year"] == latest_year) &
            (df["country"].isin(COUNTRIES))
        ]

        if latest.empty:
            raise ValueError("No sector data is available for the latest year.")

        plt.figure(figsize=(12, 6))
        x = np.arange(len(available_sectors))
        width = 0.15
        plotted = False

        for index, country in enumerate(COUNTRIES):
            country_data = latest[latest["country"] == country]
            if country_data.empty:
                continue

            values = country_data[available_sectors].sum(numeric_only=True)
            plt.bar(
                x + (index - 2) * width,
                [values.get(sector, 0) for sector in available_sectors],
                width,
                label=country
            )
            plotted = True

        if not plotted:
            raise ValueError("No sector values were available to plot.")

        plt.xticks(x, available_sectors)
        plt.xlabel("Emission Sources")
        plt.ylabel("CO₂ Emissions (Mt)")
        plt.title(f"Sector-wise CO₂ Emissions by Country ({latest_year})")
        plt.legend()
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.show()
    except Exception as error:
        show_error("Sector Graph Error", error)


def show_innovative_solutions():
    message = (
        "Innovative approaches can help reduce carbon emissions:\n\n"
        "• Expand clean energy such as solar and wind power.\n"
        "• Improve energy efficiency using smart systems and AI.\n"
        "• Encourage electric vehicles and public transport.\n"
        "• Explore carbon capture and green hydrogen.\n"
        "• Use sustainable materials and improve industrial processes.\n"
        "• Build energy-efficient and greener cities.\n\n"
        "Small changes and larger technological improvements both matter."
    )
    messagebox.showinfo(
        "Innovative Ways to Reduce Emissions", message, parent=root
    )


def simulate_reduction():
    try:
        available_countries = sorted(df["country"].dropna().unique().tolist())
        country = simpledialog.askstring(
            "Country",
            "Enter a country name (for example: India, China, United States):",
            parent=root
        )
        if country is None:
            return

        country = country.strip()
        matches = [
            name for name in available_countries
            if name.lower() == country.lower()
        ]
        if not matches:
            messagebox.showerror(
                "Country Not Found",
                "That country was not found in the dataset.",
                parent=root
            )
            return
        country = matches[0]

        years = sorted(df.loc[df["country"] == country, "year"].unique())
        if not years:
            raise ValueError("No years are available for this country.")

        year = simpledialog.askinteger(
            "Year",
            f"Enter a year between {years[0]} and {years[-1]}:",
            minvalue=int(years[0]),
            maxvalue=int(years[-1]),
            parent=root
        )
        if year is None:
            return

        reduction_percent = simpledialog.askfloat(
            "Reduction Percentage",
            "Enter the proposed reduction percentage (0 to 100):",
            minvalue=0,
            maxvalue=100,
            parent=root
        )
        if reduction_percent is None:
            return

        row = df[(df["country"] == country) & (df["year"] == year)]
        if row.empty:
            messagebox.showinfo(
                "No Data",
                "No data was found for that country and year.",
                parent=root
            )
            return

        available_sectors = [
            sector for sector in ["coal", "oil", "gas", "cement"]
            if sector in df.columns
        ]
        if not available_sectors:
            raise ValueError("The dataset has no sector columns for this calculation.")

        original = row.iloc[0][available_sectors].fillna(0).to_numpy(dtype=float)
        reduced = original * (1 - reduction_percent / 100.0)

        x = np.arange(len(available_sectors))
        width = 0.35

        plt.figure(figsize=(10, 6))
        plt.bar(x - width / 2, original, width, label="Original")
        plt.bar(
            x + width / 2, reduced, width,
            label=f"After {reduction_percent:g}% reduction"
        )
        plt.xticks(x, available_sectors)
        plt.ylabel("Emissions (MtCO₂)")
        plt.title(f"Illustrative Emission Reduction - {country} ({year})")
        plt.legend()
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.show()

        total_reduction = float(np.sum(original) - np.sum(reduced))
        messagebox.showinfo(
            "Reduction Scenario",
            f"Illustrative reduction for {country} in {year}: "
            f"{total_reduction:,.2f} MtCO₂.\n\n"
            "This is a scenario calculation, not a measured reduction.",
            parent=root
        )
    except Exception as error:
        show_error("Reduction Simulation Error", error)



# ---------------------------------------------------------------------
# CarbonTrack modern dashboard interface
# The analysis functions above are intentionally retained.
# ---------------------------------------------------------------------

root = tk.Tk()
root.title("CarbonTrack | Environmental Analytics")
root.geometry("1180x780")
root.minsize(980, 680)
root.configure(bg="#111a16")

# Dashboard palette
BG = "#111a16"
SIDEBAR = "#17231d"
PANEL = "#1d2b24"
PANEL_ALT = "#23342b"
GREEN = "#4ade80"
GREEN_DARK = "#23834c"
TEXT = "#edf5ef"
MUTED = "#a5b8ab"
BORDER = "#30443a"
GOLD = "#e8c46a"

style = ttk.Style()
try:
    style.theme_use("clam")
except tk.TclError:
    pass

style.configure(
    "Carbon.TCombobox",
    fieldbackground=PANEL,
    background=PANEL,
    foreground=TEXT,
    arrowcolor=TEXT,
)

def clear_content():
    for widget in content.winfo_children():
        widget.destroy()

def make_label(parent, text, size=10, color=TEXT, weight="normal", **kwargs):
    return tk.Label(
        parent, text=text, bg=kwargs.pop("bg", parent.cget("bg")),
        fg=color, font=("Segoe UI", size, weight), **kwargs
    )

def make_card(parent, title, value, subtitle, accent=GREEN):
    card = tk.Frame(parent, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
    tk.Frame(card, bg=accent, height=4).pack(fill="x")
    inner = tk.Frame(card, bg=PANEL)
    inner.pack(fill="both", expand=True, padx=17, pady=13)
    make_label(inner, title.upper(), 8, MUTED, "bold").pack(anchor="w")
    make_label(inner, value, 22, TEXT, "bold").pack(anchor="w", pady=(7, 2))
    make_label(inner, subtitle, 9, MUTED).pack(anchor="w")
    return card

def show_home():
    clear_content()

    top = tk.Frame(content, bg=BG)
    top.pack(fill="x", pady=(0, 20))
    make_label(top, "Environmental overview", 23, TEXT, "bold").pack(anchor="w")
    make_label(
        top,
        "Explore global carbon emissions, compare countries and understand possible pathways to reduction.",
        10, MUTED
    ).pack(anchor="w", pady=(5, 0))

    if startup_error:
        warning = tk.Frame(content, bg="#3a2922", highlightbackground="#8d5942", highlightthickness=1)
        warning.pack(fill="x", pady=10)
        make_label(warning, "Dataset could not be loaded", 13, "#ffbd9c", "bold", bg="#3a2922").pack(
            anchor="w", padx=16, pady=(12, 3)
        )
        make_label(warning, startup_error, 9, "#f2d2c2", bg="#3a2922", justify="left", wraplength=760).pack(
            anchor="w", padx=16, pady=(0, 12)
        )
        return

    latest_year = int(df["year"].max())
    latest = df[df["year"] == latest_year].dropna(subset=["total"])
    global_total = latest["total"].sum()
    top_row = latest.loc[latest["total"].idxmax()]
    india_rows = df[df["country"] == "India"].dropna(subset=["total"])
    india_latest = india_rows.sort_values("year").iloc[-1] if not india_rows.empty else None
    year_min, year_max = int(df["year"].min()), int(df["year"].max())

    cards = tk.Frame(content, bg=BG)
    cards.pack(fill="x", pady=(0, 18))
    card_data = [
        ("Latest dataset year", str(latest_year), f"Coverage: {year_min}–{year_max}", GREEN),
        ("Global recorded total", f"{global_total:,.0f} Mt", "Sum of available country records", "#76c7e8"),
        ("Highest recorded emitter", str(top_row["country"]), f"{top_row['total']:,.0f} Mt in {latest_year}", GOLD),
        ("India latest total", f"{india_latest['total']:,.0f} Mt" if india_latest is not None else "N/A",
         f"Year {int(india_latest['year'])}" if india_latest is not None else "No India record", "#b39df5"),
    ]
    for i, (title, value, subtitle, accent) in enumerate(card_data):
        cards.grid_columnconfigure(i, weight=1, uniform="cards")
        make_card(cards, title, value, subtitle, accent).grid(
            row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 8, 0)
        )

    lower = tk.Frame(content, bg=BG)
    lower.pack(fill="both", expand=True)

    actions_panel = tk.Frame(lower, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
    actions_panel.pack(side="left", fill="both", expand=True, padx=(0, 9))
    make_label(actions_panel, "Analysis workspace", 14, TEXT, "bold", bg=PANEL).pack(
        anchor="w", padx=17, pady=(15, 3)
    )
    make_label(actions_panel, "Choose an analysis to explore the dataset.", 9, MUTED, bg=PANEL).pack(
        anchor="w", padx=17, pady=(0, 12)
    )

    quick_actions = [
        ("01", "Compare country emissions", show_line_graph),
        ("02", "Explore emission trends", show_trend),
        ("03", "India emissions over time", show_geo_india),
        ("04", "State-wise distribution image", show_state_wise_distribution),
        ("05", "Estimate India's next-year emissions", predict_next_year),
        ("06", "Compare emission sectors", show_sector_contribution),
        ("07", "Innovative reduction solutions", show_innovative_solutions),
        ("08", "Simulate an emission reduction", simulate_reduction),
    ]
    for number, label, command in quick_actions:
        row = tk.Frame(actions_panel, bg=PANEL)
        row.pack(fill="x", padx=14, pady=3)
        make_label(row, number, 9, GREEN, "bold", bg=PANEL, width=3).pack(side="left", padx=(3, 8))
        btn = tk.Button(
            row, text=label, command=command, anchor="w",
            bg=PANEL_ALT, fg=TEXT, activebackground="#30483a",
            activeforeground=GREEN, relief="flat", bd=0,
            font=("Segoe UI", 9), padx=12, pady=9, cursor="hand2"
        )
        btn.pack(side="left", fill="x", expand=True)

    insight_panel = tk.Frame(lower, bg=PANEL, highlightbackground=BORDER, highlightthickness=1, width=260)
    insight_panel.pack(side="right", fill="y", padx=(9, 0))
    insight_panel.pack_propagate(False)
    make_label(insight_panel, "INSIGHTS & NOTES", 9, GREEN, "bold", bg=PANEL).pack(
        anchor="w", padx=17, pady=(17, 10)
    )
    make_label(insight_panel, "What this dashboard offers", 13, TEXT, "bold", bg=PANEL).pack(
        anchor="w", padx=17
    )
    notes = [
        "Compare historical emissions across five major emitting countries.",
        "Review India's recorded emissions and a simple linear-trend estimate.",
        "Compare coal, oil, gas, cement and other available sector data.",
        "Test hypothetical reduction percentages for a selected country and year.",
    ]
    for note in notes:
        item = tk.Frame(insight_panel, bg=PANEL)
        item.pack(fill="x", padx=17, pady=(12, 0))
        make_label(item, "•", 12, GREEN, "bold", bg=PANEL).pack(side="left", anchor="n")
        make_label(item, note, 9, MUTED, bg=PANEL, wraplength=205, justify="left").pack(
            side="left", padx=(7, 0), fill="x", expand=True
        )

    tk.Frame(insight_panel, bg=BORDER, height=1).pack(fill="x", padx=17, pady=17)
    make_label(insight_panel, "DATA SOURCE", 8, GREEN, "bold", bg=PANEL).pack(anchor="w", padx=17)
    make_label(
        insight_panel, "Global Carbon Budget dataset supplied with this project.",
        9, MUTED, bg=PANEL, wraplength=215, justify="left"
    ).pack(anchor="w", padx=17, pady=(6, 0))

def nav_button(parent, label, command, active=False):
    return tk.Button(
        parent, text=label, command=command, anchor="w",
        bg="#294334" if active else SIDEBAR,
        fg=GREEN if active else MUTED,
        activebackground="#294334", activeforeground=TEXT,
        relief="flat", bd=0, font=("Segoe UI", 9, "bold" if active else "normal"),
        padx=16, pady=11, cursor="hand2"
    )

# Main application layout
shell = tk.Frame(root, bg=BG)
shell.pack(fill="both", expand=True)

sidebar = tk.Frame(shell, bg=SIDEBAR, width=225)
sidebar.pack(side="left", fill="y")
sidebar.pack_propagate(False)

brand = tk.Frame(sidebar, bg=SIDEBAR)
brand.pack(fill="x", padx=18, pady=(25, 28))
make_label(brand, "◈  CARBONTRACK", 16, GREEN, "bold", bg=SIDEBAR).pack(anchor="w")
make_label(brand, "ENVIRONMENTAL ANALYTICS", 7, MUTED, "bold", bg=SIDEBAR).pack(
    anchor="w", padx=(28, 0), pady=(4, 0)
)

make_label(sidebar, "WORKSPACE", 8, "#71877a", "bold", bg=SIDEBAR).pack(
    anchor="w", padx=18, pady=(0, 8)
)
nav_button(sidebar, "⌂   Overview", show_home, True).pack(fill="x", padx=9, pady=2)

make_label(sidebar, "ANALYSIS TOOLS", 8, "#71877a", "bold", bg=SIDEBAR).pack(
    anchor="w", padx=18, pady=(22, 8)
)
navigation = [
    ("01   Country comparison", show_line_graph),
    ("02   Emission trends", show_trend),
    ("03   India emissions", show_geo_india),
    ("04   State distribution", show_state_wise_distribution),
    ("05   Next-year estimate", predict_next_year),
    ("06   Sector comparison", show_sector_contribution),
    ("07   Green solutions", show_innovative_solutions),
    ("08   Reduction simulator", simulate_reduction),
]
for label, command in navigation:
    nav_button(sidebar, label, command).pack(fill="x", padx=9, pady=2)

sidebar_bottom = tk.Frame(sidebar, bg=SIDEBAR)
sidebar_bottom.pack(side="bottom", fill="x", padx=18, pady=20)
tk.Frame(sidebar_bottom, bg=BORDER, height=1).pack(fill="x", pady=(0, 12))
make_label(sidebar_bottom, "CARBON DATA • INSIGHT • ACTION", 7, "#71877a", "bold", bg=SIDEBAR).pack(anchor="w")
make_label(sidebar_bottom, "Version 2.0", 8, MUTED, bg=SIDEBAR).pack(anchor="w", pady=(5, 0))

main = tk.Frame(shell, bg=BG)
main.pack(side="left", fill="both", expand=True)

header = tk.Frame(main, bg=BG, height=66)
header.pack(fill="x", padx=27, pady=(17, 8))
header.pack_propagate(False)
make_label(header, "CARBON EMISSION INTELLIGENCE", 9, MUTED, "bold", bg=BG).pack(side="left", anchor="center")
make_label(header, "●  DATA DASHBOARD", 8, GREEN, "bold", bg=BG).pack(side="right", anchor="center")

tk.Frame(main, bg=BORDER, height=1).pack(fill="x", padx=27)

content = tk.Frame(main, bg=BG)
content.pack(fill="both", expand=True, padx=27, pady=22)

footer = tk.Frame(main, bg=BG)
footer.pack(fill="x", padx=27, pady=(0, 13))
make_label(footer, "CarbonTrack  |  Global Carbon Budget dataset", 8, "#71877a", bg=BG).pack(side="left")
make_label(footer, "MtCO₂ = million tonnes of carbon dioxide", 8, "#71877a", bg=BG).pack(side="right")

show_home()
root.mainloop()
