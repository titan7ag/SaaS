"""
CBAM Financial Exposure & Verification Engine (v2)

Run:  streamlit run cbam_app.py

IMPORTANT: The CN reference table, default values, markups and the XML layout
below are ILLUSTRATIVE. Replace them with values from the Commission's
implementing acts and the official CBAM Registry specification before using
any output for a real declaration.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Literal, Optional, Tuple
from xml.dom import minidom

import pandas as pd
import streamlit as st
from pydantic import BaseModel, Field, ValidationError

# ==============================================================================
# 1. CONSTANTS
# ==============================================================================
GWP_CF4 = 6630.0
GWP_C2F6 = 11100.0
DE_MINIMIS_TONNES = 50.0

# Default-value markup on unverified goods (verify against current regulation).
DEFAULT_MARKUP_SCHEDULE = {2026: 1.10, 2027: 1.20, 2028: 1.30}
MARKUP_FALLBACK = 1.30  # 2028 onwards

# Share of the benchmark still treated as free allocation (CBAM factor).
CBAM_FREE_ALLOCATION_FACTOR = {
    2026: 0.975,
    2027: 0.950,
    2028: 0.900,
    2029: 0.775,
    2030: 0.515,
    2031: 0.390,
    2032: 0.265,
    2033: 0.140,
    2034: 0.000,
}

# CN code -> (sector, route, EU ETS benchmark, base default SEE). ILLUSTRATIVE.
CN_REFERENCE_TABLE = {
    "72071114": ("steel", "BF-BOF", 1.328, 2.21),
    "72083900": ("steel", "BF-BOF", 1.370, 2.35),
    "72142000": ("steel", "Scrap-EAF", 0.283, 0.95),
    "73181595": ("steel", "Downstream", 1.150, 2.48),
    "76011000": ("aluminium", "Primary-Al", 1.464, 2.15),
    "76042100": ("aluminium", "Secondary-Al", 0.310, 1.12),
}

REQUIRED_CSV_COLUMNS = {
    "shipment_id",
    "supplier_name",
    "country_iso",
    "cn_code",
    "mass_tonnes",
    "actual_see_direct",
    "verification_status",
}
OPTIONAL_CSV_COLUMNS = {"origin_carbon_price_eur", "precursor_see_direct"}
REFERENCE_CSV_COLUMNS = {"cn_code", "sector", "route", "benchmark", "default_see"}

EORI_PATTERN = re.compile(r"^[A-Z]{2}[A-Z0-9]{1,15}$")
PLACEHOLDER_EORIS = {"DE123456789012345"}
PLACEHOLDER_NAMES = {"eurosteel imports gmbh"}


def normalize_cn(code: object) -> str:
    """'7318 15 95' / '7318.15.95' / 73181595 -> '73181595'."""
    return re.sub(r"[^0-9]", "", str(code))


def format_cn(code: str) -> str:
    return f"{code[:4]} {code[4:6]} {code[6:]}".strip() if len(code) == 8 else code


# ==============================================================================
# 2. SCHEMA
# ==============================================================================
class FuelInput(BaseModel):
    fuel_name: str
    quantity: float = Field(gt=0)
    ncv_tj_per_unit: float = Field(gt=0)
    ef_tco2_per_tj: float = Field(gt=0)
    oxidation_factor: float = Field(default=1.0, ge=0.0, le=1.0)
    evidence_doc_id: str = "INV-001"


class ProcessEmissionInput(BaseModel):
    source_name: str
    direct_tco2e: float = Field(ge=0)
    evidence_doc_id: str = "PROC-001"


class AluminiumPFCInput(BaseModel):
    cf4_tonnes: float = Field(ge=0, default=0.0)
    c2f6_tonnes: float = Field(ge=0, default=0.0)


class PrecursorInput(BaseModel):
    cn_code: str
    mass_tonnes: float = Field(gt=0)
    see_direct_tco2e_per_t: float = Field(ge=0)
    is_default_value: bool = False


class CBAMProductionRun(BaseModel):
    installation_id: str
    country_iso: str
    sector: Literal["steel", "aluminium"]
    cn_code: str
    production_route: str
    reporting_year: int = 2026
    net_production_tonnes: float = Field(gt=0)
    fuels: List[FuelInput]
    process_emissions: List[ProcessEmissionInput] = []
    aluminium_pfcs: Optional[AluminiumPFCInput] = None
    precursors: List[PrecursorInput] = []
    carbon_price_paid_eur_per_tco2: float = Field(default=0.0, ge=0)


@dataclass(frozen=True)
class Liability:
    """Per-tonne figures at full precision. Round only when displaying."""

    see_reported: float
    see_default_with_markup: float
    free_allocation_deduction: float
    certs_per_t_reported: float
    certs_per_t_default: float
    effective_price_eur: float
    cost_per_t_reported: float
    cost_per_t_default: float

    @property
    def verification_savings_per_t(self) -> float:
        return self.cost_per_t_default - self.cost_per_t_reported


# ==============================================================================
# 3. ENGINE
# ==============================================================================
def calculate_direct_see(run: CBAMProductionRun) -> float:
    """Specific embedded direct emissions (tCO2e per tonne of product)."""
    combustion = sum(
        f.quantity * f.ncv_tj_per_unit * f.ef_tco2_per_tj * f.oxidation_factor
        for f in run.fuels
    )
    process = sum(p.direct_tco2e for p in run.process_emissions)
    pfc = 0.0
    if run.sector == "aluminium" and run.aluminium_pfcs:
        pfc = (
            run.aluminium_pfcs.cf4_tonnes * GWP_CF4
            + run.aluminium_pfcs.c2f6_tonnes * GWP_C2F6
        )
    precursor = sum(p.mass_tonnes * p.see_direct_tco2e_per_t for p in run.precursors)
    return (combustion + process + pfc + precursor) / run.net_production_tonnes


def compute_liability(
    see_reported: float,
    default_see_base: float,
    benchmark: float,
    reporting_year: int,
    ets_price_eur: float,
    origin_price_eur: float = 0.0,
    cscf: float = 1.0,
) -> Liability:
    """
    Reported-vs-default comparison. The origin carbon-price deduction is applied
    identically to both paths so that 'savings' isolate the effect of
    verification only.
    """
    markup = DEFAULT_MARKUP_SCHEDULE.get(reporting_year, MARKUP_FALLBACK)
    see_default = default_see_base * markup

    factor = CBAM_FREE_ALLOCATION_FACTOR.get(reporting_year, 0.0)
    fa = factor * cscf * benchmark

    certs_rep = max(0.0, see_reported - fa)
    certs_def = max(0.0, see_default - fa)
    price = max(0.0, ets_price_eur - origin_price_eur)

    return Liability(
        see_reported=see_reported,
        see_default_with_markup=see_default,
        free_allocation_deduction=fa,
        certs_per_t_reported=certs_rep,
        certs_per_t_default=certs_def,
        effective_price_eur=price,
        cost_per_t_reported=certs_rep * price,
        cost_per_t_default=certs_def * price,
    )


# ==============================================================================
# 4. DATA PIPELINE (validation, reference lookup, portfolio results)
# ==============================================================================
def build_reference(override: Optional[pd.DataFrame]) -> dict:
    ref = dict(CN_REFERENCE_TABLE)
    if override is not None:
        for r in override.itertuples(index=False):
            ref[normalize_cn(r.cn_code)] = (
                str(r.sector).strip().lower(),
                str(r.route).strip(),
                float(r.benchmark),
                float(r.default_see),
            )
    return ref


def get_sample_customs_df() -> pd.DataFrame:
    rows = [
        ("SHP-2026-001", "Ludhiana Precision Fasteners", "IN", "7318 15 95", 1450.0, 1.62, "Unverified"),
        ("SHP-2026-002", "Anatolia Steel Mills", "TR", "7214 20 00", 2200.0, 0.54, "Verified"),
        ("SHP-2026-003", "Gujarat Extrusions Ltd", "IN", "7604 21 00", 680.0, 0.61, "Unverified"),
        ("SHP-2026-004", "Haiphong Coil Works", "VN", "7208 39 00", 3100.0, 1.88, "Unverified"),
        ("SHP-2026-005", "Bahrain Primary Metals", "BH", "7601 10 00", 950.0, 1.68, "Verified"),
    ]
    cols = [
        "shipment_id", "supplier_name", "country_iso", "cn_code",
        "mass_tonnes", "actual_see_direct", "verification_status",
    ]
    df = pd.DataFrame(rows, columns=cols)
    df["origin_carbon_price_eur"] = 0.0
    df["precursor_see_direct"] = 0.0
    return df


def process_portfolio(
    df: pd.DataFrame,
    ref: dict,
    reporting_year: int,
    ets_price: float,
    cscf: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (valid results, data-quality issues). Bad rows never enter totals."""
    issues: List[dict] = []
    rows: List[dict] = []
    seen_ids: set = set()

    def flag(sid: str, problem: str) -> None:
        issues.append({"Shipment ID": sid, "Problem": problem})

    for i, r in df.iterrows():
        sid = str(r["shipment_id"]).strip() or f"row {i + 2}"
        problems: List[str] = []

        if sid in seen_ids:
            problems.append("duplicate shipment_id")
        seen_ids.add(sid)

        mass = pd.to_numeric(r["mass_tonnes"], errors="coerce")
        if pd.isna(mass) or mass <= 0:
            problems.append(f"invalid mass_tonnes ({r['mass_tonnes']!r})")

        see = pd.to_numeric(r["actual_see_direct"], errors="coerce")
        if pd.isna(see) or see < 0:
            problems.append(f"invalid actual_see_direct ({r['actual_see_direct']!r})")

        origin = pd.to_numeric(r.get("origin_carbon_price_eur", 0.0), errors="coerce")
        if pd.isna(origin) or origin < 0:
            problems.append("invalid origin_carbon_price_eur")

        prec = pd.to_numeric(r.get("precursor_see_direct", 0.0), errors="coerce")
        if pd.isna(prec) or prec < 0:
            problems.append("invalid precursor_see_direct")

        status_raw = str(r["verification_status"]).strip().lower()
        if status_raw not in {"verified", "unverified"}:
            problems.append(f"verification_status must be Verified/Unverified ({r['verification_status']!r})")

        country = str(r["country_iso"]).strip().upper()
        if not re.fullmatch(r"[A-Z]{2}", country):
            problems.append(f"invalid country_iso ({r['country_iso']!r})")

        cn = normalize_cn(r["cn_code"])
        if cn not in ref:
            problems.append(f"CN code not in reference table ({r['cn_code']!r})")

        if problems:
            for p in problems:
                flag(sid, p)
            continue

        sector, _route, benchmark, default_base = ref[cn]
        see_reported = float(see) + float(prec)
        liab = compute_liability(
            see_reported=see_reported,
            default_see_base=default_base,
            benchmark=benchmark,
            reporting_year=reporting_year,
            ets_price_eur=ets_price,
            origin_price_eur=float(origin),
            cscf=cscf,
        )
        mass = float(mass)
        is_verified = status_raw == "verified"

        verified_eur = liab.cost_per_t_reported * mass
        default_eur = liab.cost_per_t_default * mass
        applied_certs_per_t = liab.certs_per_t_reported if is_verified else liab.certs_per_t_default
        applied_eur = verified_eur if is_verified else default_eur
        savings = 0.0 if is_verified else max(0.0, default_eur - verified_eur)

        if not is_verified and see_reported > liab.see_default_with_markup:
            flag(sid, "INFO: reported SEE exceeds default; verification would not reduce cost")

        rows.append(
            {
                "Shipment ID": sid,
                "Supplier": str(r["supplier_name"]).strip(),
                "Country": country,
                "CN Code": format_cn(cn),
                "Sector": sector.title(),
                "Mass (t)": mass,
                "Status": "Verified" if is_verified else "Unverified",
                "Reported SEE": see_reported,
                "Applied SEE": see_reported if is_verified else liab.see_default_with_markup,
                "Default SEE (+Markup)": liab.see_default_with_markup,
                "Certificates Due": applied_certs_per_t * mass,
                "Verified Liability (€)": verified_eur,
                "Default Penalty (€)": default_eur,
                "Current Exposure (€)": applied_eur,
                "Recoverable Savings (€)": savings,
            }
        )

    return pd.DataFrame(rows), pd.DataFrame(issues, columns=["Shipment ID", "Problem"])


# ==============================================================================
# 5. EXPORT (ILLUSTRATIVE XML, NOT THE OFFICIAL REGISTRY SCHEMA)
# ==============================================================================
def validate_declarant(eori: str, name: str) -> List[str]:
    errs = []
    e = eori.strip().upper()
    if not EORI_PATTERN.fullmatch(e):
        errs.append("EORI must be a 2-letter country prefix followed by up to 15 letters/digits.")
    if e in PLACEHOLDER_EORIS:
        errs.append("EORI is the sample placeholder; enter the real one.")
    if not name.strip():
        errs.append("Legal entity name is required.")
    if name.strip().lower() in PLACEHOLDER_NAMES:
        errs.append("Legal entity name is the sample placeholder; enter the real one.")
    return errs


def generate_illustrative_xml(
    results_df: pd.DataFrame, reporting_year: int, eori: str, declarant: str
) -> str:
    root = ET.Element(
        "CBAMDeclarationIllustrative",
        attrib={"generatedAtUTC": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
    )
    root.append(
        ET.Comment(
            " NOT the official CBAM Registry schema. For internal review only. "
        )
    )
    header = ET.SubElement(root, "Header")
    ET.SubElement(header, "ReportingYear").text = str(reporting_year)
    ET.SubElement(header, "DeclarantEORI").text = eori.strip().upper()
    ET.SubElement(header, "DeclarantName").text = declarant.strip()
    ET.SubElement(header, "TotalNetMassTonnes").text = f"{results_df['Mass (t)'].sum():.3f}"
    ET.SubElement(header, "TotalCertificatesDue").text = f"{results_df['Certificates Due'].sum():.4f}"

    goods = ET.SubElement(root, "Goods")
    for n, (_, row) in enumerate(results_df.iterrows(), start=1):
        item = ET.SubElement(goods, "Item", attrib={"seq": str(n)})
        ET.SubElement(item, "ShipmentReference").text = row["Shipment ID"]
        ET.SubElement(item, "CNCode").text = normalize_cn(row["CN Code"])
        ET.SubElement(item, "CountryOfOrigin").text = row["Country"]
        ET.SubElement(item, "Supplier").text = row["Supplier"]
        ET.SubElement(item, "NetMassTonnes").text = f"{row['Mass (t)']:.3f}"
        em = ET.SubElement(item, "EmbeddedEmissions")
        verified = row["Status"] == "Verified"
        ET.SubElement(em, "Method").text = "ACTUAL_VERIFIED" if verified else "DEFAULT_WITH_MARKUP"
        ET.SubElement(em, "SEE_tCO2ePerTonne").text = f"{row['Applied SEE']:.4f}"
        ET.SubElement(em, "CertificatesDue").text = f"{row['Certificates Due']:.4f}"

    raw = ET.tostring(root, encoding="utf-8")
    return minidom.parseString(raw).toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")


def display_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if "(€)" in c:
            out[c] = out[c].round(2)
        elif c in {"Reported SEE", "Applied SEE", "Default SEE (+Markup)", "Certificates Due"}:
            out[c] = out[c].round(4)
    return out


# ==============================================================================
# 6. UI
# ==============================================================================
def main() -> None:
    st.set_page_config(page_title="CBAM Exposure Engine", page_icon="🇪🇺", layout="wide")
    st.title("🇪🇺 CBAM Financial Exposure & Verification Engine")
    st.caption("Iron/steel & aluminium, direct emissions + precursors. Reference data is illustrative.")

    with st.sidebar:
        st.header("Regulatory Parameters")
        reporting_year = st.selectbox("Reporting Year", sorted(CBAM_FREE_ALLOCATION_FACTOR), index=0)
        ets_price = st.number_input(
            "CBAM Certificate Price (€/tCO₂e)", min_value=10.0, max_value=250.0, value=85.61, step=0.50
        )
        cscf = st.number_input("CSCF", min_value=0.50, max_value=1.00, value=1.00, step=0.01)
        markup = DEFAULT_MARKUP_SCHEDULE.get(reporting_year, MARKUP_FALLBACK)
        st.divider()
        st.markdown(
            f"**Active rules ({reporting_year})**\n"
            f"- Free allocation factor: **{CBAM_FREE_ALLOCATION_FACTOR[reporting_year] * 100:.1f}%**\n"
            f"- Default markup: **+{round((markup - 1) * 100)}%**"
        )
        st.divider()
        ref_file = st.file_uploader(
            "Override CN reference table (CSV)",
            type=["csv"],
            help="Columns: " + ", ".join(sorted(REFERENCE_CSV_COLUMNS)),
        )

    override = None
    if ref_file is not None:
        try:
            override = pd.read_csv(ref_file)
            missing = REFERENCE_CSV_COLUMNS - set(override.columns)
            if missing:
                st.sidebar.error(f"Reference CSV missing: {', '.join(sorted(missing))}")
                override = None
            else:
                st.sidebar.success(f"Loaded {len(override)} reference rows.")
        except Exception as exc:  # noqa: BLE001
            st.sidebar.error(f"Could not read reference CSV: {exc}")
    ref = build_reference(override)

    tab_cfo, tab_factory = st.tabs(["📊 Exposure Dashboard (CSV)", "🏭 Installation Calculator"])

    # ---------------------------- TAB 1 --------------------------------------
    with tab_cfo:
        c_up, c_dl = st.columns([3, 1])
        sample_df = get_sample_customs_df()
        with c_up:
            uploaded = st.file_uploader("Upload customs shipments CSV", type=["csv"])
        with c_dl:
            st.download_button(
                "⬇️ Sample CSV",
                sample_df.to_csv(index=False).encode("utf-8"),
                "sample_cbam_customs.csv",
                "text/csv",
                use_container_width=True,
            )

        if uploaded is not None:
            try:
                df = pd.read_csv(uploaded, dtype={"cn_code": str})
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not parse CSV: {exc}")
                st.stop()
        else:
            df = sample_df.copy()
            st.info("Showing demo portfolio. Upload your customs CSV to run a live audit.")

        missing = REQUIRED_CSV_COLUMNS - set(df.columns)
        if missing:
            st.error(f"CSV missing required columns: {', '.join(sorted(missing))}.")
            st.stop()
        if df.empty:
            st.warning("CSV has no rows.")
            st.stop()
        for col in OPTIONAL_CSV_COLUMNS:
            if col not in df.columns:
                df[col] = 0.0

        results, issues = process_portfolio(df, ref, reporting_year, ets_price, cscf)

        errors = issues[~issues["Problem"].str.startswith("INFO")]
        infos = issues[issues["Problem"].str.startswith("INFO")]
        excluded = errors["Shipment ID"].nunique()

        if excluded:
            st.error(f"{excluded} of {len(df)} shipments were EXCLUDED from all totals. Fix them below.")
        if not errors.empty or not infos.empty:
            with st.expander(f"Data quality panel ({len(issues)} findings)", expanded=bool(excluded)):
                st.dataframe(issues, use_container_width=True, hide_index=True)

        if results.empty:
            st.warning("No valid shipments to analyse.")
            st.stop()

        total_t = results["Mass (t)"].sum()
        if total_t < DE_MINIMIS_TONNES:
            st.warning(
                f"Total in-scope mass is {total_t:,.1f} t, below the {DE_MINIMIS_TONNES:.0f} t "
                "annual de minimis threshold. The importer may be exempt; confirm before relying on these figures."
            )

        total_cur = results["Current Exposure (€)"].sum()
        total_floor = results["Verified Liability (€)"].sum()
        total_save = results["Recoverable Savings (€)"].sum()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("In-scope tonnage", f"{total_t:,.0f} t")
        k2.metric("Current projected bill", f"€{total_cur:,.0f}")
        k3.metric("Fully verified floor", f"€{total_floor:,.0f}")
        k4.metric(
            "Savings via verification",
            f"€{total_save:,.0f}",
            delta=f"-{(total_save / total_cur * 100) if total_cur > 0 else 0:.1f}%",
            delta_color="normal",
        )

        st.divider()
        st.subheader("Exposure by supplier: verified vs. default")
        st.bar_chart(
            results.groupby("Supplier")[["Verified Liability (€)", "Default Penalty (€)"]].sum()
        )

        st.subheader("Shipment-level breakdown")
        st.dataframe(display_df(results), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Exports")
        x1, x2 = st.columns(2)
        eori = x1.text_input("Declarant EORI", value="", placeholder="e.g. DE + up to 15 characters")
        legal = x2.text_input("Legal entity name", value="")

        b1, b2 = st.columns(2)
        b1.download_button(
            "📥 Audit report (CSV)",
            display_df(results).to_csv(index=False).encode("utf-8"),
            f"cbam_exposure_{reporting_year}.csv",
            "text/csv",
            use_container_width=True,
        )

        decl_errors = validate_declarant(eori, legal)
        if decl_errors:
            b2.button("📄 Illustrative XML (blocked)", disabled=True, use_container_width=True)
            for e in decl_errors:
                st.caption(f"⚠️ {e}")
        else:
            xml_payload = generate_illustrative_xml(results, reporting_year, eori, legal)
            b2.download_button(
                "📄 Illustrative XML (not official schema)",
                xml_payload.encode("utf-8"),
                f"cbam_illustrative_{reporting_year}_{eori.strip().upper()}.xml",
                "application/xml",
                use_container_width=True,
            )
            with st.expander("Preview XML"):
                st.code(xml_payload, language="xml")

    # ---------------------------- TAB 2 --------------------------------------
    with tab_factory:
        st.subheader("Single installation: calculated direct SEE")
        c1, c2, c3 = st.columns(3)

        with c1:
            cn_options = {format_cn(k): k for k in ref}
            selected = st.selectbox("CN code", list(cn_options))
            sector, route, benchmark, default_base = ref[cn_options[selected]]
            if sector not in ("steel", "aluminium"):
                st.error(f"Unsupported sector '{sector}' in reference table.")
                st.stop()
            net_prod = st.number_input("Net production (t)", min_value=1.0, value=1000.0)
            origin_tax = st.number_input("Origin carbon price paid (€/tCO₂)", min_value=0.0, value=0.0)

        with c2:
            st.markdown("**Fuel combustion**")
            fuel_qty = st.number_input("Fuel quantity (t)", min_value=0.1, value=420.0)
            fuel_ncv = st.number_input("NCV (TJ/t)", min_value=0.001, value=0.0282, format="%.4f")
            fuel_ef = st.number_input("Emission factor (tCO₂/TJ)", min_value=1.0, value=107.0)
            oxid = st.number_input("Oxidation factor", min_value=0.0, max_value=1.0, value=1.0, step=0.01)

        with c3:
            st.markdown("**Process, precursors & PFCs**")
            proc = st.number_input("Process emissions (tCO₂e)", min_value=0.0, value=120.0)
            prec_cn = st.text_input("Precursor CN code", value="7201 10 11")
            prec_mass = st.number_input("Precursor mass (t)", min_value=0.0, value=200.0)
            prec_see = st.number_input("Precursor SEE direct (tCO₂e/t)", min_value=0.0, value=1.45)
            cf4 = c2f6 = 0.0
            if sector == "aluminium":
                cf4 = st.number_input("CF₄ (t)", min_value=0.0, value=0.015, format="%.4f")
                c2f6 = st.number_input("C₂F₆ (t)", min_value=0.0, value=0.002, format="%.4f")

        try:
            run = CBAMProductionRun(
                installation_id="INST-DEMO-01",
                country_iso="IN",
                sector=sector,
                cn_code=normalize_cn(selected),
                production_route=route,
                reporting_year=reporting_year,
                net_production_tonnes=net_prod,
                fuels=[
                    FuelInput(
                        fuel_name="Primary industrial fuel",
                        quantity=fuel_qty,
                        ncv_tj_per_unit=fuel_ncv,
                        ef_tco2_per_tj=fuel_ef,
                        oxidation_factor=oxid,
                    )
                ],
                process_emissions=[ProcessEmissionInput(source_name="Process/Flux", direct_tco2e=proc)]
                if proc > 0
                else [],
                aluminium_pfcs=AluminiumPFCInput(cf4_tonnes=cf4, c2f6_tonnes=c2f6)
                if sector == "aluminium"
                else None,
                precursors=[
                    PrecursorInput(
                        cn_code=prec_cn, mass_tonnes=prec_mass, see_direct_tco2e_per_t=prec_see
                    )
                ]
                if prec_mass > 0
                else [],
                carbon_price_paid_eur_per_tco2=origin_tax,
            )

            see_calc = calculate_direct_see(run)
            sim = compute_liability(
                see_reported=see_calc,
                default_see_base=default_base,
                benchmark=benchmark,
                reporting_year=reporting_year,
                ets_price_eur=ets_price,
                origin_price_eur=origin_tax,
                cscf=cscf,
            )

            st.divider()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Calculated SEE (unverified)", f"{sim.see_reported:.3f} tCO₂e/t")
            m2.metric("Default SEE (+markup)", f"{sim.see_default_with_markup:.3f} tCO₂e/t")
            m3.metric("Cost/t if verified", f"€{sim.cost_per_t_reported:,.2f}")
            m4.metric("Savings/t from verification", f"€{sim.verification_savings_per_t:,.2f}")
            st.caption(
                "Calculated SEE becomes 'actual' only after accredited verification. "
                "Origin carbon-price deduction is applied to both paths."
            )

            with st.expander("Validated input payload (JSON)"):
                st.json(run.model_dump())

        except ValidationError as exc:
            st.error(f"Input validation error: {exc}")


if __name__ == "__main__":
    main()
else:
    main()
