from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Literal, Optional
from xml.dom import minidom
import xml.etree.ElementTree as ET

import pandas as pd
import streamlit as st
from pydantic import BaseModel, Field, ValidationError

# ==============================================================================
# 1. CONSTANTS & 2026 DEFINITIVE CBAM PARAMETERS
# ==============================================================================
GWP_CF4 = 6630.0
GWP_C2F6 = 11100.0

DEFAULT_MARKUP_SCHEDULE = {
    2026: 1.10,  # +10% punitive markup on steel & aluminium defaults
    2027: 1.20,  # +20% markup
    2028: 1.30,  # +30% markup (2028+)
}

CBAM_FREE_ALLOCATION_FACTOR = {
    2026: 0.975,  # 2.5% phase-out in 2026
    2027: 0.950,  # 5.0% phase-out in 2027
    2028: 0.900,  # 10.0% phase-out in 2028
}

# Reference lookup: CN Code -> (Sector, Route, EU ETS Benchmark, Base Default SEE)
CN_REFERENCE_TABLE = {
    "7207 11 14": ("steel", "BF-BOF", 1.328, 2.21),
    "7208 39 00": ("steel", "BF-BOF", 1.370, 2.35),
    "7214 20 00": ("steel", "Scrap-EAF", 0.283, 0.95),
    "7318 15 95": ("steel", "DRI-EAF", 1.150, 2.48),
    "7601 10 00": ("aluminium", "Primary-Al", 1.464, 2.15),
    "7604 21 00": ("aluminium", "Secondary-Al", 0.310, 1.12),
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


# ==============================================================================
# 2. PYDANTIC DATA SCHEMA (AUDIT-READY LINEAGE)
# ==============================================================================
class FuelInput(BaseModel):
    fuel_name: str
    quantity: float = Field(gt=0)
    ncv_tj_per_unit: float = Field(gt=0)
    ef_tco2_per_tj: float = Field(gt=0)
    oxidation_factor: float = 1.0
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
    see_direct_tco2e_per_t: float
    is_default_value: bool = False


class CBAMProductionRun(BaseModel):
    installation_id: str
    country_iso: str
    sector: Literal["steel", "aluminium"]
    cn_code: str
    production_route: Literal[
        "BF-BOF", "DRI-EAF", "Scrap-EAF", "Primary-Al", "Secondary-Al"
    ]
    reporting_year: int = 2026
    net_production_tonnes: float = Field(gt=0)
    fuels: List[FuelInput]
    process_emissions: List[ProcessEmissionInput] = []
    aluminium_pfcs: Optional[AluminiumPFCInput] = None
    precursors: List[PrecursorInput] = []
    carbon_price_paid_eur_per_tco2: float = 0.0


@dataclass
class CBAMFinancialResult:
    see_actual_tco2e_per_t: float
    see_default_with_markup: float
    free_allocation_deduction: float
    certificates_per_tonne_actual: float
    certificates_per_tonne_default: float
    cost_per_tonne_actual_eur: float
    cost_per_tonne_default_eur: float
    verification_savings_per_tonne_eur: float


# ==============================================================================
# 3. DETERMINISTIC CALCULATION ENGINE
# ==============================================================================
def calculate_cbam_direct_see(run: CBAMProductionRun) -> float:
    """Computes Specific Embedded Direct Emissions (tCO2e / tonne)."""
    combustion_tco2 = sum(
        (f.quantity * f.ncv_tj_per_unit) * f.ef_tco2_per_tj * f.oxidation_factor
        for f in run.fuels
    )
    process_tco2 = sum(p.direct_tco2e for p in run.process_emissions)

    pfc_tco2e = 0.0
    if run.sector == "aluminium" and run.aluminium_pfcs:
        pfc_tco2e = (run.aluminium_pfcs.cf4_tonnes * GWP_CF4) + (
            run.aluminium_pfcs.c2f6_tonnes * GWP_C2F6
        )

    attr_em_direct = combustion_tco2 + process_tco2 + pfc_tco2e
    precursor_em_direct = sum(
        pre.mass_tonnes * pre.see_direct_tco2e_per_t for pre in run.precursors
    )

    return (attr_em_direct + precursor_em_direct) / run.net_production_tonnes


def compute_liability_metrics(
    see_actual: float,
    eu_default_see_base: float,
    eu_ets_benchmark: float,
    reporting_year: int,
    ets_price_eur: float,
    carbon_price_paid_eur: float = 0.0,
    cscf: float = 1.00,
) -> CBAMFinancialResult:
    """Compares Actual Verified Cost vs. Unverified Default Penalty Cost."""
    markup = DEFAULT_MARKUP_SCHEDULE.get(reporting_year, 1.30)
    see_default_penalized = eu_default_see_base * markup

    cbam_factor = CBAM_FREE_ALLOCATION_FACTOR.get(reporting_year, 0.975)
    fa_deduction = cbam_factor * cscf * eu_ets_benchmark

    certs_actual = max(0.0, see_actual - fa_deduction)
    certs_default = max(0.0, see_default_penalized - fa_deduction)

    effective_ets_price = max(0.0, ets_price_eur - carbon_price_paid_eur)
    cost_actual = certs_actual * effective_ets_price
    cost_default = certs_default * ets_price_eur

    return CBAMFinancialResult(
        see_actual_tco2e_per_t=round(see_actual, 4),
        see_default_with_markup=round(see_default_penalized, 4),
        free_allocation_deduction=round(fa_deduction, 4),
        certificates_per_tonne_actual=round(certs_actual, 4),
        certificates_per_tonne_default=round(certs_default, 4),
        cost_per_tonne_actual_eur=round(cost_actual, 2),
        cost_per_tonne_default_eur=round(cost_default, 2),
        verification_savings_per_tonne_eur=round(cost_default - cost_actual, 2),
    )


def get_sample_customs_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "shipment_id": "SHP-2026-001",
                "supplier_name": "Ludhiana Precision Fasteners",
                "country_iso": "IN",
                "cn_code": "7318 15 95",
                "mass_tonnes": 1450.0,
                "actual_see_direct": 1.62,
                "verification_status": "Unverified",
                "origin_carbon_price_eur": 0.0,
            },
            {
                "shipment_id": "SHP-2026-002",
                "supplier_name": "Anatolia Steel Mills",
                "country_iso": "TR",
                "cn_code": "7214 20 00",
                "mass_tonnes": 2200.0,
                "actual_see_direct": 0.54,
                "verification_status": "Verified",
                "origin_carbon_price_eur": 0.0,
            },
            {
                "shipment_id": "SHP-2026-003",
                "supplier_name": "Gujarat Extrusions Ltd",
                "country_iso": "IN",
                "cn_code": "7604 21 00",
                "mass_tonnes": 680.0,
                "actual_see_direct": 0.61,
                "verification_status": "Unverified",
                "origin_carbon_price_eur": 0.0,
            },
            {
                "shipment_id": "SHP-2026-004",
                "supplier_name": "Haiphong Coil Works",
                "country_iso": "VN",
                "cn_code": "7208 39 00",
                "mass_tonnes": 3100.0,
                "actual_see_direct": 1.88,
                "verification_status": "Unverified",
                "origin_carbon_price_eur": 0.0,
            },
            {
                "shipment_id": "SHP-2026-005",
                "supplier_name": "Bahrain Primary Metals",
                "country_iso": "BH",
                "cn_code": "7601 10 00",
                "mass_tonnes": 950.0,
                "actual_see_direct": 1.68,
                "verification_status": "Verified",
                "origin_carbon_price_eur": 0.0,
            },
        ]
    )


def generate_cbam_registry_xml(
    results_df: pd.DataFrame,
    reporting_year: int,
    eori_number: str,
    declarant_name: str,
    ets_price_eur: float,
) -> str:
    """Generates a deterministic, audit-ready EU CBAM Definitive Declaration XML."""
    root = ET.Element(
        "CBAMDeclaration",
        attrib={
            "xmlns": "urn:eu:ec:taxud:cbam:declaration:v2026",
            "schemaVersion": "2026.1",
            "generatedAtUTC": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    )

    header = ET.SubElement(root, "DeclarationHeader")
    ET.SubElement(header, "ReportingYear").text = str(reporting_year)
    ET.SubElement(header, "DeclarantEORI").text = eori_number.strip().upper()
    ET.SubElement(header, "DeclarantName").text = declarant_name.strip()
    ET.SubElement(header, "TotalImportedMassTonnes").text = (
        f"{results_df['Mass (t)'].sum():.3f}"
    )

    total_certs = (
        results_df["Current Exposure (€)"].sum() / ets_price_eur
        if ets_price_eur > 0
        else 0.0
    )
    ET.SubElement(header, "TotalCertificatesToSurrender").text = f"{total_certs:.4f}"

    goods_node = ET.SubElement(root, "ImportedGoods")
    for idx, row in results_df.iterrows():
        item = ET.SubElement(
            goods_node, "GoodsItem", attrib={"sequenceNumber": str(idx + 1)}
        )
        ET.SubElement(item, "ShipmentReference").text = str(row["Shipment ID"])
        ET.SubElement(item, "CNCode").text = str(row["CN Code"]).replace(" ", "")
        ET.SubElement(item, "CountryOfOrigin").text = str(row["Country"]).strip().upper()
        ET.SubElement(item, "SupplierInstallationName").text = str(row["Supplier"])
        ET.SubElement(item, "NetMassTonnes").text = f"{float(row['Mass (t)']):.3f}"

        is_verified = row["Status"] == "Verified"
        emissions = ET.SubElement(item, "EmbeddedEmissions")
        ET.SubElement(emissions, "CalculationMethod").text = (
            "ACTUAL_VERIFIED" if is_verified else "EU_DEFAULT_WITH_MARKUP"
        )
        ET.SubElement(emissions, "VerificationStatus").text = (
            "VERIFIED" if is_verified else "UNVERIFIED"
        )
        applied_see = (
            float(row["Actual SEE"])
            if is_verified
            else float(row["Default SEE (+Markup)"])
        )
        ET.SubElement(emissions, "SpecificDirectEmissions_tCO2ePerTonne").text = (
            f"{applied_see:.4f}"
        )

        item_certs = (
            float(row["Current Exposure (€)"]) / ets_price_eur
            if ets_price_eur > 0
            else 0.0
        )
        ET.SubElement(emissions, "CertificatesDue").text = f"{item_certs:.4f}"

    raw_bytes = ET.tostring(root, encoding="utf-8")
    parsed = minidom.parseString(raw_bytes)
    return parsed.toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")


# ==============================================================================
# 4. STREAMLIT UI
# ==============================================================================
st.set_page_config(
    page_title="CBAM Financial Exposure & Verification Engine",
    page_icon="🇪🇺",
    layout="wide",
)

st.title("🇪🇺 CBAM Financial Exposure & Verification Engine")
st.caption(
    "2026 Definitive Regime Calculator for Iron/Steel & Aluminium (Direct Emissions + Precursors)"
)

with st.sidebar:
    st.header("Regulatory Parameters")
    reporting_year = st.selectbox("Reporting Year", [2026, 2027, 2028], index=0)
    ets_price = st.number_input(
        "EU ETS / CBAM Certificate Price (€/tCO₂e)",
        min_value=10.0,
        max_value=250.0,
        value=85.61,
        step=0.50,
    )
    cscf = st.number_input(
        "Cross-Sectoral Correction Factor (CSCF)",
        min_value=0.50,
        max_value=1.00,
        value=1.00,
        step=0.01,
    )
    st.divider()
    st.markdown(
        f"**Active Rules ({reporting_year}):**\n"
        f"- Free Allocation Factor: **{CBAM_FREE_ALLOCATION_FACTOR[reporting_year] * 100:.1f}%**\n"
        f"- Default Value Markup: **+{int((DEFAULT_MARKUP_SCHEDULE[reporting_year] - 1) * 100)}%**"
    )

tab_cfo, tab_factory = st.tabs(
    ["📊 CFO Exposure Dashboard (CSV)", "🏭 Factory Installation Calculator"]
)

# ------------------------------------------------------------------------------
# TAB 1: CFO EXPOSURE DASHBOARD & XML EXPORT
# ------------------------------------------------------------------------------
with tab_cfo:
    col_up, col_dl = st.columns([3, 1])
    with col_up:
        uploaded_file = st.file_uploader("Upload Customs Shipments CSV", type=["csv"])
    with col_dl:
        sample_df = get_sample_customs_df()
        st.download_button(
            label="⬇️ Download Sample CSV",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="sample_cbam_customs_2026.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Could not parse uploaded CSV: {exc}")
            st.stop()
    else:
        df = sample_df.copy()
        st.info(
            "Showing demo portfolio (5 shipments). Upload your own customs CSV above to run a live audit."
        )

    missing_cols = REQUIRED_CSV_COLUMNS - set(df.columns)
    if missing_cols:
        st.error(
            f"Uploaded CSV is missing required columns: {', '.join(sorted(missing_cols))}. "
            "Download the Sample CSV to see the exact format."
        )
        st.stop()

    if df.empty:
        st.warning("Uploaded CSV contains no shipment rows.")
        st.stop()

    # Clean numeric fields safely
    df["mass_tonnes"] = pd.to_numeric(df["mass_tonnes"], errors="coerce").fillna(0.0)
    df["actual_see_direct"] = pd.to_numeric(
        df["actual_see_direct"], errors="coerce"
    ).fillna(0.0)
    if "origin_carbon_price_eur" in df.columns:
        df["origin_carbon_price_eur"] = pd.to_numeric(
            df["origin_carbon_price_eur"], errors="coerce"
        ).fillna(0.0)
    else:
        df["origin_carbon_price_eur"] = 0.0

    rows = []
    for _, r in df.iterrows():
        cn = str(r["cn_code"]).strip()
        sector, route, benchmark, default_base = CN_REFERENCE_TABLE.get(
            cn, ("steel", "BF-BOF", 1.328, 2.21)
        )
        res = compute_liability_metrics(
            see_actual=float(r["actual_see_direct"]),
            eu_default_see_base=default_base,
            eu_ets_benchmark=benchmark,
            reporting_year=reporting_year,
            ets_price_eur=ets_price,
            carbon_price_paid_eur=float(r["origin_carbon_price_eur"]),
            cscf=cscf,
        )
        mass = max(0.0, float(r["mass_tonnes"]))
        is_verified = str(r["verification_status"]).strip().lower() == "verified"

        total_actual_eur = res.cost_per_tonne_actual_eur * mass
        total_default_eur = res.cost_per_tonne_default_eur * mass
        current_projected_eur = total_actual_eur if is_verified else total_default_eur
        at_risk_savings_eur = (
            0.0 if is_verified else max(0.0, total_default_eur - total_actual_eur)
        )

        rows.append(
            {
                "Shipment ID": str(r["shipment_id"]),
                "Supplier": str(r["supplier_name"]),
                "Country": str(r["country_iso"]).strip().upper(),
                "CN Code": cn,
                "Sector": sector.title(),
                "Mass (t)": mass,
                "Status": "Verified" if is_verified else "Unverified",
                "Actual SEE": res.see_actual_tco2e_per_t,
                "Default SEE (+Markup)": res.see_default_with_markup,
                "Verified Liability (€)": round(total_actual_eur, 2),
                "Default Penalty (€)": round(total_default_eur, 2),
                "Current Exposure (€)": round(current_projected_eur, 2),
                "Recoverable Savings (€)": round(at_risk_savings_eur, 2),
            }
        )

    results_df = pd.DataFrame(rows)

    total_tonnes = results_df["Mass (t)"].sum()
    total_current = results_df["Current Exposure (€)"].sum()
    total_verified_floor = results_df["Verified Liability (€)"].sum()
    total_recoverable = results_df["Recoverable Savings (€)"].sum()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("In-Scope Tonnage", f"{total_tonnes:,.0f} t")
    k2.metric("Current Projected CBAM Bill", f"€{total_current:,.0f}")
    k3.metric("Fully Verified Floor Cost", f"€{total_verified_floor:,.0f}")
    k4.metric(
        "Immediate Savings via Verification",
        f"€{total_recoverable:,.0f}",
        delta=f"-{(total_recoverable / total_current * 100) if total_current > 0 else 0:.1f}% bill reduction",
        delta_color="normal",
    )

    st.divider()

    st.subheader("Financial Exposure by Supplier: Verified vs. Unverified Default")
    chart_df = results_df.groupby("Supplier")[
        ["Verified Liability (€)", "Default Penalty (€)"]
    ].sum()
    st.bar_chart(chart_df)

    st.subheader("Shipment-Level Audit Breakdown")
    st.dataframe(results_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("🇪🇺 Export Audit-Ready EU CBAM Registry XML")

    x1, x2 = st.columns(2)
    with x1:
        declarant_eori = st.text_input(
            "Authorised Declarant EORI", value="DE123456789012345"
        )
    with x2:
        declarant_name = st.text_input(
            "Legal Entity Name", value="EuroSteel Imports GmbH"
        )

    safe_eori = declarant_eori.strip().replace(" ", "_") or "UNKNOWN_EORI"
    xml_payload = generate_cbam_registry_xml(
        results_df=results_df,
        reporting_year=reporting_year,
        eori_number=declarant_eori or "UNKNOWN_EORI",
        declarant_name=declarant_name or "Unnamed Declarant",
        ets_price_eur=ets_price,
    )

    b1, b2 = st.columns(2)
    with b1:
        st.download_button(
            label="📥 Export CFO Audit Report (CSV)",
            data=results_df.to_csv(index=False).encode("utf-8"),
            file_name=f"cbam_cfo_exposure_{reporting_year}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with b2:
        st.download_button(
            label="📄 Export EU CBAM Registry XML",
            data=xml_payload.encode("utf-8"),
            file_name=f"cbam_declaration_{reporting_year}_{safe_eori}.xml",
            mime="application/xml",
            use_container_width=True,
        )

    with st.expander("Preview Generated CBAM Registry XML"):
        st.code(xml_payload, language="xml")

# ------------------------------------------------------------------------------
# TAB 2: FACTORY INSTALLATION CALCULATOR (SCHEMA SANDBOX)
# ------------------------------------------------------------------------------
with tab_factory:
    st.subheader("Single Installation Direct Emissions Calculator")
    c1, c2, c3 = st.columns(3)

    with c1:
        selected_cn = st.selectbox("CN Code", list(CN_REFERENCE_TABLE.keys()))
        sector, route, benchmark, default_base = CN_REFERENCE_TABLE[selected_cn]
        net_prod = st.number_input("Net Production (tonnes)", min_value=1.0, value=1000.0)
        origin_tax = st.number_input(
            "Origin Carbon Price Paid (€/tCO₂)", min_value=0.0, value=0.0
        )

    with c2:
        st.markdown("**Fuel Combustion (Direct)**")
        fuel_qty = st.number_input("Fuel Quantity (tonnes)", min_value=0.1, value=420.0)
        fuel_ncv = st.number_input(
            "NCV (TJ / tonne)", min_value=0.001, value=0.0282, format="%.4f"
        )
        fuel_ef = st.number_input("Emission Factor (tCO₂ / TJ)", min_value=1.0, value=107.0)

    with c3:
        st.markdown("**Process, Precursors & PFCs**")
        proc_tco2 = st.number_input("Process Emissions (tCO₂e)", min_value=0.0, value=120.0)
        prec_mass = st.number_input("Upstream Precursor Mass (t)", min_value=0.0, value=200.0)
        prec_see = st.number_input(
            "Precursor SEE Direct (tCO₂e/t)", min_value=0.0, value=1.45
        )

        cf4_t, c2f6_t = 0.0, 0.0
        if sector == "aluminium":
            cf4_t = st.number_input(
                "Aluminium CF₄ (tonnes)", min_value=0.0, value=0.015, format="%.4f"
            )
            c2f6_t = st.number_input(
                "Aluminium C₂F₆ (tonnes)", min_value=0.0, value=0.002, format="%.4f"
            )

    try:
        run = CBAMProductionRun(
            installation_id="INST-DEMO-01",
            country_iso="IN",
            sector=sector,
            cn_code=selected_cn,
            production_route=route,
            reporting_year=reporting_year,
            net_production_tonnes=net_prod,
            fuels=[
                FuelInput(
                    fuel_name="Primary Industrial Fuel",
                    quantity=fuel_qty,
                    ncv_tj_per_unit=fuel_ncv,
                    ef_tco2_per_tj=fuel_ef,
                )
            ],
            process_emissions=(
                [ProcessEmissionInput(source_name="Process/Flux", direct_tco2e=proc_tco2)]
                if proc_tco2 > 0
                else []
            ),
            aluminium_pfcs=(
                AluminiumPFCInput(cf4_tonnes=cf4_t, c2f6_tonnes=c2f6_t)
                if sector == "aluminium"
                else None
            ),
            precursors=(
                [
                    PrecursorInput(
                        cn_code="7201 10 11",
                        mass_tonnes=prec_mass,
                        see_direct_tco2e_per_t=prec_see,
                    )
                ]
                if prec_mass > 0
                else []
            ),
            carbon_price_paid_eur_per_tco2=origin_tax,
        )

        see_actual = calculate_cbam_direct_see(run)
        sim = compute_liability_metrics(
            see_actual=see_actual,
            eu_default_see_base=default_base,
            eu_ets_benchmark=benchmark,
            reporting_year=reporting_year,
            ets_price_eur=ets_price,
            carbon_price_paid_eur=origin_tax,
            cscf=cscf,
        )

        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Actual Verified SEE", f"{sim.see_actual_tco2e_per_t:.3f} tCO₂e/t")
        m2.metric("Default SEE (+Markup)", f"{sim.see_default_with_markup:.3f} tCO₂e/t")
        m3.metric("Verified Cost / Tonne", f"€{sim.cost_per_tonne_actual_eur:,.2f}")
        m4.metric("Savings / Tonne", f"€{sim.verification_savings_per_tonne_eur:,.2f}")

        with st.expander("View Validated Pydantic Audit Payload (JSON)"):
            st.json(run.model_dump())

    except ValidationError as exc:
        st.error(f"Input validation error: {exc}")
