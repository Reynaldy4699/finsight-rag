"""Generate realistic multi-page Banking & Fintech PDF documents for FinSight RAG.

Run:
    python scripts/generate_sample_pdfs.py

Creates three structured, multi-page PDF files in `sample_docs/`:
  1. Bank_Nusantara_Annual_Report_2025.pdf
  2. Credit_Risk_Underwriting_SOP_v3.2.pdf
  3. AML_KYC_Compliance_Policy_2025.pdf
"""

from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "sample_docs"


def _build_styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="DocTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=18,
            leading=22,
            textColor=colors.HexColor("#0F172A"),
            spaceAfter=6,
            alignment=0,
        )
    )
    styles.add(
        ParagraphStyle(
            name="DocSubtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#475569"),
            spaceAfter=14,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            textColor=colors.HexColor("#0F766E"),
            spaceBefore=12,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyTextCustom",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=15,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=8,
        )
    )
    return styles


def _make_table(data, col_widths=None):
    table = Table(data, colWidths=col_widths)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("LEADING", (0, 0), (-1, -1), 13),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def _render_pdf(filename: str, pages: list[list]):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
    )
    story = []
    for idx, elements in enumerate(pages):
        story.extend(elements)
        if idx < len(pages) - 1:
            story.append(PageBreak())
    doc.build(story)
    print(f"Generated {path}")


def generate_annual_report(styles):
    p = lambda text: Paragraph(text, styles["BodyTextCustom"])
    h = lambda text: Paragraph(text, styles["SectionHeading"])

    page1 = [
        Paragraph("PT Bank Nusantara Digital Tbk — Annual Report FY2025", styles["DocTitle"]),
        Paragraph("Document ID: FIN-AR-2025 | Audited Consolidated Financial Highlights | Published February 2026", styles["DocSubtitle"]),
        h("1. Executive Summary and Profitability"),
        p(
            "In fiscal year 2025 (FY2025), PT Bank Nusantara Digital Tbk delivered resilient double-digit "
            "earnings growth despite tighter global liquidity. Consolidated Net Profit reached Rp 18.42 trillion, "
            "representing a 14.6% year-on-year (YoY) increase compared to Rp 16.07 trillion in FY2024. "
            "Net Interest Income (NII) expanded 11.2% YoY to Rp 44.80 trillion, supported by disciplined loan "
            "repricing and strong low-cost deposit inflows."
        ),
        p(
            "Non-interest Fee-Based Income rose 16.8% YoY to Rp 11.25 trillion, driven primarily by NusaPay "
            "digital payment commissions, trade finance, and wealth management advisory fees. Net Interest Margin "
            "(NIM) stood at 5.42%, improving 12 basis points from 5.30% in FY2024. Operational efficiency strengthened "
            "as the Cost-to-Income Ratio (CIR) improved to 41.8% from 43.9% a year earlier."
        ),
        _make_table(
            [
                ["Key Financial Metric", "FY2024", "FY2025", "YoY Change"],
                ["Net Profit (Rp Trillion)", "16.07", "18.42", "+14.6%"],
                ["Net Interest Income (Rp Trillion)", "40.29", "44.80", "+11.2%"],
                ["Fee-Based Income (Rp Trillion)", "9.63", "11.25", "+16.8%"],
                ["Net Interest Margin (NIM)", "5.30%", "5.42%", "+12 bps"],
                ["Cost-to-Income Ratio (CIR)", "43.9%", "41.8%", "-210 bps"],
                ["Return on Equity (ROE)", "18.4%", "19.6%", "+120 bps"],
                ["Return on Assets (ROA)", "2.98%", "3.15%", "+17 bps"],
            ],
            col_widths=[68 * mm, 30 * mm, 30 * mm, 35 * mm],
        ),
    ]

    page2 = [
        h("2. Balance Sheet, Asset Quality, and Capital Adequacy"),
        p(
            "Total Consolidated Assets grew 11.8% YoY to Rp 612.5 trillion as of 31 December 2025. Gross Loans "
            "expanded 12.4% YoY to Rp 418.2 trillion, outperforming the Indonesian banking industry average of 9.8%. "
            "Third-Party Funds (DPK) reached Rp 482.0 trillion (+10.5% YoY), anchored by Current Account and Savings "
            "Account (CASA) balances of Rp 329.7 trillion, yielding an industry-leading CASA ratio of 68.4%."
        ),
        p(
            "Asset quality remained prudent across all segments. Non-Performing Loan (NPL) Gross ratio improved to "
            "2.15% in FY2025 from 2.34% in FY2024, while NPL Net declined to 0.78%. Loan Loss Coverage (LLC) "
            "stood at a conservative 245.0% of gross NPLs, providing an ample buffer against macroeconomic volatility."
        ),
        p(
            "Capital buffers remained exceptionally strong. Capital Adequacy Ratio (CAR / KPMM) stood at 22.84%, "
            "with Tier-1 Common Equity (CET1) at 21.40%, significantly exceeding the OJK minimum regulatory "
            "requirement of 14.0% including capital conservation and systemic buffers. Loan-to-Deposit Ratio (LDR) "
            "was maintained at a healthy 86.8%."
        ),
        _make_table(
            [
                ["Prudential Indicator", "FY2025 Actual", "Regulatory Minimum / Benchmark"],
                ["Total Assets", "Rp 612.5 trillion", "N/A"],
                ["Gross Loans", "Rp 418.2 trillion", "+12.4% YoY"],
                ["NPL Gross Ratio", "2.15%", "Max 5.00% (OJK threshold)"],
                ["NPL Net Ratio", "0.78%", "Internal cap 1.25%"],
                ["Loan Loss Coverage (LLC)", "245.0%", "Min 150.0% internal policy"],
                ["Capital Adequacy Ratio (CAR)", "22.84%", "Min 14.00% (OJK)"],
                ["CASA Ratio", "68.4%", "Target >= 65.0%"],
                ["Loan-to-Deposit Ratio (LDR)", "86.8%", "78% - 92% BI corridor"],
            ],
            col_widths=[60 * mm, 45 * mm, 58 * mm],
        ),
    ]

    page3 = [
        h("3. Loan Portfolio Breakdown and Digital Banking Performance"),
        p(
            "The bank maintained a balanced credit mix across three core lending pillars. Corporate Banking "
            "represented 42.0% of gross loans at Rp 175.6 trillion (+11.5% YoY), focusing on telecommunications, "
            "renewable energy, and downstream manufacturing. SME and Commercial Banking accounted for 31.0% "
            "at Rp 129.6 trillion (+14.2% YoY), while Consumer and Retail Banking contributed 27.0% at Rp 113.0 "
            "trillion (+11.9% YoY), led by residential mortgages (KPR) and payroll-backed personal loans."
        ),
        p(
            "Digital transformation accelerated customer engagement and fee generation. The flagship mobile "
            "super-app, NusaPay, reached 16.8 million active monthly users in FY2025, up 28.0% YoY. Total digital "
            "transaction volume surged to 2.45 billion transactions with a cumulative transaction value of "
            "Rp 1,840 trillion. Currently, 94.2% of all retail customer transactions are executed via digital "
            "channels rather than physical branches."
        ),
        p(
            "AI-driven credit scoring deployed in Q2 2025 reduced average retail loan approval time from 48 hours "
            "to 12 minutes for pre-qualified payroll customers, while decreasing first-payment default (FPD) rates "
            "by 22 basis points across digital unsecured portfolios."
        ),
    ]

    page4 = [
        h("4. FY2026 Strategic Guidance and AI Investment Roadmap"),
        p(
            "For fiscal year 2026, management provides the following official financial guidance: Gross Loan "
            "growth is projected between 10.0% and 12.0%, Net Interest Margin (NIM) is guided in the range of "
            "5.20% to 5.45%, NPL Gross ratio is targeted to remain strictly below 2.25%, and Cost-to-Income Ratio "
            "(CIR) is targeted to drop below 41.0%."
        ),
        p(
            "To sustain operational leverage, the Board approved an IT and AI Capital Expenditure (CapEx) budget "
            "of Rp 2.1 trillion for FY2026. Key strategic initiatives include enterprise Retrieval-Augmented Generation "
            "(RAG) for compliance and credit underwriting automation, real-time graph neural network fraud detection, "
            "and cloud-native core banking modernization."
        ),
        p(
            "Under the Sustainable Finance Action Plan, Bank Nusantara targets expanding its Green and ESG-linked "
            "financing portfolio from Rp 64.2 trillion in FY2025 to Rp 85.0 trillion by the end of FY2026, "
            "prioritizing solar power plants, electric vehicle supply chains, and green-certified buildings."
        ),
    ]

    _render_pdf("Bank_Nusantara_Annual_Report_2025.pdf", [page1, page2, page3, page4])


def generate_credit_risk_sop(styles):
    p = lambda text: Paragraph(text, styles["BodyTextCustom"])
    h = lambda text: Paragraph(text, styles["SectionHeading"])

    page1 = [
        Paragraph("Credit Risk Underwriting Standard Operating Procedure (SOP v3.2)", styles["DocTitle"]),
        Paragraph("Document ID: RISK-SOP-032 | Owner: Enterprise Credit Risk Division | Effective: 1 January 2025", styles["DocSubtitle"]),
        h("1. Purpose, Governance, and Retail Borrower Eligibility"),
        p(
            "This Standard Operating Procedure (SOP v3.2) defines mandatory credit underwriting standards, "
            "affordability ratios, collateral valuation rules, and approval authorities across PT Bank Nusantara "
            "Digital Tbk. Compliance is binding on all Relationship Managers, Credit Analysts, and Approving Officers."
        ),
        p(
            "For Retail Unsecured Personal Loans (KTA), applicants must satisfy all baseline eligibility criteria: "
            "(1) Indonesian citizen aged between 21 and 55 years at final loan maturity; (2) minimum verified "
            "monthly net income of Rp 5,000,000 for Tier-1 metropolitan cities (Jabodetabek, Surabaya, Bandung, "
            "Medan) or Rp 3,500,000 for non-Tier-1 regions; (3) minimum 12 months continuous permanent employment "
            "with the current employer."
        ),
        p(
            "Credit Bureau & Scoring Gate: All applicants must pass an automated SLIK OJK credit bureau check "
            "showing Collectibility 1 (Kol 1 / Current) across all active facilities, with zero debt restructuring "
            "or write-off history within the past 24 months. Applicants must achieve a minimum internal credit "
            "application score of 640 out of 850 to qualify for standard straight-through underwriting."
        ),
    ]

    page2 = [
        h("2. Debt Service Ratio (DSR), LTV Limits, and Collateral Rules"),
        p(
            "Maximum Debt Service Ratio (DSR) — defined as total monthly debt installments (including the proposed "
            "facility) divided by verified monthly net income — is capped at 40.0% for standard retail borrowers. "
            "For Priority Banking customers maintaining Assets Under Management (AUM) of at least Rp 500 million "
            "for the past 6 consecutive months, the maximum allowable DSR may be extended up to 50.0%."
        ),
        p(
            "Loan-to-Value (LTV) limits for secured Mortgage (KPR) facilities follow prudent tiering: maximum LTV "
            "is 85.0% for a borrower's first residential property, 75.0% for a second residential property, and "
            "65.0% for commercial shophouses (ruko) or investment apartments. All mortgage collateral must carry "
            "valid SHM or SHGB land certificates with at least 5 years remaining beyond loan maturity."
        ),
        p(
            "Collateral Valuation & SME Cash-Flow Requirements: Properties valued up to Rp 2.5 billion may be "
            "appraised by certified internal bank appraisers. Any collateral exceeding Rp 2.5 billion requires an "
            "independent appraisal from an OJK-registered KJPP (Kantor Jasa Penilai Publik). For SME and Commercial "
            "working capital loans, borrowers must provide at least 2 years of audited or bank-verified financial "
            "statements and demonstrate a minimum Debt Service Coverage Ratio (DSCR) of 1.25x."
        ),
    ]

    page3 = [
        h("3. Credit Approval Authority Matrix and SLA"),
        p(
            "All credit facilities must adhere to the tiered Delegation of Authority (DoA) matrix below. "
            "A mandatory four-eyes principle (dual sign-off between Business Unit and Independent Risk Officer) "
            "applies to every credit facility exceeding Rp 250 million."
        ),
        _make_table(
            [
                ["Approval Tier", "Facility Limit (Rp)", "Required Sign-Off", "Standard SLA"],
                ["Tier 1 — Branch Credit Officer", "Up to Rp 500 million", "Branch Mgr + Risk Analyst", "2 business days"],
                ["Tier 2 — Regional Credit Manager", "> Rp 500M to Rp 2.5 billion", "Regional Head + Reg. Risk", "4 business days"],
                ["Tier 3 — Head of Credit Division", "> Rp 2.5B to Rp 10 billion", "Division Head + Chief Risk", "7 business days"],
                ["Tier 4 — Executive Credit Committee", "Above Rp 10 billion", "Min 3 Directors (incl. CRO)", "12 business days"],
            ],
            col_widths=[45 * mm, 42 * mm, 46 * mm, 30 * mm],
        ),
        Spacer(1, 8),
        p(
            "Turnaround Service Level Agreements (SLA) start once a complete loan application dossier passes "
            "document verification. Incomplete files must be returned to the Relationship Manager within 24 hours "
            "with an itemized deficiency checklist."
        ),
    ]

    page4 = [
        h("4. Policy Exceptions, Early Warning Triggers, and Restructuring"),
        p(
            "Policy Exceptions: Any deviation from standard DSR, LTV, or credit score thresholds requires a formal "
            "Credit Exception Memo documenting at least two quantifiable compensating factors (such as liquid cash "
            "collateral or verified secondary income) and approval from one authority level higher than the normal "
            "limit tier. Exceptions to SLIK Collectibility 1 or AML screening bans are strictly non-waivable."
        ),
        p(
            "Early Warning System (EWS): Automated portfolio monitoring triggers an EWS Red Alert whenever a "
            "borrower reaches more than 15 days past due (DPD > 15), experiences a decline exceeding 30.0% in "
            "average monthly operating account inflows over 3 consecutive months, or suffers an external credit "
            "downgrade in SLIK OJK. Relationship Managers must conduct a mandatory borrower review within 5 business "
            "days of an EWS Red Alert."
        ),
        p(
            "Loan Restructuring Policy: Distressed borrowers with viable underlying cash flows may qualify for "
            "restructuring (tenor extension or temporary interest relief) at most once within any 36-month rolling "
            "period. Approval requires either a minimum 15.0% principal paydown or a verified turnaround cash-flow "
            "plan vetted by the Special Asset Management (SAM) unit."
        ),
    ]

    _render_pdf("Credit_Risk_Underwriting_SOP_v3.2.pdf", [page1, page2, page3, page4])


def generate_aml_kyc_policy(styles):
    p = lambda text: Paragraph(text, styles["BodyTextCustom"])
    h = lambda text: Paragraph(text, styles["SectionHeading"])

    page1 = [
        Paragraph("Anti-Money Laundering (AML) & e-KYC Compliance Policy 2025", styles["DocTitle"]),
        Paragraph("Document ID: COMP-AML-2025 | Owner: Financial Crime Compliance & MLRO | Aligned with POJK No. 8/2023", styles["DocSubtitle"]),
        h("1. Regulatory Mandate and Customer Due Diligence (CDD)"),
        p(
            "PT Bank Nusantara Digital Tbk enforces a zero-tolerance stance against money laundering, terrorist "
            "financing, and proliferation financing in strict compliance with OJK Regulation POJK No. 8/2023 "
            "(APU-PPT and PPPSPM), Law No. 8/2010, and the FATF 40 Recommendations."
        ),
        p(
            "Digital e-KYC Onboarding: Every new retail account opened through NusaPay requires electronic "
            "identity verification against the Ministry of Home Affairs (Dukcapil) population registry combined "
            "with passive biometric liveness detection achieving a minimum facial similarity score of 98.5%. "
            "Applications scoring between 95.0% and 98.4% are routed to manual video-KYC review."
        ),
        p(
            "Risk-Based Periodic KYC Refresh: Customers are classified at onboarding into Low, Medium, or High "
            "financial crime risk tiers based on occupation, geography, product complexity, and transaction profile. "
            "Mandatory KYC data refresh cycles are strictly enforced: every 1 year for High-Risk customers, "
            "every 3 years for Medium-Risk customers, and every 5 years for Low-Risk customers."
        ),
    ]

    page2 = [
        h("2. Enhanced Due Diligence (EDD) and PEP Governance"),
        p(
            "Enhanced Due Diligence (EDD) is mandatory prior to account activation for any customer meeting one "
            "or more high-risk triggers: (1) Politically Exposed Persons (PEPs), including domestic and foreign "
            "senior government officials, state-owned enterprise executives, and their immediate family members "
            "or close associates; (2) non-resident high-net-worth individuals; (3) complex multi-layered corporate "
            "or shell-company ownership structures; and (4) entities domiciled in FATF grey-list or black-list "
            "jurisdictions."
        ),
        p(
            "PEP Approval & Source of Wealth: Onboarding or continuing a relationship with a PEP requires written "
            "approval from Senior Management (Director of Compliance or delegated Executive Committee) together "
            "with documented verification of both Source of Wealth (SoW) and Source of Funds (SoF)."
        ),
        p(
            "Beneficial Ownership (BO) Transparency: For all corporate and institutional accounts, the bank must "
            "identify and verify Ultimate Beneficial Owners (UBOs) — defined as any natural person who ultimately "
            "owns or controls 25.0% or more of shares or voting rights, or who exercises effective control over "
            "the legal entity. Accounts with unverified UBOs must be blocked from transacting."
        ),
    ]

    page3 = [
        h("3. Transaction Monitoring and PPATK Regulatory Reporting"),
        p(
            "Cash Transaction Reports (CTR / LTKT): Any single cash transaction or cumulative cash deposit/withdrawal "
            "totaling Rp 500,000,000 or more (or foreign currency equivalent) within 1 business day triggers a "
            "mandatory LTKT report. The Compliance Operations team must submit LTKT filings to PPATK (Indonesia's "
            "Financial Transaction Reports and Analysis Center) within 14 working days of the transaction date."
        ),
        p(
            "Suspicious Transaction Reports (STR / LTKM): Frontline staff or automated Transaction Monitoring "
            "System (TMS) analysts must escalate any suspicious activity alert internally to the Money Laundering "
            "Reporting Officer (MLRO) within 24 hours of detection. Once the MLRO confirms reasonable suspicion, "
            "the official LTKM report must be filed with PPATK no later than 3 working days after determination."
        ),
        _make_table(
            [
                ["Monitoring Red Flag Typology", "Automated Alert Threshold / Trigger"],
                ["Structuring / Smurfing", "Multiple cash deposits Rp 400M-499M within 48 hours to evade Rp 500M CTR"],
                ["Rapid Pass-Through Velocity", "Monthly outbound transfers exceeding 5x declared monthly income within 72h"],
                ["Dormant Account Spike", "Previously inactive account (>6 months) receiving sudden inflow > Rp 250M"],
                ["High-Risk Corridor Wire", "Unexplained cross-border transfer to/from FATF high-risk jurisdiction"],
            ],
            col_widths=[55 * mm, 108 * mm],
        ),
    ]

    page4 = [
        h("4. Sanctions Screening, Tipping-Off Ban, and Record Retention"),
        p(
            "Sanctions Screening: All customers, beneficial owners, and international wire counterparties are "
            "screened in real time against OFAC (US Treasury), United Nations Security Council (UNSC), European "
            "Union (EU), and domestic Indonesian DTTOT (terrorist list) and PPSPM watchlists. Confirmed matches "
            "result in immediate asset freezing and mandatory notification to PPATK and OJK without prior notice "
            "to the customer."
        ),
        p(
            "Strict Prohibition on Tipping-Off: Employees, officers, and third-party contractors are strictly "
            "prohibited by law from disclosing ('tipping off') to a customer or any unauthorized party that an "
            "internal AML investigation or LTKM/STR filing is underway. Violation of the anti-tipping-off rule "
            "constitutes gross misconduct leading to immediate termination and potential criminal liability."
        ),
        p(
            "Record Retention Mandate: All customer identification documents, e-KYC biometric logs, beneficial "
            "ownership records, transaction histories, and STR investigation case files must be securely archived "
            "in immutable audit storage for a minimum of 5 years after the termination of the customer relationship "
            "or completion of an occasional transaction."
        ),
    ]

    _render_pdf("AML_KYC_Compliance_Policy_2025.pdf", [page1, page2, page3, page4])


def main():
    styles = _build_styles()
    generate_annual_report(styles)
    generate_credit_risk_sop(styles)
    generate_aml_kyc_policy(styles)
    print("All 3 banking & fintech sample PDFs generated successfully.")


if __name__ == "__main__":
    main()
