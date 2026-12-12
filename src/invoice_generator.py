"""Generate realistic commercial-invoice PDFs for demos and evaluation.

Uses only PyMuPDF (already needed for PDF reading), so no extra dependency.

    python -m src.invoice_generator        # writes data/sample_invoice.pdf + 5 random invoices
"""

import random
from datetime import date, timedelta
from html import escape
from pathlib import Path
from typing import Dict, List, Optional

import pymupdf

DEFAULT_OUTPUT_DIR = Path("data")

# The reference invoice used by scripts/evaluate.py. Changing these values changes the expected answers.
SAMPLE_INVOICE: Dict = {
    "invoice_number": "GTM-243054",
    "invoice_date": date(2024, 3, 14),
    "payment_days": 45,
    "seller": {
        "name": "Green Thread Mills (Pvt.) Ltd.",
        "address": "Plot 27, Sector 12-B, Korangi Industrial Area, Karachi 74900, Pakistan",
        "contact": "exports@greenthreadmills.example | +92 21 3500 0000",
    },
    "buyer": {
        "name": "Nordhaus Home Textiles GmbH",
        "address": "Speicherstadt 14, 20457 Hamburg, Germany",
        "contact": "purchasing@nordhaus.example | +49 40 0000 0000",
    },
    "payment_term": "TT",
    "shipment_term": "FOB KARACHI PAKISTAN",
    "shipper_line": "Hapag",
    "port_of_loading": "Karachi, Pakistan",
    "port_of_discharge": "Hamburg, Germany",
    "currency": "USD",
    "tax_rate": 0.05,
    "items": [
        ("100% Cotton Bath Towel 70x140 cm, 500 GSM", 4800, 3.85),
        ("Cotton Hand Towel 50x90 cm, 450 GSM", 6000, 1.65),
        ("Waffle Weave Kitchen Towel 45x70 cm", 7200, 0.92),
        ("Bath Mat 50x80 cm, Terry Loop", 1500, 4.40),
    ],
}

_SELLERS = [
    ("Green Thread Mills (Pvt.) Ltd.", "Korangi Industrial Area, Karachi, Pakistan", "GTM"),
    ("Indus Valley Apparel Co.", "Sundar Industrial Estate, Lahore, Pakistan", "IVA"),
    ("Ravi Leather Works", "Sialkot Export Processing Zone, Sialkot, Pakistan", "RLW"),
    ("Blue Harbor Trading LLC", "Jebel Ali Free Zone, Dubai, UAE", "BHT"),
    ("Anatolia Ceramics A.S.", "Organize Sanayi Bolgesi, Izmir, Turkey", "ACR"),
]
_BUYERS = [
    ("Nordhaus Home Textiles GmbH", "Speicherstadt 14, 20457 Hamburg, Germany"),
    ("Maple & Pine Retail Inc.", "410 King Street West, Toronto, ON, Canada"),
    ("Lisboa Casa Lda.", "Rua Augusta 120, 1100-053 Lisbon, Portugal"),
    ("Brightline Supplies Ltd.", "22 Trafford Park Road, Manchester, UK"),
]
_PRODUCTS = [
    ("Cotton Bath Towel 70x140 cm", 2.5, 4.5),
    ("Denim Jacket, Stonewash, Sizes S-XL", 11.0, 18.0),
    ("Leather Work Gloves, Pair", 3.2, 6.8),
    ("Polo Shirt, Pique Cotton", 4.5, 7.9),
    ("Ceramic Dinner Plate 27 cm", 1.9, 3.6),
    ("Bed Sheet Set, Queen, 300 TC", 9.5, 15.0),
    ("Football, Hand-Stitched, Size 5", 5.5, 9.0),
    ("Canvas Tote Bag 40x45 cm", 1.1, 2.4),
]
_PAYMENT_TERMS = ["TT", "LC at sight", "CAD", "Net 30", "50% advance TT, 50% against BL copy"]
_SHIPMENT_TERMS = [
    "FOB KARACHI PAKISTAN",
    "CIF HAMBURG GERMANY",
    "CFR ROTTERDAM NETHERLANDS",
    "EXW LAHORE PAKISTAN",
    "DAP TORONTO CANADA",
]
_SHIPPER_LINES = ["Hapag", "Maersk", "MSC", "CMA CGM", "COSCO", "Evergreen", "ONE"]
_PORTS = ["Karachi, Pakistan", "Port Qasim, Pakistan", "Jebel Ali, UAE", "Izmir, Turkey"]
_DESTINATIONS = ["Hamburg, Germany", "Rotterdam, Netherlands", "Felixstowe, UK", "Montreal, Canada"]

_CSS = """
* { font-family: sans-serif; font-size: 9pt; color: #1f2937; }
h1 { font-size: 18pt; color: #0f4c81; margin: 0; }
h2 { font-size: 10pt; color: #0f4c81; margin: 10px 0 4px 0; }
table { width: 100%; border-collapse: collapse; }
td, th { padding: 4px; vertical-align: top; }
.items th { background-color: #0f4c81; color: #ffffff; text-align: left; }
.items td { border-bottom: 1px solid #d1d5db; }
.r { text-align: right; }
.total td { font-weight: bold; font-size: 10pt; }
.muted { color: #6b7280; }
"""


def random_invoice(rng: random.Random) -> Dict:
    """Build a random but internally consistent invoice."""
    seller_name, seller_address, prefix = rng.choice(_SELLERS)
    buyer_name, buyer_address = rng.choice(_BUYERS)
    products = rng.sample(_PRODUCTS, k=rng.randint(2, 5))
    return {
        "invoice_number": f"{prefix}-{rng.randint(100000, 999999)}",
        "invoice_date": date(2024, 1, 1) + timedelta(days=rng.randint(0, 600)),
        "payment_days": rng.choice([0, 30, 45, 60, 90]),
        "seller": {"name": seller_name, "address": seller_address, "contact": "sales@example.com"},
        "buyer": {"name": buyer_name, "address": buyer_address, "contact": "accounts@example.com"},
        "payment_term": rng.choice(_PAYMENT_TERMS),
        "shipment_term": rng.choice(_SHIPMENT_TERMS),
        "shipper_line": rng.choice(_SHIPPER_LINES),
        "port_of_loading": rng.choice(_PORTS),
        "port_of_discharge": rng.choice(_DESTINATIONS),
        "currency": rng.choice(["USD", "EUR"]),
        "tax_rate": rng.choice([0.0, 0.05, 0.17]),
        "items": [
            (name, rng.randrange(200, 8000, 50), round(rng.uniform(low, high), 2))
            for name, low, high in products
        ],
    }


def _invoice_html(inv: Dict) -> str:
    cur = inv["currency"]
    due_date = inv["invoice_date"] + timedelta(days=inv["payment_days"])
    subtotal = round(sum(qty * price for _, qty, price in inv["items"]), 2)
    tax = round(subtotal * inv["tax_rate"], 2)
    total = subtotal + tax
    e = escape

    rows = "".join(
        f"<tr><td>{i}</td><td>{e(name)}</td><td class='r'>{qty:,}</td>"
        f"<td class='r'>{price:,.2f}</td><td class='r'>{qty * price:,.2f}</td></tr>"
        for i, (name, qty, price) in enumerate(inv["items"], start=1)
    )
    seller, buyer = inv["seller"], inv["buyer"]
    return f"""
<table><tr>
  <td><h1>COMMERCIAL INVOICE</h1><p class="muted">{e(seller["name"])}</p></td>
  <td class="r">
    <b>Invoice No:</b> {e(inv["invoice_number"])}<br/>
    <b>Invoice Date:</b> {inv["invoice_date"]:%d %B %Y}<br/>
    <b>Due Date:</b> {due_date:%d %B %Y}<br/>
    <b>Currency:</b> {cur}
  </td>
</tr></table>

<table><tr>
  <td><h2>Seller / Exporter</h2>
    <b>{e(seller["name"])}</b><br/>{e(seller["address"])}<br/>{e(seller["contact"])}</td>
  <td><h2>Buyer / Consignee</h2>
    <b>{e(buyer["name"])}</b><br/>{e(buyer["address"])}<br/>{e(buyer["contact"])}</td>
</tr></table>

<h2>Shipping &amp; Payment</h2>
<table>
  <tr><td><b>Payment Term:</b> {e(inv["payment_term"])}</td>
      <td><b>Shipment Term:</b> {e(inv["shipment_term"])}</td></tr>
  <tr><td><b>Shipper Line:</b> {e(inv["shipper_line"])}</td>
      <td><b>Port of Loading:</b> {e(inv["port_of_loading"])}</td></tr>
  <tr><td><b>Payment Due:</b> {inv["payment_days"]} days from invoice date</td>
      <td><b>Port of Discharge:</b> {e(inv["port_of_discharge"])}</td></tr>
</table>

<h2>Goods</h2>
<table class="items">
  <tr><th>#</th><th>Description</th><th class="r">Quantity (pcs)</th>
      <th class="r">Unit Price ({cur})</th><th class="r">Amount ({cur})</th></tr>
  {rows}
</table>

<table>
  <tr><td class="r">Subtotal: {cur} {subtotal:,.2f}</td></tr>
  <tr><td class="r">Tax ({inv["tax_rate"]:.0%}): {cur} {tax:,.2f}</td></tr>
  <tr class="total"><td class="r">Total Amount: {cur} {total:,.2f}</td></tr>
</table>

<p class="muted">We certify that this invoice is true and correct and that the goods are of the origin stated.
This document was generated for demonstration purposes; all companies and contact details are fictional.</p>
"""


def render_invoice(invoice: Dict, pdf_path: Path) -> str:
    """Render an invoice dict to an A4 PDF and return its path."""
    pdf_path = Path(pdf_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as doc:
        page = doc.new_page(width=595, height=842)  # A4 in points
        page.insert_htmlbox(page.rect + (36, 36, -36, -36), _invoice_html(invoice), css=_CSS)
        doc.save(pdf_path)
    return str(pdf_path)


def generate_sample_invoice(output_dir: Path = DEFAULT_OUTPUT_DIR) -> str:
    """Write the reference invoice (SAMPLE_INVOICE) to output_dir/sample_invoice.pdf."""
    return render_invoice(SAMPLE_INVOICE, Path(output_dir) / "sample_invoice.pdf")


def generate_multiple_invoices(
    count: int = 5, output_dir: Path = DEFAULT_OUTPUT_DIR, seed: Optional[int] = None
) -> List[str]:
    """Write `count` random invoices to output_dir and return their paths."""
    rng = random.Random(seed)
    paths = []
    for _ in range(count):
        invoice = random_invoice(rng)
        paths.append(
            render_invoice(invoice, Path(output_dir) / f"invoice_{invoice['invoice_number']}.pdf")
        )
    return paths


if __name__ == "__main__":
    for path in [generate_sample_invoice(), *generate_multiple_invoices()]:
        print(path)
