"""Entry point: shared sidebar settings and navigation between the three pages.

Streamlit Cloud runs this file. The commodity selector and date range are created
here, before pg.run(), so the selection carries across pages.
"""
import datetime as dt

import streamlit as st

import common

st.set_page_config(page_title="European Energy & Commodity Risk Dashboard", layout="wide")

# st.metric cuts values and labels off with "…" when its column is narrow (e.g. "17…" on the
# Power page). Let them wrap instead, and scale the value font down on narrower screens.
st.html("""<style>
[data-testid="stMetricValue"], [data-testid="stMetricValue"] *,
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
    overflow-wrap: break-word;
}
[data-testid="stMetricValue"] { font-size: clamp(1.3rem, 2.6vw, 2.25rem); line-height: 1.2; }
</style>""")

carbon = common.resolve_carbon_benchmark()
commodities = common.build_commodities(carbon)

risk_page = st.Page("views/risk.py", title="Risk", icon="📉", url_path="risk")
power_page = st.Page("views/power.py", title="Power", icon="⚡", url_path="power")
market_page = st.Page("views/market.py", title="Market", icon="📰", url_path="market")


def _open_risk():
    st.switch_page(risk_page)


# Streamlit serves the default page at "/" and ignores its url_path, so the root is a
# hidden page that forwards to /risk. That keeps /risk, /power and /market all linkable.
pg = st.navigation([
    st.Page(_open_risk, title="Home", default=True, visibility="hidden"),
    risk_page, power_page, market_page,
])

# The Power page always uses TTF, EUA and German power, so the selector is greyed out there.
_on_power = pg.title == "Power"

with st.sidebar:
    st.title("Settings")
    st.selectbox("Select Commodity", [k for k in commodities if k not in common.RETIRED], key="commodity", disabled=_on_power,
                 help="Used by the Risk and Market pages. The Power page always shows German power, TTF and EUA.")
    if _on_power:
        st.caption("Not used on this page: it always shows German power, TTF and EUA.")
    st.date_input("Start Date", value=common.DEFAULT_START, key="start_date")
    # Berlin date, not the server's: between 00:00 and 02:00 Berlin time a UTC server is still on the day before.
    st.date_input("End Date", value=common.berlin_today(), key="end_date")
    if _on_power:
        # The Power page prices carbon from EEX auctions in €/t, not from the ETC used elsewhere.
        st.caption("Carbon on this page: EUA primary-auction prices from EEX, €/tCO2. If EEX "
                   "cannot be reached, the page says so and shows no spread rather than use an "
                   "approximate price.")
    else:
        _first = common.CARBON_CANDIDATES[0]
        st.caption(f"Carbon benchmark: **{carbon['label']}**. The page uses `{common.eur_line(_first['ticker'])}` "
                   "when Yahoo Finance has it, then `KRBN`, then `ICLN`. KEUA, the original EUA proxy, was "
                   "liquidated in March 2026.", help=_first['note'])

st.sidebar.markdown("---")
st.sidebar.caption("Built by Yuchen Xia · IHEID MSc International Economics  \n"
                   "Python · Streamlit · yfinance · arch (GARCH) · GDELT · "
                   "Anthropic Claude API · ENTSO-E · Energy-Charts · EEX · Eurostat  \n"
                   "Prices come from free public sources and can be delayed or revised. "
                   "For study and discussion only; not investment advice.")

pg.run()
